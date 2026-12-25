"""Zero-LLM natural-language intent grounding, incremental co-change, candidate pooling, and hierarchy."""

from collections import Counter, OrderedDict, defaultdict
from math import log
from pathlib import PurePosixPath
import re
from typing import Callable

from git_advisor.core.census import classify_file
from git_advisor.core.dependency_paths import Hop, adjacency, distances_and_paths
from git_advisor.core.direction import HALF_LIFE, role
from git_advisor.core.documents import read as read_documents
from git_advisor.core.graph import Graph
from git_advisor.core.index import Index
from git_advisor.domain.normalization import repo_path
from git_advisor.domain.normalization import words
from git_advisor.core.snapshots import CommitEntry, load_commit_history


DEFAULT_POOL_LIMIT = 32
DEFAULT_ANCHOR_LIMIT = 3
CORPUS_CACHE_LIMIT = 8
_CORPUS_CACHE: "OrderedDict[tuple, tuple[dict[str, list[str]], dict[str, list[str]], BM25Index]]" = OrderedDict()


def clear_corpus_cache() -> None:
    """Clear the bounded in-memory file_corpus/BM25 cache (useful in tests)."""
    _CORPUS_CACHE.clear()

BM25_K1 = 1.5
BM25_B = 0.75
MAX_COCHANGE_FILES = 32
ACTION_NOISE_WORDS = frozenset({
    "fix", "fixed", "fixes", "fixing", "bug", "bugs", "issue", "issues",
    "feat", "feature", "refactor", "refactored", "refactoring", "chore",
    "remove", "removed", "delete", "deleted", "move", "moved", "rename", "renamed",
    "improve", "improved", "clean", "cleanup", "support", "logic", "code", "file", "files",
    "handle", "handling", "error", "errors",
})

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_DETAILS_BLOCK_RE = re.compile(r"<details\b[^>]*>.*?</details>", re.IGNORECASE | re.DOTALL)
_FENCED_CODE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^)]+\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_ENV_LINE_RE = re.compile(
    r"(?im)^\s*(?:vs\s*code|os|electron|chromium|node\.?js|v8|commit|date|sandboxed|remote|extensions?)\s*(?:version)?\s*[:|].*$"
)
_EXPLICIT_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z0-9_./-]{2,140}\.(?:py|ts|tsx|js|jsx|mjs|cjs|java|cpp|cc|cxx|hpp|hh|c|h|rs|go|sh|rb|php|cs|kt|swift|scala))\b"
)
_INLINE_CODE_RE = re.compile(r"`([^`\n]{2,80})`")
_QUALIFIED_SYM_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{1,40}(?:::[A-Za-z_][A-Za-z0-9_]{1,40})+\b")
_BARE_IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
_QUERY_FILTER_RE = re.compile(r"""(?:^|\s)(path|name|kind):(?:"([^"]+)"|'([^']+)'|(\S+))""", re.IGNORECASE)
QUERY_FILTER_KEYS = frozenset({"path", "name", "kind"})

# Keep alias for backward compatibility
HistoricalCommit = CommitEntry
DenseEmbedder = Callable[[list[str]], object]


def content_tokens(text: str) -> list[str]:
    raw = words(text)
    filtered = [t for t in raw if t not in ACTION_NOISE_WORDS]
    return filtered or raw


def sanitize_intent_text(text: str) -> str:
    """Strip issue-tracker template boilerplate (HTML comments, <details> dumps, URLs, env headers)."""
    if not text:
        return ""
    cleaned = _HTML_COMMENT_RE.sub(" ", text)
    cleaned = _DETAILS_BLOCK_RE.sub(" ", cleaned)
    cleaned = _MD_IMAGE_RE.sub(" ", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _BARE_URL_RE.sub(" ", cleaned)
    if "\n" in cleaned:
        cleaned = _ENV_LINE_RE.sub(" ", cleaned)
    return cleaned.strip()


def parse_query_filters(intent: str) -> tuple[str, dict[str, list[str]]]:
    """Extract soft `path:`, `name:`, `kind:` filters (quoted values allowed); leave unknown `x:y` as text."""
    filters: dict[str, list[str]] = {}

    def replace(match: re.Match) -> str:
        key = match.group(1).lower()
        if key not in QUERY_FILTER_KEYS:
            return match.group(0)
        value = (match.group(2) or match.group(3) or match.group(4) or "").strip()
        if not value:
            return match.group(0)
        filters.setdefault(key, []).append(value.replace("\\", "/"))
        return " "

    free = _QUERY_FILTER_RE.sub(replace, intent)
    free = re.sub(r"[ \t]{2,}", " ", free).strip()
    return free, filters


def _looks_like_identifier(token: str) -> bool:
    return "_" in token or bool(re.search(r"[a-z0-9][A-Z]|[A-Z]{2,}[a-z]", token))


def _boost_bare_identifiers(text: str, primary: dict[str, float], weight: float = 2.0) -> None:
    for match in _BARE_IDENTIFIER_RE.finditer(text):
        token = match.group(0)
        if not _looks_like_identifier(token):
            continue
        for term in content_tokens(token):
            primary[term] = max(primary.get(term, 0.0), weight)


def weighted_query_terms(text: str) -> tuple[dict[str, float], dict[str, float]]:
    """Split a natural-language intent or bug report into high-signal vs. background prose weights.

    Returns `(primary_weights, body_weights)` so BM25 can preserve exact title/code/path signals
    and prune low-IDF prose tail noise on long multi-paragraph bug reports.
    """
    cleaned = sanitize_intent_text(text)
    if not cleaned:
        return {}, {}

    # Short single-line prompts (CLI commands / commit titles): keep uniform weights + explicit path boost
    if "\n" not in cleaned:
        toks = content_tokens(cleaned)
        if len(toks) <= 25:
            primary: dict[str, float] = {t: 1.0 for t in dict.fromkeys(toks)}
            for m in _EXPLICIT_PATH_RE.finditer(cleaned):
                for t in content_tokens(m.group(1).replace("/", " ").replace("_", " ").replace(".", " ")):
                    primary[t] = max(primary.get(t, 0.0), 2.5)
            _boost_bare_identifiers(cleaned, primary, 2.0)
            return primary, {}

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    headline = lines[0] if lines else cleaned
    rest = "\n".join(lines[1:]) if len(lines) > 1 else ""

    primary: dict[str, float] = {}
    # 1. Headline / issue title tokens
    for t in content_tokens(headline):
        primary[t] = max(primary.get(t, 0.0), 2.5)

    # 2. Explicit source file paths / stack-trace file references anywhere in cleaned text
    for m in _EXPLICIT_PATH_RE.finditer(cleaned):
        path_toks = content_tokens(m.group(1).replace("/", " ").replace("_", " ").replace(".", " "))
        for t in path_toks:
            primary[t] = max(primary.get(t, 0.0), 3.5)

    # 3. Qualified C++/Java/Rust symbols (e.g., PhaseIdealLoop::split_if)
    for m in _QUALIFIED_SYM_RE.finditer(cleaned):
        for t in content_tokens(m.group(0).replace("::", " ")):
            primary[t] = max(primary.get(t, 0.0), 2.5)

    # 4. Short inline backticked identifiers (outside giant fenced log blocks)
    without_fences = _FENCED_CODE_RE.sub(" ", rest)
    for m in _INLINE_CODE_RE.finditer(without_fences):
        for t in content_tokens(m.group(1).replace("/", " ").replace("_", " ").replace(".", " ")):
            primary[t] = max(primary.get(t, 0.0), 2.0)

    # 4b. Bare code identifiers in prose (HybridImpactRanker, pack_llm_context, MAX_COCHANGE_FILES)
    _boost_bare_identifiers(cleaned, primary, 2.0)

    # 5. Remaining cleaned prose body tokens (lower weight; pruned to top-IDF in BM25Index.score)
    body: dict[str, float] = {}
    if without_fences:
        for t in content_tokens(without_fences):
            if t not in primary:
                body[t] = 0.45

    return primary, body


class BM25Index:
    """Pure-Python Okapi BM25 scorer with O(1) incremental insertion and inverted-index lookup."""

    def __init__(self, documents: dict[str, list[str]] | None = None, *,
                 k1: float = BM25_K1, b: float = BM25_B):
        self.k1 = k1
        self.b = b
        self.tfs: dict[str, Counter[str]] = {}
        self.lengths: dict[str, int] = {}
        self.df: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self._total_length = 0
        self._idf_dirty = True
        self.idf: dict[str, float] = {}
        if documents:
            for key in sorted(documents):
                self.add(key, documents[key])

    def add(self, key: str, tokens: list[str]) -> None:
        if key in self.tfs:
            return
        tf = Counter(tokens)
        self.tfs[key] = tf
        self.lengths[key] = len(tokens)
        self._total_length += len(tokens)
        for term, freq in tf.items():
            self.df[term] += 1
            self.postings[term].append((key, freq))
        self._idf_dirty = True

    def _refresh_idf(self) -> None:
        if not self._idf_dirty:
            return
        n = len(self.tfs)
        self.idf = {
            term: log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in self.df.items()
        }
        self._idf_dirty = False

    def score(self, query_text: str, *, max_body_terms: int = 32) -> dict[str, float]:
        primary, body = weighted_query_terms(query_text)
        n = len(self.tfs)
        if (not primary and not body) or not n:
            return {}
        self._refresh_idf()

        term_weights: dict[str, float] = dict(primary)
        if body:
            # Keep only the highest-IDF background prose terms so verbose bug reports stay sharp & fast
            ranked_body = sorted(
                ((t, self.idf.get(t, 0.0), w) for t, w in body.items() if t in self.postings),
                key=lambda item: (-item[1], item[0]),
            )[:max_body_terms]
            for term, _idf, w in ranked_body:
                term_weights[term] = w

        avg_len = max(self._total_length / n, 1.0)
        scores: dict[str, float] = {}
        k1 = self.k1
        b = self.b
        k1_plus = k1 + 1.0
        one_minus_b = 1.0 - b
        for term, q_weight in term_weights.items():
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = self.idf.get(term, 0.0)
            if idf <= 0.0:
                continue
            weighted_idf = idf * q_weight
            for key, freq in posting:
                doc_len = self.lengths[key]
                denom = freq + k1 * (one_minus_b + b * (doc_len / avg_len))
                scores[key] = scores.get(key, 0.0) + weighted_idf * (freq * k1_plus) / denom
        return scores


class CoChangeHistory:
    """Strictly causal commit-text retrieval and file co-change history with incremental updates.

    Stores unnormalized decay-scaled weights relative to position 0 (`2^(pos / half_life)`),
    so advancing `cutoff_position` via `advance(commit)` is O(1) per commit without rebuilding
    the BM25 index or rescaling all earlier pairs!
    """

    def __init__(self, commits: list[CommitEntry] = (), cutoff_position: int = 0, *,
                 half_life: int = HALF_LIFE, max_files_per_commit: int = MAX_COCHANGE_FILES):
        self.cutoff_position = cutoff_position
        self.half_life = half_life
        self.max_files_per_commit = max_files_per_commit
        self.commits: list[CommitEntry] = []
        self.commit_by_sha: dict[str, CommitEntry] = {}
        self.subject_index = BM25Index()
        # Store weights scaled by 2^((pos - anchor_pos) / half_life) so relative ratios are invariant to cutoff!
        self._ref_pos = max(0, cutoff_position)
        self.file_freq: dict[str, float] = defaultdict(float)
        self.pair_weight: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for row in commits:
            if 0 < row.position <= cutoff_position and row.files:
                self.advance(row)

    def advance(self, commit: CommitEntry) -> None:
        """Incrementally ingest a new causal commit at `commit.position`."""
        if not commit.files or commit.sha in self.commit_by_sha:
            return
        if commit.position > self.cutoff_position:
            self.cutoff_position = commit.position
        self.commits.append(commit)
        self.commit_by_sha[commit.sha] = commit
        self.subject_index.add(commit.sha, words(commit.subject))
        # Relative decay weight (bounded safely around _ref_pos)
        scale = 2.0 ** ((commit.position - self._ref_pos) / self.half_life)
        for path in commit.files:
            self.file_freq[path] += scale
        if 1 < len(commit.files) <= self.max_files_per_commit:
            step = scale / len(commit.files)
            files = commit.files
            for i, left in enumerate(files):
                for right in files[i + 1:]:
                    self.pair_weight[left][right] += step
                    self.pair_weight[right][left] += step

    @classmethod
    def from_index(cls, index: Index, cutoff_position: int, scope: str = ".", *,
                   half_life: int = HALF_LIFE) -> "CoChangeHistory":
        commits = load_commit_history(index, cutoff_position, scope)
        return cls(commits, cutoff_position, half_life=half_life)

    def intent_file_scores(self, intent: str, tracked: set[str], *,
                           neighbor_commits: int = 15) -> tuple[dict[str, float], list[dict]]:
        raw = self.subject_index.score(intent)
        if not raw:
            return {}, []
        ranked = sorted(
            raw.items(),
            key=lambda item: (
                item[1] * (2.0 ** (-max(0, self.cutoff_position - self.commit_by_sha[item[0]].position) / self.half_life)),
                self.commit_by_sha[item[0]].position,
            ),
            reverse=True,
        )[:neighbor_commits]
        file_scores: dict[str, float] = defaultdict(float)
        precedents: list[dict] = []
        for sha, bm25_val in ranked:
            commit = self.commit_by_sha[sha]
            weight = bm25_val * (2.0 ** (-max(0, self.cutoff_position - commit.position) / self.half_life))
            matched_files = [path for path in commit.files if path in tracked]
            if not matched_files:
                continue
            share = weight / max(1, len(matched_files))
            for path in matched_files:
                file_scores[path] += share
            precedents.append({"sha": sha, "subject": commit.subject, "weight": round(weight, 4), "files": matched_files[:6]})
        top = max(file_scores.values(), default=0.0)
        if top > 0:
            file_scores = {path: score / top for path, score in file_scores.items()}
        return dict(file_scores), precedents[:5]

    def cochange_scores(self, anchors: tuple[str, ...], tracked: set[str]) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        anchor_set = set(anchors)
        norm_shift = 2.0 ** ((self.cutoff_position - self._ref_pos) / self.half_life)
        for anchor in anchors:
            a_freq = self.file_freq.get(anchor, 0.0) / norm_shift
            denom = (a_freq + 1.0) ** 0.5
            for neighbor, weight in self.pair_weight.get(anchor, {}).items():
                if neighbor in tracked and neighbor not in anchor_set:
                    n_freq = self.file_freq.get(neighbor, 0.0) / norm_shift
                    scores[neighbor] += (weight / norm_shift) / (denom * (n_freq + 1.0) ** 0.5)
        top = max(scores.values(), default=0.0)
        if top > 0:
            scores = {path: val / top for path, val in scores.items()}
        return dict(scores)


def file_corpus(graph: Graph, tracked: set[str], documents: dict[str, str] | None = None) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    tokens: dict[str, list[str]] = {path: [] for path in tracked}
    symbols: dict[str, list[str]] = defaultdict(list)
    for path in tracked:
        posix = PurePosixPath(path)
        tokens[path].extend(words(path) + words(posix.stem))
    for node in graph.nodes.values():
        if node.path in tokens and node.kind not in {"module", "file", "symlink", "submodule"}:
            symbols[node.path].append(node.name)
            tokens[node.path].extend(words(node.name))
    if documents:
        for path, body in documents.items():
            if path in tokens and body:
                tokens[path].extend(words(body[:4000]))
    return tokens, dict(symbols)


def _blend_dense_scores(intent: str, paths: list[str], tokens: dict[str, list[str]],
                        lexical: dict[str, float], embedder: DenseEmbedder | None) -> dict[str, float]:
    if embedder is None or not paths:
        return lexical
    import numpy as np

    texts = [intent] + [" ".join(tokens[path][:128]) or path for path in paths]
    vectors = np.asarray(embedder(texts), dtype=float)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise ValueError("Dense embedder must return a 2D array with one row per input text.")
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    sims = np.maximum(0.0, unit[1:] @ unit[0])
    top_lex = max(lexical.values(), default=0.0)
    blended = {}
    for path, dense_sim in zip(paths, sims.tolist(), strict=True):
        lex_norm = (lexical.get(path, 0.0) / top_lex) if top_lex > 0 else 0.0
        score = 0.6 * lex_norm + 0.4 * dense_sim
        if score > 0:
            blended[path] = score
    return blended


def subsystem_for(path: str, scope: str = ".", depth: int = 2) -> str:
    parent = PurePosixPath(path).parent
    if str(parent) == ".":
        return "."
    prefix = [] if scope in {"", "."} else list(PurePosixPath(scope).parts)
    return "/".join(parent.parts[:len(prefix) + depth]) or "."


def shared_prefix_ratio(left: str, right: str) -> float:
    a, b = PurePosixPath(left).parent.parts, PurePosixPath(right).parent.parts
    if not a and not b:
        return 1.0
    common = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common += 1
    return common / max(len(a), len(b), 1)


def _matches_query_filters(path: str, filters: dict[str, list[str]],
                           symbols: dict[str, list[str]]) -> bool:
    folded_path = path.casefold()
    name = PurePosixPath(path).name.casefold()
    suffix = PurePosixPath(path).suffix.lstrip(".").casefold()
    path_role = role(PurePosixPath(path))
    path_symbols = [item.casefold() for item in symbols.get(path, ())]
    for key, values in filters.items():
        for value in values:
            needle = value.casefold().lstrip("./")
            if not needle:
                continue
            if key == "path":
                matched = needle in folded_path
            elif key == "name":
                matched = needle == name or needle in name or any(needle in sym for sym in path_symbols)
            else:
                matched = needle in {path_role, suffix, f".{suffix}"}
            if not matched:
                return False
    return True


def _witness_trail(path: str, predecessors: dict[str, tuple[str, Hop]]) -> list[dict]:
    trail = []
    cursor = path
    while cursor in predecessors:
        prev, hop = predecessors[cursor]
        trail.append({
            "from": prev, "target": hop.target, "relation": hop.relation,
            "direction": hop.direction, "path": hop.evidence_path, "line": hop.line,
        })
        cursor = prev
    return trail[::-1]


def build_candidate_pool(graph: Graph, intent: str, history: CoChangeHistory | None = None, *,
                         anchors: tuple[str, ...] = (), scope: str = ".",
                         anchor_limit: int = DEFAULT_ANCHOR_LIMIT,
                         pool_limit: int = DEFAULT_POOL_LIMIT,
                         exclude_anchors: bool = False,
                         documents: dict[str, str] | None = None,
                         embedder: DenseEmbedder | None = None,
                         cache_key: tuple | None = None) -> dict:
    tracked = {node.path for node in graph.nodes.values() if node.kind == "file"}
    if not tracked:
        return {
            "anchors": [], "inferred_anchors": True, "grounding_confidence": "none",
            "candidates": [], "history_precedents": [], "tracked_files": 0,
        }

    query_text, filters = parse_query_filters(intent)
    if cache_key is not None and cache_key in _CORPUS_CACHE:
        tokens, symbols, bm25 = _CORPUS_CACHE[cache_key]
        _CORPUS_CACHE.move_to_end(cache_key)
    else:
        tokens, symbols = file_corpus(graph, tracked, documents)
        bm25 = BM25Index(tokens)
        if cache_key is not None:
            _CORPUS_CACHE[cache_key] = (tokens, symbols, bm25)
            while len(_CORPUS_CACHE) > CORPUS_CACHE_LIMIT:
                _CORPUS_CACHE.popitem(last=False)
    raw_lexical = bm25.score(query_text)
    lexical = _blend_dense_scores(query_text, sorted(tracked), tokens, raw_lexical, embedder)
    top_lex = max(lexical.values(), default=0.0)
    lex_norm = {path: (val / top_lex) for path, val in lexical.items()} if top_lex > 0 else {}
    generated = {path for path in tracked if classify_file(path).role == "generated"}
    if generated:
        lex_norm = {path: val * (0.35 if path in generated else 1.0) for path, val in lex_norm.items()}

    hist_scores, precedents = history.intent_file_scores(query_text, tracked) if history is not None else ({}, [])
    anchor_hist = {path: val * (0.35 if path in generated else 1.0) for path, val in hist_scores.items()}
    links = adjacency(graph, tracked)
    in_degree: Counter[str] = Counter()
    out_degree: Counter[str] = Counter()
    for src, hops in links.items():
        for hop in hops:
            (out_degree if hop.direction == "dependency" else in_degree)[src] += 1

    inferred = not anchors
    if anchors:
        chosen_anchors = tuple(dict.fromkeys(path for path in anchors if path in tracked))
    else:
        ranked_anchors = sorted(
            tracked,
            key=lambda p: (-(0.65 * lex_norm.get(p, 0.0) + 0.35 * anchor_hist.get(p, 0.0)),
                           -(in_degree[p] + out_degree[p]), p),
        )
        matched = [p for p in ranked_anchors if lex_norm.get(p, 0.0) > 0 or anchor_hist.get(p, 0.0) > 0]
        chosen_anchors = tuple((matched or ranked_anchors)[:anchor_limit])

    c_terms = set(content_tokens(query_text))
    anchor_union = set().union(*(tokens[p] for p in chosen_anchors)) if chosen_anchors else set()
    best_overlap = max((len(c_terms & set(tokens[p])) for p in chosen_anchors), default=0)
    union_overlap = len(c_terms & anchor_union)
    union_cov = (union_overlap / len(c_terms)) if c_terms else 0.0
    if best_overlap >= 2 or (union_overlap >= 2 and union_cov >= 0.3) or (best_overlap >= 1 and union_cov >= 0.5):
        confidence = "high"
    elif union_overlap >= 1 or max((anchor_hist.get(p, 0.0) for p in chosen_anchors), default=0.0) > 0.0:
        confidence = "low"
    else:
        confidence = "none"

    cochange = history.cochange_scores(chosen_anchors, tracked) if history is not None and chosen_anchors else {}
    undir_dist, undir_wit = distances_and_paths(links, chosen_anchors, max_hops=3)
    dep_dist, dep_wit = distances_and_paths(links, chosen_anchors, direction="dependency", max_hops=3)
    caller_dist, caller_wit = distances_and_paths(links, chosen_anchors, direction="dependent", max_hops=3)

    sources_by_path: dict[str, set[str]] = defaultdict(set)
    anchor_set = set(chosen_anchors)
    anchor_parents = {str(PurePosixPath(p).parent) for p in chosen_anchors}

    def nominate(paths_iter, label: str, limit: int) -> None:
        count = 0
        for p in paths_iter:
            if p not in tracked or (exclude_anchors and p in anchor_set):
                continue
            sources_by_path[p].add(label)
            count += 1
            if count >= limit:
                break

    if not exclude_anchors:
        nominate(chosen_anchors, "anchor", anchor_limit)
    nominate((p for p, _ in sorted(lex_norm.items(), key=lambda kv: (-kv[1], kv[0]))), "bm25", 10)
    nominate((p for p, _ in sorted(hist_scores.items(), key=lambda kv: (-kv[1], kv[0]))), "history", 10)
    nominate((p for p, _ in sorted(cochange.items(), key=lambda kv: (-kv[1], kv[0]))), "cochange", 10)
    nominate((p for p, d in sorted(caller_dist.items(), key=lambda kv: (kv[1], kv[0])) if d > 0), "dependent_path", 10)
    nominate((p for p, d in sorted(dep_dist.items(), key=lambda kv: (kv[1], kv[0])) if d > 0), "dependency_path", 10)
    nominate((p for p, d in sorted(undir_dist.items(), key=lambda kv: (kv[1], kv[0])) if d > 0), "graph_path", 10)
    nominate(sorted(p for p in tracked if str(PurePosixPath(p).parent) in anchor_parents and p not in anchor_set), "sibling", 8)
    if filters and not query_text.strip():
        nominate(sorted(tracked), "filter", len(tracked))

    hist_order = {p: idx for idx, (p, _) in enumerate(sorted(hist_scores.items(), key=lambda kv: (-kv[1], kv[0])))}
    cochange_order = {p: idx for idx, (p, _) in enumerate(sorted(cochange.items(), key=lambda kv: (-kv[1], kv[0])))}

    ordered_paths = sorted(
        sources_by_path,
        key=lambda p: (
            -(p in anchor_set),
            -(lex_norm.get(p, 0.0) + anchor_hist.get(p, 0.0) + cochange.get(p, 0.0)
              + (1.0 / (1 + undir_dist[p]) if p in undir_dist else 0.0)),
            -len(sources_by_path[p]),
            p,
        ),
    )
    filter_state = None
    if filters:
        matched_paths = [p for p in ordered_paths if _matches_query_filters(p, filters, symbols)]
        applied = bool(matched_paths)
        if applied:
            ordered_paths = matched_paths
        filter_state = {"filters": filters, "applied": applied, "fallback": not applied}
    selected_paths = ordered_paths[:pool_limit]

    query_terms = set(words(query_text))
    candidates = []
    for path in selected_paths:
        best_witness = (
            _witness_trail(path, caller_wit) if path in caller_wit
            else _witness_trail(path, dep_wit) if path in dep_wit
            else _witness_trail(path, undir_wit) if path in undir_wit
            else []
        )
        candidates.append({
            "path": path,
            "subsystem": subsystem_for(path, scope),
            "is_anchor": path in anchor_set,
            "sources": sorted(sources_by_path[path]),
            "bm25_norm": round(lex_norm.get(path, 0.0), 4),
            "history_score": round(hist_scores.get(path, 0.0), 4),
            "history_rank": hist_order.get(path),
            "cochange_score": round(cochange.get(path, 0.0), 4),
            "cochange_rank": cochange_order.get(path),
            "undirected_hops": undir_dist.get(path),
            "dependent_hops": caller_dist.get(path),
            "dependency_hops": dep_dist.get(path),
            "same_package": str(PurePosixPath(path).parent) in anchor_parents,
            "shared_prefix_ratio": round(max((shared_prefix_ratio(path, anc) for anc in chosen_anchors), default=0.0), 4),
            "in_degree": in_degree[path],
            "out_degree": out_degree[path],
            "symbol_count": len(symbols.get(path, [])),
            "role": role(PurePosixPath(path)),
            "matched_symbols": [name for name in symbols.get(path, []) if set(words(name)) & query_terms][:5],
            "witness_path": best_witness,
        })

    anchor_details = [{
        "path": path,
        "subsystem": subsystem_for(path, scope),
        "bm25_norm": round(lex_norm.get(path, 0.0), 4),
        "history_score": round(hist_scores.get(path, 0.0), 4),
        "matched_symbols": [name for name in symbols.get(path, []) if set(words(name)) & query_terms][:5],
    } for path in chosen_anchors]

    result = {
        "anchors": anchor_details,
        "inferred_anchors": inferred,
        "grounding_confidence": confidence,
        "candidates": candidates,
        "history_precedents": precedents,
        "tracked_files": len(tracked),
    }
    if filter_state is not None:
        result["query_filters"] = filter_state
    return result


def rollup_hierarchy(ranked_candidates: list[dict], *, outside_probability: float = 0.0) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in ranked_candidates:
        grouped[item["subsystem"]].append(item)

    subsystems = []
    total_mass = sum(max(0.0, float(item.get("score", 0.0))) for item in ranked_candidates) + max(0.0, outside_probability)
    for name, members in grouped.items():
        none_prob, mass = 1.0, 0.0
        for member in members:
            p = min(1.0, max(0.0, float(member.get("probability", member.get("score", 0.0)))))
            none_prob *= (1.0 - p)
            mass += max(0.0, float(member.get("score", 0.0)))
        subsystems.append({
            "subsystem": name,
            "probability": round(1.0 - none_prob, 4),
            "share": round(mass / total_mass, 4) if total_mass > 0 else 0.0,
            "candidate_files": [m["path"] for m in members],
            "file_count": len(members),
        })
    if outside_probability > 0.0:
        subsystems.append({
            "subsystem": "<outside_index>",
            "probability": round(min(1.0, outside_probability), 4),
            "share": round(outside_probability / total_mass, 4) if total_mass > 0 else 0.0,
            "candidate_files": [],
            "file_count": 0,
        })
    subsystems.sort(key=lambda row: (-row["probability"], -row["share"], row["subsystem"]))
    return subsystems


def ground_from_index(index: Index, revision: str | None, intent: str, *,
                      scope: str = ".", anchors: tuple[str, ...] = (),
                      pool_limit: int = DEFAULT_POOL_LIMIT,
                      exclude_anchors: bool = False,
                      embedder: DenseEmbedder | None = None) -> dict:
    row = index.find(revision)
    scope = repo_path(scope)
    graph = index.graph(row, scope)
    docs = read_documents(index.connection, row["sha"])
    history = CoChangeHistory.from_index(index, row["position"], scope)
    return build_candidate_pool(
        graph, intent, history,
        anchors=anchors, scope=scope, pool_limit=pool_limit,
        exclude_anchors=exclude_anchors, documents=docs, embedder=embedder,
    )
