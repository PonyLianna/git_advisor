"""Composite read-only code navigation: one compact call for definition, graph, blast radius, and tests."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from git_advisor.application.budget import BudgetUnit, fit_units, sanitize_secrets
from git_advisor.application.context_pack import estimate_tokens
from git_advisor.application.federation import cross_repo_impact
from git_advisor.application.freshness import check_index_freshness, read_sources
from git_advisor.core.dependency_paths import adjacency, distances_and_paths
from git_advisor.core.graph import Graph, Node
from git_advisor.core.index import Index, index_identity
from git_advisor.core.snapshots import json_sha256
from git_advisor.core.source import file_uri_path
from git_advisor.domain.contracts import ExploreQuery
from git_advisor.domain.envelope import build_envelope
from git_advisor.domain.notebook import is_notebook_path, parse_notebook, render_virtual_snippet
from git_advisor.domain.normalization import repo_path, words


SCHEMA = "explore-v1"
TARGET_KINDS = frozenset({"function", "class", "orm_model", "router", "application"})
CALL_RELATIONS = frozenset({"CALLS", "REFERENCES", "INHERITS"})
MAX_CALLER_EDGES = 16
MAX_TARGETS = 3
DEFAULT_MAX_TOKENS = 2400
FILE_SYMBOL_RE = re.compile(
    r"^(.+?\.(?:py|pyi|ipynb|ts|tsx|js|jsx|go|rs|java|cpp|cc|cxx|c|h|hpp|cs|rb|php))(?:::|:)(.+)$"
)


def _source_lines(path: str, text: str) -> list[str]:
    if is_notebook_path(path):
        return parse_notebook(text).python_source.splitlines()
    return text.splitlines()


def _edge_source(method: str) -> str:
    lowered = (method or "").casefold()
    if "treesitter" in lowered:
        return "treesitter"
    if lowered == "scip" or lowered.startswith("scip"):
        return "scip"
    return "ast"


def _parse_target(query: str, symbol: str | None, file: str | None) -> tuple[str, str | None, str | None]:
    """Return `(natural_query, symbol, file)`; accepts `path.py:symbol` in either input."""
    natural = (query or "").strip()
    sym = (symbol or "").strip() or None
    fpath = (file or "").strip().replace("\\", "/").lstrip("./") or None
    for raw in (sym, natural if not sym else None):
        if not raw:
            continue
        match = FILE_SYMBOL_RE.match(raw.strip())
        if match:
            fpath = match.group(1).replace("\\", "/").lstrip("./")
            sym = match.group(2).strip()
            if raw is natural:
                natural = ""
            break
    if sym and "::" in sym and fpath is None:
        left, _, right = sym.partition("::")
        if "/" in left or "." in left:
            fpath = left.replace("\\", "/").lstrip("./")
            sym = right.strip() or None
    if not sym and natural:
        if "/" in natural and not " " in natural and Path(natural).suffix:
            fpath = natural.replace("\\", "/").lstrip("./")
            natural = ""
        elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:(?:\.|::)[A-Za-z_][A-Za-z0-9_]*)*", natural):
            sym = natural
            natural = ""
    return natural, sym, fpath


def _score_natural_query(query: str, node: Node, file_filter: str | None) -> float:
    if file_filter and node.path != file_filter and not node.path.endswith("/" + file_filter):
        return -1.0
    name = node.name
    leaf = name.rsplit(".", 1)[-1]
    q = query.casefold()
    score = 0.0
    idents = {item.casefold().strip("_") for item in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query)}
    if len(leaf) >= 3 and re.search(rf"(?<![A-Za-z0-9_]){re.escape(leaf)}(?![A-Za-z0-9_])", query, re.IGNORECASE):
        score += 10.0
    if len(name) >= 3 and re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", query, re.IGNORECASE):
        score += 4.0
    name_parts = {part for part in re.split(r"[^a-z0-9]+", leaf.casefold()) if part}
    for ident in idents:
        if ident and ident in name_parts:
            score += 4.0
        elif ident and (ident in leaf.casefold() or leaf.casefold() in ident):
            score += 2.0
    query_words = set(words(query)) - {"the", "and", "for", "with", "from", "this", "that", "function", "symbol", "code", "where", "find"}
    path_words = set(words(node.path.replace("/", " ")))
    score += 1.2 * len(query_words & (name_parts | path_words))
    if leaf.casefold() == q or name.casefold() == q:
        score += 20.0
    return score


def _find_targets(graph: Graph, *, query: str, symbol: str | None, file: str | None) -> list[Node]:
    candidates = [node for node in graph.nodes.values() if node.kind in TARGET_KINDS]
    if file:
        exact = [node for node in candidates if node.path == file]
        if exact:
            candidates = exact
        else:
            suffix = [node for node in candidates if node.path.endswith("/" + file)]
            if suffix:
                candidates = suffix
    if symbol:
        norm = symbol.replace("::", ".")
        leaf = norm.rsplit(".", 1)[-1]
        exact = [node for node in candidates if node.name == symbol or node.name == norm
                 or node.name.rsplit(".", 1)[-1] == leaf]
        if exact:
            exact.sort(key=lambda node: (node.name != leaf, len(node.name), node.path, node.line))
            return exact[:MAX_TARGETS]
        contains = [node for node in candidates if leaf.casefold() in node.name.casefold()]
        if contains:
            contains.sort(key=lambda node: (len(node.name), node.path, node.line))
            return contains[:MAX_TARGETS]
        return []
    if not query:
        if file:
            candidates.sort(key=lambda node: (node.line, node.path, node.name))
            return candidates[:MAX_TARGETS]
        return []
    scored = [(_score_natural_query(query, node, file), node) for node in candidates]
    ranked = [(score, node) for score, node in scored if score > 0]
    ranked.sort(key=lambda item: (-item[0], len(item[1].name), item[1].path, item[1].line))
    return [node for _score, node in ranked[:MAX_TARGETS]]


def _local_repo_dir(index: Index) -> Path | None:
    settings = index.settings()
    for raw in (settings.get("source_name"), settings.get("source_key")):
        if not raw or str(raw).startswith("remote:"):
            continue
        local = file_uri_path(str(raw))
        candidate = Path(local if local is not None else str(raw)).expanduser()
        if candidate.is_dir():
            return candidate
    return None


def _snippet_sources(index: Index, sha: str, paths: list[str], freshness: dict,
                      local_dir: Path | None) -> dict[str, tuple[str, str]]:
    result: dict[str, tuple[str, str]] = {}
    stale_dirty = set(freshness.get("stale_focus_files") or [])
    current = freshness.get("status") == "current"
    remaining: list[str] = []
    for path in paths:
        text: str | None = None
        if local_dir is not None and (current or path in stale_dirty):
            try:
                text = (local_dir / path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                text = None
        if text is not None:
            result[path] = (text, "working_tree")
        else:
            remaining.append(path)
    if remaining:
        for path, text in read_sources(index, sha, remaining).items():
            result[path] = (text, "revision")
    return result


def _locate_definition_line(lines: list[str], node: Node) -> int | None:
    """Find a symbol's current definition line in a dirty working-tree snippet source."""
    leaf = node.name.rsplit(".", 1)[-1]
    if 1 <= node.line <= len(lines):
        current = lines[node.line - 1]
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(leaf)}(?![A-Za-z0-9_])", current):
            return node.line
    decl = re.compile(
        rf"^\s*(?:async\s+def|def|class|function|func|fn|struct|interface|type|const|let|var)\s+{re.escape(leaf)}(?![A-Za-z0-9_])"
    )
    for number, text in enumerate(lines, 1):
        if decl.search(text):
            return number
    for number, text in enumerate(lines, 1):
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(leaf)}(?![A-Za-z0-9_])", text):
            return number
    return None


def _definition_range(lines: list[str], node: Node, max_lines: int = 22) -> tuple[int, int]:
    if not lines:
        return 1, 1
    start = min(max(1, node.line), len(lines))
    while start > 1 and lines[start - 2].lstrip().startswith("@"):
        start -= 1
    first = lines[start - 1]
    indent = len(first) - len(first.lstrip())
    end = start
    for number in range(start + 1, min(len(lines), start + 40) + 1):
        text = lines[number - 1]
        if text.strip():
            current_indent = len(text) - len(text.lstrip())
            if current_indent <= indent:
                break
        end = number
    if end == start:
        end = min(len(lines), start + 2)
    end = min(end, start + max_lines - 1)
    return start, end


def _make_snippets(targets: tuple[Node, ...], sources: dict[str, tuple[str, str]]) -> list[BudgetUnit]:
    units: list[BudgetUnit] = []
    for node in targets:
        found = sources.get(node.path)
        if not found:
            continue
        text, origin = found
        lines = _source_lines(node.path, text)
        start, end = _definition_range(lines, node)
        if is_notebook_path(node.path):
            rendered = render_virtual_snippet(parse_notebook(text), start, end)
            first_code = next(
                (part.split("\t", 1)[-1] for part in rendered.splitlines() if "\t" in part),
                "",
            )
            full = sanitize_secrets(rendered)
            skeleton = sanitize_secrets(f"{node.path}:{start}-{end}\t{first_code}")
        else:
            numbered = "\n".join(f"{number}\t{lines[number - 1]}" for number in range(start, end + 1))
            full = sanitize_secrets(numbered)
            skeleton = sanitize_secrets(f"{node.path}:{start}-{end}\t{lines[start - 1]}")
        units.append(BudgetUnit(
            id=f"{node.path}:{node.line}:{node.name}",
            full=full,
            skeleton=skeleton,
            group=node.path,
        ))
    return units


def _graph_neighbors(graph: Graph, start_ids: set[str], *, direction: str) -> list[dict[str, Any]]:
    incoming: dict[str, list] = {}
    outgoing: dict[str, list] = {}
    for edge in graph.edges.values():
        if edge.relation not in CALL_RELATIONS:
            continue
        outgoing.setdefault(edge.source, []).append(edge)
        incoming.setdefault(edge.target, []).append(edge)
    results: list[dict[str, Any]] = []
    seen = set(start_ids)
    frontier = set(start_ids)
    for hop in (1, 2):
        next_frontier: set[str] = set()
        for node_id in sorted(frontier):
            edges = incoming.get(node_id, ()) if direction == "callers" else outgoing.get(node_id, ())
            ordered = sorted(edges, key=lambda e: (graph.nodes[e.source if direction == "callers" else e.target].path
                                                   if (e.source if direction == "callers" else e.target) in graph.nodes else "",
                                                   e.line, e.relation))
            for edge in ordered:
                other_id = edge.source if direction == "callers" else edge.target
                if other_id in seen or other_id not in graph.nodes:
                    continue
                other = graph.nodes[other_id]
                seen.add(other_id)
                next_frontier.add(other_id)
                results.append({
                    "hop": hop, "symbol": other.name, "path": other.path,
                    "line": edge.line, "definition_line": other.line,
                    "relation": edge.relation, "method": edge.method,
                    "source": _edge_source(edge.method),
                    "kind": other.kind,
                })
                if len(results) >= MAX_CALLER_EDGES:
                    return results
        frontier = next_frontier
        if not frontier:
            break
    return results


def _blast_radius(index: Index, graph: Graph, target_paths: tuple[str, ...], base: dict,
                  query_text: str) -> dict[str, Any]:
    tracked = {node.path for node in graph.nodes.values() if node.kind == "file"}
    links = adjacency(graph, tracked)
    distances, _predecessors = distances_and_paths(
        links, tuple(target_paths), direction="dependent", max_hops=2,
    )
    anchors = set(target_paths)
    files = [
        {"path": path, "hop": int(distance)}
        for path, distance in sorted(distances.items(), key=lambda item: (item[1], item[0]))
        if path not in anchors
    ][:24]
    subsystems = Counter(path.split("/", 1)[0] for path, distance in distances.items() if distance > 0)
    conformal: dict[str, Any] = {"status": "unavailable"}
    try:
        from git_advisor.application.advise import _blast_radius_calibration
        from git_advisor.application.outcomes import load_or_mine

        mined = load_or_mine(index, ".", base["sha"], horizon=10)
        calibration, _median = _blast_radius_calibration(mined, query_text)
        conformal = {
            key: calibration.get(key)
            for key in ("status", "movement_probability", "size_point_estimate", "size_interval",
                        "max_neighbor_similarity", "fit_cases", "fit_movers")
            if calibration.get(key) is not None
        }
    except Exception as exc:
        conformal = {"status": "unavailable", "reason": str(exc)[:120]}
    return {
        "files": files,
        "subsystems": dict(subsystems.most_common(6)),
        "conformal_ci": conformal,
    }


def _minimal_tests(index: Index, *, touched_files: tuple[str, ...], touched_symbols: tuple[str, ...],
                   intent: str, base: dict, scope: str, graph: Graph) -> tuple[list[dict[str, Any]], list[str], str]:
    try:
        from git_advisor.application.test_selector import build_test_command, select_tests

        result = select_tests(
            index, touched_files=touched_files, touched_symbols=touched_symbols,
            intent=intent, revision=base["sha"], scope=scope, limit=3, sources={}, graph=graph,
        )
        selected_results = list(result.get("selected_tests", [])[:3])
        if touched_symbols:
            from git_advisor.application.test_selector import is_runnable_test_file
            from git_advisor.domain.normalization import words

            symbol_tokens = {
                token for symbol in touched_symbols
                for token in words(symbol.rsplit(".", 1)[-1])
                if len(token) >= 3
            }
            if symbol_tokens:
                names_by_path: dict[str, set[str]] = {}
                for node in graph.nodes.values():
                    if node.kind in {"function", "class"} and is_runnable_test_file(node.path):
                        names_by_path.setdefault(node.path, set()).update(
                            words(node.name.rsplit(".", 1)[-1])
                        )
                matches = {
                    path: symbol_tokens & tokens
                    for path, tokens in names_by_path.items()
                }
                matches = {
                    path: tokens for path, tokens in matches.items()
                    if len(tokens) >= min(2, len(symbol_tokens))
                }
                if matches:
                    by_path = {item["path"]: item for item in selected_results}
                    for path, tokens in sorted(matches.items(), key=lambda item: (-len(item[1]), item[0])):
                        if path not in by_path:
                            by_path[path] = {
                                "path": path,
                                "score": round(0.30 + 0.05 * len(tokens), 4),
                                "reasons": [f"test_name_tokens:{','.join(sorted(tokens)[:3])}"],
                                "signals": {"path": 0.0, "dependency": 0.0, "cochange": 0.0,
                                            "symbol_tokens": round(min(1.0, len(tokens) / 2.0), 4)},
                            }
                    ranked = list(by_path.values())
                    ranked.sort(key=lambda item: (
                        0 if item["path"] in matches else 1,
                        -item["score"],
                        item["path"],
                    ))
                    selected_results = ranked[:3]
        selected = [
            {"path": item["path"], "score": item["score"], "reasons": item["reasons"][:3]}
            for item in selected_results[:3]
        ]
        command = build_test_command([item["path"] for item in selected])
        return selected, command, "test_selector"
    except Exception as exc:
        return [], [], f"unavailable: {str(exc)[:80]}"


def _encoded_tokens(payload: dict[str, Any]) -> int:
    return estimate_tokens(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _fit_payload(core: dict[str, Any], units: list[BudgetUnit], max_tokens: int,
                 snippet_meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    payload = dict(core)
    payload["snippets"] = []
    core_tokens = _encoded_tokens(payload)
    remaining = max(0, max_tokens - core_tokens - 140)
    allowance = remaining
    if units and max_tokens >= 600:
        allowance = max(remaining, min(360, max_tokens // 3))
    fitted = fit_units(units, allowance) if units and allowance > 20 else {
        "items": [], "tokens": 0, "max_tokens": allowance, "truncation": None,
    }
    snippets = []
    for item in fitted["items"]:
        if item["level"] == "dropped" or not item["text"]:
            continue
        meta = snippet_meta.get(item["id"], {})
        entry = {"path": meta.get("path", item["id"].split(":", 1)[0]),
                 "text": item["text"], "level": item["level"]}
        entry.update({k: v for k, v in meta.items() if k != "path"})
        snippets.append(entry)
    payload["snippets"] = snippets
    payload["truncation"] = fitted["truncation"]
    payload["token_budget"] = {"max_tokens": max_tokens, "mode": "compact"}
    _trim_once_until(payload, max_tokens)
    return payload


def _trim_once(payload: dict[str, Any]) -> bool:
    """Remove one lowest-value item/tail so a compact payload can meet max_tokens."""
    if payload.get("callers"):
        payload["callers"] = payload["callers"][:-1]
        return True
    if payload.get("callees"):
        payload["callees"] = payload["callees"][:-1]
        return True
    cross = payload.get("cross_repo")
    if isinstance(cross, dict) and cross.get("repos"):
        repo = cross["repos"][-1]
        if isinstance(repo.get("affected"), list) and len(repo["affected"]) > 1:
            repo["affected"] = repo["affected"][:-1]
            if repo.get("affected_files"):
                repo["affected_files"] = repo["affected_files"][:-1]
            return True
        cross["repos"] = cross["repos"][:-1]
        return True
    if payload.get("minimal_tests"):
        payload["minimal_tests"] = payload["minimal_tests"][:-1]
        return True
    blast = payload.get("blast_radius")
    if isinstance(blast, dict) and blast.get("files"):
        blast["files"] = blast["files"][:-1]
        return True
    if payload.get("snippets"):
        payload["snippets"] = payload["snippets"][:-1]
        return True
    if len(payload.get("targets", [])) > 1:
        payload["targets"] = payload["targets"][:-1]
        return True
    return False


def _trim_once_until(payload: dict[str, Any], max_tokens: int) -> None:
    payload["token_budget"]["tokens_est"] = 0
    for _ in range(160):
        payload["packet_sha256"] = json_sha256({k: v for k, v in payload.items() if k != "packet_sha256"})
        tokens = _encoded_tokens(payload)
        payload["token_budget"]["tokens_est"] = tokens
        if tokens <= max_tokens:
            return
        if not _trim_once(payload):
            payload["token_budget"]["tokens_est"] = _encoded_tokens(payload)
            return


def explore(index: Index, *, query: str = "", symbol: str | None = None, file: str | None = None,
            revision: str | None = None, scope: str = ".", max_tokens: int = DEFAULT_MAX_TOKENS,
            databases: tuple[str, ...] | list[str] = (), workspace: str | None = None,
            primary_database: Path | None = None) -> dict[str, Any]:
    """Single-call code navigation package (definition snippets + graph + blast radius + test hints)."""
    contract = ExploreQuery(
        query=query or "", symbol=symbol, file=file, revision=revision, scope=scope,
        max_tokens=max_tokens, databases=tuple(databases or ()), workspace=workspace,
    )
    natural, wanted_symbol, wanted_file = _parse_target(contract.query, contract.symbol, contract.file)
    if not natural and not wanted_symbol and not wanted_file:
        raise ValueError("Provide `query`, `symbol`, or `file`/`file:symbol` to explore.")
    scope_norm = repo_path(contract.scope)
    base = index.find(contract.revision)
    graph = index.graph(base, None if scope_norm == "." else scope_norm)
    targets = tuple(_find_targets(graph, query=natural, symbol=wanted_symbol, file=wanted_file))
    if not targets:
        raise ValueError(f"No indexed symbol matched {wanted_symbol or wanted_file or natural!r}.")

    target_paths = tuple(dict.fromkeys(node.path for node in targets))
    freshness = check_index_freshness(index, set(target_paths), cwd=Path.cwd())
    local_dir = _local_repo_dir(index)
    sources = _snippet_sources(index, str(base["sha"]), list(target_paths), freshness, local_dir)
    effective_targets: list[Node] = []
    fallback_paths: list[str] = []
    for node in targets:
        text, origin = sources.get(node.path, ("", ""))
        if origin == "working_tree":
            located = _locate_definition_line(_source_lines(node.path, text), node)
            if located is not None:
                effective_targets.append(Node(node.id, node.kind, node.name, node.path, located))
                continue
            fallback_paths.append(node.path)
        effective_targets.append(node)
    if fallback_paths:
        revisions = read_sources(index, str(base["sha"]), fallback_paths)
        for path, text in revisions.items():
            sources[path] = (text, "revision")
    targets = tuple(effective_targets)
    target_paths = tuple(dict.fromkeys(node.path for node in targets))
    units = _make_snippets(targets, sources)
    query_text = wanted_symbol or natural or wanted_file or ""
    callers = _graph_neighbors(graph, {node.id for node in targets}, direction="callers")
    callees = _graph_neighbors(graph, {node.id for node in targets}, direction="callees")
    blast = _blast_radius(index, graph, target_paths, base, query_text)
    symbols = tuple(dict.fromkeys(node.name.rsplit(".", 1)[-1] for node in targets))
    tests, test_command, test_source = _minimal_tests(
        index, touched_files=target_paths, touched_symbols=symbols,
        intent=natural, base=base, scope=scope_norm, graph=graph,
    )
    target_payload = [
        {"symbol": node.name, "path": node.path, "line": node.line, "kind": node.kind}
        for node in targets
    ]
    # Attach per-snippet metadata (path/range/source) while retaining numbered verbatim text.
    snippet_meta: dict[str, dict[str, Any]] = {}
    for node in targets:
        if node.path in sources:
            text, origin = sources[node.path]
            start, end = _definition_range(_source_lines(node.path, text), node)
            meta: dict[str, Any] = {
                "path": node.path, "symbol": node.name, "start_line": start,
                "end_line": end, "source": origin,
            }
            if is_notebook_path(node.path):
                mapped = parse_notebook(text).line_map.get(start)
                if mapped is not None:
                    meta["cell"] = mapped[0]
            snippet_meta[f"{node.path}:{node.line}:{node.name}"] = meta
    core: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base": str(base["sha"])[:12],
        "query": query_text,
        "targets": target_payload,
        "callers": callers,
        "callees": callees,
        "blast_radius": blast,
        "minimal_tests": tests,
        "recommended_test_command": test_command,
        "freshness": {key: value for key, value in freshness.items() if value not in (None, [], {}, 0) or key == "status"},
    }
    if test_source != "test_selector":
        core["tests_status"] = test_source
    cross = cross_repo_impact(
        primary_database=primary_database, primary_settings=index.settings(),
        changed_files=target_paths, changed_symbols=symbols,
        databases=contract.databases, workspace=contract.workspace,
    )
    if cross is not None:
        core["cross_repo"] = cross
    payload = _fit_payload(core, units, contract.max_tokens, snippet_meta)
    payload["envelope"] = build_envelope(
        confidence_gate={"status": "confident" if sources else "caution",
                         "reasons": [] if sources else ["no_source_snippet"]},
        grounding_confidence="high" if targets else "none",
        problem_risk=None,
        coverage_gaps=0 if sources else 1,
        truncation=payload.get("truncation"),
        freshness=freshness,
    )
    _trim_once_until(payload, contract.max_tokens)
    return payload

# --- application service facade ---

from typing import Any as _Any

from git_advisor.application.base import DomainService


class ExploreService(DomainService):
    def explore(self, *, query: str = "", symbol: str | None = None, file: str | None = None,
                revision: str | None = None, scope: str = ".", max_tokens: int = DEFAULT_MAX_TOKENS,
                databases: tuple[str, ...] = (), workspace: str | None = None) -> dict[str, _Any]:
        with self.uow_factory() as uow:
            primary = getattr(uow, "database", None)
            return explore(
                uow.index,  # type: ignore[arg-type]
                query=query, symbol=symbol, file=file, revision=revision, scope=scope,
                max_tokens=max_tokens, databases=databases, workspace=workspace,
                primary_database=primary,
            )
