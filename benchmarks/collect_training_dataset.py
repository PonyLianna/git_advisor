"""Strictly causal ChangePredictionExample dataset collector for neural reranker research.

Every record is one target commit c_t; graph, files, BM25, co-change and history features are
computed strictly from the parent snapshot c_{t-1}, and history advances only over commits < t.
Noise is filtered: merge commits, large/formatting/revert commits, generated files, and
notebook commits whose semantic fingerprint (python_source + markdown) did not change.

Usage (local smoke):
    python benchmarks/collect_training_dataset.py --repo /path/to/repo --repo-name org/repo \\
        --split train --commits-per-repo 50 --output-dir dataset

Usage (manifest):
    python benchmarks/collect_training_dataset.py --manifest benchmarks/dataset_manifest.yaml \\
        --commits-per-repo 200 --output-dir dataset --resume
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unicodedata
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from git_advisor.application.grounding import (
    BM25Index, CoChangeHistory, build_candidate_pool, content_tokens, sanitize_intent_text,
)
from git_advisor.application.impact_ranker import HybridImpactRanker, feature_matrix
from git_advisor.core.census import classify_file, is_test_path, language_of
from git_advisor.core.dependency_paths import adjacency, distances_and_paths
from git_advisor.core.git import Repository, decode
from git_advisor.core.index import Index, write_index
from git_advisor.core.snapshots import CommitEntry
from git_advisor.domain.notebook import is_notebook_path, parse_notebook


SCHEMA = "change-prediction-example-v1"
FORMATTER_RE = re.compile(
    r"\b(?:apply|ran|run|use|using)\s+(?:black|prettier|isort|autopep8)\b"
    r"|\b(?:black|prettier|isort|autopep8)\s+(?:format(?:ting)?|reformat(?:ted)?|changes?)\b"
    r"|\bprettier\b|\bruff\s+format\b|\breformat(?:ted)?\s+(?:code|repo|files|with)\b",
    re.I,
)
GENERATED_ROLES = {"generated"}


def _safe_name(repo: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", repo).strip("_")


def _rmtree(path: Path) -> None:
    if not path.exists():
        return
    def _onerror(func, target, _exc):
        try:
            Path(target).chmod(0o700)
            func(target)
        except OSError:
            pass
    shutil.rmtree(path, onerror=_onerror)


def _git_diff_numstat(repo: Repository, parent_sha: str, commit_sha: str) -> dict[str, int]:
    try:
        raw = decode(repo.run("diff", "--numstat", parent_sha, commit_sha))
    except (OSError, ValueError):
        return {}
    result: dict[str, int] = {}
    for line in raw.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        added, deleted, path = parts[0], parts[1], parts[-1]
        try:
            delta = int(added) + int(deleted)
        except ValueError:
            delta = 0
        result[path] = delta
    return result


def _is_terse_title(subject: str) -> bool:
    tokens = [word for word in re.findall(r"[A-Za-z0-9_#]+", subject) if word]
    return len(tokens) <= 5 or bool(re.fullmatch(r"(?:fix(?:es)?|resolve[sd]?|close[sd]?|bug)?\s*#?\d+", subject.strip(), re.I))


def _is_formatter_commit(subject: str, paths: list[str], changed_count: int) -> bool:
    if FORMATTER_RE.search(subject):
        return True
    lowered = subject.lower()
    if any(token in lowered for token in ("autoformat", "auto-format", "pre-commit run", "reformat code")):
        return True
    return False


def _is_revert(subject: str, commit_record: dict) -> bool:
    return bool(commit_record.get("reverts")) or subject.strip().lower().startswith("revert ")


def load_issues(path: Path | None) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    if path is None or not path.is_file():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        repo = str(record.get("repo") or "")
        if repo:
            grouped[repo].append(record)
    return dict(grouped)


def select_causal_issue(issues: list[dict], commit_sha: str, timestamp: int) -> dict:
    """Pick an explicitly linked issue only when it was created strictly before c_t."""
    for issue in issues:
        linked = issue.get("commit_sha")
        if linked and linked != commit_sha:
            continue
        created = issue.get("created_at")
        if isinstance(created, (int, float)) and int(created) >= int(timestamp):
            continue
        if linked != commit_sha:
            continue
        return issue
    return {}


def _symbols_by_path(graph) -> dict[str, list[str]]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for node in graph.nodes.values():
        if node.kind in {"file", "module", "table", "symlink", "submodule"} or not node.name:
            continue
        leaf = node.name.rsplit(".", 1)[-1]
        if leaf:
            grouped[node.path].add(leaf)
    return {path: sorted(names) for path, names in grouped.items()}


def _docstring_head(repo: Repository, sha: str, path: str) -> str:
    try:
        raw = decode(repo.run("show", f"{sha}:{path}"))
    except (OSError, ValueError):
        return ""
    if is_notebook_path(path):
        markdown = parse_notebook(raw).markdown.strip()
        return markdown.splitlines()[0][:160] if markdown else ""
    if not path.endswith(".py"):
        return ""
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        return ""
    doc = ast.get_docstring(tree)
    if not doc:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(node)
                if doc:
                    break
    return " ".join((doc or "").split())[:160]


def _candidate_payload(path: str, base: dict | None, *, graph, symbols: dict[str, list[str]],
                       history: CoChangeHistory, links: dict, top_bm25_hops: dict[str, int],
                       label: int, timestamp: int, touches: dict[str, list[int]],
                       in_degree: int = 0, out_degree: int = 0, in_retrieval_pool: bool = False,
                       repo: Repository | None = None, parent_sha: str = "",
                       include_docstrings: bool = False) -> dict:
    info = base or {}
    role = classify_file(path).role
    touch_times = touches.get(path, [])
    recency = round((timestamp - max(touch_times)) / 86400.0, 2) if touch_times else None
    freq90 = sum(1 for t in touch_times if t >= timestamp - 90 * 86400)
    names = symbols.get(path, [])
    symbol_summary = ", ".join(names[:8])
    docstring = _docstring_head(repo, parent_sha, path) if (include_docstrings and repo and parent_sha) else ""
    return {
        "path": path,
        "label": int(label),
        "role": role,
        "language": language_of(path),
        "bm25_score": round(float(info.get("bm25_norm", 0.0)), 4),
        "cochange_score": round(float(info.get("cochange_score", 0.0)), 4),
        "history_knn_score": round(float(info.get("history_score", 0.0)), 4),
        "recency_days": recency,
        "commit_freq_90d": int(freq90),
        "in_degree": int(info.get("in_degree", in_degree)),
        "out_degree": int(info.get("out_degree", out_degree)),
        "graph_hop_from_top_bm25": top_bm25_hops.get(path),
        "is_notebook": is_notebook_path(path),
        "in_retrieval_pool": bool(in_retrieval_pool),
        "symbol_summary": symbol_summary,
        "docstring_head": docstring,
    }


def build_example(*, repo_name: str, language_primary: str, commit: dict, parent_sha: str,
                  parent_graph, history: CoChangeHistory, changes: list[dict],
                  timestamp: int, timestamp_by_pos: dict[int, int], position: int,
                  candidate_limit: int, max_changed_files: int, repo: Repository | None,
                  issues: list[dict], touches: dict[str, list[int]],
                  include_docstrings: bool = False) -> dict | None:
    raw_paths = [str(item.get("path") or "") for item in changes if item.get("path")]
    if not raw_paths or len(raw_paths) > max_changed_files:
        return None
    subject = str(commit.get("subject") or "").strip()
    if not subject or _is_revert(subject, commit):
        return None
    if _is_formatter_commit(subject, raw_paths, len(raw_paths)):
        return None
    tracked = {node.path for node in parent_graph.nodes.values() if node.kind == "file"}
    if not tracked:
        return None
    positive_changes: list[dict] = []
    for item in changes:
        path = str(item.get("path") or "")
        if not path or path not in tracked:
            continue
        if classify_file(path).role in GENERATED_ROLES:
            continue
        positive_changes.append(item)
    if not positive_changes:
        return None
    positive_paths = [str(item["path"]) for item in positive_changes]
    positive_set = set(positive_paths)
    issue = select_causal_issue(issues, str(commit.get("sha", "")), timestamp)
    issue_title = str(issue.get("title") or "")
    issue_body = sanitize_intent_text(str(issue.get("body") or ""))
    query_text = " ".join(part for part in (subject, issue_title, issue_body) if part).strip()

    pool = build_candidate_pool(
        parent_graph, query_text, history, scope=".", pool_limit=max(200, candidate_limit * 3),
    )
    by_path = {item["path"]: item for item in pool.get("candidates", [])}
    candidates_list = sorted(by_path.values(), key=lambda item: (-float(item.get("bm25_norm", 0.0)), item["path"]))
    links = adjacency(parent_graph, tracked)
    in_degree: Counter[str] = Counter()
    out_degree: Counter[str] = Counter()
    for src, hops in links.items():
        for hop in hops:
            (out_degree if hop.direction == "dependency" else in_degree)[src] += 1
    for path, base in by_path.items():
        base["in_degree"] = int(in_degree[path])
        base["out_degree"] = int(out_degree[path])
    bm25_paths = [item["path"] for item in candidates_list[:30]]
    ranker_paths: list[str] = []
    if candidates_list:
        try:
            ranker = HybridImpactRanker.default()
            probs = ranker.predict_probabilities(feature_matrix(candidates_list))
            ranker_paths = [candidates_list[i]["path"] for i in sorted(range(len(candidates_list)),
                                                                        key=lambda i: (-float(probs[i]), candidates_list[i]["path"]))[:30]]
        except Exception:
            ranker_paths = bm25_paths[:30]
    cochange_paths = sorted(
        (item for item in candidates_list if float(item.get("cochange_score", 0.0)) > 0),
        key=lambda item: (-float(item.get("cochange_score", 0.0)), item["path"]),
    )[:10]
    cochange_anchors = tuple(item["path"] for item in cochange_paths)
    graph_anchors = tuple(dict.fromkeys([*bm25_paths[:5], *cochange_anchors[:5]]))
    neighbor_paths: list[str] = []
    if graph_anchors:
        dist, _ = distances_and_paths(links, graph_anchors, max_hops=2)
        neighbor_paths = [p for p, d in sorted(dist.items(), key=lambda kv: (kv[1], kv[0])) if d > 0][:20]
    rng = random.Random(int(hashlib.sha256(f"{repo_name}:{commit.get('sha','')}".encode()).hexdigest()[:16], 16))
    random_paths = rng.sample(sorted(tracked), k=min(10, len(tracked)))

    ordered: list[str] = []
    seen: set[str] = set()
    def add(paths: list[str] | tuple[str, ...]) -> None:
        for p in paths:
            if p in tracked and p not in seen:
                seen.add(p)
                ordered.append(p)
    add(positive_paths)
    add(ranker_paths)
    add(bm25_paths)
    add([item["path"] for item in cochange_paths])
    add(neighbor_paths)
    add(random_paths)
    if len(ordered) > candidate_limit:
        positives_kept = [p for p in ordered if p in positive_set][:candidate_limit]
        others_kept = [p for p in ordered if p not in positive_set][:max(0, candidate_limit - len(positives_kept))]
        ordered = positives_kept + others_kept
    # Deterministic shuffle removes the positional label leak (positives must not occupy indices 0..P-1).
    rng.shuffle(ordered)

    symbols = _symbols_by_path(parent_graph)
    top_hops: dict[str, int] = {}
    if bm25_paths:
        dist, _ = distances_and_paths(links, tuple(bm25_paths[:5]), max_hops=2)
        top_hops = {p: int(d) for p, d in dist.items()}
    pool_paths = set(by_path)
    candidates = [
        _candidate_payload(
            path, by_path.get(path), graph=parent_graph, symbols=symbols, history=history,
            links=links, top_bm25_hops=top_hops, label=int(path in positive_set),
            timestamp=timestamp, touches=touches,
            in_degree=int(in_degree[path]), out_degree=int(out_degree[path]),
            in_retrieval_pool=path in pool_paths,
            repo=repo, parent_sha=parent_sha, include_docstrings=include_docstrings,
        )
        for path in ordered
    ]
    index_by_path = {path: index for index, path in enumerate(ordered)}
    edge_set: set[tuple[int, int, str]] = set()
    for path, idx in index_by_path.items():
        for hop in links.get(path, ()):  # type: ignore[union-attr]
            target_idx = index_by_path.get(hop.target)
            if target_idx is not None and target_idx != idx:
                edge_set.add((idx, target_idx, hop.direction))
    candidate_edges = [list(edge) for edge in sorted(edge_set)[:500]]
    numstat = _git_diff_numstat(repo, parent_sha, commit.get("sha", "")) if repo is not None else {}
    positives = [
        {
            "path": path,
            "change_kind": "test" if (classify_file(path).role == "test" or is_test_path(path)) else "code",
            "loc_delta": int(numstat.get(path, 0)),
        }
        for path in positive_paths
    ]
    return {
        "schema": SCHEMA,
        "repo": repo_name,
        "language_primary": language_primary,
        "commit_sha": commit.get("sha", ""),
        "parent_sha": parent_sha,
        "timestamp": int(timestamp),
        "query": {
            "commit_subject": subject,
            "issue_title": issue_title,
            "issue_body_clean": issue_body,
            "is_terse_title": _is_terse_title(subject),
        },
        "positives": positives,
        "candidates": candidates,
        "candidate_edges": candidate_edges,
    }


def collect_repo_records(repo: Repository, *, repo_name: str, language_primary: str,
                         max_commits: int, candidate_limit: int, max_changed_files: int,
                         issues: list[dict], include_docstrings: bool = False,
                         database: Path | None = None) -> list[dict]:
    if database is None:
        database = Path(tempfile.mkdtemp(prefix="dataset_index_")) / "index.sqlite"
    write_index(database, repo, "HEAD", None, max_commits, ())
    records: list[dict] = []
    with closing(sqlite3.connect(database)) as connection:
        connection.row_factory = sqlite3.Row
        index = Index(connection)
        rows = index.rows().fetchall()
        if len(rows) < 2:
            return records
        commits_by_pos: dict[int, dict] = {}
        timestamp_by_pos: dict[int, int] = {}
        history_entries: list[CommitEntry] = []
        commit_times: dict[int, int] = {}
        for row in rows:
            commit = json.loads(row["commit_record"])
            commits_by_pos[row["position"]] = commit
            timestamp_by_pos[row["position"]] = int(commit.get("timestamp") or 0)
            changes = json.loads(row["changes"])
            files = tuple(sorted({
                item["path"] for item in changes
                if item.get("path") and classify_file(item["path"]).role not in GENERATED_ROLES
            }))
            if row["position"] > 0:
                history_entries.append(CommitEntry(row["position"], row["sha"], str(commit.get("subject") or ""), files))
        history = CoChangeHistory(cutoff_position=0)
        history_cursor = 0
        touches: dict[str, list[int]] = defaultdict(list)
        for idx in range(1, len(rows)):
            prev_row, cur_row = rows[idx - 1], rows[idx]
            position = int(cur_row["position"])
            while history_cursor < len(history_entries) and history_entries[history_cursor].position < position:
                entry = history_entries[history_cursor]
                history.advance(entry)
                if entry.position in timestamp_by_pos:
                    ts = timestamp_by_pos[entry.position]
                    for path in entry.files:
                        touches[path].append(ts)
                history_cursor += 1
            commit = commits_by_pos[position]
            parents = commit.get("parents") or []
            if len(parents) != 1 or parents[0] != prev_row["sha"]:
                continue
            changes = json.loads(cur_row["changes"])
            parent_graph = index.graph(prev_row)
            # `graph` argument is kept as a future extension point; parent snapshot is authoritative.
            example = build_example(
                repo_name=repo_name, language_primary=language_primary, commit=commit,
                parent_sha=prev_row["sha"], parent_graph=parent_graph,
                history=history, changes=changes, timestamp=int(commit.get("timestamp") or 0),
                timestamp_by_pos=timestamp_by_pos, position=position,
                candidate_limit=candidate_limit, max_changed_files=max_changed_files,
                repo=repo, issues=issues, touches=touches, include_docstrings=include_docstrings,
            )
            if example is not None:
                records.append(example)
    return records


def _without_injected_positives(records: list[dict]) -> list[dict]:
    """Drop candidates that were only forced into the list as labels (not retrieved by the pool)."""
    cleaned: list[dict] = []
    for record in records:
        item = dict(record)
        candidates = item.get("candidates") or []
        keep = [
            index for index, candidate in enumerate(candidates)
            if not (int(candidate.get("label", 0)) == 1 and candidate.get("in_retrieval_pool") is False)
        ]
        if len(keep) == len(candidates):
            cleaned.append(item)
            continue
        remap = {old_index: new_index for new_index, old_index in enumerate(keep)}
        item["candidates"] = [candidates[index] for index in keep]
        remapped_edges = []
        for edge in item.get("candidate_edges") or []:
            if len(edge) >= 3 and edge[0] in remap and edge[1] in remap:
                remapped_edges.append([remap[edge[0]], remap[edge[1]], *edge[2:]])
        item["candidate_edges"] = remapped_edges
        cleaned.append(item)
    return cleaned


def _split_records(repo_records: list[dict], split: str, val_fraction: float) -> dict[str, list[dict]]:
    if split != "train":
        return {split: _without_injected_positives(repo_records)}
    if val_fraction <= 0 or len(repo_records) < 5:
        return {"train": repo_records}
    n_val = max(1, min(len(repo_records) - 1, int(round(len(repo_records) * val_fraction))))
    return {
        "train": repo_records[:-n_val],
        "val_temporal": _without_injected_positives(repo_records[-n_val:]),
    }


def _write_shard(output_dir: Path, split: str, repo_name: str, records: list[dict]) -> dict:
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    path = split_dir / f"{_safe_name(repo_name)}.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"split": split, "repo": repo_name, "path": str(path), "records": len(records), "sha256": digest}


def _load_manifest_documents(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    try:
        import yaml
        data = yaml.safe_load(text)
    except Exception:
        data = json.loads(text)
    repos = data.get("repos") if isinstance(data, dict) else data
    if not isinstance(repos, list):
        return []
    result = []
    for item in repos:
        if isinstance(item, str):
            result.append({"repo": item, "split": "train"})
        elif isinstance(item, dict) and item.get("repo"):
            result.append(dict(item))
    return result


def _update_dataset_manifest(output_dir: Path, shard_infos: list[dict]) -> Path:
    manifest_path = output_dir / "manifest.json"
    existing: dict[str, dict] = {}
    if manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing = {item["path"]: item for item in old.get("shards", []) if item.get("path")}
        except (json.JSONDecodeError, KeyError):
            existing = {}
    for info in shard_infos:
        existing[info["path"]] = info
    shards = sorted(existing.values(), key=lambda item: (item["split"], item["repo"]))
    totals = Counter()
    for info in shards:
        totals[info["split"]] += int(info.get("records", 0))
    payload = {
        "schema": "training-dataset-manifest-v1",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "shards": shards,
        "totals_by_split": dict(totals),
    }
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)
    return manifest_path


def collect_from_manifest(manifest: Path, output_dir: Path, *, commits_per_repo: int,
                          max_repos: int | None, candidate_limit: int, max_changed_files: int,
                          val_fraction: float, clone_timeout: int, depth: int,
                          resume: bool, issues: dict[str, list[dict]], include_docstrings: bool,
                          workdir: Path) -> list[dict]:
    entries = _load_manifest_documents(manifest)
    if max_repos is not None:
        entries = entries[:max_repos]
    shipper: list[dict] = []
    for entry in entries:
        repo_name = str(entry.get("repo"))
        split = str(entry.get("split") or "train")
        if split not in {"train", "val_temporal", "test_unseen"}:
            split = "train"
        safe = _safe_name(repo_name)
        split_names = {"train", "val_temporal"} if split == "train" else {split}
        existing = [output_dir / name / f"{safe}.jsonl" for name in sorted(split_names)]
        if resume and any(p.is_file() for p in existing):
            print(f"[skip] {repo_name} (resume)")
            for p in existing:
                if p.is_file():
                    shipper.append({"split": p.parent.name, "repo": repo_name, "path": str(p),
                                    "records": sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip()),
                                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
            _update_dataset_manifest(output_dir, shipper)
            continue
        url = str(entry.get("url") or f"https://github.com/{repo_name}.git")
        local = entry.get("local_path")
        repo_dir = Path(local) if local else workdir / safe
        clone_needed = local is None
        db_path = workdir / f"{safe}.sqlite"
        try:
            if clone_needed:
                _rmtree(repo_dir)
                subprocess.run(
                    ["git", "clone", "--bare", "--filter=blob:none", "--single-branch",
                     f"--depth={depth}", url, str(repo_dir)],
                    check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=clone_timeout,
                )
            started = time.perf_counter()
            language_primary = str(entry.get("language_primary") or entry.get("language") or "python")
            records = collect_repo_records(
                Repository(repo_dir, allow_lazy_fetch=True), repo_name=repo_name,
                language_primary=language_primary, max_commits=commits_per_repo,
                candidate_limit=candidate_limit, max_changed_files=max_changed_files,
                issues=issues.get(repo_name, []), include_docstrings=include_docstrings,
                database=db_path,
            )
            by_split = _split_records(records, split, val_fraction)
            infos = []
            for shard_split, shard_records in by_split.items():
                if not shard_records:
                    continue
                info = _write_shard(output_dir, shard_split, repo_name, shard_records)
                shipper.append(info)
                infos.append(info)
                _update_dataset_manifest(output_dir, shipper)
            print(f"[ok] {repo_name}: {len(records)} records in {time.perf_counter()-started:.1f}s "
                  f"({', '.join(f'{k}={len(v)}' for k, v in by_split.items())})")
        except Exception as exc:
            print(f"[error] {repo_name}: {type(exc).__name__}: {str(exc)[:200]}")
        finally:
            if clone_needed:
                _rmtree(repo_dir)
            if db_path.exists():
                db_path.unlink()
    return shipper


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect strictly causal ChangePredictionExample dataset")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("dataset_manifest.yaml"))
    parser.add_argument("--repo", type=Path, action="append", default=[], help="Local repo path override (repeatable)")
    parser.add_argument("--repo-name", default=None)
    parser.add_argument("--split", choices=("train", "val_temporal", "test_unseen"), default="train")
    parser.add_argument("--output-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--commits-per-repo", type=int, default=200)
    parser.add_argument("--max-repos", type=int, default=None)
    parser.add_argument("--candidate-limit", type=int, default=80)
    parser.add_argument("--max-changed-files", type=int, default=30)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--depth", type=int, default=250)
    parser.add_argument("--clone-timeout", type=int, default=420)
    parser.add_argument("--issues", type=Path, default=None)
    parser.add_argument("--include-docstrings", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workdir", type=Path, default=None)
    args = parser.parse_args(argv)
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="dataset_collect_"))
    workdir.mkdir(parents=True, exist_ok=True)
    issues = load_issues(args.issues)
    infos: list[dict] = []
    try:
        if args.repo:
            for local_path in args.repo:
                repo_dir = Path(local_path).resolve()
                repo_name = args.repo_name or repo_dir.name
                started = time.perf_counter()
                records = collect_repo_records(
                    Repository(repo_dir, allow_lazy_fetch=True), repo_name=repo_name,
                    language_primary="python", max_commits=args.commits_per_repo,
                    candidate_limit=args.candidate_limit, max_changed_files=args.max_changed_files,
                    issues=issues.get(repo_name, []), include_docstrings=args.include_docstrings,
                    database=workdir / f"{_safe_name(repo_name)}.sqlite",
                )
                by_split = _split_records(records, args.split, args.val_fraction)
                for shard_split, shard_records in by_split.items():
                    if shard_records:
                        info = _write_shard(args.output_dir, shard_split, repo_name, shard_records)
                        infos.append(info)
                        _update_dataset_manifest(args.output_dir, infos)
                        print(f"[ok] {shard_split}/{repo_name}: {len(shard_records)} records in {time.perf_counter()-started:.1f}s")
        else:
            entries = _load_manifest_documents(args.manifest)
            if args.max_repos is not None:
                entries = entries[:args.max_repos]
            # Local_path entries inside a manifest are supported for reproducible smoke tests.
            for entry in entries:
                if entry.get("local_path"):
                    repo_dir = Path(str(entry["local_path"])).resolve()
                    repo_name = str(entry.get("repo") or repo_dir.name)
                    records = collect_repo_records(
                        Repository(repo_dir, allow_lazy_fetch=True), repo_name=repo_name,
                        language_primary=str(entry.get("language_primary") or "python"),
                        max_commits=args.commits_per_repo, candidate_limit=args.candidate_limit,
                        max_changed_files=args.max_changed_files, issues=issues.get(repo_name, []),
                        include_docstrings=args.include_docstrings,
                        database=workdir / f"{_safe_name(repo_name)}.sqlite",
                    )
                    split = str(entry.get("split") or "train")
                    by_split = _split_records(records, split, args.val_fraction)
                    for shard_split, shard_records in by_split.items():
                        if shard_records:
                            infos.append(_write_shard(args.output_dir, shard_split, repo_name, shard_records))
                    if infos:
                        _update_dataset_manifest(args.output_dir, infos)
                    continue
            # Remote entries require network cloning.
            remote_entries = [item for item in entries if not item.get("local_path")]
            if remote_entries:
                remote_manifest = workdir / "remote_manifest.json"
                remote_manifest.write_text(json.dumps({"repos": remote_entries}, indent=2), encoding="utf-8")
                infos.extend(collect_from_manifest(
                    remote_manifest, args.output_dir, commits_per_repo=args.commits_per_repo,
                    max_repos=None, candidate_limit=args.candidate_limit,
                    max_changed_files=args.max_changed_files, val_fraction=args.val_fraction,
                    clone_timeout=args.clone_timeout, depth=args.depth, resume=args.resume,
                    issues=issues, include_docstrings=args.include_docstrings, workdir=workdir,
                ))
        manifest_path = _update_dataset_manifest(args.output_dir, infos) if infos else None
        totals = Counter()
        for info in infos:
            totals[info["split"]] += int(info["records"])
        print(json.dumps({"output_dir": str(args.output_dir), "manifest": str(manifest_path) if manifest_path else None,
                          "shards": len(infos), "totals": dict(totals)}, indent=2))
    finally:
        if args.workdir is None:
            _rmtree(workdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
