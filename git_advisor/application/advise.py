"""Unified pre-change decision advisor from natural-language intent alone."""

from collections import OrderedDict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

import numpy as np

from git_advisor.core.documents import read as read_documents
from git_advisor.core.index import Index, index_identity
from git_advisor.domain.normalization import repo_path, required_text
from git_advisor.core.snapshots import json_sha256, load_commit_history, scoped_paths
from git_advisor.application.calibration import abstention_status, fit_log_cqr_hurdle
from git_advisor.application.budget import BudgetUnit, fit_units, sanitize_secrets
from git_advisor.application.context_pack import pack_llm_context
from git_advisor.application.dynamic_boundaries import scan_dynamic_boundaries
from git_advisor.domain.envelope import build_envelope
from git_advisor.domain.notebook import is_notebook_path, parse_notebook
from git_advisor.application.freshness import check_index_freshness, read_sources
from git_advisor.application.grounding import DEFAULT_POOL_LIMIT, CoChangeHistory, DenseEmbedder, build_candidate_pool, rollup_hierarchy
from git_advisor.application.impact_ranker import HybridImpactRanker, feature_matrix
from git_advisor.application.ood_geometry import GeometryConformalAbstain
from git_advisor.application.outcomes import DEFAULT_HORIZON, PROBLEM_DIAGNOSTICS, causal_file_risk, load_or_mine
from git_advisor.application.risk_model import RISK_FEATURE_NAMES, extract_risk_features, shift_aware_risk


SCHEMA = "advisory-packet-v1"
MAX_RANKER_HISTORY = 60
SNIPPET_MAX_CHARS = 18000
SNIPPET_MAX_TOKENS = 2000
RANKER_CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS git_advisor_ranker_cache (
    cache_key TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);
"""


def _build_snippets(index: Index, sha: str, ranked_files: list[dict], tracked_files: int,
                    *, intent: str = "", top_k: int = 5,
                    max_tokens: int = SNIPPET_MAX_TOKENS) -> tuple[list[dict], dict | None]:
    """Optional numbered snippets around matched symbols, fitted through budget.py (<=2000 tokens)."""
    paths = [row["path"] for row in ranked_files[:5]]
    if not paths:
        return [], None
    sources = read_sources(index, sha, paths)
    units: list[BudgetUnit] = []
    for row in ranked_files[:5]:
        text = sources.get(row["path"])
        if text is None:
            continue
        notebook = parse_notebook(text) if is_notebook_path(row["path"]) else None
        lines = notebook.python_source.splitlines() if notebook is not None else text.splitlines()
        centers: list[int] = []
        for symbol in (row.get("matched_symbols") or [])[:3]:
            pattern = re.compile(rf"\b{re.escape(symbol)}\b")
            for number, line in enumerate(lines, 1):
                if pattern.search(line):
                    centers.append(number)
                    break
        if not centers:
            centers = [1]
        used_lines: set[int] = set()
        parts: list[tuple[int, str]] = []
        for center in centers:
            for number in range(max(1, center - 6), min(len(lines), center + 10) + 1):
                if number in used_lines:
                    continue
                used_lines.add(number)
                parts.append((number, f"{number}\t{lines[number - 1]}"))
        if not parts:
            continue
        parts.sort()
        if notebook is not None:
            cell_cache = {cell.index: cell.source.splitlines() for cell in notebook.cells}
            rendered: list[str] = []
            first_code = ""
            current_cell: int | None = None
            for number in sorted(used_lines):
                mapped = notebook.line_map.get(number)
                cell_no, cell_line = mapped if mapped else (1, number)
                original = cell_cache.get(cell_no, [])
                line_text = original[cell_line - 1] if 0 < cell_line <= len(original) else lines[number - 1]
                if cell_no != current_cell:
                    rendered.append(f"# cell {cell_no}")
                    current_cell = cell_no
                if not first_code:
                    first_code = line_text
                rendered.append(f"{cell_line}\t{line_text}")
            full = sanitize_secrets("\n".join(rendered))
            skeleton = sanitize_secrets(f"{row['path']}:{sorted(used_lines)[0]}\t{first_code}")
        else:
            full = sanitize_secrets("\n".join(entry for _, entry in parts))
            skeleton_line = parts[0][1].split("\t", 1)[-1]
            skeleton = sanitize_secrets(f"{row['path']}:{parts[0][0]}\t{skeleton_line}")
        units.append(BudgetUnit(id=row["path"], full=full, skeleton=skeleton, group=row["path"]))
    if not units:
        return [], None
    next_call = {"tool": "git_advisor_advise",
                 "arguments": {"intent": intent, "include_snippets": True, "top_k": top_k}}
    fitted = fit_units(units, max_tokens, next_call=next_call)
    snippets = [{"path": item["id"], "text": item["text"]}
                for item in fitted["items"] if item["level"] != "dropped" and item["text"]]
    return snippets, fitted["truncation"]


def _ranker_to_record(ranker: HybridImpactRanker) -> str:
    return json.dumps({
        "weights": [float(v) for v in ranker.weights],
        "bias": float(ranker.bias),
        "center": [float(v) for v in ranker.center],
        "scale": [float(v) for v in ranker.scale],
        "penalty": float(ranker.penalty),
        "mode": ranker.mode,
        "training_queries": int(ranker.training_queries),
    }, separators=(",", ":"), sort_keys=True)


def _ranker_from_record(raw: str) -> HybridImpactRanker:
    data = json.loads(raw)
    return HybridImpactRanker(
        weights=np.asarray(data["weights"], dtype=float),
        bias=float(data["bias"]),
        center=np.asarray(data["center"], dtype=float),
        scale=np.asarray(data["scale"], dtype=float),
        penalty=float(data["penalty"]),
        mode=str(data["mode"]),
        training_queries=int(data["training_queries"]),
    )


def _ranker_cache_key(index: Index, base_sha: str, scope: str, horizon: int) -> str:
    settings = index.settings()
    return "|".join((base_sha, scope, str(settings.get("extractor", "")), str(horizon), str(MAX_RANKER_HISTORY)))


def _load_cached_ranker(index: Index, base_sha: str, scope: str, horizon: int) -> HybridImpactRanker | None:
    try:
        key = _ranker_cache_key(index, base_sha, scope, horizon)
        row = index.connection.execute(
            "SELECT payload FROM git_advisor_ranker_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        return _ranker_from_record(row[0])
    except (sqlite3.Error, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _store_cached_ranker(index: Index, base_sha: str, scope: str, horizon: int,
                         ranker: HybridImpactRanker) -> None:
    try:
        key = _ranker_cache_key(index, base_sha, scope, horizon)
        index.connection.execute(RANKER_CACHE_SCHEMA)
        with index.connection:
            index.connection.execute(
                "INSERT OR REPLACE INTO git_advisor_ranker_cache (cache_key, payload) VALUES (?, ?)",
                (key, _ranker_to_record(ranker)),
            )
    except sqlite3.Error:
        # Read-only viewer connections cannot write; in-memory caching below still helps repeated calls.
        pass


_PROCESS_RANKER_CACHE: dict[str, HybridImpactRanker] = {}


def _cached_ranker(index: Index, base: dict, scope: str, mined: dict, *,
                   max_history: int = MAX_RANKER_HISTORY) -> HybridImpactRanker:
    key = _ranker_cache_key(index, base["sha"], scope, mined.get("horizon", DEFAULT_HORIZON))
    ranker = _PROCESS_RANKER_CACHE.get(key)
    if ranker is None:
        ranker = _load_cached_ranker(index, base["sha"], scope, mined.get("horizon", DEFAULT_HORIZON))
    if ranker is None:
        ranker = _fit_local_ranker(index, base["position"], scope, mined, max_history=max_history)
        if ranker.mode == "learned_logistic":
            _store_cached_ranker(index, base["sha"], scope, mined.get("horizon", DEFAULT_HORIZON), ranker)
    _PROCESS_RANKER_CACHE[key] = ranker
    return ranker


def _fit_local_ranker(index: Index, base_position: int, scope: str, mined: dict,
                      *, max_history: int = MAX_RANKER_HISTORY) -> HybridImpactRanker:
    """Train a strictly causal logistic reranker using incremental CoChangeHistory."""
    if base_position < 6:
        return HybridImpactRanker.default()
    start_pos = max(1, base_position - max_history + 1)
    rows = index.connection.execute(
        "SELECT position, sha, commit_record, changes, graph FROM git_advisor_snapshots "
        "WHERE position BETWEEN ? AND ? ORDER BY position",
        (start_pos - 1, base_position),
    ).fetchall()
    if len(rows) < 2:
        return HybridImpactRanker.default()

    indexed_paths = index.settings().get("paths", [])
    all_commits = load_commit_history(index, base_position, scope)
    history = CoChangeHistory(cutoff_position=0)
    cursor = 0

    examples: list[tuple[np.ndarray, np.ndarray]] = []
    for prev_row, cur_row in zip(rows[:-1], rows[1:], strict=True):
        commit = json.loads(cur_row["commit_record"])
        if commit.get("parents", [])[:1] != [prev_row["sha"]]:
            continue
        actual_files = set(scoped_paths(json.loads(cur_row["changes"]), scope, indexed_paths))
        if not actual_files:
            continue
        while cursor < len(all_commits) and all_commits[cursor].position <= prev_row["position"]:
            history.advance(all_commits[cursor])
            cursor += 1
        before_graph = index.graph(prev_row, scope)
        pool = build_candidate_pool(before_graph, commit["subject"], history, scope=scope, pool_limit=24)
        candidates = pool["candidates"]
        if not candidates:
            continue
        risk_before = causal_file_risk(mined, prev_row["position"])["files"]
        x = feature_matrix(candidates, risk_before)
        y = np.array([1.0 if item["path"] in actual_files else 0.0 for item in candidates], dtype=float)
        examples.append((x, y))

    return HybridImpactRanker.fit(examples)


def _blast_radius_calibration(mined: dict, intent: str) -> tuple[dict, float | None]:
    outcomes = [row for row in mined["outcomes"] if row["position"] > 0]
    if not outcomes:
        return {
            "status": "insufficient_history",
            "reason": "The index has no historical transitions before the selected base.",
            "movement_probability": None, "size_point_estimate": None, "size_interval": None,
            "fit_movers": 0, "max_neighbor_similarity": 0.0,
        }, None

    subjects = [row["subject"] for row in outcomes]
    totals = np.array([float(row["changed_facts"]) for row in outcomes], dtype=float)
    if not np.any(totals > 0):
        return {
            "status": "stationary_history",
            "reason": "No prior indexed transitions in this scope changed extracted graph facts.",
            "movement_probability": 0.0, "size_point_estimate": 0, "size_interval": [0, 0],
            "fit_cases": len(outcomes), "fit_movers": 0, "max_neighbor_similarity": 0.0,
        }, None

    hurdle = fit_log_cqr_hurdle(subjects, totals)
    pred = hurdle.predict(intent)
    pred["movement_references"] = [outcomes[i]["sha"] for i in pred.pop("movement_reference_positions")]
    pred["impact_references"] = [outcomes[i]["sha"] for i in pred.pop("impact_reference_positions")]
    return {"status": "available", **pred}, hurdle.median_mover_size


def _problem_risk_summary(top_files: list[dict], risk_report: dict,
                          risk_vec: np.ndarray) -> dict:
    file_risks = risk_report["files"]
    base_rate = risk_report["base_problem_rate"]
    per_file, precedents, seen_shas = [], [], set()
    for item in top_files:
        path = item["path"]
        info = file_risks.get(path)
        per_file.append({
            "path": path,
            "risk_score": round(info["risk_score"] if info else base_rate, 4),
            "decayed_edits": info["decayed_edits"] if info else 0.0,
            "reverts": info["reverts"] if info else 0,
            "followup_fixups": info["followup_fixups"] if info else 0,
            "call_cycles": info["call_cycles"] if info else 0,
            "recent_churn": info["recent_churn"] if info else 0.0,
        })
        for prec in (info or {}).get("precedents", ()):
            if prec["sha"] not in seen_shas:
                seen_shas.add(prec["sha"])
                precedents.append(prec | {"file": path})

    blend = shift_aware_risk(top_files, risk_report)
    estimated_risk = blend["blended_risk"]
    if estimated_risk >= max(0.35, 2.0 * base_rate):
        level = "high"
    elif estimated_risk >= max(0.15, 1.25 * base_rate):
        level = "moderate"
    else:
        level = "low"
    return {
        "level": level,
        "estimated_problem_probability": estimated_risk,
        "history_risk": blend["history_risk"],
        "churn_risk": blend["churn_risk"],
        "maturity_trust": blend["maturity_trust"],
        "shift_regime": blend["shift_regime"],
        "repository_base_problem_rate": base_rate,
        "mature_support_commits": risk_report["mature_support"],
        "lookahead_horizon_commits": risk_report["horizon"],
        "file_risks": per_file,
        "precedents": precedents[:5],
        "signals": {name: round(float(val), 4) for name, val in zip(RISK_FEATURE_NAMES, risk_vec, strict=True)},
    }


_OOD_CACHE: "OrderedDict[tuple, dict | None]" = OrderedDict()
_OOD_CACHE_LIMIT = 16


def clear_ood_cache() -> None:
    """Clear the per-snapshot OOD geometry cache (useful in tests)."""
    _OOD_CACHE.clear()


def _db_identity(index: Index) -> tuple:
    try:
        return tuple(str(row[2] or ":memory:") for row in index.connection.execute("PRAGMA database_list").fetchall())
    except sqlite3.Error:
        return ()


def _snapshot_ood(index: Index, base_position: int, base_sha: str = "") -> dict | None:
    """Compute conformal OOD geometry over historical snapshot vectors up to `base_position`."""
    cache_key = (_db_identity(index), int(base_position), str(base_sha))
    if cache_key in _OOD_CACHE:
        _OOD_CACHE.move_to_end(cache_key)
        cached = _OOD_CACHE[cache_key]
        return dict(cached) if isinstance(cached, dict) else cached
    try:
        rows = index.connection.execute(
            "SELECT position, vector FROM git_advisor_snapshots WHERE position <= ? ORDER BY position ASC",
            (int(base_position),),
        ).fetchall()
    except Exception:
        return None
    if len(rows) < 11:
        _OOD_CACHE[cache_key] = None
        return None
    recent = rows[-61:]
    vecs = []
    for row in recent:
        raw = row[1]
        parsed = json.loads(raw) if isinstance(raw, str) else list(raw or ())
        if parsed:
            vecs.append([float(v) for v in parsed])
    if len(vecs) < 11:
        _OOD_CACHE[cache_key] = None
        return None
    dim = len(vecs[-1])
    vecs = [v for v in vecs if len(v) == dim]
    if len(vecs) < 11:
        _OOD_CACHE[cache_key] = None
        return None
    arr = np.asarray(vecs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0:
        _OOD_CACHE[cache_key] = None
        return None
    # Compress 256-d snapshot vectors into top-8 SVD axes of historical snapshots (purely causal: arr[:-1])
    hist = arr[:-1]
    cur = arr[-1]
    mean = hist.mean(axis=0)
    centered = hist - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(8, vt.shape[0], hist.shape[0] - 2)
    if k < 2:
        _OOD_CACHE[cache_key] = None
        return None
    basis = vt[:k].T
    detector = GeometryConformalAbstain(alpha=0.10, shrinkage=0.15).fit(centered @ basis)
    result = detector.score((cur - mean) @ basis)
    _OOD_CACHE[cache_key] = result
    while len(_OOD_CACHE) > _OOD_CACHE_LIMIT:
        _OOD_CACHE.popitem(last=False)
    return dict(result)


def advise(index: Index, intent: str, *, revision: str | None = None, scope: str = ".",
           top_k: int = 5, pool_limit: int = DEFAULT_POOL_LIMIT,
           horizon: int = DEFAULT_HORIZON, anchors: tuple[str, ...] = (),
           train_ranker: bool = True, include_llm_context: bool = False,
           include_snippets: bool = False, max_tokens: int = SNIPPET_MAX_TOKENS,
           embedder: DenseEmbedder | None = None,
           ollama_model: str | None = None, ollama_port: int = 11434,
           ollama_timeout: int = 120,
           databases: tuple[str, ...] | list[str] = (), workspace: str | None = None,
           primary_database: Path | None = None) -> dict:
    """Generate a pre-change advisory packet from natural-language intent alone."""
    intent = required_text(intent, "a natural-language change description")
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise ValueError("Choose top_k between 1 and 20.")
    if type(max_tokens) is not int or not 100 <= max_tokens <= 18000:
        raise ValueError("max_tokens must be an integer between 100 and 18000.")
    scope = repo_path(scope)
    base = index.find(revision)
    graph = index.graph(base, scope)
    docs = read_documents(index.connection, base["sha"])

    mined = load_or_mine(index, scope, base["sha"], horizon=horizon)
    risk_report = causal_file_risk(mined, base["position"])

    history = CoChangeHistory.from_index(index, base["position"], scope)
    try:
        db_identity = tuple(str(row[2] or ":memory:") for row in index.connection.execute("PRAGMA database_list").fetchall())
    except sqlite3.Error:
        db_identity = ()
    corpus_key = (db_identity, base["sha"], scope, len(docs))
    grounded = build_candidate_pool(
        graph, intent, history,
        anchors=anchors, scope=scope, pool_limit=pool_limit,
        documents=docs, embedder=embedder, cache_key=corpus_key,
    )

    ranker = _cached_ranker(index, base, scope, mined) if train_ranker else HybridImpactRanker.default()
    ranked_files = ranker.rank(grounded["candidates"], risk_report["files"], top_k=top_k)
    subsystems = rollup_hierarchy(ranked_files)

    blast_radius, median_mover = _blast_radius_calibration(mined, intent)
    focus_paths = {row["path"] for row in grounded["anchors"]} | {row["path"] for row in ranked_files}
    focus_symbols = tuple(dict.fromkeys(
        symbol for row in [*grounded["anchors"], *ranked_files]
        for symbol in row.get("matched_symbols", ())
    ))
    from git_advisor.core.issues import link_issues
    issue_matches = link_issues(
        index, revision=base["sha"], query=intent, files=sorted(focus_paths),
        symbols=focus_symbols, limit=5,
    )
    relevant_diagnostics = [
        item for item in graph.diagnostics
        if item.get("kind") in PROBLEM_DIAGNOSTICS
        and (item.get("path") in focus_paths or item.get("kind") == "native_parser_unavailable")
    ]
    risk_vec = extract_risk_features(intent, grounded, ranked_files, risk_report, parser_gaps=len(relevant_diagnostics))
    problem_risk = _problem_risk_summary(ranked_files, risk_report, risk_vec)
    dynamic_warnings = scan_dynamic_boundaries(
        index, graph, base["sha"], [row["path"] for row in ranked_files],
        low_confidence=grounded["grounding_confidence"] in {"low", "none"},
    )
    ood_result = _snapshot_ood(index, int(base["position"]), str(base["sha"]))
    confidence_gate = abstention_status(
        blast_radius, grounded["grounding_confidence"],
        parser_gaps=len(relevant_diagnostics), median_mover_size=median_mover,
        shift_regime=problem_risk["shift_regime"],
        ood_result=ood_result,
    )

    llm_plans = None
    if ollama_model:
        anchor_paths = [row["path"] for row in grounded["anchors"][:4]]
        if anchor_paths:
            from git_advisor.core.local_model import draft
            from git_advisor.application.plan_compare import compare

            draft_request = {
                "base_sha": base["sha"], "scope": scope, "anchor_paths": anchor_paths,
                "task": {"id": f"advise-{base['sha'][:8]}", "intent": intent,
                         "acceptance_checks": ["Existing and task-specific checks pass without new call cycles"]},
            }
            drafted, meta = draft(index, draft_request, ollama_model, ollama_port, ollama_timeout)
            llm_plans = {"status": "available", "model_run": meta, "comparison": compare(index, drafted, [])}
        else:
            llm_plans = {"status": "unavailable", "reason": "No anchor paths could be grounded for LLM drafting."}

    payload = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "index": index_identity(index),
        "base_sha": base["sha"],
        "base_graph_sha256": sha256(str(base["graph"]).encode()).hexdigest(),
        "scope": scope,
        "intent": intent,
        "grounding": {
            "inferred_anchors": grounded["inferred_anchors"],
            "confidence": grounded["grounding_confidence"],
            "anchors": grounded["anchors"],
            "candidate_pool_size": len(grounded["candidates"]),
            "tracked_files": grounded["tracked_files"],
            "history_precedents": grounded["history_precedents"],
            "issues": issue_matches,
        },
        "impact": {
            "ranker_mode": ranker.mode,
            "ranker_training_queries": ranker.training_queries,
            "ranker_penalty": ranker.penalty,
            "files": ranked_files,
            "subsystems": subsystems,
        },
        "blast_radius": blast_radius,
        "issues": {"count": len(issue_matches), "items": issue_matches},
        "problem_risk": problem_risk,
        "confidence_gate": confidence_gate,
        "coverage": {
            "diagnostic_count": len(relevant_diagnostics),
            "diagnostics": relevant_diagnostics[:10],
        },
    }
    if dynamic_warnings:
        payload["coverage"]["dynamic_boundaries"] = dynamic_warnings
    if databases or workspace:
        from git_advisor.application.federation import cross_repo_impact

        cross = cross_repo_impact(
            primary_database=primary_database, primary_settings=index.settings(),
            changed_files=[row["path"] for row in ranked_files],
            changed_symbols=focus_symbols, databases=databases, workspace=workspace,
        )
        if cross is not None:
            payload["cross_repo"] = cross
    snippets_truncation = None
    if include_snippets:
        snippets, snippets_truncation = _build_snippets(
            index, base["sha"], ranked_files, grounded.get("tracked_files", 0), intent=intent, top_k=top_k,
            max_tokens=max_tokens,
        )
        payload["snippets"] = snippets
    freshness = check_index_freshness(index, focus_paths, cwd=Path.cwd())
    payload["envelope"] = build_envelope(
        confidence_gate=confidence_gate,
        grounding_confidence=grounded["grounding_confidence"],
        problem_risk=problem_risk,
        coverage_gaps=len(relevant_diagnostics) + len(dynamic_warnings),
        freshness=freshness,
        truncation=snippets_truncation,
    )
    if llm_plans is not None:
        payload["llm_plans"] = llm_plans
    if include_llm_context:
        payload["llm_context"] = pack_llm_context(payload, freshness=freshness)
    return payload | {"packet_sha256": json_sha256(payload)}

# --- application service facade ---

from typing import Any

from git_advisor.application.base import DomainService


class AdviseService(DomainService):
    def advise(self, intent: str, *, revision: str | None = None, scope: str = ".",
               top_k: int = 5, horizon: int = 10, anchors: tuple[str, ...] = (),
               train_ranker: bool = True, include_llm_context: bool = False,
               include_snippets: bool = False, max_tokens: int = 18000,
               ollama_model: str | None = None, ollama_port: int = 11434,
               ollama_timeout: int = 120,
               databases: tuple[str, ...] | list[str] = (),
               workspace: str | None = None) -> dict[str, Any]:
        from git_advisor.application.advise import advise

        with self.uow_factory() as uow:
            return advise(
                uow.index,  # type: ignore[arg-type]
                intent,
                revision=revision,
                scope=scope,
                top_k=top_k,
                horizon=horizon,
                anchors=tuple(anchors),
                train_ranker=train_ranker,
                include_llm_context=include_llm_context,
                include_snippets=include_snippets,
                max_tokens=max_tokens,
                ollama_model=ollama_model,
                ollama_port=ollama_port,
                ollama_timeout=ollama_timeout,
                databases=tuple(databases or ()),
                workspace=workspace,
                primary_database=getattr(uow, "database", None),
            )

    def optimize_structure(self, *, revision: str | None = None, scope: str = ".", horizon: int = 10,
                           limit: int = 10, include_llm_context: bool = False) -> dict[str, Any]:
        from git_advisor.application.audit import optimize_structure

        with self.uow_factory() as uow:
            return optimize_structure(
                uow.index,  # type: ignore[arg-type]
                revision=revision,
                scope=scope,
                horizon=horizon,
                limit=limit,
                include_llm_context=include_llm_context,
            )

    def mine_outcomes(self, *, scope: str = ".", through: str | None = None, horizon: int = 10,
                      cache: bool = False) -> dict[str, Any]:
        from git_advisor.application.outcomes import load_or_mine, mine

        with self.uow_factory() as uow:
            result = mine(uow.index, scope, through, horizon=horizon) if not cache else load_or_mine(
                uow.index, scope, through, horizon=horizon
            )
            return result
