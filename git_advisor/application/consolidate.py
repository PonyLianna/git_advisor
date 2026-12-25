"""Offline memory/database consolidation with schema guard, quarantine pruning, and guarded ranker recalibration."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

from git_advisor.application.ood_geometry import GeometryConformalAbstain, OnlineRidge
from git_advisor.application.witness import QUARANTINED
from git_advisor.core.index import Index
from git_advisor.core.snapshots import fast_json_loads

SCHEMA = "consolidation-v1"
EXPECTED_EXTRACTOR_PREFIX = "architecture-"
ARCHIVE_TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS git_advisor_consolidation_archive (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    archived_at TEXT NOT NULL,
    reason TEXT NOT NULL,
    verification_id TEXT,
    record TEXT NOT NULL
);
"""


class StoreRefused(ValueError):
    """The SQLite index is missing required schema or has an incompatible extractor version."""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sign(payload: dict[str, Any]) -> dict[str, Any]:
    unsigned = {key: value for key, value in payload.items() if key not in {"report_sha256", "packet_sha256"}}
    digest = sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()
    return unsigned | {"report_sha256": digest, "packet_sha256": digest}


def _validate_index(connection: sqlite3.Connection, *, expected_extractor: str | None = None) -> dict[str, Any]:
    connection.row_factory = sqlite3.Row
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
    if not {"git_advisor_index", "git_advisor_snapshots"} <= tables:
        raise StoreRefused("index database is missing required git_advisor schema tables")
    saved = connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()
    if saved is None:
        raise StoreRefused("git_advisor_index has no settings row")
    try:
        settings = fast_json_loads(saved[0])
    except Exception as exc:
        raise StoreRefused(f"index settings are corrupt: {exc}") from exc
    if not isinstance(settings, dict) or not settings.get("extractor"):
        raise StoreRefused("index settings do not declare an extractor")
    extractor = str(settings.get("extractor"))
    if not extractor.startswith(EXPECTED_EXTRACTOR_PREFIX):
        raise StoreRefused(f"incompatible index extractor: {extractor!r}")
    if expected_extractor is not None and extractor != expected_extractor:
        raise StoreRefused(f"index extractor {extractor!r} does not match expected {expected_extractor!r}")
    if connection.execute("SELECT 1 FROM git_advisor_snapshots LIMIT 1").fetchone() is None:
        raise StoreRefused("index database has no snapshots")
    return settings


def _archive_rows(connection: sqlite3.Connection, rows: list[tuple[str, str, str]], reason: str) -> int:
    if not rows:
        return 0
    connection.executescript(ARCHIVE_TABLE_SCHEMA)
    now = _utcnow()
    with connection:
        connection.executemany(
            "INSERT INTO git_advisor_consolidation_archive (archived_at, reason, verification_id, record) VALUES (?, ?, ?, ?)",
            [(now, reason, vid, record) for vid, record, _kind in rows],
        )
        connection.executemany(
            "DELETE FROM git_advisor_verifications WHERE verification_id = ?",
            [(vid,) for vid, _record, _kind in rows],
        )
    return len(rows)


def _consolidate_verifications(connection: sqlite3.Connection, *, prune_quarantined: bool) -> dict[str, int]:
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'git_advisor_verifications'"
    ).fetchone()
    if not exists:
        return {"total": 0, "quarantined_found": 0, "quarantined_removed": 0,
                "duplicates_found": 0, "duplicates_removed": 0, "kept": 0}
    rows = connection.execute(
        "SELECT verification_id, record, recorded_at FROM git_advisor_verifications ORDER BY recorded_at DESC, verification_id"
    ).fetchall()
    parsed: list[dict[str, Any]] = []
    for row in rows:
        try:
            record = fast_json_loads(row["record"])
        except Exception:
            record = {}
        if not isinstance(record, dict):
            record = {}
        record.setdefault("verification_id", row["verification_id"])
        record.setdefault("recorded_at", row["recorded_at"])
        parsed.append(record)
    quarantined = [r for r in parsed if str(r.get("provenance") or "") in QUARANTINED]
    quarantine_rows = [
        (str(r.get("verification_id") or r.get("packet_sha256") or ""), json.dumps(r, sort_keys=True, separators=(",", ":")), "quarantined")
        for r in quarantined
    ]
    duplicate_rows: list[tuple[str, str, str]] = []
    seen: set[tuple] = set()
    keep_candidates: list[dict[str, Any]] = []
    for record in parsed:
        if str(record.get("provenance") or "") in QUARANTINED:
            continue
        memory = record.get("l1_memory_entry") if isinstance(record.get("l1_memory_entry"), dict) else {}
        key = (
            str(record.get("verdict") or ""),
            str(record.get("candidate_id") or ""),
            str(record.get("kind") or ""),
            str(memory.get("fail_sig") or ""),
            str(memory.get("strategy_abs") or ""),
            str(record.get("intent") or ""),
        )
        if key in seen:
            duplicate_rows.append((
                str(record.get("verification_id") or record.get("packet_sha256") or ""),
                json.dumps(record, sort_keys=True, separators=(",", ":")),
                "duplicate_l1_memory",
            ))
            continue
        seen.add(key)
        keep_candidates.append(record)
    removed_q = _archive_rows(connection, quarantine_rows, "quarantined") if prune_quarantined else 0
    removed_d = _archive_rows(connection, duplicate_rows, "duplicate_l1_memory") if prune_quarantined else 0
    remaining = connection.execute("SELECT COUNT(*) FROM git_advisor_verifications").fetchone()[0]
    return {
        "total": len(parsed),
        "quarantined_found": len(quarantined),
        "quarantined_removed": removed_q,
        "duplicates_found": len(duplicate_rows),
        "duplicates_removed": removed_d,
        "kept": int(remaining),
    }


def _calibrate_ood(index: Index, base_position: int) -> dict[str, Any]:
    try:
        rows = index.connection.execute(
            "SELECT vector FROM git_advisor_snapshots WHERE position <= ? ORDER BY position ASC",
            (int(base_position),),
        ).fetchall()
    except sqlite3.Error:
        return {"status": "insufficient_anchors", "n": 0}
    vectors: list[list[float]] = []
    for row in rows:
        raw = row[0]
        try:
            parsed = fast_json_loads(raw) if isinstance(raw, str) else list(raw or ())
        except Exception:
            continue
        if isinstance(parsed, list) and parsed:
            vectors.append([float(v) for v in parsed])
    if len(vectors) < 3:
        return {"status": "insufficient_anchors", "n": len(vectors)}
    dim = len(vectors[-1])
    vectors = [v for v in vectors if len(v) == dim]
    if len(vectors) < 3:
        return {"status": "insufficient_anchors", "n": len(vectors)}
    arr = np.asarray(vectors, dtype=np.float64)
    detector = GeometryConformalAbstain(alpha=0.10, shrinkage=0.15).fit(arr)
    ridge = OnlineRidge(arr.shape[1], lam=1.0).fit(arr - arr.mean(axis=0))
    return {
        "status": "calibrated",
        "n": int(arr.shape[0]),
        "dim": int(arr.shape[1]),
        "threshold": round(float(detector.threshold), 4),
        "eig_threshold": round(float(detector.eig_threshold), 4),
        "ridge_updates": int(ridge.count),
    }


def _anchor_examples(index: Index, scope: str, limit: int = 6) -> list[tuple[np.ndarray, np.ndarray]]:
    from git_advisor.application.advise import _fit_local_ranker  # noqa: F401  (validates module import)
    from git_advisor.application.grounding import CoChangeHistory, build_candidate_pool
    from git_advisor.application.impact_ranker import feature_matrix
    from git_advisor.application.outcomes import DEFAULT_HORIZON, causal_file_risk, load_or_mine
    from git_advisor.core.snapshots import load_commit_history, scoped_paths

    base = index.find(None)
    base_position = int(base["position"])
    rows = index.connection.execute(
        "SELECT position, sha, commit_record, changes, graph FROM git_advisor_snapshots "
        "WHERE position BETWEEN ? AND ? ORDER BY position",
        (max(1, base_position - limit), base_position),
    ).fetchall()
    if len(rows) < 2:
        return []
    indexed_paths = index.settings().get("paths", [])
    mined = load_or_mine(index, scope, base["sha"], horizon=DEFAULT_HORIZON)
    commits = load_commit_history(index, base_position, scope)
    history = CoChangeHistory(cutoff_position=0)
    cursor = 0
    examples: list[tuple[np.ndarray, np.ndarray]] = []
    for prev_row, cur_row in zip(rows[:-1], rows[1:], strict=True):
        commit = fast_json_loads(cur_row["commit_record"])
        if commit.get("parents", [])[:1] != [prev_row["sha"]]:
            continue
        actual_files = set(scoped_paths(fast_json_loads(cur_row["changes"]), scope, indexed_paths))
        if not actual_files:
            continue
        while cursor < len(commits) and commits[cursor].position <= prev_row["position"]:
            history.advance(commits[cursor])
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
    return examples


def _recalibrate_ranker(index: Index, scope: str) -> dict[str, Any]:
    from git_advisor.application.advise import _load_cached_ranker, _store_cached_ranker
    from git_advisor.application.impact_ranker import HybridImpactRanker
    from git_advisor.application.outcomes import DEFAULT_HORIZON

    try:
        examples = _anchor_examples(index, scope)
    except Exception as exc:
        return {"status": "insufficient_anchors", "reason": f"{type(exc).__name__}: {exc}", "examples": 0}
    if len(examples) < 2:
        return {"status": "insufficient_anchors", "examples": len(examples)}
    tip = index.find(None)
    base_sha = tip["sha"]
    previous = _load_cached_ranker(index, base_sha, scope, DEFAULT_HORIZON) or HybridImpactRanker.default()
    holdout_count = min(4, max(1, len(examples) // 3))
    train_examples = examples[:-holdout_count]
    anchors = examples[-holdout_count:]
    if not train_examples:
        return {"status": "insufficient_anchors", "examples": len(examples), "anchors": len(anchors)}
    candidate, gate = HybridImpactRanker.fit_guarded(
        train_examples, previous=previous, anchor_queries=anchors,
    )
    accepted = bool(gate.get("accepted"))
    if accepted:
        if candidate is not previous:
            _store_cached_ranker(index, base_sha, scope, DEFAULT_HORIZON, candidate)
            status = "recalibrated"
        else:
            status = "kept_previous"
    else:
        status = "rejected_by_retention_gate"
    return {
        "status": status,
        "accepted": accepted,
        "gate": gate,
        "examples": len(examples),
        "train_examples": len(train_examples),
        "anchors": len(anchors),
        "holdout": True,
        "ranker_mode": getattr(candidate, "mode", None),
    }


def consolidate(database: Path | str, *, scope: str = ".", prune_quarantined: bool = True,
                recalibrate_ranker: bool = True,
                expected_extractor: str | None = None) -> dict[str, Any]:
    """Consolidate an index database: archive quarantine/duplicates, recalibrate OOD and guarded ranker."""
    db = Path(database).expanduser()
    if not db.is_file():
        raise StoreRefused(f"index database not found: {db}")
    with closing(sqlite3.connect(db, timeout=10.0)) as connection:
        connection.row_factory = sqlite3.Row
        _validate_index(connection, expected_extractor=expected_extractor)
        index = Index(connection)
        base = index.find(None)
        counts = _consolidate_verifications(connection, prune_quarantined=prune_quarantined)
        ood = _calibrate_ood(index, int(base["position"]))
        ranker_report = _recalibrate_ranker(index, scope) if recalibrate_ranker else {"status": "skipped"}
        payload = {
            "schema": SCHEMA,
            "generated_at": _utcnow(),
            "database": str(db.resolve()),
            "scope": scope,
            "base_sha": base["sha"],
            "verification_memory": counts,
            "ood_calibration": ood,
            "ranker_recalibration": ranker_report,
            "status": "consolidated",
        }
        return _sign(payload)
