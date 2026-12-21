"""Mine causal problem and consequence labels purely from indexed Git history."""

from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3

from git_advisor.research.direction import HALF_LIFE, action_tag, role
from git_advisor.core.graph import Graph
from git_advisor.research.graph_actions import observed_call_cycles
from git_advisor.core.index import Index
from git_advisor.domain.normalization import repo_path
from git_advisor.core.snapshots import compact_graph_id, scoped_paths
from git_advisor.research.structure_embedding import coordinates, displacement


VERSION = "git-outcomes-v2"
DEFAULT_HORIZON = 10
RAPID_CHURN_HORIZON = 5
MAX_BLAME_FILES = 15
HUB_FILE_SYMBOL_THRESHOLD = 15
PRIOR_STRENGTH = 3.0
NON_BEHAVIORAL_ACTIONS = frozenset({"style", "docs"})
FIX_SUBJECT_RE = re.compile(
    r"^(?:[^\w\s]+\s*)*(?:fixup!\s+|(?:fix|fixed|fixes|hotfix|bugfix|correct|repair|prevent|regression)\b)",
    re.IGNORECASE,
)
PROBLEM_DIAGNOSTICS = frozenset({
    "syntax_error",
    "native_parser_unavailable",
    "native_partial_parse",
    "unresolved_request",
    "ambiguous_request",
})

SCHEMA = """
CREATE TABLE IF NOT EXISTS git_advisor_outcomes (
    scope TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    position INTEGER NOT NULL,
    sha TEXT NOT NULL,
    record TEXT NOT NULL,
    PRIMARY KEY (scope, horizon, position)
);
"""


@dataclass(frozen=True)
class CommitOutcome:
    position: int
    sha: str
    parent: str | None
    subject: str
    action: str
    timestamp: int
    touched_files: tuple[str, ...]
    touched_lineages: tuple[str, ...]
    touched_symbols: tuple[str, ...]
    changed_facts: int
    new_call_cycles: int
    cycle_witnesses: tuple[dict, ...]
    parser_gaps: int
    mature: bool
    horizon: int
    reverted: bool
    reverted_by: str | None
    revert_lag: int | None
    explicit_fixes: tuple[dict, ...]
    followup_fix_count: int
    min_fix_lag: int | None
    followup_fixes: tuple[dict, ...]
    rapid_churn_count: int
    problem_detected: bool
    problem_reasons: tuple[str, ...]


def _extract_reverted_sha(commit: dict, subjects: dict[str, str | None], seen: dict[str, int]) -> str | None:
    target = commit.get("reverts")
    if target in seen:
        return target
    match = re.fullmatch(r'Revert "(.+)"', commit["subject"].strip(), flags=re.IGNORECASE)
    if match:
        candidate = subjects.get(match.group(1))
        if candidate in seen:
            return candidate
    return None


def _resolve_sha_prefix(prefix: str, seen: dict[str, int]) -> str | None:
    prefix = prefix.lower()
    if prefix in seen:
        return prefix
    matches = [sha for sha in seen if sha.startswith(prefix)]
    return matches[0] if len(matches) == 1 else None


def _is_fix_commit(commit: dict, action: str, touched_files: tuple[str, ...]) -> bool:
    """Detect behavioral bug-fix / revert commits while excluding pure docs/typo edits."""
    if action in {"fix", "revert"}:
        return True
    if action in NON_BEHAVIORAL_ACTIONS:
        return False
    subject = commit["subject"].strip()
    if not FIX_SUBJECT_RE.match(subject):
        tail = subject.rsplit(": ", 1)[-1]
        if not FIX_SUBJECT_RE.match(tail):
            return False
    if "typo" in subject.lower():
        return False
    if touched_files and all(role(PurePosixPath(p)) == "documentation" for p in touched_files):
        return False
    return True


def _is_blame_eligible(action: str, touched_files: tuple[str, ...], changed_facts: int) -> bool:
    """Exclude pure formatting/docs commits from being blamed for subsequent code bug fixes."""
    if action in NON_BEHAVIORAL_ACTIONS or not touched_files:
        return False
    if changed_facts == 0 and all(role(PurePosixPath(p)) in {"documentation", "configuration"} for p in touched_files):
        return False
    return True


def _touched_symbols(delta: dict, before: Graph, after: Graph) -> tuple[str, ...]:
    symbols = set()
    for key, sign in delta.items():
        graph = after if sign > 0 else before
        endpoints = (key[1],) if key[0] == "node" else (key[1], key[3])
        for endpoint_id in endpoints:
            node = graph.nodes.get(endpoint_id)
            if node is not None and node.kind not in {"module", "file", "symlink", "submodule"}:
                symbols.add(node.id)
    return tuple(sorted(symbols))


def _hub_file_paths(graph: Graph, threshold: int = HUB_FILE_SYMBOL_THRESHOLD) -> frozenset[str]:
    """Identify large multi-symbol hub files where file-level SZZ overlap causes false attribution."""
    counts: dict[str, int] = defaultdict(int)
    for node in graph.nodes.values():
        if node.kind not in {"module", "file", "symlink", "submodule"}:
            counts[node.path] += 1
    return frozenset(path for path, count in counts.items() if count >= threshold)


def mine(index: Index, scope: str = ".", through: str | None = None, *,
         horizon: int = DEFAULT_HORIZON, rapid_window: int = RAPID_CHURN_HORIZON,
         max_blame_files: int = MAX_BLAME_FILES) -> dict:
    """Mine strictly causal commit-level consequence and problem labels up to `through`.

    Uses SZZ-style most-recent-touch attribution (preferring exact `Fixes:` trailers,
    then exact changed symbols, then file lineages) while guarding against formatting-only
    and mega-commit false positives. Works on both standard and compact SQLite indexes.
    """
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Outcome mining horizon must be a positive integer.")
    if type(rapid_window) is not int or rapid_window < 1:
        raise ValueError("Rapid churn window must be a positive integer.")
    scope = repo_path(scope)
    tip = index.find(through)
    indexed_paths = index.settings().get("paths", [])
    rows = index.connection.execute(
        "SELECT position, sha, commit_record, changes, graph, lineages "
        "FROM git_advisor_snapshots WHERE position <= ? ORDER BY position",
        (tip["position"],),
    ).fetchall()
    if not rows:
        raise ValueError("The index has no snapshots.")

    snapshots = []
    seen: dict[str, int] = {}
    subjects: dict[str, str | None] = {}
    revert_events: dict[str, tuple[str, int]] = {}
    explicit_fix_events: dict[str, list[dict]] = defaultdict(list)

    previous_graph: Graph | None = None
    previous_coords: set | None = None
    previous_hub_paths: frozenset[str] = frozenset()
    previous_compact_id: int | None = None
    previous_sha: str | None = None

    for row in rows:
        commit = json.loads(row["commit_record"])
        sha = commit["sha"]
        position = commit["position"]
        changes = json.loads(row["changes"])
        lineages_map = json.loads(row["lineages"])
        action, _ = action_tag(commit)
        touched_files = scoped_paths(changes, scope, indexed_paths, include_previous=True) if position > 0 else ()
        touched_lineages = tuple(sorted({lineages_map.get(path, path) for path in touched_files}))

        reverted_target = _extract_reverted_sha(commit, subjects, seen)
        if reverted_target is not None:
            revert_events.setdefault(reverted_target, (sha, position))

        for prefix in commit.get("fixes", ()):
            resolved = _resolve_sha_prefix(prefix, seen)
            if resolved is not None:
                lag = position - seen[resolved]
                if 0 < lag <= horizon:
                    explicit_fix_events[resolved].append({"sha": sha, "lag": lag, "subject": commit["subject"]})

        seen[sha] = position
        subject = commit["subject"].strip()
        subjects[subject] = None if subject in subjects else sha

        consecutive = previous_graph is not None and commit.get("parents", [])[:1] == [previous_sha]
        cid = compact_graph_id(row["graph"])
        if consecutive and cid is not None and cid == previous_compact_id:
            graph = previous_graph
            coords = previous_coords
            hub_paths = previous_hub_paths
            delta, cycles, symbols = {}, [], ()
        else:
            graph = index.graph(row, scope)
            coords = coordinates(graph)
            hub_paths = _hub_file_paths(graph)
            if consecutive and previous_coords is not None:
                delta = displacement(previous_coords, coords)
                cycles = observed_call_cycles(previous_graph, graph) if delta else []
                symbols = _touched_symbols(delta, previous_graph, graph) if delta else ()
            else:
                delta, cycles, symbols = {}, [], ()

        hub_lineages = frozenset(lineages_map.get(p, p) for p in touched_files if p in hub_paths)
        touched_set = set(touched_files)
        parser_gaps = sum(
            1 for item in graph.diagnostics
            if item.get("kind") in PROBLEM_DIAGNOSTICS
            and (item.get("path") in touched_set or item.get("kind") == "native_parser_unavailable")
        )
        snapshots.append({
            "position": position,
            "sha": sha,
            "parent": commit["parents"][0] if commit.get("parents") else None,
            "subject": commit["subject"],
            "action": action,
            "timestamp": commit["timestamp"],
            "touched_files": touched_files,
            "touched_lineages": touched_lineages,
            "hub_lineages": hub_lineages,
            "touched_symbols": symbols,
            "changed_facts": len(delta),
            "cycles": cycles,
            "parser_gaps": parser_gaps,
            "is_fix": _is_fix_commit(commit, action, touched_files) if position > 0 else False,
            "blame_eligible": _is_blame_eligible(action, touched_files, len(delta)) if position > 0 else False,
        })
        previous_graph, previous_coords, previous_hub_paths, previous_compact_id, previous_sha = graph, coords, hub_paths, cid, sha

    attributed_fixes: dict[int, list[dict]] = defaultdict(list)
    last_symbol_touch: dict[str, int] = {}
    last_lineage_touch: dict[str, int] = {}

    for idx, snap in enumerate(snapshots):
        position = snap["position"]
        if snap["is_fix"] and position > 0:
            blamed: dict[int, dict] = {}
            attributed_lineages_by_sym: set[str] = set()
            for sym in snap["touched_symbols"]:
                prev_idx = last_symbol_touch.get(sym)
                if prev_idx is not None and 0 < position - snapshots[prev_idx]["position"] <= horizon:
                    blamed.setdefault(prev_idx, {"sym": 0, "lin": 0})["sym"] += 1
                    attributed_lineages_by_sym.update(
                        set(snapshots[prev_idx]["touched_lineages"]) & set(snap["touched_lineages"])
                    )
            for lin in snap["touched_lineages"]:
                if lin in attributed_lineages_by_sym or lin in snap["hub_lineages"]:
                    continue
                prev_idx = last_lineage_touch.get(lin)
                if prev_idx is None:
                    continue
                prev = snapshots[prev_idx]
                if 0 < position - prev["position"] <= horizon and len(prev["touched_files"]) <= max_blame_files:
                    blamed.setdefault(prev_idx, {"sym": 0, "lin": 0})["lin"] += 1
            for prev_idx, counts in blamed.items():
                prev = snapshots[prev_idx]
                attributed_fixes[prev_idx].append({
                    "sha": snap["sha"],
                    "lag": position - prev["position"],
                    "action": snap["action"],
                    "subject": snap["subject"],
                    "overlap_files": sorted(set(prev["touched_files"]) & set(snap["touched_files"])),
                    "overlap_lineage_count": counts["lin"],
                    "overlap_symbol_count": counts["sym"],
                })

        if snap["blame_eligible"]:
            for sym in snap["touched_symbols"]:
                last_symbol_touch[sym] = idx
            if len(snap["touched_files"]) <= max_blame_files:
                for lin in snap["touched_lineages"]:
                    last_lineage_touch[lin] = idx

    tip_position = snapshots[-1]["position"]
    outcomes: list[CommitOutcome] = []
    for idx, snap in enumerate(snapshots):
        position = snap["position"]
        mature = (position + horizon) <= tip_position
        base_lineages = set(snap["touched_lineages"])

        reverted, reverted_by, revert_lag = False, None, None
        if snap["sha"] in revert_events:
            rev_sha, rev_pos = revert_events[snap["sha"]]
            lag = rev_pos - position
            if 0 < lag <= horizon:
                reverted, reverted_by, revert_lag = True, rev_sha, lag

        exp_fixes = tuple(explicit_fix_events.get(snap["sha"], ())[:5])
        fixes = sorted(attributed_fixes.get(idx, ()), key=lambda item: item["lag"])

        rapid_churn = 0
        if base_lineages and len(snap["touched_files"]) <= max_blame_files:
            for future in snapshots[idx + 1:]:
                if future["position"] - position > rapid_window:
                    break
                if base_lineages & set(future["touched_lineages"]):
                    rapid_churn += 1

        reasons = []
        if reverted:
            reasons.append("reverted")
        if exp_fixes:
            reasons.append("explicit_fixes_trailer")
        if fixes:
            reasons.append("followup_fix")
        if snap["cycles"]:
            reasons.append("new_call_cycle")

        min_lags = [item["lag"] for item in (*exp_fixes, *fixes)]
        outcomes.append(CommitOutcome(
            position=position,
            sha=snap["sha"],
            parent=snap["parent"],
            subject=snap["subject"],
            action=snap["action"],
            timestamp=snap["timestamp"],
            touched_files=snap["touched_files"],
            touched_lineages=snap["touched_lineages"],
            touched_symbols=snap["touched_symbols"],
            changed_facts=snap["changed_facts"],
            new_call_cycles=len(snap["cycles"]),
            cycle_witnesses=tuple(snap["cycles"][:5]),
            parser_gaps=snap["parser_gaps"],
            mature=mature,
            horizon=horizon,
            reverted=reverted,
            reverted_by=reverted_by,
            revert_lag=revert_lag,
            explicit_fixes=exp_fixes,
            followup_fix_count=len(fixes) + len(exp_fixes),
            min_fix_lag=min(min_lags) if min_lags else None,
            followup_fixes=tuple(fixes[:5]),
            rapid_churn_count=rapid_churn,
            problem_detected=bool(reasons),
            problem_reasons=tuple(reasons),
        ))

    mature_rows = [row for row in outcomes if row.mature and row.position > 0]
    problem_rows = [row for row in mature_rows if row.problem_detected]
    return {
        "schema": VERSION,
        "scope": scope,
        "through": tip["sha"],
        "tip_position": tip_position,
        "horizon": horizon,
        "rapid_window": rapid_window,
        "summary": {
            "total_commits": len(outcomes),
            "mature_commits": len(mature_rows),
            "problem_commits": len(problem_rows),
            "base_problem_rate": (len(problem_rows) / len(mature_rows)) if mature_rows else 0.0,
            "reverted_commits": sum(row.reverted for row in mature_rows),
            "explicit_fixes_commits": sum(bool(row.explicit_fixes) for row in mature_rows),
            "followup_fix_commits": sum(row.followup_fix_count > 0 for row in mature_rows),
            "new_call_cycle_commits": sum(row.new_call_cycles > 0 for row in mature_rows),
        },
        "outcomes": [asdict(row) for row in outcomes],
    }


def load_cached_outcomes(index: Index, scope: str = ".", through: str | None = None, *,
                         horizon: int = DEFAULT_HORIZON) -> dict | None:
    """Read pre-mined outcomes from `git_advisor_outcomes` if present and aligned with `through`."""
    scope = repo_path(scope)
    tip = index.find(through)
    has_table = index.connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'git_advisor_outcomes'"
    ).fetchone()
    if not has_table:
        return None
    rows = index.connection.execute(
        "SELECT position, sha, record FROM git_advisor_outcomes WHERE scope = ? AND horizon = ? AND position <= ? ORDER BY position",
        (scope, horizon, tip["position"]),
    ).fetchall()
    expected = tip["position"] + 1
    if len(rows) != expected or rows[-1]["sha"] != tip["sha"]:
        return None
    outcomes = [json.loads(r["record"]) for r in rows]
    # Recompute maturity strictly relative to `tip["position"]` so querying older revisions stays causal
    tip_pos = tip["position"]
    for item in outcomes:
        item["mature"] = (item["position"] + horizon) <= tip_pos
    mature_rows = [row for row in outcomes if row["mature"] and row["position"] > 0]
    problem_rows = [row for row in mature_rows if row["problem_detected"]]
    return {
        "schema": VERSION,
        "scope": scope,
        "through": tip["sha"],
        "tip_position": tip_pos,
        "horizon": horizon,
        "rapid_window": RAPID_CHURN_HORIZON,
        "cached": True,
        "summary": {
            "total_commits": len(outcomes),
            "mature_commits": len(mature_rows),
            "problem_commits": len(problem_rows),
            "base_problem_rate": (len(problem_rows) / len(mature_rows)) if mature_rows else 0.0,
            "reverted_commits": sum(row["reverted"] for row in mature_rows),
            "explicit_fixes_commits": sum(bool(row.get("explicit_fixes")) for row in mature_rows),
            "followup_fix_commits": sum(row["followup_fix_count"] > 0 for row in mature_rows),
            "new_call_cycle_commits": sum(row["new_call_cycles"] > 0 for row in mature_rows),
        },
        "outcomes": outcomes,
    }


def load_or_mine(index: Index, scope: str = ".", through: str | None = None, *,
                 horizon: int = DEFAULT_HORIZON) -> dict:
    """Use cached `git_advisor_outcomes` when exact tip matches (O(1) vs full graph scan), else mine read-only."""
    cached = load_cached_outcomes(index, scope, through, horizon=horizon)
    if cached is not None:
        return cached
    return mine(index, scope, through, horizon=horizon)


def store_cached_outcomes(connection: sqlite3.Connection, report: dict, horizon: int = DEFAULT_HORIZON) -> None:
    """Persist an already-mined outcomes report into the additive `git_advisor_outcomes` table."""
    connection.executescript(SCHEMA)
    with connection:
        connection.execute("DELETE FROM git_advisor_outcomes WHERE scope = ? AND horizon = ?", (report["scope"], horizon))
        connection.executemany(
            "INSERT INTO git_advisor_outcomes VALUES (?, ?, ?, ?, ?)",
            [(report["scope"], horizon, row["position"], row["sha"],
              json.dumps(row, separators=(",", ":"), sort_keys=True))
             for row in report["outcomes"]],
        )


def cache_outcomes(database: Path, scope: str = ".", through: str | None = None,
                   horizon: int = DEFAULT_HORIZON) -> dict:
    """Compute and persist mined outcomes into the additive `git_advisor_outcomes` SQLite table."""
    with closing(sqlite3.connect(database)) as connection:
        connection.executescript(SCHEMA)
        report = mine(Index(connection), scope, through, horizon=horizon)
        store_cached_outcomes(connection, report, horizon)
    return report

def causal_file_risk(mined: dict, cutoff_position: int, *,
                     half_life: int = HALF_LIFE, prior_strength: float = PRIOR_STRENGTH) -> dict:
    """Compute strictly causal per-file risk priors and churn statistics at `cutoff_position`."""
    horizon = mined["horizon"]
    outcomes = mined["outcomes"]
    eligible = [row for row in outcomes if 0 < row["position"] <= cutoff_position - horizon]
    recent_edits = [row for row in outcomes if 0 < row["position"] <= cutoff_position]

    total_weight = problem_weight = 0.0
    file_total: dict[str, float] = defaultdict(float)
    file_problem: dict[str, float] = defaultdict(float)
    file_raw_edits: dict[str, int] = defaultdict(int)
    file_raw_problems: dict[str, int] = defaultdict(int)
    file_reverts: dict[str, int] = defaultdict(int)
    file_fixups: dict[str, int] = defaultdict(int)
    file_cycles: dict[str, int] = defaultdict(int)
    file_churn: dict[str, float] = defaultdict(float)
    file_precedents: dict[str, list[dict]] = defaultdict(list)

    for row in eligible:
        weight = 2.0 ** (-(cutoff_position - row["position"]) / half_life)
        total_weight += weight
        is_problem = bool(row["problem_detected"])
        if is_problem:
            problem_weight += weight
        for path in row["touched_files"]:
            file_total[path] += weight
            file_raw_edits[path] += 1
            if is_problem:
                file_problem[path] += weight
                file_raw_problems[path] += 1
                file_precedents[path].append({
                    "sha": row["sha"],
                    "subject": row["subject"],
                    "position": row["position"],
                    "reasons": list(row["problem_reasons"]),
                    "reverted_by": row["reverted_by"],
                    "followup_fixes": list(row["followup_fixes"][:2]),
                })
            if row["reverted"]:
                file_reverts[path] += 1
            if row["followup_fix_count"] > 0:
                file_fixups[path] += 1
            if row["new_call_cycles"] > 0:
                file_cycles[path] += 1

    churn_half = max(1, half_life // 2)
    for row in recent_edits:
        weight = 2.0 ** (-(cutoff_position - row["position"]) / churn_half)
        for path in row["touched_files"]:
            file_churn[path] += weight

    base_rate = (problem_weight + 0.5) / (total_weight + 1.0) if total_weight > 0 else 0.15
    files: dict[str, dict] = {}
    for path in sorted(set(file_total) | set(file_churn)):
        w_total = file_total.get(path, 0.0)
        w_prob = file_problem.get(path, 0.0)
        smoothed = (prior_strength * base_rate + w_prob) / (prior_strength + w_total)
        precedents = sorted(file_precedents.get(path, []), key=lambda item: -item["position"])[:3]
        files[path] = {
            "risk_score": round(float(smoothed), 4),
            "decayed_edits": round(w_total, 4),
            "decayed_problems": round(w_prob, 4),
            "raw_edits": file_raw_edits.get(path, 0),
            "raw_problems": file_raw_problems.get(path, 0),
            "reverts": file_reverts.get(path, 0),
            "followup_fixups": file_fixups.get(path, 0),
            "call_cycles": file_cycles.get(path, 0),
            "recent_churn": round(file_churn.get(path, 0.0), 4),
            "precedents": precedents,
        }

    return {
        "schema": VERSION,
        "cutoff_position": cutoff_position,
        "horizon": horizon,
        "mature_support": len(eligible),
        "base_problem_rate": round(float(base_rate), 4),
        "files": files,
    }
