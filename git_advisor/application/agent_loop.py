"""Bounded Propose -> Verify -> Refine refactoring agent loop (Software World Model orchestrator).

Selects a ranked structural refactoring candidate from `optimize_structure`, drafts structured edits
(deterministically for safe deletions/moves, or via a pluggable LLM / local Ollama proposer), verifies
each proposal inside an isolated `git archive` checkout with automatic targeted test selection, feeds
exact test failures and graph deltas back into the proposer on rejection, and emits ONLY `CERTIFIED_SAFE`
edits.
"""

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from git_advisor.core.index import Index, index_identity
from git_advisor.core.local_model import DEFAULT_PORT, array_schema, chat, object_schema
from git_advisor.domain.normalization import repo_path
from git_advisor.core.snapshots import json_sha256
from git_advisor.application.context_pack import estimate_tokens
from git_advisor.application.audit import _load_repo_sources, optimize_structure
from git_advisor.application.verifier import edits_for_candidate, record_verification, verify_refactor


SCHEMA = "agent-refactor-loop-v1"
MAX_EXCERPT_LINES = 90

EDIT_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "op": {"enum": ["delete_function", "replace", "write", "move", "delete_file"]},
        "path": {"type": "string", "minLength": 1},
        "name": {"type": "string"},
        "old": {"type": "string"},
        "new": {"type": "string"},
        "content": {"type": "string"},
        "target": {"type": "string"},
    },
    "required": ["op", "path"],
}

PROPOSAL_RESPONSE_SCHEMA = object_schema({
    "rationale": {"type": "string", "minLength": 1},
    "edits": array_schema(EDIT_ITEM_SCHEMA, 1, 12),
})


def _extract_excerpt(text: str, line: int, radius: int = 35) -> dict:
    lines = text.splitlines()
    start = max(1, line - 8)
    end = min(len(lines), max(start + MAX_EXCERPT_LINES - 1, line + radius))
    snippet = "\n".join(f"{ln:4d}: {lines[ln - 1]}" for ln in range(start, end + 1))
    return {"start_line": start, "end_line": end, "code": snippet}


def build_edit_prompt_context(index: Index, candidate: dict, *, base_sha: str, scope: str = ".",
                              previous_attempts: list[dict] = ()) -> dict:
    """Pack a minimal, token-efficient prompt context for drafting or refining candidate refactoring edits."""
    scoped_py, _ = _load_repo_sources(index, base_sha, scope)
    det = candidate.get("details", {})
    excerpts: list[dict] = []
    seen_spans: set[tuple[str, int]] = set()

    def add_target(path: str | None, line: int | None, role: str) -> None:
        if not path or path not in scoped_py:
            return
        ln = int(line or 1)
        if (path, ln) in seen_spans:
            return
        seen_spans.add((path, ln))
        excerpts.append({"role": role, "path": path} | _extract_excerpt(scoped_py[path], ln))

    if candidate["kind"] == "duplicate_symbol":
        add_target(det.get("keep", {}).get("path"), det.get("keep", {}).get("line"), "keep")
        add_target(det.get("retire", {}).get("path"), det.get("retire", {}).get("line"), "retire")
    elif candidate["kind"] == "dead_symbol":
        add_target(det.get("path"), det.get("line"), "dead_symbol")
    elif candidate["kind"] == "misplaced_file":
        add_target(det.get("path"), 1, "misplaced_file")
    elif candidate["kind"] == "dependency_cycle":
        weak = det.get("weakest_edge", {})
        add_target(weak.get("from"), weak.get("line"), "cycle_source")
        add_target(weak.get("to"), 1, "cycle_target")

    feedback = [
        {
            "attempt": att["attempt"],
            "verdict": att["verdict"],
            "reason": att["reason"],
            "graph_delta": att["graph_delta"],
            "test_tail": att["test_tail"],
        }
        for att in previous_attempts
    ]

    context = {
        "candidate_id": candidate["id"],
        "kind": candidate["kind"],
        "intent": candidate["intent"],
        "gain_summary": candidate["gain_summary"],
        "behavioral_warning": det.get("behavioral_warning"),
        "refactor_strategy": det.get("refactor_strategy"),
        "touched_files": det.get("touched_files", [])[:8],
        "excerpts": excerpts[:4],
        "previous_attempts": feedback,
        "instructions": (
            "Propose minimal, behavior-preserving structured edits (op in delete_function/replace/write/move/delete_file) "
            "that resolve the structural candidate without breaking tests or introducing import cycles. "
            "If previous_attempts is non-empty, fix the exact failure reported in verdict, reason, and test_tail."
        ),
    }
    context["tokens_est"] = estimate_tokens(str(context))
    return context


def ollama_edit_proposer(model: str, *, port: int = DEFAULT_PORT, timeout: int = 120) -> Callable[[dict], dict]:
    """Create a structured-edit proposer backed by a locally installed Ollama model."""
    instructions = (
        "You are a careful software refactoring assistant. Return a JSON object with `rationale` and `edits` "
        "using exact `old`/`new` snippets from the provided excerpts. Never break public APIs or test contracts."
    )

    def _propose(context: dict) -> dict:
        answer, metadata = chat(model, port, timeout, instructions, context, PROPOSAL_RESPONSE_SCHEMA)
        return {
            "rationale": answer.get("rationale", ""),
            "edits": answer.get("edits", []),
            "model_metadata": metadata,
        }

    return _propose


def _pick_candidate(plan: dict, candidate_id: str | None) -> dict | None:
    candidates = plan.get("candidates", [])
    if not candidates:
        return None
    if candidate_id is not None:
        chosen = next((c for c in candidates if c["id"] == candidate_id), None)
        if chosen is None:
            available = [c["id"] for c in candidates[:10]]
            raise ValueError(f"Candidate {candidate_id!r} not found in optimize-structure plan (available: {available}).")
        return chosen
    # Prefer unverified Pareto-optimal candidates first, then highest net_utility unverified, then top candidate
    unverified = [c for c in candidates if "last_verification" not in c]
    pareto_unverified = [c for c in unverified if c.get("pareto_optimal")]
    if pareto_unverified:
        return pareto_unverified[0]
    if unverified:
        return unverified[0]
    return candidates[0]


def run_agent_loop(index: Index, *, revision: str | None = None, scope: str = ".",
                   candidate_id: str | None = None,
                   proposer: Callable[[dict], dict] | None = None,
                   ollama_model: str | None = None, ollama_port: int = DEFAULT_PORT,
                   ollama_timeout: int = 120, max_attempts: int = 3,
                   test_cmd: list[str] | None = None, auto_select_tests: bool = True,
                   max_selected_tests: int = 5, timeout: int = 120,
                   repo_path_override: Path | None = None,
                   extra_pythonpath: tuple[str, ...] = (),
                   setup_files: dict[str, str] | None = None,
                   record_db: Path | None = None) -> dict:
    """Run a bounded Propose -> Verify -> Refine loop and emit edits ONLY when `CERTIFIED_SAFE`."""
    if type(max_attempts) is not int or max_attempts < 1 or max_attempts > 10:
        raise ValueError("max_attempts must be an integer between 1 and 10.")
    scope = repo_path(scope)
    plan = optimize_structure(index, revision=revision, scope=scope, limit=30)
    base_sha = plan["base_sha"]
    candidate = _pick_candidate(plan, candidate_id)

    if candidate is None:
        payload = {
            "schema": SCHEMA,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "index": index_identity(index),
            "base_sha": base_sha,
            "scope": scope,
            "status": "NO_CANDIDATES",
            "certified": False,
            "candidate_id": None,
            "candidate": None,
            "attempts_used": 0,
            "max_attempts": max_attempts,
            "final_verdict": None,
            "certified_edits": None,
            "final_verification": None,
            "attempts": [],
        }
        return payload | {"packet_sha256": json_sha256(payload)}

    active_proposer = proposer
    if active_proposer is None and ollama_model:
        active_proposer = ollama_edit_proposer(ollama_model, port=ollama_port, timeout=ollama_timeout)

    attempts: list[dict] = []
    final_verification: dict | None = None
    certified_edits: list[dict] | None = None

    for attempt_num in range(1, max_attempts + 1):
        prompt_ctx = build_edit_prompt_context(
            index, candidate, base_sha=base_sha, scope=scope, previous_attempts=attempts,
        )
        rationale = ""
        model_meta = None
        proposer_error = None
        proposed_edits: list[dict] | None = None

        if active_proposer is None:
            # Deterministic fallback for dead_symbol / misplaced_file (single attempt)
            try:
                proposed_edits = edits_for_candidate(candidate)
                rationale = f"Deterministic structural edit for {candidate['kind']} ({candidate['id']})."
            except ValueError as exc:
                proposer_error = str(exc)
        else:
            try:
                proposal = active_proposer(prompt_ctx)
                if isinstance(proposal, list):
                    proposed_edits = proposal
                    rationale = f"Proposed {len(proposal)} edit(s) on attempt {attempt_num}."
                elif isinstance(proposal, dict) and isinstance(proposal.get("edits"), list):
                    proposed_edits = proposal["edits"]
                    rationale = str(proposal.get("rationale") or f"Attempt {attempt_num}")
                    model_meta = proposal.get("model_metadata")
                else:
                    proposer_error = "Proposer must return a dict with an 'edits' list (or a list of edits)."
            except (ValueError, RuntimeError, OSError) as exc:
                proposer_error = str(exc)

        if proposer_error is not None or not proposed_edits:
            attempts.append({
                "attempt": attempt_num,
                "prompt_tokens_est": prompt_ctx["tokens_est"],
                "rationale": rationale,
                "edits": proposed_edits or [],
                "verdict": "PROPOSER_ERROR",
                "certified": False,
                "reason": proposer_error or "Proposer returned empty edits.",
                "graph_delta": None,
                "test_summary": None,
                "test_tail": None,
                "model_metadata": model_meta,
            })
            if active_proposer is None:
                break
            continue

        ver = verify_refactor(
            index,
            revision=base_sha,
            scope=scope,
            candidate_id=candidate["id"],
            edits=proposed_edits,
            intent=candidate["intent"],
            test_cmd=test_cmd,
            auto_select_tests=auto_select_tests,
            max_selected_tests=max_selected_tests,
            timeout=timeout,
            repo_path_override=repo_path_override,
            extra_pythonpath=extra_pythonpath,
            setup_files=setup_files,
            record_db=None,
        )
        final_verification = ver
        cand_tests = ver.get("candidate_tests") or {}
        attempts.append({
            "attempt": attempt_num,
            "prompt_tokens_est": prompt_ctx["tokens_est"],
            "rationale": rationale,
            "edits": proposed_edits,
            "verdict": ver["verdict"],
            "certified": ver["certified"],
            "reason": ver["reason"],
            "graph_delta": ver["graph_delta"],
            "test_summary": cand_tests.get("summary"),
            "test_tail": cand_tests.get("tail"),
            "model_metadata": model_meta,
        })
        if ver["certified"]:
            certified_edits = proposed_edits
            break
        if active_proposer is None or ver["verdict"] == "INCONCLUSIVE_BASELINE_FAILED":
            # Deterministic mode has no retry loop, and failing baseline cannot be fixed by retrying edits
            break

    final_verdict = attempts[-1]["verdict"] if attempts else None
    certified = certified_edits is not None
    status = "CERTIFIED" if certified else "EXHAUSTED_REJECTED"

    if record_db is not None and final_verification is not None:
        final_verification["verification_id"] = record_verification(record_db, final_verification)

    payload = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "index": index_identity(index),
        "base_sha": base_sha,
        "scope": scope,
        "status": status,
        "certified": certified,
        "candidate_id": candidate["id"],
        "candidate": {
            "id": candidate["id"],
            "kind": candidate["kind"],
            "intent": candidate["intent"],
            "gain_summary": candidate["gain_summary"],
            "behavioral_warning": candidate.get("details", {}).get("behavioral_warning"),
            "predicted_outcome": candidate["predicted_outcome"],
        },
        "attempts_used": len(attempts),
        "max_attempts": max_attempts,
        "final_verdict": final_verdict,
        "certified_edits": certified_edits,
        "final_verification": final_verification,
        "attempts": attempts,
    }
    return payload | {"packet_sha256": json_sha256(payload)}

# --- application service facade ---

from git_advisor.application.verifier import VerifyService


class AgentLoopService(VerifyService):
    """Alias with an explicit agent-loop entry point for MCP/CLI adapters."""

    def run(self, **kwargs):
        return self.agent_loop(**kwargs)
