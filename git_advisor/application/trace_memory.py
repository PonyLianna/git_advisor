"""Deterministic test-failure summarization, traceback normalization, and L1 verified memory.

Provides zero-GPU, stdlib-only primitives for ``agent_loop`` and ``git_advisor_verifications``:
- ``parse_test_output`` — compact summary (<= 420 chars) and monotonic stage ranking
  (``syntax (0) < runtime (1) < assert (2) < ok (3)``) for both ``unittest`` and ``pytest``;
- ``normalize_traceback`` — path/line-invariant failure signature (``EXC=... KIND=... MSG=...``);
- ``extract_patch_strategy`` — identifier-abstracted patch rule (never full foreign files);
- ``ConformalAbstainCalibrator`` & ``retrieve_l1_memory`` — R1 behavioral retrieval
  (``0.65 * trace_sim + 0.35 * lexical_cosine``) with Jaccard deduplication and CRC abstention.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Iterable, Mapping

from git_advisor.application.witness import QUARANTINED

STAGE_RANK: dict[str, int] = {
    "syntax": 0,
    "runtime": 1,
    "assert": 2,
    "ok": 3,
}

_UNITTEST_RAN_RE = re.compile(r"Ran\s+(\d+)\s+tests?\s+in\s+[\d.]+s")
_UNITTEST_FAIL_RE = re.compile(r"failures=(\d+)")
_UNITTEST_ERR_RE = re.compile(r"errors=(\d+)")
_PYTEST_PASSED_RE = re.compile(r"(\d+)\s+passed")
_PYTEST_FAILED_RE = re.compile(r"(\d+)\s+failed")
_PYTEST_ERROR_RE = re.compile(r"(\d+)\s+errors?")
_EXC_LINE_RE = re.compile(
    r"^\s*(?:E\s+)?([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Exit|Failure))(?::\s*(.*))?$"
)
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\",:)]+")
_UNIX_PATH_RE = re.compile(r"/(?:[\w.-]+/)+[\w.-]+")
_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
_LINE_NO_RE = re.compile(r"\bline\s+\d+\b", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_QUOTED_RE = re.compile(r"(['\"])(?:\\.|[^\\])*?\1")
_DEF_NAME_RE = re.compile(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")


@dataclass(frozen=True)
class TestSummary:
    stage: str
    stage_rank: int
    passed_count: int
    failed_count: int
    error_count: int
    summary_line: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "stage_rank": self.stage_rank,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "error_count": self.error_count,
            "summary_line": self.summary_line,
        }


def _detect_stage(text: str, *, passed: bool, timed_out: bool) -> str:
    if passed:
        return "ok"
    if timed_out:
        return "runtime"
    if re.search(r"\b(?:SyntaxError|IndentationError|TabError)\b", text):
        return "syntax"
    if re.search(r"\b(?:AssertionError|FAIL:|FAILED\b.*failures=)\b", text) or re.search(r"^\s*E\s+assert\b", text, re.M):
        return "assert"
    return "runtime"


def parse_test_output(text: str, *, returncode: int = 1, timed_out: bool = False) -> TestSummary:
    """Parse unittest or pytest output into a compact (<=420 chars) summary and monotonic stage."""
    raw = str(text or "")
    ok = (returncode == 0) and not timed_out
    stage = _detect_stage(raw, passed=ok, timed_out=timed_out)

    passed_n = failed_n = error_n = 0
    if _PYTEST_PASSED_RE.search(raw) or _PYTEST_FAILED_RE.search(raw):
        m_p = _PYTEST_PASSED_RE.search(raw)
        m_f = _PYTEST_FAILED_RE.search(raw)
        m_e = _PYTEST_ERROR_RE.search(raw)
        passed_n = int(m_p.group(1)) if m_p else 0
        failed_n = int(m_f.group(1)) if m_f else 0
        error_n = int(m_e.group(1)) if m_e else 0
    elif m_ran := _UNITTEST_RAN_RE.search(raw):
        total = int(m_ran.group(1))
        m_f = _UNITTEST_FAIL_RE.search(raw)
        m_e = _UNITTEST_ERR_RE.search(raw)
        failed_n = int(m_f.group(1)) if m_f else 0
        error_n = int(m_e.group(1)) if m_e else 0
        passed_n = max(0, total - failed_n - error_n)

    # Extract concise diagnostic line (last exception line or non-empty tail line)
    diag = ""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if _EXC_LINE_RE.match(ln):
            diag = ln
            break
    if not diag and lines:
        diag = lines[-1]
    prefix = f"[{stage}] pass={passed_n} fail={failed_n} err={error_n}"
    if timed_out:
        prefix += " (TIMEOUT)"
    line = f"{prefix} | {diag}" if diag else prefix
    if len(line) > 420:
        line = line[:417] + "..."
    return TestSummary(
        stage=stage,
        stage_rank=STAGE_RANK[stage],
        passed_count=passed_n,
        failed_count=failed_n,
        error_count=error_n,
        summary_line=line,
    )


def _progress_key(summary: TestSummary | Mapping[str, Any]) -> tuple[int, int, int, int]:
    if isinstance(summary, TestSummary):
        return (summary.stage_rank, summary.passed_count, -summary.error_count, -summary.failed_count)
    return (
        int(summary.get("stage_rank", 0)),
        int(summary.get("passed_count", 0)),
        -int(summary.get("error_count", 0)),
        -int(summary.get("failed_count", 0)),
    )


def is_better_attempt(candidate: TestSummary | Mapping[str, Any], best: TestSummary | Mapping[str, Any] | None) -> bool:
    if best is None:
        return True
    return _progress_key(candidate) > _progress_key(best)


def compare_progress(current: TestSummary | Mapping[str, Any], previous: TestSummary | Mapping[str, Any] | None) -> str:
    if previous is None:
        return "initial"
    cur_k = _progress_key(current)
    prev_k = _progress_key(previous)
    if cur_k > prev_k:
        return "improved"
    if cur_k < prev_k:
        return "regressed"
    return "stalled"


def _scrub_message(msg: str) -> str:
    cleaned = _WIN_PATH_RE.sub("<PATH>", msg)
    cleaned = _UNIX_PATH_RE.sub("<PATH>", cleaned)
    cleaned = _HEX_RE.sub("<ADDR>", cleaned)
    cleaned = _LINE_NO_RE.sub("line <N>", cleaned)
    cleaned = _QUOTED_RE.sub("<STR>", cleaned)
    cleaned = _NUM_RE.sub("<N>", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned[:160]


def _detect_assert_kind(exc_name: str, raw_text: str, msg: str) -> str:
    low_exc = exc_name.casefold()
    low_all = (raw_text + "\n" + msg).casefold()
    if "syntax" in low_exc or "indentation" in low_exc:
        return "syntax_error"
    if "import" in low_exc or "modulenotfound" in low_exc:
        return "import_error"
    if "attribute" in low_exc:
        return "attr_error"
    if "keyerror" in low_exc:
        return "key_error"
    if "typeerror" in low_exc:
        return "type_mismatch"
    if "warning" in low_all and ("stacklevel" in low_all or "lineno" in low_all or "warnings.warn" in low_all):
        return "warning_stacklevel"
    if "assert" in low_exc or "fail" in low_all:
        if "{" in msg and "}" in msg:
            return "dict_mismatch"
        if "[" in msg and "]" in msg:
            return "list_mismatch"
        if "none" in msg.casefold():
            return "none_check"
        if "!=" in msg or "==" in msg or "not equal" in msg.casefold():
            return "value_mismatch"
        return "assertion"
    return "runtime_error"


def normalize_traceback(text: str) -> str:
    """Return an invariant failure signature `EXC=... KIND=... MSG=...` (empty if no failure)."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    exc_name = ""
    exc_msg = ""
    for line in reversed(raw.splitlines()):
        m = _EXC_LINE_RE.match(line.strip())
        if m:
            exc_name = m.group(1).rsplit(".", 1)[-1]
            exc_msg = (m.group(2) or "").strip()
            break
    if not exc_name:
        if "TIMEOUT" in raw:
            exc_name = "TimeoutError"
            exc_msg = "test timeout"
        else:
            return ""
    kind = _detect_assert_kind(exc_name, raw, exc_msg)
    scrubbed = _scrub_message(exc_msg)
    return f"EXC={exc_name} KIND={kind} MSG={scrubbed}".strip()


def extract_patch_strategy(edits: Iterable[Mapping[str, Any]], *, kind: str = "", intent: str = "") -> str:
    """Extract a compact, identifier-abstracted transformation rule (no full foreign code)."""
    ops: list[str] = []
    for edit in edits or ():
        if not isinstance(edit, Mapping):
            continue
        op = str(edit.get("op") or "edit").lower()
        path = str(edit.get("path") or "")
        ext = path.rsplit(".", 1)[-1] if "." in path else "file"
        if op == "delete_function":
            ops.append(f"delete_function(in *.{ext})")
        elif op == "replace_symbol_body":
            ops.append(f"replace_symbol_body(preserve signature in *.{ext})")
        elif op == "insert_after_symbol":
            ops.append(f"insert_after_symbol(in *.{ext})")
        elif op == "move":
            ops.append(f"move(*.{ext} -> target_pkg)")
        elif op == "replace":
            ops.append(f"replace_snippet(in *.{ext})")
        elif op == "write":
            ops.append(f"write(*.{ext})")
        elif op == "delete_file":
            ops.append(f"delete_file(*.{ext})")
        else:
            ops.append(op)
    unique_ops = list(dict.fromkeys(ops))[:4]
    rule = "; ".join(unique_ops) if unique_ops else "structured_edit"
    prefix = f"[{kind}] " if kind else ""
    hint = f" — {_scrub_message(intent)[:90]}" if intent else ""
    return f"{prefix}{rule}{hint}"


def _tokens(text: str) -> Counter[str]:
    return Counter(_TOKEN_RE.findall(str(text or "").casefold()))


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    if dot <= 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / max(na * nb, 1e-12)


def _jaccard(a: Counter[str], b: Counter[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def mask_function_name(text: str) -> str:
    """Mask the primary `def <name>` identifier to `__fn__` so function names do not leak into similarity."""
    raw = str(text or "")
    match = _DEF_NAME_RE.search(raw)
    if not match:
        return raw
    fn = match.group(1)
    return re.sub(r"\b" + re.escape(fn) + r"\b", "__fn__", raw)


def trace_similarity(sig_a: str, sig_b: str) -> float:
    """Compute structural similarity in [0, 1] between two normalized traceback signatures."""
    sig_a = mask_function_name(str(sig_a or ""))
    sig_b = mask_function_name(str(sig_b or ""))
    if not sig_a or not sig_b:
        return 0.0
    if sig_a == sig_b:
        return 1.0
    return _cosine(_tokens(sig_a), _tokens(sig_b))


class ConformalAbstainCalibrator:
    """Online conformal risk-control (CRC) abstention threshold over retrieval scores.

    Given calibration scores of *non-helpful* / false-positive retrievals, computes the
    finite-sample quantile ``tau_hat(alpha)`` so the false-injection rate stays <= ``alpha``.
    Requires at least ``ceil(1 / alpha) - 1`` calibration scores; otherwise falls back to
    conservative abstention (strict threshold ``cold_start_threshold``).
    """

    def __init__(self, *, alpha: float = 0.15, cold_start_threshold: float = 0.65):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.cold_start_threshold = float(cold_start_threshold)
        self.negative_scores: list[float] = []

    @property
    def min_cal_size(self) -> int:
        return max(1, math.ceil(1.0 / self.alpha) - 1)

    @property
    def calibrated(self) -> bool:
        return len(self.negative_scores) >= self.min_cal_size

    def observe(self, score: float, *, helpful: bool) -> None:
        if not helpful:
            self.negative_scores.append(float(score))

    def threshold(self) -> float:
        if not self.calibrated:
            return self.cold_start_threshold
        ordered = sorted(self.negative_scores)
        n = len(ordered)
        idx = min(n - 1, max(0, math.ceil((n + 1) * (1.0 - self.alpha)) - 1))
        return float(ordered[idx])

    def accept(self, score: float) -> bool:
        return float(score) >= self.threshold()


def retrieve_l1_memory(
    records: Iterable[Mapping[str, Any]],
    *,
    fail_sig: str = "",
    query_text: str = "",
    kind: str = "",
    calibrator: ConformalAbstainCalibrator | None = None,
    limit: int = 3,
    include_quarantined: bool = False,
) -> dict[str, Any]:
    """Retrieve CRC-gated certified strategies and rejected anti-precedents from past verifications."""
    cal = calibrator or ConformalAbstainCalibrator()
    q_tok = _tokens(query_text)
    positives: list[dict[str, Any]] = []
    anti: list[dict[str, Any]] = []

    for rec in records:
        verdict = str(rec.get("verdict") or "")
        mem = rec.get("l1_memory_entry") if isinstance(rec.get("l1_memory_entry"), Mapping) else {}
        provenance = str(rec.get("provenance") or mem.get("provenance") or "")
        if provenance in QUARANTINED and not include_quarantined:
            continue
        rec_sig = str(mem.get("fail_sig") or rec.get("fail_sig") or "")
        rec_intent = str(rec.get("intent") or "")
        rec_kind = str(rec.get("kind") or "")
        strategy = str(mem.get("strategy_abs") or rec.get("strategy_abs") or "")
        if not strategy and rec.get("applied_edits"):
            strategy = extract_patch_strategy(rec.get("applied_edits", ()), kind=rec_kind, intent=rec_intent)

        e_text = f"{rec_kind} {rec_intent} {strategy}"
        e_tok = _tokens(e_text)
        # Skip near-identical self-duplicates (Jaccard > 0.90)
        if q_tok and _jaccard(q_tok, e_tok) > 0.90 and not (fail_sig and rec_sig):
            continue

        t_sim = trace_similarity(fail_sig, rec_sig) if (fail_sig and rec_sig) else 0.0
        l_sim = _cosine(q_tok, e_tok)
        kind_bonus = 0.12 if (kind and rec_kind == kind) else 0.0
        score = round(min(1.0, (0.65 * t_sim + 0.35 * l_sim) + kind_bonus) if fail_sig else min(1.0, l_sim + kind_bonus), 4)

        entry = {
            "verification_id": rec.get("verification_id"),
            "verdict": verdict,
            "kind": rec_kind,
            "provenance": provenance,
            "repo": rec.get("repo") or "",
            "score": score,
            "fail_sig": rec_sig,
            "strategy_abs": strategy,
            "reason": str(rec.get("reason") or "")[:180],
        }
        if verdict == "CERTIFIED_SAFE" and strategy:
            if cal.accept(score):
                positives.append(entry)
        elif verdict.startswith("REJECTED_") and (score >= 0.45 or (fail_sig and t_sim >= 0.5)):
            anti.append(entry)

    positives.sort(key=lambda item: -item["score"])
    anti.sort(key=lambda item: -item["score"])
    return {
        "threshold": round(cal.threshold(), 4),
        "calibrated": cal.calibrated,
        "positive_rules": positives[:limit],
        "anti_precedents": anti[:limit],
    }
