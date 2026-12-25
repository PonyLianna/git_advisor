"""Statistical promotion gate for paired A/B evaluations (zero external dependencies).

Provides:
- ``mcnemar_pvalue(n10, n01)`` — exact two-sided McNemar binomial p-value on discordant pairs;
- ``VilleEProcess`` — anytime-valid sequential test martingale (Ville's inequality);
- ``check_budget_parity`` — blocks accuracy gains bought by hidden token/call inflation;
- ``evaluate_paired`` — key-aligned comparison with ``pinned_keys`` regression guard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Mapping


def mcnemar_pvalue(n10: int, n01: int) -> float:
    """Exact two-sided McNemar test on discordant paired outcomes (n10 rescued, n01 broken)."""
    n10 = max(0, int(n10))
    n01 = max(0, int(n01))
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    # Sum binomial probabilities P(X <= k) under Binomial(n, 0.5), doubled for two-sided test.
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, round(2.0 * tail, 6))


@dataclass
class VilleEProcess:
    """Anytime-valid sequential e-process on discordant pairs (+1 rescued, -1 broken).

    Under the null H0: P(rescued | discordant) <= 0.5, each multiplier (1 + lam * d) with
    d in {-1, +1} and lam in (0, 1) has expectation <= 1. By Ville's inequality,
    P(exists t: e_value >= 1/alpha) <= alpha regardless of optional stopping.
    """

    alpha: float = 0.05
    lam: float = 0.45
    e_value: float = 1.0
    max_e_value: float = 1.0
    steps: int = 0
    history: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        if not (0.0 < self.lam < 1.0):
            raise ValueError("lam must be in (0, 1)")

    @property
    def threshold(self) -> float:
        return 1.0 / self.alpha

    @property
    def rejects(self) -> bool:
        return self.max_e_value >= self.threshold

    def update(self, outcome: int) -> float:
        """Feed one discordant outcome: +1 (candidate rescued), -1 (candidate broke), 0 (tie)."""
        if outcome == 0:
            return self.e_value
        sign = 1.0 if outcome > 0 else -1.0
        self.e_value *= (1.0 + self.lam * sign)
        self.steps += 1
        if self.e_value > self.max_e_value:
            self.max_e_value = self.e_value
        self.history.append(round(self.e_value, 6))
        return self.e_value

    def feed_counts(self, n10: int, n01: int) -> float:
        """Feed deterministic interleaved discordant pairs (order-invariant product)."""
        total = max(0, int(n10)) + max(0, int(n01))
        if total == 0:
            return self.e_value
        # Product of multipliers is commutative; interleave to keep trajectory smooth.
        r, b = max(0, int(n10)), max(0, int(n01))
        while r > 0 or b > 0:
            if r > 0:
                self.update(+1)
                r -= 1
            if b > 0:
                self.update(-1)
                b -= 1
        return self.e_value


def check_budget_parity(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    max_token_ratio: float = 1.15,
    max_call_ratio: float = 1.15,
) -> dict[str, Any]:
    """Verify candidate did not buy quality by inflating token budget or tool/LLM calls."""
    checks: list[dict[str, Any]] = []
    b_tok = float(baseline.get("tokens", 0) or 0)
    c_tok = float(candidate.get("tokens", 0) or 0)
    if b_tok > 0:
        tok_ratio = round(c_tok / b_tok, 4)
        checks.append({
            "metric": "token_ratio",
            "baseline": b_tok,
            "candidate": c_tok,
            "ratio": tok_ratio,
            "max_ratio": max_token_ratio,
            "passed": tok_ratio <= max_token_ratio,
        })
    b_calls = float(baseline.get("calls", baseline.get("tool_calls", 0)) or 0)
    c_calls = float(candidate.get("calls", candidate.get("tool_calls", 0)) or 0)
    if b_calls > 0:
        call_ratio = round(c_calls / b_calls, 4)
        checks.append({
            "metric": "call_ratio",
            "baseline": b_calls,
            "candidate": c_calls,
            "ratio": call_ratio,
            "max_ratio": max_call_ratio,
            "passed": call_ratio <= max_call_ratio,
        })
    return {
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
    }


def evaluate_paired(
    baseline_by_key: Mapping[str, bool],
    candidate_by_key: Mapping[str, bool],
    *,
    pinned_keys: Iterable[str] = (),
    alpha: float = 0.05,
    max_broken: int = 0,
    require_significant: bool = False,
    baseline_budget: Mapping[str, Any] | None = None,
    candidate_budget: Mapping[str, Any] | None = None,
    max_token_ratio: float = 1.15,
    max_call_ratio: float = 1.15,
) -> dict[str, Any]:
    """Evaluate paired pass/fail outcomes over identical task keys with statistical & pinned guards."""
    common = sorted(set(baseline_by_key) & set(candidate_by_key))
    pinned = set(pinned_keys)
    n11 = n00 = 0
    rescued: list[str] = []
    broken: list[str] = []
    for key in common:
        b_ok = bool(baseline_by_key[key])
        c_ok = bool(candidate_by_key[key])
        if b_ok and c_ok:
            n11 += 1
        elif not b_ok and not c_ok:
            n00 += 1
        elif not b_ok and c_ok:
            rescued.append(key)
        else:
            broken.append(key)

    n10 = len(rescued)
    n01 = len(broken)
    pinned_broken = sorted(k for k in broken if k in pinned)
    p_value = mcnemar_pvalue(n10, n01)
    eproc = VilleEProcess(alpha=alpha)
    eproc.feed_counts(n10, n01)

    parity = (
        check_budget_parity(
            baseline_budget, candidate_budget,
            max_token_ratio=max_token_ratio, max_call_ratio=max_call_ratio,
        )
        if (baseline_budget is not None and candidate_budget is not None)
        else {"passed": True, "checks": []}
    )

    reasons: list[str] = []
    if pinned_broken:
        reasons.append(f"pinned_regression:{','.join(pinned_broken)}")
    if n01 > max_broken:
        reasons.append(f"broken_exceeds_limit:{n01}>{max_broken}")
    if not parity["passed"]:
        reasons.append("budget_parity_failed")
    if n10 < n01:
        reasons.append(f"net_regression:{n10 - n01}")

    if reasons:
        verdict = "REJECT"
    elif require_significant and not (p_value <= alpha or eproc.rejects):
        verdict = "HOLD"
        reasons.append(f"not_yet_significant:p={p_value},e={round(eproc.e_value, 3)}")
    elif n10 == 0 and n01 == 0:
        verdict = "HOLD"
        reasons.append("no_discordant_pairs")
    else:
        verdict = "PROMOTE"

    n_paired = len(common)
    b_rate = round((n11 + n01) / n_paired, 4) if n_paired else 0.0
    c_rate = round((n11 + n10) / n_paired, 4) if n_paired else 0.0
    return {
        "schema": "paired-replay-gate-v1",
        "verdict": verdict,
        "reasons": reasons,
        "n_paired": n_paired,
        "baseline_rate": b_rate,
        "candidate_rate": c_rate,
        "delta_rate": round(c_rate - b_rate, 4),
        "n11": n11,
        "n00": n00,
        "n10": n10,
        "n01": n01,
        "rescued_keys": rescued,
        "broken_keys": broken,
        "pinned_broken": pinned_broken,
        "mcnemar_p": p_value,
        "ville_e": round(eproc.e_value, 4),
        "ville_threshold": round(eproc.threshold, 4),
        "ville_rejects": eproc.rejects,
        "budget_parity": parity,
    }


_INERT_FILLER_PAD = (
    "Scaffolding paragraph of matched length. It names no function, file, library, or repair, "
    "and carries no verified content, so it tests only second-attempt prefix diversity. "
)


def make_inert_filler(target_chars: int) -> str:
    """Return inert prose of exactly `target_chars` length without code or identifiers."""
    target = max(0, int(target_chars))
    if target == 0:
        return ""
    repeats = (target // len(_INERT_FILLER_PAD)) + 2
    return (_INERT_FILLER_PAD * repeats)[:target]


def _get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def _slice_stats(rows: list[Any]) -> dict[str, Any]:
    total = len(rows)
    base_pass = sum(1 for row in rows if bool(_get(row, "base_passed", False)))
    l1_attempted = sum(1 for row in rows if bool(_get(row, "l1_attempted", False)))
    l1_rescued = sum(1 for row in rows if bool(_get(row, "l1_rescued", False)) and bool(_get(row, "l1_attempted", False)))
    l1_abstained = sum(1 for row in rows if bool(_get(row, "l1_abstained", False)))
    think_attempted = sum(1 for row in rows if bool(_get(row, "think_attempted", False)))
    think_rescued = sum(1 for row in rows if bool(_get(row, "think_rescued", False)) and bool(_get(row, "think_attempted", True)))
    think_at_cap = sum(1 for row in rows if bool(_get(row, "think_at_cap", False)))
    adapter_attempted = sum(1 for row in rows if bool(_get(row, "adapter_attempted", False)))
    adapter_rescued = sum(1 for row in rows if bool(_get(row, "adapter_rescued", False)))
    total_pass = sum(1 for row in rows if bool(_get(row, "passed", False)))
    at_cap = sum(1 for row in rows if bool(_get(row, "at_cap", False)))
    return {
        "n": total,
        "total_pass": total_pass,
        "total_rate": round(total_pass / max(1, total), 4),
        "stage1_base": {"pass": base_pass, "n": total, "rate": round(base_pass / max(1, total), 4)},
        "stage2_l1": {
            "n10": l1_rescued,
            "attempted": l1_attempted,
            "abstained": l1_abstained,
            "rate_on_attempted": round(l1_rescued / l1_attempted, 4) if l1_attempted else 0.0,
        },
        "stage3_think_fallback": {
            "n10": think_rescued,
            "attempted": think_attempted,
            "rate_on_attempted": round(think_rescued / think_attempted, 4) if think_attempted else 0.0,
            "stage3_at_cap": think_at_cap,
            "stage3_at_cap_rate": round(think_at_cap / think_attempted, 4) if think_attempted else 0.0,
        },
        "stage4_adapter": {
            "n10": adapter_rescued,
            "attempted": adapter_attempted,
            "rate_on_attempted": round(adapter_rescued / adapter_attempted, 4) if adapter_attempted else 0.0,
        },
        "at_cap": at_cap,
        "at_cap_rate": round(at_cap / max(1, total), 4),
    }


def build_passport(results: Iterable[Any], *, suite_name: str = "", **meta: Any) -> dict[str, Any]:
    """Honest multi-stage passport with separate denominators, family/independent slices, and cost shares."""
    rows = list(results)
    n = len(rows)
    overall = _slice_stats(rows)
    slices = sorted({str(_get(row, "task_slice", "independent") or "independent") for row in rows})
    if "family" not in slices:
        slices.append("family")
    if "independent" not in slices:
        slices.append("independent")
    slices = sorted(set(slices))
    by_slice = {
        name: _slice_stats([row for row in rows if str(_get(row, "task_slice", "independent") or "independent") == name])
        for name in slices
    }

    def stage_tokens(number: int) -> int:
        key = f"tokens_stage{number}"
        return sum(int(_get(row, key, 0) or 0) for row in rows)

    def stage_prompt_tokens(number: int) -> int:
        key = f"prompt_tokens_stage{number}"
        return sum(int(_get(row, key, 0) or 0) for row in rows)

    def stage_wall(number: int) -> float:
        key = f"wall_s_stage{number}"
        return sum(float(_get(row, key, 0.0) or 0.0) for row in rows)

    completion_total = sum(int(_get(row, "completion_tokens", 0) or 0) for row in rows)
    prompt_total = sum(int(_get(row, "prompt_tokens", 0) or 0) for row in rows)
    wall_total = sum(float(_get(row, "wall_s", 0.0) or 0.0) for row in rows)
    tokens = {
        "completion_total": completion_total,
        "prompt_total": prompt_total,
        **{f"tokens_stage{i}": stage_tokens(i) for i in range(1, 5)},
        **{f"prompt_tokens_stage{i}": stage_prompt_tokens(i) for i in range(1, 5)},
        **{
            f"share_stage{i}": round(stage_tokens(i) / max(1, completion_total), 4)
            for i in range(1, 5)
        },
    }
    timing = {
        "wall_s_total": round(wall_total, 2),
        **{f"wall_s_stage{i}": round(stage_wall(i), 2) for i in range(1, 5)},
        **{
            f"share_wall_stage{i}": round(stage_wall(i) / max(0.01, wall_total), 4)
            for i in range(1, 5)
        },
    }
    report: dict[str, Any] = {
        "schema": "benchmark-passport-v1",
        "suite": suite_name,
        "n_tasks": n,
        "stage_semantics": {
            "stage1_base": "base pass / N (all tasks)",
            "stage2_l1": "+rescued / attempted_l1 (conditional on stage1 failure)",
            "stage3_think_fallback": "+rescued / attempted_stage3 (conditional on stage1-2 failure)",
            "stage4_adapter": "research only; separate attempted denominator",
        },
        "scores": {**overall, "by_slice": by_slice},
        "by_slice": by_slice,
        "tokens": tokens,
        "timing": timing,
    }
    report.update(meta)
    return report
