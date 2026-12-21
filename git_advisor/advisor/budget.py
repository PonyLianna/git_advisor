"""Token-budget engine: ranked units degrade Full -> Skeleton -> Dropped under a token cap."""

from dataclasses import dataclass
import re

from .context_pack import estimate_tokens


FILE_SHARE_PERCENT = 70.0

_PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.DOTALL)
_SECRET_RES = (
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{10,}"),
)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)


@dataclass(frozen=True)
class BudgetUnit:
    id: str
    full: str
    skeleton: str
    group: str = ""


def sanitize_secrets(text: str) -> str:
    """Redact common credential shapes before returning snippets or documents to the caller."""
    if not text:
        return text
    cleaned = _PRIVATE_KEY_RE.sub("[REDACTED PRIVATE KEY]", text)
    for pattern in _SECRET_RES:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    return cleaned


def _render(units: list[BudgetUnit], states: list[int]) -> str:
    parts = []
    for unit, state in zip(units, states, strict=True):
        if state == 0:
            parts.append(unit.full)
        elif state == 1:
            parts.append(unit.skeleton)
    return "\n".join(parts)


def _states_for_step(units: list[BudgetUnit], step: int) -> list[int]:
    count = len(units)
    if step <= count:
        return [1 if index >= count - step else 0 for index in range(count)]
    dropped = step - count
    return [2 if index >= count - dropped else 1 for index in range(count)]


def _feasible(units: list[BudgetUnit], states: list[int], max_tokens: int, share_limit: float) -> bool:
    rendered = _render(units, states)
    if estimate_tokens(rendered) > max_tokens:
        return False
    groups: dict[str, list[str]] = {}
    for unit, state in zip(units, states, strict=True):
        if state == 2:
            continue
        text = unit.full if state == 0 else unit.skeleton
        groups.setdefault(unit.group or unit.id, []).append(text)
    if len(groups) > 1:
        for texts in groups.values():
            if estimate_tokens("\n".join(texts)) > share_limit:
                return False
    return True


def fit_units(units: list[BudgetUnit], max_tokens: int, *,
              file_share_percent: float = FILE_SHARE_PERCENT,
              next_call: dict | str | None = None) -> dict:
    """Pick the minimal degradation step (Full -> Skeleton -> Dropped) that fits `max_tokens`."""
    if max_tokens < 0:
        raise ValueError("max_tokens must be nonnegative.")
    if not units:
        return {"items": [], "tokens": 0, "max_tokens": max_tokens, "truncation": None}
    share_limit = max_tokens * file_share_percent / 100.0
    total_steps = 2 * len(units)
    if _feasible(units, _states_for_step(units, 0), max_tokens, share_limit):
        best = 0
    else:
        low, high = 0, total_steps
        if not _feasible(units, _states_for_step(units, high), max_tokens, share_limit):
            best = total_steps
        else:
            while low + 1 < high:
                middle = (low + high) // 2
                if _feasible(units, _states_for_step(units, middle), max_tokens, share_limit):
                    high = middle
                else:
                    low = middle
            best = high
    states = _states_for_step(units, best)
    levels = ("full", "skeleton", "dropped")
    items = []
    for unit, state in zip(units, states, strict=True):
        text = unit.full if state == 0 else unit.skeleton if state == 1 else ""
        items.append({"id": unit.id, "level": levels[state], "text": text})
    rendered = _render(units, states)
    tokens = estimate_tokens(rendered)
    truncation = None
    if best > 0:
        degraded = [unit.id for unit, state in zip(units, states, strict=True) if state == 1]
        dropped = [unit.id for unit, state in zip(units, states, strict=True) if state == 2]
        default_next = {"tool": "drilldown", "arguments": {"max_tokens": max(max_tokens * 2, 1)}}
        truncation = {
            "degraded_units": degraded,
            "dropped_units": dropped,
            "tokens_used": tokens,
            "max_tokens": max_tokens,
            "next_call": next_call if next_call is not None else default_next,
        }
    return {"items": items, "tokens": tokens, "max_tokens": max_tokens, "truncation": truncation}
