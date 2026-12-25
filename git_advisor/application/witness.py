"""One-bit behavioural witness: validate literal-only calls and disambiguate passing candidates."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

from git_advisor.application.sandbox_guard import scrub_env

TAG_PASS = "verified_pass"
TAG_CLUSTER = "witness:cluster_disambiguation"
TAG_EXTERNAL = "external_fix"
TAG_REPAIR = "repair_converged"
QUARANTINED = frozenset({TAG_REPAIR})

_WITNESS_MARKER = "__GIT_ADVISOR_WITNESS__:"


class InvalidWitness(ValueError):
    """The proposed witness call is not a safe literal-only bare call."""


def _literal(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (bytes, complex)):
            raise InvalidWitness(f"argument type {type(node.value).__name__} refused")
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _literal(node.operand)
        if not isinstance(value, (int, float)):
            raise InvalidWitness("unary +/- on a non-number")
        return -value if isinstance(node.op, ast.USub) else +value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [_literal(item) for item in node.elts]
        builder = {ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)]
        return builder(values)
    if isinstance(node, ast.Dict):
        if any(key is None for key in node.keys):
            raise InvalidWitness("dict unpacking (**) refused")
        return {_literal(key): _literal(value) for key, value in zip(node.keys, node.values, strict=True)}
    raise InvalidWitness(f"argument {ast.dump(node)[:80]} is not a literal")


def validate_call(call: str) -> ast.Call:
    """Accept only a bare function call with literal arguments (containers and signed numbers allowed)."""
    if not isinstance(call, str) or not call.strip():
        raise InvalidWitness("witness call must be a non-empty string")
    try:
        tree = ast.parse(call.strip(), mode="eval")
    except SyntaxError as exc:
        raise InvalidWitness(f"not a Python expression: {exc}") from exc
    node = tree.body
    if not isinstance(node, ast.Call):
        raise InvalidWitness("witness must be a call, not an expression")
    if not isinstance(node.func, ast.Name):
        raise InvalidWitness("witness must call a bare function name (attribute access refused)")
    if node.keywords:
        raise InvalidWitness("witness must use positional literals only")
    for arg in node.args:
        _literal(arg)
    return node


def _run_call(code: str, call: str, *, timeout: float = 15.0) -> str:
    source = (
        f"{code}\n\n"
        "import sys as _witness_sys\n"
        f"_witness_sys.stdout.write({_WITNESS_MARKER!r} + repr({call}) + '\\n')\n"
    )
    tmp = Path(tempfile.mkdtemp(prefix="git-advisor-witness-"))
    try:
        script = tmp / "probe.py"
        script.write_text(source, encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, str(script)], cwd=str(tmp), env=scrub_env(),
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return "<timeout>"
        except OSError as exc:
            return f"<error:{type(exc).__name__}>"
        if completed.returncode != 0:
            lines = (completed.stderr or "").strip().splitlines()
            return f"<error:{lines[-1][:120] if lines else completed.returncode}>"
        for line in (completed.stdout or "").splitlines():
            if line.startswith(_WITNESS_MARKER):
                return line[len(_WITNESS_MARKER):]
        return "<no-output>"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _is_crash(output: str) -> bool:
    return output.startswith(("<error:", "<timeout>"))


@dataclass
class DisambiguationResult:
    call: str
    outputs: list[str]
    clusters: list[list[int]]
    deterministic: bool
    crashes: list[int]
    distinguishable: bool
    selected: int | None
    tag: str
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "call": self.call,
            "outputs": self.outputs,
            "clusters": self.clusters,
            "deterministic": self.deterministic,
            "crashes": self.crashes,
            "distinguishable": self.distinguishable,
            "selected": self.selected,
            "tag": self.tag,
            "reason": self.reason,
        }

    def __getitem__(self, key: str) -> Any:
        return self.as_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.as_dict().get(key, default)

    def keys(self):
        return self.as_dict().keys()


def disambiguate_candidates(candidates: Sequence[str] | Iterable[Mapping[str, Any]],
                            call: str, *, timeout: float = 15.0,
                            repeat: int = 2) -> DisambiguationResult:
    """Run a validated literal call on candidates, verify determinism/no-crash, and cluster outputs.

    ``candidates`` may be source-code strings or mappings with a ``"code"`` key.  The witness is
    purely selection-only: no source is modified and each probe runs with a scrubbed environment.
    """
    validate_call(call)
    sources: list[str] = []
    for item in candidates:
        if isinstance(item, Mapping):
            source = item.get("code") or item.get("source") or ""
            sources.append(str(source))
        else:
            sources.append(str(item))
    if len(sources) < 2:
        return DisambiguationResult(call, [], [], False, [], False, None, "",
                                    "fewer than two passing candidates: nothing to disambiguate")
    first_outputs = [_run_call(src, call, timeout=timeout) for src in sources]
    crashes = [idx for idx, out in enumerate(first_outputs) if _is_crash(out)]
    deterministic = True
    if crashes:
        reason = f"candidate(s) crashed or timed out on witness: {crashes}"
        outputs = list(first_outputs)
    else:
        outputs = list(first_outputs)
        # Determinism check: rerun one representative of every distinct output cluster.
        representatives: list[int] = []
        seen: set[str] = set()
        for idx, out in enumerate(first_outputs):
            if out not in seen:
                seen.add(out)
                representatives.append(idx)
        rounds = max(1, int(repeat) - 1)
        for _ in range(rounds):
            for idx in representatives:
                again = _run_call(sources[idx], call, timeout=timeout)
                if again != first_outputs[idx]:
                    deterministic = False
                    reason = f"witness output is not deterministic for candidate {idx}"
                    break
            if not deterministic:
                break
        else:
            reason = ""
    grouped: dict[str, list[int]] = {}
    for idx, out in enumerate(outputs):
        grouped.setdefault(out, []).append(idx)
    clusters = sorted((sorted(idxs) for idxs in grouped.values()), key=lambda idxs: (-len(idxs), idxs[0]))
    distinguishable = bool(deterministic and not crashes and len(clusters) >= 2)
    selected = clusters[0][0] if (distinguishable and clusters) else None
    tag = TAG_CLUSTER if distinguishable else ""
    if not reason:
        if distinguishable:
            reason = f"{len(clusters)} output clusters split on {call}"
        else:
            reason = "every passing candidate agrees on the witness call"
    return DisambiguationResult(
        call=call,
        outputs=outputs,
        clusters=clusters,
        deterministic=deterministic,
        crashes=crashes,
        distinguishable=distinguishable,
        selected=selected,
        tag=tag,
        reason=reason,
    )


def tag_from_sampling(nominal_passed: int, nominal_k: int, resample_passed: bool,
                      repaired: bool) -> str:
    """Derive provenance from sampling/repair history; repair is always quarantined."""
    if repaired:
        return TAG_REPAIR
    if nominal_passed >= 2:
        return TAG_CLUSTER
    if nominal_passed == 0 and resample_passed:
        return TAG_EXTERNAL
    return TAG_PASS
