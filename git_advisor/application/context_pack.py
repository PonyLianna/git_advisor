"""Compact, high-signal LLM context packer and token-savings measurement."""

import json
from math import ceil
from pathlib import Path

from git_advisor.core.snapshots import canonical_bytes


SCHEMA = "llm-advisory-context-v1"


def estimate_tokens(text: str | bytes) -> int:
    """Standard ~4-chars/token BPE estimate (matches typical OpenAI/Qwen/Llama code tokenizers within ~10%)."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if not text:
        return 0
    return max(1, ceil(len(text) / 4.0))


def pack_llm_context(packet: dict, *, max_files: int = 5, max_precedents: int = 2,
                     freshness: dict | None = None) -> dict:
    """Distill a full `advisory-packet-v1` into a compact, zero-noise LLM tool payload."""
    files = []
    for item in packet.get("impact", {}).get("files", [])[:max_files]:
        entry = {
            "path": item["path"],
            "p": item["probability"],
            "why": item["sources"],
        }
        if item.get("matched_symbols"):
            entry["syms"] = item["matched_symbols"][:4]
        if item.get("witness_path"):
            entry["path_chain"] = [
                f"{hop['from']} -[{hop['relation']}:{hop['direction']}]-> {hop['target']}:{hop['line']}"
                for hop in item["witness_path"][:3]
            ]
        risk = item.get("historical_risk") or {}
        if risk.get("reverts") or risk.get("followup_fixups") or risk.get("call_cycles"):
            entry["risk_hist"] = {
                k: risk[k] for k in ("risk_score", "reverts", "followup_fixups", "call_cycles") if risk.get(k)
            }
        files.append(entry)

    blast = packet.get("blast_radius", {})
    risk_block = packet.get("problem_risk", {})
    precedents = [
        {
            "sha": p["sha"][:8],
            "file": p["file"],
            "reasons": p["reasons"],
            "subject": p["subject"][:56],
        }
        for p in risk_block.get("precedents", [])[:max_precedents]
    ]

    gate_raw = packet["confidence_gate"]
    gate_compact = {
        "status": gate_raw.get("status"),
        "reasons": gate_raw.get("reasons", []),
    }
    ood_geo = gate_raw.get("ood_geometry")
    if isinstance(ood_geo, dict) and ood_geo.get("is_ood"):
        gate_compact["ood"] = {
            "d": ood_geo.get("distance"),
            "thr": ood_geo.get("threshold"),
        }

    compact = {
        "schema": SCHEMA,
        "base": packet["base_sha"][:12],
        "intent": packet["intent"],
        "gate": gate_compact,
        "files": files,
        "subsystems": [
            {"name": s["subsystem"], "p": s["probability"]}
            for s in packet.get("impact", {}).get("subsystems", [])[:4]
        ],
        "blast": {
            "p_move": blast.get("movement_probability"),
            "est_facts": blast.get("size_point_estimate"),
            "ci90": blast.get("size_interval"),
        },
        "risk": {
            "level": risk_block.get("level"),
            "p_problem": risk_block.get("estimated_problem_probability"),
            "regime": risk_block.get("shift_regime"),
            "maturity_trust": risk_block.get("maturity_trust"),
            "precedents": precedents,
        },
    }
    diags = packet.get("coverage", {}).get("diagnostics", [])
    warnings = [f"{d['kind']}@{d['path']}" for d in diags[:4]]
    dynamic = packet.get("coverage", {}).get("dynamic_boundaries", [])
    for item in dynamic[:4]:
        warnings.append(f"dynamic:{item['kind']}@{item['path']}:{item['line']}(key={item['key']!r})")
    if warnings:
        compact["coverage_warnings"] = warnings[:8]
    if freshness and (freshness.get("commits_behind", 0) > 0 or freshness.get("diverged")
                      or freshness.get("stale_focus_files") or freshness.get("worktree_mismatch")):
        compact["freshness"] = {key: value for key, value in freshness.items() if key != "status" and value}
    if packet.get("snippets"):
        compact["snippets"] = packet["snippets"]
    cross = packet.get("cross_repo") or {}
    if cross.get("repos"):
        compact["cross_repo"] = [
            {"source": repo.get("source_name") or Path(str(repo.get("database", ""))).name,
             "files": repo.get("affected_files", [])[:4],
             "symbols": repo.get("affected_symbols", [])[:4]}
            for repo in cross["repos"][:4]
        ]
    issue_items = packet.get("issues", {}).get("items", [])
    if issue_items:
        compact["issues"] = [
            {"id": item.get("id"), "kind": item.get("kind"), "title": item.get("title"),
             "score": item.get("score"), "files": item.get("linked_files", [])[:3],
             "url": item.get("url")}
            for item in issue_items[:3]
        ]
    if packet.get("envelope", {}).get("confidence_tier"):
        compact["confidence_tier"] = packet["envelope"]["confidence_tier"]

    _trim_compact_context(compact)
    raw_bytes = canonical_bytes(compact)
    full_bytes = canonical_bytes(packet)
    return compact | {
        "token_budget": {
            "compact_bytes": len(raw_bytes),
            "compact_tokens_est": estimate_tokens(raw_bytes),
            "full_packet_tokens_est": estimate_tokens(full_bytes),
        }
    }



COMPACT_TOKEN_TARGET = 350


def _trim_compact_context(compact: dict, target: int = COMPACT_TOKEN_TARGET) -> None:
    """Trim optional detail deterministically until the compact payload fits the token budget."""
    def over() -> bool:
        return estimate_tokens(canonical_bytes(compact)) > target

    if not over():
        return
    compact.pop("coverage_warnings", None)
    files = compact.get("files") or []
    for item in files:
        item.pop("path_chain", None)
    if not over():
        return
    for item in files:
        item.pop("risk_hist", None)
    if not over():
        return
    compact.get("gate", {}).pop("ood", None)
    for item in files:
        if isinstance(item.get("syms"), list):
            item["syms"] = item["syms"][:2]
    if not over():
        return
    for item in files:
        item.pop("syms", None)
    if not over():
        return
    while len(files) > 3 and over():
        files.pop()
    subsystems = compact.get("subsystems") or []
    while len(subsystems) > 2 and over():
        subsystems.pop()
    risk = compact.get("risk") or {}
    while isinstance(risk.get("precedents"), list) and len(risk["precedents"]) > 1 and over():
        risk["precedents"].pop()
    if over():
        compact.pop("confidence_tier", None)

def render_prompt_text(compact_context: dict) -> str:
    """Render a compact LLM context dict as concise Markdown for direct prompt injection."""
    lines = [
        f"## Advisory ({compact_context['base']}) | Gate: `{compact_context['gate']['status']}`",
        f"- Intent: {compact_context['intent']}",
        f"- Blast radius: P(move)={compact_context['blast']['p_move']}, est={compact_context['blast']['est_facts']}, 90% CI={compact_context['blast']['ci90']}",
        f"- Problem risk: `{compact_context['risk']['level']}` (p={compact_context['risk']['p_problem']}, regime={compact_context['risk']['regime']})",
        "- Priority files:",
    ]
    for f in compact_context["files"]:
        chain = f" | via {'; '.join(f['path_chain'])}" if f.get("path_chain") else ""
        syms = f" | syms={','.join(f['syms'])}" if f.get("syms") else ""
        lines.append(f"  - `{f['path']}` (p={f['p']}, src={','.join(f['why'])}){syms}{chain}")
    if compact_context["risk"]["precedents"]:
        lines.append("- Risk precedents:")
        for p in compact_context["risk"]["precedents"]:
            lines.append(f"  - `{p['sha']}` ({p['file']}, {','.join(p['reasons'])}): {p['subject']}")
    if compact_context.get("coverage_warnings"):
        lines.append(f"- Coverage gaps: {', '.join(compact_context['coverage_warnings'])}")
    if compact_context.get("freshness"):
        lines.append(f"- Index freshness: {json.dumps(compact_context['freshness'], separators=(',', ':'))}")
    if compact_context.get("snippets"):
        lines.append("- Snippets:")
        for snippet in compact_context["snippets"]:
            lines.append(f"  {snippet['path']}")
            lines.extend(f"    {line}" for line in snippet["text"].splitlines())
    return "\n".join(lines)
