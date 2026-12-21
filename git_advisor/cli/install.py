"""Register git_advisor as an MCP server in coding-agent configs and install a post-commit hook."""

import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from git_advisor.core.git import decode


TARGETS = ("antigravity", "claude", "codex", "cursor", "hermes")
PRESETS = ("minimal", "review", "refactor", "full")
HOOK_MARKER = "# git-advisor:auto-index"
PRE_COMMIT_MARKER = "# git-advisor:pre-commit-gate"
JSON_TARGETS = {
    "antigravity": (".gemini", "config", "mcp_config.json"),
    "claude": (".claude.json",),
    "cursor": (".cursor", "mcp.json"),
}


def mcp_entry(preset: str = "review") -> dict:
    if preset not in PRESETS:
        raise ValueError(f"Unknown MCP preset {preset!r}; choose one of {', '.join(PRESETS)}.")
    command = sys.executable or "python"
    args = ["-m", "git_advisor", "mcp-serve"]
    if preset != "full":
        args.extend(["--preset", preset])
    return {"command": command, "args": args}


def _target_path(target: str, home: Path) -> Path:
    if target in JSON_TARGETS:
        return home.joinpath(*JSON_TARGETS[target])
    if target == "codex":
        return home / ".codex" / "config.toml"
    return home / ".hermes" / "config.yaml"


def _atomic_write(path: Path, text: str, *, backup: bool = True) -> str | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    backup_path = None
    if backup and path.is_file():
        backup_path = path.with_name(path.name + ".bak")
        backup_path.write_bytes(path.read_bytes())
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)
    return str(backup_path) if backup_path else None


def _merge_json(path: Path, entry: dict, *, dry_run: bool) -> dict:
    data: dict = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Could not parse MCP config {path}: {error}") from error
        if not isinstance(data, dict):
            raise ValueError(f"MCP config {path} must contain a JSON object.")
    servers = data.get("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValueError(f"'mcpServers' in {path} must be an object.")
    changed = servers.get("git_advisor") != entry or "mcpServers" not in data
    if not changed:
        return {"path": str(path), "changed": False, "dry_run": dry_run, "backup": None}
    servers["git_advisor"] = entry
    data["mcpServers"] = servers
    text = json.dumps(data, indent=2) + "\n"
    if dry_run:
        return {"path": str(path), "changed": True, "dry_run": True, "backup": None}
    backup = _atomic_write(path, text)
    return {"path": str(path), "changed": True, "dry_run": False, "backup": backup}


def _codex_block(entry: dict) -> str:
    args = ", ".join(json.dumps(item) for item in entry["args"])
    return (f"[mcp_servers.git_advisor]\n"
            f"command = {json.dumps(entry['command'])}\n"
            f"args = [{args}]\n")


def _merge_codex(path: Path, entry: dict, *, dry_run: bool) -> dict:
    existing = path.read_text(encoding="utf-8-sig") if path.is_file() else ""
    if "[mcp_servers.git_advisor]" in existing:
        return {"path": str(path), "changed": False, "dry_run": dry_run, "backup": None}
    block = _codex_block(entry)
    text = (existing.rstrip() + "\n\n" + block) if existing.strip() else block
    if dry_run:
        return {"path": str(path), "changed": True, "dry_run": True, "backup": None}
    backup = _atomic_write(path, text)
    return {"path": str(path), "changed": True, "dry_run": False, "backup": backup}


def _yaml_block(entry: dict, indent: str = "") -> str:
    args = "\n".join(f"{indent}    - {json.dumps(item)}" for item in entry["args"])
    return (f"{indent}  git_advisor:\n"
            f"{indent}    command: {json.dumps(entry['command'])}\n"
            f"{indent}    args:\n{args}\n")


_YAML_MCP_KEY_RE = re.compile(r"^([ \t]*)mcp_servers\s*:\s*(.*)$")


def _strip_yaml_comment(value: str) -> str:
    in_quote: str | None = None
    for index, ch in enumerate(value):
        if in_quote:
            if ch == in_quote:
                in_quote = None
        elif ch in {"'", '"'}:
            in_quote = ch
        elif ch == "#":
            return value[:index].strip()
    return value.strip()


def _merge_hermes(path: Path, entry: dict, *, dry_run: bool) -> dict:
    existing = path.read_text(encoding="utf-8-sig") if path.is_file() else ""
    lines = existing.splitlines()
    key_index: int | None = None
    key_indent = ""
    key_rest = ""
    for i, line in enumerate(lines):
        if line.lstrip().startswith("#"):
            continue
        match = _YAML_MCP_KEY_RE.match(line)
        if match:
            key_index = i
            key_indent = match.group(1)
            key_rest = _strip_yaml_comment(match.group(2))
            break

    if key_index is not None:
        if key_rest and key_rest not in {"{}", "[]", "null", "~"}:
            raise ValueError(
                f"{path} uses an inline mcp_servers value ({key_rest}); "
                "convert mcp_servers to a block mapping (or remove the inline value) and re-run install."
            )
        # Check whether git_advisor is already configured under this mcp_servers mapping
        has_entry = False
        for line in lines[key_index + 1:]:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent_len = len(line) - len(line.lstrip(" \t"))
            if indent_len <= len(key_indent):
                break
            if stripped.startswith("git_advisor:"):
                has_entry = True
                break
        if has_entry:
            return {"path": str(path), "changed": False, "dry_run": dry_run, "backup": None}
        block = _yaml_block(entry, indent=key_indent).splitlines()
        if key_rest in {"{}", "[]", "null", "~"}:
            lines[key_index] = f"{key_indent}mcp_servers:"
        lines[key_index + 1:key_index + 1] = block
        text = "\n".join(lines) + "\n"
    else:
        text = (existing.rstrip() + "\n\n" if existing.strip() else "") + "mcp_servers:\n" + _yaml_block(entry)
    if dry_run:
        return {"path": str(path), "changed": True, "dry_run": True, "backup": None}
    backup = _atomic_write(path, text)
    return {"path": str(path), "changed": True, "dry_run": False, "backup": backup}


def _git_dir(repo_dir: Path) -> Path:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo_dir), "rev-parse", "--absolute-git-dir"],
        capture_output=True, check=False, timeout=5,
    )
    if result.returncode:
        raise ValueError(f"Not a Git repository: {repo_dir}")
    return Path(decode(result.stdout).strip())


def hook_script() -> str:
    python = sys.executable.replace("\\", "/")
    command = shlex.quote(python) if any(ch in python for ch in " \t'\"") else python
    return (
        f"{HOOK_MARKER}\n"
        "[ -f .git-advisor.sqlite ] || exit 0\n"
        "LOCK=\".git/git-advisor.index.lock\"\n"
        "COOLDOWN=\".git/git-advisor.fail\"\n"
        "if ! mkdir \"$LOCK\" 2>/dev/null; then exit 0; fi\n"
        "if [ -f \"$COOLDOWN\" ]; then\n"
        "    now=$(date +%s 2>/dev/null || echo 0); last=$(cat \"$COOLDOWN\" 2>/dev/null || echo 0);\n"
        "    if [ $((now - last)) -lt 300 ]; then rmdir \"$LOCK\" 2>/dev/null; exit 0; fi\n"
        "fi\n"
        f"({command} -m git_advisor --db .git-advisor.sqlite index . >/dev/null 2>&1 || touch \"$COOLDOWN\"; rmdir \"$LOCK\" 2>/dev/null) &\n"
        "exit 0\n"
    )


def install_hook(repo_dir: Path, *, dry_run: bool = False) -> dict:
    hooks = _git_dir(Path(repo_dir).resolve()) / "hooks"
    hook = hooks / "post-commit"
    existing = hook.read_text(encoding="utf-8", errors="replace") if hook.is_file() else ""
    if HOOK_MARKER in existing:
        return {"path": str(hook), "changed": False, "dry_run": dry_run}
    script = hook_script()
    if existing.strip():
        text = existing.rstrip() + "\n" + script
    else:
        text = "#!/bin/sh\n" + script
    if dry_run:
        return {"path": str(hook), "changed": True, "dry_run": True}
    hooks.mkdir(parents=True, exist_ok=True)
    temp = hook.with_name("post-commit.tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(hook)
    try:
        os.chmod(hook, 0o755)
    except OSError:
        pass
    return {"path": str(hook), "changed": True, "dry_run": False}


def pre_commit_script() -> str:
    python = sys.executable.replace("\\", "/")
    command = shlex.quote(python) if any(ch in python for ch in " \t'\"") else python
    return (
        f"{PRE_COMMIT_MARKER}\n"
        "[ -f .git-advisor.sqlite ] || exit 0\n"
        f"verdict=$({command} -m git_advisor --db .git-advisor.sqlite gate --staged 2>/dev/null"
        " | grep '\"verdict\"' | head -n 1 | sed 's/.*: \"//;s/\".*//')\n"
        "if [ \"$verdict\" = \"BLOCK\" ]; then echo \"git-advisor gate: BLOCK (commit aborted; run gate --staged for details)\" >&2; exit 1; fi\n"
        "exit 0\n"
    )


def install_pre_commit_gate(repo_dir: Path, *, dry_run: bool = False) -> dict:
    hooks = _git_dir(Path(repo_dir).resolve()) / "hooks"
    hook = hooks / "pre-commit"
    existing = hook.read_text(encoding="utf-8", errors="replace") if hook.is_file() else ""
    if PRE_COMMIT_MARKER in existing:
        return {"path": str(hook), "changed": False, "dry_run": dry_run}
    script = pre_commit_script()
    if existing.strip():
        text = existing.rstrip() + "\n" + script
    else:
        text = "#!/bin/sh\n" + script
    if dry_run:
        return {"path": str(hook), "changed": True, "dry_run": True}
    hooks.mkdir(parents=True, exist_ok=True)
    temp = hook.with_name("pre-commit.tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(hook)
    try:
        os.chmod(hook, 0o755)
    except OSError:
        pass
    return {"path": str(hook), "changed": True, "dry_run": False}


def install(target: str, *, dry_run: bool = False, with_hook: bool = False,
            repo_dir: Path | None = None, home: Path | None = None,
            preset: str = "review", with_gate: bool = False) -> dict:
    target = target.strip().lower()
    if target not in TARGETS:
        raise ValueError(f"Unknown install target {target!r}; choose one of {', '.join(TARGETS)}.")
    home_path = Path(home).expanduser() if home is not None else Path.home()
    path = _target_path(target, home_path)
    entry = mcp_entry(preset)
    if target in JSON_TARGETS:
        config = _merge_json(path, entry, dry_run=dry_run)
    elif target == "codex":
        config = _merge_codex(path, entry, dry_run=dry_run)
    else:
        config = _merge_hermes(path, entry, dry_run=dry_run)
    result = {"target": target, "dry_run": dry_run, "config": config}
    if with_hook:
        result["hook"] = install_hook(repo_dir or Path.cwd(), dry_run=dry_run)
    if with_gate:
        result["pre_commit_gate"] = install_pre_commit_gate(repo_dir or Path.cwd(), dry_run=dry_run)
    return result
