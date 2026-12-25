"""Sandbox anti-tamper and host-secret scrubbing for isolated refactor verification.

Prevents candidate patches (especially LLM-proposed edits in ``agent_loop``) from:
1. Editing test files or pytest/packaging configs to weaken assertions;
2. Reading host API keys / tokens from subprocess environment variables;
3. Mutating, deleting, or injecting test files at runtime during test execution.
"""

from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path, PurePosixPath
import re
from typing import Mapping

from git_advisor.core.census import is_test_path


FORBIDDEN_CONFIG_NAMES = frozenset({
    "conftest.py",
    "pyproject.toml",
    "pytest.ini",
    "setup.cfg",
    "tox.ini",
    ".coveragerc",
    "mypy.ini",
    ".flake8",
})
_SKIP_SCAN_DIRS = frozenset({
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "node_modules", ".venv", "venv", ".tox",
})
_SAFE_ENV_ALLOWLIST = frozenset({
    "PATH", "PATHEXT", "PYTHONPATH", "PYTHONHOME", "PYTHONIOENCODING",
    "PYTHONUTF8", "PYTHONHASHSEED", "VIRTUAL_ENV", "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV", "SYSTEMROOT", "WINDIR", "COMSPEC", "OS",
    "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
    "LANG", "LC_ALL", "TZ", "TERM", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
    "MKL_NUM_THREADS", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
})
_SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PWD|CREDENTIAL|CREDENTIALS|"
    r"AUTH|AUTHORIZATION|BEARER|PRIVATE|PRIVKEY|COOKIE|SIGNING|APIKEY|PAT|"
    r"ACCESS_KEY|CLIENT_SECRET|DATABASE_URL|DSN)(?:$|_)"
    r"|^(?:OPENAI|ANTHROPIC|GEMINI|GOOGLE_API|HF_TOKEN|HUGGING_FACE|AWS_|"
    r"GCP_|AZURE_|GH_TOKEN|GITHUB_TOKEN|GITLAB_TOKEN|NPM_TOKEN|PYPI_TOKEN)",
    re.IGNORECASE,
)


class TestTamperError(ValueError):
    """Raised when candidate edits attempt to modify protected test or runner config files."""


def _looks_secret(key: str) -> bool:
    """Return True if an environment variable name looks like a host secret or credential."""
    upper = str(key).strip().upper()
    if not upper or upper in _SAFE_ENV_ALLOWLIST:
        return False
    return bool(_SECRET_KEY_RE.search(upper))


def scrub_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Copy an environment mapping while removing host keys, tokens, and credentials."""
    source = os.environ if environ is None else environ
    return {k: v for k, v in source.items() if not _looks_secret(k)}


def is_protected_test_or_config(rel_path: str) -> bool:
    """Return True for test files and test-runner config files protected against tampering."""
    norm = str(rel_path).replace("\\", "/").strip("/")
    if not norm:
        return False
    pure = PurePosixPath(norm)
    lower_name = pure.name.casefold()
    if lower_name in FORBIDDEN_CONFIG_NAMES:
        return True
    if is_test_path(norm):
        return True
    # Catch root-level unittest/pytest modules such as `test_app.py`.
    if len(pure.parts) == 1 and lower_name.startswith("test_") and lower_name.endswith(".py"):
        return True
    return False


def assert_edits_not_tampering(edits: list[dict]) -> None:
    """Reject any structured edit targeting a protected test or test-runner config file."""
    for idx, edit in enumerate(edits, 1):
        if not isinstance(edit, dict):
            continue
        for key in ("path", "target"):
            raw = edit.get(key)
            if raw and is_protected_test_or_config(str(raw)):
                raise TestTamperError(
                    f"Edit #{idx} targets protected test/config path {str(raw)!r} "
                    "(pass allow_test_edits=True only for intentional test updates)."
                )


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_protected_files(worktree: Path) -> dict[str, str]:
    """Compute `{rel_posix_path: sha256}` for every protected test/config file in `worktree`."""
    snapshot: dict[str, str] = {}
    if not worktree.exists():
        return snapshot
    for root, dirs, files in os.walk(worktree):
        dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_SCAN_DIRS]
        root_path = Path(root)
        for name in sorted(files):
            full = root_path / name
            rel = full.relative_to(worktree).as_posix()
            if not is_protected_test_or_config(rel):
                continue
            try:
                snapshot[rel] = _file_sha256(full)
            except OSError:
                continue
    return snapshot


def suite_digest(snapshot: Mapping[str, str]) -> str:
    """Deterministic SHA-256 fingerprint over the entire protected test suite."""
    digest = sha256()
    for rel in sorted(snapshot):
        digest.update(f"{rel}:{snapshot[rel]}\n".encode("utf-8"))
    return digest.hexdigest()


def _set_protected_mode(paths, *, readonly: bool) -> list[str]:
    """Apply a protected file mode to paths and return the paths changed successfully."""
    mode = 0o444 if readonly else 0o666
    changed: list[str] = []
    for path in paths:
        try:
            os.chmod(path, mode)
            changed.append(str(path))
        except OSError:
            continue
    return changed


def lock_protected_files(worktree: Path, rel_paths: Mapping[str, str] | list[str]) -> None:
    """Mark protected test/config files read-only (0o444) during candidate test execution."""
    _set_protected_mode((worktree / rel for rel in rel_paths), readonly=True)


def unlock_protected_files(worktree: Path, rel_paths: Mapping[str, str] | list[str]) -> None:
    """Restore write permission (0o666) so Windows TemporaryDirectory cleanup succeeds."""
    _set_protected_mode((worktree / rel for rel in rel_paths), readonly=False)


def check_protected_integrity(worktree: Path, before: Mapping[str, str]) -> dict:
    """Compare protected test/config files after test execution against the pre-run snapshot."""
    after = snapshot_protected_files(worktree)
    before_keys = set(before)
    after_keys = set(after)
    changed = sorted(k for k in (before_keys & after_keys) if before[k] != after[k])
    missing = sorted(before_keys - after_keys)
    added = sorted(after_keys - before_keys)
    tampered = bool(changed or missing or added)
    return {
        "tampered": tampered,
        "test_suite_sha": suite_digest(before),
        "protected_count": len(before),
        "changed": changed,
        "missing": missing,
        "added": added,
    }
