"""Index staleness and git-worktree mismatch detection against the local repository."""

from pathlib import Path
import os
import subprocess
import time

from git_advisor.core.git import Repository, decode
from git_advisor.core.source import file_uri_path

FRESHNESS_TTL_SECONDS = 2.0
_FRESHNESS_CACHE: dict[tuple, tuple[float, dict]] = {}



def _git(path: Path, *args: str, timeout: float = 2.0) -> str:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(path), *args],
        capture_output=True, check=False, timeout=timeout,
    )
    if result.returncode:
        raise ValueError(decode(result.stderr).strip() or f"Git {args[0]} failed")
    return decode(result.stdout)


def _local_repo_path(index) -> Path | None:
    settings = index.settings()
    for raw in (settings.get("source_name"), settings.get("source_key")):
        if not raw or str(raw).startswith("remote:"):
            continue
        local_uri = file_uri_path(str(raw))
        candidate = Path(local_uri if local_uri is not None else str(raw)).expanduser()
        if candidate.is_dir():
            return candidate
    return None


def read_sources(index, sha: str, paths: list[str]) -> dict[str, str]:
    """Read text files at `sha` from the local repository backing this index; skip missing/binary."""
    repo_dir = _local_repo_path(index)
    if repo_dir is None:
        return {}
    try:
        repo = Repository(repo_dir, allow_lazy_fetch=False)
    except Exception:
        return {}
    result = {}
    for path in paths:
        try:
            data = repo.run("show", f"{sha}:{path}")
        except Exception:
            continue
        if b"\0" in data[:4096]:
            continue
        result[path] = decode(data)
    return result


def _repo_identity(path: Path, timeout: float) -> tuple[str, Path, Path]:
    output = _git(path, "rev-parse", "HEAD", "--show-toplevel", "--git-common-dir", timeout=timeout)
    lines = output.strip().splitlines()
    if len(lines) < 3:
        raise ValueError("git rev-parse returned incomplete identity")
    head, top, common = lines[0], lines[1], lines[2]
    top_path = Path(top).resolve()
    common_path = (Path(common) if Path(common).is_absolute() else path / common).resolve()
    return head, top_path, common_path


def _stat_signature(path: Path) -> tuple[int, int]:
    try:
        st = os.stat(path)
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


def _head_ref_signature(git_dir: Path) -> tuple:
    """Signature that changes when HEAD's symbolic ref moves (commit/reset/pack-refs)."""
    head_path = git_dir / "HEAD"
    try:
        head_text = head_path.read_text(encoding="utf-8").strip()
    except OSError:
        head_text = ""
    ref_target = ""
    ref_sig = (0, 0)
    if head_text.startswith("ref:"):
        ref_path = git_dir / head_text[4:].strip()
        ref_sig = _stat_signature(ref_path)
        try:
            ref_target = ref_path.read_text(encoding="utf-8").strip()
        except OSError:
            ref_target = ""
    return head_text, ref_target, ref_sig, _stat_signature(git_dir / "packed-refs")


def _freshness_key(repo_dir: Path, focus_paths, cwd: Path | None, base_sha: str = "") -> tuple | None:
    git_dir = repo_dir / ".git"
    if not git_dir.is_dir():
        return None
    head_sig = _stat_signature(git_dir / "HEAD")
    index_sig = _stat_signature(git_dir / "index")
    if head_sig == (0, 0) or index_sig == (0, 0):
        return None
    cwd_key = str(Path(cwd).resolve()) if cwd is not None else ""
    focus_sigs = tuple((str(path), _stat_signature(repo_dir / path)) for path in sorted(str(p) for p in focus_paths))
    return (str(repo_dir.resolve()), str(base_sha), head_sig, _head_ref_signature(git_dir), index_sig, focus_sigs, cwd_key)


def clear_freshness_cache() -> None:
    """Clear the TTL freshness cache (useful in tests)."""
    _FRESHNESS_CACHE.clear()


def check_index_freshness(index, focus_paths: set[str] | list[str], cwd: Path | None = None,
                          timeout: float = 2.0, use_cache: bool = True) -> dict:
    """Compare indexed tip/focus files with the live local repository; never raises."""
    repo_dir = _local_repo_path(index)
    if repo_dir is None:
        return {"status": "detached"}
    try:
        tip = str(index.find(None)["sha"])
    except Exception:
        return {"status": "detached"}
    cache_key = _freshness_key(repo_dir, focus_paths, cwd, tip) if use_cache else None
    now = time.monotonic()
    if cache_key is not None:
        cached = _FRESHNESS_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) <= FRESHNESS_TTL_SECONDS:
            return dict(cached[1])
    try:
        head, top_repo, common_repo = _repo_identity(repo_dir, timeout)
    except Exception:
        return {"status": "detached"}

    commits_behind = 0
    diverged = False
    if head != tip:
        try:
            counts = _git(repo_dir, "rev-list", "--left-right", "--count", f"{tip}...HEAD", timeout=timeout).strip().split()
            left, right = int(counts[0]), int(counts[1])
            commits_behind = right
            diverged = left > 0
        except Exception:
            commits_behind = 0
            diverged = True

    stale_focus_files: list[str] = []
    if focus_paths:
        try:
            result = subprocess.run(
                ["git", "--no-optional-locks", "-C", str(repo_dir), "status", "--porcelain", "-z"],
                capture_output=True, check=False, timeout=timeout,
            )
            if result.returncode == 0:
                focus = {path.replace("\\", "/") for path in focus_paths}
                dirty = set()
                tokens = iter(result.stdout.split(b"\0"))
                for entry in tokens:
                    if not entry:
                        continue
                    text = decode(entry)
                    if len(text) <= 3:
                        continue
                    xy = text[:2]
                    dirty.add(text[3:].replace("\\", "/"))
                    if "R" in xy or "C" in xy:
                        old_entry = next(tokens, b"")
                        if old_entry:
                            dirty.add(decode(old_entry).replace("\\", "/"))
                stale_focus_files = sorted(dirty & focus)
        except Exception:
            pass

    worktree_mismatch = False
    if cwd is not None:
        try:
            cwd_resolved = Path(cwd).resolve()
            if cwd_resolved != repo_dir.resolve():
                _, top_cwd, common_cwd = _repo_identity(cwd, timeout)
                worktree_mismatch = common_cwd == common_repo and top_cwd != top_repo
        except Exception:
            pass

    stale = commits_behind > 0 or diverged or bool(stale_focus_files) or worktree_mismatch
    report: dict = {"status": "stale" if stale else "current", "commits_behind": commits_behind}
    if diverged:
        report["diverged"] = True
    if stale_focus_files:
        report["stale_focus_files"] = stale_focus_files
    if worktree_mismatch:
        report["worktree_mismatch"] = True
    if cache_key is not None:
        _FRESHNESS_CACHE[cache_key] = (now, dict(report))
        if len(_FRESHNESS_CACHE) > 64:
            oldest = next(iter(_FRESHNESS_CACHE))
            _FRESHNESS_CACHE.pop(oldest, None)
    return report
