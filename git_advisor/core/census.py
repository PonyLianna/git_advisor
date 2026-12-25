"""Corpus census: classify repository files (fixture/generated/test/code) and emit exclusions."""

from collections import Counter
from dataclasses import dataclass
from fnmatch import fnmatchcase
import json
from pathlib import Path, PurePosixPath
import re

from git_advisor.core.git import Repository


SCHEMA = "census-v1"
CONFIG_NAME = ".git-advisor.json"
FIXTURE_DIRS = frozenset({
    "fixtures", "__fixtures__", "testdata", "test_data", "testfixtures", "__snapshots__", "__mocks__",
})
GENERATED_SUFFIXES = (
    "_pb2.py", "_pb2_grpc.py", "_pb2.pyi", ".pb.go", "_grpc.pb.go", "_mock.go", "_mocks.go",
    ".generated.ts", ".generated.js", ".gen.ts", ".gen.js", ".min.js", ".min.css", ".bundle.js",
    ".pb.cc", ".pb.h", ".g.cs", ".g.dart", ".freezed.dart", ".generated.rs",
)
GENERATED_DIRS = frozenset({".ipynb_checkpoints", "vendor", "third_party", "third-party"})
TEST_DIRS = frozenset({"test", "tests", "testing", "__tests__", "spec", "specs"})
LANGUAGE_BY_SUFFIX = {
    ".py": "python", ".pyi": "python",
    ".ts": "typescript", ".tsx": "typescript/tsx", ".js": "javascript", ".jsx": "javascript",
    ".mjs": "javascript", ".cjs": "javascript", ".vue": "vue",
    ".java": "java", ".kt": "kotlin", ".kts": "kotlin", ".cs": "csharp",
    ".go": "go", ".rs": "rust", ".rb": "ruby",
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".php": "php", ".swift": "swift", ".scala": "scala",
    ".sh": "shell", ".bash": "shell", ".md": "markdown", ".json": "json", ".toml": "toml",
    ".yaml": "yaml", ".yml": "yaml", ".html": "html", ".css": "css", ".sql": "sql",
    ".ipynb": "jupyter",
}
SCIP_TOOL_BY_LANGUAGE = {
    "python": "scip-python",
    "typescript": "scip-typescript",
    "typescript/tsx": "scip-typescript",
    "javascript": "scip-typescript",
    "vue": "scip-typescript",
    "java": "scip-java",
    "kotlin": "scip-kotlin",
    "csharp": "scip-dotnet",
    "go": "scip-go",
    "rust": "scip-rust",
    "ruby": "scip-ruby",
    "c": "scip-clang",
    "cpp": "scip-clang",
}


@dataclass(frozen=True)
class FileClassification:
    role: str
    reason: str
    recommended_exclude: str | None


def _norm(path: str) -> str:
    return path.replace("\\", "/").strip("/").removeprefix("./")


def is_test_path(rel_path: str) -> bool:
    """Return True for paths that are unmistakably tests, not product modules named test_*.

    Test directories are authoritative. Outside test directories, only unmistakable
    test suffixes (``_test.py``/``.test.*``/``.spec.*``) or pytest's ``conftest.py``
    count; a product module named ``test_selector.py`` remains code. ``select_tests``
    adds an AST check for colocated test modules when source text is available.
    """
    norm = _norm(rel_path)
    path = PurePosixPath(norm)
    parts = path.parts
    name = parts[-1].casefold() if parts else norm.casefold()
    folded_dirs = [part.casefold() for part in parts[:-1]]
    if any(folded in TEST_DIRS for folded in folded_dirs):
        return True
    if name == "conftest.py":
        return True
    if "_test." in name or ".test." in name or ".spec." in name:
        return True
    return False


def classify_file(rel_path: str) -> FileClassification:
    """Classify one repo-relative path with priority fixture > generated > test > code."""
    norm = _norm(rel_path)
    path = PurePosixPath(norm)
    parts = path.parts
    dirs = [part for part in parts[:-1]]
    name = parts[-1] if parts else norm
    folded_dirs = [part.casefold() for part in dirs]
    for dir_part, folded in zip(dirs, folded_dirs, strict=True):
        if folded in FIXTURE_DIRS:
            return FileClassification("fixture", f"fixture directory: {dir_part}", f"**/{dir_part}/**")
    for dir_part, folded in zip(dirs, folded_dirs, strict=True):
        if folded in GENERATED_DIRS:
            reason = "notebook checkpoint directory" if folded == ".ipynb_checkpoints" else "vendored/generated directory"
            return FileClassification("generated", f"{reason}: {dir_part}", f"**/{dir_part}/**")
    if "web" in folded_dirs and "assets" in folded_dirs and folded_dirs.index("web") + 1 == folded_dirs.index("assets"):
        return FileClassification("generated", "built web assets directory", "**/web/assets/**")
    folded_name = name.casefold()
    for suffix in GENERATED_SUFFIXES:
        if folded_name.endswith(suffix.casefold()):
            return FileClassification("generated", f"generated suffix: {suffix}", f"**/*{suffix}")
    if is_test_path(norm):
        return FileClassification("test", "test directory or filename", None)
    return FileClassification("code", "source or configuration", None)


def is_excluded(path: str, patterns: tuple[str, ...] | list[str]) -> bool:
    norm = _norm(path)
    segments = norm.split("/")
    for raw in patterns:
        pattern = _norm(str(raw))
        if not pattern:
            continue
        if pattern.startswith("**/") and pattern.endswith("/**"):
            segment = pattern[3:-3].strip("/")
            if not segment or segment in segments:
                return True
            continue
        if pattern.endswith("/**"):
            prefix = pattern[:-3].strip("/")
            if prefix and (norm == prefix or norm.startswith(prefix + "/")):
                return True
            continue
        if pattern.endswith("/"):
            prefix = pattern.rstrip("/")
            if norm == prefix or norm.startswith(prefix + "/"):
                return True
            continue
        if any(char in pattern for char in "*?["):
            if fnmatchcase(norm, pattern) or fnmatchcase("/" + norm, pattern):
                return True
        elif norm == pattern or norm.startswith(pattern + "/"):
            return True
    return False


def load_config(repo_dir: Path) -> dict:
    """Read `.git-advisor.json` from a local repo root (empty dict when absent)."""
    config_path = Path(repo_dir) / CONFIG_NAME
    if not config_path.is_file():
        return {}
    try:
        data = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read {CONFIG_NAME} in {repo_dir}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{CONFIG_NAME} must contain a JSON object.")
    excludes = data.get("exclude", [])
    if not isinstance(excludes, list) or not all(isinstance(item, str) for item in excludes):
        raise ValueError(f"{CONFIG_NAME} 'exclude' must be an array of strings.")
    frozen_raw = data.get("frozen", data.get("frozen_paths", []))
    if not isinstance(frozen_raw, list) or not all(isinstance(item, str) for item in frozen_raw):
        raise ValueError(f"{CONFIG_NAME} 'frozen' must be an array of strings.")
    out: dict = {"exclude": [item.strip() for item in excludes if item.strip()]}
    frozen = [item.strip() for item in frozen_raw if item.strip()]
    if frozen:
        out["frozen"] = frozen
    return out


_SHA256_RE = re.compile(r"\b[0-9a-f]{64}\b", re.IGNORECASE)
_PY_PATH_RE = re.compile(r"[A-Za-z0-9_./-]+\.py\b")


def detect_pinned_frozen_paths(
    all_paths: list[str] | set[str],
    *,
    repo_dir: Path | None = None,
    explicit_frozen: tuple[str, ...] = (),
) -> set[str]:
    """Detect frozen/archive paths from explicit patterns, `.git-advisor.json`, and SHA-256 validation manifests."""
    patterns: list[str] = [p for p in explicit_frozen if p and p.strip()]
    if repo_dir is not None and repo_dir.is_dir():
        try:
            cfg = load_config(repo_dir)
            patterns.extend(cfg.get("frozen", []))
        except ValueError:
            pass

    norm_paths = {_norm(p) for p in all_paths}
    frozen: set[str] = set()
    if patterns:
        for path in norm_paths:
            if is_excluded(path, patterns):
                frozen.add(path)

    if repo_dir is not None and repo_dir.is_dir():
        manifest_candidates: list[Path] = []
        for rel in ("DOCS_VALIDATION.md", "docs/DOCS_VALIDATION.md"):
            cand = repo_dir / rel
            if cand.is_file():
                manifest_candidates.append(cand)
        for folder, glob_pat in (("reports", "*.md"), ("benchmarks/sealed", "*.json")):
            sub = repo_dir / folder
            if sub.is_dir():
                manifest_candidates.extend(sorted(sub.glob(glob_pat))[:20])
        for manifest in manifest_candidates:
            try:
                text = manifest.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if not _SHA256_RE.search(text):
                continue
            for line in text.splitlines():
                if not _SHA256_RE.search(line):
                    continue
                for match in _PY_PATH_RE.findall(line):
                    cand_norm = _norm(match)
                    if cand_norm in norm_paths:
                        frozen.add(cand_norm)
    return frozen


def write_config(repo_dir: Path, excludes: list[str]) -> Path:
    path = Path(repo_dir) / CONFIG_NAME
    payload = {"exclude": list(dict.fromkeys(excludes))}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def language_of(path: str) -> str:
    suffix = PurePosixPath(path).suffix.casefold()
    return LANGUAGE_BY_SUFFIX.get(suffix, suffix.lstrip(".") or "other")


def census(repo: Repository, ref: str = "HEAD", prefixes: tuple[str, ...] = ()) -> dict:
    """Read-only tree scan producing role/language counts, exclusions, and SCIP hints."""
    tip = repo.resolve(ref)
    entries = repo.files(tip, prefixes)
    files = sorted(path for path, entry in entries.items() if entry.kind == "file")
    classifications = {path: classify_file(path) for path in files}
    roles = Counter(item.role for item in classifications.values())
    languages = Counter(language_of(path) for path in files)
    recommended = sorted({
        item.recommended_exclude for item in classifications.values()
        if item.role == "fixture" and item.recommended_exclude
    })
    optional_generated = sorted({
        item.recommended_exclude for item in classifications.values()
        if item.role == "generated" and item.recommended_exclude
    })
    scip_hints = {}
    for language, count in languages.most_common():
        tool = SCIP_TOOL_BY_LANGUAGE.get(language)
        if tool:
            scip_hints[language] = tool
        if len(scip_hints) >= 5:
            break
    return {
        "schema": SCHEMA,
        "revision": tip,
        "files": len(files),
        "roles": {role: roles.get(role, 0) for role in ("code", "test", "fixture", "generated")},
        "languages": dict(languages.most_common()),
        "recommended_excludes": recommended,
        "optional_generated_excludes": optional_generated,
        "scip_hints": scip_hints,
    }
