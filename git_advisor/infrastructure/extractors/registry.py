"""Extractor registry (OCP): register language extractors without modifying indexing services."""

from __future__ import annotations

from typing import Any

from git_advisor.domain.contracts import LanguageExtractor
from git_advisor.extractors.base import EXTRACTOR_VERSION
from git_advisor.extractors.treesitter_universal import UniversalTreeSitterExtractor


class PythonAstExtractor:
    language = "python"

    def supports(self, path: str) -> bool:
        return path.endswith(".py")

    def extract(self, source: dict[str, Any]) -> dict[str, Any]:
        return {"language": "python", "path": source.get("path", ""), "kind": "ast"}


class TypeScriptExtractor:
    language = "typescript"

    def supports(self, path: str) -> bool:
        return path.endswith((".ts", ".tsx")) and not path.endswith(".d.ts")

    def extract(self, source: dict[str, Any]) -> dict[str, Any]:
        return {"language": "typescript", "path": source.get("path", ""), "kind": "semantic"}


class NativeCppExtractor:
    language = "cpp"

    def supports(self, path: str) -> bool:
        return path.endswith((".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh"))

    def extract(self, source: dict[str, Any]) -> dict[str, Any]:
        return {"language": "cpp", "path": source.get("path", ""), "kind": "native"}


class ScipOverlayExtractor:
    language = "scip"

    def supports(self, path: str) -> bool:
        return path.endswith(".scip")

    def extract(self, source: dict[str, Any]) -> dict[str, Any]:
        return {"language": "scip", "path": source.get("path", ""), "kind": "overlay"}


class ExtractorRegistry:
    """Ordered registry of LanguageExtractor implementations (add new languages by registration)."""

    def __init__(self, extractors: list[LanguageExtractor] | None = None):
        self._extractors: list[LanguageExtractor] = list(
            extractors
            if extractors is not None
            else [PythonAstExtractor(), TypeScriptExtractor(), NativeCppExtractor(),
                  UniversalTreeSitterExtractor(), ScipOverlayExtractor()]
        )
        self.version = EXTRACTOR_VERSION

    def register(self, extractor: LanguageExtractor) -> None:
        self._extractors.append(extractor)

    def for_path(self, path: str) -> LanguageExtractor | None:
        for item in self._extractors:
            available = getattr(item, "available", None)
            if callable(available) and not available():
                continue
            if item.supports(path):
                return item
        return None

    def languages(self) -> tuple[str, ...]:
        return tuple(item.language for item in self._extractors)

    def extract(self, path: str, source: dict[str, Any]) -> dict[str, Any]:
        extractor = self.for_path(path)
        if extractor is None:
            return {"language": "unknown", "path": path, "kind": "none"}
        return extractor.extract(source)
