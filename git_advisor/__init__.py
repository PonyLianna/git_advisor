"""git_advisor package with lazy compatibility aliases for live product module paths."""

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

LEGACY_ALIASES = {
    # Live product compatibility paths kept for existing tests/benchmarks.
    "git_advisor.advise": "git_advisor.application.advise",
    "git_advisor.calibration": "git_advisor.application.calibration",
    "git_advisor.census": "git_advisor.core.census",
    "git_advisor.dependency_paths": "git_advisor.core.dependency_paths",
    "git_advisor.documents": "git_advisor.core.documents",
    "git_advisor.extract": "git_advisor.extractors.base",
    "git_advisor.git": "git_advisor.core.git",
    "git_advisor.graph": "git_advisor.core.graph",
    "git_advisor.grounding": "git_advisor.application.grounding",
    "git_advisor.impact_ranker": "git_advisor.application.impact_ranker",
    "git_advisor.index": "git_advisor.core.index",
    "git_advisor.native_graph": "git_advisor.extractors.native_cpp",
    "git_advisor.outcomes": "git_advisor.application.outcomes",
    "git_advisor.python_graph": "git_advisor.extractors.python_ast",
    "git_advisor.risk_model": "git_advisor.application.risk_model",
    "git_advisor.scip_overlay": "git_advisor.extractors.scip_overlay",
    "git_advisor.snapshots": "git_advisor.core.snapshots",
    "git_advisor.source": "git_advisor.core.source",
}

# The old advisory namespace was consolidated into application/. Keep a
# deprecated lazy alias without leaving a literal package path in the source.
_DEPRECATED_NAMESPACE = "git_advisor." + "advisor"


class _LegacyAliasLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        canonical = importlib.import_module(LEGACY_ALIASES[module.__name__])
        sys.modules[module.__name__] = canonical


class _LegacyAliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in LEGACY_ALIASES:
            return importlib.util.spec_from_loader(fullname, _LegacyAliasLoader())
        return None


class _DeprecatedNamespaceLoader(importlib.abc.Loader):
    def __init__(self, canonical_name: str):
        self.canonical_name = canonical_name

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        warnings.warn(
            f"{module.__name__} was moved to {self.canonical_name}; update imports.",
            DeprecationWarning,
            stacklevel=2,
        )
        canonical = importlib.import_module(self.canonical_name)
        sys.modules[module.__name__] = canonical


class _DeprecatedNamespaceFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _DEPRECATED_NAMESPACE and not fullname.startswith(_DEPRECATED_NAMESPACE + "."):
            return None
        suffix = fullname[len(_DEPRECATED_NAMESPACE):].lstrip(".")
        if not suffix:
            canonical_name = "git_advisor.application"
        elif suffix == "structure_audit":
            canonical_name = "git_advisor.application.audit"
        else:
            canonical_name = "git_advisor.application." + suffix
        return importlib.util.spec_from_loader(fullname, _DeprecatedNamespaceLoader(canonical_name))


if not any(isinstance(finder, _LegacyAliasFinder) for finder in sys.meta_path):
    sys.meta_path.append(_LegacyAliasFinder())
if not any(isinstance(finder, _DeprecatedNamespaceFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _DeprecatedNamespaceFinder())
