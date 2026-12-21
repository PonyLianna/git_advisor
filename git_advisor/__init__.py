"""git_advisor package with lazy compatibility aliases for pre-v0.2 module paths."""

import importlib
import importlib.abc
import importlib.util
import sys

LEGACY_ALIASES = {
    "git_advisor.advise": "git_advisor.advisor.advise",
    "git_advisor.anomaly": "git_advisor.research.anomaly",
    "git_advisor.benchmark": "git_advisor.research.benchmark",
    "git_advisor.bubble_forecast": "git_advisor.research.bubble_forecast",
    "git_advisor.calibration": "git_advisor.advisor.calibration",
    "git_advisor.census": "git_advisor.core.census",
    "git_advisor.dependency_paths": "git_advisor.core.dependency_paths",
    "git_advisor.direction": "git_advisor.research.direction",
    "git_advisor.documents": "git_advisor.core.documents",
    "git_advisor.embedding_optimizer": "git_advisor.research.embedding_optimizer",
    "git_advisor.embedding_space": "git_advisor.research.embedding_space",
    "git_advisor.extract": "git_advisor.extractors.base",
    "git_advisor.git": "git_advisor.core.git",
    "git_advisor.graph": "git_advisor.core.graph",
    "git_advisor.graph_actions": "git_advisor.research.graph_actions",
    "git_advisor.grounding": "git_advisor.advisor.grounding",
    "git_advisor.group_motion": "git_advisor.research.group_motion",
    "git_advisor.impact_hurdle": "git_advisor.research.impact_hurdle",
    "git_advisor.impact_ranker": "git_advisor.advisor.impact_ranker",
    "git_advisor.index": "git_advisor.core.index",
    "git_advisor.installer": "git_advisor.cli.install",
    "git_advisor.jepa": "git_advisor.research.jepa",
    "git_advisor.jepa_data": "git_advisor.research.jepa_data",
    "git_advisor.llm_review": "git_advisor.research.llm_review",
    "git_advisor.local_model": "git_advisor.research.local_model",
    "git_advisor.native_graph": "git_advisor.extractors.native_cpp",
    "git_advisor.outcomes": "git_advisor.advisor.outcomes",
    "git_advisor.paired": "git_advisor.research.paired",
    "git_advisor.placement": "git_advisor.research.placement",
    "git_advisor.planning": "git_advisor.research.planning",
    "git_advisor.project_clusters": "git_advisor.research.project_clusters",
    "git_advisor.project_space": "git_advisor.research.project_space",
    "git_advisor.prospective": "git_advisor.research.prospective",
    "git_advisor.python_graph": "git_advisor.extractors.python_ast",
    "git_advisor.reuse": "git_advisor.research.reuse",
    "git_advisor.reuse_catalog": "git_advisor.core.reuse_catalog",
    "git_advisor.reuse_contract": "git_advisor.research.reuse_contract",
    "git_advisor.review_workflow": "git_advisor.research.review_workflow",
    "git_advisor.risk_model": "git_advisor.advisor.risk_model",
    "git_advisor.scip_overlay": "git_advisor.extractors.scip_overlay",
    "git_advisor.snapshots": "git_advisor.core.snapshots",
    "git_advisor.source": "git_advisor.core.source",
    "git_advisor.structure_benchmark": "git_advisor.research.structure_benchmark",
    "git_advisor.structure_embedding": "git_advisor.research.structure_embedding",
    "git_advisor.structure_forecast": "git_advisor.research.structure_forecast",
    "git_advisor.advisor.structure_audit": "git_advisor.advisor.audit",
}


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


if not any(isinstance(finder, _LegacyAliasFinder) for finder in sys.meta_path):
    sys.meta_path.append(_LegacyAliasFinder())
