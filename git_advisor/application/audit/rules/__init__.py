"""AuditRule subclasses: thin OOP wrappers over deterministic detectors (OCP registration)."""

from __future__ import annotations

from git_advisor.application.audit.clones import detect_duplicates
from git_advisor.application.audit.cycles import detect_cycles
from git_advisor.application.audit.dead_code import detect_dead_code
from git_advisor.application.audit.misplacement import detect_misplacements
from git_advisor.application.audit.rules.clone_drift import CloneDriftRule
from git_advisor.application.audit.rules.perf import PerfRule


class CloneRule:
    kind = "clone"

    def analyze(self, context) -> list[dict]:
        return detect_duplicates(context.graph, context.history, scope=context.scope,
                                 sources=context.scope_sources or None)


class DeadCodeRule:
    kind = "dead_code"

    def analyze(self, context) -> list[dict]:
        return detect_dead_code(context.graph, context.scope_sources, context.all_sources)


class CycleRule:
    kind = "cycle"

    def analyze(self, context) -> list[dict]:
        return detect_cycles(context.graph, scope=context.scope, include_lazy=True)


class MisplacementRule:
    kind = "misplacement"

    def analyze(self, context) -> list[dict]:
        return detect_misplacements(context.graph, context.history, scope=context.scope,
                                    sources=context.scope_sources or None)


class TopologyRule:
    kind = "topology"

    def analyze(self, context) -> list[dict]:
        from git_advisor.application.audit.topology import god_nodes, surprising_connections

        return god_nodes(context.graph) + surprising_connections(context.graph)


def default_rules() -> list:
    return [CloneRule(), CloneDriftRule(), DeadCodeRule(), CycleRule(), MisplacementRule(), PerfRule(), TopologyRule()]
