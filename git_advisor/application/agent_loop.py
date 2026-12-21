"""AgentLoopService facade (bounded Propose -> Verify -> Refine)."""

from git_advisor.application.verifier import VerifyService


class AgentLoopService(VerifyService):
    """Alias with an explicit agent-loop entry point for MCP/CLI adapters."""

    def run(self, **kwargs):
        return self.agent_loop(**kwargs)
