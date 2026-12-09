"""Example rail: when the agent repeats a tool call with the same arguments too often, tell it to stop."""

from openjiuwen.core.single_agent.rail import AgentCallbackContext, AgentRail

MAX_REPEATS = 3


class Rail(AgentRail):
    def __init__(self) -> None:
        # The class is built with no arguments, once for each episode: its state lasts the episode.
        super().__init__()
        self.counts: dict[str, int] = {}

    async def after_tool_call(self, ctx: AgentCallbackContext) -> None:
        # ctx.inputs is a ToolCallInputs: tool_name and tool_args as the call ran, and tool_msg, what the model sees.
        key = f"{ctx.inputs.tool_name} {ctx.inputs.tool_args}"
        self.counts[key] = self.counts.get(key, 0) + 1
        if self.counts[key] <= MAX_REPEATS:
            return None
        # Replace what the model sees of this call's result.
        ctx.inputs.tool_msg.content = (
            f"{ctx.inputs.tool_name} was already called {MAX_REPEATS} times with these arguments, and its result "
            "will not change; try something else."
        )
        return None
