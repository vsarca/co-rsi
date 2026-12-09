"""Example rail: refuse a tool call the agent has already made, with the same arguments, too often."""

from openjiuwen.core.foundation.llm import ToolMessage
from openjiuwen.core.single_agent.rail import AgentCallbackContext, AgentRail

MAX_REPEATS = 3


class RepeatedCallRail(AgentRail):
    def __init__(self) -> None:
        # The class is built with no arguments, once for each episode: its state lasts the episode.
        super().__init__()
        self.counts: dict[str, int] = {}

    async def before_tool_call(self, ctx: AgentCallbackContext) -> None:
        # ctx.inputs is a ToolCallInputs: tool_call, and its tool_name and tool_args as the model wrote them.
        key = f"{ctx.inputs.tool_name} {ctx.inputs.tool_args}"
        self.counts[key] = self.counts.get(key, 0) + 1
        if self.counts[key] <= MAX_REPEATS:
            return None
        # Refuse the call: the tool does not run, and the model gets this message as the call's result.
        message = (
            f"Not run: {ctx.inputs.tool_name} was already called {MAX_REPEATS} times with these arguments. "
            "Its result will not change; try something else."
        )
        ctx.extra["_skip_tool"] = True
        ctx.inputs.tool_result = {"error": message}
        ctx.inputs.tool_msg = ToolMessage(content=message, tool_call_id=str(ctx.inputs.tool_call.id or ""))
        return None
