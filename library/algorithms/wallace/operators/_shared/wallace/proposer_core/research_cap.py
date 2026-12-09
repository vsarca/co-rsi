# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""``ResearchCapRail``: at most so many research subagents per draw; a call past the cap is refused."""

from __future__ import annotations

from openjiuwen.core.foundation.llm import ToolMessage
from openjiuwen.core.single_agent.rail.base import AgentCallbackContext, AgentRail

# The ability manager skips a call whose id is in this dict, and gives the agent the hook's result
# (``openjiuwen/core/single_agent/ability_manager.py``); parallel calls share ``ctx.extra``.
_SKIP_KEY = "_skip_tool_calls"


class ResearchCapRail(AgentRail):
    """Let the main agent send at most ``max_calls`` subagents through ``task_tool``; refuse the rest.

    Built per draw, for the draw's one main agent, so it counts on itself.  A refused call
    is not run: the agent gets ``refusal`` as its result.
    """

    def __init__(self, max_calls: int, *, task_tool: str, refusal: str) -> None:
        self._max_calls = max_calls
        self._task_tool = task_tool
        self._refusal = refusal
        #: The calls let through so far.
        self.calls = 0

    async def before_tool_call(self, ctx: AgentCallbackContext) -> None:
        inputs = ctx.inputs
        if getattr(inputs, "tool_name", "") != self._task_tool:
            return
        if self.calls < self._max_calls:
            self.calls += 1
            return
        call = getattr(inputs, "tool_call", None)
        call_id = str(getattr(call, "id", "") or "")
        ctx.extra.setdefault(_SKIP_KEY, {})[call_id] = True
        inputs.tool_result = self._refusal
        inputs.tool_msg = ToolMessage(content=self._refusal, tool_call_id=call_id)
