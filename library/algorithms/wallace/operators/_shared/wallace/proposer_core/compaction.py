# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""``CompactionRail``: the harness's context compaction, for the agent proposer and its subagents.

``ContextProcessorRail`` (the harness's preset chain: offloader and compressors) is written for a
``DeepAgent``: its ``init`` puts the chain into ``agent.react_agent``'s config, and returns without a
word when there is none.  Wallace's agents are plain ``ReActAgent``s (``react.build_react_agent``), so
this subclass shows the rail each agent as its own ``react_agent``.  Everything else is the harness's:
the same processors, built from the agent's model, and the repair of tool calls left without results.

The agents have no workspace, so offloaded messages stay in memory, not in files; the model sees the
same truncated preview either way, and has no tool to read them back.

``init`` binds per-agent state, so this subclass also adds ``fork_for_agent``: each research subagent
gets its own rail.
"""

from __future__ import annotations

from typing import Any

from openjiuwen.core.common.logging import logger
from openjiuwen.harness.rails.context_engineer import ContextProcessorRail


class _AsDeepAgent:
    """A ``ReActAgent`` as ``ContextProcessorRail`` reads a ``DeepAgent``: its ``react_agent`` is itself.

    Every other attribute is the agent's own, read and written.
    """

    def __init__(self, agent: Any) -> None:
        object.__setattr__(self, "_agent", agent)

    @property
    def react_agent(self) -> Any:
        return self._agent

    def __getattr__(self, name: str) -> Any:
        return getattr(self._agent, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._agent, name, value)


class CompactionRail(ContextProcessorRail):
    """The preset context-processor chain on a plain ``ReActAgent``, forked per agent so concurrent subagents
    never share it."""

    def __init__(self) -> None:
        super().__init__(preset=True)

    def init(self, agent) -> None:
        super().init(_AsDeepAgent(agent))
        # ``ContextProcessorRail`` returns without a word when it finds no config; then nothing compacts.
        if not getattr(getattr(agent, "config", None), "context_processors", None):
            logger.warning(
                "[CompactionRail] agent %s has no context processors: its context will not be compacted",
                getattr(getattr(agent, "card", None), "name", "?"),
            )

    def uninit(self, agent) -> None:
        super().uninit(_AsDeepAgent(agent))

    def fork_for_agent(self) -> CompactionRail:
        return CompactionRail()


__all__ = ["CompactionRail"]
