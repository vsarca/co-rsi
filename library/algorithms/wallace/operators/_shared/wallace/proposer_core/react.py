# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""``build_react_agent``: a Wallace agent (the proposer, or one research subagent) as a plain ``ReActAgent``.

Wallace's agents need only the ReAct loop, their own tools and their own rails.  The harness's
``DeepAgent`` scaffolds a workspace on disk (``AGENT.md``, ``SOUL.md``, ``memory/``...) for every agent
and subagent, creates a local file-system operation, and adds rails of its own.  None of that reached the
model: the requests are the same without it.  Of its default rails, ``ToolCallResilienceRail`` is the
only one that could matter, and it retries only tools whose card is marked idempotent; none of Wallace's
is (the edit tools, ``task_tool``, the research tools, ``free_search`` and ``fetch_webpage``), so it
never retried a Wallace tool call.

So the agents are built here directly, as ``DeepAgent._create_react_agent`` builds its inner agent: the
system prompt is the prompt template, which ``ReActAgent.configure`` puts in its prompt builder as the
identity section, and the model is set on the agent.  No workspace and no ``sys_operation``: the agents
have no file or shell tools.

An agent's rails go into the process-wide ``Runner.callback_framework``, under that agent's own
namespace, and stay there, with everything they hold, until ``release_rails`` takes them out.
"""

from __future__ import annotations

from openjiuwen.core.foundation.llm import Model
from openjiuwen.core.foundation.tool import Tool, ToolCard
from openjiuwen.core.single_agent.agents.react_agent import ReActAgent, ReActAgentConfig
from openjiuwen.core.single_agent.rail.base import AgentRail
from openjiuwen.core.single_agent.schema.agent_card import AgentCard

#: The prompt builder's language.  The prompts are Wallace's own English text; the language only picks the text
#: rails add themselves (the anomaly rail's tool-loop warning), which the harness wrote in Chinese and English.
LANGUAGE = "en"


async def build_react_agent(
    *,
    card: AgentCard,
    model: Model,
    system_prompt: str,
    tools: list[Tool | ToolCard],
    rails: list[AgentRail],
    max_iterations: int,
) -> ReActAgent:
    """A ``ReActAgent`` with ``system_prompt``, ``tools`` and ``rails``, on ``model``, for at most ``max_iterations``
    model turns.  Rails of one priority run in the order given."""
    config = ReActAgentConfig(
        max_iterations=max_iterations,
        prompt_template=[{"role": "system", "content": system_prompt}],
        parallel_tool_calls=True,
    )
    if model.model_client_config is not None:
        config.model_client_config = model.model_client_config
    if model.model_config is not None:
        config.model_config_obj = model.model_config
        if model.model_config.model_name:
            config.model_name = model.model_config.model_name
    agent = ReActAgent(card)
    agent.configure(config)
    agent.system_prompt_builder.language = LANGUAGE
    agent.set_llm(model)
    for item in tools:
        if isinstance(item, Tool):
            agent.ability_manager.add_ability(item.card, item)
        else:
            agent.ability_manager.add(item)
    for rail in rails:
        await agent.register_rail(rail)
    return agent


async def release_rails(agent: ReActAgent) -> None:
    """Take ``agent``'s rails out of ``Runner.callback_framework``, once it will not run again."""
    await agent.agent_callback_manager.clear()


__all__ = ["LANGUAGE", "build_react_agent", "release_rails"]
