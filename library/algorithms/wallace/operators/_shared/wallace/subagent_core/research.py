# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The research subagent: the main proposer's source of benchmark information.

``build_research_subagent`` returns a ``ResearchSubagent``: the subagent's settings, and ``spawn``, which builds
one subagent (a ``ReActAgent``).  The main proposer's ``task_tool`` (``ResearchTaskTool``) spawns one per call;
each runs on its own and its final reply, a free-text report, is the tool's result.

A research subagent has only the tools it is given (``AgentProposer.research_tools``: the
research database's query tool, and ``read_node_harness`` for any node's harness): no file
system, no shell, no subagents of its own.  It sees the proposer's briefing (in its system
prompt) and, before its first turn, the candidate's changes so far (``CandidateChangesRail``);
not the proposer's conversation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from openjiuwen.core.foundation.llm import Model, UserMessage
from openjiuwen.core.foundation.tool import Tool, ToolCard
from openjiuwen.core.runner import Runner
from openjiuwen.core.single_agent.agents.react_agent import ReActAgent
from openjiuwen.core.single_agent.rail.base import AgentCallbackContext, AgentRail
from openjiuwen.core.single_agent.schema.agent_card import AgentCard

from library.algorithms.wallace.operators._shared.wallace.digester_core.database import _ANSWER_CHARS  # noqa: PLC2701
from library.algorithms.wallace.operators._shared.wallace.proposer_core.compaction import CompactionRail
from library.algorithms.wallace.operators._shared.wallace.proposer_core.final_turn import FinalTurnRail, system_reminder
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import _clip, read_refs
from library.algorithms.wallace.operators._shared.wallace.proposer_core.model_loader import load_model
from library.algorithms.wallace.operators._shared.wallace.proposer_core.prompt import render_skill
from library.algorithms.wallace.operators._shared.wallace.proposer_core.react import build_react_agent
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (
    CODE_SURFACES,
    RUNTIME_SURFACE,
    read_harness_surfaces,
)
from library.algorithms.wallace.operators._shared.wallace.subagent_core.config import ResearchSubagentConfig
from library.algorithms.wallace.operators._shared.wallace.subagent_core.system_prompt import (
    CANDIDATE_CHANGE,
    CANDIDATE_CHANGES_HEADER,
    FINAL_TURN_NOTE,
    NO_CANDIDATE_CHANGES,
    REMOVED_ITEM,
    RESEARCH_DESCRIPTION,
    TURN_LIMIT_WARNING,
    research_system_prompt,
)

#: The ``subagent_type`` the main proposer passes to the ``task`` tool.
RESEARCH_SUBAGENT_NAME = "task_researcher"

#: The candidate's changed items, as they are now: ``(surface, name, text)``, ``text`` None when removed.
CandidateChanges = Callable[[], list[tuple[str, str, str | None]]]

#: The harness surfaces ``read_node_harness`` reads, in the order it lists them.
_SURFACES = ("prompt_section", "skill", "tool", "rail")

_SHOWN_KEY = "_research_candidate_changes_shown"


class CandidateChangesRail(AgentRail):
    """Before a subagent's first turn, show it the candidate's changed items as they are then.

    One instance serves every subagent of a draw: what it shows is read when each subagent
    starts, and whether it was shown is kept in that subagent's ``ctx.extra``.
    """

    def __init__(self, changes: CandidateChanges) -> None:
        self._changes = changes

    async def before_model_call(self, ctx: AgentCallbackContext) -> None:
        if ctx.extra.get(_SHOWN_KEY):
            return
        ctx.extra[_SHOWN_KEY] = True
        # A reminder, so compaction keeps the research task, not this note, as the subagent's request.
        content = system_reminder(render_candidate_changes(self._changes()))
        await ctx.context.add_messages(UserMessage(content=content))


def render_candidate_changes(items: list[tuple[str, str, str | None]]) -> str:
    """The note a subagent gets before its first turn: each changed item's current text."""
    blocks = [
        CANDIDATE_CHANGE.format(surface=surface, name=name, text=REMOVED_ITEM if text is None else text.strip())
        for surface, name, text in items
    ]
    return CANDIDATE_CHANGES_HEADER.format(changes="\n".join(blocks) if blocks else NO_CANDIDATE_CHANGES)


def read_node_harness(tree_state: Path, node_id: str, surface: str = "", name: str = "", path: str = "") -> str:
    """One node's harness, as the research subagents' ``HARNESS_TOOL`` answers: read from the package that the
    node's ``harness_refs_path`` in ``tree_state`` (the run's ``tree_state.yaml``, read at each call) names.

    No ``surface``: the names of all its items; no ``name``: one surface's item names; else the item's full text,
    a skill's being all its files unless ``path`` names one, cut to ``_ANSWER_CHARS``.  A skill's ``path`` is only
    looked up among its files, never opened as a path.  Every miss is answered in words, so the subagent can fix
    its call; reading runs no harness code.
    """
    if surface and surface not in (*_SURFACES, RUNTIME_SURFACE):
        return f"No surface {surface!r}; the surfaces are: {', '.join(_SURFACES)}."
    try:
        # libyaml's safe loader when installed: ~10x faster on a tree_state.yaml that grows with every node.
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        nodes = yaml.load(tree_state.read_text(encoding="utf-8"), Loader=loader)["tree"]["nodes"]
        refs = next((node.get("harness_refs_path") for node in nodes if node.get("node_id") == node_id), None)
        if not refs:
            return (
                f"No node {node_id!r} with a harness in the tree; "
                "a draw still being written or tested is not in it yet."
            )
        surfaces = read_harness_surfaces(read_refs(refs)[1])
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        return f"The harness of node {node_id!r} cannot be read: {type(exc).__name__}: {exc}"
    if not surface:
        # The runtime modules are listed only when the node has some: a harness without them reads as before.
        shown = (*_SURFACES, RUNTIME_SURFACE) if surfaces.runtime else _SURFACES
        return "\n".join(f"{one}: {', '.join(surfaces.names(one)) or '(none)'}" for one in shown)
    if not name:
        names = surfaces.names(surface)
        if not names:
            return f"Node {node_id} has no {surface}."
        return f"Node {node_id}'s {surface} items: {', '.join(names)}."
    try:
        if surface == "prompt_section":
            text = surfaces.section(name).text
        elif surface in CODE_SURFACES or surface == RUNTIME_SURFACE:
            text = surfaces.code_item(surface, name).text
        elif not path:
            text = render_skill(surfaces.skill(name))
        elif path in surfaces.skill(name).files:
            text = surfaces.skill(name).files[path]
        else:
            files = ", ".join(surfaces.skill(name).files)
            return f"Skill {name!r} of node {node_id} has no text file {path!r}; its text files are: {files}."
    except KeyError as exc:
        return f"Not found in node {node_id}: {exc.args[0]}"
    return _clip(text, _ANSWER_CHARS)


@dataclass(frozen=True)
class ResearchSubagent:
    """The research subagents of one draw: their settings, and ``spawn``, which builds one.

    Every subagent of the draw shares ``agent_card``, so their tools are registered under one owner id, and
    ``release`` takes them out of ``Runner.resource_mgr`` when the draw ends.
    """

    agent_card: AgentCard
    system_prompt: str
    tools: list[Tool | ToolCard]
    #: The subagents' own model; None: the main proposer's.
    model: Model | None
    #: Shared by every subagent of the draw, except that a rail with ``fork_for_agent`` gives each its own fork.
    rails: list[AgentRail] = field(default_factory=list)
    max_iterations: int = 20

    async def spawn(self, default_model: Model) -> ReActAgent:
        """One new subagent, on ``self.model`` or else ``default_model``."""
        rails = [
            rail.fork_for_agent() if callable(getattr(rail, "fork_for_agent", None)) else rail for rail in self.rails
        ]
        return await build_react_agent(
            card=self.agent_card,
            model=self.model or default_model,
            system_prompt=self.system_prompt,
            tools=self.tools,
            rails=rails,
            max_iterations=self.max_iterations,
        )

    def release(self) -> None:
        """Take the subagents' tools out of ``Runner.resource_mgr``."""
        for item in self.tools:
            # Once a subagent registered it, the tool's card holds the id it was registered under.
            card = getattr(item, "card", item)
            if not card.stateless and Runner.resource_mgr.get_tool(card.id) is not None:
                Runner.resource_mgr.remove_tool(card.id)


def build_research_subagent(
    config: ResearchSubagentConfig,
    *,
    node_id: str,
    focus_task_ids: list[str],
    tools: list[Tool | ToolCard],
    briefing: str = "",
    proposer_knows: str = "",
    database_layout: str = "",
    candidate_changes: CandidateChanges | None = None,
    rails: list[AgentRail] | None = None,
    search: str = "",
    model: Model | None = None,
) -> ResearchSubagent:
    """The research subagents of one draw: derived-from node ``node_id``, its ``focus_task_ids``, and its ``tools``.

    ``briefing`` is the proposer's briefing, put at the end of the system prompt; the caller
    keeps it within ``config.max_briefing_chars``.  ``proposer_knows`` (``proposer_knowledge``) tells it
    what the proposer already knows and does not.  ``database_layout`` (``TaskDatabase.layouts``) is the
    research database's tables, which its tool reads; without it, the prompt says the run has no database.
    ``candidate_changes``, when given, is read as each subagent starts, and shown to it before its first turn.
    ``search`` is its [THE SEARCH] section (``agent_prompt.search_section``), or empty for none.

    With ``config.model_config_ref`` empty the subagent runs on the main proposer's model; ``model``, when given,
    replaces the configured one.
    ``rails`` are added to its own (the agent proposer adds its log and its model retries).
    The subagents of one draw share these rail instances, so they must hold no per-agent
    state, unless they have ``fork_for_agent``: ``ResearchSubagent.spawn`` gives each
    subagent that rail's fork (``WallaceAnomalyRail`` does this).
    """
    return ResearchSubagent(
        agent_card=AgentCard(name=RESEARCH_SUBAGENT_NAME, description=RESEARCH_DESCRIPTION),
        system_prompt=research_system_prompt(
            node_id=node_id,
            focus_task_ids=focus_task_ids,
            max_report_chars=config.max_report_chars,
            max_iterations=config.max_iterations,
            briefing=briefing,
            proposer_knows=proposer_knows,
            database_layout=database_layout,
            search=search,
        ),
        tools=list(tools),
        model=model or (load_model(config.model_config_ref) if config.model_config_ref else None),
        # No file or shell tools; the last turn has no tools, so the subagent always ends with a report.
        rails=[
            # Rails of one priority run in the order added: the changes come before "Turn 1 of Y".
            *([CandidateChangesRail(candidate_changes)] if candidate_changes is not None else []),
            FinalTurnRail(
                config.max_iterations,
                FINAL_TURN_NOTE,
                warning_turns=config.warning_turns,
                warning=TURN_LIMIT_WARNING,
            ),
            # Compacts the subagent's context before it fills; forked per spawned subagent.
            CompactionRail(),
            *(rails or []),
        ],
        max_iterations=config.max_iterations,
    )
