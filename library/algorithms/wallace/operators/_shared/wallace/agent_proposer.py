# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Agent proposer: one main agent, helped by research subagents, writes one Wallace candidate.

A draw runs, in order:

1. ``ProposerBase``'s steps: the digests of the focus tasks, and
   the hypothesis call on them (claims about what B gets wrong).
2. The instructions: a system prompt, which holds the fixed procedure that takes the
   focus tasks one at a time and their order; then a user message of data: B's harness,
   B's and its lineage's results on the focus tasks, B's lineage, the hypothesis, and one
   block per focus task (B's result and the digest of B's runs on it).
3. The main agent, a ``ReActAgent`` (``proposer_core/react.py``).  It follows the procedure, sends research
   subagents (``subagent_core/research.py``) with questions through its ``task_tool``
   (``subagent_core/task_tool.py``),
   and writes the candidate with the edit tools (``proposer_core/edit_tools.py``): drafts of
   items, written whole or edited from an earlier draft and checked at once, and the calls that
   commit a draft into the candidate or remove an item, each item once a round.  It also has the
   harness's web search and page fetch tools.  It has no file, shell or database tool.
4. The repair, like the old system's: the static checks run on the candidate package, and
   if they fail the agent is sent back in its own session with the failures and the files
   they name, for up to ``max_repair_rounds`` rounds (``proposer_core/repair.py``). Off while
``FINAL_CHECKS`` is off, as it is in a run: no repair round runs.
5. ``ProposerBase``'s checks: the static checks, no change, duplicate.  A
   candidate the repair could not fix is rejected here.
6. ``ProposerBase``'s explanation call, for a candidate that passed them: from the agent's own
   notes on its edits (``record["edits"]``), its summaries (``record["summaries"]``: the final
   summary of its run, then each repair round's), the diff and the candidate's harness.

Every model call of the main agent and its subagents that fails transiently is retried in
place by the harness's anomaly rail, with Wallace's budget and a capped wait
(``proposer_core/model_retry.py``), so the agent keeps its work.  Every model reply
and tool call goes to ``proposer/agent_log.jsonl`` (``proposer_core/agent_log.py``),
research questions and reports included.

The digests: ``digesters`` (a ``DigesterSwarm``) digests B's
runs on the focus tasks, and the digest of one failed episode per task goes into the hypothesis call and the
instructions.  The same digests go to the database (``digesters.db_conn``, a ``TaskDatabase``), and so does a
digest of every passed episode of those tasks, which only the research subagents read: they compare a passed and a
failed episode of the same node on the same task, and read the rest of the tree, with their tools
(``research_tools``: SQL on the database, its tables shown in their prompt, and any node's harness, read where the
Wallace run keeps it); ``database_overview`` tells the main agent how much the database
holds.

Pick it with ``proposer: agent`` in ``run_wallace.py``'s YAML, or inject it with
``BranchTreeEngine(config, proposer=AgentProposer(...))``.
"""

from __future__ import annotations

import asyncio
import shutil
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openjiuwen.core.common.logging import logger
from openjiuwen.core.foundation.llm import Model
from openjiuwen.core.foundation.tool import Tool, ToolCard, tool
from openjiuwen.core.runner import Runner
from openjiuwen.core.single_agent.agents.react_agent import ReActAgent
from openjiuwen.core.single_agent.schema.agent_card import AgentCard
from openjiuwen.harness.tools import WebFetchWebpageTool, WebFreeSearchTool, is_free_search_enabled
from openjiuwen.rsi.usage import model_usage_stage

from library.algorithms.wallace.operators._shared.wallace.digester_core.database import (  # noqa: PLC2701
    _ANSWER_CHARS,
    _CELL_CHARS,
    _QUERY_ROWS,
    _QUERY_SECONDS,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.ingredient.proposal import Proposal
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core import liteagent_layout
from library.algorithms.wallace.operators._shared.wallace.proposer_core.agent_log import AgentLog, AgentLogRail
from library.algorithms.wallace.operators._shared.wallace.proposer_core.api_reference import (
    LOOKUP_TOOL,
    lookup_tool,
    render_examples,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.base import ProposerBase
from library.algorithms.wallace.operators._shared.wallace.proposer_core.compaction import CompactionRail
from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import AgentProposerConfig
from library.algorithms.wallace.operators._shared.wallace.proposer_core.edit_tools import (
    COMMIT_TOOL,
    EDIT_TOOL,
    READ_TOOL,
    REMOVE_TOOL,
    WRITE_TOOL,
    CandidateEditor,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.final_turn import FinalTurnRail
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import (
    _clip,
    _error_message,
    _frozen_results,
    _write_json,
    _write_text,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.lineage import (
    LineageDetail,
    render_lineage_sections,
    trim_lineage,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.model_call import ChatModel
from library.algorithms.wallace.operators._shared.wallace.proposer_core.model_loader import load_model
from library.algorithms.wallace.operators._shared.wallace.proposer_core.model_retry import WallaceAnomalyRail
from library.algorithms.wallace.operators._shared.wallace.proposer_core.prompt import (
    ContextSection,
    render_harness,
    render_results,
    render_task_wrapper,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.react import build_react_agent, release_rails
from library.algorithms.wallace.operators._shared.wallace.proposer_core.records import (
    _PROMPT_FILE,
    _RECORD_DIR,
    _REPLY_FILE,
    _rejected,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.repair import (
    render_check_failures,
    render_repair_message,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.research_cap import ResearchCapRail
from library.algorithms.wallace.operators._shared.wallace.proposer_core.search_tree import read_search_tree
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import CODE_SURFACES, HarnessSurfaces
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts import (
    agent_prompt,
    improver_prompt,
)
from library.algorithms.wallace.operators._shared.wallace.subagent_core.config import ResearchSubagentConfig
from library.algorithms.wallace.operators._shared.wallace.subagent_core.research import (
    RESEARCH_SUBAGENT_NAME,
    ResearchSubagent,
    build_research_subagent,
    read_node_harness,
)
from library.algorithms.wallace.operators._shared.wallace.subagent_core.system_prompt import (
    BRIEFING_SUMMARY_NOTE,
    HARNESS_TOOL,
    HARNESS_TOOL_DESCRIPTION,
    HARNESS_TOOL_PARAMS,
    PARENT_HARNESS_LEFT_OUT,
    QUERY_TOOL,
    QUERY_TOOL_DESCRIPTION,
    QUERY_TOOL_SQL,
    RESEARCH_DESCRIPTION,
    proposer_knowledge,
)
from library.algorithms.wallace.operators._shared.wallace.subagent_core.task_tool import TASK_TOOL, ResearchTaskTool

if TYPE_CHECKING:
    from library.algorithms.wallace.operators._shared.wallace.digester_core.digesters import DigesterSwarm
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.static_checks import VerificationCheck

#: The draw's agent log, in ``proposer/``.
_AGENT_LOG_FILE = "agent_log.jsonl"
#: The candidate as the agent left it, drafts included, saved before they are taken out of it.
_DRAFTS_DIR = "proposer/harness_with_drafts"
#: The edit tools' temporary copies of the candidate.  In the candidate folder, not the system's temporary
#: folder: a draw killed mid-copy leaves them where its resumed draw clears them, or where the run's folder goes.
_SCRATCH_DIR = "proposer/tmp"

#: The final checks: the static checks of the finished candidate, the repair rounds they start when one fails,
#: and ``_finish_candidate``'s own static checks.  Off: every commit and remove is checked on the whole
#: candidate as it will be tested, and refused if any check fails, so a finished candidate always passes them.
#: KEEP THIS CODE UP TO DATE AND DO NOT REMOVE IT: it is kept in case it is needed again.  The tests turn it
#: on to keep it working.
FINAL_CHECKS = False
#: The most of a repair round's reply that ``record.json`` keeps.
_REPAIR_REPLY_CHARS = 800


class AgentProposerError(RuntimeError):
    """The main agent's run ended in an error instead of a reply."""


class AgentProposer(ProposerBase):
    """Write one candidate per draw: the main agent with its research subagents.

    The shared steps (resume, the digests, the hypothesis and explanation calls, reading the
    parent, the candidate checks, the record) are ``ProposerBase``'s; the step that writes the
    candidate (``_propose``) is its own.  ``agent_config`` is the ``agent_proposer:`` block, its
    only settings (also ``self.config``): its ``model_config_ref`` is the main agent's model and
    the hypothesis and explanation calls', and ``max_transport_retries`` bounds the retries of
    every model call, the agents' included.  ``agent_model`` and ``chat`` replace the configured
    models (tests pass fakes), and ``research_model`` the research subagents' (``research_subagent.model_config_ref``,
    else the main agent's).
    """

    operation_prefix = "agent_proposer"

    def __init__(
        self,
        *,
        agent_config: AgentProposerConfig,
        research_config: ResearchSubagentConfig,
        tasks_by_id: dict[str, dict[str, Any]],
        chat: ChatModel | None = None,
        agent_model: Model | None = None,
        digesters: DigesterSwarm | None = None,
        proposal_concurrency: int | None = None,
        research_model: Model | None = None,
    ) -> None:
        if not agent_config.model_config_ref and (agent_model is None or chat is None):
            raise ValueError("AgentProposer needs agent_proposer.model_config_ref, or both an agent model and a chat")
        super().__init__(config=agent_config, tasks_by_id=tasks_by_id, chat=chat, digesters=digesters)
        self.agent_config = agent_config
        self.research_config = research_config
        self.agent_model = agent_model
        self.research_model = research_model
        #: The nodes placed last whose changes the "Surface history" block counts:
        #: ``agent_proposer.surface_history_nodes``, else three times ``proposal_concurrency``
        #: (``branching.proposal_concurrency``, the draws open at once; its default when not given).
        concurrency = proposal_concurrency or BranchingConfig().proposal_concurrency
        self.surface_history_nodes = agent_config.surface_history_nodes or 3 * concurrency

    async def _propose(
        self,
        assignment: Draw,
        *,
        output_dir: Path,
        record: dict[str, Any],
        hypothesis: str,
        digests: dict[str, str],
    ) -> Proposal:
        derived_from = await self._read_derived_from(assignment, output_dir=output_dir, record=record)
        if isinstance(derived_from, Proposal):
            return derived_from
        role, package, surfaces, derived_from_sha256, detail = derived_from

        contexts = digests
        # The engine makes each candidate at <run>/candidates/<id> and saves the tree at <run>/tree_state.yaml.
        tree_state = output_dir.parent.parent / "tree_state.yaml"
        tree = await self._search_tree(assignment, tree_state, record)
        overview = await self._overview(assignment, record)
        history = await self._surface_history(record)
        focus = self.focus_order(assignment, list(assignment.focus_task_ids))
        messages, prompt_stats = self.build_agent_messages(
            assignment,
            surfaces,
            focus,
            contexts,
            detail=detail,
            overview=overview,
            hypothesis=hypothesis,
            history=history,
            tree=tree,
            layout=liteagent_layout.layout(package),
        )
        # Not in the proposer's own package: its subagents are told where these are, and the record keeps which
        # draws had a passed episode to learn from.
        prompt_stats["passed_episode_digests"] = await self._passed_episode_digests(assignment, focus)
        record["prompt"] = prompt_stats
        await asyncio.to_thread(_write_json, output_dir / _RECORD_DIR / _PROMPT_FILE, {"messages": messages})
        # The subagents see a long focus digest as its summary: they can read the digest itself in the database.
        shown = await self._briefing_digests(assignment, contexts, record)
        briefing = self.build_briefing(
            assignment,
            surfaces,
            focus,
            shown,
            detail=detail,
            overview=overview,
            hypothesis=hypothesis,
            history=history,
            tree=tree,
        )
        record["prompt"]["briefing_chars"] = len(briefing)

        scratch = output_dir / _SCRATCH_DIR
        editor = CandidateEditor(
            package,
            surfaces,
            config=self.agent_config,
            known_task_ids=set(self.tasks_by_id),
            role=role,
            scratch=scratch,
            repair_rounds=FINAL_CHECKS,
        )
        log_path = output_dir / _RECORD_DIR / _AGENT_LOG_FILE
        # A resumed draw starts its log and its saved drafts again, as it starts its candidate again, and clears
        # the temporary copies a killed draw left.
        await asyncio.to_thread(log_path.unlink, missing_ok=True)
        await asyncio.to_thread(shutil.rmtree, output_dir / _DRAFTS_DIR, ignore_errors=True)
        await asyncio.to_thread(shutil.rmtree, scratch, ignore_errors=True)
        record["agent_log"] = f"{_RECORD_DIR}/{_AGENT_LOG_FILE}"
        log = AgentLog(log_path)
        final_turn = self._final_turn_rail()
        research_cap = self._research_cap_rail()
        started = time.monotonic()
        agent = research = None
        try:
            agent, research = await self._build_agent(
                assignment,
                editor,
                focus,
                system_prompt=messages[0]["content"],
                briefing=briefing,
                proposer_knows=self.proposer_knowledge(assignment, detail, focus, prompt_stats),
                tree_state=tree_state,
                log=log,
                final_turn=final_turn,
                research_cap=research_cap,
            )
            reply_text = await self._run_with_repairs(
                agent,
                final_turn,
                editor,
                messages[1]["content"],
                role=role,
                package=package,
                record=record,
                log=log,
            )
        except Exception as exc:  # noqa: BLE001 - one broken draw must never stop the run
            return _rejected("agent_failed", exc)
        finally:
            record["call_duration_ms"] = max(0, round((time.monotonic() - started) * 1000))
            if agent is not None:
                await _release_agent(agent, research)
            # The candidate with its drafts is saved for the record; then the drafts come out of it, before
            # it is hashed, checked or tested.
            await asyncio.to_thread(editor.finish, output_dir / _DRAFTS_DIR)
            # Whatever copies could not be removed when made (a file still locked, on Windows).
            await asyncio.to_thread(shutil.rmtree, scratch, ignore_errors=True)
            record["edits"] = editor.edits
            if editor.dropped:
                record["dropped_edits"] = editor.dropped
            record["drafts"] = editor.draft_records()
            if editor.drafts:
                record["harness_with_drafts"] = _DRAFTS_DIR
            record["research_calls"] = research_cap.calls
        await asyncio.to_thread(_write_text, output_dir / _RECORD_DIR / _REPLY_FILE, reply_text)

        if not editor.edits:
            return Proposal(harness_refs_path="", status="no_change", error="the agent wrote no change")
        return await self._finish_candidate(
            assignment,
            role=role,
            package=package,
            derived_from_sha256=derived_from_sha256,
            output_dir=output_dir,
            record=record,
            rail_files=editor.changed_rail_files(),
            static_checks=FINAL_CHECKS,
        )

    # -- the instructions -------------------------------------------------------

    def build_agent_messages(
        self,
        assignment: Draw,
        surfaces: HarnessSurfaces,
        focus: list[str],
        contexts: dict[str, str],
        detail: LineageDetail | None = None,
        overview: str = "",
        hypothesis: str = "",
        history: str = "",
        tree: str = "",
        layout: str = "plugin",
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """The system prompt and the user message, and their sizes for the record.

        ``focus`` is the focus tasks in procedure order.  The results blocks cover the
        focus tasks.  When everything is longer than ``max_prompt_chars``, the lineage
        blocks are dropped; the rest is never cut.
        """
        system = agent_prompt.agent_system_prompt(
            surfaces=self.agent_config.surfaces,
            focus_task_ids=focus,
            max_item_chars=self.agent_config.max_item_chars,
            rules=assignment.rules,
            max_iterations=self.agent_config.max_iterations,
            max_research_calls=self.agent_config.max_research_calls,
            write_tool=WRITE_TOOL,
            edit_tool=EDIT_TOOL,
            commit_tool=COMMIT_TOOL,
            remove_tool=REMOVE_TOOL,
            read_tool=READ_TOOL,
            task_tool=TASK_TOOL,
            researcher=RESEARCH_SUBAGENT_NAME,
            lookup_tool=LOOKUP_TOOL,
            example_files=render_examples(self.agent_config.surfaces, layout),
            web_tools=self.agent_config.web_tools,
            web_search=is_free_search_enabled(),
            unsafe_code=self.agent_config.unsafe_code,
            layout=layout,
        )
        sections, focus_blocks = self._briefing_sections(
            assignment, surfaces, focus, contexts, detail, overview, hypothesis, history, tree
        )
        sections, omitted = trim_lineage(
            sections, room=self.agent_config.max_prompt_chars - len(system) - _chars(focus_blocks)
        )
        sections.extend(focus_blocks)

        user = "\n\n".join(section.text for section in sections)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        stats = {
            "chars": len(system) + len(user),
            "section_chars": {"system": len(system), **{section.name: len(section.text) for section in sections}},
            "focus_task_ids": focus,
            "digest_task_ids": sorted(task_id for task_id in focus if contexts.get(task_id)),
            "hypothesis": bool(hypothesis.strip()),
            "lineage_omitted": len(omitted),
        }
        return messages, stats

    def build_briefing(
        self,
        assignment: Draw,
        surfaces: HarnessSurfaces,
        focus: list[str],
        contexts: dict[str, str],
        detail: LineageDetail | None = None,
        overview: str = "",
        hypothesis: str = "",
        history: str = "",
        tree: str = "",
    ) -> str:
        """The research subagents' briefing: the proposer's user message, on the briefing's own budget, with
        ``contexts`` the focus tasks' digests as the subagents see them (``_briefing_digests``).

        Within ``research_subagent.max_briefing_chars``: the oldest ancestors are left out first,
        then B's harness block is cut (two thirds kept from its start, one third from its end),
        or replaced by a note (``PARENT_HARNESS_LEFT_OUT``) when less room is left than the note takes.
        The results, the hypothesis and the focus tasks are never cut, so a budget smaller than
        they are is exceeded.
        """
        limit = self.research_config.max_briefing_chars
        sections, focus_blocks = self._briefing_sections(
            assignment, surfaces, focus, contexts, detail, overview, hypothesis, history, tree
        )
        sections, _ = trim_lineage(sections, room=limit - _chars(focus_blocks))
        over = _chars([*sections, *focus_blocks]) - 2 - limit
        if over > 0:
            left_out = PARENT_HARNESS_LEFT_OUT.format(node_id=assignment.node_id, harness_tool=HARNESS_TOOL)
            for index, section in enumerate(sections):
                if section.name == "derived_from_harness":
                    room = len(section.text) - over
                    text = _clip(section.text, room) if room > len(left_out) else left_out
                    sections[index] = ContextSection(section.name, text)
        return "\n\n".join(section.text for section in [*sections, *focus_blocks])

    def proposer_knowledge(
        self, assignment: Draw, detail: LineageDetail | None, focus: list[str], prompt_stats: dict[str, Any]
    ) -> str:
        """What the proposer was given in this draw, as the subagents are told it (``subagent_core``).

        Read from the instructions as built (``prompt_stats``), not from the briefing: each
        trims the lineage on its own budget, and the subagent needs to know the proposer's.
        """
        lineage = assignment.lineage
        chain = lineage.chain if lineage is not None else ()
        omitted = prompt_stats["lineage_omitted"]
        return proposer_knowledge(
            parent=assignment.node_id,
            ancestors=[commit.node_id for commit in chain[:-1]],
            omitted=omitted,
            changed=[commit.node_id for commit in chain[omitted:] if commit.derived_from_id],
            seed=(
                lineage.root.node_id
                if lineage is not None and "lineage_root_harness" in prompt_stats["section_chars"]
                else ""
            ),
            focus_task_ids=focus,
            digest_task_ids=prompt_stats["digest_task_ids"],
            has_hypothesis=prompt_stats["hypothesis"],
            has_search_tree="search_tree" in prompt_stats["section_chars"],
            has_surface_history="surface_history" in prompt_stats["section_chars"],
            passed_episodes=prompt_stats.get("passed_episode_digests"),
        )

    def _briefing_sections(
        self,
        assignment: Draw,
        surfaces: HarnessSurfaces,
        focus: list[str],
        contexts: dict[str, str],
        detail: LineageDetail | None,
        overview: str = "",
        hypothesis: str = "",
        history: str = "",
        tree: str = "",
    ) -> tuple[list[ContextSection], list[ContextSection]]:
        """The blocks the proposer and its subagents share: B's and the lineage's, then the search tree
        (when there is one), the database overview, the surface history (when there is one), the hypothesis and the
        focus tasks, which are never cut."""
        task_ids = sorted(focus)
        sections = [
            ContextSection(
                "derived_from_harness",
                render_harness(
                    assignment.node_id,
                    surfaces,
                    max_item_chars=self.agent_config.max_item_chars,
                    max_skill_chars=self.agent_config.max_skill_chars,
                ),
            ),
            ContextSection("derived_from_results", render_results(assignment, task_ids)),
        ]
        if detail is not None:
            sections.extend(
                render_lineage_sections(
                    assignment,
                    detail,
                    task_ids,
                    max_item_chars=self.agent_config.max_item_chars,
                    max_skill_chars=self.agent_config.max_skill_chars,
                )
            )
        shown = overview.strip() or agent_prompt.NO_OVERVIEW
        tail = []
        if tree.strip():
            tail.append(ContextSection("search_tree", agent_prompt.SEARCH_TREE.format(tree=tree.strip())))
        tail.append(ContextSection("database_overview", agent_prompt.DATABASE_OVERVIEW.format(overview=shown)))
        if history.strip():
            tail.append(ContextSection("surface_history", agent_prompt.SURFACE_HISTORY.format(history=history.strip())))
        tail += [
            ContextSection(
                "hypothesis",
                agent_prompt.HYPOTHESIS.format(
                    node_id=assignment.node_id, hypothesis=hypothesis.strip() or agent_prompt.NO_HYPOTHESIS
                ),
            ),
            ContextSection("focus_tasks", self._render_focus_tasks(assignment, focus, contexts)),
        ]
        return sections, tail

    def _render_focus_tasks(self, assignment: Draw, focus: list[str], contexts: dict[str, str]) -> str:
        if not focus:
            return agent_prompt.NO_FOCUS_TASKS
        counted = _frozen_results(assignment)
        blocks = [agent_prompt.FOCUS_TASKS_HEADER.format(count=len(focus))]
        # The wrapper every digest cut, once, before all of them.
        if wrapper := render_task_wrapper(self.task_wrapper):
            blocks.append(wrapper)
        for number, task_id in enumerate(focus, start=1):
            count = counted.get(task_id)
            result = (
                improver_prompt.EPISODE_COUNT.format(passes=count.passes, episodes=count.episodes)
                if count and count.episodes
                else improver_prompt.NO_EPISODES
            )
            digest = contexts.get(task_id, "").strip() or agent_prompt.NO_DIGEST
            blocks.append(agent_prompt.FOCUS_TASK.format(number=number, task_id=task_id, result=result, digest=digest))
        return "\n\n".join(blocks)

    # -- internals ----------------------------------------------------------------

    async def database_overview(self, assignment: Draw) -> str:
        """How much the research database holds (``TaskDatabase.overview``): the tree's totals, what the other
        nodes hold on each focus task, and B's results and digests on its other tasks.

        The agent reads it to decide how much of the tree to research: an early draw should not send
        subagents into an empty database, and a late one should not ignore a rich one.  The text goes
        into the instructions and the subagents' briefing as it is.  With no database, it says there is
        nothing to read.
        """
        if self.digesters is None:
            return agent_prompt.NO_DATABASE_OVERVIEW
        lineage = assignment.lineage
        ancestors = [commit.node_id for commit in lineage.chain[:-1]] if lineage is not None else []
        return await self.digesters.db_conn.overview(assignment.node_id, assignment.focus_task_ids, ancestors)

    def research_tools(self, assignment: Draw, tree_state: Path) -> list[Tool | ToolCard]:
        """The research subagents' tools: one SQL statement on the research database (``TaskDatabase.query``), and
        one node's harness (``read_node_harness``), found through ``tree_state``, the run's ``tree_state.yaml``.

        None when the run has no database (no ``digesters``): the subagents' prompt then says so.
        """
        if self.digesters is None:
            return []
        database = self.digesters.db_conn

        @tool(
            name=QUERY_TOOL,
            description=QUERY_TOOL_DESCRIPTION.format(
                max_rows=_QUERY_ROWS, cell_chars=_CELL_CHARS, answer_chars=_ANSWER_CHARS, query_seconds=_QUERY_SECONDS
            ),
            input_params={
                "type": "object",
                "properties": {"sql": {"type": "string", "description": QUERY_TOOL_SQL}},
                "required": ["sql"],
            },
        )
        async def query_research_database(sql: str) -> str:
            return await database.query(sql)

        @tool(
            name=HARNESS_TOOL,
            description=HARNESS_TOOL_DESCRIPTION.format(max_chars=_ANSWER_CHARS),
            input_params={
                "type": "object",
                "properties": {
                    key: {"type": "string", "description": text} for key, text in HARNESS_TOOL_PARAMS.items()
                },
                "required": ["node_id"],
            },
        )
        async def read_harness_of_node(node_id: str, surface: str = "", name: str = "", path: str = "") -> str:
            return await asyncio.to_thread(read_node_harness, tree_state, node_id, surface, name, path)

        return [query_research_database, read_harness_of_node]

    async def _overview(self, assignment: Draw, record: dict[str, Any]) -> str:
        """The database overview text; empty when there is none or it fails."""
        try:
            text = str(await self.database_overview(assignment) or "").strip()
        except Exception as exc:  # noqa: BLE001 - the draw goes on without it
            record["database_overview"] = {"status": "failed", "error": _error_message(exc)}
            return ""
        record["database_overview"] = {"chars": len(text)}
        return text

    async def _search_tree(self, assignment: Draw, tree_state: Path, record: dict[str, Any]) -> str:
        """The "Search tree" block's text (``proposer_core/search_tree.py``), read from the run's ``tree_state.yaml``;
        empty, and the block left out, when reading it fails."""
        try:
            text = await asyncio.to_thread(
                read_search_tree,
                tree_state,
                derived_from_id=assignment.node_id,
                draw=assignment.draw,
                max_chars=self.agent_config.search_tree_chars,
            )
        except Exception as exc:  # noqa: BLE001 - the draw goes on without it
            record["search_tree"] = {"status": "failed", "error": _error_message(exc)}
            return ""
        record["search_tree"] = {"chars": len(text)}
        return text

    async def _passed_episode_digests(self, assignment: Draw, focus: list[str]) -> dict[str, list[str]]:
        """B's passed episodes of its focus tasks that have a digest in the database (``PassedEpisodeDigests``):
        task id -> run ids.  None without a database, or when it cannot be read."""
        if self.digesters is None:
            return {}
        try:
            runs = await self.digesters.db_conn.passed_episodes(assignment.node_id)
        except Exception:  # noqa: BLE001 - the draw goes on; its subagents can still find the rows themselves
            return {}
        return {task_id: runs[task_id] for task_id in focus if task_id in runs}

    async def _surface_history(self, record: dict[str, Any]) -> str:
        """The "Surface history" block's text (``TaskDatabase.surface_history``); empty, and the block left out, when
        the run has no database or reading it fails."""
        if self.digesters is None:
            return ""
        try:
            text = await self.digesters.db_conn.surface_history(self.agent_config.surfaces, self.surface_history_nodes)
        except Exception as exc:  # noqa: BLE001 - the draw goes on without it
            record["surface_history"] = {"status": "failed", "error": _error_message(exc)}
            return ""
        record["surface_history"] = {"chars": len(text), "nodes": self.surface_history_nodes}
        return text

    async def _briefing_digests(
        self, assignment: Draw, digests: dict[str, str], record: dict[str, Any]
    ) -> dict[str, str]:
        """The focus tasks' digests as the subagents' briefing shows them: each as its summary in the database, with
        a note that the digest itself is there too (``BRIEFING_SUMMARY_NOTE``); a digest its own summary, or with
        none saved, as it is.  Without a database, or when it cannot be read, the digests themselves."""
        if self.digesters is None:
            return digests
        shown = {}
        try:
            for task_id, digest in digests.items():
                summary = await self.digesters.db_conn.get_summary(assignment.node_id, task_id) or digest
                note = BRIEFING_SUMMARY_NOTE.format(node_id=assignment.node_id, task_id=task_id)
                shown[task_id] = digest if summary == digest else f"{note}\n{summary}"
        except Exception as exc:  # noqa: BLE001 - the subagents get the digests themselves
            record["briefing_summaries"] = {"status": "failed", "error": _error_message(exc)}
            return digests
        return shown

    def _research_cap_rail(self) -> ResearchCapRail:
        """The main agent's research cap; its ``calls`` is how many subagents the draw sent."""
        return ResearchCapRail(
            self.agent_config.max_research_calls,
            task_tool=TASK_TOOL,
            refusal=agent_prompt.RESEARCH_CAP_REACHED.format(max_research_calls=self.agent_config.max_research_calls),
        )

    def _task_tool_description(self) -> str:
        """``task_tool``'s description: Wallace's, naming the research subagent's tools (none without a database)."""
        tools = (QUERY_TOOL, HARNESS_TOOL) if self.digesters is not None else ()
        return agent_prompt.TASK_TOOL_DESCRIPTION.format(
            researcher=RESEARCH_SUBAGENT_NAME,
            description=RESEARCH_DESCRIPTION,
            tools=", ".join(tools) or "none",
        )

    async def _build_agent(
        self,
        assignment: Draw,
        editor: CandidateEditor,
        focus: list[str],
        *,
        system_prompt: str,
        briefing: str,
        proposer_knows: str = "",
        tree_state: Path,
        log: AgentLog,
        final_turn: FinalTurnRail | None = None,
        research_cap: ResearchCapRail | None = None,
    ) -> tuple[ReActAgent, ResearchSubagent]:
        """The draw's main agent, and its research subagents (for ``_release_agent``).  ``final_turn`` is its
        turn-limit rail, when the caller needs to keep it; ``tree_state`` is the run's ``tree_state.yaml``, where
        the subagents' harness tool finds each node."""
        retries = self.agent_config.max_transport_retries
        research = build_research_subagent(
            self.research_config,
            node_id=assignment.node_id,
            focus_task_ids=focus,
            tools=self.research_tools(assignment, tree_state),
            briefing=briefing,
            proposer_knows=proposer_knows,
            database_layout=self.digesters.db_conn.layouts if self.digesters is not None else "",
            candidate_changes=editor.current_changes,
            search=agent_prompt.search_section(assignment.rules, for_researcher=True),
            model=self.research_model,
            rails=[
                # Shared by every subagent of the draw: each spawn gets its own fork of it.
                WallaceAnomalyRail(retries),
                AgentLogRail(log, RESEARCH_SUBAGENT_NAME),
            ],
        )
        model = self.agent_model or load_model(self.agent_config.model_config_ref)
        # The source of the API the example tools and rails use, when the agent may write those.
        layout = liteagent_layout.layout(editor.package)
        api = [lookup_tool(layout)] if set(CODE_SURFACES) & set(self.agent_config.surfaces) else []
        # The harness's web search and page fetch (as auto_harness's research tools); search only when a search
        # backend is turned on, as the harness's agent factory leaves it out otherwise.
        web = (
            [
                *([WebFreeSearchTool(language="en")] if is_free_search_enabled() else []),
                WebFetchWebpageTool(language="en"),
            ]
            if self.agent_config.web_tools
            else []
        )
        task_tool = ResearchTaskTool(
            {RESEARCH_SUBAGENT_NAME: lambda: research.spawn(model)}, description=self._task_tool_description()
        )
        agent = await build_react_agent(
            card=AgentCard(name="agent_proposer", description="Writes one Wallace candidate harness"),
            model=model,
            system_prompt=system_prompt,
            # The edit tools, then the rest; no file or shell tools.
            tools=[*editor.tools(), *api, *web, task_tool],
            rails=[
                final_turn or self._final_turn_rail(),
                research_cap or self._research_cap_rail(),
                # Compacts the main agent's context before it fills.
                CompactionRail(),
                WallaceAnomalyRail(retries),
                AgentLogRail(log, "main"),
            ],
            max_iterations=self.agent_config.max_iterations,
        )
        return agent, research

    def _final_turn_rail(self) -> FinalTurnRail:
        """The main agent's turn-limit rail: "Turn X of Y", the countdown with its wrap-up warning, and a last turn
        with no tools."""
        return FinalTurnRail(
            self.agent_config.max_iterations,
            agent_prompt.FINAL_TURN_NOTE,
            warning_turns=self.agent_config.warning_turns,
            warning=agent_prompt.TURN_LIMIT_WARNING,
        )

    async def _run_with_repairs(
        self,
        agent: Any,
        final_turn: FinalTurnRail,
        editor: CandidateEditor,
        user_message: str,
        *,
        role: str,
        package: Path,
        record: dict[str, Any],
        log: AgentLog,
    ) -> str:
        """The main agent's run, then repair rounds while its candidate fails the static checks; its last reply.

        Like the old system's verify-then-repair: when the agent has finished and wrote
        changes, the candidate package gets the static checks.  If any fail, the agent is sent
        back, in the same session so it still has its conversation, with the failed checks,
        the package's files and the failed files' contents.  After each round the checks run
        again, for at most ``max_repair_rounds`` rounds.  A candidate that still fails is left
        to ``_finish_candidate``, which rejects it.  The run has no time limit: its turn limits
        bound it, and the model client's timeout ends a stalled call.  ``record["repair"]`` says
        what happened.

        Each repair round counts its own changes: the agent may change any item once in it, the
        items it changed before included.  The checks and the rounds run only with ``FINAL_CHECKS``.
        """
        max_rounds = self.agent_config.max_repair_rounds if FINAL_CHECKS else 0
        repair: dict[str, Any] = {"max_rounds": max_rounds, "status": "not_needed", "rounds": []}
        record["repair"] = repair
        # Every summary the agent wrote, whole, for the explanation call: the run's, then each repair round's.
        summaries: list[dict[str, Any]] = []
        record["summaries"] = summaries
        session = f"agent_proposer_{uuid.uuid4().hex}"
        reply_text = await self._run_agent(agent, user_message, session=session)
        summaries.append({"round": 0, "text": reply_text})
        if max_rounds == 0:
            repair["status"] = "disabled"
            return reply_text
        checks = await self._failed_checks(editor)
        while checks and len(repair["rounds"]) < max_rounds:
            number = len(repair["rounds"]) + 1
            failures = render_check_failures(checks)
            repair["rounds"].append({"round": number, "failed_checks": failures})
            log.append({"event": "repair", "agent": "main", "round": number, "failed_checks": failures})
            message = await asyncio.to_thread(
                render_repair_message,
                package,
                checks,
                round_number=number,
                max_rounds=max_rounds,
                max_iterations=self.agent_config.repair_max_iterations,
                surfaces=self.agent_config.surfaces,
            )
            # The run counts its turns from 1 again, so this round has its own, smaller budget,
            # and its last turn asks for the repair's summary, not the candidate's.
            final_turn.set_limits(self.agent_config.repair_max_iterations, note=agent_prompt.REPAIR_FINAL_TURN_NOTE)
            editor.round = number
            reply_text = await self._run_agent(agent, message, session=session, stage="repair")
            summaries.append({"round": number, "text": reply_text})
            repair["rounds"][-1]["reply"] = _clip(reply_text, _REPAIR_REPLY_CHARS)
            checks = await self._failed_checks(editor)
        if repair["rounds"]:
            repair["status"] = "unrepaired" if checks else "repaired"
        return reply_text

    async def _failed_checks(self, editor: CandidateEditor) -> list[VerificationCheck]:
        """The static checks the candidate fails, without its drafts; none when the agent wrote no change."""
        if not editor.edits:
            return []
        return await asyncio.to_thread(editor.failed_checks)

    async def _run_agent(self, agent: Any, user_message: str, *, session: str, stage: str = "propose") -> str:
        """One run of the main agent on ``session``, its model calls counted under ``stage``; its final reply."""

        async def run() -> Any:
            return await Runner.run_agent(agent=agent, inputs={"query": user_message}, session=session)

        result = await model_usage_stage(stage)(run)()
        if isinstance(result, dict):
            output = str(result.get("output", result.get("answer", "")))
            if result.get("result_type") == "error":
                raise AgentProposerError(output)
            return output
        return str(result)


async def _release_agent(agent: ReActAgent, research: ResearchSubagent | None) -> None:
    """Take a draw's agents out of process-wide state: the main agent's rails out of ``Runner.callback_framework``,
    and the agents' tools out of ``Runner.resource_mgr`` (each research subagent's rails go when it finishes).

    The run shares both across its draws, and each draw's agents register there under ids of their own (their
    cards' random ids): left there, every draw's tools and rails, and the editor, log and context they hold, would
    stay for the rest of the run.  The research subagents a draw sends share one card, so its id names all of their
    tools.  A failure here is logged, never raised: it must not replace the draw's outcome.
    """
    try:
        await release_rails(agent)
        agent.ability_manager.teardown_tools()
        if research is not None:
            research.release()
    except Exception:  # noqa: BLE001 - cleanup never replaces the draw's outcome
        logger.exception("[AgentProposer] releasing the draw's agents from the resource manager failed")


def _chars(sections: list[ContextSection]) -> int:
    """The length of ``sections`` joined with a blank line ("\\n\\n"), counting one join per block."""
    return sum(len(section.text) + 2 for section in sections)


__all__ = ["AgentProposer", "AgentProposerError"]
