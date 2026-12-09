# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""One CO-RSI operator call of a Wallace run: Wallace's draw, digesters and proposer, built inside the call.

Wallace builds these once per engine process; on CO-RSI each Diagnose and Optimize call is a process of its own, so
each call builds them again from the run state the orchestrator serves (``corsi.run_state``), in a temporary folder
laid out as Wallace's run folder: ``tree_state.yaml`` and node harnesses in the mirror (``Mirror``), the candidate in
``candidates/<id>``.  What is shared between draws (the database, the digesters' limit and locks, the duplicate
hashes) stays the orchestrator's, so the draws share it as in one Wallace process.

Wallace's settings are the orchestrator's config (``library.algorithms.wallace.config``), served as
``settings``: one block, as one ``orchestrating.yaml`` configures a Wallace run.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from library.algorithms.wallace.operators._shared.wallace.agent_proposer import AgentProposer
from library.algorithms.wallace.operators._shared.wallace.corsi.evidence import CorsiEpisodes
from library.algorithms.wallace.operators._shared.wallace.corsi.models import (
    MeteredAgentModel,
    MeteredChat,
    named_model,
)
from library.algorithms.wallace.operators._shared.wallace.corsi.run_state import (
    Lease,
    LeaseLocks,
    Mirror,
    RemoteSeenHarnesses,
    RemoteTaskDatabase,
    RunState,
)
from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import Wrapper, load_log_rules
from library.algorithms.wallace.operators._shared.wallace.digester_core.database import _ANSWER_CHARS  # noqa: PLC2701
from library.algorithms.wallace.operators._shared.wallace.digester_core.digesters import DigesterSwarm
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import TaskIndex
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw, HarnessTree
from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import AgentProposerConfig
from library.algorithms.wallace.operators._shared.wallace.subagent_core.config import ResearchSubagentConfig
from library.algorithms.wallace.operators._shared.wallace.subagent_core.research import read_node_harness
from library.algorithms.wallace.operators._shared.wallace.subagent_core.system_prompt import (
    HARNESS_TOOL,
    HARNESS_TOOL_DESCRIPTION,
    HARNESS_TOOL_PARAMS,
)

#: The run-wide limit of the digesters' model calls (``agent_proposer.digester_concurrency``).
DIGESTER_CALLS = "digester-calls"


class WallaceCall:
    """The Wallace objects of one operator call, on the call's context ``ctx``."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self.state = RunState(getattr(ctx, "run_state", None))
        settings = self.state.ask("settings")
        self.agent_config = AgentProposerConfig.from_dict(settings["agent_proposer"])
        self.research_config = ResearchSubagentConfig.from_dict(settings["research_subagent"])
        self.branching = BranchingConfig.from_dict(settings["branching"])
        self.metric: str = settings["metric"]
        self.judge: str = settings["judge"]
        self.max_turns: int | None = settings["max_turns"]
        self.root = Path(tempfile.mkdtemp(prefix="corsi-wallace-call-"))
        self.mirror = Mirror(self.state, self.root, role=settings["role"])
        tasks = self.state.ask("tasks")
        self.task_ids: tuple[str, ...] = tuple(tasks["task_ids"])
        self.wrapper = Wrapper(prefix=tuple(tasks["wrapper"]["prefix"]), suffix=tuple(tasks["wrapper"]["suffix"]))
        self.db = RemoteTaskDatabase(self.state)

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    # -- the draw ---------------------------------------------------------------------------------------------------

    def draw(self, spec: dict[str, Any]) -> Draw:
        """The draw ``spec`` names (``draw``, ``node_id``, ``focus_task_ids``, ``priority``), as the tree made it:
        its derived-from node's harness, its lineage (with each change's diff) and its own episodes, all in the
        mirror."""
        tree = self.tree()
        node = tree.node(spec["node_id"])
        lineage = [item.node_id for item in node.path_to_root() if not item.is_blank_root]
        self.mirror.refresh(with_diffs_of=lineage)
        for node_id in lineage:
            self.mirror.harness(self.mirror.snapshots[node_id])
        tree = self.tree(refresh=False)
        return tree.reissue(
            draw=int(spec["draw"]),
            node_id=spec["node_id"],
            focus_tasks=list(spec["focus_task_ids"]),
            priority=float(spec["priority"]),
        )

    def tree(self, *, refresh: bool = True) -> HarnessTree:
        """The tree as the orchestrator now has it, its harness refs pointing into the mirror."""
        state = self.mirror.refresh() if refresh else _read_yaml(self.mirror.tree_state_path)
        tree = HarnessTree(TaskIndex(self.task_ids), self.branching)
        tree.restore(state["tree"])
        return tree

    # -- the digesters ----------------------------------------------------------------------------------------------

    def episodes(self, evidence: dict[str, dict[str, Any]]) -> CorsiEpisodes:
        """The episodes of each node in ``evidence``: node id -> its ``snapshot`` and its ``episodes``
        (``[evaluation id, run id]`` pairs, in Wallace's order of its episodes), with each node's harness."""
        ids = [evaluation for node in evidence.values() for evaluation, _ in node["episodes"]]
        reports = dict(zip(ids, self.state.ask("reports", ids=ids)["reports"], strict=True)) if ids else {}
        harnesses = {
            node_id: self._package(self.mirror.harness(node["snapshot"])) for node_id, node in evidence.items()
        }
        return CorsiEpisodes(
            {
                node_id: [reports[evaluation] for evaluation, _ in node["episodes"]]
                for node_id, node in evidence.items()
            },
            episode_ids={node_id: [run for _, run in node["episodes"]] for node_id, node in evidence.items()},
            metric=self.metric,
            harnesses=harnesses,
            judge=self.judge,
            max_turns=self.max_turns,
        )

    def swarm(self, episodes: CorsiEpisodes | None = None) -> DigesterSwarm:
        """Wallace's digesters on the digester model (``worker.models.digester``, else the call's model), with the
        run-wide limit on their model calls and the run-wide lock of each digest."""
        episodes = episodes or CorsiEpisodes({}, metric=self.metric)
        swarm = DigesterSwarm(
            chat=MeteredChat(named_model(self.ctx, "digester")),
            db_conn=self.db,
            log_dir=self.root / "digests",
            wrapper=self.wrapper,
            log_rules=load_log_rules(self.agent_config.log_rules),
            references=episodes.references(),
            max_calls=self.agent_config.digester_concurrency,
            episodes=episodes,
        )
        swarm._calls = Lease(self.state, DIGESTER_CALLS, self.agent_config.digester_concurrency)  # noqa: SLF001
        swarm._locks = LeaseLocks(self.state)  # noqa: SLF001
        return swarm

    # -- the proposer -----------------------------------------------------------------------------------------------

    def proposer(self, swarm: DigesterSwarm) -> AgentProposer:
        """Wallace's agent proposer: the main agent and the hypothesis and explanation calls on the call's model,
        the research subagents on ``worker.models.research`` when the Recipe has it."""
        if self.agent_config.web_tools:
            # As Wallace's driver: the proposer's free_search tool is registered only with this switched on.
            os.environ.setdefault("FREE_SEARCH_DDG_ENABLED", "1")
        models = getattr(self.ctx, "models", None) or {}
        proposer = CorsiAgentProposer(
            agent_config=self.agent_config,
            research_config=self.research_config,
            tasks_by_id={task_id: {"case_id": task_id} for task_id in self.task_ids},
            chat=MeteredChat(self.ctx.model),
            agent_model=MeteredAgentModel(self.ctx.model),
            research_model=(MeteredAgentModel(models["research"]) if "research" in models else None),
            digesters=swarm,
            proposal_concurrency=self.branching.proposal_concurrency,
        )
        proposer.mirror = self.mirror
        proposer._seen = RemoteSeenHarnesses(self.state)  # noqa: SLF001
        return proposer

    def candidate_dir(self, draw: Draw) -> Path:
        """Where Wallace writes the draw's candidate: ``candidates/<id>`` beside the mirror's ``tree_state.yaml``."""
        return self.root / "candidates" / draw.candidate_id

    @staticmethod
    def _package(refs: str) -> str:
        return str(Path(refs).parent / "package")


class CorsiAgentProposer(AgentProposer):
    """The agent proposer, its research subagents reading each node's harness as the tree has it at that moment."""

    mirror: Mirror

    def research_tools(self, assignment: Draw, tree_state: Path) -> list[Any]:
        tools = super().research_tools(assignment, tree_state)
        if not tools:
            return tools
        from openjiuwen.core.foundation.tool import tool  # noqa: PLC0415 - as the agent proposer imports it

        mirror = self.mirror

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
            # The node may have been placed after this draw began: read the tree again, and copy its harness.
            try:
                await asyncio.to_thread(mirror.node_harness, node_id)
            except KeyError:
                pass  # no such node: Wallace's tool says so
            return await asyncio.to_thread(read_node_harness, tree_state, node_id, surface, name, path)

        return [tools[0], read_harness_of_node]


def candidate_draw(draw: Draw, *, candidate_id: str, harness_refs_path: str, own: tuple[str, ...]) -> Draw:
    """The draw with its candidate as the node, as Wallace digests a measured candidate
    (``ProposerBase.digest_candidate``)."""
    return replace(
        draw,
        node_id=candidate_id,
        harness_refs_path=harness_refs_path,
        own_eval_ref_paths=own,
        eval_ref_path="",
        lineage=None,
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    import yaml  # noqa: PLC0415

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
