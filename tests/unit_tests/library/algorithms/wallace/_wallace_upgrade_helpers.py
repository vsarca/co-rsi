# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Deterministic doubles for the Wallace upgrade's executable specification.

The proposal leaves Python interfaces open. These tests use one small forward
contract, centralized here so it can be adapted without rewriting scenarios:

* Draw carries ``focus_task_ids``, as real draws do.

The WRS priority and draw (section 3 of upgrade_proposal_slopfree.md) are
tested in ``test_wallace_wrs.py``.
"""

import asyncio
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from openjiuwen.rsi.harness_rsi.config import AutoCoordinatingHarnessConfig

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit, TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.ingredient.episodes import EpisodeOutcome
from library.algorithms.wallace.operators._shared.wallace.ingredient.proposal import Proposal
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import (
    EpisodeLedger,
    TaskIndex,
    stored_pass_mask,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw, HarnessTree, _Node
from library.algorithms.wallace.operators._shared.wallace.tree_engine import BranchTreeEngine


def make_engine(branching=None):
    """Real coordinator with inert dependencies: never construct a model or sandbox."""
    return BranchTreeEngine(
        AutoCoordinatingHarnessConfig.from_dict({"evaluator": {"backend": "single_harness"}}),
        branching=branching or BranchingConfig(),
        evaluator=object(),
        proposer=SimpleNamespace(propose=AsyncMock(return_value=Proposal("/h/candidate", "success"))),
    )


def make_tree(counts, *, config=None):
    config = config or BranchingConfig()
    index = TaskIndex(counts)
    tree = HarnessTree(index, config)
    runs = {task: TaskEpisodes(task, 4, passes) for task, passes in counts.items()}
    mask = stored_pass_mask(runs, index, config.gap_rule)
    tree.plant_seed(
        "/h/seed",
        mask,
        commit=Commit.freeze(
            node_id="seed",
            parent_id="blank-root",
            harness_refs_path="/h/seed",
            pass_task_ids=index.task_ids_of(mask),
            counts=runs,
        ),
    )
    return tree


def add_node(tree, node_id, counts, *, dead=False):
    runs = {task: TaskEpisodes(task, 4, passes) for task, passes in counts.items()}
    mask = stored_pass_mask(runs, tree.index, tree.config.gap_rule)
    node = _Node(
        node_id,
        f"/h/{node_id}",
        mask,
        derived_from_id="seed",
        dead=dead,
        commit=Commit.freeze(
            node_id=node_id,
            parent_id="seed",
            harness_refs_path=f"/h/{node_id}",
            pass_task_ids=tree.index.task_ids_of(mask),
            counts=runs,
        ),
    )
    tree.connect_parent_child(tree.seed, node)
    return node


def draws_in_a_row(tree, count, seed=0):
    """Up to ``count`` draws from one generator, none of them resolved; fewer once no node can be drawn."""
    rng = random.Random(seed)
    draws = []
    for number in range(1, count + 1):
        draw = tree.draw_node(rng, draw=number)
        if draw is None:
            break
        draws.append(draw)
    return draws


def assignment_for(tree, *, focus, index=1):
    seed = tree.seed
    return Draw(
        draw=index,
        node_id=seed.node_id,
        harness_refs_path=seed.harness_refs_path,
        focus_task_ids=tuple(focus),
        priority=1.0,
        lineage=tree.lineage_of(seed),
        rules=tree.config.placement_rules,
    )


class CountingRunner:
    """Run-index based outcomes, so triage top-ups must reuse their initial runs.

    ``patterns`` maps task ids to bool sequences; ``counts`` maps harness paths
    to task pass counts (out of four). Neither depends on request batching.
    """

    def __init__(self, *, patterns=None, counts=None, inconclusive=()):
        self.patterns = patterns or {}
        self.counts = counts or {}
        self.inconclusive = set(inconclusive)
        self.requests = []

    async def run(self, requests):
        self.requests.extend(requests)
        outcomes = []
        for request in requests:
            if request.task_id in self.patterns:
                passed = self.patterns[request.task_id][request.run_index - 1]
            else:
                passed = request.run_index <= self.counts.get(request.harness_refs_path, {}).get(request.task_id, 0)
            unknown = (request.harness_refs_path, request.task_id) in self.inconclusive
            outcomes.append(
                EpisodeOutcome(
                    harness_refs_path=request.harness_refs_path,
                    task_id=request.task_id,
                    run_index=request.run_index,
                    status="error" if unknown else ("passed" if passed else "failed"),
                    passed=passed and not unknown,
                    inconclusive=unknown,
                    score=None if unknown else float(passed),
                    node_ref=request.node_ref,
                )
            )
        return outcomes

    async def close(self):
        return None


class HeldRunner(CountingRunner):
    """Like CountingRunner, but a batch that holds a task of ``held`` waits for ``release``."""

    def __init__(self, *, held=(), **kwargs):
        super().__init__(**kwargs)
        self.held = set(held)
        self.release = asyncio.Event()

    async def run(self, requests):
        if any(request.task_id in self.held for request in requests):
            await self.release.wait()
        return await super().run(requests)


async def produce_candidate(tree, assignment, runner, output_dir: Path):
    engine = make_engine(tree.config)
    ledger = EpisodeLedger()
    result = await engine._produce_candidate(
        assignment=assignment,
        proposer=engine._injected_proposer,
        episode_runner=runner,
        ledger=ledger,
        evidence=SimpleNamespace(for_harness=AsyncMock(return_value="")),
        index=tree.index,
        output_dir=output_dir,
        on_event=None,
    )
    return result, ledger
