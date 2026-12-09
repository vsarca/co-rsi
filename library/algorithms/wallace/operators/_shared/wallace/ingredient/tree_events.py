# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The tree projected onto the shared RSI event contract, for the web view."""

from __future__ import annotations

from typing import Any

from openjiuwen.rsi.events import EventNode, EventProgress
from openjiuwen.rsi.schema import RsiTreeNode
from openjiuwen.rsi.usage import usage_snapshot

from library.algorithms.wallace.operators._shared.wallace.ingredient.helper import _number, harness_artifacts
from library.algorithms.wallace.operators._shared.wallace.ingredient.placement import Placement
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import TaskIndex
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import HarnessTree, _Node


def _progress_event(state: dict[str, Any], tree: HarnessTree, *, total_iterations: int) -> EventProgress:
    """The cumulative progress snapshot single-harness emits once per epoch.

    One iteration is one draw, counted once it is placed or rejected.  Until
    the held-out check has run there is no result, so ``score`` is the best
    live node's pass-set share and ``baseline`` the seed's -- the same
    quantity on both sides.  After the
    held-out check, ``score`` is the result's held-out pass rate (its
    training pass rate without held-out tasks), and ``baseline`` stays the
    seed's pass-set share.
    """
    size = max(1, len(tree.index))
    seed = tree.seed
    baseline = TaskIndex.count(seed.pass_mask) / size if seed is not None else None
    score = _number(state.get("best_score"))
    if state.get("status") != "completed":
        live = tree.live_nodes
        score = max((TaskIndex.count(node.pass_mask) / size for node in live), default=baseline)
    return EventProgress(
        iteration=int(state.get("draws_made", 0) or 0) - len(state.get("open_draws") or []),
        total_iterations=max(0, int(total_iterations)),
        score=score,
        baseline=baseline,
        usage=usage_snapshot(state.get("usage")),
    )


def _seed_event(tree: HarnessTree, seed: _Node) -> EventNode:
    return EventNode(
        node=RsiTreeNode(
            node_id=seed.node_id,
            iteration=0,
            parent_id=None,
            type="ROOT",
            adopted=True,
            score=None,
            summary="Seed Harness",
            snapshot_artifact_id=None,
            reason=None,
            failure_class=None,
            changes=[],
            extra={
                "artifact_path": seed.harness_refs_path,
                "iteration_unit": "draw",
                "pass_task_ids": tree.index.task_ids_of(seed.pass_mask),
            },
        ),
        artifacts=harness_artifacts(seed.harness_refs_path),
    )


def _placement_event(tree: HarnessTree, placement: Placement) -> EventNode:
    """Project one placed node onto the shared RSI event contract.

    ``RsiTreeNode`` already carries ``parent_id``, so a real tree needs no new
    event type: the web view draws the branches straight from these.
    """
    node = tree.node(placement.node_id)
    return EventNode(
        node=RsiTreeNode(
            node_id=node.node_id,
            iteration=node.draw,
            parent_id=placement.placed_under_id,
            type="REJECTED" if placement.dead else "ADOPTED",
            adopted=not placement.dead,
            score=None,
            summary=f"{TaskIndex.count(node.pass_mask)} tasks passed",
            snapshot_artifact_id=None,
            reason=placement.reason if placement.dead else None,
            failure_class=None,
            changes=[],
            extra={
                "artifact_path": node.harness_refs_path,
                "iteration_unit": "draw",
                "derived_from_id": placement.derived_from_id,
                "climbed": placement.climbed,
                "lineage_root_id": placement.lineage_root_id,
                "pass_task_ids": list(placement.pass_task_ids),
            },
        ),
        artifacts=harness_artifacts(node.harness_refs_path),
    )
