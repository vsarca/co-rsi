# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The held-out check: how stage 1 picks its single result.

Held-out tasks are tasks the tree never grows on: no proposer sees them, and
only this check runs them, once the tree has stopped growing.  The seed and the top K
nodes each episode every held-out task ``held_out_episodes`` times, and the result is
the node with the largest weighted gain over the seed on the training and the
held-out tasks.

- :func:`load_held_out_tasks`: read the held-out tasks, refusing any that repeat a training task.
- :func:`held_out_entrants`: the seed and the top K nodes.
- :func:`held_out_requests`: the episodes of the check, as one batch.
- :func:`tally_held_out`: the episodes back, as per-node, per-task counts.
- :func:`paired_gain`: a node's mean per-task gain over the seed, and on how many tasks.
- :func:`pick_held_out_result`: the pick, as the ``held_out_check`` record of the run state.

The engine (``BranchTreeEngine._held_out_check``) only runs the episodes in between.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.episodes import EpisodeOutcome, EpisodeRequest
from library.algorithms.wallace.operators._shared.wallace.ingredient.helper import load_cases
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import (
    TaskIndex,
    mean_pass_rate,
    task_episodes_of,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import HarnessTree, _Node

#: ``node_ref`` and usage node of every held-out episode.
HELD_OUT_NODE_REF = "held-out"


def load_held_out_tasks(dataset_files: Sequence[str], training_task_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    """The held-out tasks by id; empty without files.  A held-out id that repeats a training task is refused."""
    tasks = load_cases([str(Path(path).expanduser().resolve()) for path in dataset_files])
    by_id = {str(task["case_id"]): task for task in tasks}
    shared = sorted(set(by_id) & set(training_task_ids))
    if shared:
        raise ValueError(f"held-out tasks must not repeat a training task: {', '.join(shared[:5])}")
    return by_id


def held_out_entrants(tree: HarnessTree, top_k: int) -> tuple[_Node, list[_Node]]:
    """The seed, and the ``top_k`` live nodes with the largest pass sets (ties by id, so a restored tree sends
    the same nodes).  The tree must have a seed."""
    seed = tree.seed
    if seed is None:
        raise ValueError("the held-out check needs a seed")
    contenders = sorted(
        (node for node in tree.live_nodes if node is not seed),
        key=lambda node: (-TaskIndex.count(node.pass_mask), node.node_id),
    )[:top_k]
    return seed, contenders


def held_out_requests(
    entrants: Sequence[_Node], task_ids: Sequence[str], *, task_episodes: int, output_dir: Path
) -> list[EpisodeRequest]:
    """Every entrant on every held-out task ``task_episodes`` times, under ``output_dir/held_out/<node>/<task>``."""
    return [
        EpisodeRequest(
            harness_refs_path=node.harness_refs_path,
            task_id=task_id,
            run_index=run_index,
            output_dir=str(output_dir / "held_out" / node.node_id / task_id),
            node_ref=HELD_OUT_NODE_REF,
            purpose="held_out",
        )
        for node in entrants
        for task_id in task_ids
        for run_index in range(1, task_episodes + 1)
    ]


def tally_held_out(entrants: Sequence[_Node], outcomes: Iterable[EpisodeOutcome]) -> dict[str, dict[str, TaskEpisodes]]:
    """Each entrant's held-out episodes pooled per task; an entrant with none back has an empty tally."""
    tallies: dict[str, dict[str, TaskEpisodes]] = {node.node_id: {} for node in entrants}
    by_harness = {node.harness_refs_path: node.node_id for node in entrants}
    for outcome in outcomes:
        node_id = by_harness.get(outcome.harness_refs_path)
        if node_id is None:
            continue
        current = tallies[node_id].get(outcome.task_id, TaskEpisodes(task_id=outcome.task_id))
        tallies[node_id][outcome.task_id] = current.pooled_with(task_episodes_of(outcome))
    return tallies


def paired_gain(seed: Mapping[str, TaskEpisodes], node: Mapping[str, TaskEpisodes]) -> tuple[float, int]:
    """Mean of (node's pass rate - seed's) over the tasks both measured, and how many tasks that is.

    Paired by task, so a task one of them never measured (every episode errored)
    is no evidence either way, rather than a failure.  ``(0.0, 0)`` when no
    task is measured by both.
    """
    shared = [
        task_id for task_id, tally in node.items() if tally.episodes and task_id in seed and seed[task_id].episodes
    ]
    if not shared:
        return 0.0, 0
    total = sum(_rate(node[task_id]) - _rate(seed[task_id]) for task_id in shared)
    return total / len(shared), len(shared)


def _rate(tally: TaskEpisodes) -> float:
    return tally.passes / tally.episodes


def pick_held_out_result(
    seed: _Node,
    contenders: Sequence[_Node],
    tallies: Mapping[str, Mapping[str, TaskEpisodes]],
    *,
    held_out_task_ids: Sequence[str],
    task_episodes: int,
    episodes: int,
    training_weight: float,
) -> dict[str, Any]:
    """Pick the result: the entrant with the largest weighted gain over the seed.

    For each node, its gain over the seed on each set (:func:`paired_gain`):

    * ``Δtrain`` on the training tasks, from its own frozen counts.  These are
      what put the node in the top K, so they run high: the luckiest nodes are
      the ones picked.
    * ``Δheld`` on the held-out tasks, which no proposer saw and which played
      no part in growing the tree.  Unbiased, but measured on fewer tasks.

    Weighted by how many tasks each was measured on, the training side
    discounted by β (``training_weight``)::

        gain = (β · n_train · Δtrain + n_held · Δheld) / (β · n_train + n_held)

    There is no gate: a node that does worse than the seed on held-out tasks is
    pulled down in proportion to how much worse, and a node with no measured
    held-out task is judged on its training gain alone.  The seed's gain is 0,
    so it stays the result unless some node gains overall.  Ties go to the
    larger ``Δheld``, then to the seed, then by id.  Without held-out tasks the
    gain is ``Δtrain`` (status ``no_held_out_tasks``); with β = 0 too, the seed.

    Returns the ``held_out_check`` record of the run state.  Its
    ``result_score`` is the result's held-out pass rate, or its training pass
    rate when it measured no held-out task; ``result_gain`` is its gain.
    """
    entrants = [seed, *contenders]
    training = {node.node_id: mean_pass_rate(node.counts) for node in entrants}
    held_out = {
        node.node_id: mean_pass_rate(tallies.get(node.node_id, {}))
        for node in entrants
        if any(item.episodes for item in tallies.get(node.node_id, {}).values())
    }
    training_gains: dict[str, float] = {}
    held_out_gains: dict[str, float] = {}
    gains: dict[str, float] = {}
    for node in entrants:
        delta_train, n_train = paired_gain(seed.counts, node.counts)
        delta_held, n_held = paired_gain(tallies.get(seed.node_id, {}), tallies.get(node.node_id, {}))
        weight = training_weight * n_train + n_held
        training_gains[node.node_id] = delta_train
        held_out_gains[node.node_id] = delta_held
        weighted = training_weight * n_train * delta_train + n_held * delta_held
        gains[node.node_id] = weighted / weight if weight else 0.0
    gains[seed.node_id] = 0.0  # exactly, whatever the rounding
    # The seed first and a strict ">" keep it on a tie; among equal contenders the first in id order stays.
    result = seed
    for node in sorted(contenders, key=lambda node: node.node_id):
        key = (gains[node.node_id], held_out_gains[node.node_id])
        if key > (gains[result.node_id], held_out_gains[result.node_id]):
            result = node
    return {
        "status": "completed" if held_out_task_ids else "no_held_out_tasks",
        "episodes_per_task": task_episodes if held_out_task_ids else 0,
        "held_out_task_ids": list(held_out_task_ids),
        "training_weight": training_weight,
        # Outside the run ledger and the episode budget, so counted here.
        "episodes": episodes,
        "entrant_node_ids": [node.node_id for node in entrants],
        "training_scores": training,
        "held_out_scores": held_out,
        "training_gains": training_gains,
        "held_out_gains": held_out_gains,
        "gains": gains,
        "held_out_episodes": {
            node_id: {task_id: item.to_state() for task_id, item in sorted(tally.items())}
            for node_id, tally in tallies.items()
        },
        "result_node_id": result.node_id,
        "result_gain": gains[result.node_id],
        "result_score": held_out.get(result.node_id, training[result.node_id]),
    }
