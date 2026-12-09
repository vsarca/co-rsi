# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A node's episodes, grouped by task and then by episode: where each episode's folder and ``eval_ref.yaml`` are.

This is the digesters' input. Only each episode's ``eval_ref.yaml`` is read here, to learn which tasks the episode
is of; nothing else in an episode folder is opened, so the judge's hidden tests (``verifier/``) are never read.
The swarm then
cleans one episode of each task from its folder by path (``cleaner.clean_run``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw


@dataclass(frozen=True, slots=True)
class RawEpisode:
    """One episode: its folder and its ``eval_ref.yaml``."""

    #: The episode folder: the folder of its ``eval_ref.yaml``.
    episode_dir: str
    eval_ref_path: str


@dataclass(frozen=True, slots=True)
class RawTask:
    """Every episode one node made of one task."""

    task_id: str
    #: Sorted by ``eval_ref_path``, so ``r001`` comes before ``r002``.
    episodes: tuple[RawEpisode, ...]


@dataclass(frozen=True, slots=True)
class RawEvidence:
    """One node's episodes, by task."""

    node_id: str
    #: Task id -> that task's runs, in task id order.  A task with no run is left out.
    tasks: dict[str, RawTask]


class RawEvidenceReader:
    """Lists the episodes of a draw's node; their ``eval_ref.yaml`` files are read in a worker thread."""

    async def read(self, assignment: Draw, *, task_ids: Collection[str] | None = None) -> RawEvidence:
        """The node's episodes of ``task_ids``, or of every task it ran when ``None``.

        The episodes are ``assignment.evidence_eval_ref_paths``: the node's own episodes that gave
        a result, a kept task's triage episodes included (for a node saved before own episodes were
        recorded, the episodes behind its counts).  An episode that lists several tasks appears under
        each of them.  A missing or unreadable ``eval_ref.yaml`` raises (``OSError``,
        ``yaml.YAMLError``).
        """
        return await asyncio.to_thread(
            _read_raw_evidence, assignment.node_id, assignment.evidence_eval_ref_paths, task_ids
        )


def _read_raw_evidence(node_id: str, eval_ref_paths: Sequence[str], task_ids: Collection[str] | None) -> RawEvidence:
    wanted = None if task_ids is None else set(task_ids)
    episodes_by_task: dict[str, list[RawEpisode]] = {}
    for eval_ref_path in sorted(set(eval_ref_paths)):
        eval_ref = Path(eval_ref_path)
        data = yaml.safe_load(eval_ref.read_text(encoding="utf-8")) or {}
        records = data.get("cases", []) if isinstance(data, dict) else []
        run_task_ids = [
            task_id
            for task_id in dict.fromkeys(
                str(record.get("case_id", "") or "") for record in records if isinstance(record, dict)
            )
            if task_id and (wanted is None or task_id in wanted)
        ]
        if not run_task_ids:
            continue
        run = RawEpisode(episode_dir=str(eval_ref.parent), eval_ref_path=str(eval_ref))
        for task_id in run_task_ids:
            episodes_by_task.setdefault(task_id, []).append(run)
    tasks = {
        task_id: RawTask(task_id=task_id, episodes=tuple(episodes))
        for task_id, episodes in sorted(episodes_by_task.items())
    }
    return RawEvidence(node_id=node_id, tasks=tasks)
