# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The evidence view: one node's per-episode evaluations merged into one all-task eval_ref.

The analyzer and the optimizer read this view.
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

# Copied from ``single_harness/iterative.py``; they must stay identical between the engines.
from library.algorithms.wallace.operators._shared.wallace.ingredient.helper import (
    _eval_ref_complete,
    _passing_case_ids,
    _read_yaml,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.source_evidence import (
    evaluation_context,
    materialize_source,
)


async def materialize_evidence(
    *,
    harness_refs_path: str,
    episode_eval_ref_paths: Sequence[str],
    tasks_by_id: dict[str, dict[str, Any]],
    evaluator_config: Any,
    output_dir: Path,
) -> str:
    """Merge one node's per-episode evaluations into one all-task eval_ref.

    The engine passes the node's own episodes, also for a task whose count triage
    kept (``Draw.evidence_eval_ref_paths``).

    Stage 1 evaluates one (task, run) per eval_ref, but the analyzer and the
    optimizer expect agent-core's shape: one
    eval_ref covering many tasks.  This picks one episode per task -- a failing run
    when there is one, because failures are what the analyzer diagnoses -- and
    builds that view with ``materialize_source`` (copied from single-harness), so the
    files it produces are exactly what those components already read.

    Built once per directory and reused; returns ``""`` when the harness has no
    file-backed episodes (a scripted runner, for instance).
    """
    existing = output_dir / "eval_ref.yaml"
    if _eval_ref_complete(existing):
        return str(existing)
    picks: dict[str, tuple[str, dict[str, Any]]] = {}
    for path in sorted(set(episode_eval_ref_paths)):
        passing = _passing_case_ids(path)
        for record in _read_yaml(path).get("cases", []):
            if not isinstance(record, dict):
                continue
            task_id = str(record.get("case_id", "") or "")
            if task_id not in tasks_by_id or not str(record.get("result_path", "") or ""):
                continue
            failed = task_id not in passing
            current = picks.get(task_id)
            # Keep the first failing run; fall back to the first episode of any kind.
            if current is None or (failed and current[1].get("_wallace_passed", True)):
                picks[task_id] = (path, {**record, "_wallace_passed": not failed})
    if not picks:
        return ""
    selected = {
        task_id: (path, {key: value for key, value in record.items() if key != "_wallace_passed"})
        for task_id, (path, record) in picks.items()
    }
    tasks = [tasks_by_id[task_id] for task_id in sorted(selected)]
    context = evaluation_context(
        harness_refs_path=harness_refs_path,
        evaluator_config={"config": evaluator_config},
        cases=tasks,
    )
    return await materialize_source(
        cases=tasks,
        selected=selected,
        output_dir=output_dir,
        harness_refs_path=harness_refs_path,
        context=context,
        reused_case_ids=set(selected),
    )


def eval_refs_of_tasks(episode_eval_ref_paths: Sequence[str], task_ids: Collection[str]) -> tuple[str, ...]:
    """The per-episode evaluations among ``episode_eval_ref_paths`` that ran one of ``task_ids``."""
    if not task_ids:
        return ()
    return tuple(
        path
        for path in episode_eval_ref_paths
        if any(
            isinstance(record, dict) and str(record.get("case_id", "") or "") in task_ids
            for record in _read_yaml(path).get("cases", [])
        )
    )


class _EvidenceBuilder:
    """Builds each harness's evidence view once, even when two draws ask at once.

    WRS draws with replacement, so two open draws can start from the
    same derived-from node; without the per-key lock both would copy into one directory.
    """

    def __init__(self, *, tasks_by_id: dict[str, dict[str, Any]], evaluator_config: Any, root: Path) -> None:
        self.tasks_by_id = tasks_by_id
        self.evaluator_config = evaluator_config
        self.root = root
        self._locks: dict[str, asyncio.Lock] = {}

    async def for_harness(
        self,
        *,
        key: str,
        harness_refs_path: str,
        episode_eval_ref_paths: Sequence[str],
    ) -> str:
        if not harness_refs_path or not episode_eval_ref_paths:
            return ""
        async with self._locks.setdefault(key, asyncio.Lock()):
            return await materialize_evidence(
                harness_refs_path=harness_refs_path,
                episode_eval_ref_paths=episode_eval_ref_paths,
                tasks_by_id=self.tasks_by_id,
                evaluator_config=self.evaluator_config,
                output_dir=self.root / key,
            )
