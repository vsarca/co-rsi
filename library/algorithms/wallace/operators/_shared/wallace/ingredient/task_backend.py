# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""How an episode runs a task (``task_backend``), and the episode runner that follows from it."""

from __future__ import annotations

from typing import Any, Literal

from openjiuwen.rsi.harness_rsi.schema import DatasetArtifact

from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.ingredient.episodes import (
    EpisodeRunner,
    InProcessEpisodeRunner,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.process_pool import (
    EpisodeWorkerConfig,
    ProcessPoolEpisodeRunner,
)

#: How one episode runs a task.  ``"iterative"`` is agent-core's own path, the
#: one ``single_harness/iterative.py`` uses: ``TeamEvaluator.evaluate_batch``
#: builds the agent from the harness and picks the arena from the task
#: (SWE-bench docker, Harbor TB2 on the ``tb2-harbor`` branch, or a local
#: workspace).  ``"reef"`` is a Reef-style sandbox per episode, not written yet.
TaskBackend = Literal["iterative", "reef"]


class TaskBackendSelector:
    """Choose the episode runner from the task backend and ``branching.episode_runner``.

    ===========  ================  =====================================================
    backend      episode_runner    runner
    ===========  ================  =====================================================
    iterative    in_process        :class:`InProcessEpisodeRunner`
    iterative    process_pool      :class:`ProcessPoolEpisodeRunner`, harness body
    reef         either            :class:`ProcessPoolEpisodeRunner`, sandbox body
    ===========  ================  =====================================================

    ``"reef"`` is refused here, when the engine is built, rather than at the
    first episode: the pool would record every ``NotImplementedError`` as an
    inconclusive episode and grow a tree from nothing.
    """

    def __init__(
        self,
        task_backend: TaskBackend,
        *,
        branching: BranchingConfig,
        evaluator: Any,
        evaluator_config: Any,
        concurrency: int,
    ) -> None:
        if task_backend not in {"iterative", "reef"}:
            raise ValueError("task_backend must be one of: iterative, reef")
        if task_backend == "reef":
            raise NotImplementedError(
                "the reef task backend needs _run_sandbox_episode_in_worker, which is not written yet; "
                "use task_backend='iterative'"
            )
        self.task_backend = task_backend
        self.branching = branching
        self.evaluator = evaluator
        self.evaluator_config = evaluator_config
        self.concurrency = concurrency

    def build(
        self,
        *,
        dataset: DatasetArtifact,
        tasks_by_id: dict[str, dict[str, Any]],
        rsi_task_id: str,
    ) -> EpisodeRunner:
        if self.task_backend == "iterative" and self.branching.episode_runner == "in_process":
            return InProcessEpisodeRunner(
                evaluator=self.evaluator,
                dataset=dataset,
                tasks_by_id=tasks_by_id,
                evaluator_config=self.evaluator_config,
                concurrency=self.concurrency,
            )
        return ProcessPoolEpisodeRunner(
            worker_config=EpisodeWorkerConfig(
                evaluator_config=self.evaluator_config,
                dataset=dataset,
                tasks_by_id=tasks_by_id,
                rsi_task_id=rsi_task_id,
            ),
            workers=self.branching.worker_count,
            episode_body="sandbox" if self.task_backend == "reef" else "harness",
        )
