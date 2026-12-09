# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The evaluation seam: one episode of one harness on one task.

``EpisodeRequest`` and ``EpisodeOutcome`` cross the seam; ``EpisodeRunner`` is
the seam.  Two runners live here: a scripted one for tests, and an in-process
one over agent-core's ``TeamEvaluator``.  The process-pool runner is in
``process_pool``.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from openjiuwen.rsi.harness_rsi.schema import DatasetArtifact
from openjiuwen.rsi.usage import model_usage_stage, set_usage_node

from library.algorithms.wallace.operators._shared.wallace.ingredient.busy import busy

# Evaluation-result readers copied from ``single_harness/iterative.py``.  The
# pass/fail semantics they encode (LLM-judge thresholds, infrastructure skips,
# errored tasks) MUST stay identical between the two engines or Wallace's pass
# counts are not comparable with single-harness results.
from library.algorithms.wallace.operators._shared.wallace.ingredient.helper import (
    _error_case_ids,
    _eval_case_scores,
    _eval_ref_complete,
    _failed_machine_evidence,
    _passing_case_ids,
    _read_yaml,
    _safe_candidate_error,
    _skipped_case_ids,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.source_evidence import (
    evaluation_context,
    stamp_evaluation,
)


@dataclass(frozen=True, slots=True)
class EpisodeRequest:
    """One episode of one harness on one task.

    Deliberately flat and free of live objects so it can be pickled to a worker
    process.  ``run_index`` only has to be unique per (harness, task) so that
    two runs never collide on an output directory.
    """

    harness_refs_path: str
    task_id: str
    run_index: int
    output_dir: str
    node_ref: str = "h0"
    purpose: str = "measurement"


@dataclass(frozen=True, slots=True)
class EpisodeOutcome:
    """The result of one episode, as the parent process needs to see it.

    ``inconclusive`` separates "the harness failed the task" from "we did not
    get a measurement": an infrastructure skip or an errored task must not be
    pooled as a failure, or the gap rule would read a broken sandbox as a
    regression.  ``model_calls_path`` is the worker's own usage ledger, replayed
    into the parent's observer so token accounting survives the process
    boundary.
    """

    harness_refs_path: str
    task_id: str
    run_index: int
    status: str
    passed: bool
    inconclusive: bool
    score: float | None = None
    eval_ref_path: str = ""
    model_calls_path: str = ""
    duration_ms: int = 0
    error: str = ""
    #: Carried back from the request so the parent can attribute a worker's
    #: replayed model calls to the node that spent them.
    node_ref: str = "h0"


class EpisodeRunner(Protocol):
    """How stage 1 buys measurements.  The only seam the sandbox swap touches."""

    async def run(self, requests: Sequence[EpisodeRequest]) -> list[EpisodeOutcome]:
        """Run every request, in any order, and return one outcome each."""
        ...

    async def close(self) -> None:
        """Release workers.  Safe to call more than once."""
        ...


class ScriptedEpisodeRunner:
    """A deterministic runner for tests: pass rates from a table, no model.

    Keyed by ``(harness_refs_path, task_id)`` to a pass probability, drawn from
    a seeded generator.  This is what makes the tree, the climb, WRS and the gap
    rule testable without a GPU.
    """

    def __init__(
        self,
        pass_rates: dict[tuple[str, str], float],
        *,
        default_rate: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.pass_rates = dict(pass_rates)
        self.default_rate = default_rate
        self._rng = random.Random(seed)

    async def run(self, requests: Sequence[EpisodeRequest]) -> list[EpisodeOutcome]:
        outcomes = []
        for request in requests:
            rate = self.pass_rates.get((request.harness_refs_path, request.task_id), self.default_rate)
            passed = self._rng.random() < rate
            outcomes.append(
                EpisodeOutcome(
                    harness_refs_path=request.harness_refs_path,
                    task_id=request.task_id,
                    run_index=request.run_index,
                    status="passed" if passed else "failed",
                    passed=passed,
                    inconclusive=False,
                    score=1.0 if passed else 0.0,
                    node_ref=request.node_ref,
                )
            )
        return outcomes

    async def close(self) -> None:
        return None


class InProcessEpisodeRunner:
    """Asyncio fan-out over one :class:`TeamEvaluator`, one episode per task.

    Useful for a small run or a machine without spare cores, and it is the
    reference implementation the process-pool worker body has to match.  It
    reuses ``_evaluate``-style resume semantics: an episode whose ``eval_ref``
    is already complete and whose evaluation context still matches is not
    re-run.
    """

    def __init__(
        self,
        *,
        evaluator: Any,
        dataset: DatasetArtifact,
        tasks_by_id: dict[str, dict[str, Any]],
        evaluator_config: Any,
        concurrency: int,
    ) -> None:
        self.evaluator = evaluator
        self.dataset = dataset
        self.tasks_by_id = tasks_by_id
        self.evaluator_config = evaluator_config
        self._slots = asyncio.Semaphore(max(1, concurrency))

    async def run(self, requests: Sequence[EpisodeRequest]) -> list[EpisodeOutcome]:
        async def one(request: EpisodeRequest) -> EpisodeOutcome:
            async with self._slots:
                started = time.monotonic()
                try:
                    with busy("episode"):
                        return await self._run_one(request)
                # Any failure ends one episode only, as in the process pool.  One raised here would end the
                # seed or the held-out check, and leave this batch's other episodes running.  This runner
                # shares the coordinator's process, so code that kills the process still ends the run: use
                # ``episode_runner: process_pool`` for candidates that may.
                except (SystemExit, KeyboardInterrupt) as exc:
                    # The candidate's own code exited (``exit()`` in a tool): its failure, not the sandbox's.
                    return _error_outcome(request, exc, started, candidate_fault=True)
                except Exception as exc:  # noqa: BLE001 - an unreadable earlier eval_ref, a failed stamp
                    return _error_outcome(request, exc, started)

        return list(await asyncio.gather(*(one(request) for request in requests)))

    @model_usage_stage("evaluate")
    async def _run_one(self, request: EpisodeRequest) -> EpisodeOutcome:
        task = self.tasks_by_id.get(request.task_id)
        if task is None:
            raise KeyError(f"episode requests a task outside the frozen dataset: {request.task_id}")
        output_dir = Path(request.output_dir).expanduser().resolve() / f"r{request.run_index:03d}"
        started = time.monotonic()
        set_usage_node(request.node_ref)
        context = evaluation_context(
            harness_refs_path=request.harness_refs_path,
            evaluator_config={"config": self.evaluator_config},
            cases=[task],
        )
        existing = output_dir / "eval_ref.yaml"
        if _eval_ref_complete(existing) and _read_yaml(existing).get("evaluation_context") == context:
            return _outcome_from_eval_ref(request, str(existing), duration_ms=0)
        try:
            eval_ref = await self.evaluator.evaluate_batch(
                cases=[dict(task)],
                team_skill_ref_path="",
                harness_refs_path=request.harness_refs_path,
                output_dir=str(output_dir),
                dataset=self.dataset,
            )
        except Exception as exc:  # noqa: BLE001 - one dead episode is not a dead batch
            return _error_outcome(request, exc, started)
        stamp_evaluation(eval_ref, context)
        return _outcome_from_eval_ref(request, eval_ref, duration_ms=max(0, round((time.monotonic() - started) * 1000)))

    async def close(self) -> None:
        return None


def _error_outcome(
    request: EpisodeRequest, exc: BaseException, started: float, *, candidate_fault: bool = False
) -> EpisodeOutcome:
    """An episode that raised: inconclusive, since nothing was measured; a failed episode when the candidate's own
    code ended it (``candidate_fault``), so it counts against the candidate instead of being run again."""
    return EpisodeOutcome(
        harness_refs_path=request.harness_refs_path,
        task_id=request.task_id,
        run_index=request.run_index,
        status="failed" if candidate_fault else "error",
        passed=False,
        inconclusive=not candidate_fault,
        duration_ms=max(0, round((time.monotonic() - started) * 1000)),
        error=_safe_candidate_error(exc if isinstance(exc, Exception) else RuntimeError(repr(exc)))["message"],
        node_ref=request.node_ref,
    )


def _outcome_from_eval_ref(request: EpisodeRequest, eval_ref: str, *, duration_ms: int) -> EpisodeOutcome:
    """Read one episode's verdict with exactly the single-harness semantics."""
    passing = _passing_case_ids(eval_ref)
    inconclusive = bool(_error_case_ids(eval_ref) or _skipped_case_ids(eval_ref) or _failed_machine_evidence(eval_ref))
    scores = _eval_case_scores(eval_ref)
    return EpisodeOutcome(
        harness_refs_path=request.harness_refs_path,
        task_id=request.task_id,
        run_index=request.run_index,
        status="passed" if request.task_id in passing else "failed",
        passed=request.task_id in passing and not inconclusive,
        inconclusive=inconclusive,
        score=scores.get(request.task_id),
        eval_ref_path=eval_ref,
        duration_ms=duration_ms,
        node_ref=request.node_ref,
    )
