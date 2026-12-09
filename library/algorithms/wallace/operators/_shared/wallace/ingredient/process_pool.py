# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Process-pool runner.  One OS process per core; the worker owns an asyncio loop of its own.

The parent never shares an evaluator, a Runner or a plugin registry with a
worker, which is what makes a sandboxed episode safe to run many at a time.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import signal
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from openjiuwen.core.common.logging import logger
from openjiuwen.rsi.harness_rsi.evaluator import TeamEvaluator
from openjiuwen.rsi.harness_rsi.schema import DatasetArtifact
from openjiuwen.rsi.usage import ModelUsageObserver, bind_model_usage, record_model_usage, set_usage_node

from library.algorithms.wallace.operators._shared.wallace.ingredient.episodes import (
    EpisodeOutcome,
    EpisodeRequest,
    InProcessEpisodeRunner,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.helper import _safe_candidate_error

_WORKER_STATE: dict[str, Any] = {}

#: How long ``close`` waits for the workers it has just terminated before killing them.
_WORKER_STOP_WAIT_S = 5.0


@dataclass(frozen=True, slots=True)
class EpisodeWorkerConfig:
    """Everything a worker process needs to rebuild its own evaluator.

    Frozen, flat and picklable: no evaluator, no Runner, no open file handles.
    Spawned workers import this module fresh, so nothing is inherited.
    """

    evaluator_config: Any
    dataset: DatasetArtifact
    tasks_by_id: dict[str, dict[str, Any]]
    rsi_task_id: str = ""


def _init_episode_worker(config: EpisodeWorkerConfig) -> None:
    """Process initializer: build the per-process evaluator and event loop once.

    One loop for the life of the worker, not ``asyncio.run`` per episode:
    agent-core's ``Runner`` is process-global and binds resources to the loop
    that first started it, so a fresh loop per episode would leave the second
    episode in a process talking to a closed loop.
    """
    # A Ctrl-C reaches the whole process group.  The parent stops the workers (``close``), and without this
    # the worker pool reports a KeyboardInterrupt as one failed episode and starts the next waiting one.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _WORKER_STATE["config"] = config
    # Same as the in-process runner: every step of a run is saved for the proposers.
    _WORKER_STATE["evaluator"] = TeamEvaluator(config.evaluator_config, record_agent_steps=True)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    _WORKER_STATE["loop"] = loop


def _run_episode_in_worker(request: EpisodeRequest) -> EpisodeOutcome:
    """Worker entry point: one episode, its own event loop, its own usage ledger.

    The usage ledger is written to the episode directory rather than reported
    live, because the parent's :class:`ModelUsageObserver` is bound to
    ContextVars that do not cross a process boundary.  The parent replays the
    file through ``record_model_usage``, which is idempotent on ``call_id``.
    """
    config: EpisodeWorkerConfig = _WORKER_STATE["config"]
    evaluator = _WORKER_STATE["evaluator"]
    output_dir = Path(request.output_dir).expanduser().resolve() / f"r{request.run_index:03d}"

    async def body() -> EpisodeOutcome:
        state: dict[str, Any] = {"task_id": config.rsi_task_id}  # the shared usage ledger's key for the run's id
        async with ModelUsageObserver(None).observe() as observer:
            try:
                await bind_model_usage(state, output_dir)
                set_usage_node(request.node_ref)
                runner = InProcessEpisodeRunner(
                    evaluator=evaluator,
                    dataset=config.dataset,
                    tasks_by_id=config.tasks_by_id,
                    evaluator_config=config.evaluator_config,
                    concurrency=1,
                )
                outcome = (await runner.run([request]))[0]
            finally:
                await observer.finish_pending()
        return replace(outcome, model_calls_path=str(state.get("model_calls_path", "") or ""))

    return _WORKER_STATE["loop"].run_until_complete(body())


def _run_sandbox_episode_in_worker(request: EpisodeRequest) -> EpisodeOutcome:
    """Reef-style sandboxed episode: build an image, run the agent, run the verifier.

    This is the one body left to write.  The contract it must satisfy:

    * Build or pull the task's image, start one container per episode, run the
      agent inside it, then run the task's verifier and read its exit status.
    * Return ``passed`` only on a verifier pass; return ``inconclusive=True``
      for anything that was not a measurement (image build failure, container
      start failure, host timeout), never ``passed=False``, or the gap rule will
      read a broken sandbox as a regression.
    * Write a usage ledger to ``output_dir`` and report its path, so the parent
      can replay it.
    * Clean up the container on every path, including cancellation.

    Reef's own version of this is ``reef/core/tasks/harbor.py`` (the task
    directory and its ``task.toml``) driven by
    ``reef/harness/client/tasks.py::TaskPlay.play_async``.  Note that Reef runs
    these with an asyncio semaphore rather than processes, because its host-side
    Python only waits on the container; if that turns out to be true here too,
    ``InProcessEpisodeRunner`` is the cheaper path and this pool is unnecessary.
    """
    raise NotImplementedError(
        "sandboxed episode body is not written yet; see the docstring for the contract "
        "and use task_backend='iterative' until it is"
    )


class ProcessPoolEpisodeRunner:
    """Spread episodes across OS processes, one episode per worker at a time.

    Chosen over hand-rolled ``multiprocessing`` queues because an episode is
    already a self-contained unit of work: ``ProcessPoolExecutor`` gives the
    same per-core parallelism, pickles the frozen request and outcome
    dataclasses without a protocol of its own, and surfaces a dead worker as an
    exception on every pending future of the pool, and ends its other workers,
    instead of a hung queue.

    The executor is created lazily and with the ``spawn`` context: a forked
    child would inherit the parent's ``Runner`` callbacks and plugin registry,
    which is exactly the global state the worker must not share.
    """

    def __init__(
        self,
        *,
        worker_config: EpisodeWorkerConfig,
        workers: int,
        episode_body: str = "harness",
    ) -> None:
        self.worker_config = worker_config
        self.workers = max(1, workers)
        self.episode_body = episode_body
        self._executor: ProcessPoolExecutor | None = None

    def _ensure_executor(self) -> ProcessPoolExecutor:
        if getattr(self._executor, "_broken", False):
            self._executor = None  # it died while idle: no episode should be spent finding that out
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_episode_worker,
                initargs=(self.worker_config,),
            )
        return self._executor

    @property
    def _body(self) -> Any:
        return _run_sandbox_episode_in_worker if self.episode_body == "sandbox" else _run_episode_in_worker

    async def run(self, requests: Sequence[EpisodeRequest]) -> list[EpisodeOutcome]:
        if not requests:
            return []
        loop = asyncio.get_running_loop()
        executor = self._ensure_executor()

        def submit(request: EpisodeRequest) -> asyncio.Future[EpisodeOutcome]:
            try:
                return loop.run_in_executor(executor, self._body, request)
            except BrokenProcessPool as exc:  # the pool died before this episode reached it
                failed: asyncio.Future[EpisodeOutcome] = loop.create_future()
                failed.set_exception(exc)
                return failed

        futures = [submit(request) for request in requests]

        async def finished(future: asyncio.Future[EpisodeOutcome]) -> EpisodeOutcome:
            """One episode's outcome, its usage replayed when it ends: a stop keeps every finished episode's calls."""
            try:
                outcome = await future
            except (SystemExit, KeyboardInterrupt) as exc:
                # Raised by the episode's own code in the worker (a candidate tool calling ``exit()``) and sent
                # back here.  Left as it is, asyncio re-raises it out of the event loop and ends the whole run.
                raise _CandidateExit(f"the episode raised {type(exc).__name__}: {exc}") from None
            try:
                await _replay_worker_usage([outcome])
            except Exception as exc:  # noqa: BLE001 - usage is bookkeeping; it must not void a measurement
                logger.warning("usage of %s r%03d not replayed: %s", outcome.task_id, outcome.run_index, exc)
            return outcome

        try:
            results = await asyncio.gather(*(finished(future) for future in futures), return_exceptions=True)
        except asyncio.CancelledError:
            for future in futures:
                future.cancel()  # a wrapper cancelled before its first step never reached its future
            raise
        if self._executor is executor and any(isinstance(result, BrokenProcessPool) for result in results):
            self._executor = None  # a pool never recovers from a dead worker: the next batch starts a new one
        outcomes: list[EpisodeOutcome] = []
        for request, result in zip(requests, results, strict=True):
            if isinstance(result, BaseException):
                # An episode that raised, or every episode of a pool whose worker
                # died.  Inconclusive, not failed: nothing was measured.  But an episode
                # the candidate's own code exited is a failed episode of the candidate.
                candidate_fault = isinstance(result, _CandidateExit)
                if candidate_fault:
                    status = "failed"
                else:
                    status = "lost" if isinstance(result, BrokenProcessPool) else "error"
                outcomes.append(
                    EpisodeOutcome(
                        harness_refs_path=request.harness_refs_path,
                        task_id=request.task_id,
                        run_index=request.run_index,
                        status=status,
                        passed=False,
                        inconclusive=not candidate_fault,
                        error=_safe_candidate_error(
                            result if isinstance(result, Exception) else RuntimeError(str(result))
                        )["message"],
                        node_ref=request.node_ref,
                    )
                )
                continue
            outcomes.append(result)
        return outcomes

    async def close(self) -> None:
        executor, self._executor = self._executor, None
        if executor is None:
            return
        # Read before shutdown, which clears it.
        workers = list((getattr(executor, "_processes", None) or {}).values())
        # Nothing new starts and nothing running is waited for: a running episode can take hours.
        executor.shutdown(wait=False, cancel_futures=True)
        for worker in workers:
            worker.terminate()
        # Waiting for workers blocks; keep it off the coordinator's loop.
        await asyncio.to_thread(_join_workers, workers=workers, timeout_s=_WORKER_STOP_WAIT_S)


class _CandidateExit(RuntimeError):
    """An episode's own code raised SystemExit or KeyboardInterrupt in the worker: the candidate failed the run."""


def _join_workers(*, workers: Sequence[Any], timeout_s: float) -> None:
    """Wait up to ``timeout_s`` for workers that were just terminated, and kill any still running."""
    deadline = time.monotonic() + timeout_s
    for worker in workers:
        worker.join(max(0.0, deadline - time.monotonic()))
    for worker in workers:
        if worker.is_alive():
            worker.kill()
            worker.join()


async def _replay_worker_usage(outcomes: Iterable[EpisodeOutcome]) -> None:
    """Fold each worker's call ledger into the parent run's usage totals.

    ``record_model_usage`` deduplicates on ``call_id``, so replaying the same
    ledger twice (a resume, a retried episode) is a no-op.
    """
    for outcome in outcomes:
        if not outcome.model_calls_path:
            continue
        path = Path(outcome.model_calls_path)
        if not path.is_file():
            continue
        set_usage_node(outcome.node_ref or "h0")
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                call = record["model_call"]
            except (ValueError, KeyError, TypeError):
                continue
            await record_model_usage(
                model=str(call.get("model", "") or "unknown"),
                call_id=str(record.get("call_id", "") or ""),
                usage=call.get("tokens"),
                status=str(call.get("status", "succeeded") or "succeeded"),
                duration_ms=call.get("duration_ms"),
                stage_ref=str(record.get("stage_ref", "") or "") or None,
            )
