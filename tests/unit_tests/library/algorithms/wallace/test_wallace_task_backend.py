# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace engine: choosing how an episode runs a task (``task_backend``)."""

import pytest
from openjiuwen.rsi.harness_rsi.config import AutoCoordinatingHarnessConfig, EvaluatorConfig
from openjiuwen.rsi.harness_rsi.schema import DatasetArtifact

from library.algorithms.wallace.operators._shared.wallace.ingredient import process_pool
from library.algorithms.wallace.operators._shared.wallace.tree_engine import (
    BranchingConfig,
    BranchTreeEngine,
    InProcessEpisodeRunner,
    ProcessPoolEpisodeRunner,
)


def _engine(**kwargs):
    return BranchTreeEngine(
        AutoCoordinatingHarnessConfig.from_dict({"evaluator": {"backend": "single_harness"}}),
        evaluator=object(),
        **kwargs,
    )


def _runner(engine):
    return engine.task_backend.build(
        dataset=DatasetArtifact(dataset_id="unit", dataset_dir="", dataset_files=[]),
        tasks_by_id={},
        rsi_task_id="unit",
    )


@pytest.mark.parametrize(
    ("episode_runner", "expected"),
    [("in_process", InProcessEpisodeRunner), ("process_pool", ProcessPoolEpisodeRunner)],
)
def test_iterative_backend_is_the_default_and_runs_tasks_like_single_harness(episode_runner, expected):
    engine = _engine(branching=BranchingConfig(episode_runner=episode_runner))
    runner = _runner(engine)
    assert engine.task_backend.task_backend == "iterative"
    assert isinstance(runner, expected)
    if isinstance(runner, ProcessPoolEpisodeRunner):
        assert runner.episode_body == "harness"
    else:
        # The same evaluator object the engine was given: agent-core's TeamEvaluator in a real run.
        assert runner.evaluator is engine.evaluator


def test_reef_backend_is_refused_when_the_engine_is_built():
    """Not at the first episode, where the pool would record it as an inconclusive run."""
    with pytest.raises(NotImplementedError, match="task_backend='iterative'"):
        _engine(task_backend="reef")


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="task_backend"):
        _engine(task_backend="harbor")


def test_the_engine_evaluator_saves_every_step_of_each_run():
    """The proposers read the agent's replies and tool calls, so the engine's own evaluator records them."""
    engine = BranchTreeEngine(
        AutoCoordinatingHarnessConfig.from_dict({"evaluator": {"backend": "single_harness"}}),
    )
    assert engine.evaluator.record_agent_steps is True
    assert engine.evaluator.case_runner.backend.record_agent_steps is True


def test_pool_workers_ignore_sigint_and_keep_the_default_sigterm(monkeypatch):
    monkeypatch.setattr(process_pool, "_WORKER_STATE", {})
    monkeypatch.setattr(process_pool.asyncio, "new_event_loop", lambda: None)
    monkeypatch.setattr(process_pool.asyncio, "set_event_loop", lambda loop: None)
    handlers = {}
    monkeypatch.setattr(process_pool.signal, "signal", lambda signum, handler: handlers.__setitem__(signum, handler))

    process_pool._init_episode_worker(
        process_pool.EpisodeWorkerConfig(
            evaluator_config=EvaluatorConfig(),
            dataset=DatasetArtifact(dataset_id="unit", dataset_dir="", dataset_files=[]),
            tasks_by_id={},
        )
    )

    assert handlers == {process_pool.signal.SIGINT: process_pool.signal.SIG_IGN}


def test_pool_workers_save_every_step_of_each_run(monkeypatch):
    monkeypatch.setattr(process_pool, "_WORKER_STATE", {})
    # The initializer ignores SIGINT for its process; this process must keep Ctrl-C.
    monkeypatch.setattr(process_pool.signal, "signal", lambda signum, handler: None)
    # The initializer also makes the worker's event loop; keep this process's loop untouched.
    monkeypatch.setattr(process_pool.asyncio, "new_event_loop", lambda: None)
    monkeypatch.setattr(process_pool.asyncio, "set_event_loop", lambda loop: None)
    process_pool._init_episode_worker(
        process_pool.EpisodeWorkerConfig(
            evaluator_config=EvaluatorConfig(),
            dataset=DatasetArtifact(dataset_id="unit", dataset_dir="", dataset_files=[]),
            tasks_by_id={},
        )
    )
    assert process_pool._WORKER_STATE["evaluator"].record_agent_steps is True


@pytest.mark.parametrize("raised", [SystemExit(3), KeyboardInterrupt(), RuntimeError("stamp failed")])
def test_an_in_process_episode_that_raises_anything_is_one_inconclusive_episode(tmp_path, monkeypatch, raised):
    """The candidate's code calling ``exit()``, or a failure outside the evaluator call, ends one episode only."""
    import asyncio

    from library.algorithms.wallace.operators._shared.wallace.ingredient import episodes
    from library.algorithms.wallace.operators._shared.wallace.ingredient.episodes import EpisodeRequest

    monkeypatch.setattr(episodes, "evaluation_context", lambda **_kwargs: {})

    class Evaluator:
        async def evaluate_batch(self, *, cases, **_kwargs):
            if cases[0]["case_id"] == "bad":
                if isinstance(raised, RuntimeError):
                    monkeypatch.setattr(episodes, "stamp_evaluation", lambda *_args: (_ for _ in ()).throw(raised))
                    return str(tmp_path / "eval_ref.yaml")
                raise raised
            return "unused"

    runner = InProcessEpisodeRunner(
        evaluator=Evaluator(),
        dataset=DatasetArtifact(dataset_id="unit", dataset_dir="", dataset_files=[]),
        tasks_by_id={"bad": {"case_id": "bad"}},
        evaluator_config=EvaluatorConfig(),
        concurrency=2,
    )
    requests = [
        EpisodeRequest("/h/c", "bad", 1, str(tmp_path / "bad")),
        EpisodeRequest("/h/c", "not-in-dataset", 1, str(tmp_path / "missing")),
    ]
    bad, missing = asyncio.run(runner.run(requests))

    if isinstance(raised, RuntimeError):
        # A failure outside the candidate's code: nothing was measured.
        assert (bad.status, bad.inconclusive, bad.passed) == ("error", True, False)
        assert "stamp failed" in bad.error
    else:
        # The candidate's code exited: a failed run, counted against it.
        assert (bad.status, bad.inconclusive, bad.passed) == ("failed", False, False)
        assert type(raised).__name__ in bad.error
    assert (missing.status, missing.inconclusive) == ("error", True)
