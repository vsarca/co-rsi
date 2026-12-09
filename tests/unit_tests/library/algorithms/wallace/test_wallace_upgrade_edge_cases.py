# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Additional Wallace upgrade scenarios, beyond the initial cases.

Sources: upgrade_proposal_slopfree.md sections 1.1 and 2, the process pool and the held-out check. Ordinary
failures are intentional; no xfail/skip hides missing upgrade behavior.
Pools, models and evidence readers are doubles. No real processes, network
calls or model requests are started. Temporary files only exercise persistence.
"""

import asyncio
import json
import random
from collections import Counter
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from library.algorithms.wallace.operators._shared.wallace.ingredient import process_pool
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.ingredient.episodes import EpisodeOutcome, EpisodeRequest
from library.algorithms.wallace.operators._shared.wallace.ingredient.process_pool import ProcessPoolEpisodeRunner
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import EpisodeLedger
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import HarnessTree
from tests.unit_tests.library.algorithms.wallace._wallace_upgrade_helpers import (
    CountingRunner,
    HeldRunner,
    add_node,
    assignment_for,
    make_engine,
    make_tree,
    produce_candidate,
)


def run_held_out(tree, runner, output_dir, held_out=("h1", "h2"), config=None):
    engine = make_engine(config or tree.config)
    return asyncio.run(
        engine._held_out_check(tree=tree, episode_runner=runner, held_out_task_ids=held_out, output_dir=output_dir)
    )


def reserved_focus(assignment):
    focus = getattr(assignment, "focus_task_ids", None)
    assert focus, "Every issued focus draw must carry a nonempty reservation"
    return tuple(focus)


def pool_request(task_id="a"):
    return EpisodeRequest("/h/candidate", task_id, 1, "/unused/test-output", node_ref="c0001")


def pool_outcome(request, *, passed=True):
    return EpisodeOutcome(
        harness_refs_path=request.harness_refs_path,
        task_id=request.task_id,
        run_index=request.run_index,
        status="passed" if passed else "failed",
        passed=passed,
        inconclusive=False,
        score=float(passed),
        node_ref=request.node_ref,
    )


def fake_pool(monkeypatch):
    runner = ProcessPoolEpisodeRunner(worker_config=object(), workers=2)
    monkeypatch.setattr(runner, "_ensure_executor", lambda: object())
    return runner


# -- Change 4: prompts and reproducible reservations --------------------------


def test_json_round_trip_preserves_the_next_focus_draw_for_the_same_draw_seed():
    tree = make_tree({f"task{i}": 0 for i in range(18)})
    reserved_focus(tree.draw_node(random.Random(13), draw=1))
    restored = HarnessTree(tree.index, tree.config)
    restored.restore(json.loads(json.dumps(tree.to_state())))
    uninterrupted = tree.draw_node(random.Random(29), draw=2)
    resumed = restored.draw_node(random.Random(29), draw=2)
    assert uninterrupted and resumed, "A multi-group parent still has failed tasks no draw had in focus"
    assert uninterrupted.node_id == resumed.node_id
    assert reserved_focus(uninterrupted) == reserved_focus(resumed), "Resume must preserve the next group too"


# -- Change 4: scheduling and inconclusive checks -----------------------------


class BatchRecordingRunner(CountingRunner):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.batches = []

    async def run(self, requests):
        self.batches.append(tuple(requests))
        return await super().run(requests)


def triage_scenario():
    tree = make_tree({"focus": 0, "mixed": 2, "stable": 4})
    runner = BatchRecordingRunner(
        patterns={
            "focus": (True,) * 4,
            "mixed": (False, False, True, False),
            "stable": (True, False, False, False),
        }
    )
    return tree, runner


def test_triage_first_batch_buys_screens_before_deciding_which_tasks_need_topups(tmp_path):
    tree, runner = triage_scenario()
    asyncio.run(produce_candidate(tree, assignment_for(tree, focus=("focus",)), runner, tmp_path))
    initial = Counter(request.task_id for batch in runner.batches for request in batch if batch[0].run_index == 1)
    assert initial == {"focus": 4, "mixed": 2, "stable": 1}, "Do not eagerly buy all four nonfocus runs"
    topups = [request for batch in runner.batches for request in batch if batch[0].run_index > 1]
    assert [(request.task_id, request.run_index) for request in topups] == [("mixed", 3), ("mixed", 4)]


def test_a_rerun_starts_when_its_own_task_is_back_not_when_the_round_is(tmp_path):
    tree = make_tree({"quick": 0, "slow": 0})

    class FirstRunOfQuickErrors(HeldRunner):
        async def run(self, requests):
            outcomes = await super().run(requests)
            return [
                replace(outcome, status="error", passed=False, inconclusive=True, score=None)
                if outcome.task_id == "quick" and outcome.run_index == 1
                else outcome
                for outcome in outcomes
            ]

    runner = FirstRunOfQuickErrors(held={"slow"})

    async def scenario():
        producing = asyncio.create_task(
            produce_candidate(tree, assignment_for(tree, focus=("quick", "slow")), runner, tmp_path)
        )
        for _ in range(200):
            await asyncio.sleep(0)
        sent = [(request.task_id, request.run_index) for request in runner.requests]
        assert ("quick", 5) in sent, "the re-run must not wait for the slow task"
        assert not producing.done()
        runner.release.set()
        await producing

    asyncio.run(scenario())


def test_a_tasks_batch_reaches_the_ledger_when_it_returns(tmp_path):
    tree = make_tree({"quick": 0, "slow": 0})
    engine = make_engine(tree.config)
    ledger = EpisodeLedger()
    runner = HeldRunner(held={"slow"})

    async def scenario():
        measuring = asyncio.create_task(
            engine._measure(
                harness_refs_path="/h/x",
                episode_runner=runner,
                ledger=ledger,
                index=tree.index,
                episode_dir=tmp_path,
                node_ref="n",
                purpose="measurement",
            )
        )
        for _ in range(200):
            await asyncio.sleep(0)
        assert ledger.episode_count == 4, "the budget check sees a finished task's runs at once"
        runner.release.set()
        outcomes, _ = await measuring
        assert ledger.episode_count == len(outcomes) == 8

    asyncio.run(scenario())


def test_a_task_whose_batch_raises_stops_the_other_tasks(tmp_path):
    tree = make_tree({"boom": 0, "slow": 0})
    engine = make_engine(tree.config)
    cancelled = []

    class Runner:
        async def run(self, requests):
            if requests[0].task_id == "boom":
                raise OSError("no more processes")
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(requests[0].task_id)
                raise

    async def scenario():
        async with asyncio.timeout(5):
            await engine._measure(
                harness_refs_path="/h/x",
                episode_runner=Runner(),
                ledger=EpisodeLedger(),
                index=tree.index,
                episode_dir=tmp_path,
                node_ref="n",
                purpose="measurement",
            )

    with pytest.raises(OSError, match="no more processes"):
        asyncio.run(scenario())
    assert cancelled == ["slow"]


def test_a_draw_already_told_to_stop_sends_no_episodes(tmp_path):
    tree = make_tree({"a": 0, "b": 0})
    engine = make_engine(tree.config)
    runner = CountingRunner()

    async def scenario():
        asyncio.current_task().cancel()
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass  # as a tool can: the cancel is consumed, and the task stays marked as cancelling
        with pytest.raises(asyncio.CancelledError):
            await engine._measure(
                harness_refs_path="/h/x",
                episode_runner=runner,
                ledger=EpisodeLedger(),
                index=tree.index,
                episode_dir=tmp_path,
                node_ref="n",
                purpose="measurement",
            )

    asyncio.run(scenario())
    assert runner.requests == []


@pytest.mark.parametrize(("limit", "episodes"), [(1, 5), (0, 4), (None, 8)])
def test_rerun_limit_caps_the_extra_episodes_of_a_task(tmp_path, limit, episodes):
    tree = make_tree({"focus": 0, "solved": 4}, config=BranchingConfig(rerun_limit=limit))
    runner = CountingRunner(inconclusive={("/h/candidate", "focus")})

    candidate, _ = asyncio.run(produce_candidate(tree, assignment_for(tree, focus=("focus",)), runner, tmp_path))

    assert Counter(request.task_id for request in runner.requests)["focus"] == episodes
    assert (candidate.counts["focus"].episodes, candidate.counts["focus"].errors) == (0, episodes)


def test_one_triage_escalation_does_not_remeasure_a_consistent_neighbor(tmp_path):
    tree, runner = triage_scenario()
    candidate, ledger = asyncio.run(produce_candidate(tree, assignment_for(tree, focus=("focus",)), runner, tmp_path))
    assert candidate.counts["mixed"].passes == 1, "Use the escalated task's own four outcomes"
    assert candidate.counts["stable"].passes == 4, "The neighbor retains its parent count, not unused fake outcomes"
    assert Counter(request.task_id for request in runner.requests) == {"focus": 4, "mixed": 4, "stable": 1}
    assert ledger.episode_count == 9


def test_an_inconclusive_triage_screen_cannot_certify_an_inherited_success(tmp_path):
    tree = make_tree({"focus": 0, "triage": 4})

    class InconclusiveFirstScreen(CountingRunner):
        async def run(self, requests):
            outcomes = await super().run(requests)
            return [
                replace(outcome, inconclusive=True, passed=False, status="error", score=None)
                if request.task_id == "triage" and request.run_index == 1
                else outcome
                for request, outcome in zip(requests, outcomes, strict=True)
            ]

    runner = InconclusiveFirstScreen(counts={"/h/candidate": {"focus": 4}})
    candidate, ledger = asyncio.run(produce_candidate(tree, assignment_for(tree, focus=("focus",)), runner, tmp_path))
    measured = ledger.snapshot(candidate.harness_refs_path)["triage"]
    assert measured.errors == 1 and measured.episodes > 0, "An infrastructure error needs a real measurement afterwards"
    assert candidate.counts["triage"].passes == 0, "A subsequent failed screen must expose this regression"


# -- Process pool: ordinary errors, cancellation and shutdown -----------------


def test_an_ordinary_worker_exception_preserves_other_episode_measurements(monkeypatch):
    runner = fake_pool(monkeypatch)

    async def exercise():
        loop = asyncio.get_running_loop()

        def submit(_executor, _body, request):
            future = loop.create_future()
            if request.task_id == "broken":
                future.set_exception(RuntimeError("one sandbox failed"))
            else:
                future.set_result(pool_outcome(request))
            return future

        monkeypatch.setattr(loop, "run_in_executor", submit)
        broken, healthy = await runner.run([pool_request("broken"), pool_request("healthy")])
        assert broken.inconclusive and not broken.passed
        assert (broken.task_id, broken.node_ref) == ("broken", "c0001")
        assert healthy.passed and not healthy.inconclusive
        assert healthy.task_id == "healthy"

    asyncio.run(exercise())


def test_cancelling_pool_run_propagates_and_cancels_its_pending_futures(monkeypatch):
    runner = fake_pool(monkeypatch)

    async def exercise():
        loop = asyncio.get_running_loop()
        submitted = asyncio.Event()
        futures = []

        def submit(*_args):
            future = loop.create_future()
            futures.append(future)
            submitted.set()
            return future

        monkeypatch.setattr(loop, "run_in_executor", submit)
        asyncio_task = asyncio.create_task(runner.run([pool_request()]))
        try:
            await asyncio.wait_for(submitted.wait(), timeout=1)
            asyncio_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio_task
            assert futures and all(future.cancelled() for future in futures)
        finally:
            asyncio_task.cancel()
            await asyncio.gather(asyncio_task, return_exceptions=True)

    asyncio.run(exercise())


def test_pool_shutdown_is_idempotent_and_cancels_unstarted_work(monkeypatch):
    runner = ProcessPoolEpisodeRunner(worker_config=object(), workers=2)
    shutdown = Mock()
    runner._executor = SimpleNamespace(shutdown=shutdown)

    async def offload(function, **kwargs):
        return function(**kwargs)

    monkeypatch.setattr(asyncio, "to_thread", offload)

    async def exercise():
        await runner.close()
        await runner.close()

    asyncio.run(exercise())
    shutdown.assert_called_once_with(wait=False, cancel_futures=True)
    assert runner._executor is None


class _FakeWorker:
    """A pool worker process: ``stubborn`` stays alive after a terminate."""

    def __init__(self, *, stubborn=False):
        self.stubborn, self.terminated, self.killed, self.joins = stubborn, False, False, []

    def terminate(self):
        self.terminated = True

    def join(self, timeout=None):
        self.joins.append(timeout)

    def is_alive(self):
        return self.stubborn and not self.killed

    def kill(self):
        self.killed = True


def test_pool_close_terminates_workers_and_kills_only_stragglers(monkeypatch):
    runner = ProcessPoolEpisodeRunner(worker_config=object(), workers=2)
    shutdown = Mock()
    obedient, straggler = _FakeWorker(), _FakeWorker(stubborn=True)
    runner._executor = SimpleNamespace(shutdown=shutdown, _processes={1: obedient, 2: straggler})
    monkeypatch.setattr(process_pool, "_WORKER_STOP_WAIT_S", 0.0)

    asyncio.run(runner.close())

    shutdown.assert_called_once_with(wait=False, cancel_futures=True)
    assert obedient.terminated and straggler.terminated
    assert not obedient.killed and straggler.killed
    assert obedient.joins == [0.0], "an obedient worker is waited for, within the limit"


def _pool_on(executor):
    runner = ProcessPoolEpisodeRunner(worker_config=object(), workers=2)
    runner._executor = executor
    return runner


def test_a_dead_worker_makes_its_batch_inconclusive_and_drops_the_pool(monkeypatch):
    runner = _pool_on(object())

    async def scenario():
        loop = asyncio.get_running_loop()

        def submit(_executor, _body, request):
            future = loop.create_future()
            if request.task_id == "dead":
                future.set_exception(BrokenProcessPool("a worker died"))
            elif request.task_id == "raised":
                future.set_exception(ValueError("the episode itself failed"))
            else:
                future.set_result(pool_outcome(request))
            return future

        monkeypatch.setattr(loop, "run_in_executor", submit)
        return await runner.run([pool_request("dead"), pool_request("raised"), pool_request("healthy")])

    dead, raised, healthy = asyncio.run(scenario())

    assert dead.inconclusive and not dead.passed and dead.status == "lost"
    assert raised.inconclusive and raised.status == "error", "only a dead pool's episodes are lost"
    assert healthy.passed and not healthy.inconclusive, "the other episode keeps its measurement"
    assert runner._executor is None, "a broken pool is not used again"


@pytest.mark.parametrize("raised", [SystemExit(3), KeyboardInterrupt()])
def test_an_episode_that_exits_in_its_worker_is_inconclusive_and_does_not_end_the_run(monkeypatch, raised):
    """A candidate tool calling ``exit()`` in a worker: asyncio would re-raise it out of the coordinator's loop."""
    runner = _pool_on(object())

    async def scenario():
        loop = asyncio.get_running_loop()

        def submit(_executor, _body, request):
            future = loop.create_future()
            if request.task_id == "exits":
                future.set_exception(raised)
            else:
                future.set_result(pool_outcome(request))
            return future

        monkeypatch.setattr(loop, "run_in_executor", submit)
        return await runner.run([pool_request("exits"), pool_request("healthy")])

    exits, healthy = asyncio.run(scenario())

    # The candidate's own code ended the run: a failure it is counted for, not a run to measure again.
    assert (exits.status, exits.passed, exits.inconclusive) == ("failed", False, False)
    assert type(raised).__name__ in exits.error
    assert healthy.passed and not healthy.inconclusive


def test_a_pool_that_died_before_the_batch_gives_inconclusive_outcomes_not_an_exception(monkeypatch):
    runner = _pool_on(object())

    async def scenario():
        def submit(_executor, _body, request):
            raise BrokenProcessPool("the pool is already broken")

        monkeypatch.setattr(asyncio.get_running_loop(), "run_in_executor", submit)
        return await runner.run([pool_request("a"), pool_request("b")])

    outcomes = asyncio.run(scenario())

    assert [outcome.inconclusive for outcome in outcomes] == [True, True]
    assert runner._executor is None


def test_the_next_batch_after_a_dead_worker_gets_a_new_pool(monkeypatch):
    built = []

    class FakeExecutor:
        def __init__(self, **_kwargs):
            built.append(self)

    monkeypatch.setattr(process_pool, "ProcessPoolExecutor", FakeExecutor)
    runner = ProcessPoolEpisodeRunner(worker_config=object(), workers=2)

    async def scenario():
        def submit(_executor, _body, request):
            raise BrokenProcessPool("a worker died")

        monkeypatch.setattr(asyncio.get_running_loop(), "run_in_executor", submit)
        await runner.run([pool_request()])

    asyncio.run(scenario())
    runner._ensure_executor()

    assert len(built) == 2, "one pool per break, built when the next batch needs it"


def test_a_pool_that_died_while_idle_is_replaced_before_any_episode_is_sent(monkeypatch):
    built = []

    class FakeExecutor:
        _broken = False

        def __init__(self, **_kwargs):
            built.append(self)

    monkeypatch.setattr(process_pool, "ProcessPoolExecutor", FakeExecutor)
    runner = ProcessPoolEpisodeRunner(worker_config=object(), workers=2)
    first = runner._ensure_executor()
    assert runner._ensure_executor() is first and len(built) == 1

    first._broken = "A child process terminated abruptly"

    assert runner._ensure_executor() is not first and len(built) == 2


def test_a_batch_that_notices_a_dead_pool_late_keeps_the_new_pool(monkeypatch):
    old, new = object(), object()
    runner = _pool_on(old)

    async def scenario():
        loop = asyncio.get_running_loop()
        pending = loop.create_future()
        monkeypatch.setattr(loop, "run_in_executor", lambda _executor, _body, _request: pending)
        running = asyncio.create_task(runner.run([pool_request()]))
        await asyncio.sleep(0)
        runner._executor = new  # another task's batch saw the break first and started a new pool
        pending.set_exception(BrokenProcessPool("a worker died"))
        await running

    asyncio.run(scenario())

    assert runner._executor is new


def test_a_cancelled_run_is_not_reported_as_a_dead_pool(monkeypatch):
    executor = object()
    runner = _pool_on(executor)

    async def scenario():
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "run_in_executor", lambda _executor, _body, _request: loop.create_future())
        running = asyncio.create_task(runner.run([pool_request()]))
        await asyncio.sleep(0)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running

    asyncio.run(scenario())

    assert runner._executor is executor


def _controlled_futures(monkeypatch, loop):
    """``run_in_executor`` hands back futures the test completes, keyed by task id."""
    futures = {}

    def submit(_executor, _body, request):
        futures[request.task_id] = (request, loop.create_future())
        return futures[request.task_id][1]

    monkeypatch.setattr(loop, "run_in_executor", submit)
    return futures


def test_a_stop_right_after_submitting_still_cancels_the_future(monkeypatch):
    runner = fake_pool(monkeypatch)

    async def scenario():
        futures = _controlled_futures(monkeypatch, asyncio.get_running_loop())
        running = asyncio.create_task(runner.run([pool_request("a")]))
        await asyncio.sleep(0)  # run() has submitted, and its wrappers have not started
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert futures["a"][1].cancelled()

    asyncio.run(scenario())


def test_each_episode_usage_is_replayed_as_soon_as_it_ends(monkeypatch):
    runner = fake_pool(monkeypatch)
    seen = []

    async def record(outcomes):
        seen.extend(outcome.task_id for outcome in outcomes)

    monkeypatch.setattr(process_pool, "_replay_worker_usage", record)

    async def scenario():
        futures = _controlled_futures(monkeypatch, asyncio.get_running_loop())
        a, b = pool_request("a"), pool_request("b")
        running = asyncio.create_task(runner.run([a, b]))
        for _ in range(5):
            await asyncio.sleep(0)
        futures["a"][1].set_result(pool_outcome(a))
        for _ in range(10):
            await asyncio.sleep(0)
        assert seen == ["a"] and not running.done()
        futures["b"][1].set_result(pool_outcome(b))
        outcomes = await running
        assert [outcome.task_id for outcome in outcomes] == ["a", "b"] and seen == ["a", "b"]

    asyncio.run(scenario())


def test_a_failed_usage_replay_keeps_the_episode_measurement(monkeypatch):
    runner = fake_pool(monkeypatch)

    async def failing(outcomes):
        raise OSError("disk full")

    monkeypatch.setattr(process_pool, "_replay_worker_usage", failing)

    async def scenario():
        futures = _controlled_futures(monkeypatch, asyncio.get_running_loop())
        request = pool_request("a")
        running = asyncio.create_task(runner.run([request]))
        for _ in range(5):
            await asyncio.sleep(0)
        futures["a"][1].set_result(pool_outcome(request))
        (outcome,) = await running
        assert not outcome.inconclusive and outcome.passed

    asyncio.run(scenario())


def test_a_stop_keeps_the_usage_of_episodes_that_already_ended(monkeypatch):
    runner = fake_pool(monkeypatch)
    seen = []

    async def record(outcomes):
        seen.extend(outcome.task_id for outcome in outcomes)

    monkeypatch.setattr(process_pool, "_replay_worker_usage", record)

    async def scenario():
        futures = _controlled_futures(monkeypatch, asyncio.get_running_loop())
        a, b = pool_request("a"), pool_request("b")
        running = asyncio.create_task(runner.run([a, b]))
        for _ in range(5):
            await asyncio.sleep(0)
        futures["a"][1].set_result(pool_outcome(a))
        for _ in range(10):
            await asyncio.sleep(0)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert futures["b"][1].cancelled() and seen == ["a"]

    asyncio.run(scenario())


# -- Held-out check: what it picks ---------------------------------------------
# make_tree / add_node give every node 4 runs per training task; the runner's counts are held-out passes of 4.


def test_held_out_runs_default_to_four_and_rerun_no_training_task(tmp_path):
    assert BranchingConfig().held_out_episodes == 4 and BranchingConfig.from_dict({}).held_out_episodes == 4
    tree = make_tree({"protected": 4, "other": 0})
    add_node(tree, "candidate", {"protected": 4, "other": 4})
    runner = CountingRunner(counts={"/h/seed": {"h1": 2}, "/h/candidate": {"h1": 2}})
    result = run_held_out(tree, runner, tmp_path)
    assert result["episodes"] == 2 * 2 * 4, "the seed and the contender, 2 held-out tasks, 4 runs each"
    assert {request.task_id for request in runner.requests} == {"h1", "h2"}
    assert {request.purpose for request in runner.requests} == {"held_out"}
    assert result["episodes_per_task"] == 4


def test_the_training_weight_defaults_to_a_quarter_and_stays_in_zero_to_one():
    assert BranchingConfig().held_out_training_weight == 0.25
    assert BranchingConfig.from_dict({"held_out_training_weight": 0}).held_out_training_weight == 0
    for bad in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="held_out_training_weight"):
            BranchingConfig(held_out_training_weight=bad)


def test_a_contender_better_on_both_sets_replaces_the_seed(tmp_path):
    tree = make_tree({"protected": 4, "other": 0})
    add_node(tree, "candidate", {"protected": 4, "other": 4})
    runner = CountingRunner(counts={"/h/seed": {"h1": 2}, "/h/candidate": {"h1": 4}})
    result = run_held_out(tree, runner, tmp_path)
    assert result["training_gains"]["candidate"] == 0.5 and result["held_out_gains"]["candidate"] == 0.25
    # (0.25 * 2 * 0.5 + 2 * 0.25) / (0.25 * 2 + 2)
    assert result["gains"]["candidate"] == pytest.approx(0.3) and result["gains"]["seed"] == 0.0
    assert result["result_node_id"] == "candidate" and result["result_gain"] == pytest.approx(0.3)
    assert result["result_score"] == 0.5, "its held-out pass rate"


def test_a_small_held_out_dip_does_not_cut_off_a_large_training_gain(tmp_path):
    """No gate: one pass short of the seed held out is weighed, not disqualifying."""
    tree = make_tree({"a": 0, "b": 0, "c": 0, "d": 0})
    add_node(tree, "trained", {"a": 4, "b": 4, "c": 4, "d": 4})
    runner = CountingRunner(counts={"/h/seed": {"h1": 4}, "/h/trained": {"h1": 3}})
    result = run_held_out(tree, runner, tmp_path)
    assert result["held_out_gains"]["trained"] == -0.125
    assert result["gains"]["trained"] == pytest.approx((0.25 * 4 * 1 + 2 * -0.125) / 3)
    assert result["result_node_id"] == "trained"


def test_a_held_out_drop_pulls_a_node_down_in_proportion(tmp_path):
    tree = make_tree({"a": 0, "b": 0, "c": 0, "d": 0})
    add_node(tree, "overfit", {"a": 4, "b": 4, "c": 4, "d": 4})
    add_node(tree, "modest", {"a": 4, "b": 0, "c": 0, "d": 0})
    runner = CountingRunner(counts={"/h/seed": {"h1": 4, "h2": 4}, "/h/overfit": {}, "/h/modest": {"h1": 4, "h2": 4}})
    result = run_held_out(tree, runner, tmp_path)
    assert result["training_gains"]["overfit"] > result["training_gains"]["modest"]
    assert result["gains"]["overfit"] < 0 < result["gains"]["modest"]
    assert result["result_node_id"] == "modest"


def test_the_training_weight_sets_how_far_a_training_gain_counts(tmp_path):
    tree = make_tree({"a": 0, "b": 0, "c": 0, "d": 0})
    add_node(tree, "trained", {"a": 4, "b": 4, "c": 4, "d": 4})  # +1 training, level held out
    add_node(tree, "general", {"a": 0, "b": 0, "c": 0, "d": 0})  # level training, +0.125 held out
    runner = CountingRunner(counts={"/h/seed": {"h1": 2}, "/h/trained": {"h1": 2}, "/h/general": {"h1": 3}})
    assert run_held_out(tree, runner, tmp_path)["result_node_id"] == "trained"
    on_held_out_alone = run_held_out(tree, runner, tmp_path, config=replace(tree.config, held_out_training_weight=0))
    assert on_held_out_alone["gains"]["trained"] == 0.0
    assert on_held_out_alone["result_node_id"] == "general"


def test_a_bigger_set_counts_for_more(tmp_path):
    tree = make_tree({"a": 0})
    add_node(tree, "node", {"a": 4})  # +1 on the one training task
    few = CountingRunner(counts={"/h/seed": {"h1": 4}})  # -1 on one held-out task
    many = CountingRunner(counts={"/h/seed": {f"h{i}": 4 for i in range(8)}})  # -1 on eight
    with_few = run_held_out(tree, few, tmp_path, held_out=("h1",))
    with_many = run_held_out(tree, many, tmp_path, held_out=tuple(f"h{i}" for i in range(8)))
    assert with_many["gains"]["node"] < with_few["gains"]["node"] < 0


def test_the_seed_stays_the_result_on_a_tie(tmp_path):
    tree = make_tree({"a": 4, "b": 0})
    add_node(tree, "same", {"a": 4, "b": 0})
    runner = CountingRunner(counts={"/h/seed": {"h1": 4}, "/h/same": {"h1": 4}})
    result = run_held_out(tree, runner, tmp_path, held_out=("h1",))
    assert result["gains"]["same"] == 0.0
    assert result["result_node_id"] == "seed", "no change is submitted without evidence it is better"


def test_a_held_out_task_whose_runs_all_errored_is_left_out_of_the_gain(tmp_path):
    tree = make_tree({"protected": 4, "other": 0})
    add_node(tree, "candidate", {"protected": 4, "other": 4})
    runner = CountingRunner(
        counts={"/h/seed": {"h1": 4, "h2": 4}, "/h/candidate": {"h1": 4}},
        inconclusive={("/h/candidate", "h2")},  # a sandbox error on every run of that task
    )
    result = run_held_out(tree, runner, tmp_path)
    assert result["held_out_gains"]["candidate"] == 0.0, "no measured run is not a failure"
    assert result["result_node_id"] == "candidate"


def test_a_contender_with_no_measured_held_out_run_is_judged_on_training_alone(tmp_path):
    tree = make_tree({"protected": 4, "other": 0})
    add_node(tree, "candidate", {"protected": 4, "other": 4})
    runner = CountingRunner(inconclusive={("/h/candidate", "h1"), ("/h/candidate", "h2")})
    result = run_held_out(tree, runner, tmp_path)
    assert "candidate" not in result["held_out_scores"]
    assert result["gains"]["candidate"] == result["training_gains"]["candidate"] == 0.5
    assert result["result_node_id"] == "candidate" and result["result_score"] == 1.0, "its training pass rate"


def test_without_held_out_tasks_no_episode_runs_and_the_training_gain_picks(tmp_path):
    tree = make_tree({"protected": 4, "other": 0})
    add_node(tree, "candidate", {"protected": 4, "other": 4})
    runner = CountingRunner()
    result = run_held_out(tree, runner, tmp_path, held_out=())
    assert runner.requests == [] and result["episodes"] == 0
    assert result["status"] == "no_held_out_tasks" and result["held_out_scores"] == {}
    assert result["result_node_id"] == "candidate" and result["result_score"] == 1.0
    assert result["result_gain"] == 0.5


def test_a_held_out_check_that_lost_episodes_to_a_dead_pool_ends_the_run(tmp_path):
    tree = make_tree({"protected": 4, "other": 0})
    add_node(tree, "candidate", {"protected": 4, "other": 4})

    class DeadPool(CountingRunner):
        async def run(self, requests):
            outcomes = await super().run(requests)
            return [replace(outcomes[0], status="lost", passed=False, inconclusive=True, score=None), *outcomes[1:]]

    with pytest.raises(RuntimeError, match="dead worker pool"):
        run_held_out(tree, DeadPool(counts={"/h/seed": {"h1": 4}}), tmp_path)


def test_held_out_runs_set_the_held_out_episode_count(tmp_path):
    tree = make_tree({"protected": 4, "other": 0})
    add_node(tree, "candidate", {"protected": 4, "other": 4})
    runner = CountingRunner()
    result = run_held_out(tree, runner, tmp_path, config=replace(tree.config, held_out_episodes=2))
    assert result["episodes"] == 2 * 2 * 2 and result["episodes_per_task"] == 2
