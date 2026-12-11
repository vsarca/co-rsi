# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A step reads and updates orchestrator-owned run state while it runs; resume rebuilds it."""

import json

import pytest
import yaml

from corsi.contracts.models import DiagnosisReport
from corsi.kernel.assembly import create_run, resume_run
from corsi.kernel.recipe import load_recipe
from corsi.substrate.configuration import fields


class NotingDiagnose:
    """Add a note to run state, read the notes back, and return the note in the diagnosis."""

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        return fields(config, {})

    def diagnose(self, parent, rollout, ctx):
        note = f"{ctx.call_id} looked"
        answers = [
            ctx.run_state({"op": "read"}),
            ctx.run_state({"op": "add", "note": note}),
            ctx.run_state({"op": "read"}),
            ctx.run_state({"op": "unknown"}),
        ]
        ctx.record("answers", answers)
        return DiagnosisReport(parent.snapshot_id, json.dumps({"note": note}))


class Orchestrator:
    """Keeps notes as run state. Updates land at once; replay rebuilds them from committed results."""

    notes = []
    requests = []
    asked = []
    interrupt = [False]

    def handler(self, request):
        self.requests.append(request)
        if request["op"] == "read":
            return dict(notes=list(self.notes))
        if request["op"] == "add":
            self.notes.append(request["note"])
            return dict(added=len(self.notes))
        raise ValueError(f"unknown request {request['op']}")

    def run(self, ctx):
        runtime, ops, attempt = ctx.runtime, ctx.runtime.operators, "attempt-0"
        runtime.evaluate("baseline", ctx.root, "val")
        if not runtime.started(attempt):
            runtime.start(attempt)
        step = runtime.context(attempt)
        report = runtime.call(
            ops.rollout,
            key=f"{attempt}:rollout",
            stage_input=runtime.rollout_input(attempt, ctx.root, step),
        )
        diagnosis = runtime.call(
            ops.diagnose,
            key=f"{attempt}:diagnose",
            stage_input=dict(attempt=attempt, parent=ctx.root, ctx=step, report=report),
            run_state=self.handler,
        )
        if self.interrupt[0]:
            raise InterruptedError("stopped after the diagnosis was committed")
        note = json.loads(diagnosis.summary)["note"]
        if note not in self.notes:
            self.notes.append(note)  # a committed result replayed without requests
        if runtime.terminal(attempt) is None:
            runtime.finish_attempt(attempt, "no_change", "diagnosis only", parent=ctx.root)
        return runtime.finish("attempt_limit", [ctx.root])


def normalize_config(config):
    return fields(config, {})


def prepare(config, **requirements):
    return normalize_config(config), {}, False


@pytest.fixture
def stateful_recipe(recipe_config, tmp_path, monkeypatch):
    from library.common.orchestrators import BUILTINS

    monkeypatch.setitem(BUILTINS, "run_state_fixture", __name__)
    Orchestrator.notes.clear()
    Orchestrator.requests.clear()
    Orchestrator.asked.clear()
    Orchestrator.interrupt[0] = False
    recipe_config["orchestrator"]["use"] = "run_state_fixture"
    recipe_config["orchestrator"]["operators"]["diagnose"] = dict(
        module=__name__,
        name="NotingDiagnose",
        config={},
    )
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe_config))
    return load_recipe(path)


def _answers(run_dir):
    return [json.loads(path.read_text()) for path in run_dir.rglob("artifacts/answers.json")]


def test_updates_are_visible_at_once_and_rebuilt_without_requests(stateful_recipe, tmp_path):
    run_dir = tmp_path / "run"
    Orchestrator.interrupt[0] = True
    with create_run(stateful_recipe, run_dir=run_dir) as run:
        with pytest.raises(InterruptedError):
            run.run()
    assert _answers(run_dir)[0] == [
        dict(notes=[]),
        dict(added=1),
        dict(notes=["attempt-0 looked"]),
        dict(error="ValueError: unknown request unknown"),
    ]
    assert len(Orchestrator.requests) == 4

    # A new process: the orchestrator's state is gone, and the run resumes by replaying it.
    Orchestrator.notes.clear()
    Orchestrator.interrupt[0] = False
    with resume_run(run_dir) as run:
        run.run()
    assert len(Orchestrator.requests) == 4  # the committed Diagnose result was reused: no requests
    assert Orchestrator.notes == ["attempt-0 looked"]  # rebuilt from the committed result


def test_run_state_is_refused_outside_optimize_and_diagnose(stateful_recipe, tmp_path, monkeypatch):
    def rollout_with_state(self, ctx):
        runtime, attempt = ctx.runtime, "attempt-0"
        runtime.evaluate("baseline", ctx.root, "val")
        runtime.start(attempt)
        step = runtime.context(attempt)
        runtime.call(
            runtime.operators.rollout,
            key=f"{attempt}:rollout",
            stage_input=runtime.rollout_input(attempt, ctx.root, step),
            run_state=self.handler,
        )

    monkeypatch.setattr(Orchestrator, "run", rollout_with_state)
    with create_run(stateful_recipe, run_dir=tmp_path / "run") as run:
        with pytest.raises(ValueError, match="run_state is a callable for Optimize or Diagnose"):
            run.run()


def search_with_state(self, ctx):
    """Two Diagnose calls as a search stream; the notes are committed with each decision."""
    runtime, ops, attempt = ctx.runtime, ctx.runtime.operators, "attempt-0"
    runtime.evaluate("baseline", ctx.root, "val")
    if not runtime.started(attempt):
        runtime.start(attempt)
    step = runtime.context(attempt)
    report = runtime.call(
        ops.rollout,
        key=f"{attempt}:rollout",
        stage_input=runtime.rollout_input(attempt, ctx.root, step),
    )

    def diagnose(key):
        stage_input = dict(attempt=attempt, parent=ctx.root, ctx=step, report=report)
        return dict(kind="call", key=key, operator="diagnose", stage_input=stage_input)

    def handlers(key):
        self.asked.append(key)
        return self.handler

    search = runtime.search("notes", [diagnose("first")], run_state=handlers)
    if search.state is not None:
        self.notes[:] = search.state["notes"]  # a recovered stream: the state of its last decision
    if search.index == 0:
        search.wait_completed()
        search.commit(state=dict(notes=list(self.notes)), successors=[diagnose("second")])
        if self.interrupt[0]:
            raise InterruptedError("stopped after the first decision was committed")
    search.wait_completed()
    search.commit(state=dict(notes=list(self.notes)))
    if runtime.terminal(attempt) is None:
        runtime.finish_attempt(attempt, "no_change", "diagnosis only", parent=ctx.root)
    return runtime.finish("attempt_limit", [ctx.root])


def test_search_calls_get_their_handlers_and_a_resumed_stream_asks_again(stateful_recipe, tmp_path, monkeypatch):
    monkeypatch.setattr(Orchestrator, "run", search_with_state)
    run_dir = tmp_path / "run"
    Orchestrator.interrupt[0] = True
    with create_run(stateful_recipe, run_dir=run_dir) as run:
        with pytest.raises(InterruptedError):
            run.run()
    assert Orchestrator.asked == ["first", "second"]
    assert _answers(run_dir)[0][2] == dict(notes=["attempt-0 looked"])

    # A new process: the notes come back from the committed decision, and only the open call asks again.
    Orchestrator.notes.clear()
    Orchestrator.interrupt[0] = False
    with resume_run(run_dir) as run:
        run.run()
    assert Orchestrator.asked == ["first", "second", "second"]
    second = [answers for answers in _answers(run_dir) if answers[0] != dict(notes=[])]
    assert second == [
        [
            dict(notes=["attempt-0 looked"]),
            dict(added=2),
            dict(notes=["attempt-0 looked", "attempt-0 looked"]),
            dict(error="ValueError: unknown request unknown"),
        ]
    ]
