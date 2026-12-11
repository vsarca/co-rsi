# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Two submitted calls running at once see each other's run-state updates while they run."""

import json
import time

import yaml

from corsi.contracts.models import DiagnosisReport
from corsi.kernel.assembly import create_run
from corsi.kernel.recipe import load_recipe
from corsi.substrate.configuration import fields


class WaitingDiagnose:
    """Add this attempt's note, then wait until another running call's note appears."""

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        return fields(config, {})

    def diagnose(self, parent, rollout, ctx):
        mine = f"{ctx.call_id} looked"
        ctx.run_state({"op": "add", "note": mine})
        deadline = time.time() + 60
        while time.time() < deadline:
            notes = ctx.run_state({"op": "read"})["notes"]
            if any(note != mine for note in notes):
                return DiagnosisReport(parent.snapshot_id, json.dumps({"note": mine, "saw": notes}))
            time.sleep(0.05)
        raise TimeoutError("the other call's note never appeared")


class Orchestrator:
    notes = []

    def handler(self, request):
        if request["op"] == "add":
            self.notes.append(request["note"])
            return dict(added=len(self.notes))
        return dict(notes=list(self.notes))

    def run(self, ctx):
        runtime, ops = ctx.runtime, ctx.runtime.operators
        runtime.evaluate("baseline", ctx.root, "val")
        handles = {}
        for attempt in ("attempt-0", "attempt-1"):
            runtime.start(attempt)
            step = runtime.context(attempt)
            report = runtime.call(
                ops.rollout,
                key=f"{attempt}:rollout",
                stage_input=runtime.rollout_input(attempt, ctx.root, step),
            )
            handles[attempt] = runtime.submit_call(
                ops.diagnose,
                key=f"{attempt}:diagnose",
                stage_input=dict(attempt=attempt, parent=ctx.root, ctx=step, report=report),
                run_state=self.handler,
            )
        while handles:
            finished = runtime.wait_any(handles.values())
            attempt = next(name for name, handle in handles.items() if handle is finished)
            del handles[attempt]
            result = finished.result()
            assert not result.failed, result.error
            seen = json.loads(result.value.summary)["saw"]
            assert sorted(seen) == ["attempt-0 looked", "attempt-1 looked"]
            runtime.finish_attempt(attempt, "no_change", "diagnosis only", parent=ctx.root)
        return runtime.finish("attempt_limit", [ctx.root])


def normalize_config(config):
    return fields(config, {})


def prepare(config, **requirements):
    return normalize_config(config), {}, False


def test_concurrent_calls_see_each_others_updates(recipe_config, tmp_path, monkeypatch):
    from library.common.orchestrators import BUILTINS

    monkeypatch.setitem(BUILTINS, "concurrent_state_fixture", __name__)
    Orchestrator.notes.clear()
    recipe_config["loop"]["max_attempts"] = 2
    recipe_config["loop"]["concurrency"] = dict(max_operator_calls=2, max_active_workers=2)
    recipe_config["orchestrator"]["use"] = "concurrent_state_fixture"
    recipe_config["orchestrator"]["operators"]["diagnose"] = dict(
        module=__name__,
        name="WaitingDiagnose",
        config={},
    )
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe_config))
    with create_run(load_recipe(path), run_dir=tmp_path / "run") as run:
        run.run()
    assert sorted(Orchestrator.notes) == ["attempt-0 looked", "attempt-1 looked"]
