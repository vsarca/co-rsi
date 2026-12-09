# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A Composite stage passes the orchestrator's run state through with its qualified call."""

from types import SimpleNamespace

from corsi.orchestration import runtime as runtime_module
from corsi.orchestration.runtime import OrchestrationRuntime, ScopedRuntime
from tests.unit_tests.kernel.runtime_scenarios import make_kernel


def test_a_stage_call_forwards_run_state_to_the_run_runtime(tmp_path, monkeypatch):
    kernel, root = make_kernel(tmp_path)
    runtime = OrchestrationRuntime(kernel)
    calls = []
    monkeypatch.setattr(runtime, "call", lambda operator, **options: calls.append(options))
    stage = ScopedRuntime(runtime, stage_id="model", phase="model", cycle_index=0, base_attempt=0, stage_max_attempts=1)

    def handler(request):
        return {}

    stage.call(
        SimpleNamespace(stage="optimize"),
        stage_input=dict(attempt="attempt-0"),
        key="attempt-0:optimize",
        run_state=handler,
    )
    assert calls[0]["run_state"] is handler
    assert calls[0]["key"] != "attempt-0:optimize", "The stage still qualifies the call key"


def test_a_stage_submission_forwards_run_state(tmp_path, monkeypatch):
    kernel, root = make_kernel(tmp_path)
    submitted = []
    monkeypatch.setattr(
        runtime_module, "_submit_bound_call", lambda kernel, steps, operator, **options: submitted.append(options)
    )
    stage = ScopedRuntime(
        OrchestrationRuntime(kernel),
        stage_id="model",
        phase="model",
        cycle_index=0,
        base_attempt=0,
        stage_max_attempts=1,
    )

    def handler(request):
        return {}

    stage.submit_call(
        SimpleNamespace(stage="optimize"),
        stage_input=dict(attempt="attempt-0"),
        key="attempt-0:optimize",
        run_state=handler,
    )
    assert submitted[0]["run_state"] is handler
    assert submitted[0]["key"] != "attempt-0:optimize", "The stage still qualifies the call key"
