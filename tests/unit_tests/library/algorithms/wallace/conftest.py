# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace's tests as agent-core runs them, kept as they are.

Two differences from agent-core's test setup are handled here, not in the tests:

- agent-core runs ``async def`` tests with pytest-asyncio; CO-RSI's tests have no async plugin, so this file
  runs each coroutine test on its own event loop.
- Some of the copied tests cover code that is not Wallace's, or that CO-RSI replaces. They are skipped by name,
  each with the reason, so the rest of each file still runs.
"""

import asyncio
import inspect

import pytest

_EPISODES_REPLACED = (
    "Wallace's own episode runner: openjiuwen's TeamEvaluator(record_agent_steps=True) is a change of Wallace's "
    "agent-core fork, not in CO-RSI's openjiuwen. In CO-RSI, episodes run on the CO-RSI Target instead."
)
_NOT_WALLACE = (
    "agent-core's single-harness member optimizer (its lineage_context, a change of the fork), which Wallace does "
    "not use; the file's Wallace lineage tests run."
)
_DRIVER = "scripts/rsi/wallace/show_tree.py, Wallace's agent-core driver, is not part of the copied package."

SKIPPED = {
    "test_wallace_task_backend.py::test_the_engine_evaluator_saves_every_step_of_each_run": _EPISODES_REPLACED,
    "test_wallace_task_backend.py::test_pool_workers_ignore_sigint_and_keep_the_default_sigterm": _EPISODES_REPLACED,
    "test_wallace_task_backend.py::test_pool_workers_save_every_step_of_each_run": _EPISODES_REPLACED,
    "test_wallace_lineage_prompts.py::"
    "test_diagnosis_prompt_carries_the_lineage_before_the_closing_instruction": _NOT_WALLACE,
    "test_wallace_lineage_prompts.py::test_diagnosis_prompt_has_no_lineage_block_without_ancestors": _NOT_WALLACE,
    "test_wallace_lineage_prompts.py::test_optimizer_prompts_carry_the_lineage": _NOT_WALLACE,
    "test_wallace_tree_engine.py::test_show_tree_reads_the_gate_era_from_the_pass_set_sizes_placement_records": _DRIVER,
    "test_wallace_tree_engine.py::test_every_placement_reason_has_words_in_the_reports": _DRIVER,
}


def pytest_collection_modifyitems(items):
    for item in items:
        key = f"{item.path.name}::{item.originalname}"
        if key in SKIPPED:
            item.add_marker(pytest.mark.skip(reason=SKIPPED[key]))


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """Run an ``async def`` test to the end on a new event loop, as pytest-asyncio's auto mode would."""
    if not inspect.iscoroutinefunction(pyfuncitem.obj):
        return None
    arguments = {name: pyfuncitem.funcargs[name] for name in pyfuncitem._fixtureinfo.argnames}
    asyncio.run(pyfuncitem.obj(**arguments))
    return True
