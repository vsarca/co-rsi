# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The agent proposer's example tool and rail, and its lookup of the API they use."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shutil

import pytest
from openjiuwen.core.foundation.llm import ToolCall
from openjiuwen.core.single_agent.rail import AgentCallbackContext, ToolCallInputs

from library.algorithms.wallace.operators._shared.wallace.proposer_core.api_reference import (
    API,
    EXAMPLES,
    lookup,
    render_examples,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.repair import failed_static_checks

_FILES = sorted(EXAMPLES.glob("*/*.py"))


def _example(name: str) -> type:
    path = EXAMPLES / ("tools" if name.endswith("Tool") else "rails") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"wallace_example_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def test_the_examples_pass_every_check_a_candidate_gets(tmp_path):
    package = tmp_path / "examples"
    shutil.copytree(EXAMPLES, package)
    items = {
        folder: [
            {"file": f"{folder}/{path.name}", "class_name": path.stem} for path in _FILES if path.parent.name == folder
        ]
        for folder in ("tools", "rails")
    }
    assert items["tools"] and items["rails"]
    (package / "manifest.json").write_text(json.dumps({"id": "examples", "package_type": "plugin", **items}))

    assert failed_static_checks("solver", package, [item["file"] for item in items["rails"]]) == []


def test_every_openjiuwen_name_the_examples_import_can_be_looked_up_and_every_listed_name_resolves():
    for path in _FILES:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("openjiuwen"):
                assert {alias.name: node.module for alias in node.names}.items() <= API.items(), path.name
    for name in API:
        assert re.search(rf"^class {name}\b", lookup(name), re.MULTILINE), name
    assert lookup("Session").startswith("'Session' is not listed. Listed: Tool, ToolCard,")


def test_the_examples_are_shown_only_when_the_agent_may_write_tools_or_rails():
    shown = render_examples(["prompt_section", "tool", "rail"])
    assert "tools/JsonCheckTool.py\n```python\n" in shown and "rails/RepeatedCallRail.py\n```python\n" in shown
    assert render_examples(["prompt_section", "skill"]) == ""


@pytest.mark.asyncio
async def test_the_example_tool_checks_json():
    tool = _example("JsonCheckTool")()

    assert (await tool.invoke({"text": '{"a": 1}'})).data == {"content": "valid JSON"}
    broken = await tool.invoke({"text": '{"a": }'})
    assert not broken.success and broken.error.startswith("invalid JSON at line 1, column 7")


@pytest.mark.asyncio
async def test_the_example_rail_refuses_a_call_repeated_too_often_and_starts_fresh_each_episode():
    rail = _example("RepeatedCallRail")()

    async def call(rail=rail) -> AgentCallbackContext:
        ctx = AgentCallbackContext(
            agent=None,
            inputs=ToolCallInputs(
                tool_call=ToolCall(id="c1", type="function", name="bash", arguments="ls"),
                tool_name="bash",
                tool_args="ls",
            ),
        )
        await rail.before_tool_call(ctx)
        return ctx

    assert [bool((await call()).extra.get("_skip_tool")) for _ in range(4)] == [False, False, False, True]
    refused = await call()
    assert refused.inputs.tool_msg.tool_call_id == "c1" and refused.inputs.tool_msg.content.startswith("Not run: bash")
    assert (await call()).extra.get("_skip_tool"), "its counts last the episode"
    fresh = _example("RepeatedCallRail")()
    assert not (await call(fresh)).extra.get("_skip_tool"), "each episode gets a new rail"
    assert not hasattr(fresh, "before_invoke") or "before_invoke" not in type(fresh).__dict__, (
        "the example resets nothing in a hook: a recovery invoke must not wipe its counts"
    )
