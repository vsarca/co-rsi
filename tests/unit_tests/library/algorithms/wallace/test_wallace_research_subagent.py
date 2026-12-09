# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The main proposer's research subagent (``wallace_harness/subagent_core``)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from openjiuwen.core.foundation.llm import Model, ModelClientConfig, ModelRequestConfig
from openjiuwen.core.foundation.tool import tool
from openjiuwen.core.runner import Runner
from openjiuwen.core.single_agent.rail.base import AgentCallbackEvent
from openjiuwen.core.single_agent.schema.agent_card import AgentCard

from library.algorithms.wallace.operators._shared.wallace.digester_core import database
from library.algorithms.wallace.operators._shared.wallace.proposer_core.compaction import CompactionRail
from library.algorithms.wallace.operators._shared.wallace.proposer_core.final_turn import FinalTurnRail, system_reminder
from library.algorithms.wallace.operators._shared.wallace.proposer_core.react import build_react_agent
from library.algorithms.wallace.operators._shared.wallace.subagent_core.config import (
    ResearchSubagentConfig,
    load_research_subagent_config,
)
from library.algorithms.wallace.operators._shared.wallace.subagent_core.research import (
    RESEARCH_SUBAGENT_NAME,
    build_research_subagent,
    read_node_harness,
)
from library.algorithms.wallace.operators._shared.wallace.subagent_core.system_prompt import (
    FINAL_TURN_NOTE,
    HARNESS_TOOL,
    NO_DATABASE,
    QUERY_TOOL,
    QUERY_TOOL_DESCRIPTION,
    TURN_LIMIT_WARNING,
)
from library.algorithms.wallace.operators._shared.wallace.subagent_core.task_tool import EMPTY_OUTPUT, ResearchTaskTool
from tests.unit_tests.library.algorithms.wallace._mock_llm import (
    MockLLMModel,
    create_text_response,
    create_tool_call_response,
)
from tests.unit_tests.library.algorithms.wallace._wallace_proposer_helpers import _plugin_package, _refs


def _model() -> Model:
    return Model(
        model_client_config=ModelClientConfig(
            client_provider="OpenAI", api_key="mock-api-key", api_base="http://mock-api-base", verify_ssl=False
        ),
        model_config=ModelRequestConfig(model="mock-model"),
    )


def _digest_tool(calls: list[tuple[str, str]]):
    @tool(name="read_digest", description="The digest of one task of one node.")
    async def read_digest(node_id: str, task_id: str) -> str:
        calls.append((node_id, task_id))
        return f"digest of {task_id}: the agent never ran the tests"

    return read_digest


async def _parent(subagent, spawned: list | None = None):
    """A main proposer with only ``task_tool``, which sends ``subagent``; each one sent is added to ``spawned``."""
    model = _model()

    async def spawn():
        agent = await subagent.spawn(model)
        if spawned is not None:
            spawned.append(agent)
        return agent

    return await build_react_agent(
        card=AgentCard(name="main_proposer", description="test"),
        model=model,
        system_prompt="main proposer",
        tools=[ResearchTaskTool({RESEARCH_SUBAGENT_NAME: spawn}, description="Send one.")],
        rails=[],
        max_iterations=5,
    )


# -- config -----------------------------------------------------------------


def test_config_defaults_and_from_dict():
    assert ResearchSubagentConfig.from_dict({}) == ResearchSubagentConfig()
    config = ResearchSubagentConfig.from_dict(
        {"model_config_ref": "models/haiku.yaml", "max_iterations": "5", "max_report_chars": 1000}
    )
    assert config == ResearchSubagentConfig(
        model_config_ref="models/haiku.yaml", max_iterations=5, max_report_chars=1000
    )


@pytest.mark.parametrize("bad", [{"max_iterations": 1}, {"max_report_chars": 0}])
def test_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        ResearchSubagentConfig.from_dict(bad)


def test_load_config_reads_its_block_and_defaults_without_it(tmp_path):
    path = tmp_path / "orchestrating.yaml"
    path.write_text("research_subagent:\n  max_iterations: 7\n", encoding="utf-8")
    assert load_research_subagent_config(path).max_iterations == 7
    assert load_research_subagent_config(tmp_path / "missing.yaml") == ResearchSubagentConfig()


# -- the spec -----------------------------------------------------------------


def test_spec_names_the_draw_and_inherits_the_proposer_model_by_default():
    spec = build_research_subagent(
        ResearchSubagentConfig(max_report_chars=1234), node_id="c0002", focus_task_ids=["a", "b"], tools=[]
    )
    assert spec.agent_card.name == RESEARCH_SUBAGENT_NAME
    assert "information about the rest of the tree" in spec.agent_card.description
    assert "c0002" in spec.system_prompt
    assert "a, b" in spec.system_prompt
    assert "1234 characters" in spec.system_prompt
    assert spec.model is None, "an empty model_config_ref falls back to the main proposer's model"
    assert [type(rail) for rail in spec.rails] == [FinalTurnRail, CompactionRail]
    forked = spec.rails[1].fork_for_agent()
    assert isinstance(forked, CompactionRail) and forked is not spec.rails[1], "each subagent gets its own rail"


def test_a_given_model_replaces_the_configured_one():
    model = object.__new__(Model)
    spec = build_research_subagent(
        ResearchSubagentConfig(model_config_ref="unused.yaml"), node_id="n", focus_task_ids=["a"], tools=[], model=model
    )
    assert spec.model is model, "the given model is used, and the configured file is not read"


def test_the_prompt_shows_the_database_tables_and_how_to_read_them(tmp_path):
    layouts = database.TaskDatabase(tmp_path).layouts

    prompt = build_research_subagent(
        ResearchSubagentConfig(), node_id="n", focus_task_ids=["a"], tools=[], database_layout=layouts
    ).system_prompt
    without = build_research_subagent(ResearchSubagentConfig(), node_id="n", focus_task_ids=["a"], tools=[])

    assert f"<tables>\n{layouts}\n</tables>" in prompt
    assert f"you read with {QUERY_TOOL}: one SQL statement per call" in prompt
    assert f"read it with {HARNESS_TOOL}: Changes names the items a node touched" in prompt
    assert 'A digest_summary is not a digest, unless it starts with "⟦Episode outcome⟧"' in prompt
    assert 'quote it without its "⟦ ⟧" tags' in prompt, "A report tells a model's summary from a digest"
    assert NO_DATABASE in without.system_prompt, "With no database, the prompt says so and names no tool"
    assert QUERY_TOOL not in without.system_prompt and HARNESS_TOOL not in without.system_prompt
    description = QUERY_TOOL_DESCRIPTION.format(
        max_rows=database._QUERY_ROWS,
        cell_chars=database._CELL_CHARS,
        answer_chars=database._ANSWER_CHARS,
        query_seconds=database._QUERY_SECONDS,
    )
    assert f"At most {database._QUERY_ROWS} rows" in description
    assert f"over {database._CELL_CHARS:,} characters" in description
    assert f"pieces of at most {database._CELL_CHARS:,} characters" in description
    assert f"cut at {database._ANSWER_CHARS:,} characters" in description and "after 10 seconds" in description


def _tree_state(tmp_path, **packages) -> Path:
    """The run's ``tree_state.yaml`` as the engine saves it: each node's harness_refs_path (never the blank root)."""
    nodes = [{"node_id": node_id, "harness_refs_path": _refs(tmp_path, refs)} for node_id, refs in packages.items()]
    path = tmp_path / "tree_state.yaml"
    tree = {"seed_id": "seed", "nodes": nodes}
    path.write_text(yaml.safe_dump({"tree": tree}), encoding="utf-8")
    return path


def test_the_harness_tool_reads_any_node_by_surface_item_and_skill_file(tmp_path):
    seed = _plugin_package(tmp_path / "seed")
    changed = _plugin_package(tmp_path / "c0001")
    (changed / "prompt_sections" / "lesson.md").write_text("New lesson: run the tests.\n", encoding="utf-8")
    tree = _tree_state(tmp_path, seed=seed, **{"c0001": changed})

    assert read_node_harness(tree, "c0001") == "prompt_section: lesson\nskill: existing\ntool: (none)\nrail: (none)"
    assert read_node_harness(tree, "c0001", "prompt_section") == "Node c0001's prompt_section items: lesson."
    assert read_node_harness(tree, "c0001", "prompt_section", "lesson") == "New lesson: run the tests.\n"
    assert read_node_harness(tree, "seed", "prompt_section", "lesson") == "Old lesson.\n", "each node its own harness"
    skill = read_node_harness(tree, "seed", "skill", "existing")
    assert skill.startswith('<skill name="existing">\n<skill_file path="SKILL.md">') and "Check." in skill
    assert read_node_harness(tree, "seed", "skill", "existing", "SKILL.md").endswith("---\nCheck.\n")


def test_a_bad_harness_read_is_answered_in_words_and_never_leaves_the_harness(tmp_path):
    long = _plugin_package(tmp_path / "c0002")
    (long / "prompt_sections" / "lesson.md").write_text("x" * (database._ANSWER_CHARS + 10_000), encoding="utf-8")
    tree = _tree_state(tmp_path, seed=_plugin_package(tmp_path / "seed"), **{"c0002": long})

    # From the skill's folder, <tmp>/seed/skills/existing, this path is the real tree_state.yaml.
    assert read_node_harness(tree, "seed", "skill", "existing", "../../../tree_state.yaml") == (
        "Skill 'existing' of node seed has no text file '../../../tree_state.yaml'; its text files are: SKILL.md."
    ), "a skill's path is looked up among its files, never opened"
    assert read_node_harness(tree, "seed", "tool") == "Node seed has no tool."
    assert read_node_harness(tree, "seed", "rule").startswith("No surface 'rule'; the surfaces are: prompt_section")
    assert read_node_harness(tree, "seed", "skill", "missing") == "Not found in node seed: no skill named 'missing'"
    for node_id in ("c0003", "blank-root"):
        assert read_node_harness(tree, node_id).startswith(f"No node {node_id!r} with a harness in the tree")
    assert read_node_harness(tmp_path / "gone.yaml", "seed").startswith("The harness of node 'seed' cannot be read")
    cut = read_node_harness(tree, "c0002", "prompt_section", "lesson")
    assert len(cut) <= database._ANSWER_CHARS and "characters cut]..." in cut, "a long item keeps its start and end"


def test_spec_loads_its_own_model_when_configured():
    with patch(
        "library.algorithms.wallace.operators._shared.wallace.subagent_core.research.load_model",
        return_value="own-model",
    ) as load:
        spec = build_research_subagent(
            ResearchSubagentConfig(model_config_ref="models/cheap.yaml"), node_id="n", focus_task_ids=[], tools=[]
        )
    load.assert_called_once_with("models/cheap.yaml")
    assert spec.model == "own-model"


def test_subagent_has_only_its_given_tools(tmp_path):
    async def run():
        await Runner.start()
        try:
            spec = build_research_subagent(
                ResearchSubagentConfig(), node_id="n", focus_task_ids=["a"], tools=[_digest_tool([])]
            )
            subagent = await spec.spawn(_model())
            assert subagent.ability_manager.get("read_digest") is not None
            for name in ("read_file", "write_file", "edit_file", "bash", "glob", "grep", "list_files", "task_tool"):
                assert subagent.ability_manager.get(name) is None, f"research subagent must not have {name}"
        finally:
            await Runner.stop()

    asyncio.run(run())


# -- the final-turn rail ------------------------------------------------------------


def test_budget_rail_takes_the_tools_away_on_the_last_turn():
    added = []

    async def add_messages(message):
        added.append(message.content)

    rail = FinalTurnRail(2, FINAL_TURN_NOTE)
    ctx = SimpleNamespace(
        extra={},
        retry_attempt=0,
        inputs=SimpleNamespace(tools=["read_digest"]),
        context=SimpleNamespace(add_messages=add_messages),
    )

    asyncio.run(rail.before_model_call(ctx))
    assert ctx.inputs.tools == ["read_digest"]
    assert added == [system_reminder("Turn 1 of 2.")]
    asyncio.run(rail.before_model_call(ctx))
    assert ctx.inputs.tools is None
    assert added[1] == system_reminder(FINAL_TURN_NOTE)


def test_the_subagent_is_counted_down_and_warned_before_its_report_is_due():
    config = ResearchSubagentConfig(max_iterations=4, warning_turns=2)
    subagent = build_research_subagent(config, node_id="seed", focus_task_ids=["task1"], tools=[])
    (rail,) = [rail for rail in subagent.rails if isinstance(rail, FinalTurnRail)]
    added = []

    async def add_messages(message):
        added.append(message.content)

    ctx = SimpleNamespace(
        extra={},
        retry_attempt=0,
        inputs=SimpleNamespace(tools=["q"]),
        context=SimpleNamespace(add_messages=add_messages),
    )
    for _ in range(4):
        asyncio.run(rail.before_model_call(ctx))
    assert added == [
        system_reminder("Turn 1 of 4."),
        system_reminder(f"2 turns with tools left, this one included.\n{TURN_LIMIT_WARNING}"),
        system_reminder("This is your last turn with tools."),
        system_reminder(FINAL_TURN_NOTE),
    ]
    assert "[YOUR REPORT]" in TURN_LIMIT_WARNING


def test_the_subagent_warning_must_leave_a_turn_before_the_countdown():
    assert ResearchSubagentConfig.from_dict({"warning_turns": 5}).warning_turns == 5
    with pytest.raises(ValueError, match="warning_turns"):
        ResearchSubagentConfig(max_iterations=3, warning_turns=3)


# -- the whole delegation -------------------------------------------------------


def test_main_proposer_delegates_research_and_gets_the_report_back(tmp_path):
    calls: list[tuple[str, str]] = []
    report = "Report: on task a the agent never ran the tests."
    mock_llm = MockLLMModel()
    # One model serves both agents, in call order: main, subagent, subagent, main.
    mock_llm.set_responses(
        [
            create_tool_call_response(
                "task_tool",
                json.dumps({"subagent_type": RESEARCH_SUBAGENT_NAME, "task_description": "Why did task a fail?"}),
            ),
            create_tool_call_response("read_digest", json.dumps({"node_id": "n", "task_id": "a"})),
            create_text_response(report),
            create_text_response("done"),
        ]
    )

    spawned = []

    async def run():
        await Runner.start()
        try:
            spec = build_research_subagent(
                ResearchSubagentConfig(), node_id="n", focus_task_ids=["a"], tools=[_digest_tool(calls)]
            )
            with (
                patch("openjiuwen.core.foundation.llm.model.Model.invoke", side_effect=mock_llm.invoke),
                patch("openjiuwen.core.foundation.llm.model.Model.stream", side_effect=mock_llm.stream),
            ):
                result = await Runner.run_agent(
                    agent=await _parent(spec, spawned), inputs={"query": "improve the harness"}
                )
            hooked = [
                event for one in spawned for event in AgentCallbackEvent if one.agent_callback_manager.has_hooks(event)
            ]
            return result, hooked
        finally:
            await Runner.stop()

    result, hooked = asyncio.run(run())
    assert len(spawned) == 1
    assert hooked == [], "a subagent's rails must leave the callback framework when its call ends"
    assert calls == [("n", "a")]
    assert mock_llm.call_count == 4
    subagent_system = str(mock_llm.call_history[1][0])
    assert "research subagent" in subagent_system, "the second call is the subagent's"
    assert report in str(mock_llm.call_history[3]), "the main proposer must see the subagent's report"
    assert "done" in str(result)


# -- task_tool ----------------------------------------------------------------


class _FakeSubagent:
    """Stands in for a spawned subagent: ``invoke`` answers ``result``, or raises ``error``."""

    def __init__(self, result=None, error: Exception | None = None) -> None:
        self._result = result
        self._error = error
        self.released = False
        self.agent_callback_manager = SimpleNamespace(clear=self._clear)

    async def _clear(self) -> None:
        self.released = True

    async def invoke(self, inputs):
        if self._error is not None:
            raise self._error
        return self._result


def _task_tool(subagent: _FakeSubagent) -> ResearchTaskTool:
    async def spawn():
        return subagent

    return ResearchTaskTool({RESEARCH_SUBAGENT_NAME: spawn}, description="Send one.")


def _call(tool: ResearchTaskTool, **inputs) -> str:
    return asyncio.run(tool.invoke(inputs))


@pytest.mark.parametrize(
    ("inputs", "error"),
    [
        ({"subagent_type": RESEARCH_SUBAGENT_NAME}, "Both 'subagent_type' and 'task_description' are required"),
        ({"task_description": "q"}, "Both 'subagent_type' and 'task_description' are required"),
        (
            {"subagent_type": "general-purpose", "task_description": "q"},
            "Subagent type 'general-purpose' is not available through task_tool",
        ),
        (
            {"subagent_type": RESEARCH_SUBAGENT_NAME, "task_description": "q", "resume_task_id": "t1"},
            "'resume_task_id' is supported only for ['browser_agent', 'cua_agent']",
        ),
    ],
)
def test_task_tool_refuses_a_bad_call_with_the_harness_error(inputs, error):
    subagent = _FakeSubagent({"output": "never"})
    with pytest.raises(Exception) as caught:
        _call(_task_tool(subagent), **inputs)
    assert error in str(caught.value)
    assert "182505" in str(caught.value), "the harness's task-tool error code"
    assert not subagent.released, "no subagent is spawned for a refused call"


def test_task_tool_answers_the_report_and_names_an_empty_one():
    for output, answer in (("the report", "the report"), ("", EMPTY_OUTPUT), (None, EMPTY_OUTPUT)):
        subagent = _FakeSubagent({"output": output, "result_type": "answer"})
        assert _call(_task_tool(subagent), subagent_type=RESEARCH_SUBAGENT_NAME, task_description="q") == answer
        assert subagent.released


@pytest.mark.parametrize(
    "subagent",
    [
        lambda: _FakeSubagent({"output": "the model failed", "result_type": "error"}),
        lambda: _FakeSubagent(error=ValueError("the model failed")),
    ],
)
def test_a_failed_subagent_is_reported_once_and_released(subagent):
    subagent = subagent()
    with pytest.raises(Exception) as caught:
        _call(_task_tool(subagent), subagent_type=RESEARCH_SUBAGENT_NAME, task_description="q")
    message = str(caught.value)
    assert f"Subagent {RESEARCH_SUBAGENT_NAME} execution failed: the model failed" in message
    assert message.count("execution failed") == 1, "the error must be wrapped once"
    assert subagent.released, "a failed subagent's rails must still be released"
