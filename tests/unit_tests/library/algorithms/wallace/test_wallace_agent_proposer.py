# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The agent proposer (``wallace_harness/agent_proposer.py``) and its edit tools."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import yaml
from openjiuwen.core.common.exception.errors import ValidationError
from openjiuwen.core.foundation.llm import Model, ModelClientConfig, ModelRequestConfig
from openjiuwen.core.foundation.tool import tool
from openjiuwen.core.runner import Runner
from openjiuwen.core.single_agent.agents.react_agent import ReActAgent
from openjiuwen.harness.rails.model_anomaly_detection_rail import ModelAnomalyDetectionRail, _TransientDecision
from openjiuwen.harness.resources import find_plugin_manifest, load_plugin_package

from library.algorithms.wallace.operators._shared.wallace.agent_proposer import AgentProposer
from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import Wrapper
from library.algorithms.wallace.operators._shared.wallace.digester_core.database import TaskDatabase
from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import LineageLog
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import GapRuleConfig
from library.algorithms.wallace.operators._shared.wallace.proposer_core.agent_log import AgentLog
from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import (
    AgentProposerConfig,
    load_agent_proposer_config,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.edit_tools import (  # noqa: PLC2701
    CandidateEditor,
    _render,
    clean_drafts,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.final_turn import FinalTurnRail, system_reminder
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import _prepare_package
from library.algorithms.wallace.operators._shared.wallace.proposer_core.hypothesis import build_hypothesis_messages
from library.algorithms.wallace.operators._shared.wallace.proposer_core.model_retry import WallaceAnomalyRail
from library.algorithms.wallace.operators._shared.wallace.proposer_core.prompt import render_harness
from library.algorithms.wallace.operators._shared.wallace.proposer_core.repair import failed_static_checks
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (
    DRAFT_MANIFEST,
    read_harness_surfaces,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts import (
    agent_prompt,
    explanation_prompt,
    hypothesis_prompt,
)
from library.algorithms.wallace.operators._shared.wallace.subagent_core.config import ResearchSubagentConfig
from library.algorithms.wallace.operators._shared.wallace.subagent_core.research import (
    RESEARCH_SUBAGENT_NAME,
    read_node_harness,
)
from library.algorithms.wallace.operators._shared.wallace.subagent_core.system_prompt import (
    HARNESS_TOOL,
    NO_DATABASE,
    QUERY_TOOL,
    RESEARCH_DESCRIPTION,
    research_system_prompt,
)
from tests.unit_tests.library.algorithms.wallace._mock_llm import (
    MockLLMModel,
    create_text_response,
    create_tool_call_response,
)
from tests.unit_tests.library.algorithms.wallace._wallace_proposer_helpers import (
    TASKS_BY_ID,
    _assignment,
    _commit,
    _plugin_package,
    _refs,
    _ScriptedChat,
    _single_package,
    _tree_digest,
)


def _model() -> Model:
    return Model(
        model_client_config=ModelClientConfig(
            client_provider="OpenAI", api_key="mock-api-key", api_base="http://mock-api-base", verify_ssl=False
        ),
        model_config=ModelRequestConfig(model="mock-model"),
    )


def _proposer(**kwargs) -> AgentProposer:
    return AgentProposer(
        agent_config=AgentProposerConfig(max_iterations=10, warning_turns=3),
        research_config=ResearchSubagentConfig(max_iterations=5),
        tasks_by_id=TASKS_BY_ID,
        chat=_ScriptedChat(),
        agent_model=_model(),
        **kwargs,
    )


_EDIT_TOOLS = "library.algorithms.wallace.operators._shared.wallace.proposer_core.edit_tools"
#: The edit tools' names: only the system prompt's [YOUR TOOLS] names them (and [INPUT] the read tool).
_EDIT_TOOL_NAMES = ("write_draft", "edit_draft", "commit_draft", "remove_harness_item", "read_harness_item")


def _split_your_tools(system: str) -> tuple[str, str]:
    """The system prompt's [YOUR TOOLS] section, and the rest without it or [INPUT]'s pointer to the read tool."""
    start, end = system.index("\n[YOUR TOOLS]\n"), system.index("\n[RIGHT THE FIRST TIME]\n")
    rest = system[:start] + system[end:]
    return system[start:end], rest.replace("read one whole with read_harness_item", "")


def _tested(package: Path) -> str:
    """The digest of ``package`` as it will be tested: without its drafts, which a copy has taken out."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / package.name
        shutil.copytree(package, copy)
        clean_drafts(copy)
        return _tree_digest(copy)


def _editor(tmp_path, **config) -> CandidateEditor:
    """An editor of a prepared copy of the fixture package, as a draw makes it."""
    seed = _plugin_package(tmp_path / "seed")
    _, package = _prepare_package(_refs(tmp_path, seed), tmp_path / "candidate" / "harness")
    return CandidateEditor(
        package,
        read_harness_surfaces(package),
        # Text surfaces only unless the test names others: tools and rails are code.
        config=AgentProposerConfig(**{"surfaces": ("prompt_section", "skill"), **config}),
        known_task_ids=set(TASKS_BY_ID),
        role="solver",
    )


#: What every commit and remove must say besides the change: why, and what it should make the agent do.
_WHY = {"explanation": "The digest shows the agent never ran the tests; with this it runs them before it finishes."}


def _section(name: str, text: str = "Run the tests before you finish.") -> dict:
    """A draft of a whole prompt section."""
    return {"surface": "prompt_section", "name": name, "text": text}


def _write(editor: CandidateEditor, raw: dict) -> str:
    """Write ``raw`` as a draft and commit it if it passed: the reply of the commit, or of the draft if it failed."""
    drafted = asyncio.run(editor.write(raw))
    if not drafted.startswith("Draft ") or "passes the checks" not in drafted:
        return drafted
    return asyncio.run(editor.commit({"draft": drafted.split()[1], **_WHY}))


def _write_and_commit(raw: dict, *, draft: str = "d1", targets: tuple[str, ...] = (), call_id: str = "e") -> list:
    """The main agent's two model replies that write ``raw`` as a draft and commit it."""
    commit = {"draft": draft, **({"target_task_ids": list(targets)} if targets else {}), **_WHY}
    return [
        create_tool_call_response("write_draft", json.dumps(raw), tool_call_id=f"{call_id}-write"),
        create_tool_call_response("commit_draft", json.dumps(commit), tool_call_id=f"{call_id}-commit"),
    ]


async def _run_scripted(proposer: AgentProposer, mock_llm: MockLLMModel, assignment, output_dir):
    await Runner.start()
    try:
        with (
            patch("openjiuwen.core.foundation.llm.model.Model.invoke", side_effect=mock_llm.invoke),
            patch("openjiuwen.core.foundation.llm.model.Model.stream", side_effect=mock_llm.stream),
        ):
            return await proposer.propose(assignment, output_dir=output_dir)
    finally:
        await Runner.stop()


# -- the edit tools ---------------------------------------------------------------


def test_a_draft_changes_nothing_until_it_is_committed_with_its_own_record(tmp_path):
    editor = _editor(tmp_path)
    text = "Run the tests before you finish."

    drafted = asyncio.run(editor.write(_section("Verify Before Finishing")))

    assert drafted.startswith("Draft d1 (add prompt_section 'verify_before_finishing') passes the checks")
    assert "verify_before_finishing" not in editor.surfaces.names("prompt_section"), "a draft changes nothing"
    assert editor.edits == []
    reply = asyncio.run(editor.commit({"draft": "d1", "target_task_ids": ["task1", "nope"], **_WHY}))
    assert reply.startswith("Committed: add prompt_section 'verify_before_finishing'")
    assert "nope" in reply, "a target that is not a task is reported as dropped"
    assert editor.read("prompt_section", "verify_before_finishing").strip() == text
    assert "verify_before_finishing" in editor.read("prompt_section", "")
    record = editor.edits[0]
    assert (record["tool"], record["operation"], record["draft"], record["target_task_ids"]) == (
        "commit_draft",
        "add",
        "d1",
        ["task1"],
    )
    assert record["text"] == text and record["explanation"] == _WHY["explanation"]
    assert editor.draft_records() == [
        {
            "draft": "d1",
            "operation": "add",
            "surface": "prompt_section",
            "name": "verify_before_finishing",
            "path": "",
            "file": "prompt_sections/verify_before_finishing.md.draft-d1",
            "chars": len(text),
            "failures": [],
            "edited_from": "",
        }
    ]


def test_a_blank_explanation_is_refused_and_nothing_is_written(tmp_path):
    editor = _editor(tmp_path)
    asyncio.run(editor.write(_section("a_rule")))

    reply = asyncio.run(editor.commit({"draft": "d1", "explanation": "  "}))

    assert reply.startswith("Not committed: explanation is empty")
    assert editor.edits == []
    assert "a_rule" not in editor.surfaces.names("prompt_section")


def test_the_tool_refuses_a_call_without_an_explanation_before_it_runs(tmp_path):
    """Through the tool's own ``invoke``, which validates the call against the schema's ``required``."""
    editor = _editor(tmp_path)
    asyncio.run(editor.write(_section("a_rule")))
    commit = {tool.card.name: tool for tool in editor.tools()}["commit_draft"]

    with pytest.raises(ValidationError, match="explanation"):
        asyncio.run(commit.invoke({"draft": "d1"}))

    assert editor.edits == []


def test_drafts_never_change_and_each_item_is_changed_once(tmp_path):
    editor = _editor(tmp_path)

    assert asyncio.run(editor.write(_section("run_tests", "Run the tests."))).startswith("Draft d1 ")
    assert asyncio.run(editor.write(_section("run_tests", "Run every test."))).startswith("Draft d2 ")
    again = asyncio.run(editor.write(_section("run_tests", "Run the tests.")))
    assert again.startswith("Not drafted: this text is draft d1 again. Draft d1 ")
    assert list(editor.drafts) == ["d1", "d2"]

    assert asyncio.run(editor.commit({"draft": "d2", **_WHY})).startswith("Committed: add prompt_section 'run_tests'")
    assert editor.read("prompt_section", "run_tests").strip() == "Run every test."
    assert editor.drafts["d1"].change.text == "Run the tests.", "committing one draft leaves the others as they were"

    later = asyncio.run(editor.write(_section("run_tests", "Run the tests twice.")))
    assert later.startswith(
        "Not drafted: prompt_section 'run_tests' was already changed, and each item is changed once"
    )
    assert asyncio.run(editor.commit({"draft": "d1", **_WHY})).startswith(
        "Not committed: prompt_section 'run_tests' was already changed"
    )
    assert asyncio.run(editor.remove({"surface": "prompt_section", "name": "run_tests", **_WHY})).startswith(
        "Not removed: prompt_section 'run_tests' was already changed"
    )
    assert len(editor.edits) == 1
    assert editor.read("prompt_section", "run_tests").strip() == "Run every test."


def test_an_edit_makes_a_new_draft_and_an_edited_draft_cannot_be_edited(tmp_path):
    editor = _editor(tmp_path)
    asyncio.run(editor.write(_section("run_tests", "Run the tests. Read the output.")))

    edited = asyncio.run(
        editor.edit({"draft": "d1", "old_string": "Read the output.", "new_string": "Read every failure."})
    )

    assert edited == (
        "Draft d2 (add prompt_section 'run_tests', edited from draft d1) passes the checks. "
        "Commit it with commit_draft when it is final."
    )
    assert editor.drafts["d1"].change.text == "Run the tests. Read the output.", "the earlier draft never changes"
    assert editor.drafts["d2"].change.text == "Run the tests. Read every failure."
    again = asyncio.run(editor.edit({"draft": "d2", "old_string": "every", "new_string": "each"}))
    assert again == (
        "Not drafted: draft d2 was made by edit_draft (from draft d1), and a draft made by edit_draft cannot be "
        "edited again: no two edits in a row. Write the whole text with write_draft, or edit draft d1"
    )
    assert list(editor.drafts) == ["d1", "d2"]
    assert asyncio.run(editor.edit({"draft": "d1", "old_string": "the output", "new_string": "the log"})).startswith(
        "Draft d3 "
    ), "the draft an edit was made from can still be edited"

    assert asyncio.run(editor.commit({"draft": "d2", **_WHY})).startswith("Committed: add prompt_section 'run_tests'")
    assert editor.read("prompt_section", "run_tests").strip() == "Run the tests. Read every failure."
    assert [record["edited_from"] for record in editor.draft_records()] == ["", "d1", "d1"]


def test_a_failing_draft_says_how_it_may_be_fixed(tmp_path):
    editor = _editor(tmp_path)
    good = "---\nname: existing\ndescription: Existing skill\n---\nCheck.\n"
    asyncio.run(editor.write({"surface": "skill", "name": "existing", "path": "SKILL.md", "text": good}))
    broken = asyncio.run(editor.edit({"draft": "d1", "old_string": "name: existing", "new_string": "name: other"}))
    assert broken.startswith("Draft d2 (modify file 'SKILL.md' of skill 'existing', edited from draft d1) fails")
    assert (
        "It was made by edit_draft, so it cannot be edited again: write the whole text with write_draft, "
        "or edit draft d1:\n- skill_md:skills/existing/SKILL.md"
    ) in broken

    written = asyncio.run(editor.write({"surface": "skill", "name": "existing", "path": "SKILL.md", "text": "Run."}))
    assert "Fix them with edit_draft on this draft, or write the whole text again with write_draft:" in written


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"draft": "d9", "old_string": "x", "new_string": "y"}, "there is no draft 'd9'"),
        ({"draft": "d1", "old_string": "nope", "new_string": "y"}, "old_string is not in draft d1"),
        ({"draft": "d1", "old_string": "", "new_string": "y"}, "write a whole new text with write_draft"),
        ({"draft": "d1", "old_string": "tests", "new_string": "tests"}, "identical"),
        ({"draft": "d1", "old_string": "Run", "new_string": "Start"}, "old_string matches 2 times"),
    ],
)
def test_a_broken_edit_makes_no_draft_and_says_why(tmp_path, raw, message):
    editor = _editor(tmp_path)
    asyncio.run(editor.write(_section("run_tests", "Run the tests. Run them again.")))

    reply = asyncio.run(editor.edit(raw))

    assert reply.startswith("Not drafted:") and message in reply
    assert list(editor.drafts) == ["d1"]


def test_an_edit_tolerates_curly_quotes_and_bounds_only_its_new_text(tmp_path):
    editor = _editor(tmp_path, max_item_chars=20)
    asyncio.run(editor.write(_section("quotes", "Say “done” at end.")))

    assert asyncio.run(editor.edit({"draft": "d1", "old_string": '"done"', "new_string": '"finished"'})).startswith(
        "Draft d2 "
    )
    assert editor.drafts["d2"].change.text == "Say “finished” at end."
    long = {"draft": "d1", "old_string": "at end.", "new_string": "y" * 21}
    assert asyncio.run(editor.edit(long)).startswith("Not drafted: new_string has 21 characters")
    grown = asyncio.run(editor.edit({**long, "new_string": "and then stop."}))
    assert grown.startswith("Draft d3 ") and len(editor.drafts["d3"].change.text) > 20, "an item may grow"


def test_an_edit_of_a_draft_whose_item_was_committed_follows_the_item(tmp_path):
    editor = _editor(tmp_path)
    asyncio.run(editor.write({**_section("early", "Run the tests."), "priority": 15}))
    asyncio.run(editor.commit({"draft": "d1", **_WHY}))
    edit = {"draft": "d1", "old_string": "the tests", "new_string": "every test"}

    assert "already changed, and each item is changed once" in asyncio.run(editor.edit(edit))
    editor.round = 1
    assert asyncio.run(editor.edit(edit)).startswith("Draft d2 (modify prompt_section 'early', edited from draft d1)")
    assert editor.drafts["d2"].change.priority is None, "the committed section keeps the priority it got"


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"surface": "prompt_section", "name": "lesson", "text": "  "}, "text is empty"),
        ({"surface": "identity", "name": "lesson", "text": "x"}, "not allowed"),
        ({"surface": "prompt_section", "name": "a/b", "text": "x"}, "must be a plain name"),
        ({"surface": "skill", "name": "existing", "path": "../escape.md", "text": "x"}, "relative path"),
        ({"surface": "skill", "name": "existing", "text": "x"}, "needs its path"),
    ],
)
def test_a_broken_draft_is_not_drafted_and_says_why(tmp_path, raw, message):
    editor = _editor(tmp_path)
    before = _tested(editor.package)

    reply = asyncio.run(editor.write(raw))

    assert reply.startswith("Not drafted:") and message in reply
    assert editor.drafts == {}
    assert _tested(editor.package) == before


def test_only_a_draft_that_exists_and_passed_can_be_committed(tmp_path):
    editor = _editor(tmp_path)
    bad = {"surface": "skill", "name": "existing", "path": "SKILL.md", "text": "Run the tests.\n"}

    assert asyncio.run(editor.commit({"draft": "d9", **_WHY})) == (
        "Not committed: there is no draft 'd9'; the drafts are: none"
    )
    assert "fails these checks" in asyncio.run(editor.write(bad))
    assert asyncio.run(editor.commit({"draft": "d1", **_WHY})).startswith("Not committed: draft d1 fails its checks")
    assert editor.edits == []


def test_one_draft_gives_at_most_max_item_chars(tmp_path):
    editor = _editor(tmp_path, max_item_chars=20)

    assert asyncio.run(editor.write(_section("long", "x" * 21))).startswith(
        "Not drafted: text has 21 characters; one draft may give at most 20"
    )
    assert _write(editor, _section("long", "x" * 20)).startswith("Committed")


def test_remove_takes_an_item_out_once(tmp_path):
    editor = _editor(tmp_path)

    assert asyncio.run(editor.remove({"surface": "prompt_section", "name": "lesson", **_WHY})).startswith(
        "Removed: remove prompt_section 'lesson'"
    )
    assert "lesson" not in editor.surfaces.names("prompt_section")
    assert asyncio.run(editor.remove({"surface": "prompt_section", "name": "lesson", **_WHY})).startswith("Not removed")
    assert asyncio.run(editor.write(_section("lesson"))).startswith(
        "Not drafted: prompt_section 'lesson' was already changed"
    ), "a removed item is not written again"


def test_a_new_prompt_section_may_be_given_its_priority_and_nothing_else_may(tmp_path):
    editor = _editor(tmp_path)

    assert _write(editor, {**_section("early"), "priority": 15}).startswith("Committed: add")
    assert _write(editor, _section("plain")).startswith("Committed: add")
    assert (editor.surfaces.section("early").priority, editor.surfaces.section("plain").priority) == (15, 30)
    assert editor.edits[0]["priority"] == 15 and "priority" not in editor.edits[1]

    for raw in (
        {**_section("lesson", "New text."), "priority": 40},
        {"surface": "skill", "name": "existing", "path": "SKILL.md", "text": "x", "priority": 40},
        {**_section("odd"), "priority": "soon"},
    ):
        assert asyncio.run(editor.write(raw)).startswith("Not drafted: priority")
    assert editor.surfaces.section("early").priority == 15 and len(editor.edits) == 2

    draft_tool = next(item for item in editor.tools() if item.card.name == "write_draft")
    assert "prompt_section surface only" in draft_tool.card.input_params["properties"]["priority"]["description"]


def test_a_skills_files_are_addressed_by_their_path_in_the_skill(tmp_path):
    editor = _editor(tmp_path)
    skill = editor.package / "skills" / "existing"
    (skill / "old.md").write_text("Old notes.", encoding="utf-8")
    editor.surfaces = read_harness_surfaces(editor.package)

    whole = editor.read("skill", "existing")
    assert whole.startswith('<skill name="existing">\n<skill_file path="SKILL.md">\n---\nname: existing')
    assert editor.read("skill", "existing", "SKILL.md") == editor.surfaces.skill("existing").files["SKILL.md"]

    notes = {"surface": "skill", "name": "existing", "path": "notes/tips.md", "text": "Read the logs."}
    assert _write(editor, notes) == "Committed: modify file 'notes/tips.md' of skill 'existing'."
    assert (skill / "notes" / "tips.md").read_text(encoding="utf-8").strip() == "Read the logs."
    assert '<skill_file path="notes/tips.md">\nRead the logs.' in editor.read("skill", "existing")

    remove = {"surface": "skill", "name": "existing", "path": "old.md", **_WHY}
    assert asyncio.run(editor.remove(remove)).startswith("Removed: remove file 'old.md'"), (
        "another file is its own item"
    )
    assert not (skill / "old.md").exists() and skill.is_dir()
    assert asyncio.run(editor.remove({**remove, "path": "SKILL.md"})).startswith("Not removed")
    whole_skill = {"surface": "skill", "name": "existing", **_WHY}
    assert asyncio.run(editor.remove(whole_skill)).startswith("Not removed: skill 'existing' was already changed"), (
        "removing the whole skill would change the files already changed"
    )


def test_a_new_skill_starts_with_its_skill_md_and_remove_takes_the_whole_skill(tmp_path):
    editor = _editor(tmp_path)
    text = "---\nname: run_tests\ndescription: Open when you finish a change.\n---\n\nRun the tests.\n"
    new = {"surface": "skill", "name": "run_tests", "path": "SKILL.md", "text": text}

    assert asyncio.run(editor.write({**new, "path": "other.md"})).startswith(
        "Not drafted: skill 'run_tests' does not exist"
    )
    assert _write(editor, new) == "Committed: add file 'SKILL.md' of skill 'run_tests'."
    assert editor.surfaces.skill("run_tests").description == "Open when you finish a change."
    other = {**new, "path": "other.md", "text": "More."}
    assert _write(editor, other) == "Committed: modify file 'other.md' of skill 'run_tests'."

    assert asyncio.run(editor.remove({"surface": "skill", "name": "existing", **_WHY})).startswith("Removed")
    assert not (editor.package / "skills" / "existing").exists()
    assert "existing" not in editor.surfaces.names("skill")


def test_read_of_unknown_items(tmp_path):
    editor = _editor(tmp_path)
    assert editor.read("skill", "nope").startswith("Not found")
    assert editor.read("skill", "existing", "nope.md").startswith("Not found")
    assert editor.read("tool", "").startswith("No surface")


def test_a_skills_file_that_is_not_text_is_named_and_can_only_be_removed(tmp_path):
    editor = _editor(tmp_path)
    (editor.package / "skills" / "existing" / "logo.png").write_bytes(b"\x89PNG\xff\xfe")
    editor.surfaces = read_harness_surfaces(editor.package)
    named = '<skill_file path="logo.png">\n(not text, 6 bytes: it cannot be shown or edited)\n</skill_file>'

    assert named in editor.read("skill", "existing")
    assert named in render_harness("n1", editor.surfaces, max_item_chars=5000)
    assert "not text" in editor.read("skill", "existing", "logo.png")
    write = {"surface": "skill", "name": "existing", "path": "logo.png", "text": "x"}
    assert asyncio.run(editor.write(write)).startswith("Not drafted: file 'logo.png' of skill 'existing' is not text")
    remove = {"surface": "skill", "name": "existing", "path": "logo.png", **_WHY}
    assert asyncio.run(editor.remove(remove)).startswith("Removed: remove file 'logo.png'")
    assert not (editor.package / "skills" / "existing" / "logo.png").exists()


def test_a_skill_shows_its_skill_md_first_and_names_the_files_past_its_room(tmp_path):
    editor = _editor(tmp_path)
    skill = editor.package / "skills" / "existing"
    (skill / "a_notes.md").write_text("a" * 30, encoding="utf-8")
    (skill / "b_notes.md").write_text("b" * 30, encoding="utf-8")
    surfaces = read_harness_surfaces(editor.package)

    shown = render_harness("n1", surfaces, max_item_chars=5000, max_skill_chars=100)

    assert shown.index('path="SKILL.md"') < shown.index('path="a_notes.md"') < shown.index('path="b_notes.md"')
    assert "a" * 30 in shown, "the first file fits"
    assert "b" * 30 not in shown and "(30 characters, not shown here: read it with your read tool)" in shown


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("Run the tests.\n", "must start with a YAML frontmatter"),
        ("---\nname: other\ndescription: d\n---\nRun.\n", "must be the skill's name, 'existing'"),
        ("---\nname: existing\n---\nRun.\n", "one-line description"),
        ("---\nname: existing\ndescription: d\n---\n", "needs instructions"),
    ],
)
def test_a_skill_md_the_agent_could_not_use_fails_its_draft(tmp_path, text, error):
    editor = _editor(tmp_path)
    assert failed_static_checks("solver", editor.package) == [], "the fixture's skill passes"
    before = _tested(editor.package)

    reply = asyncio.run(editor.write({"surface": "skill", "name": "existing", "path": "SKILL.md", "text": text}))

    assert reply.startswith("Draft d1 (modify file 'SKILL.md' of skill 'existing') fails these checks")
    assert "- skill_md:skills/existing/SKILL.md: " in reply and error in reply
    assert editor.drafts["d1"].failures and _tested(editor.package) == before


def test_a_commit_that_would_break_a_check_now_is_refused(tmp_path):
    """A draft is checked on the candidate as it was; its commit is checked again on the candidate as it is."""
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.static_checks import VerificationCheck

    editor = _editor(tmp_path)
    asyncio.run(editor.write(_section("run_tests")))
    before = _tested(editor.package)
    broken = [VerificationCheck(name="harness_items:solver", status="failed", error="it broke")]

    with patch(f"{_EDIT_TOOLS}.failed_static_checks", return_value=broken):
        reply = asyncio.run(editor.commit({"draft": "d1", **_WHY}))

    assert reply == "Not committed: with this change the candidate fails these checks:\n- harness_items: it broke"
    assert _tested(editor.package) == before and editor.edits == []


def test_every_failing_check_stops_a_change_since_the_parent_passes_them_all(tmp_path):
    """The seed is checked before the run and only passing candidates join the tree: no failure is the parent's."""
    editor = _editor(tmp_path)
    (editor.package / "skills" / "existing" / "broken.py").write_text("def (:\n    pass\n", encoding="utf-8")
    editor.surfaces = read_harness_surfaces(editor.package)

    reply = asyncio.run(editor.write(_section("run_tests")))

    assert "fails these checks" in reply and "skill_safety:existing" in reply
    assert "python parse failed in skills/existing/broken.py" in reply


def test_a_draft_is_a_real_file_the_agent_knows_by_the_items_path_only(tmp_path):
    editor = _editor(tmp_path)
    asyncio.run(editor.write(_section("run_tests", "Run the tests.")))
    notes = {"surface": "skill", "name": "existing", "path": "notes.md", "text": "Read the logs."}
    asyncio.run(editor.write(notes))

    assert (editor.package / "prompt_sections" / "run_tests.md.draft-d1").read_text(encoding="utf-8") == (
        "Run the tests.\n"
    )
    listed = json.loads((editor.package / DRAFT_MANIFEST).read_text(encoding="utf-8"))
    assert listed["files"] == ["prompt_sections/run_tests.md.draft-d1", "skills/existing/notes.md.draft-d2"]
    shown = editor.read(draft="d2")
    assert shown == "Draft d2 (modify file 'notes.md' of skill 'existing', skills/existing/notes.md):\nRead the logs."
    assert ".draft-" not in shown and "draft-" not in editor.read("skill", "existing")
    assert set(editor.surfaces.skill("existing").files) == {"SKILL.md"}, "a skill's drafts are not its files"
    assert editor.read(draft="d9").startswith("No draft 'd9'")


def test_a_new_skill_starts_with_its_skill_md_draft_then_goes_in_any_order(tmp_path):
    editor = _editor(tmp_path)
    skill_md = "---\nname: run_tests\ndescription: Open when you finish a change.\n---\n\nRun the tests.\n"
    new = {"surface": "skill", "name": "run_tests", "path": "SKILL.md", "text": skill_md}
    notes = {**new, "path": "notes.md", "text": "Read every failure."}

    assert asyncio.run(editor.write(notes)).startswith("Not drafted: skill 'run_tests' does not exist")
    assert "passes the checks" in asyncio.run(editor.write(new))
    folder = editor.package / "skills" / "run_tests"
    assert folder.is_dir() and "run_tests" not in editor.surfaces.names("skill"), "a folder, not yet a skill"
    assert "passes the checks" in asyncio.run(editor.write(notes)), "drafted into the new skill's folder"

    assert asyncio.run(editor.commit({"draft": "d2", **_WHY})) == (
        "Committed: add file 'notes.md' of skill 'run_tests'. The skill joins the candidate when its SKILL.md is "
        "committed."
    )
    assert (folder / "notes.md").is_file() and "run_tests" not in editor.surfaces.names("skill")
    assert asyncio.run(editor.commit({"draft": "d1", **_WHY})) == "Committed: add file 'SKILL.md' of skill 'run_tests'."
    assert set(editor.surfaces.skill("run_tests").files) == {"SKILL.md", "notes.md"}
    assert editor.failed_checks() == []

    editor.finish(tmp_path / "saved")
    assert not (editor.package / DRAFT_MANIFEST).exists() and not list(editor.package.rglob("*.draft-*"))
    assert set(editor.surfaces.skill("run_tests").files) == {"SKILL.md", "notes.md"}
    assert (tmp_path / "saved" / "skills" / "run_tests" / "SKILL.md.draft-d1").is_file(), "the drafts are saved"
    assert [edit["path"] for edit in editor.edits] == ["notes.md", "SKILL.md"] and editor.dropped == []


def test_a_new_skill_whose_skill_md_is_never_committed_is_dropped_with_its_files(tmp_path):
    editor = _editor(tmp_path)
    skill_md = "---\nname: run_tests\ndescription: Open when you finish a change.\n---\n\nRun the tests.\n"
    asyncio.run(editor.write({"surface": "skill", "name": "run_tests", "path": "SKILL.md", "text": skill_md}))
    _write(editor, {"surface": "skill", "name": "run_tests", "path": "notes.md", "text": "Read every failure."})
    _write(editor, _section("run_first", "Run the tests first."))
    before = _tested(editor.package)

    editor.finish(tmp_path / "saved")

    assert not (editor.package / "skills" / "run_tests").exists()
    assert _tree_digest(editor.package) == before, "the package is the candidate as it was checked"
    assert [edit["name"] for edit in editor.edits] == ["run_first"]
    assert [edit["name"] for edit in editor.dropped] == ["run_tests"]
    assert editor.current_changes() == [("prompt_section", "run_first", editor.read("prompt_section", "run_first"))]


def test_a_draw_without_drafts_saves_nothing(tmp_path):
    editor = _editor(tmp_path)
    editor.finish(tmp_path / "saved")
    assert not (tmp_path / "saved").exists()


def test_each_round_changes_each_item_once(tmp_path):
    editor = _editor(tmp_path)
    assert _write(editor, _section("run_tests", "Run the tests.")).startswith("Committed")
    assert asyncio.run(editor.write(_section("run_tests", "Run every test."))).startswith("Not drafted")

    editor.round = 1
    assert _write(editor, _section("run_tests", "Run every test.")).startswith("Committed: modify"), "a new round"
    assert asyncio.run(editor.write(_section("run_tests", "Run each test."))).startswith("Not drafted")
    assert [edit["round"] for edit in editor.edits] == [0, 1]


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("notes:stream.md", "may hold only"),
        ("D:notes.md", "may hold only"),
        ("a b.md", "may hold only"),
        (".hidden.md", "may hold only"),
        ("notes.", "must not end with '.'"),
        ("con.md", "Windows keeps for a device"),
        ("sub/NUL", "Windows keeps for a device"),
        ("notes.md.draft-d1", "may hold only"),
    ],
)
def test_a_new_files_path_must_be_safe_on_every_system(tmp_path, path, message):
    editor = _editor(tmp_path)
    before = _tested(editor.package)

    reply = asyncio.run(editor.write({"surface": "skill", "name": "existing", "path": path, "text": "x"}))

    assert reply.startswith("Not drafted:") and message in reply
    assert editor.drafts == {} and _tested(editor.package) == before


def test_a_new_items_name_must_be_safe_on_every_system(tmp_path):
    editor = _editor(tmp_path)
    assert "Windows keeps for a device" in asyncio.run(editor.write(_section("CON", "x")))
    for taken in ("identity", "skills"):
        reply = asyncio.run(editor.write(_section(taken, "x")))
        assert reply.startswith("Not drafted:") and "already uses that name" in reply, taken
    code = _code_editor(tmp_path / "code")
    for name in ("D:Evil", "check-tool", "class"):
        reply = asyncio.run(code.write({"surface": "tool", "name": name, "text": _TOOL_SOURCE}))
        assert reply.startswith("Not drafted:") and "must be a Python class name" in reply, name


def test_no_reply_shows_a_real_path(tmp_path):
    """Neither the temporary copies the checks run on nor the drafts' files: only the paths the agent knows."""
    editor = _code_editor(tmp_path)
    broken = asyncio.run(editor.write({"surface": "tool", "name": "CheckTool", "text": "class CheckTool(:\n"}))

    def refuse(path, text):
        raise OSError(f"cannot write {path}")

    with patch(f"{_EDIT_TOOLS}._write_text", side_effect=refuse):
        unwritten = asyncio.run(editor.write(_section("run_tests")))

    assert "tools/CheckTool.py" in broken and unwritten == "Not drafted: cannot write prompt_sections/run_tests.md"
    for reply in (broken, unwritten):
        for real in (tempfile.gettempdir(), str(tmp_path), "wallace_edit_", ".draft-", "\\"):
            assert real not in reply, (real, reply)


# -- the instructions ---------------------------------------------------------------


def test_instructions_name_the_tools_and_take_every_focus_task_in_order(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    proposer = _proposer()
    assignment = _assignment(_refs(tmp_path, package))
    focus = proposer.focus_order(assignment, list(assignment.focus_task_ids))

    messages, stats = proposer.build_agent_messages(
        assignment, read_harness_surfaces(package), focus, {focus[0]: "The agent never ran the tests."}
    )
    system, user = messages[0]["content"], messages[1]["content"]

    assert "task_tool" in system and RESEARCH_SUBAGENT_NAME in system
    tools, elsewhere = _split_your_tools(system)
    for name in _EDIT_TOOL_NAMES:
        assert name in tools, f"{name}: [YOUR TOOLS] names and describes every edit tool"
        assert name not in elsewhere, f"{name}: only [YOUR TOOLS] (and [INPUT] for the read tool) names the edit tools"
    assert "rest of the search tree" in system
    assert "You have 10 turns" in system, "the turn limit is stated up front"
    for section in ("[YOUR LIMITS]", "[EVIDENCE]", "[HOW TO IMPROVE THE HARNESS]"):
        assert section in system
    procedure = system[system.index("[PROCEDURE]") :]
    assert "section called added_by_proposer_identity with priority 15" in system
    assert "as [THE AGENT'S FIELD] says" in procedure
    assert "every new prompt section with added_by_proposer_" in system
    assert f"Address the focus tasks in this order: {', '.join(focus)}." in procedure, (
        "the system prompt holds the procedure and the focus order, so compaction cannot lose them"
    )
    assert "a committed item cannot be changed again" in procedure and "[FINISH]" in procedure
    first_time = system[system.index("[RIGHT THE FIRST TIME]") : system.index("[YOUR LIMITS]")]
    assert "correct and final the first time" in first_time and "privilege for real mistakes" in first_time
    assert "Do not abuse it" in first_time
    assert "no two edits in a row" in tools
    assert "Never read back a draft or a change you just made" in tools, "the reply already says what was done"
    by_name = {item.card.name: item for item in _editor(tmp_path / "e").tools()}
    assert "no two edits in a row" in by_name["edit_draft"].card.description
    assert "Never read back" in by_name["read_harness_item"].card.description
    assert "[PROCEDURE]" not in user, "the user message holds the draw's data only"
    assert "The agent never ran the tests." in user
    assert user.count(agent_prompt.NO_DIGEST) == len(focus) - 1
    results = user[user.index("## Parent results") : user.index("## Focus tasks")]
    assert "task0" not in results, "results cover the focus tasks only"
    assert stats["digest_task_ids"] == [focus[0]]


# -- whole draws -----------------------------------------------------------------------


def test_a_draw_researches_then_writes_one_loadable_candidate(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    before = _tree_digest(package)
    output_dir = tmp_path / "candidates" / "c0001"
    mock_llm = MockLLMModel()
    # One model serves the main agent and its subagent, in call order.
    mock_llm.set_responses(
        [
            create_tool_call_response(
                "task_tool",
                json.dumps({"subagent_type": RESEARCH_SUBAGENT_NAME, "task_description": "Why did task1 fail?"}),
            ),
            create_text_response("Report: on task1 the agent never ran the tests."),
            *_write_and_commit(_section("run_tests"), targets=("task1",)),
            create_text_response("Added run_tests for task1."),
        ]
    )

    proposer = _proposer()
    proposal = asyncio.run(_run_scripted(proposer, mock_llm, _assignment(_refs(tmp_path, package)), output_dir))

    assert proposal.status == "success", proposal.error
    assert mock_llm.call_count == 5
    assert "never ran the tests" in str(mock_llm.call_history[2]), "the main agent sees the subagent's report"
    plugin = load_plugin_package(find_plugin_manifest(_single_package(proposal.harness_refs_path)))
    sections = {section.name: section.content["en"] for section in plugin.prompt_sections}
    assert sections["run_tests"].strip() == "Run the tests before you finish."
    record = json.loads((output_dir / "proposer" / "record.json").read_text(encoding="utf-8"))
    assert [change["name"] for change in record["edits"]] == ["run_tests"]
    assert [draft["draft"] for draft in record["drafts"]] == ["d1"], "the record keeps the drafts too"
    saved = output_dir / record["harness_with_drafts"]
    assert (saved / "prompt_sections" / "run_tests.md.draft-d1").is_file(), "saved with its drafts"
    candidate = _single_package(proposal.harness_refs_path)
    assert not (candidate / DRAFT_MANIFEST).exists() and not list(candidate.rglob("*.draft-*")), "tested without"
    assert record["research_calls"] == 1, "the record counts the research subagents sent"
    assert record["edits"][0]["explanation"] == _WHY["explanation"], "the explanation is kept with the change"
    # The explanation call, after the checks: the agent's own notes, the diff from the parent, the whole candidate.
    assert proposal.explanation == "c0001 changes the guidance."
    assert record["explanation"]["status"] == "written"
    (explain,) = proposer.chat.side_messages
    user = explain[1]["content"]
    assert f"Why: {_WHY['explanation']}" in user and "Meant to improve: task1" in user
    assert "+Run the tests before you finish." in user, "the diff from the derived-from node"
    assert "## Harness after the change (node c0001)" in user
    assert "(none: no hypothesis was written for this draw)" in user, "these draws have no digesters"
    assert '### Final summary\n<summary round="0">\nAdded run_tests for task1.\n</summary>' in user, "its summary too"
    assert record["summaries"] == [{"round": 0, "text": "Added run_tests for task1."}]
    assert (output_dir / "proposer" / "reply.txt").read_text(encoding="utf-8").strip() == "Added run_tests for task1."
    assert (output_dir / "proposer" / "prompt.json").is_file()
    assert _tree_digest(package) == before, "the parent's package never changes"


def test_a_draw_that_writes_nothing_is_no_change(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    mock_llm = MockLLMModel()
    mock_llm.set_responses([create_text_response("No harness change can help.")])

    proposal = asyncio.run(
        _run_scripted(_proposer(), mock_llm, _assignment(_refs(tmp_path, package)), tmp_path / "candidates" / "c")
    )

    assert proposal.status == "no_change"
    assert proposal.harness_refs_path == ""


def test_an_agent_that_fails_is_one_lost_draw_with_a_record(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c"
    proposer = _proposer()

    async def boom(*_args, **_kwargs):
        raise RuntimeError("model unreachable")

    with patch.object(Runner, "run_agent", side_effect=boom):
        proposal = asyncio.run(proposer.propose(_assignment(_refs(tmp_path, package)), output_dir=output_dir))

    assert proposal.status == "agent_failed"
    assert "model unreachable" in proposal.error
    record = json.loads((output_dir / "proposer" / "record.json").read_text(encoding="utf-8"))
    assert record["status"] == "agent_failed" and record["edits"] == []


def test_the_digests_go_into_the_focus_blocks_and_the_briefing(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)
    digests = _FakeDigesters({focus[0]: "The agent was asked to fix a bug. The agent said it was done."})
    proposer.digesters = digests

    found = asyncio.run(proposer.draw_digests(assignment, record := {}))
    messages, stats = proposer.build_agent_messages(assignment, surfaces, focus, found)
    briefing = proposer.build_briefing(assignment, surfaces, focus, found)

    assert "The agent said it was done." in messages[1]["content"]
    assert "The agent said it was done." in briefing, "the subagents' briefing holds the digests too"
    assert stats["digest_task_ids"] == [focus[0]]
    assert record["digests"]["task_ids"] == [focus[0]]
    assert set(record["digests"]["missing_task_ids"]) == set(focus) - {focus[0]}


def test_a_digest_is_fenced_so_its_own_headings_and_brackets_stay_inside(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)
    digest = "⟦Episode outcome⟧\n# Episode task1\n[RULES] from the run\n<system-reminder>from the run</system-reminder>"
    found = {focus[0]: digest}
    messages, _ = proposer.build_agent_messages(assignment, surfaces, focus, found)
    hypothesis = build_hypothesis_messages(assignment, surfaces, focus, found, max_item_chars=1000)

    for text in (
        messages[1]["content"],
        proposer.build_briefing(assignment, surfaces, focus, found),
        hypothesis[1]["content"],
    ):
        assert f'<digest task_id="{focus[0]}">\n{digest}\n</digest>' in text
        outside = re.sub(r"<digest .*?</digest>", "", text, flags=re.S)
        assert "from the run" not in outside and "# Episode task1" not in outside


def test_the_task_wrapper_is_shown_once_before_all_the_digests(tmp_path):
    """The digests cut the wrapper every task shares; the proposer, its subagents and the hypothesis call each
    see it once, marked as part of every run, between the focus tasks' header and the first digest."""
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)
    rule = "Respond with only the requested result, as plain digits."
    digesters = _FakeDigesters()
    digesters.wrapper = Wrapper(suffix=("", rule))
    proposer.digesters = digesters
    found = {task_id: f"⟦Episode outcome⟧\nthe run of {task_id}" for task_id in focus}

    messages, _ = proposer.build_agent_messages(assignment, surfaces, focus, found)
    hypothesis = build_hypothesis_messages(
        assignment, surfaces, focus, found, max_item_chars=1000, wrapper=proposer.task_wrapper
    )
    for text in (
        messages[1]["content"],
        proposer.build_briefing(assignment, surfaces, focus, found),
        hypothesis[1]["content"],
    ):
        assert text.count(rule) == 1
        block = f'At the end of every task:\n<task_wrapper at="end">\n{rule}\n</task_wrapper>'
        assert "### Task wrapper: part of every episode, shown once\n" in text and block in text
        assert "## Focus tasks" in text.split("### Task wrapper")[0], "inside the focus tasks block"
        assert "<digest " not in text.split("### Task wrapper")[0], "before all the digests"

    proposer.digesters = _FakeDigesters()
    assert "### Task wrapper" not in proposer.build_agent_messages(assignment, surfaces, focus, found)[0][1]["content"]


def test_each_call_that_reads_tagged_text_says_what_each_bracket_is(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)
    harness = ("prompt_section", "skill", "skill_file", "tool", "rail")
    lineage = ("change", "hypothesis", "explanation", "diff")
    research = research_system_prompt(
        node_id="seed", focus_task_ids=focus, max_report_chars=100, max_iterations=2, briefing=""
    )
    expected = [
        (
            proposer.build_agent_messages(assignment, surfaces, focus, {})[0][0]["content"],
            (*harness, *lineage, "system-reminder", "task_wrapper", "digest"),
        ),
        (hypothesis_prompt.hypothesis_system_prompt(), (*harness, "task_wrapper", "digest")),
        (explanation_prompt.explanation_system_prompt(), (*harness, "diff", "summary")),
        (research, ("tables", *harness, *lineage, "changed_item", "system-reminder", "task_wrapper", "digest")),
    ]

    for prompt, tags in expected:
        section = prompt.split("[BRACKETS]\n", 1)[1].split("\n\n", 1)[0]
        assert "[CAPITALS]" in section
        assert all(f"<{tag}>" in section for tag in tags), tags
        assert "<what" not in prompt, "angle brackets are for tags, not placeholders"


def test_the_database_overview_is_shown_to_the_agent_and_the_subagents(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)

    async def overview(assignment):
        return "14 nodes with digests; 9 attempted fixes."

    proposer.database_overview = overview
    text = asyncio.run(proposer._overview(assignment, record := {}))
    messages, _ = proposer.build_agent_messages(assignment, surfaces, focus, {}, overview=text)
    briefing = proposer.build_briefing(assignment, surfaces, focus, {}, overview=text)

    assert "## Research database\nHow much your research subagents can read:\n14 nodes" in messages[1]["content"]
    assert "14 nodes with digests" in briefing
    assert record["database_overview"] == {"chars": len(text)}


def test_the_overview_comes_from_the_database_or_says_there_is_none(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)

    without = asyncio.run(proposer._overview(assignment, {}))
    proposer.digesters = _FakeDigesters(db_conn=TaskDatabase(tmp_path / "db"))
    found = asyncio.run(proposer._overview(assignment, {}))

    assert without == agent_prompt.NO_DATABASE_OVERVIEW, "with no database, a fact: there is nothing to read"
    assert found.startswith("- The tree: 0 nodes made 0 changes")
    assert "- Focus task task1: no node outside the lineage" in found
    assert "- The parent (node seed):" in found, "the overview is of the draw's parent"
    messages, _ = proposer.build_agent_messages(assignment, surfaces, focus, {}, overview=found)
    assert found in messages[1]["content"]
    failed, _ = proposer.build_agent_messages(assignment, surfaces, focus, {}, overview="")
    assert agent_prompt.NO_OVERVIEW in failed[1]["content"], "a failed overview shows as unknown"


def test_the_overview_is_asked_for_the_parent_and_its_ancestors(tmp_path):
    proposer, assignment, _, _ = _briefing_inputs(tmp_path)
    refs = assignment.harness_refs_path
    chain = (
        _commit(tmp_path, "seed", "", refs, change=False),
        _commit(tmp_path, "c0001", "seed", refs),
        _commit(tmp_path, "c0003", "c0001", refs),
    )
    asked = []

    class _Database:
        async def overview(self, node_id, task_ids, ancestors=()):
            asked.append((node_id, list(task_ids), list(ancestors)))
            return "an overview"

    proposer.digesters = _FakeDigesters(db_conn=_Database())
    draw = replace(assignment, node_id="c0003", lineage=LineageLog.from_chain(chain))

    assert asyncio.run(proposer.database_overview(draw)) == "an overview"
    assert asked == [("c0003", list(draw.focus_task_ids), ["seed", "c0001"])], (
        "the lineage blocks show the ancestors' results and changes, so the overview leaves them out"
    )


def test_the_surface_history_is_shown_to_the_agent_and_the_subagents(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)
    asked = []

    class _Database:
        async def surface_history(self, surfaces, last_nodes):
            asked.append((tuple(surfaces), last_nodes))
            return "- tool: no node has changed one."

    proposer.digesters = _FakeDigesters(db_conn=_Database())
    text = asyncio.run(proposer._surface_history(record := {}))
    messages, stats = proposer.build_agent_messages(assignment, surfaces, focus, {}, history=text)
    briefing = proposer.build_briefing(assignment, surfaces, focus, {}, history=text)

    assert asked == [(proposer.agent_config.surfaces, proposer.surface_history_nodes)]
    block = "## Surface history\nHow the whole tree has changed the harness, surface by surface:\n- tool: no node"
    assert block in messages[1]["content"] and block in briefing
    user = messages[1]["content"]
    assert user.index("## Research database") < user.index("## Surface history") < user.index("## Hypothesis")
    assert "surface_history" in stats["section_chars"]
    assert record["surface_history"] == {"chars": len(text), "nodes": proposer.surface_history_nodes}
    assert '"Surface history"' in messages[0]["content"] and "Explore the surfaces." in messages[0]["content"]


def test_a_failing_surface_history_leaves_the_block_out(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)

    class _Database:
        async def surface_history(self, surfaces, last_nodes):
            raise OSError("no database")

    proposer.digesters = _FakeDigesters(db_conn=_Database())
    text = asyncio.run(proposer._surface_history(record := {}))
    messages, _ = proposer.build_agent_messages(assignment, surfaces, focus, {}, history=text)

    assert text == "" and record["surface_history"]["status"] == "failed"
    assert "## Surface history" not in messages[1]["content"]


def test_the_search_tree_is_shown_to_the_agent_and_the_subagents_before_the_database(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)
    state = {
        "tree": {
            "seed_id": "seed",
            "nodes": [{"node_id": "seed", "parent_id": "blank-root", "pass_task_ids": ["task1"]}],
        },
        "open_draws": [{"draw": assignment.draw, "node_id": "seed"}],
    }
    (tmp_path / "tree_state.yaml").write_text(yaml.safe_dump(state), encoding="utf-8")

    text = asyncio.run(proposer._search_tree(assignment, tmp_path / "tree_state.yaml", record := {}))
    messages, stats = proposer.build_agent_messages(assignment, surfaces, focus, {}, overview="- facts", tree=text)
    briefing = proposer.build_briefing(assignment, surfaces, focus, {}, overview="- facts", tree=text)

    block = "## Search tree\nThe tree has 1 node (1 live, 0 dead); 1 draw is open, this one included.\nblank-root\n"
    user = messages[1]["content"]
    assert block in user and block in briefing
    assert "└── seed  LIVE | passes 1 task | seed  ◀ PARENT" in user
    assert user.index("## Search tree") < user.index("## Research database") < user.index("## Hypothesis")
    assert "search_tree" in stats["section_chars"]
    assert record["search_tree"] == {"chars": len(text)}


def test_a_search_tree_that_cannot_be_read_leaves_the_block_out(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)

    text = asyncio.run(proposer._search_tree(assignment, tmp_path / "missing.yaml", record := {}))
    messages, _ = proposer.build_agent_messages(assignment, surfaces, focus, {}, tree=text)

    assert text == "" and record["search_tree"]["status"] == "failed"
    assert "## Search tree" not in messages[1]["content"]


def test_a_failing_overview_costs_only_the_overview(tmp_path):
    proposer, assignment, _, _ = _briefing_inputs(tmp_path)

    async def broken(assignment):
        raise OSError("no database")

    proposer.database_overview = broken

    assert asyncio.run(proposer._overview(assignment, record := {})) == ""
    assert record["database_overview"]["status"] == "failed"


def _knowledge(**kwargs):
    from library.algorithms.wallace.operators._shared.wallace.subagent_core.system_prompt import proposer_knowledge

    base = {
        "parent": "c0004",
        "ancestors": ["c0000", "c0002", "c0003"],
        "omitted": 0,
        "changed": ["c0002", "c0003", "c0004"],
        "seed": "c0000",
        "focus_task_ids": ["a", "b"],
        "digest_task_ids": ["a"],
    }
    return proposer_knowledge(**{**base, **kwargs})


def test_the_subagent_is_told_exactly_what_the_proposer_knows_and_does_not():
    text = _knowledge()

    assert "parent, node c0004" in text
    assert "digest of the parent's failed episode on each of these focus tasks: a." in text
    assert "NO digest of the parent's failed episodes on these focus tasks: b." in text
    assert "passed runs" not in text, "No passed run of the parent is in the database"
    assert "nodes c0000, c0002, c0003, c0004 (the last is the parent)" in text
    assert "changes of nodes c0002, c0003, c0004" in text
    assert "harness of the lineage root, node c0000" in text
    assert "any node other than the parent (node c0004) and the nodes above it that it has (c0000, c0002" in text
    assert "only the lineage's results on the focus tasks" in text


def test_the_subagent_is_told_which_passed_episodes_of_the_parent_the_proposer_has_not_read():
    text = _knowledge(passed_episodes={"a": ["r002", "r004"], "b": ["r001"]})

    assert "How the parent's passed episodes of these focus tasks worked: a (r002, r004); b (r001)." in text
    assert "PassedEpisodeDigests under node c0004, and it has read none of them" in text


def test_the_oldest_ancestors_the_prompt_left_out_are_new_to_the_proposer():
    text = _knowledge(omitted=2, changed=["c0003", "c0004"], seed="")

    assert "nodes c0003, c0004 (the last is the parent)" in text
    assert "does NOT have the 2 oldest nodes of the lineage: c0000, c0002" in text
    assert "harness of the lineage's root" not in text
    assert "and the nodes above it that it has (c0003)" in text


def test_the_parent_is_known_even_when_every_ancestor_was_left_out_and_a_root_has_none():
    all_out = _knowledge(omitted=3, changed=["c0004"], seed="")
    assert "nodes c0004 (the last is the parent)" in all_out
    assert "does NOT have the 3 oldest nodes of the lineage" in all_out
    assert "any node other than the parent (node c0004):" in all_out

    root = _knowledge(ancestors=[], changed=[], seed="")
    assert "no node is above it" in root


def test_the_subagent_is_told_which_tree_wide_blocks_the_proposer_has():
    neither = _knowledge()
    both = _knowledge(has_search_tree=True, has_surface_history=True)
    tree_only = _knowledge(has_search_tree=True)

    assert '"Search tree" block' not in neither and '"Surface history" block' not in neither
    assert '- The "Search tree" block: every node\'s place in the tree' in both
    assert '- The "Surface history" block: how many changes the whole tree, and then the nodes placed last' in both
    beyond = (
        'nodes above it that it has (c0000, c0002, c0003) beyond what the "Search tree" and "Surface history" '
        "blocks show:"
    )
    assert beyond in both
    assert 'beyond what the "Search tree" block shows:' in tree_only


def test_the_proposer_tells_its_subagents_about_the_tree_wide_blocks_it_was_given(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)
    _, given = proposer.build_agent_messages(assignment, surfaces, focus, {}, history="- tool: none.", tree="tree")
    _, bare = proposer.build_agent_messages(assignment, surfaces, focus, {})

    knows = proposer.proposer_knowledge(assignment, None, focus, given)
    assert '"Search tree" block:' in knows and '"Surface history" block:' in knows
    assert "beyond what" not in proposer.proposer_knowledge(assignment, None, focus, bare)


def test_the_system_prompt_describes_the_search_tree_and_asks_to_learn_from_the_parents_draws(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)
    system = proposer.build_agent_messages(assignment, surfaces, focus, {})[0][0]["content"]

    assert '- "Search tree": the whole tree' in system
    assert system.index('- "Search tree"') < system.index('- "Research database"'), "the order of the blocks"
    assert 'you see only its shape, in the "Search tree" block' in system
    assert "- Learn from the parent's other children." in system


def test_the_system_prompt_of_the_subagent_carries_what_the_proposer_knows(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)
    proposer.digesters = _FakeDigesters({focus[0]: "A digest."})
    digests = asyncio.run(proposer.draw_digests(assignment, {}))
    _, stats = proposer.build_agent_messages(assignment, surfaces, focus, digests)

    knows = proposer.proposer_knowledge(assignment, None, focus, stats)
    from library.algorithms.wallace.operators._shared.wallace.subagent_core.research import build_research_subagent

    spec = build_research_subagent(
        ResearchSubagentConfig(), node_id=assignment.node_id, focus_task_ids=focus, tools=[], proposer_knows=knows
    )

    assert "[WHAT THE PROPOSER ALREADY KNOWS]" in spec.system_prompt
    assert f"digest of the parent's failed episode on each of these focus tasks: {focus[0]}." in spec.system_prompt
    assert "Do not tell the proposer what it already knows" in spec.system_prompt


class _FakeDigesters:
    """Stands in for the DigesterSwarm: ``run`` gives the digests, or raises; ``db_conn`` is its database."""

    def __init__(self, digests=None, error=None, db_conn=None):
        self.digests, self.error, self.db_conn = digests or {}, error, db_conn

    async def run(self, assignment):
        if self.error:
            raise self.error
        return self.digests


def test_a_failing_digester_costs_only_the_digests(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c"

    mock_llm = MockLLMModel()
    mock_llm.set_responses([create_text_response("Nothing to change.")])
    digesters = _FakeDigesters(error=OSError("no digests"), db_conn=TaskDatabase(tmp_path / "db"))
    proposal = asyncio.run(
        _run_scripted(_proposer(digesters=digesters), mock_llm, _assignment(_refs(tmp_path, package)), output_dir)
    )

    assert proposal.status == "no_change"
    record = json.loads((output_dir / "proposer" / "record.json").read_text(encoding="utf-8"))
    assert record["digests"]["status"] == "failed"
    assert record["hypothesis"]["status"] == "skipped", "with no digest there is no evidence for a hypothesis"


def test_the_hypothesis_is_written_from_the_digests_and_shown_to_the_agent_and_the_subagents(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c"
    assignment = _assignment(_refs(tmp_path, package))
    digests = {"task1": "The agent said it was done without running the tests."}
    proposer = _proposer(digesters=_FakeDigesters(digests, db_conn=TaskDatabase(tmp_path / "db")))
    mock_llm = MockLLMModel()
    mock_llm.set_responses([create_text_response("Nothing to change.")])

    proposal = asyncio.run(_run_scripted(proposer, mock_llm, assignment, output_dir))

    assert proposal.status == "no_change"
    assert proposal.hypothesis == "- The agent stops before it checks its work."
    (hypothesize,) = proposer.chat.side_messages
    assert "The agent said it was done without running the tests." in hypothesize[1]["content"]
    assert "## Harness (node seed)" in hypothesize[1]["content"]
    record = json.loads((output_dir / "proposer" / "record.json").read_text(encoding="utf-8"))
    assert record["hypothesis"] == {
        "status": "written",
        "text": proposal.hypothesis,
        "call_duration_ms": record["hypothesis"]["call_duration_ms"],
    }
    assert "explanation" not in record, "a draw that wrote no candidate has nothing to explain"
    prompt = json.loads((output_dir / "proposer" / "prompt.json").read_text(encoding="utf-8"))["messages"][1]
    assert "## Hypothesis (about node seed)\nClaims about" in prompt["content"]
    assert prompt["content"].index("## Hypothesis") < prompt["content"].index("## Focus tasks")
    surfaces, focus = read_harness_surfaces(package), list(assignment.focus_task_ids)
    briefing = proposer.build_briefing(assignment, surfaces, focus, {}, hypothesis=proposal.hypothesis)
    assert "The agent stops before it checks its work." in briefing
    _, stats = proposer.build_agent_messages(assignment, surfaces, focus, {}, hypothesis=proposal.hypothesis)
    assert "This draw's hypothesis about node seed" in proposer.proposer_knowledge(assignment, None, focus, stats)
    bare_messages, bare = proposer.build_agent_messages(assignment, surfaces, focus, {})
    assert agent_prompt.NO_HYPOTHESIS in bare_messages[1]["content"]
    assert "hypothesis about" not in proposer.proposer_knowledge(assignment, None, focus, bare)


def test_a_subagent_reads_the_research_database_and_any_node_harness_with_its_tools(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    other = _plugin_package(tmp_path / "c0001")
    other_lesson = "Lesson of c0001: read the tests first."
    (other / "prompt_sections" / "lesson.md").write_text(other_lesson + "\n", encoding="utf-8")
    # The run's tree, where the engine saves it: <run>/tree_state.yaml, the candidates in <run>/candidates/.
    nodes = [
        {"node_id": node_id, "harness_refs_path": _refs(tmp_path, at)}
        for node_id, at in (("seed", package), ("c0001", other))
    ]
    tree = yaml.safe_dump({"tree": {"seed_id": "seed", "nodes": nodes}})
    (tmp_path / "tree_state.yaml").write_text(tree, encoding="utf-8")
    database = TaskDatabase(tmp_path / "db")
    summary = "⟦Task⟧ fix task1\n⟦Judge⟧ not resolved"
    asyncio.run(database.put("c0001", "task1", "D", digest_summary=summary))
    question = "SELECT nodeID, digest_summary FROM FailedEpisodeDigests WHERE taskID = 'task1';"
    lesson = {"node_id": "c0001", "surface": "prompt_section", "name": "lesson"}
    mock_llm = MockLLMModel()
    # One model serves the main agent and its subagent, in call order: main, subagent x3, main.
    mock_llm.set_responses(
        [
            create_tool_call_response(
                "task_tool",
                json.dumps({"subagent_type": RESEARCH_SUBAGENT_NAME, "task_description": "Who else failed task1?"}),
            ),
            create_tool_call_response(QUERY_TOOL, json.dumps({"sql": question})),
            create_tool_call_response(HARNESS_TOOL, json.dumps(lesson)),
            create_text_response("Report: node c0001 failed task1 too."),
            create_text_response("Nothing to change."),
        ]
    )
    proposer = _proposer(digesters=_FakeDigesters(db_conn=database))

    proposal = asyncio.run(
        _run_scripted(proposer, mock_llm, _assignment(_refs(tmp_path, package)), tmp_path / "candidates" / "c")
    )

    assert proposal.status == "no_change" and mock_llm.call_count == 5
    subagent_system = str(mock_llm.call_history[1][0])
    assert "CREATE TABLE FailedEpisodeDigests (" in subagent_system and NO_DATABASE not in subagent_system, (
        "the subagent's prompt shows the tables, not the no-database note"
    )
    assert "-- passCount passes out of episodeCount episodes that gave a result" in subagent_system, (
        "with their comments"
    )
    after_query = str(mock_llm.call_history[2])
    assert "showing 1 of 1 rows" in after_query and "⟦Judge⟧ not resolved" in after_query, (
        "the query's answer comes back to the subagent"
    )
    assert other_lesson not in after_query, "another node's harness is in no prompt or briefing"
    assert other_lesson in str(mock_llm.call_history[3]), "the harness tool brings it back to the subagent"
    assert "failed task1 too" in str(mock_llm.call_history[4]), "the main agent gets the report"
    assignment = _assignment(_refs(tmp_path, package))
    tools = proposer.research_tools(assignment, tmp_path / "tree_state.yaml")
    assert [one.card.name for one in tools] == [QUERY_TOOL, HARNESS_TOOL]
    assert _proposer().research_tools(assignment, tmp_path / "tree_state.yaml") == [], "no database, no tools"


def test_the_subagents_see_a_long_focus_digest_as_its_summary_and_the_main_agent_sees_it_whole(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    assignment = _assignment(_refs(tmp_path, package))
    task = assignment.focus_task_ids[0]
    digest = "⟦Episode outcome⟧\nThe digest itself, word for word."
    database = TaskDatabase(tmp_path / "db")
    asyncio.run(database.put(assignment.node_id, task, digest, digest_summary="⟦Task⟧ the summary"))
    mock_llm = MockLLMModel()
    # In call order: main, subagent, main.
    mock_llm.set_responses(
        [
            create_tool_call_response(
                "task_tool", json.dumps({"subagent_type": RESEARCH_SUBAGENT_NAME, "task_description": "Why?"})
            ),
            create_text_response("Report."),
            create_text_response("Nothing to change."),
        ]
    )
    proposer = _proposer(digesters=_FakeDigesters({task: digest}, db_conn=database))

    asyncio.run(_run_scripted(proposer, mock_llm, assignment, tmp_path / "candidates" / "c"))

    assert "The digest itself, word for word." in str(mock_llm.call_history[0]), "the main agent's digest is whole"
    subagent_system = mock_llm.call_history[1][0].content
    assert "⟦Task⟧ the summary" in subagent_system and "The digest itself, word for word." not in subagent_system
    assert f"FailedEpisodeDigests under nodeID '{assignment.node_id}' and taskID '{task}'" in subagent_system


def test_a_draw_whose_b_passed_a_focus_task_sends_its_subagents_to_the_passed_episode_and_keeps_its_package(tmp_path):
    """The proposer's own package stays the failed run.  The passed run reaches it through the overview's count,
    what its subagents are told it has not read, and the record of the draw."""
    package = _plugin_package(tmp_path / "seed")
    assignment = _assignment(_refs(tmp_path, package))
    task = assignment.focus_task_ids[0]
    failed, passed = (
        "⟦Episode outcome⟧\nThe failed run.",
        "⟦Episode outcome⟧\nThe passed run, with ACCEPTED-ANSWER-7731.",
    )
    database = TaskDatabase(tmp_path / "db")
    asyncio.run(database.put(assignment.node_id, task, failed, digest_summary=failed))
    asyncio.run(
        database.put(assignment.node_id, task, passed, digest_summary=passed, digest_type="passed", episode_id="r003")
    )
    mock_llm = MockLLMModel()
    # In call order: main, subagent, main.
    mock_llm.set_responses(
        [
            create_tool_call_response(
                "task_tool", json.dumps({"subagent_type": RESEARCH_SUBAGENT_NAME, "task_description": "Compare."})
            ),
            create_text_response("Report."),
            create_text_response("Nothing to change."),
        ]
    )
    proposer = _proposer(digesters=_FakeDigesters({task: failed}, db_conn=database))
    output_dir = tmp_path / "candidates" / "c"

    asyncio.run(_run_scripted(proposer, mock_llm, assignment, output_dir))

    main_first_call, subagent_system = str(mock_llm.call_history[0]), mock_llm.call_history[1][0].content
    assert "The failed run." in main_first_call and "ACCEPTED-ANSWER-7731" not in main_first_call
    # (str() of the messages escapes an apostrophe, so the text is matched after "The parent's".)
    assert "own passed episodes of it: 1 digest in the database, which you have not read." in main_first_call
    assert "ACCEPTED-ANSWER-7731" not in subagent_system, "its briefing holds the failed run only"
    assert f"How the parent's passed episodes of these focus tasks worked: {task} (r003)." in subagent_system
    assert "CREATE TABLE PassedEpisodeDigests" in subagent_system and "[PASSED AND FAILED EPISODES]" in subagent_system
    record = json.loads((output_dir / "proposer" / "record.json").read_text(encoding="utf-8"))
    assert record["prompt"]["passed_episode_digests"] == {task: ["r003"]}


def test_the_prompts_show_the_reference_answer_for_diagnosis_and_keep_answers_out_of_the_harness():
    """The proposer and its subagents read each task's reference answer in the digests' run outcome, to tell a
    wrong value from a right value in a form the judge refused; the harness still never holds an answer."""
    from library.algorithms.wallace.operators._shared.wallace.subagent_core.system_prompt import RESEARCH_PROMPT

    for prompt in (agent_prompt.AGENT_RULES, RESEARCH_PROMPT):
        assert "no run that passed" not in prompt
        assert "a wrong value, or the right value in a form the judge" in prompt
    assert "The reference answer is for your diagnosis only" in agent_prompt.AGENT_RULES
    assert "A passed episode is evidence of one possible way of working, never the only answer." in (
        agent_prompt.AGENT_RULES
    )
    assert "wherever you saw them: a digest, a passed episode or a subagent's report" in agent_prompt.AGENT_RULES
    assert "An answer or a patch is evidence about an episode, never text for a harness." in RESEARCH_PROMPT
    assert "Never copy a final patch into your report" in RESEARCH_PROMPT
    assert "never infer a way of working the record does not show" in RESEARCH_PROMPT


def test_a_digest_that_is_its_own_summary_or_has_none_reaches_the_subagents_as_it_is(tmp_path):
    proposer, assignment, _, _ = _briefing_inputs(tmp_path)
    database = TaskDatabase(tmp_path / "db")
    asyncio.run(database.put(assignment.node_id, "short", "Short digest.", digest_summary="Short digest."))
    proposer.digesters = _FakeDigesters(db_conn=database)
    digests = {"short": "Short digest.", "unsaved": "A digest the database lacks."}

    assert asyncio.run(proposer._briefing_digests(assignment, digests, {})) == digests

    class _Broken:
        async def get_summary(self, node_id, task_id):
            raise OSError("database locked")

    proposer.digesters = _FakeDigesters(db_conn=_Broken())
    record = {}
    assert asyncio.run(proposer._briefing_digests(assignment, digests, record)) == digests, "a failed read costs it"
    assert record["briefing_summaries"]["status"] == "failed"


def test_the_harness_tool_reads_a_node_tool_and_rail_as_text(tmp_path):
    editor = _code_editor(tmp_path)
    assert _write(editor, _write_code("tool", "CheckTool", _TOOL_SOURCE)).startswith("Committed")
    assert _write(editor, _write_code("rail", "StepRail", _RAIL_SOURCE)).startswith("Committed")
    editor.finish(tmp_path / "saved")  # the node as it is tested: its drafts taken out
    ran = _RAIL_SOURCE + "raise RuntimeError('harness code ran')\n"  # running this file would raise
    (editor.package / "rails" / "StepRail.py").write_text(ran, encoding="utf-8")
    tree = tmp_path / "tree_state.yaml"
    nodes = [{"node_id": "c0001", "harness_refs_path": _refs(tmp_path, editor.package)}]
    tree.write_text(yaml.safe_dump({"tree": {"seed_id": "seed", "nodes": nodes}}), encoding="utf-8")

    assert read_node_harness(tree, "c0001").endswith("tool: CheckTool\nrail: StepRail")
    assert read_node_harness(tree, "c0001", "tool", "CheckTool") == _TOOL_SOURCE
    assert read_node_harness(tree, "c0001", "rail", "StepRail") == ran, "read as text, never run"


async def _built_agents(proposer, tmp_path, package, *, assignment=None, editor=None):
    """``proposer._build_agent``'s main agent and two research subagents it spawns, with the rails each registered."""
    editor = editor or CandidateEditor(
        package, read_harness_surfaces(package), config=proposer.config, known_task_ids=set(TASKS_BY_ID), role="solver"
    )
    rails: dict[int, list] = {}
    register = ReActAgent.register_rail

    async def recorded(agent, rail):
        rails.setdefault(id(agent), []).append(rail)
        return await register(agent, rail)

    with patch.object(ReActAgent, "register_rail", recorded):
        agent, research = await proposer._build_agent(
            assignment or _assignment(_refs(tmp_path, package)),
            editor,
            ["task1"],
            system_prompt="s",
            briefing="b",
            tree_state=tmp_path / "tree_state.yaml",
            log=AgentLog(tmp_path / "log.jsonl"),
        )
        subagents = [await research.spawn(_model()), await research.spawn(_model())]
    return agent, research, subagents, {one: rails.get(id(one), []) for one in (agent, *subagents)}


def test_the_main_agent_has_only_its_edit_tools_and_the_subagent_tool(tmp_path):
    package = _plugin_package(tmp_path / "seed")

    async def run():
        await Runner.start()
        try:
            agent, _, _, _ = await _built_agents(_proposer(), tmp_path, package)
            for name in (
                "write_draft",
                "edit_draft",
                "commit_draft",
                "remove_harness_item",
                "read_harness_item",
                "task_tool",
            ):
                assert agent.ability_manager.get(name) is not None, name
            for name in ("read_file", "write_file", "edit_file", "bash", "glob", "grep", "list_files"):
                assert agent.ability_manager.get(name) is None, f"the main agent must not have {name}"
        finally:
            await Runner.stop()

    asyncio.run(run())


def test_the_agents_get_only_wallaces_rails_and_no_workspace(tmp_path):
    """No harness defaults (its safety section, file tools, tool-call retries...) and nothing written to disk."""
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.agent_log import AgentLogRail
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.compaction import CompactionRail
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.research_cap import ResearchCapRail
    from library.algorithms.wallace.operators._shared.wallace.subagent_core.research import CandidateChangesRail

    package = _plugin_package(tmp_path / "seed")

    async def run():
        await Runner.start()
        try:
            return await _built_agents(_proposer(), tmp_path, package)
        finally:
            await Runner.stop()

    agent, _, subagents, rails = asyncio.run(run())
    common = [CompactionRail, WallaceAnomalyRail, AgentLogRail]
    assert [type(rail) for rail in rails[agent]] == [FinalTurnRail, ResearchCapRail, *common]
    for subagent in subagents:
        assert [type(rail) for rail in rails[subagent]] == [CandidateChangesRail, FinalTurnRail, *common]
    for one in (agent, *subagents):
        assert one.config.workspace is None and one.config.sys_operation_id is None, one.card.name
        assert one.config.context_processors, f"{one.card.name} must get the compaction processors"
    assert {path.name for path in tmp_path.iterdir()} == {"seed", "seed_refs.yaml"}, "the agents write no files"


# -- settings ------------------------------------------------------------------------------


def test_agent_config_reads_only_its_own_block(tmp_path):
    path = tmp_path / "orchestrating.yaml"
    path.write_text(
        "fused_proposer:\n  max_skill_chars: 9\n  max_item_chars: 50\n"
        "agent_proposer:\n  max_iterations: 12\n  warning_turns: 2\n  timeout_seconds: 60\n  max_skill_chars: 2\n"
        "  digester_concurrency: 3\n",
        encoding="utf-8",
    )
    # timeout_seconds is no longer a setting: an old config's key is ignored.
    assert load_agent_proposer_config(path) == AgentProposerConfig(
        max_iterations=12, warning_turns=2, max_skill_chars=2, digester_concurrency=3
    )
    assert load_agent_proposer_config(tmp_path / "missing.yaml") == AgentProposerConfig()


@pytest.mark.parametrize(
    "bad",
    [
        {"max_iterations": 1, "warning_turns": 0},
        {"max_iterations": 5, "warning_turns": 5},
        {"warning_turns": -1},
        {"surfaces": ["identity"]},
        {"max_skill_chars": 0},
        {"max_prompt_chars": 10},
        {"digester_concurrency": 0},
        {"surface_history_nodes": 0},
        {"search_tree_chars": 0},
    ],
)
def test_agent_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        AgentProposerConfig.from_dict(bad)


def test_the_surface_history_lists_three_times_the_open_draws_unless_the_config_says_otherwise():
    assert AgentProposerConfig.from_dict({}).surface_history_nodes is None, "Optional: unset by default"
    assert AgentProposerConfig.from_dict({"surface_history_nodes": 5}).surface_history_nodes == 5
    assert _proposer().surface_history_nodes == 3 * BranchingConfig().proposal_concurrency
    assert _proposer(proposal_concurrency=6).surface_history_nodes == 18
    configured = AgentProposer(
        agent_config=AgentProposerConfig(max_iterations=10, warning_turns=3, surface_history_nodes=4),
        research_config=ResearchSubagentConfig(max_iterations=5),
        tasks_by_id=TASKS_BY_ID,
        chat=_ScriptedChat(),
        agent_model=_model(),
        proposal_concurrency=6,
    )
    assert configured.surface_history_nodes == 4


def test_the_inherited_code_reads_the_agent_settings():
    proposer = AgentProposer(
        agent_config=AgentProposerConfig(
            model_config_ref="m.yaml", max_skill_chars=2, max_item_chars=500, random_seed=7
        ),
        research_config=ResearchSubagentConfig(),
        tasks_by_id=TASKS_BY_ID,
    )
    assert proposer.config.model_config_ref == "m.yaml"
    assert (proposer.config.max_skill_chars, proposer.config.max_item_chars, proposer.config.random_seed) == (2, 500, 7)


def test_the_proposer_needs_a_model():
    with pytest.raises(ValueError):
        AgentProposer(
            agent_config=AgentProposerConfig(),
            research_config=ResearchSubagentConfig(),
            tasks_by_id=TASKS_BY_ID,
            agent_model=_model(),
        )


# -- the turn limit ----------------------------------------------------------------------


def test_the_agent_is_ordered_to_wrap_up_before_its_turns_run_out():
    added: list[str] = []

    async def add_messages(message):
        added.append(message.content)

    ctx = SimpleNamespace(
        extra={},
        retry_attempt=0,
        inputs=SimpleNamespace(tools=["write_draft"]),
        context=SimpleNamespace(add_messages=add_messages),
    )
    rail = FinalTurnRail(6, "LAST", warning_turns=3, warning="Wrap up now.")

    for turn in range(1, 7):
        asyncio.run(rail.before_model_call(ctx))
        if turn == 5:
            assert ctx.inputs.tools == ["write_draft"], "the countdown keeps the tools"
    assert added == [
        system_reminder("Turn 1 of 6."),
        system_reminder("Turn 2 of 6."),
        # From turn 3 of 6, turns 3, 4 and 5 have tools: a countdown, warned once.
        system_reminder("3 turns with tools left, this one included.\nWrap up now."),
        system_reminder("2 turns with tools left, this one included."),
        system_reminder("This is your last turn with tools."),
        system_reminder("LAST"),
    ]
    assert ctx.inputs.tools is None


def _turn_notes(rail: FinalTurnRail, turns: int) -> tuple[list[str], list[bool]]:
    """The notes ``rail`` adds over ``turns`` model turns, and whether each turn kept its tools."""
    added: list[str] = []

    async def add_messages(message):
        added.append(message.content)

    ctx = SimpleNamespace(
        extra={},
        retry_attempt=0,
        inputs=SimpleNamespace(tools=None),
        context=SimpleNamespace(add_messages=add_messages),
    )
    kept = []
    for _ in range(turns):
        ctx.inputs.tools = ["write_draft"]
        asyncio.run(rail.before_model_call(ctx))
        kept.append(ctx.inputs.tools is not None)
    return added, kept


def test_the_smallest_budget_counts_down_from_its_first_turn():
    # max_iterations 2 is the least either config allows, and warning_turns must stay below it.
    added, kept = _turn_notes(FinalTurnRail(2, "LAST", warning_turns=1, warning="Wrap up now."), 2)
    assert added == [system_reminder("This is your last turn with tools.\nWrap up now."), system_reminder("LAST")]
    assert kept == [True, False]

    added, kept = _turn_notes(FinalTurnRail(2, "LAST"), 2)
    assert added == [system_reminder("Turn 1 of 2."), system_reminder("LAST")], "no countdown without warning_turns"
    assert kept == [True, False]


def test_a_new_limit_smaller_than_the_warning_counts_down_from_its_first_turn():
    rail = FinalTurnRail(10, "LAST", warning_turns=5, warning="Wrap up now.")
    rail.set_limits(3, warning_turns=5)
    added, _ = _turn_notes(rail, 3)
    assert added == [
        system_reminder("2 turns with tools left, this one included.\nWrap up now."),
        system_reminder("This is your last turn with tools."),
        system_reminder("LAST"),
    ]


def test_the_main_agent_warning_orders_it_to_wrap_up():
    text = agent_prompt.TURN_LIMIT_WARNING
    assert text.startswith("WARNING: your tools are taken away after these turns")
    assert "{" not in text, "the countdown note before it gives the count"
    assert "Wrap up now" in text and "send no more research subagents" in text and "your edit tools" in text
    assert "drafts are discarded" in text and "Commit every draft you want" in text
    assert not any(name in text for name in _EDIT_TOOL_NAMES)


# -- independence, retries and the log ------------------------------------------------------


def _log_lines(output_dir) -> list[dict]:
    text = (output_dir / "proposer" / "agent_log.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def _two_calls_in_one_turn(*calls: dict):
    from openjiuwen.core.foundation.llm import AssistantMessage, ToolCall

    return AssistantMessage(
        content="",
        tool_calls=[
            ToolCall(id=f"call_{index}", type="function", name=call["name"], arguments=json.dumps(call["arguments"]))
            for index, call in enumerate(calls)
        ],
    )


def test_a_read_sent_with_a_commit_in_one_turn_sees_the_commit(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c0001"
    mock_llm = MockLLMModel()
    mock_llm.set_responses(
        [
            create_tool_call_response("write_draft", json.dumps(_section("run_tests")), tool_call_id="w1"),
            _two_calls_in_one_turn(
                {"name": "commit_draft", "arguments": {"draft": "d1", "target_task_ids": ["task1"], **_WHY}},
                {"name": "read_harness_item", "arguments": {"surface": "prompt_section", "name": "run_tests"}},
            ),
            create_text_response("Done."),
        ]
    )

    proposal = asyncio.run(_run_scripted(_proposer(), mock_llm, _assignment(_refs(tmp_path, package)), output_dir))

    assert proposal.status == "success", proposal.error
    tools = [entry for entry in _log_lines(output_dir) if entry["event"] == "tool"]
    reads = [entry for entry in tools if entry["tool"] == "read_harness_item"]
    assert len(reads) == 1
    assert "Run the tests before you finish." in str(reads[0]) and "Not found" not in str(reads[0])


def test_the_change_tools_run_alone_and_the_read_tool_does_not(tmp_path):
    editor = _editor(tmp_path)

    cards = [function.card for function in editor.tools()]

    assert [(card.name, card.parallel_safe) for card in cards] == [
        ("write_draft", False),
        ("edit_draft", False),
        ("commit_draft", False),
        ("remove_harness_item", False),
        ("read_harness_item", True),
    ]


def test_a_transient_model_failure_is_retried_in_place_and_keeps_the_agents_work(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c"
    mock_llm = MockLLMModel()
    mock_llm.set_responses(
        [
            *_write_and_commit(_section("run_tests")),
            create_text_response("Added run_tests."),
        ]
    )
    calls = {"n": 0}

    def fail_second_call() -> None:
        calls["n"] += 1
        if calls["n"] == 2:  # the call after the draft fails once
            raise TimeoutError("model timed out")

    async def flaky_invoke(*args, **kwargs):
        fail_second_call()
        return await mock_llm.invoke(*args, **kwargs)

    async def flaky_stream(*args, **kwargs):
        fail_second_call()
        async for chunk in mock_llm.stream(*args, **kwargs):
            yield chunk

    async def run():
        await Runner.start()
        try:
            with (
                patch("openjiuwen.core.foundation.llm.model.Model.invoke", side_effect=flaky_invoke),
                patch("openjiuwen.core.foundation.llm.model.Model.stream", side_effect=flaky_stream),
                # No real waits between retries.
                patch("openjiuwen.core.single_agent.rail.base.asyncio.sleep", new=AsyncMock()),
            ):
                return await _proposer().propose(_assignment(_refs(tmp_path, package)), output_dir=output_dir)
        finally:
            await Runner.stop()

    proposal = asyncio.run(run())

    assert proposal.status == "success", proposal.error
    assert calls["n"] == 4, "one failed call, retried once"
    record = json.loads((output_dir / "proposer" / "record.json").read_text(encoding="utf-8"))
    assert [change["name"] for change in record["edits"]] == ["run_tests"], "the draft before the failure is kept"
    assert any(entry["event"] == "model_error" and "TimeoutError" in entry["error"] for entry in _log_lines(output_dir))


def _retry_waits(rail: WallaceAnomalyRail, decision: _TransientDecision, failures: int) -> list[float | None]:
    """The wait the rail asks for after each of ``failures`` transient failures; None when it asks for none."""
    waits: list[float | None] = []
    for _ in range(failures):
        asked: list[float] = []
        ctx = SimpleNamespace(request_retry=lambda delay_seconds=0.0, asked=asked: asked.append(delay_seconds))
        rail._request_transient_retry(ctx, decision)
        waits.append(asked[0] if asked else None)
    return waits


def test_the_retry_wait_doubles_up_to_its_cap_and_the_budget_starts_again():
    rail = WallaceAnomalyRail(7, base_delay_seconds=2.0, max_delay_seconds=30.0)
    waits = _retry_waits(rail, _TransientDecision(retryable=True), 9)
    assert waits == [2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 30.0, None, 2.0], "capped at 30 s; the 8th is not retried"


def test_a_servers_retry_after_is_waited_out_in_full():
    rail = WallaceAnomalyRail(3, max_delay_seconds=30.0)
    assert _retry_waits(rail, _TransientDecision(retryable=True, retry_after_seconds=45.0), 1) == [45.0]


def test_core_decides_what_is_retried():
    rail = WallaceAnomalyRail(5)
    for exc in (ValueError("insufficient_quota"), TimeoutError("timed out")):
        asked: list[float] = []
        ctx = SimpleNamespace(
            exception=exc, extra={}, request_retry=lambda delay_seconds=0.0, asked=asked: asked.append(delay_seconds)
        )
        asyncio.run(rail.on_model_exception(ctx))
        assert bool(asked) == isinstance(exc, TimeoutError), exc


def test_each_spawned_subagent_gets_its_own_retry_rail():
    rail = WallaceAnomalyRail(9, base_delay_seconds=1.0, max_delay_seconds=5.0)
    rail.transient_retry_count = 4
    fork = rail.fork_for_agent()
    assert fork is not rail and isinstance(fork, WallaceAnomalyRail)
    assert (fork.transient_max_retries, fork.transient_base_delay_seconds, fork.max_delay_seconds) == (9, 1.0, 5.0)
    assert fork.transient_retry_count == 0


def test_the_agents_have_one_anomaly_rail_each_and_it_is_wallaces(tmp_path):
    package = _plugin_package(tmp_path / "seed")

    async def run():
        await Runner.start()
        try:
            return await _built_agents(_proposer(), tmp_path, package)
        finally:
            await Runner.stop()

    _, _, _, rails = asyncio.run(run())
    found = []
    for one, registered in rails.items():
        anomaly = [rail for rail in registered if isinstance(rail, ModelAnomalyDetectionRail)]
        assert len(anomaly) == 1 and isinstance(anomaly[0], WallaceAnomalyRail), one.card.name
        found.append(anomaly[0])
    assert len({id(rail) for rail in found}) == 3, "no two agents share a rail's counters"


def test_a_retried_model_call_is_not_a_new_turn():
    added: list[str] = []

    async def add_messages(message):
        added.append(message.content)

    ctx = SimpleNamespace(
        extra={},
        retry_attempt=0,
        inputs=SimpleNamespace(tools=["write_draft"]),
        context=SimpleNamespace(add_messages=add_messages),
    )
    rail = FinalTurnRail(2, "LAST")
    asyncio.run(rail.before_model_call(ctx))
    ctx.retry_attempt = 1
    asyncio.run(rail.before_model_call(ctx))
    assert len(added) == 1 and ctx.inputs.tools == ["write_draft"], "the retry neither counts nor notes"
    ctx.retry_attempt = 0
    asyncio.run(rail.before_model_call(ctx))
    ctx.retry_attempt = 1
    ctx.inputs.tools = ["write_draft"]
    asyncio.run(rail.before_model_call(ctx))
    assert ctx.inputs.tools is None, "a retried last turn stays without tools"


def test_a_model_call_retried_after_compaction_is_not_a_new_turn():
    # After a context-overflow error, ReActAgent compacts and runs the model-call rails again
    # with retry_attempt 0, on the same ReAct iteration.
    added: list[str] = []

    async def add_messages(message):
        added.append(message.content)

    ctx = SimpleNamespace(
        extra={},
        retry_attempt=0,
        inputs=SimpleNamespace(tools=["write_draft"], react_iteration=1),
        context=SimpleNamespace(add_messages=add_messages),
    )
    rail = FinalTurnRail(2, "LAST")
    asyncio.run(rail.before_model_call(ctx))
    asyncio.run(rail.before_model_call(ctx))
    assert added == [system_reminder("Turn 1 of 2.")], "the retry neither counts nor notes"
    assert ctx.inputs.tools == ["write_draft"]

    ctx.inputs.react_iteration = 2
    asyncio.run(rail.before_model_call(ctx))
    assert added[-1] == system_reminder("LAST")
    ctx.inputs.tools = ["write_draft"]
    asyncio.run(rail.before_model_call(ctx))
    assert len(added) == 2 and ctx.inputs.tools is None, "a last turn retried after compaction stays without tools"


def test_the_log_holds_the_research_question_the_report_and_the_edits(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c0001"
    mock_llm = MockLLMModel()
    mock_llm.set_responses(
        [
            create_tool_call_response(
                "task_tool",
                json.dumps({"subagent_type": RESEARCH_SUBAGENT_NAME, "task_description": "Why did task1 fail?"}),
            ),
            create_text_response("Report: on task1 the agent never ran the tests."),
            *_write_and_commit(_section("run_tests")),
            create_text_response("Added run_tests for task1."),
        ]
    )

    proposal = asyncio.run(_run_scripted(_proposer(), mock_llm, _assignment(_refs(tmp_path, package)), output_dir))

    assert proposal.status == "success", proposal.error
    record = json.loads((output_dir / "proposer" / "record.json").read_text(encoding="utf-8"))
    assert record["agent_log"] == "proposer/agent_log.jsonl"
    log = _log_lines(output_dir)
    task = [e for e in log if e["agent"] == "main" and e["event"] == "tool" and e["tool"] == "task_tool"]
    assert len(task) == 1
    assert "Why did task1 fail?" in json.dumps(task[0]["args"])
    assert "never ran the tests" in str(task[0]["result"])
    assert any(e["agent"] == RESEARCH_SUBAGENT_NAME and e["event"] == "model" for e in log)
    drafts = [e for e in log if e["event"] == "tool" and e["tool"] == "write_draft"]
    assert len(drafts) == 1 and "Draft d1" in str(drafts[0]["result"])
    edits = [e for e in log if e["event"] == "tool" and e["tool"] == "commit_draft"]
    assert len(edits) == 1 and "Committed" in str(edits[0]["result"])
    assert log[-1]["agent"] == "main" and log[-1]["text"] == "Added run_tests for task1."


# -- the subagents' briefing, the candidate's changes and the research cap -------------------


def _contents(messages) -> str:
    """The full text of one model call's messages (``str`` of a message shortens it)."""
    return "\n".join(str(getattr(message, "content", message)) for message in messages)


def _briefing_inputs(tmp_path, **research):
    from library.algorithms.wallace.operators._shared.wallace.subagent_core.config import (
        ResearchSubagentConfig as _Config,
    )

    package = _plugin_package(tmp_path / "seed")
    proposer = (
        _proposer()
        if not research
        else AgentProposer(
            agent_config=AgentProposerConfig(max_iterations=10, warning_turns=3),
            research_config=_Config(**research),
            tasks_by_id=TASKS_BY_ID,
            chat=_ScriptedChat(),
            agent_model=_model(),
        )
    )
    assignment = _assignment(_refs(tmp_path, package))
    focus = proposer.focus_order(assignment, list(assignment.focus_task_ids))
    return proposer, assignment, read_harness_surfaces(package), focus


def test_the_briefing_is_the_proposers_user_message(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)
    messages, _ = proposer.build_agent_messages(assignment, surfaces, focus, {focus[0]: "short context"})

    briefing = proposer.build_briefing(assignment, surfaces, focus, {focus[0]: "short context"})

    assert briefing.startswith("## Parent harness")
    assert "short context" in briefing and "## Parent results" in briefing
    assert messages[1]["content"] == briefing, "within both budgets, the proposer's message is the briefing"


def test_an_over_budget_briefing_cuts_the_parent_harness_and_keeps_the_focus_tasks(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path, max_briefing_chars=1800)
    whole = _proposer().build_briefing(assignment, surfaces, focus, {})
    assert len(whole) > 1800, "the fixture's briefing must be over budget for this test"

    briefing = proposer.build_briefing(assignment, surfaces, focus, {})

    assert len(briefing) <= 1800
    assert briefing.startswith("## Parent harness"), "the harness keeps its start"
    assert "characters cut]" in briefing, "the parent harness is cut with a marker"
    assert briefing.endswith(proposer._render_focus_tasks(assignment, focus, {})), "the focus tasks stay whole"


def test_a_briefing_the_focus_tasks_fill_says_where_to_read_the_parent_harness(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path, max_briefing_chars=1)

    briefing = proposer.build_briefing(assignment, surfaces, focus, {})

    assert briefing.startswith(
        f"## Parent harness (node {assignment.node_id})\nLeft out: the focus tasks fill this briefing. Read the "
        "parent's items with read_node_harness.\n\n## Parent results"
    ), "a note, not a cut too small to read or nothing at all"
    assert "Old lesson." not in briefing
    assert briefing.endswith(proposer._render_focus_tasks(assignment, focus, {})), "the focus tasks stay whole"


def test_the_subagent_prompt_holds_the_whole_tree_database_and_the_briefing():
    from library.algorithms.wallace.operators._shared.wallace.subagent_core.research import build_research_subagent

    spec = build_research_subagent(
        ResearchSubagentConfig(), node_id="c0003", focus_task_ids=["a"], tools=[], briefing="BRIEFING-TEXT"
    )
    assert "whole search tree" in spec.system_prompt and "attempted fixes" in spec.system_prompt
    assert spec.system_prompt.rstrip().endswith("BRIEFING-TEXT")
    assert "also when it goes against the proposer's ideas" in spec.system_prompt
    assert "information about the rest of the tree" in spec.agent_card.description


def test_the_candidate_changes_rail_shows_the_changes_as_they_are_when_each_subagent_starts(tmp_path):
    from library.algorithms.wallace.operators._shared.wallace.subagent_core.research import CandidateChangesRail

    editor = _editor(tmp_path)
    rail = CandidateChangesRail(editor.current_changes)

    def ctx(added):
        async def add_messages(message):
            added.append(message.content)

        return SimpleNamespace(extra={}, context=SimpleNamespace(add_messages=add_messages))

    first: list[str] = []
    asyncio.run(rail.before_model_call(ctx_first := ctx(first)))
    assert "none yet" in first[0]
    _write(editor, _section("run_tests"))
    asyncio.run(editor.remove({"surface": "prompt_section", "name": "lesson", **_WHY}))
    asyncio.run(rail.before_model_call(ctx_first))
    assert len(first) == 1, "shown once per subagent"
    second: list[str] = []
    asyncio.run(rail.before_model_call(ctx(second)))
    assert '<changed_item surface="prompt_section" name="run_tests">' in second[0]
    assert "Run the tests before you finish." in second[0]
    assert 'name="lesson">\n(removed)' in second[0]


def test_a_subagent_sees_the_briefing_and_the_changes_written_before_it_was_sent(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    mock_llm = MockLLMModel()
    mock_llm.set_responses(
        [
            *_write_and_commit(_section("run_tests")),
            create_tool_call_response(
                "task_tool",
                json.dumps({"subagent_type": RESEARCH_SUBAGENT_NAME, "task_description": "Was run_tests tried?"}),
                tool_call_id="t1",
            ),
            create_text_response("Report: nothing like run_tests was tried in the tree."),
            create_text_response("Done."),
        ]
    )

    proposal = asyncio.run(
        _run_scripted(_proposer(), mock_llm, _assignment(_refs(tmp_path, package)), tmp_path / "candidates" / "c")
    )

    assert proposal.status == "success", proposal.error
    subagent_call = _contents(mock_llm.call_history[3])
    assert "The proposer's briefing (reference data)" in subagent_call
    assert "## Parent harness" in subagent_call and "lesson" in subagent_call
    assert 'name="run_tests"' in subagent_call, "the subagent sees the change written before it was sent"
    assert "[PROCEDURE]" not in subagent_call, "the subagent does not get the proposer's procedure"


def test_research_calls_past_the_cap_are_refused(tmp_path):
    from openjiuwen.core.foundation.llm import AssistantMessage, ToolCall

    package = _plugin_package(tmp_path / "seed")
    proposer = AgentProposer(
        agent_config=AgentProposerConfig(max_iterations=10, warning_turns=3, max_research_calls=1),
        research_config=ResearchSubagentConfig(max_iterations=5),
        tasks_by_id=TASKS_BY_ID,
        chat=_ScriptedChat(),
        agent_model=_model(),
    )

    def task(call_id: str, question: str) -> ToolCall:
        arguments = json.dumps({"subagent_type": RESEARCH_SUBAGENT_NAME, "task_description": question})
        return ToolCall(id=call_id, type="function", name="task_tool", arguments=arguments)

    mock_llm = MockLLMModel()
    mock_llm.set_responses(
        [
            AssistantMessage(content="", tool_calls=[task("t1", "First?"), task("t2", "Second?")]),
            create_text_response("Report one."),
            create_text_response("Nothing to change."),
        ]
    )

    asyncio.run(_run_scripted(proposer, mock_llm, _assignment(_refs(tmp_path, package)), tmp_path / "candidates" / "c"))

    assert mock_llm.call_count == 3, "one subagent ran; the second call was refused without a model call"
    last = _contents(mock_llm.call_history[2])
    assert "Report one." in last
    assert "Not sent: you have sent all 1 research subagents" in last


def test_the_main_agent_gets_only_wallaces_system_prompt_and_task_tool_text(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c"
    mock_llm = MockLLMModel()
    mock_llm.set_responses([create_text_response("Nothing to change.")])
    calls = []
    invoke = mock_llm.invoke

    async def recorded(*args, **kwargs):
        calls.append((kwargs.get("messages", args[0] if args else None), kwargs.get("tools") or []))
        return await invoke(*args, **kwargs)

    mock_llm.invoke = recorded
    asyncio.run(_run_scripted(_proposer(), mock_llm, _assignment(_refs(tmp_path, package)), output_dir))

    messages, tools = calls[0]
    saved = json.loads((output_dir / "proposer" / "prompt.json").read_text(encoding="utf-8"))["messages"]
    # The harness's SubagentRail adds a "Subagent Usage Rules" section; ResearchCapRail takes it out.
    assert messages[0].content == saved[0]["content"], "the system prompt is Wallace's, with nothing added"
    (task_tool,) = [tool for tool in tools if tool.name == "task_tool"]
    assert task_tool.description == agent_prompt.TASK_TOOL_DESCRIPTION.format(
        researcher=RESEARCH_SUBAGENT_NAME, description=RESEARCH_DESCRIPTION, tools="none"
    ), "task_tool has Wallace's description, not the harness's"


def test_the_proposer_is_told_its_research_cap_and_what_subagents_see(tmp_path):
    proposer, assignment, surfaces, focus = _briefing_inputs(tmp_path)
    system = proposer.build_agent_messages(assignment, surfaces, focus, {})[0][0]["content"]
    assert "at most 12" in system
    assert "rest of the search tree" in system
    assert "Subagents see your briefing" in system


# -- an edit is all or nothing -----------------------------------------------------------

_APPLY = "library.algorithms.wallace.operators._shared.wallace.proposer_core.apply_changes"
_WRITE_MANIFEST = f"{_APPLY}._write_json"
_WRITE_FILE = f"{_APPLY}._write_text"


def test_a_commit_that_fails_part_way_leaves_the_package_as_it_was(tmp_path):
    editor = _editor(tmp_path)
    asyncio.run(editor.write(_section("run_tests")))
    before = _tested(editor.package)

    # The item's file is written before the manifest write fails.
    with patch(_WRITE_MANIFEST, side_effect=OSError("disk full")):
        reply = asyncio.run(editor.commit({"draft": "d1", **_WHY}))

    assert reply == "Not committed: disk full"
    assert _tested(editor.package) == before, "the file written first is undone"
    assert editor.edits == [] and "run_tests" not in editor.surfaces.names("prompt_section")
    # The draft can be committed again: its name is not taken by a leftover.
    assert asyncio.run(editor.commit({"draft": "d1", **_WHY})).startswith("Committed")
    assert editor.read("prompt_section", "run_tests").strip() == "Run the tests before you finish."


def test_a_draft_whose_write_fails_says_why_and_leaves_the_package_as_it_was(tmp_path):
    editor = _editor(tmp_path)
    before = _tested(editor.package)

    with patch(_WRITE_MANIFEST, side_effect=OSError("disk full")):
        reply = asyncio.run(editor.write(_section("run_tests")))

    assert reply.startswith("Draft d1 (add prompt_section 'run_tests') fails these checks") and "- disk full" in reply
    assert _tested(editor.package) == before, "the candidate as it will be tested is unchanged"


def test_a_failed_modify_keeps_the_items_old_text(tmp_path):
    editor = _editor(tmp_path)
    old = editor.read("prompt_section", "lesson")
    asyncio.run(editor.write(_section("lesson", "New text.")))
    before = _tested(editor.package)

    with patch(_WRITE_FILE, side_effect=ValueError("bad text")):
        reply = asyncio.run(editor.commit({"draft": "d1", **_WHY}))

    assert reply.startswith("Not committed:")
    assert _tested(editor.package) == before
    assert editor.read("prompt_section", "lesson") == old


def test_an_unexpected_error_also_restores_the_package_and_still_propagates(tmp_path):
    editor = _editor(tmp_path)
    asyncio.run(editor.write(_section("run_tests")))
    before = _tested(editor.package)

    with patch(_WRITE_MANIFEST, side_effect=RuntimeError("unexpected")), pytest.raises(RuntimeError):
        asyncio.run(editor.commit({"draft": "d1", **_WHY}))

    assert _tested(editor.package) == before
    assert editor.edits == []


def test_no_temporary_copy_is_left_behind_whether_the_write_works_or_not(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    editor = _editor(tmp_path)

    assert _write(editor, _section("first")).startswith("Committed")
    asyncio.run(editor.write(_section("second")))
    with patch(_WRITE_MANIFEST, side_effect=OSError("disk full")):
        assert asyncio.run(editor.commit({"draft": "d2", **_WHY})).startswith("Not committed")

    assert list((tmp_path / "tmp").iterdir()) == []


def _left_in(system_tmp: Path) -> list[Path]:
    """What is in the system's temporary folder but openjiuwen's file-lock folder, which the first file operation
    of a process makes there and keeps for the process."""
    return [path for path in system_tmp.iterdir() if path.name != "openjiuwen-fs-rwlocks"]


def test_the_temporary_copies_go_into_the_scratch_folder_not_the_systems(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "system_tmp"))
    (tmp_path / "system_tmp").mkdir()
    checked = []
    real_checks = failed_static_checks

    def spy(role, package, *args):
        checked.append(Path(package))
        return real_checks(role, package, *args)

    monkeypatch.setattr(f"{_EDIT_TOOLS}.failed_static_checks", spy)
    seed = _plugin_package(tmp_path / "seed")
    _, package = _prepare_package(_refs(tmp_path, seed), tmp_path / "candidate" / "harness")
    scratch = tmp_path / "candidate" / "proposer" / "tmp"
    editor = CandidateEditor(
        package,
        read_harness_surfaces(package),
        config=AgentProposerConfig(),
        known_task_ids=set(TASKS_BY_ID),
        role="solver",
        scratch=scratch,
    )

    assert _write(editor, _section("first")).startswith("Committed")

    assert checked and all(path.is_relative_to(scratch.resolve()) for path in checked), "checked in the scratch"
    assert _left_in(tmp_path / "system_tmp") == [], "nothing in the system's temporary folder"
    assert list(scratch.iterdir()) == [], "and nothing left in the scratch"


def test_a_draw_clears_the_copies_a_killed_draw_left_and_leaves_none(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "system_tmp"))
    (tmp_path / "system_tmp").mkdir()
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "w001-c001"
    leftover = output_dir / "proposer" / "tmp" / "wallace_edit_killed" / "solver"
    leftover.mkdir(parents=True)
    (leftover / "manifest.json").write_text("{}", encoding="utf-8")
    mock_llm = MockLLMModel()
    mock_llm.set_responses([*_write_and_commit(_section("run_tests")), create_text_response("Added run_tests.")])

    proposal = asyncio.run(_run_scripted(_proposer(), mock_llm, _assignment(_refs(tmp_path, package)), output_dir))

    assert proposal.status == "success", proposal.error
    assert not (output_dir / "proposer" / "tmp").exists(), "the killed draw's copies and the draw's own are gone"
    assert _left_in(tmp_path / "system_tmp") == []


def _registered_tool_ids() -> set[str]:
    """Every tool id in the process-wide resource manager, file operations' tools included."""
    return set(Runner.resource_mgr._resource_registry._tool_mgr._tools)  # noqa: SLF001


def test_a_draw_takes_its_agents_tools_out_of_the_resource_manager(tmp_path):
    package = _plugin_package(tmp_path / "seed")

    @tool(name="probe_research_tool", description="A research tool.", input_params={"type": "object"})
    async def probe_research_tool() -> str:
        return "ok"

    mock_llm = MockLLMModel()
    mock_llm.set_responses(
        [
            create_tool_call_response(
                "task_tool", json.dumps({"subagent_type": RESEARCH_SUBAGENT_NAME, "task_description": "Why?"})
            ),
            create_text_response("Report."),
            *_write_and_commit(_section("run_tests")),
            create_text_response("Added run_tests."),
        ]
    )
    during = []
    real_run = AgentProposer._run_agent

    async def run_and_look(self, agent, message, **kwargs):
        reply = await real_run(self, agent, message, **kwargs)
        during.append(_registered_tool_ids())
        return reply

    async def draw():
        await Runner.start()
        try:
            before = _registered_tool_ids()
            with (
                patch.object(AgentProposer, "research_tools", lambda *_: [probe_research_tool]),
                patch.object(AgentProposer, "_run_agent", run_and_look),
                patch("openjiuwen.core.foundation.llm.model.Model.invoke", side_effect=mock_llm.invoke),
                patch("openjiuwen.core.foundation.llm.model.Model.stream", side_effect=mock_llm.stream),
            ):
                proposal = await _proposer().propose(
                    _assignment(_refs(tmp_path, package)), output_dir=tmp_path / "candidates" / "w001-c001"
                )
            return before, proposal, _registered_tool_ids()
        finally:
            await Runner.stop()

    before, proposal, after = asyncio.run(draw())

    assert proposal.status == "success", proposal.error
    added = during[0] - before
    assert any(tool_id.startswith("write_draft_") for tool_id in added), "the main agent's own tools"
    assert any(tool_id.startswith("probe_research_tool_") for tool_id in added), "the research subagent's tools"
    assert not any(".fs." in tool_id for tool_id in added), "the agents have no file operations"
    assert after == before, "none of the draw's stays registered for the rest of the run"


# -- the repair loop ---------------------------------------------------------------------


def _broken_seed(tmp_path):
    """The fixture package with a Python file that does not compile: every candidate from it fails the checks."""
    package = _plugin_package(tmp_path / "seed")
    (package / "skills" / "existing" / "broken.py").write_text("def (:\n    pass\n", encoding="utf-8")
    return package


def _repair_record(output_dir) -> dict:
    record = json.loads((output_dir / "proposer" / "record.json").read_text(encoding="utf-8"))
    return record["repair"]


_AGENT_MODULE = "library.algorithms.wallace.operators._shared.wallace.agent_proposer"
_BASE_MODULE = "library.algorithms.wallace.operators._shared.wallace.proposer_core.base"


@pytest.fixture
def final_checks(monkeypatch):
    """The final checks and their repair rounds, off in a run (``FINAL_CHECKS``): on, to keep them working."""
    monkeypatch.setattr(f"{_AGENT_MODULE}.FINAL_CHECKS", True)


def _failing(name: str, *, times: int | None = None):
    """A ``CandidateEditor.failed_checks`` that fails check ``name``: ``times`` times, else always."""
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.static_checks import VerificationCheck

    calls: list[int] = []

    def failed_checks(_editor):
        calls.append(1)
        if times is not None and len(calls) > times:
            return []
        return [VerificationCheck(name=name, status="failed", error="bad")]

    return failed_checks, calls


def test_with_the_final_checks_off_no_check_runs_once_the_agent_is_done(tmp_path):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c"
    mock_llm = MockLLMModel()
    mock_llm.set_responses([*_write_and_commit(_section("run_tests")), create_text_response("Done.")])
    unexpected = AssertionError("the final checks are off")

    with (
        patch.object(CandidateEditor, "failed_checks", side_effect=unexpected),
        patch(f"{_BASE_MODULE}._static_check_failures", side_effect=unexpected),
    ):
        proposal = asyncio.run(_run_scripted(_proposer(), mock_llm, _assignment(_refs(tmp_path, package)), output_dir))

    assert proposal.status == "success", proposal.error
    assert _repair_record(output_dir) == {"max_rounds": 0, "status": "disabled", "rounds": []}


def test_a_candidate_that_fails_the_checks_is_repaired_in_the_same_session(tmp_path, final_checks):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c"
    failed_checks, calls = _failing("yaml_parse:solver/prompt_sections/run_tests.md", times=1)
    mock_llm = MockLLMModel()
    mock_llm.set_responses(
        [
            *_write_and_commit(_section("run_tests")),
            create_text_response("First summary."),
            # A repair round counts its own changes: the item changed in the run can be changed again.
            *_write_and_commit(
                _section("run_tests", "Run the tests, then read every failure."), draft="d2", call_id="r"
            ),
            create_text_response("Repaired it."),
        ]
    )

    proposer = _proposer()
    with patch.object(CandidateEditor, "failed_checks", failed_checks):
        proposal = asyncio.run(_run_scripted(proposer, mock_llm, _assignment(_refs(tmp_path, package)), output_dir))

    assert proposal.status == "success", proposal.error
    assert len(calls) == 2, "checked after the first run and again after the repair round"
    # The explanation call reads every summary the agent wrote: the run's, kept whole although the repair
    # round's reply came last, then the repair round's; and it knows which note a repair round made.
    (explain,) = proposer.chat.side_messages
    user = explain[1]["content"]
    assert '### Final summary\n<summary round="0">\nFirst summary.\n</summary>' in user
    assert '### Summary of repair round 1\n<summary round="1">\nRepaired it.\n</summary>' in user
    assert user.index("First summary.") < user.index("Repaired it.")
    assert '2. modify prompt_section "run_tests", in repair round 1' in user
    assert '1. add prompt_section "run_tests"\n' in user
    repair = _repair_record(output_dir)
    assert repair["status"] == "repaired" and repair["max_rounds"] == 2
    assert len(repair["rounds"]) == 1
    assert repair["rounds"][0]["failed_checks"] == ["yaml_parse:solver/prompt_sections/run_tests.md: bad"]
    assert repair["rounds"][0]["reply"] == "Repaired it."
    assert mock_llm.call_count == 6
    repair_call = _contents(mock_llm.call_history[3])
    assert "Committed: add prompt_section 'run_tests'" in repair_call, "the repair round has the agent's conversation"
    assert "Repair round 1 of 2" in repair_call
    assert "yaml_parse:solver/prompt_sections/run_tests.md" in repair_call
    assert "Run the tests before you finish." in repair_call, "the failed file's contents are given"
    assert "Turn 1 of 8." in repair_call, "the repair round has its own, smaller turn budget"
    candidate = _single_package(proposal.harness_refs_path)
    plugin = load_plugin_package(find_plugin_manifest(candidate))
    sections = {section.name: section.content["en"] for section in plugin.prompt_sections}
    assert sections["run_tests"].strip() == "Run the tests, then read every failure."
    record = json.loads((output_dir / "proposer" / "record.json").read_text(encoding="utf-8"))
    assert [(change["round"], change["operation"]) for change in record["edits"]] == [(0, "add"), (1, "modify")]
    log = _log_lines(output_dir)
    assert [line["round"] for line in log if line.get("event") == "repair"] == [1]


def test_a_candidate_that_stays_broken_is_dropped_after_the_repair_rounds(tmp_path, final_checks):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c"
    failed_checks, _ = _failing("python_compile:solver/prompt_sections/lesson.md")
    mock_llm = MockLLMModel()
    mock_llm.set_responses(
        [
            *_write_and_commit(_section("run_tests")),
            create_text_response("First summary."),
            create_text_response("I cannot fix lesson."),
            create_text_response("Still cannot."),
        ]
    )

    with (
        patch.object(CandidateEditor, "failed_checks", failed_checks),
        patch(f"{_BASE_MODULE}._static_check_failures", return_value=["python_compile:solver/lesson.md: bad"]),
    ):
        proposal = asyncio.run(_run_scripted(_proposer(), mock_llm, _assignment(_refs(tmp_path, package)), output_dir))

    assert proposal.status == "invalid_harness_refs"
    assert proposal.harness_refs_path == ""
    assert mock_llm.call_count == 5, "the first run and two repair rounds"
    repair = _repair_record(output_dir)
    assert repair["status"] == "unrepaired" and len(repair["rounds"]) == 2
    first_round, second_round = _contents(mock_llm.call_history[3]), _contents(mock_llm.call_history[4])
    assert "Repair round 1 of 2" in first_round and "Repair round 2 of 2" in second_round
    assert "### prompt_sections/lesson.md" in first_round and "Old lesson." in first_round, "the failed file is shown"
    assert "I cannot fix lesson." in second_round, "round 2 continues the same conversation"
    record = json.loads((output_dir / "proposer" / "record.json").read_text(encoding="utf-8"))
    assert record["status"] == "invalid_harness_refs" and record["static_check_failures"]


def test_with_the_repair_off_a_failing_candidate_is_dropped_at_once(tmp_path, final_checks):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c"
    proposer = AgentProposer(
        agent_config=AgentProposerConfig(max_iterations=10, warning_turns=3, max_repair_rounds=0),
        research_config=ResearchSubagentConfig(max_iterations=5),
        tasks_by_id=TASKS_BY_ID,
        chat=_ScriptedChat(),
        agent_model=_model(),
    )
    mock_llm = MockLLMModel()
    mock_llm.set_responses([*_write_and_commit(_section("run_tests")), create_text_response("Done.")])

    with patch(f"{_BASE_MODULE}._static_check_failures", return_value=["python_compile:solver/lesson.md: bad"]):
        proposal = asyncio.run(_run_scripted(proposer, mock_llm, _assignment(_refs(tmp_path, package)), output_dir))

    assert proposal.status == "invalid_harness_refs"
    assert mock_llm.call_count == 3
    assert _repair_record(output_dir) == {"max_rounds": 0, "status": "disabled", "rounds": []}


def test_no_repair_when_the_agent_wrote_no_change(tmp_path, final_checks):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c"
    mock_llm = MockLLMModel()
    mock_llm.set_responses([create_text_response("Nothing to change.")])

    proposal = asyncio.run(_run_scripted(_proposer(), mock_llm, _assignment(_refs(tmp_path, package)), output_dir))

    assert proposal.status == "no_change"
    assert mock_llm.call_count == 1, "nothing was written, so there is nothing to repair"
    assert _repair_record(output_dir)["status"] == "not_needed"


def test_a_healthy_candidate_is_not_sent_back(tmp_path, final_checks):
    package = _plugin_package(tmp_path / "seed")
    output_dir = tmp_path / "candidates" / "c"
    mock_llm = MockLLMModel()
    mock_llm.set_responses([*_write_and_commit(_section("run_tests")), create_text_response("Done.")])

    proposal = asyncio.run(_run_scripted(_proposer(), mock_llm, _assignment(_refs(tmp_path, package)), output_dir))

    assert proposal.status == "success"
    assert mock_llm.call_count == 3
    assert _repair_record(output_dir) == {"max_rounds": 2, "status": "not_needed", "rounds": []}


def test_the_repair_message_lists_the_failures_the_files_and_the_failed_files(tmp_path):
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.repair import (
        failed_static_checks,
        render_check_failures,
        render_repair_message,
    )

    package = _broken_seed(tmp_path)

    checks = failed_static_checks("solver", package)
    message = render_repair_message(
        package,
        checks,
        round_number=1,
        max_rounds=2,
        max_iterations=8,
        surfaces=("prompt_section", "skill"),
    )

    # The skill scan reports the broken script, once, by its package path.
    assert [check.name for check in checks] == ["skill_safety:solver:existing"]
    assert render_check_failures(checks)[0].startswith(
        "skill_safety:solver:existing: python parse failed in skills/existing/broken.py: "
    )
    assert "Repair round 1 of 2" in message and "You have 8 turns" in message
    assert "- skill_safety:solver:existing: failed | python parse failed in skills/existing/broken.py" in message
    assert "- skills/existing/broken.py" in message and "manifest.json" not in message
    assert "### skills/existing/broken.py" in message and "def (:" in message
    assert "with your edit tools" in message and not any(name in message for name in _EDIT_TOOL_NAMES)
    assert "the harness's prompt sections, skills with your edit tools" in message, "it names what the agent can edit"


def test_the_repair_settings_are_read_and_checked(tmp_path, final_checks):
    path = tmp_path / "orchestrating.yaml"
    path.write_text("agent_proposer:\n  max_repair_rounds: 3\n  repair_max_iterations: 6\n", encoding="utf-8")
    config = load_agent_proposer_config(path)
    assert (config.max_repair_rounds, config.repair_max_iterations) == (3, 6)
    assert (AgentProposerConfig().max_repair_rounds, AgentProposerConfig().repair_max_iterations) == (2, 8)
    for bad in ({"max_repair_rounds": -1}, {"repair_max_iterations": 1}):
        with pytest.raises(ValueError):
            AgentProposerConfig.from_dict(bad)


@pytest.mark.parametrize("key", ["max_repair_rounds", "repair_max_iterations"])
def test_the_yaml_repair_settings_are_refused_while_the_final_checks_are_off(tmp_path, key):
    path = tmp_path / "orchestrating.yaml"
    path.write_text(f"agent_proposer:\n  {key}: 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"{key} has no effect while FINAL_CHECKS is off"):
        load_agent_proposer_config(path)


def test_the_turn_rail_can_be_given_a_new_limit_for_a_later_run():
    added: list[str] = []

    async def add_messages(message):
        added.append(message.content)

    def fresh_run():
        return SimpleNamespace(
            extra={},
            retry_attempt=0,
            inputs=SimpleNamespace(tools=["write_draft"]),
            context=SimpleNamespace(add_messages=add_messages),
        )

    rail = FinalTurnRail(10, "LAST", warning_turns=3, warning="Wrap up now.")
    rail.set_limits(3)
    run = fresh_run()
    for _ in range(3):
        asyncio.run(rail.before_model_call(run))

    assert added[0] == system_reminder("Turn 1 of 3.")
    assert added[1] == system_reminder("Turn 2 of 3."), "the countdown is off for the new limit"
    assert added[2] == system_reminder("LAST")
    assert run.inputs.tools is None


def test_a_later_run_can_ask_for_a_different_last_reply():
    added: list[str] = []

    async def add_messages(message):
        added.append(message.content)

    rail = FinalTurnRail(5, "LAST")
    rail.set_limits(1, note=agent_prompt.REPAIR_FINAL_TURN_NOTE)
    run = SimpleNamespace(
        extra={},
        retry_attempt=0,
        inputs=SimpleNamespace(tools=["write_draft"]),
        context=SimpleNamespace(add_messages=add_messages),
    )
    asyncio.run(rail.before_model_call(run))
    assert added == [system_reminder(agent_prompt.REPAIR_FINAL_TURN_NOTE)]


def test_compaction_keeps_the_request_not_the_rail_notes_as_the_last_user_message(tmp_path):
    """The compressors keep the last real user message's round whole; the rails' notes must not take its place."""
    from openjiuwen.core.context_engine.processor.forked.compressor.base import find_last_real_user_message_index
    from openjiuwen.core.foundation.llm import AssistantMessage, UserMessage

    from library.algorithms.wallace.operators._shared.wallace.subagent_core.research import CandidateChangesRail

    messages = [UserMessage(content="the request")]

    async def add_messages(message):
        messages.append(message)

    ctx = SimpleNamespace(
        extra={},
        retry_attempt=0,
        inputs=SimpleNamespace(tools=["write_draft"]),
        context=SimpleNamespace(add_messages=add_messages),
    )
    asyncio.run(CandidateChangesRail(_editor(tmp_path).current_changes).before_model_call(ctx))
    rail = FinalTurnRail(2, "LAST", warning_turns=1, warning="Wrap up now.")
    asyncio.run(rail.before_model_call(ctx))
    messages.append(AssistantMessage(content="working"))
    asyncio.run(rail.before_model_call(ctx))

    assert len(messages) == 5
    assert find_last_real_user_message_index(messages) == 0


def test_the_wrap_up_notes_point_at_the_finish_section_of_the_system_prompt():
    """The system prompt survives compaction, so the notes name its [FINISH] section instead of restating it."""
    for text in (agent_prompt.TURN_LIMIT_WARNING, agent_prompt.FINAL_TURN_NOTE):
        assert "final summary, as [FINISH] says" in text
    assert "[FINISH]" in agent_prompt.AGENT_RULES
    assert "[FINISH]" not in agent_prompt.REPAIR_FINAL_TURN_NOTE, "a repair round asks for its own short summary"


# -- tools and rails ---------------------------------------------------------------------

_TOOL_SOURCE = """from openjiuwen.core.foundation.tool import Tool, ToolCard


class CheckTool(Tool):
    def __init__(self):
        super().__init__(
            ToolCard(
                id="check_tool",
                name="check_tool",
                description="Checks the given payload.",
                input_params={"type": "object", "properties": {}, "required": []},
            )
        )

    async def invoke(self, inputs, **kwargs):
        return {"ok": True}

    async def stream(self, inputs, **kwargs):
        if False:
            yield inputs
"""

_RAIL_SOURCE = """from openjiuwen.core.single_agent.rail.base import AgentRail


class StepRail(AgentRail):
    priority = 90

    async def before_model_call(self, ctx):
        return None
"""


def _code_editor(tmp_path, **config) -> CandidateEditor:
    editor = _editor(tmp_path)
    editor.config = AgentProposerConfig(**config)
    return editor


def _write_code(surface: str, name: str, text: str) -> dict:
    return {"surface": surface, "name": name, "text": text}


def test_the_agent_may_change_tools_and_rails_by_default():
    assert AgentProposerConfig().surfaces == ("prompt_section", "skill", "tool", "rail")


def test_a_tool_and_a_rail_are_written_and_removed_by_their_class(tmp_path):
    editor = _code_editor(tmp_path)
    package = editor.package

    assert _write(editor, _write_code("tool", "CheckTool", _TOOL_SOURCE)).startswith("Committed: add tool 'CheckTool'")
    assert _write(editor, _write_code("rail", "StepRail", _RAIL_SOURCE)).startswith("Committed")
    assert (package / "tools" / "CheckTool.py").read_text(encoding="utf-8") == _TOOL_SOURCE
    assert editor.read("rail", "StepRail") == _RAIL_SOURCE
    assert "CheckTool" in editor.read("tool", "")
    assert editor.failed_checks() == [], "the candidate with both loads"
    assert editor.changed_items() == [("tool", "CheckTool"), ("rail", "StepRail")]

    # A later draw starts from this candidate and removes the rail.
    later = CandidateEditor(
        package, editor.surfaces, config=editor.config, known_task_ids=set(TASKS_BY_ID), role="solver"
    )
    assert asyncio.run(later.remove({"surface": "rail", "name": "StepRail", **_WHY})).startswith("Removed")
    assert not (package / "rails" / "StepRail.py").exists()
    assert later.surfaces.names("rail") == ()
    assert later.failed_checks() == []


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("CheckTool", _TOOL_SOURCE + "\nfrom tools import helper\n", "imports other files of the package"),
        ("Other", _TOOL_SOURCE, "Cannot find class 'Other'"),
        ("CheckTool", "class CheckTool(:\n", "python parse failed in tools/CheckTool.py: invalid syntax"),
        ("CheckTool", _TOOL_SOURCE + "\nimport subprocess\n", "dangerous import 'subprocess'"),
        ("CheckTool", _TOOL_SOURCE + "\nimport os\n", "dangerous import 'os'"),
    ],
)
def test_a_tool_that_would_not_load_fails_its_draft_and_is_not_written(tmp_path, name, text, message):
    editor = _code_editor(tmp_path)
    before = _tested(editor.package)

    reply = asyncio.run(editor.write(_write_code("tool", name, text)))

    assert "fails these checks, so it cannot be committed" in reply and message in reply
    assert asyncio.run(editor.commit({"draft": "d1", **_WHY})).startswith("Not committed: draft d1 fails its checks")
    assert _tested(editor.package) == before and editor.edits == []


def test_a_rail_may_not_import_os_or_pathlib_either(tmp_path):
    editor = _code_editor(tmp_path)
    source = _RAIL_SOURCE + "\nimport os\nfrom pathlib import Path\n"

    reply = asyncio.run(editor.write(_write_code("rail", "StepRail", source)))

    assert "fails these checks" in reply and "dangerous import 'os'" in reply


def test_the_parent_harness_shows_all_four_surfaces(tmp_path):
    editor = _code_editor(tmp_path)
    _write(editor, _write_code("tool", "CheckTool", _TOOL_SOURCE))

    shown = render_harness("n1", editor.surfaces, max_item_chars=5000)

    assert "### Prompt sections (" in shown and "### Skills (" in shown
    assert '<tool name="CheckTool">' in shown and "### Rails (0)" in shown


def test_only_your_tools_names_the_edit_tools_and_every_surface_is_described():
    def prompt(surfaces):
        return agent_prompt.agent_system_prompt(
            surfaces=surfaces,
            focus_task_ids=["a"],
            max_item_chars=100,
            rules=BranchingConfig().placement_rules,
            max_iterations=10,
            max_research_calls=2,
            write_tool="write_draft",
            edit_tool="edit_draft",
            commit_tool="commit_draft",
            remove_tool="remove_harness_item",
            read_tool="read_harness_item",
            task_tool="task_tool",
            researcher="researcher",
        )

    text = prompt(("prompt_section", "skill"))
    tools, elsewhere = _split_your_tools(text)
    for name in _EDIT_TOOL_NAMES:
        assert name in tools and name not in elsewhere, f"{name}: a change to the edit tools changes [YOUR TOOLS] only"
    assert "at most 100 characters of new text" in text and "Allowed surfaces: prompt_section, skill." in text
    assert "An example is no way around this." in text, "rule 1 keeps answers out of examples too"
    assert "in a prompt section, in a skill's SKILL.md or any other file of a skill, or in a tool or a rail" in text
    assert "translated, given other numbers or cut into parts" in text
    assert "none may hold the answer of such a task" in text and "make one up" in text
    assert "named by its class" in text, "tools and rails are described even when they may not change"
    assert "subclass of Tool" in text and "subclass of AgentRail" in text, "each kind names its base class"
    assert "ctx.request_force_finish(result)" in text and "ctx.inputs.response" in text
    assert "cannot import any other file of the harness" in text and "priority 30" in text
    assert "{" not in text, "every field is filled"


def test_the_search_section_states_the_blank_root_gate_in_tasks_passed_not_episodes():
    """The gate nets pass sets, so [THE SEARCH] says what passing a task is, and counts the gate in tasks."""
    default = agent_prompt.search_section(BranchingConfig().placement_rules)
    assert "a node passes a task only when it passes it in at least 3 of its 4 episodes." in default
    assert "starts a lineage of its own if it passes at least 2 more tasks than its parent. Otherwise" in default
    assert "summed" not in default and "{" not in default

    limited = BranchingConfig(
        blank_root_net_passes=1, enforce_loss_limit=True, gap_rule=GapRuleConfig(task_episodes=5, pass_threshold=4)
    )
    for for_researcher in (False, True):
        text = agent_prompt.search_section(limited.placement_rules, for_researcher=for_researcher)
        assert "at least 4 of its 5 episodes." in text
        assert "at least 1 more task than its parent, and it loses at most 1 task against its parent." in text


def test_the_search_section_states_the_gain_gap_and_whether_a_gain_is_needed():
    """``gain_gap`` fills "Gains and losses" and ``require_gain`` "Placement", each from its own rule."""
    gap_rule = GapRuleConfig(gain_gap=1)  # 1, so that it is not the gate's default of 2
    loose = agent_prompt.search_section(BranchingConfig(gap_rule=gap_rule).placement_rules)
    assert "passes it in 1 or more episodes more, and loses it when it passes it in 1 or more episodes fewer." in loose
    assert "placed under its parent if it loses no task against it. Otherwise" in loose
    assert "the nearest node above its parent that it loses no task against." in loose

    strict = agent_prompt.search_section(BranchingConfig(require_gain=True, gap_rule=gap_rule).placement_rules)
    assert "passes it in 1 or more episodes more" in strict
    assert "placed under its parent if it gains a task and loses none against it. Otherwise" in strict
    assert "the nearest node above its parent that it gains a task on and loses none against." in strict


def test_both_prompts_of_a_draw_state_the_placement_rules_the_draw_carries(tmp_path):
    """The rules reach both prompts from the draw, so neither states another gate than placement applies."""
    package = _plugin_package(tmp_path / "seed")
    proposer = _proposer()
    surfaces = read_harness_surfaces(package)
    rules = BranchingConfig(blank_root_net_passes=5).placement_rules
    assignment = replace(_assignment(_refs(tmp_path, package)), rules=rules)
    gate = "starts a lineage of its own if it passes at least 5 more tasks than its parent."

    system = proposer.build_agent_messages(assignment, surfaces, ["task1"], {})[0][0]["content"]
    assert gate in system and "You are one of many proposers" in system

    editor = CandidateEditor(package, surfaces, config=proposer.config, known_task_ids=set(TASKS_BY_ID), role="solver")

    async def subagent_prompt():
        await Runner.start()
        try:
            _, research = await proposer._build_agent(
                assignment,
                editor,
                ["task1"],
                system_prompt="s",
                briefing="b",
                tree_state=tmp_path / "tree_state.yaml",
                log=AgentLog(tmp_path / "log.jsonl"),
            )
            return research.system_prompt
        finally:
            await Runner.stop()

    research = asyncio.run(subagent_prompt())
    assert gate in research and "The proposer you work for is one of many proposers" in research


# -- the rail runtime contract -----------------------------------------------------------

_BAD_RAIL_SOURCE = """from openjiuwen.core.single_agent.rail.base import AgentRail


class StepRail(AgentRail):
    async def before_model_call(self, ctx):
        if ctx.extra.get("remaining_iterations") == 1:
            return None
"""


def test_the_rail_contract_runs_on_the_changed_rails_and_the_drafted_one(tmp_path):
    editor = _code_editor(tmp_path)
    assert _write(editor, _write_code("rail", "StepRail", _RAIL_SOURCE)).startswith("Committed")
    assert editor.changed_rail_files() == ["rails/StepRail.py"]
    assert editor.failed_checks() == []

    # A rail that breaks the host contract loads, so only the contract check stops its draft.
    bad = _BAD_RAIL_SOURCE.replace("StepRail", "BadRail")
    reply = asyncio.run(editor.write(_write_code("rail", "BadRail", bad)))

    assert reply.startswith("Draft d2 (add rail 'BadRail') fails these checks")
    (failure,) = editor.drafts["d2"].failures
    assert failure.startswith("rail_runtime_contract:rails/BadRail.py: ")
    assert "BadRail" not in editor.surfaces.names("rail")


def test_a_failed_check_is_shown_without_the_role_but_an_item_named_like_it_keeps_its_name():
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.static_checks import VerificationCheck

    def shown(name):
        return _render(VerificationCheck(name=name, status="failed", error="bad"), "solver")

    assert shown("harness_load:solver") == "harness_load: bad"
    assert shown("tool_schema:solver:CheckTool") == "tool_schema:CheckTool: bad"
    assert shown("tool_schema:solver:solver") == "tool_schema:solver: bad", "the tool's own name stays"
    assert shown("rail_file:solver/rails/R.py") == "rail_file:rails/R.py: bad"
    assert _render(VerificationCheck(name="", status="failed", error="bad"), "solver") == "bad"


def test_a_research_prompt_without_the_search_section_does_not_point_to_it():
    def prompt(search):
        return research_system_prompt(
            node_id="seed", focus_task_ids=["a"], max_report_chars=100, max_iterations=3, briefing="b", search=search
        )

    assert "[THE SEARCH]" not in prompt("")
    assert "why a dead one is ([THE SEARCH])" in prompt("[THE SEARCH]\nHow the search works.")


def test_the_main_agent_has_the_web_tools_only_when_web_tools_is_on(tmp_path, monkeypatch):
    # free_search is registered only with a free-search backend switched on, as run_wallace.py switches it on:
    # with it on, web_tools alone decides.
    monkeypatch.setenv("FREE_SEARCH_DDG_ENABLED", "1")
    package = _plugin_package(tmp_path / "seed")

    async def tools_of(proposer):
        await Runner.start()
        try:
            agent, _, _, _ = await _built_agents(proposer, tmp_path, package)
            return {name: agent.ability_manager.get(name) is not None for name in ("free_search", "fetch_webpage")}
        finally:
            await Runner.stop()

    closed = AgentProposer(
        agent_config=AgentProposerConfig(max_iterations=10, warning_turns=3, web_tools=False),
        research_config=ResearchSubagentConfig(max_iterations=5),
        tasks_by_id=TASKS_BY_ID,
        chat=_ScriptedChat(),
        agent_model=_model(),
    )
    assert asyncio.run(tools_of(_proposer())) == {"free_search": True, "fetch_webpage": True}
    assert asyncio.run(tools_of(closed)) == {"free_search": False, "fetch_webpage": False}
    # With no free-search backend, the agent gets the page fetch alone.
    monkeypatch.delenv("FREE_SEARCH_DDG_ENABLED")
    monkeypatch.delenv("FREE_SEARCH_BING_ENABLED", raising=False)
    assert asyncio.run(tools_of(_proposer())) == {"free_search": False, "fetch_webpage": True}


def test_the_system_prompt_names_the_web_tools_only_when_the_agent_has_them():
    from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts import agent_prompt

    names = {
        name: name
        for name in ("write_tool", "edit_tool", "commit_tool", "remove_tool", "read_tool", "task_tool", "researcher")
    }
    common = dict(
        surfaces=["prompt_section"],
        focus_task_ids=["task1"],
        max_item_chars=100,
        rules=BranchingConfig().placement_rules,
        max_iterations=10,
        max_research_calls=2,
        **names,
    )
    default = agent_prompt.agent_system_prompt(**common)
    closed = agent_prompt.agent_system_prompt(**common, web_tools=False)
    assert agent_prompt.WEB_TOOLS in default and "free_search" not in closed
    assert default.replace(agent_prompt.WEB_TOOLS, "") == closed
    fetch_only = agent_prompt.agent_system_prompt(**common, web_search=False)
    assert agent_prompt.WEB_FETCH_TOOL in fetch_only and "free_search" not in fetch_only
    assert default.replace(agent_prompt.WEB_TOOLS, agent_prompt.WEB_FETCH_TOOL) == fetch_only
    assert AgentProposerConfig.from_dict({}).web_tools is True
    assert AgentProposerConfig.from_dict({"web_tools": False}).web_tools is False
    with pytest.raises(ValueError, match="web_tools must be true or false"):
        AgentProposerConfig.from_dict({"web_tools": "false"})
