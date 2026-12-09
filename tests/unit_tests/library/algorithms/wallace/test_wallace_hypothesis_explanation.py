# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The hypothesis and explanation calls every proposer makes (``proposer_core/base.py``).

A scripted proposer carries the draws here: it has the fewest moving parts.  No model: a chat that
answers each kind of call from its own script stands in for it.
"""

import asyncio
import json

import pytest

from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import AgentProposerConfig
from library.algorithms.wallace.operators._shared.wallace.proposer_core.explanation import (
    parse_explanation,
    render_notes,
    render_summaries,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.hypothesis import parse_hypothesis
from tests.unit_tests.library.algorithms.wallace._wallace_proposer_helpers import (
    TASKS_BY_ID,
    _assignment,
    _plugin_package,
    _refs,
    _reply,
    _ScriptedProposer,
    _side_call,
)

_ADD = {"surface": "prompt_section", "operation": "add", "name": "verify", "text": "Verify first."}
_CLAIMS = json.dumps({"claims": ["The agent stops before it runs the tests (task1).", "  "]})
_EXPLAINED = json.dumps({"explanation": "Adds a verify step for the claim about stopping early."})


class _Chat:
    """Answers each kind of call from its own script, in order, and keeps each call's messages."""

    def __init__(self, *, hypothesis=(), explanation=(), improver=()) -> None:
        self.replies = {"hypothesis": list(hypothesis), "explanation": list(explanation), "": list(improver)}
        self.messages = {"hypothesis": [], "explanation": [], "": []}

    async def __call__(self, messages):
        kind = _side_call(messages)
        self.messages[kind].append(messages)
        await asyncio.sleep(0)  # let a second draw reach the same lock
        return self.replies[kind].pop(0)


class _Digesters:
    def __init__(self, digests):
        self.digests = digests

    async def run(self, assignment):
        return self.digests


def _proposer(chat, digests=None) -> _ScriptedProposer:
    digesters = _Digesters(digests) if digests is not None else None
    return _ScriptedProposer(config=AgentProposerConfig(), tasks_by_id=TASKS_BY_ID, chat=chat, digesters=digesters)


def _record(output_dir) -> dict:
    return json.loads((output_dir / "proposer" / "record.json").read_text(encoding="utf-8"))


def test_the_hypothesis_is_written_from_the_digests_and_the_explanation_from_the_diff_and_the_hypothesis(tmp_path):
    parent_refs = _refs(tmp_path, _plugin_package(tmp_path / "parent"))
    chat = _Chat(hypothesis=[_CLAIMS], explanation=[_EXPLAINED], improver=[_reply(_ADD)])
    proposer = _proposer(chat, digests={"task1": "The agent said it was done. It never ran the tests."})
    output_dir = tmp_path / "candidates" / "c0001"

    proposal = asyncio.run(proposer.propose(_assignment(parent_refs), output_dir=output_dir))

    assert proposal.status == "success"
    assert proposal.hypothesis == "- The agent stops before it runs the tests (task1)."
    assert proposal.explanation == "Adds a verify step for the claim about stopping early."
    (hypothesize,) = chat.messages["hypothesis"]
    assert "It never ran the tests." in hypothesize[1]["content"]
    assert "## Harness (node seed)" in hypothesize[1]["content"]
    assert "no digest of this task's episodes could be made" in hypothesize[1]["content"], "task2 and task3 have none"
    (explain,) = chat.messages["explanation"]
    user = explain[1]["content"]
    assert "## Hypothesis (about node seed)\n- The agent stops before it runs the tests (task1)." in user
    assert "## Harness after the change (node c0001)" in user and "Verify first." in user
    assert "## Diff (node seed to node c0001, changed files only)" in user and "+Verify first." in user
    assert "(none: the proposer left no notes)" in user, "the scripted proposer keeps no notes per edit"
    assert "## Proposer's summaries\n(none: the proposer left no summary)" in user, "nor a summary"
    assert "passed" not in user.split("## Diff")[0].split("## Hypothesis")[1], "the call sees no results"
    record = _record(output_dir)
    assert (record["hypothesis"]["status"], record["explanation"]["status"]) == ("written", "written")
    for name in ("hypothesis_prompt.json", "hypothesis_reply.txt", "explanation_prompt.json"):
        assert (output_dir / "proposer" / name).is_file(), name
    # The candidate's one diff, against the node it was drawn from, beside its refs.
    assert list(output_dir.rglob("*.diff")) == [output_dir / "change.diff"]
    assert "+Verify first." in (output_dir / "change.diff").read_text(encoding="utf-8")

    # A restart gives the candidate back with both, and pays for no call.
    again = _Chat()
    replayed = asyncio.run(_proposer(again, digests={}).propose(_assignment(parent_refs), output_dir=output_dir))
    assert (replayed.hypothesis, replayed.explanation) == (proposal.hypothesis, proposal.explanation)
    assert not any(again.messages.values())


def test_an_unreadable_reply_gets_one_more_call_and_a_failed_call_costs_only_its_text(tmp_path):
    parent_refs = _refs(tmp_path, _plugin_package(tmp_path / "parent"))
    chat = _Chat(
        hypothesis=["not json", json.dumps({"claims": []})],
        explanation=["not json", _EXPLAINED],
        improver=[_reply(_ADD)],
    )
    output_dir = tmp_path / "candidates" / "c0001"

    proposal = asyncio.run(
        _proposer(chat, digests={"task1": "A digest."}).propose(_assignment(parent_refs), output_dir=output_dir)
    )

    assert (proposal.status, proposal.hypothesis) == ("success", "")
    assert proposal.explanation == "Adds a verify step for the claim about stopping early."
    record = _record(output_dir)
    assert record["hypothesis"]["status"] == "failed" and record["hypothesis"]["unreadable_replies"] == 2
    assert record["explanation"]["status"] == "written" and record["explanation"]["unreadable_replies"] == 1
    assert record["explanation"]["rounds"] == 1, "a reply read on its second try needs no second round"
    assert (output_dir / "proposer" / "explanation_reply_2.txt").is_file()
    assert "(none: no hypothesis was written for this draw)" in chat.messages["explanation"][0][1]["content"]


def test_a_failed_explanation_leaves_the_candidate_to_be_tested_and_nothing_to_explain_makes_no_call(tmp_path):
    parent_refs = _refs(tmp_path, _plugin_package(tmp_path / "parent"))
    chat = _Chat(explanation=["no", "still no", "no again", "never"], improver=[_reply(_ADD), _reply(_ADD)])
    proposer = _proposer(chat)

    first = asyncio.run(proposer.propose(_assignment(parent_refs), output_dir=tmp_path / "candidates" / "c0001"))
    duplicate = asyncio.run(
        proposer.propose(_assignment(parent_refs, index=2), output_dir=tmp_path / "candidates" / "c0002")
    )

    assert (first.status, first.explanation) == ("success", "")
    explained = _record(tmp_path / "candidates" / "c0001")["explanation"]
    assert (explained["status"], explained["rounds"], explained["unreadable_replies"]) == ("failed", 2, 4)
    assert duplicate.status == "duplicate"
    assert len(chat.messages["explanation"]) == 4, "two rounds of two tries for the first, none for the duplicate"
    assert _record(tmp_path / "candidates" / "c0001")["hypothesis"]["status"] == "skipped"


def test_an_explanation_call_that_fails_gets_a_second_round_with_its_own_files(tmp_path):
    """The first round fails (two unreadable replies, or a transport failure); the second writes it."""
    parent_refs = _refs(tmp_path, _plugin_package(tmp_path / "parent"))
    chat = _Chat(explanation=["no", "still no", _EXPLAINED], improver=[_reply(_ADD)])
    output_dir = tmp_path / "candidates" / "c0001"

    proposal = asyncio.run(_proposer(chat).propose(_assignment(parent_refs), output_dir=output_dir))

    assert proposal.explanation == "Adds a verify step for the claim about stopping early."
    explained = _record(output_dir)["explanation"]
    assert (explained["status"], explained["rounds"]) == ("written", 2)
    folder = output_dir / "proposer"
    for name in ("explanation_reply.txt", "explanation_reply_2.txt", "explanation_round_2_reply.txt"):
        assert (folder / name).is_file(), name


def test_the_replies_are_read_strictly():
    assert parse_hypothesis(json.dumps({"claims": ["one\nclaim", "two"]})) == "- one claim\n- two"
    assert parse_explanation(json.dumps({"explanation": " Line one.\nLine two. "})) == "Line one.\nLine two."
    for text, parse in (
        ("{}", parse_hypothesis),
        (json.dumps({"claims": ["  "]}), parse_hypothesis),
        (json.dumps({"explanation": ""}), parse_explanation),
        ("plain text", parse_explanation),
    ):
        with pytest.raises(ValueError):
            parse(text)


def test_the_notes_block_lists_every_edit_in_order():
    text = render_notes(
        [
            {
                "operation": "add",
                "surface": "skill",
                "name": "checks",
                "path": "SKILL.md",
                "target_task_ids": ["t1"],
                "explanation": "Why one.",
            },
            {"operation": "modify", "surface": "prompt_section", "name": "lesson", "explanation": ""},
            {
                "operation": "modify",
                "surface": "skill",
                "name": "checks",
                "path": "SKILL.md",
                "round": 2,
                "explanation": "Fixed the frontmatter.",
            },
        ]
    )

    assert '1. add skill "checks", file "SKILL.md"\n   Meant to improve: t1\n   Why: Why one.' in text
    assert '2. modify prompt_section "lesson"\n   Meant to improve: (not given)\n   Why: (no note)' in text
    assert '3. modify skill "checks", file "SKILL.md", in repair round 2\n' in text


def test_the_summaries_block_shows_each_summary_whole_and_fenced_in_order():
    text = render_summaries(
        [
            {"round": 0, "text": "## Changes\nAdded a verify step.\n"},
            {"round": 1, "text": "  "},
            {"round": 2, "text": "Fixed the YAML."},
        ]
    )

    assert text == (
        "## Proposer's summaries\n"
        '### Final summary\n<summary round="0">\n## Changes\nAdded a verify step.\n</summary>\n'
        '### Summary of repair round 2\n<summary round="2">\nFixed the YAML.\n</summary>'
    ), "a blank summary is left out; a summary's own headings stay inside its tag"
    assert render_summaries([]) == "## Proposer's summaries\n(none: the proposer left no summary)"
