# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace's digesters on CO-RSI's episodes: real LiteAgent runs (the stock seed, a scripted local model) placed in
evaluation report items, cleaned into the cleaner's record and digested by the swarm."""

import asyncio
import json

import pytest

from corsi.adapters.shared.backends import create_target
from corsi.agents.liteagent import materialize_benchmark
from library.algorithms.wallace.operators._shared.wallace.corsi.evidence import (
    CorsiEpisodes,
    clean_episode,
    offered_tools,
    report_episodes,
)
from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import render_run
from library.algorithms.wallace.operators._shared.wallace.digester_core.database import TaskDatabase
from library.algorithms.wallace.operators._shared.wallace.digester_core.digesters import DigesterSwarm
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from tests.support.liteagent_http import provider

QUESTION = "What is 6 times 7? Reply with the number only."


def _call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _scripted(*messages):
    """A provider transform that answers the n-th model request with the n-th message (the last one after that)."""
    state = {"requests": 0}

    def transform(response):
        state["requests"] += 1
        message = dict(messages[min(state["requests"], len(messages)) - 1], role="assistant")
        response["choices"][0]["message"] = message
        response["choices"][0]["finish_reason"] = "tool_calls" if message.get("tool_calls") else "stop"

    return transform


def _episode(seed, tmp_path, transform, *, max_turns=6, timeout=60):
    """One real LiteAgent run of ``QUESTION`` on ``seed``: AgentTarget's evidence of it."""
    working = tmp_path / "work"
    working.mkdir(exist_ok=True)
    with provider(transform=transform) as (config, _):
        target = create_target(config, "liteagent", max_turns=max_turns, timeout=timeout)
        answer, trace, _, error = target.run_task(seed, QUESTION, working)
    return dict(task_prompt=QUESTION, answer=answer, trace=trace, error=error, failure_kind=None)


def _item(evidence, *, task_id="t1", repetition=0, correct=0, status="graded", **extra):
    scores = {"correct": correct, "tokens": 6} if status == "graded" else {}
    call = dict(stage="execute", result=dict(output=evidence), error=None, failure_facts={})
    return dict(task_id=task_id, repetition=repetition, status=status, scores=scores, calls=[call], **extra)


@pytest.fixture
def seed(tmp_path):
    return materialize_benchmark(tmp_path / "seed", profile="benchmark-evolution")


@pytest.fixture
def worked(seed, tmp_path):
    """The agent reads its skill (with thinking), runs a command that fails, and answers 41."""
    return _episode(
        seed,
        tmp_path,
        _scripted(
            {
                "content": None,
                "reasoning_content": "Read the skill first.",
                "tool_calls": [_call("c1", "read_skill", {"skill": "main"})],
            },
            {"content": "Checking.", "tool_calls": [_call("c2", "shell", {"command": "cat missing.txt"})]},
            {"content": "41"},
        ),
    )


def test_a_liteagent_episode_is_the_cleaners_record_of_its_conversation_and_tool_calls(seed, worked):
    (episode,) = report_episodes({"items": [_item(worked, public_feedback=dict(reference_answers="42"))]})
    run = clean_episode(
        episode,
        metric="correct",
        reference_answer=episode.reference_answer,
        skills=("main",),
        tools=offered_tools(seed),
        judge="script_based",
    )
    text = render_run(run)

    assert run.source == "solver_trajectory" and run.system_prompt.startswith(
        (seed / "prompts/system.md").read_text(encoding="utf-8").strip()
    )
    assert [(step.role, step.tool) for step in run.steps] == [
        ("user", ""),
        ("assistant", ""),
        ("tool", "read_skill"),
        ("assistant", ""),
        ("tool", "shell"),
        ("assistant", ""),
    ]
    assert run.steps[0].text == QUESTION and run.steps[1].reasoning == "Read the skill first."
    assert run.steps[1].calls == ("read_skill",) and run.steps[2].status == "ok"
    shell = run.steps[4]
    assert (shell.command, shell.exit_code, shell.status) == ("cat missing.txt", 1, "failed")
    assert "missing.txt" in shell.text, "The shell tool's output, out of its JSON"
    assert run.steps[5].text == "41"
    assert text.startswith(
        "# Episode t1\nOutcome: not resolved (score 0)\nReference answer: 42\n"
        "Judge: a script; the final message must equal the reference answer exactly, with no other text\n"
        "Ended: with a final message\nTools given: shell, read_skill\n"
        "Tool calls: read_skill ×1 (S003); shell ×1 (S005)\nSkills given: main\n"
        "Skill use: main: opened by the agent at S003\nTests: not reported by the judge\nPatch: not reported\n"
        "Changed files: none\nFailed commands: S005\n"
    )


def test_the_swarm_digests_failed_and_passed_episodes_without_the_candidates_harness(seed, worked, tmp_path):
    report = {
        "items": [_item(worked, public_feedback=dict(reference_answers="42")), _item(worked, repetition=1, correct=1)]
    }
    episodes = CorsiEpisodes({"B": [report]}, metric="correct", harnesses={"B": seed})
    chats = []

    async def chat(messages):
        chats.append(messages)
        return '{"cuts": [], "actions": {}}'

    database = TaskDatabase(tmp_path / "db")
    swarm = DigesterSwarm(
        chat=chat,
        db_conn=database,
        log_dir=tmp_path / "digests",
        episodes=episodes,
        references=episodes.references(),
    )
    draw = Draw(draw=1, node_id="B", harness_refs_path="", focus_task_ids=("t1",), priority=1.0)
    digests = asyncio.run(swarm.run(draw))

    assert list(digests) == ["t1"] and "Reference answer: 42" in digests["t1"]
    assert len(chats) == 2 and asyncio.run(database.passed_episodes("B")) == {"t1": ["r002"]}
    record = next(messages[1]["content"] for messages in chats if "Outcome: not resolved" in messages[1]["content"])
    assert '⟪the prompt section "system" is left out (' in record, "The candidate's own prompt is not evidence"
    assert '⟪the skill file "main" is left out (' in record
    skill = (seed / "skills/main/SKILL.md").read_text(encoding="utf-8").split("---")[-1].strip()
    assert skill.splitlines()[0] not in record


def test_a_run_that_ends_at_its_turn_limit_hit_the_step_limit(seed, tmp_path):
    evidence = _episode(
        seed,
        tmp_path,
        _scripted({"content": None, "tool_calls": [_call("c1", "shell", {"command": "echo hi"})]}, {"content": ""}),
        max_turns=2,
    )
    (episode,) = report_episodes({"items": [_item(evidence)]})
    run = clean_episode(episode, metric="correct", max_turns=2)

    assert run.outcome.hit_step_limit and run.outcome.iterations_used == 2
    assert run.outcome.termination_reason == "llm_error: model returned no final answer text"
    assert "Ended: by the step limit (2 model calls)" in render_run(run)
    assert [step.status for step in run.steps if step.role == "tool"] == ["ok"]


def test_a_run_stopped_before_it_returned_is_read_from_the_runtimes_events(seed, tmp_path):
    evidence = _episode(
        seed,
        tmp_path,
        _scripted({"content": "Waiting.", "tool_calls": [_call("c1", "shell", {"command": "sleep 120"})]}),
        timeout=20,  # room for LiteAgent to start and send its first request on a loaded machine
    )
    (episode,) = report_episodes({"items": [_item(evidence, status="error", reason="Agent execution failed")]})
    run = clean_episode(episode, metric="correct")

    assert evidence["error"] and run.source == "runtime_events" and run.system_prompt == ""
    assert run.steps[0].text == QUESTION and run.steps[1].text == "Waiting."
    assert run.outcome.resolved is None and run.outcome.result_type == "error"
    assert any("the run stopped before it returned its conversation" in note for note in run.notes)


def test_an_item_that_never_ran_is_no_episode_and_a_grading_failure_is_the_platforms(worked):
    items = [
        dict(task_id="t0", repetition=0, status="not_started", scores={}, calls=[]),
        _item(
            worked, status="error", failed_stage="grade", reason="Grading failed; private grading diagnostics withheld"
        ),
    ]
    (episode,) = report_episodes({"items": items})
    outcome = clean_episode(episode, metric="correct").outcome

    assert episode.task_id == "t1" and outcome.resolved is None
    assert outcome.execution_error == "grading failed: Grading failed; private grading diagnostics withheld"


def test_a_benchmarks_reference_answers_are_the_episodes_and_not_repeated_as_feedback(worked):
    from adapters.benchmarks.searchqa.benchmark import _answer_aliases
    from corsi.adapters.benchmarks.pinned_data import encode

    expected = encode(["Paris", "paris, France", "Ville-Lumière"]).decode()  # SearchQA's private answer text
    feedback = dict(reference_answers=_answer_aliases(expected), execution_summary="answered")
    (episode,) = report_episodes({"items": [_item(worked, public_feedback=feedback)]})

    assert episode.reference_answer == expected, "The same text Wallace showed when it read SearchQA's answers"
    assert episode.public_feedback == dict(execution_summary="answered")
    (bare,) = report_episodes({"items": [_item(worked)]})
    assert bare.reference_answer == "" and bare.public_feedback == {}
