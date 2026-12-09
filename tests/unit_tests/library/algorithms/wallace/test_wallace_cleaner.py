# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The cleaner (``digester_core/cleaner.py``): a file ``result.json`` names that cannot be read leaves a note.

No model: one small task folder under ``tmp_path``.
"""

import json
from pathlib import Path

from library.algorithms.wallace.operators._shared.wallace.digester_core.assemble import (
    Reply,
    build_digest,
    number_record,
)
from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import (  # noqa: PLC2701
    WRAPPER_CUT_NOTE,
    Step,
    _harness_use,
    clean_run,
    find_wrapper,
    render_run,
)

_PATCH_NOTE = "the patch could not be read (PermissionError): it is not shown"
_LOG_NOTE = "the judge's whole log could not be read (PermissionError), and no copy of it was kept"
_COPY_NOTE = (
    "the judge's whole log could not be read (PermissionError): this is the copy kept with the outcome, which holds "
    "all of it"
)


def _task_dir(tmp_path: Path, *, excerpt: str = "") -> Path:
    """A task folder whose result.json names a test log and a patch, both on disk."""
    task_dir = tmp_path / "cases" / "c001_x"
    task_dir.mkdir(parents=True)
    (task_dir / "test_output.txt").write_text("FAIL: test_x (app.tests.T)\n", encoding="utf-8")
    (task_dir / "model.patch").write_text("diff --git a/f.py b/f.py\n", encoding="utf-8")
    metadata = {
        "test_output_path": str(task_dir / "test_output.txt"),
        "model_patch_path": str(task_dir / "model.patch"),
    }
    if excerpt:
        metadata["test_output_excerpt"] = excerpt
    result = {
        "case_id": "a",
        "evaluation": {"passed": False, "metadata": metadata},
        "result": {"result_type": "answer"},
    }
    (task_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return task_dir


def _unreadable(monkeypatch, *names: str) -> None:
    """Reading a file of one of ``names`` raises, as for a file with no read permission."""
    real = Path.read_text

    def read_text(self, *args, **kwargs):
        if self.name in names:
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)


def test_an_unreadable_patch_or_test_log_is_noted_not_dropped_silently(tmp_path, monkeypatch):
    task_dir = _task_dir(tmp_path)
    whole = clean_run(task_dir)
    assert whole.patch and whole.test_log is not None, "Both files are read when they can be"
    assert _PATCH_NOTE not in whole.notes and _LOG_NOTE not in whole.notes
    _unreadable(monkeypatch, "model.patch", "test_output.txt")

    run = clean_run(task_dir)

    assert run.patch == "" and run.test_log is None
    assert _PATCH_NOTE in run.notes and _LOG_NOTE in run.notes


def test_an_unreadable_test_log_falls_back_to_the_copy_in_result_json_and_says_why(tmp_path, monkeypatch):
    task_dir = _task_dir(tmp_path, excerpt="FAIL: test_x (app.tests.T)\n")
    _unreadable(monkeypatch, "test_output.txt")

    run = clean_run(task_dir)

    assert run.test_log is not None and run.test_log_source == "excerpt"
    assert _COPY_NOTE in run.notes


_FORMAT_RULE = "Respond with only the requested result, as plain digits."


def _answer_task(tmp_path: Path, *, method: str, output: str) -> Path:
    """A task folder of a run that answered ``output``: the task's statement ends with the rule all tasks share."""
    task_dir = tmp_path / "cases" / "c001_x"
    (task_dir / "tr").mkdir(parents=True)
    statement = f"How many gates are there?\n\n{_FORMAT_RULE}"
    messages = [{"role": "system", "content": "You are the solver."}, {"role": "user", "content": statement}]
    solver = {"steps": [{"kind": "llm", "detail": {"messages": messages, "response": {"content": output}}}]}
    (task_dir / "tr" / "solver.jsonl").write_text(json.dumps(solver) + "\n", encoding="utf-8")
    result = {
        "case_id": "a",
        "score": 0.0,
        "evaluation": {"method": method, "passed": False, "reason": "response does not match reference"},
        "result": {"result_type": "answer", "output": output},
    }
    (task_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return task_dir


def test_the_outcome_gives_the_reference_answer_and_the_judge_and_the_task_wrapper_is_in_no_digest(tmp_path):
    """What a proposer needs to tell a wrong value from a right value the judge refused for its form; the wrapper
    every task shares is cut from the run and shown once, before all the digests, not in each one."""
    task_dir = _answer_task(tmp_path, method="script_based", output="The minimum is 7.")
    wrapper = find_wrapper([f"How many gates are there?\n\n{_FORMAT_RULE}", f"What is 2 + 2?\n\n{_FORMAT_RULE}"])

    run = clean_run(task_dir, wrapper=wrapper, reference_answer="7")
    text = render_run(run)
    digest = build_digest(number_record(run), Reply())

    head, _, steps = text.partition("\n## Steps\n")
    assert "Outcome: not resolved (score 0; response does not match reference)\nReference answer: 7\n" in head
    assert "Judge: a script; the final message must equal the reference answer exactly, with no other text" in head
    assert _FORMAT_RULE not in text and _FORMAT_RULE not in digest, "Cut from the task and shown nowhere in the run"
    assert "⟪2 lines of the task wrapper cut, shown once before all the digests⟫" in digest
    assert WRAPPER_CUT_NOTE in steps
    assert "Reference answer: 7" in digest.partition("⟦Agent's system prompt⟧")[0]
    assert wrapper.parts() == (("end", _FORMAT_RULE),), "What the input shows once: the blank line is left out"


def test_a_model_judge_is_named_and_a_task_without_a_reference_answer_gets_neither_line(tmp_path):
    task_dir = _answer_task(tmp_path, method="llm_as_judge", output="7")

    judged = render_run(clean_run(task_dir, reference_answer="7"))
    without = render_run(clean_run(task_dir))

    assert "Judge: a model; it compares the final answer with the reference answer, not the exact text" in judged
    assert "task wrapper" not in judged, "No wrapper was given, so none was cut"
    assert "Reference answer" not in without and "Judge:" not in without


def _tool_episode(tmp_path: Path, tools, *, triggers=()) -> Path:
    """An episode that was offered ``tools`` (as its first model call recorded them), opened the skill "maze" and called
    check_tool once; the evaluator's ``triggers`` are its task-start skill picks."""
    task_dir = tmp_path / "cases" / "c001_x"
    (task_dir / "tr").mkdir(parents=True)
    messages = [{"role": "system", "content": "You are the solver."}, {"role": "user", "content": "Count the gates."}]
    calls = [
        {"id": "c1", "name": "skill_tool", "arguments": json.dumps({"skill_name": "maze"})},
        {"id": "c2", "name": "check_tool", "arguments": json.dumps({"n": 3})},
    ]
    shown = [
        {"role": "tool", "tool_call_id": "c1", "content": "# Maze skill"},
        {"role": "tool", "tool_call_id": "c2", "content": "feasible"},
    ]
    solver = {
        "steps": [
            {"kind": "llm", "detail": {"messages": messages, "tools": tools, "response": {"tool_calls": calls}}},
            {"kind": "tool", "detail": {"tool_name": "skill_tool", "call_args": {"skill_name": "maze"}}},
            {"kind": "tool", "detail": {"tool_name": "check_tool", "call_args": {"n": 3}}},
            {"kind": "llm", "detail": {"messages": messages + shown, "tools": tools, "response": {"content": "7"}}},
        ]
    }
    (task_dir / "tr" / "solver.jsonl").write_text(json.dumps(solver) + "\n", encoding="utf-8")
    result = {
        "case_id": "a",
        "evaluation": {"passed": False},
        "result": {"result_type": "answer", "output": "7"},
        "metadata": {"execution": {"skill_triggers": list(triggers)}},
    }
    (task_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return task_dir


#: A tool list as an episode saved before 2026-11-16 holds it: the whole definitions, as JSON text.
_FULL_TOOLS = json.dumps(
    [
        {"type": "function", "name": name, "description": "...", "parameters": {}}
        for name in ("skill_tool", "bash", "check_tool")
    ]
)
_PINNED = {"attempted": True, "selected_skill_name": "maze", "delivered": True, "reason": "loaded"}


def test_the_outcome_says_which_tools_and_skills_the_agent_was_given_and_which_it_used(tmp_path):
    """Code writes these lines from the run's records, so a tool or skill the agent never used is named as such."""
    unpicked = {"attempted": True, "selected_skill_name": "", "delivered": False, "reason": "no_relevant_skill"}
    run = clean_run(_tool_episode(tmp_path, _FULL_TOOLS, triggers=(_PINNED, unpicked)), skills=("maze", "unused_skill"))

    assert run.harness_use == (
        "Tools given: skill_tool, bash, check_tool",
        "Tool calls: skill_tool ×1 (S003); check_tool ×1 (S004); never called: bash",
        "Skills given: maze, unused_skill",
        "Skill use: maze: pinned into every model call from the start, and opened by the agent at "
        "S003; unused_skill: not pinned, and never opened by the agent",
    )
    head = render_run(run).partition("\n## Steps\n")[0]
    assert "Ended: with a final message\n" + "\n".join(run.harness_use) + "\n" in head
    digest = build_digest(number_record(run), Reply())
    assert "\n".join(run.harness_use) in digest.partition("⟦Agent's system prompt⟧")[0], (
        "The digest's run outcome, which code builds with the steps' text taken out, keeps the skill's name"
    )


def test_an_episode_saved_with_tool_names_only_reads_the_same_and_an_unreadable_list_is_not_recorded(tmp_path):
    names_only = [{"name": "skill_tool", "type": "function"}, {"name": "bash"}, {"function": {"name": "check_tool"}}]
    new = clean_run(_tool_episode(tmp_path / "new", names_only))
    cut = clean_run(_tool_episode(tmp_path / "cut", _FULL_TOOLS[:40] + "...[truncated 900 chars]..."))

    assert new.harness_use == (
        "Tools given: skill_tool, bash, check_tool",
        "Tool calls: skill_tool ×1 (S003); check_tool ×1 (S004); never called: bash",
        "Skill use: maze: opened by the agent at S003",
    ), "Without the harness's skills, only the ones it used are named; nothing was pinned"
    assert cut.harness_use[0] == "Tools given: not recorded", "A list it cannot read is not taken for an empty one"
    assert cut.harness_use[1].startswith("Tool calls: skill_tool ×1 (S003); check_tool ×1 (S004)")
    assert "never called" not in cut.harness_use[1]


def test_a_failed_skill_open_is_not_an_open_and_many_calls_are_cited_by_their_first_and_last():
    steps = [Step(step_id=f"S{n:03d}", role="tool", tool="bash", status="ok") for n in range(1, 7)]
    steps.append(Step(step_id="S007", role="tool", tool="skill_tool", command='{"skill_name": "maze"}', status="error"))

    lines = _harness_use(steps, ("bash", "skill_tool"), ("maze",), ())

    assert lines[1] == "Tool calls: bash ×6 (S001, S002, S003, ..., S006); skill_tool ×1 (S007)"
    assert lines[3] == "Skill use: maze: the agent's call to open it failed at S007", "It never got the skill's text"


def test_a_partial_record_claims_nothing_was_never_used():
    """A run rebuilt from its command log holds its commands only: another tool call, a skill_tool one too, may
    have happened in the part not recorded."""
    steps = [Step(step_id="S001", role="tool", tool="shell", status="ok")]

    lines = _harness_use(steps, ("bash", "skill_tool"), ("maze",), (), partial=True)

    assert lines[1] == "Tool calls: shell ×1 (S001) in the recorded part; the record holds only part of the episode"
    assert lines[3] == "Skill use: maze: not pinned; the record does not show whether the agent opened it"
    assert "never" not in "\n".join(lines)


def test_a_message_record_that_starts_after_a_restart_claims_nothing_was_never_used(tmp_path):
    """The record holds only the end of the episode; its start is in the command record, which keeps shell
    commands only. A tool or skill not seen may have been used there."""
    task_dir = tmp_path / "cases" / "c001_x"
    (task_dir / "tr").mkdir(parents=True)
    messages = [{"role": "system", "content": "You are the agent."}, {"role": "user", "content": "Count the gates."}]
    detail = {
        "messages": messages,
        "tools": [{"name": "skill_tool"}, {"name": "bash"}],
        "response": {"content": "7"},
        "meta": {"omitted_message_count": 6},
    }
    (task_dir / "tr" / "solver.jsonl").write_text(json.dumps({"steps": [{"kind": "llm", "detail": detail}]}) + "\n")
    result = {
        "case_id": "a",
        "evaluation": {"passed": False},
        "result": {"result_type": "answer", "output": "7"},
        "metadata": {"execution": {"command_log": [{"command": "ls", "exit_code": 0, "stdout_excerpt": "a"}]}},
    }
    (task_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")

    run = clean_run(task_dir, skills=("maze",))

    assert run.steps[0].tool == "shell" and "from the command record" in run.steps[0].note, "the restart's start"
    assert run.harness_use[1] == (
        "Tool calls: shell ×1 (S001) in the recorded part; the record holds only part of the episode"
    )
    assert run.harness_use[3] == "Skill use: maze: not pinned; the record does not show whether the agent opened it"


def _cut_command_run(tmp_path: Path, logged: int) -> Path:
    """A whole message record whose one bash command the recorder cut; the command record holds ``logged``
    commands, the first being that command whole."""
    task_dir = tmp_path / "cases" / "c001_x"
    (task_dir / "tr").mkdir(parents=True)
    cut = "echo abc...[truncated 40 chars]"
    messages = [{"role": "system", "content": "You are the agent."}, {"role": "user", "content": "Say abc."}]
    call = {"id": "c1", "name": "bash", "arguments": json.dumps({"command": cut})}
    shown = [{"role": "tool", "tool_call_id": "c1", "content": "abc"}]
    steps = [
        {
            "kind": "llm",
            "detail": {"messages": messages, "tools": [{"name": "bash"}], "response": {"tool_calls": [call]}},
        },
        {"kind": "tool", "detail": {"tool_name": "bash", "call_args": {"command": cut}, "call_result": "abc"}},
        {"kind": "llm", "detail": {"messages": messages + shown, "response": {"content": "abc"}}},
    ]
    (task_dir / "tr" / "solver.jsonl").write_text(json.dumps({"steps": steps}) + "\n", encoding="utf-8")
    log = [{"command": "echo abc" + "c" * 40, "exit_code": 0, "stdout_excerpt": "abc"}]
    log += [{"command": f"true {n}", "exit_code": 0} for n in range(1, logged)]
    result = {
        "case_id": "a",
        "evaluation": {"passed": True},
        "result": {"result_type": "answer", "output": "abc"},
        "metadata": {"execution": {"command_log": log}},
    }
    (task_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return task_dir


def test_a_command_taken_from_a_full_command_record_brings_its_limit_note_but_no_partial_claim(tmp_path):
    """The command record keeps only the first 80 commands: a step that takes its command from it says so. The
    message record is whole, so the outcome may still say which tools were never called."""
    full = clean_run(_cut_command_run(tmp_path / "full", 80))
    short = clean_run(_cut_command_run(tmp_path / "short", 79))

    assert "the command is from the command record" in next(step.note for step in full.steps if step.tool == "bash")
    note = "the command record keeps only the first 80 commands; any later ones are missing"
    assert note in full.notes and note not in short.notes, "only when the record reached its limit"
    assert full.harness_use[1] == "Tool calls: bash ×1 (S003)", "a whole message record: nothing is held back"
