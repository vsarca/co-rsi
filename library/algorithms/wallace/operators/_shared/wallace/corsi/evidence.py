# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CO-RSI's episodes, as Wallace's digester swarm reads them.

CO-RSI keeps an episode in its evaluation report: one item per task and repetition, whose ``execute`` call holds the
Target's evidence (``AgentTarget``: the answer, the error and the trace).  A LiteAgent trace holds the conversation
(``message`` rows: the system prompt, the task, the agent's replies with their thinking and tool calls, and the tool
results it was shown) and the runtime's events (``runtime_event`` rows: ``tool_call`` with the arguments that ran
and the result before and after the rails, ``assistant`` replies, ``run_end`` with the stop reason and the turns).

``CorsiEpisodes`` is the swarm's ``EpisodeSource`` for them, and ``clean_episode`` builds the cleaner's
``CleanedRun`` from one, so the digesters read a CO-RSI episode as they read one of agent-core's evaluator.  What
has no counterpart in CO-RSI is absent: the judge's tests and test log, the patch and the changed files, and skills
pinned before the first turn.  A Train item holds its task's reference answers only when its Benchmark offers them
in the item's public feedback (``REFERENCE_ANSWERS``, e.g. SearchQA's ``train_reference_feedback``).
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import (  # noqa: PLC2701 - the cleaner's own parts
    NO_WRAPPER,
    WRAPPER_CUT_NOTE,
    CleanedRun,
    LogRules,
    RunOutcome,
    SkillTool,
    Step,
    Wrapper,
    _arguments,
    _clean_output,
    _cut_wrapper,
    _dict,
    _exit_status,
    _final_message,
    _harness_use,
    _int,
    _lines,
    _reply_note,
    _text,
)
from library.algorithms.wallace.operators._shared.wallace.digester_core.digesters import _without_harness  # noqa: PLC2701
from library.algorithms.wallace.operators._shared.wallace.digester_core.raw_evidence import RawEvidence, RawTask
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core import liteagent_layout
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import read_harness_surfaces

#: LiteAgent's skill tool (``rails/skills.py``): ``read_skill``, whose ``skill`` names the skill.
LITEAGENT_SKILL_TOOL = SkillTool(name="read_skill", argument="skill")
#: LiteAgent's delegation tool (``rails/subagents.py``), offered when ``agent.yaml`` declares sub-agents.
_DELEGATE_TOOL = "delegate"
#: What LiteAgent's runtime asks after a reply with neither text nor a tool call (``runtime/agent.py``).
_FINAL_ANSWER_NUDGE = "Return the final answer as text."
#: The keys of the shell tool's result (``tools/shell.py``): JSON with the exit code and the combined output.
_SHELL_RESULT = frozenset({"exit_code", "timed_out", "truncated", "output"})
#: Failure kinds of ``AgentTarget.classify_failure`` that are the platform's, not the agent's.
PLATFORM_FAILURES = frozenset({"configuration", "transient"})


@dataclass(frozen=True, slots=True)
class CorsiEpisode:
    """One CO-RSI episode: an evaluation report item (one task, one repetition) and its ``execute`` call's evidence."""

    task_id: str
    repetition: int
    #: The item's terminal state: ``graded``, ``error``, ``cancelled`` or ``not_started``.
    status: str
    scores: Mapping[str, float]
    #: The evaluator's reason for an item that was not graded; empty otherwise.
    reason: str
    #: The stage that failed (``execute`` or ``grade``); empty when none did.
    failed_stage: str
    #: The ``execute`` call's evidence: ``AgentTarget``'s output (``answer``, ``error``, ``trace``, ...).
    evidence: Mapping[str, Any]
    #: The task's reference answer, on a Train item whose Benchmark offers it (``REFERENCE_ANSWERS``); empty otherwise.
    reference_answer: str = ""
    #: The Benchmark's other public feedback on the item; empty when it gave none.
    public_feedback: Mapping[str, Any] = field(default_factory=dict)
    #: The episode's id among its task's episodes of a node (``r001``, ...); ``CorsiEpisodes`` gives it.
    episode_id: str = ""
    #: The folder of the candidate that ran the episode, when known: its prompt sections and skills are left out of
    #: the digest, and its tools and skills are named in the outcome.
    harness_dir: str = ""


def report_episodes(report: Mapping[str, Any]) -> tuple[CorsiEpisode, ...]:
    """The episodes of an evaluation report (or of its operator feedback): each item whose ``execute`` call left
    evidence, by the item's order.  An item that never ran (cancelled before it started) is left out."""
    episodes = []
    for item in report.get("items") or []:
        item = _dict(item)
        outputs = [
            _dict(call.get("result") or call.get("failure_facts")).get("output")
            for call in (_dict(call) for call in item.get("calls") or [])
            if call.get("stage") == "execute"
        ]
        outputs = [output for output in outputs if isinstance(output, dict)]
        if not outputs:
            continue
        scores = _dict(item.get("scores"))
        feedback = _dict(item.get("public_feedback"))
        episodes.append(
            CorsiEpisode(
                task_id=str(item.get("task_id") or ""),
                repetition=_int(item.get("repetition")) or 0,
                status=str(item.get("status") or ""),
                scores={key: value for key, value in scores.items() if isinstance(value, (int, float))},
                reason=str(item.get("reason") or ""),
                failed_stage=str(item.get("failed_stage") or ""),
                evidence=outputs[-1],
                reference_answer=_reference_answer(feedback.get(REFERENCE_ANSWERS)),
                public_feedback={key: value for key, value in feedback.items() if key != REFERENCE_ANSWERS},
            )
        )
    return tuple(episodes)


#: The public-feedback key under which a Benchmark offers a Train task's reference answers: the answers it accepts.
REFERENCE_ANSWERS = "reference_answers"


def _reference_answer(answers: Any) -> str:
    """The reference answer a Benchmark offers, as Wallace shows it: a list of accepted answers as its JSON text
    (exactly the text SearchQA keeps for the task), a single answer as it is; empty when there is none."""
    if isinstance(answers, str):
        return answers
    if isinstance(answers, list) and answers and all(isinstance(answer, str) for answer in answers):
        return json.dumps(answers, ensure_ascii=False)
    return ""


def episode_passed(episode: CorsiEpisode, metric: str) -> bool:
    """Wallace's rule for a pass: graded, with a score of at least 1 on ``metric``."""
    score = episode.scores.get(metric)
    return episode.status == "graded" and isinstance(score, (int, float)) and float(score) >= 1.0


def offered_tools(harness_dir: str | Path) -> tuple[str, ...]:
    """The tools LiteAgent's stock runtime offers a candidate's agent: the tools ``agent.yaml`` selects, ``read_skill``
    when the candidate has a skill and ``delegate`` when it declares sub-agents.  A tool a rail registers is not
    named here; it shows in the outcome only once the agent calls it."""
    package = Path(harness_dir)
    config = liteagent_layout.read_agent(package)
    tools = liteagent_layout.selected(config, "tools")
    tools += [LITEAGENT_SKILL_TOOL.name] if liteagent_layout.skill_folders(package) else []
    tools += [_DELEGATE_TOOL] if liteagent_layout.selected(config, "sub_agents") else []
    return tuple(dict.fromkeys(tools))


class CorsiEpisodes:
    """The swarm's ``EpisodeSource`` on CO-RSI: each node's episodes from its evaluation reports.

    ``reports`` are each node's reports by node id, in the order they were made: a task's episodes take ids ``r001``,
    ``r002``, ... in that order, so a node's ids stay the same while reports are only added after its last; or the
    ids ``episode_ids`` gives, one per report (each node's run numbers, as Wallace names its run folders).
    ``harnesses`` are each node's candidate folder.  ``metric`` is the score a pass needs at least 1 of; ``judge`` is
    how the Benchmark grades (``script_based`` or ``llm_as_judge``, as the cleaner's outcome names them; empty when
    neither); ``max_turns`` is the Target's turn limit, when known.
    """

    def __init__(
        self,
        reports: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        metric: str,
        harnesses: Mapping[str, str | Path] | None = None,
        judge: str = "",
        max_turns: int | None = None,
        episode_ids: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.metric = metric
        self.judge = judge
        self.max_turns = max_turns
        harnesses = dict(harnesses or {})
        #: Node id -> task id -> that task's episodes, in order.
        self.episodes: dict[str, dict[str, list[CorsiEpisode]]] = {}
        for node_id, node_reports in reports.items():
            tasks: dict[str, list[CorsiEpisode]] = {}
            harness = str(harnesses.get(node_id) or "")
            given = list((episode_ids or {}).get(node_id) or [])
            for number, report in enumerate(node_reports):
                for episode in report_episodes(report):
                    episodes = tasks.setdefault(episode.task_id, [])
                    episode_id = given[number] if number < len(given) else f"r{len(episodes) + 1:03d}"
                    episodes.append(replace(episode, episode_id=episode_id, harness_dir=harness))
            self.episodes[node_id] = tasks

    def references(self) -> dict[str, str]:
        """Each task's reference answer by task id, from any episode that holds one: the swarm's ``references``."""
        return {
            episode.task_id: episode.reference_answer
            for tasks in self.episodes.values()
            for episodes in tasks.values()
            for episode in episodes
            if episode.reference_answer
        }

    async def read(self, assignment: Draw, *, task_ids: Collection[str] | None = None) -> RawEvidence:
        wanted = None if task_ids is None else set(task_ids)
        tasks = self.episodes.get(assignment.node_id, {})
        return RawEvidence(
            node_id=assignment.node_id,
            tasks={
                task_id: RawTask(task_id=task_id, episodes=tuple(episodes))
                for task_id, episodes in sorted(tasks.items())
                if episodes and (wanted is None or task_id in wanted)
            },
        )

    def passed(self, task_id: str, episode: Any) -> bool:
        return episode.task_id == task_id and episode_passed(episode, self.metric)

    def episode_id(self, episode: Any) -> str:
        return episode.episode_id

    def clean(
        self, task: RawTask, wrapper: Wrapper, log_rules: Sequence[LogRules] = (), reference_answer: str = ""
    ) -> CleanedRun:
        """The episode ``task`` holds, cleaned, without its candidate's prompt sections and skill files."""
        episode = task.episodes[0]
        sections, skills, tools = {}, None, None
        if episode.harness_dir:
            surfaces = read_harness_surfaces(Path(episode.harness_dir))
            sections = {name: surfaces.section(name).text for name in surfaces.names("prompt_section")}
            skills = surfaces.names("skill")
            tools = offered_tools(episode.harness_dir)
        run = clean_episode(
            episode,
            metric=self.metric,
            rules=log_rules,
            wrapper=wrapper,
            reference_answer=reference_answer or episode.reference_answer,
            skills=skills,
            tools=tools,
            judge=self.judge,
            max_turns=self.max_turns,
        )
        return _without_harness(run, sections, skill_tool=LITEAGENT_SKILL_TOOL)


def clean_episode(
    episode: CorsiEpisode,
    *,
    metric: str,
    rules: Sequence[LogRules] = (),
    wrapper: Wrapper = NO_WRAPPER,
    reference_answer: str = "",
    skills: Sequence[str] | None = None,
    tools: Sequence[str] | None = None,
    judge: str = "",
    max_turns: int | None = None,
) -> CleanedRun:
    """One CO-RSI episode as the cleaner's ``CleanedRun``: the outcome from the item and the run's end, the steps from
    the conversation and the runtime's tool calls.

    ``rules`` clean the output of a command that runs something (``cleaner.load_log_rules``); ``wrapper`` is cut from
    the task's message (``cleaner.find_wrapper``); ``skills`` and ``tools`` are what the candidate offered the agent
    (None: not known).  A run stopped before it returned keeps no conversation: its steps then come from the
    runtime's events, which hold the task, the replies and the tool calls but not the thinking or the system prompt.
    """
    trace = [_dict(row) for row in episode.evidence.get("trace") or []]
    messages = [_dict(row.get("message")) for row in trace if row.get("type") == "message"]
    events = [_dict(row.get("record")) for row in trace if row.get("type") == "runtime_event"]
    # A delegated session's events carry its ``delegation_id``; the conversation is the agent's own.
    own = [event for event in events if not event.get("delegation_id")]
    end = next((event for event in reversed(own) if event.get("kind") == "run_end"), {})
    outcome = _outcome(episode, end, metric=metric, judge=judge, reference_answer=reference_answer, max_turns=max_turns)
    context = _Rules(tuple(rules))
    calls = {str(event.get("tool_call_id")): event for event in own if event.get("kind") == "tool_call"}
    notes: list[str] = []
    recovered = not messages or any(message.get("recovered") for message in messages)
    if recovered:
        system_prompt, raw_steps, source = "", _event_steps(own, context), "runtime_events"
        notes.append(
            "the run stopped before it returned its conversation: the steps come from the runtime's events, which "
            "hold the agent's replies and tool calls but not its thinking or its system prompt"
        )
    else:
        system_prompt, raw_steps = _message_steps(messages, calls, context)
        source = "solver_trajectory"
    delegated = sum(1 for event in events if event.get("delegation_id") and event.get("kind") == "tool_call")
    if delegated:
        notes.append(
            f"the agent's delegated sessions made {delegated} tool calls, which are not shown: each "
            f"{_DELEGATE_TOOL} step shows what its session returned"
        )
    turns = outcome.iterations_used
    if max_turns is not None and turns is not None and turns >= max_turns:
        if not outcome.hit_step_limit:
            notes.append(f"the agent used all {max_turns} turns: its last turn was offered no tools")
    if episode.public_feedback:
        notes.append("the benchmark's feedback: " + json.dumps(episode.public_feedback, ensure_ascii=False))
    if outcome.result_type == "answer" and outcome.output.strip():
        _final_message(raw_steps, outcome.output)
    if wrapper.prefix or wrapper.suffix:
        for step in raw_steps:
            if step["role"] == "user":
                step["text"], cut = _cut_wrapper(step["text"], wrapper)
                if cut:
                    step["note"] = "; ".join(filter(None, [step.get("note"), WRAPPER_CUT_NOTE]))
    width = max(3, len(str(len(raw_steps))))
    steps = tuple(Step(step_id=f"S{number:0{width}d}", **step) for number, step in enumerate(raw_steps, start=1))
    return CleanedRun(
        outcome=outcome,
        source=source,
        system_prompt=system_prompt,
        steps=steps,
        test_log=None,
        test_log_source="",
        patch="",
        notes=tuple(notes),
        harness_use=_harness_use(
            steps, None if tools is None else tuple(tools), skills, (), skill_tool=LITEAGENT_SKILL_TOOL
        ),
    )


### --- The outcome


def _outcome(
    episode: CorsiEpisode,
    end: Mapping[str, Any],
    *,
    metric: str,
    judge: str,
    reference_answer: str,
    max_turns: int | None,
) -> RunOutcome:
    """The outcome: the verdict and score from the item, how the run ended from its evidence and ``run_end``."""
    evidence = episode.evidence
    graded = episode.status == "graded"
    score = episode.scores.get(metric) if graded else None
    answer, error = _text(evidence.get("answer")), _text(evidence.get("error"))
    stop = str(end.get("stop_reason") or "")
    turns = _int(end.get("turns"))
    termination = stop if stop and stop != "completed" else ""
    kind = str(evidence.get("failure_kind") or "")
    platform = ""
    if episode.failed_stage == "grade":
        platform = f"grading failed: {episode.reason}" if episode.reason else "grading failed"
    elif kind in PLATFORM_FAILURES:
        platform = f"{kind}: {error}" if error else kind
    reason = episode.reason if not graded else ""
    return RunOutcome(
        task_id=episode.task_id,
        resolved=episode_passed(episode, metric) if graded else None,
        score=float(score) if isinstance(score, (int, float)) else None,
        reason=reason,
        result_type="error" if error else "answer",
        termination_reason=termination,
        iterations_used=turns,
        # LiteAgent reports running out of turns as an error stop; ``max_turns`` tells it from another.
        hit_step_limit=bool(termination) and None not in (turns, max_turns) and turns >= max_turns,
        output=error or answer,
        tests_reported=False,
        failed_fail_to_pass=(),
        failed_pass_to_pass=(),
        passed_fail_to_pass=0,
        passed_pass_to_pass=0,
        patch_applied=None,
        empty_patch=None,
        changed_files=(),
        execution_error=platform,
        method=judge,
        reference_answer=reference_answer,
    )


### --- The steps


@dataclass(frozen=True, slots=True)
class _Rules:
    """What a tool step's cleaning needs: the benchmark's log rules (CO-RSI reports no failing tests)."""

    rules: tuple[LogRules, ...]


def _message_steps(
    messages: Sequence[Mapping[str, Any]], calls: Mapping[str, Mapping[str, Any]], context: _Rules
) -> tuple[str, list[dict[str, Any]]]:
    """The system prompt and the steps of the conversation: each message once, each tool call after the reply that
    made it, from the runtime's record of the call when there is one, else from the tool message."""
    shown = {
        str(message.get("tool_call_id")): _text(message.get("content"))
        for message in messages
        if message.get("role") == "tool"
    }
    system_prompt, users, steps = "", 0, []
    for message in messages:
        role, content = message.get("role"), _text(message.get("content"))
        if role == "system" and not system_prompt:
            system_prompt = content
        elif role == "user":
            users += 1
            note = (
                "the runtime's request after a reply with no text and no tool call"
                if (users > 1 and content == _FINAL_ANSWER_NUDGE)
                else ""
            )
            steps.append({"role": "user", "text": content, "note": note})
        elif role == "assistant":
            requested = [_dict(call) for call in message.get("tool_calls") or []]
            reasoning = _text(message.get("reasoning_content"))
            steps.append(
                {
                    "role": "assistant",
                    "reasoning": reasoning,
                    "text": content,
                    "calls": tuple(str(_dict(call.get("function")).get("name") or "") for call in requested),
                    "note": _reply_note("", reasoning, ""),
                }
            )
            steps += [_requested_step(call, calls, shown, context) for call in requested]
    return system_prompt, steps


def _requested_step(
    call: Mapping[str, Any], calls: Mapping[str, Mapping[str, Any]], shown: Mapping[str, str], context: _Rules
) -> dict[str, Any]:
    """The step of a tool call the agent made: the runtime's record of it, else the tool message it was shown."""
    call_id = str(call.get("id") or "")
    if call_id in calls:
        return _tool_call_step(calls[call_id], context)
    function = _dict(call.get("function"))
    name, arguments = str(function.get("name") or ""), _arguments(function.get("arguments"))
    command, options = _command_of(arguments)
    if call_id not in shown:
        # A rail ended the run before the call ran, or the run stopped during it.
        return {
            "role": "tool",
            "tool": name,
            "command": command,
            "options": options,
            "status": "unknown",
            "note": "no result was recorded",
        }
    step = _result_step(name, name, command, options, shown[call_id], shown[call_id], context)
    step["note"] = "; ".join(
        filter(None, ["the runtime recorded no tool call; this is what the agent was shown", step["note"]])
    )
    return step


def _event_steps(events: Sequence[Mapping[str, Any]], context: _Rules) -> list[dict[str, Any]]:
    """The steps of a run that stopped before it returned: the task, each reply and each tool call, in order."""
    steps = []
    for event in events:
        kind = event.get("kind")
        if kind == "run_start":
            steps.append({"role": "user", "text": _text(event.get("question")), "note": ""})
        elif kind == "assistant":
            turn = event.get("turn")
            names = tuple(
                str(other.get("tool") or "")
                for other in events
                if other.get("kind") == "tool_call" and other.get("turn") == turn
            )
            steps.append({"role": "assistant", "text": _text(event.get("content")), "calls": names, "note": ""})
        elif kind == "tool_call":
            steps.append(_tool_call_step(event, context))
    return steps


def _tool_call_step(event: Mapping[str, Any], context: _Rules) -> dict[str, Any]:
    """A tool step from the runtime's ``tool_call`` event: what the agent was shown, and what a rail changed."""
    name = str(event.get("tool") or "")
    executed = str(event.get("executed_name") or name)
    command, options = _command_of(event.get("args"))
    result, shown = _text(event.get("result")), _text(event.get("model_result"))
    step = _result_step(name, executed, command, options, result, shown, context)
    notes = [f"a rail ran it as {executed}"] if executed != name else []
    if shown != result:
        notes.append("a rail changed the result; this is what the agent was shown")
    step["note"] = "; ".join(filter(None, [*notes, step["note"]]))
    return step


def _result_step(
    name: str, executed: str, command: str, options: str, result: str, shown: str, context: _Rules
) -> dict[str, Any]:
    """A tool step from a call's result: the shell tool's JSON is split into exit code and output; a tool that
    raised is an error; any other result is the text the agent was shown."""
    if result.startswith((f"Tool {executed} error: ", f"Tool {name} error: ")):
        return {
            "role": "tool",
            "tool": name,
            "command": command,
            "options": options,
            "text": "\n".join(_lines(shown)),
            "status": "error",
            "note": "",
        }
    shell = _shell_result(shown)
    if shell is None:
        return {
            "role": "tool",
            "tool": name,
            "command": command,
            "options": options,
            "text": "\n".join(_lines(shown)),
            "status": "ok",
            "note": "",
        }
    exit_code, output = _int(shell["exit_code"]), _text(shell["output"])
    status, reason = _exit_status(command, output, "", exit_code, None)
    notes = [reason] if reason else []
    if shell["timed_out"] is True:
        status = "failed"
        notes.append("the command ran past its time limit and was stopped")
    if shell["truncated"] is True:
        notes.append("the shell tool kept only the start of the output")
    return {
        "role": "tool",
        "tool": name,
        "command": command,
        "options": options,
        "text": _clean_output(command, output, context.rules, ()),
        "exit_code": exit_code,
        "status": status,
        "note": "; ".join(notes),
    }


def _shell_result(text: str) -> dict[str, Any] | None:
    """The shell tool's result (``tools/shell.py``), or None for any other text."""
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) and _SHELL_RESULT <= value.keys() else None


def _command_of(arguments: Any) -> tuple[str, str]:
    """``(command, options)``: a call's ``command`` and its other arguments, or the call's arguments as JSON."""
    if isinstance(arguments, dict) and isinstance(arguments.get("command"), str) and arguments["command"]:
        rest = {key: value for key, value in arguments.items() if key != "command"}
        return arguments["command"], ", ".join(f"{key}: {value}" for key, value in sorted(rest.items()))
    return (json.dumps(arguments, ensure_ascii=False, sort_keys=True) if arguments else ""), ""
