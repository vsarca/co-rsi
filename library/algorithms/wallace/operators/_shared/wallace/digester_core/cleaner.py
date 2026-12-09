# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The cleaner: one evaluated run, rebuilt without its noise, for the digester.

Input: one task folder of an evaluation. Output: a ``CleanedRun``: the outcome first, the agent's
system prompt once, every step once under a step id, the test log reduced to what matters, and the
patch. ``render_run`` turns it into text.

The cleaner knows no benchmark and no test runner. It knows agent-core's own formats, which are the
same for every benchmark (the role trajectory, the bash tool's result, ``result.json``), and rules
that need no format:
- the judge's result: the failing tests' names mark lines that must survive;
- contrast: a line of a failed episode's test log that a passed episode's log has too is dropped;
- repeats: a run of identical lines keeps its first line and a count;
- the wrapper: the text every task's statement shares is cut (``find_wrapper``), and shown nowhere in the episode:
  the proposer's input shows it once, before all the digests (``Wrapper.parts``).

What a benchmark or a test runner prints comes from outside, as ``LogRules``: one module per
benchmark (see ``wallace_harness/benchmarks``), named in the Wallace run's configuration and loaded with
``load_log_rules``. Plugging in a new benchmark adds such a module; this file does not change.

Safety:
- Nothing is cut silently: every removal leaves a ``⟪…⟫`` marker with a count.
- A line that mentions an error, names a failing test, is important to a rule or marks a cut is never
  dropped, and a failure report is never changed. The result is checked for both, or the log is kept
  whole.
- Only ``result.json``, ``tr/solver.jsonl`` and the test log and patch that ``result.json`` names are
  read: a file that holds hidden tests is never opened.

Its agent-facing text uses prompt language, whose words can differ from the code's: see
``wallace_harness/PROMPT_TERMS.md``.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

### --- Results


@dataclass(frozen=True, slots=True)
class CleanedLog:
    """A test log after cleaning."""

    #: The cleaned text; every removal leaves a marker with a count.
    text: str
    #: The names of the rules that applied to the log; empty when none did.
    rules: tuple[str, ...]
    #: True when the result failed the safety check: the log is kept whole (colour codes removed, every
    #: line ending made ``\n``).
    kept_whole: bool
    #: Characters before cleaning, colour codes removed and every line ending made ``\n``.
    original_chars: int


@dataclass(frozen=True, slots=True)
class Step:
    """One step of an episode: a message, or one tool call with its result."""

    #: ``S001``, ``S002``, ...: what a digest cites.
    step_id: str
    #: ``user``, ``assistant`` or ``tool``.
    role: str
    #: A message's text; a tool's output (stdout for bash).
    text: str = ""
    #: The assistant's thinking (``reasoning_content``).
    reasoning: str = ""
    #: The tools an assistant step called, by name.
    calls: tuple[str, ...] = ()
    #: The tool's name.
    tool: str = ""
    #: The bash command, or another tool's arguments as JSON.
    command: str = ""
    #: A bash call's other arguments (its description, its timeout), as ``key: value`` pairs.
    options: str = ""
    stderr: str = ""
    exit_code: int | None = None
    #: ``ok``, ``failed``, ``benign`` (a non-zero exit that means nothing went wrong), ``error`` (the
    #: tool failed or does not exist) or ``unknown`` (no result, or one that cannot be read).
    status: str = ""
    #: What a reader must know about the step: why it is benign, what of it is missing.
    note: str = ""


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """How the episode ended and how its tests went, from ``result.json``."""

    task_id: str
    #: The judge's verdict; None when the episode was not graded.
    resolved: bool | None
    score: float | None
    #: The judge's reason, e.g. "official SWE-bench evaluation did not resolve the instance".
    reason: str
    #: ``answer`` (a final message) or ``error``.
    result_type: str
    #: e.g. ``max_iterations``; empty when the episode ended with a final message.
    termination_reason: str
    #: Model calls used.
    iterations_used: int | None
    hit_step_limit: bool
    #: The episode's output: the final message, or the error that ended the episode.
    output: str
    #: True when the judge reported its tests; the lists below are empty otherwise.
    tests_reported: bool
    #: Tests the fix should make pass that still fail (FAIL_TO_PASS failures).
    failed_fail_to_pass: tuple[str, ...]
    #: Tests that passed before and fail now (PASS_TO_PASS failures).
    failed_pass_to_pass: tuple[str, ...]
    passed_fail_to_pass: int
    passed_pass_to_pass: int
    patch_applied: bool | None
    empty_patch: bool | None
    #: Files the evaluator recorded as changed, git style: ``A`` added, ``M`` modified, ``D`` removed.
    changed_files: tuple[str, ...]
    #: An error of the evaluation itself, not of the agent.
    execution_error: str
    #: How the episode was judged, as ``result.json`` names it: ``script_based``, ``llm_as_judge``...
    method: str = ""
    #: The task's reference answer (``clean_run`` is given it): the proposer reads it next to the verdict.
    reference_answer: str = ""


@dataclass(frozen=True, slots=True)
class CleanedRun:
    """One episode, cleaned."""

    outcome: RunOutcome
    #: ``solver_trajectory`` (messages, thinking and commands) or ``command_log`` (commands only).
    source: str
    #: The agent's system prompt, once.
    system_prompt: str
    steps: tuple[Step, ...]
    test_log: CleanedLog | None
    #: ``full`` (the judge's whole log) or ``excerpt`` (the copy in ``result.json``); empty when none.
    test_log_source: str
    #: The agent's final patch.
    patch: str
    #: What the cleaner could not do, or what a reader should know about the sources.
    notes: tuple[str, ...]
    #: Which tools and skills the target agent was given and which it used, as the outcome's lines
    #: (``_harness_use``).
    harness_use: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SkillTool:
    """The tool the target agent opens a skill with, and the argument of it that names the skill."""

    name: str = "skill_tool"
    argument: str = "skill_name"


#: agent-core's skill tool: ``skill_tool``, whose ``skill_name`` names the skill.
SKILL_TOOL = SkillTool()


@dataclass(frozen=True, slots=True)
class Wrapper:
    """The lines every task's statement shares at its start and at its end."""

    prefix: tuple[str, ...] = ()
    suffix: tuple[str, ...] = ()

    def parts(self) -> tuple[tuple[str, str], ...]:
        """``(at, text)`` for each part an episode's task has cut (``start``, then ``end``); none when it is blank.

        A digest does not show these lines: the proposer's input shows them once, before all the digests.
        """
        return tuple(
            (at, "\n".join(block).strip("\n"))
            for at, block in (("start", self.prefix), ("end", self.suffix))
            if any(line.strip() for line in block)
        )


#: No wrapper: a task's statement has nothing cut.
NO_WRAPPER = Wrapper()


class LogRules(Protocol):
    """What one benchmark or test runner prints, plugged into the cleaner from outside.

    Every method gets the log's lines (colour codes removed) and returns plain data. The cleaner
    applies its own safety rules whatever a method returns: a line a rule calls noise is still kept
    when it mentions an error, names a failing test, or is important to any rule.
    """

    #: A short name, shown in the rendered log's header.
    name: str

    def applies(self, lines: Sequence[str]) -> bool:
        """True when the log is this benchmark's or runner's: its own lines are in it."""

    def test_run(self, lines: Sequence[str]) -> tuple[int, int] | None:
        """``(start, end)`` of the test run in a judge's log; the lines around it are setup or trailer."""

    def reports(self, lines: Sequence[str]) -> Sequence[tuple[int, int]]:
        """``(start, end)`` of each failure report; such lines are never changed."""

    def noise(self, lines: Sequence[str]) -> Sequence[str]:
        """For each line, what it is when it may be dropped (e.g. "passing-test lines"), else ``""``."""

    def important(self, line: str) -> bool:
        """True for a line that reports a failure or a verdict; it is kept, and so are the lines around it."""


def load_log_rules(specs: Sequence[str]) -> tuple[LogRules, ...]:
    """Rules named in a configuration: ``"package.module:NAME"``, NAME one ``LogRules`` or a sequence of them."""
    rules: list[LogRules] = []
    for spec in specs:
        module_name, _, attribute = spec.partition(":")
        if not module_name or not attribute:
            raise ValueError(f"log rules must be named as 'package.module:NAME', not {spec!r}")
        value = getattr(importlib.import_module(module_name), attribute)
        rules.extend(value if isinstance(value, (list, tuple)) else [value])
    return tuple(rules)


### --- Patterns

_MARK = "⟪{}⟫"
#: How a step's note starts when some of it comes from the command log, not from the trajectory.
_FROM_COMMAND_RECORD = "from the command record"
#: A task step's note where the wrapper was cut from it.
WRAPPER_CUT_NOTE = "the task wrapper is cut: it is the same in every task, so it is shown once, before all the digests"
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
# A line that mentions trouble in plain words; no rule drops or rewrites it.
_KEEP_LINE = re.compile(
    r"(?i)error|fail|exception|traceback|assert|panic|fatal|denied|not found|cannot|no such|invalid|refused|timed? ?out"
)
_HASH = re.compile(r"\b[0-9a-fA-F]{7,}\b")
_PATH = re.compile(r"(?:[\w.~-]*/)+[\w.~-]*")
_DIGITS = re.compile(r"\d+")
# agent-core's bash tool: its result layout, the prefix it adds to each command, its preview of a long output.
_BASH_CONTENT = re.compile(
    r"\ACommand: (?P<command>.*?)\nStdout: (?P<stdout>.*)\nStderr: (?P<stderr>.*)\nExit Code: (?P<code>-?\d+)\s*\Z",
    re.S,
)
_EXIT_CODE = re.compile(r"\nExit Code: (-?\d+)\s*\Z")
_PIPEFAIL = "set -o pipefail; "
_PERSISTED = re.compile(r"<persisted-output>\s*Output too large \((?P<size>[^)]+)\)")
# agent-core's recorder: since 2026-10-24 a long string keeps its start and end around
# "...[truncated N chars]..."; before, it kept 1,200 chars and ended in "...[truncated N chars]", where N
# counts only an earlier marker, because the recorder cut each string twice.
_CUT_MIDDLE = re.compile(r"\.\.\.\[truncated (\d+) chars\]\.\.\.")
_CUT_END = re.compile(r"\.\.\.\[truncated \d+ chars\]\Z")
# agent-core's evaluator: its command log keeps the first 80 commands, each output cut to 2,000 chars
# ending in "..."; the test-log excerpt in result.json marks its cut with "... N characters omitted ...".
_COMMAND_LOG_CAP = 80
_EXCERPT_CHARS = 2000
_EXCERPT_CUT = re.compile(r"\.\.\. \d+ characters omitted \.\.\.")
_CUT_IN_LINE = re.compile(r"\.\.\.\[truncated \d+ chars\]|\.\.\. \d+ characters omitted \.\.\.")
_ESCAPE = re.compile(r"\\(x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|[nrtabfv0'\"\\])")
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "a": "\a", "b": "\b", "f": "\f", "v": "\v", "0": "\0"}
# Shell programs that only show or search files, and those that only filter what they are given.
_READ_PROGRAMS = frozenset(
    "cat sed head tail nl awk less more grep egrep fgrep rg ag find ls tree wc diff cmp stat file du echo pwd"
    " git sort uniq cut tr xargs realpath dirname basename readlink".split()
)
_SEARCH_PROGRAMS = frozenset("grep egrep fgrep rg ag".split())
_FILTER_PROGRAMS = frozenset("head tail wc sort uniq cut tr cat grep egrep fgrep rg ag less more".split())

### --- Test logs


def clean_log(
    text: str,
    *,
    rules: Sequence[LogRules] = (),
    failed_tests: Sequence[str] = (),
    references: Sequence[str] = (),
) -> CleanedLog:
    """Clean a judge's test log.

    ``rules`` are the benchmark's ``LogRules``; ``failed_tests`` the names the judge reports as failing;
    ``references`` the logs of passed episodes for contrast: of the same task when one passed, else of
    other tasks. Each step leaves a counted marker:
    1. Colour codes are removed, and ``\\r`` ends a line, as in a file read as text.
    2. A rule's test run: the lines before it (setup) and after it (trailer) are dropped.
    3. Rules' noise (passing tests, known setup lines) is dropped.
    4. Contrast: a line that a reference log has too, numbers, hashes and paths aside, is dropped.
    5. Repeats: three or more identical lines keep the first; eight or more that differ only in
       numbers, hashes or paths keep the first and the last; a long line repeating one piece keeps it once.
       Blank lines are never folded.
    Never dropped: lines that mention an error, name a failing test or are important to a rule, the
    lines around an important line, lines that mark a cut (a recorder's, the evaluator's), and failure
    reports. Outside a rule's test run, only lines important to a rule and lines that mark a cut stay.
    The result is checked for all of these, or the log is kept whole.
    """
    return _clean(text, rules=rules, failed_tests=failed_tests, references=references, judge_log=True)


def read_test_log(task_dir: str | Path) -> tuple[str, str]:
    """``(text, source)`` of an episode's test log: the judge's whole log, else the excerpt in ``result.json``.

    For contrast, read the logs of passed episodes with it. ``source`` is ``full``, ``excerpt`` or ``""``.
    """
    task_dir = Path(task_dir)
    return _test_log(_read_json(task_dir / "result.json"), task_dir)[:2]


def _clean(
    text: str,
    *,
    rules: Sequence[LogRules],
    failed_tests: Sequence[str],
    references: Sequence[str],
    judge_log: bool,
) -> CleanedLog:
    lines = _lines(text)
    whole = "\n".join(lines)
    applied = tuple(rule for rule in rules if rule.applies(lines))
    names = _short_names(failed_tests)
    count = len(lines)
    # Outside the test run a rule found (setup, trailer), only the lines a rule calls important stay.
    start, end = _test_run(lines, applied) if judge_log else (0, count)
    inside = [start <= index < end for index in range(count)]
    by_rule = [any(rule.important(line) for rule in applied) for line in lines]
    important = [
        rule or (within and _names_test(line, names))
        for rule, within, line in zip(by_rule, inside, lines, strict=False)
    ]
    # A line where a recorder or the evaluator cut text says where the gap is, wherever it stands.
    kept = [
        flag or _CUT_IN_LINE.search(line) is not None or (within and bool(_KEEP_LINE.search(line)))
        for flag, within, line in zip(important, inside, lines, strict=False)
    ]
    reasons = [""] * count
    for rule in applied:
        for index, kind in enumerate(_fit(rule.noise(lines), count)):
            if kind and not reasons[index]:
                reasons[index] = str(kind)
    for index in range(count):
        if index < start:
            reasons[index] = "setup lines before the test run"
        elif index >= end:
            reasons[index] = "lines after the test run"
    protected = [False] * count
    for rule in applied:
        for begin, stop in rule.reports(lines):
            begin, stop = max(start, begin), min(end, stop)
            protected[begin:stop] = [True] * max(0, stop - begin)
    for begin, stop in _paragraphs(
        lines, [flag and within for flag, within in zip(important, inside, strict=False)], reasons
    ):
        protected[begin:stop] = [True] * (stop - begin)
    seen = {_mask(line) for reference in references for line in _lines(reference) if line.strip()}
    if seen:
        for index, line in enumerate(lines):
            if not reasons[index] and line.strip() and _mask(line) in seen:
                reasons[index] = "lines also in a passed episode's log"
    out = _emit(lines, kept, protected, reasons)
    names_applied = tuple(rule.name for rule in applied)
    if not _intact(lines, kept, protected, out):
        return CleanedLog(text=whole, rules=names_applied, kept_whole=True, original_chars=len(whole))
    return CleanedLog(text="\n".join(out), rules=names_applied, kept_whole=False, original_chars=len(whole))


def _lines(text: str) -> list[str]:
    """Lines without colour codes; ``\\r`` ends a line, as in a file read as text, so no redraw state is lost."""
    return _ANSI.sub("", text).replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _fit(values: Sequence[str], count: int) -> list[str]:
    values = list(values)[:count]
    return values + [""] * (count - len(values))


def _short_names(failed_tests: Sequence[str]) -> tuple[str, ...]:
    """The part of each failing test's name that a log prints: no file path, no class, no parameters."""
    names = set()
    for name in failed_tests:
        part = str(name).split("::")[-1]
        part = re.sub(r"\s*\([^()]*\)\s*$", "", part)
        part = re.sub(r"\[[^\]]*\]$", "", part).strip()
        if len(part) >= 4:
            names.add(part)
    return tuple(sorted(names))


def _names_test(line: str, names: tuple[str, ...]) -> bool:
    return any(name in line for name in names)


def _test_run(lines: list[str], rules: tuple[LogRules, ...]) -> tuple[int, int]:
    """The test run: the narrowest span the rules agree on, or the whole log."""
    start, end = 0, len(lines)
    for rule in rules:
        span = rule.test_run(lines)
        if span is None:
            continue
        begin, stop = max(0, span[0]), min(len(lines), span[1])
        if begin < stop:
            start, end = max(start, begin), min(end, stop)
    return (start, end) if start < end else (0, len(lines))


def _paragraphs(lines: list[str], important: list[bool], reasons: list[str]) -> list[tuple[int, int]]:
    """The lines around each important line, up to a blank line or a line a rule calls noise.

    It protects a report whose heading is missing, as in a test run piped through ``tail``. The span
    is capped (60 lines above, 20 below) so that a log without blank lines stays reducible.
    """

    def edge(index: int) -> bool:
        return not lines[index].strip() or bool(reasons[index])

    spans = []
    for index, flag in enumerate(important):
        if not flag:
            continue
        begin, end = index, index + 1
        while begin > 0 and index - begin < 60 and not edge(begin - 1):
            begin -= 1
        while end < len(lines) and end - index <= 20 and not edge(end):
            end += 1
        spans.append((begin, end))
    return spans


def _mask(line: str) -> str:
    """A line with its hashes, paths and numbers replaced, for comparing lines of different runs."""
    return _DIGITS.sub("#", _PATH.sub("P", _HASH.sub("H", line.strip())))


def _emit(lines: list[str], kept: list[bool], protected: list[bool], reasons: list[str]) -> list[str]:
    """The lines that stay, with a counted marker for each run of dropped lines."""
    out: list[str] = []
    dropped = ["", 0]

    def drop(kind: str, number: int = 1) -> None:
        if dropped[0] != kind:
            flush()
            dropped[0] = kind
        dropped[1] += number

    def flush() -> None:
        if dropped[1]:
            kind = dropped[0] if dropped[1] != 1 else re.sub(r"\blines\b", "line", dropped[0], count=1)
            out.append(_MARK.format(f"{dropped[1]} {kind} dropped"))
        dropped[0], dropped[1] = "", 0

    def free(index: int) -> bool:
        return not kept[index] and not protected[index] and not reasons[index]

    index = 0
    while index < len(lines):
        line = lines[index]
        if kept[index] or protected[index]:
            flush()
            out.append(line)
            index += 1
            continue
        if reasons[index]:
            drop(reasons[index])
            index += 1
            continue
        if line.strip():
            stop = index + 1
            while stop < len(lines) and free(stop) and lines[stop] == line:
                stop += 1
            if stop - index >= 3:
                flush()
                out += [line, _MARK.format(f"{stop - index - 1} identical lines dropped")]
                index = stop
                continue
            key = _mask(line)
            stop = index + 1
            while stop < len(lines) and free(stop) and lines[stop].strip() and _mask(lines[stop]) == key:
                stop += 1
            if stop - index >= 8:
                flush()
                kind = "lines like these dropped (only numbers, hashes or paths differ)"
                marker = _MARK.format(f"{stop - index - 2} {kind}")
                out += [line, marker, lines[stop - 1]]
                index = stop
                continue
        flush()
        out.append(_inline(line))
        index += 1
    flush()
    return out


def _inline(line: str) -> str:
    """A long line that repeats one short piece exactly (a progress bar): the piece once and a count."""
    if len(line) < 200 or len(line) > 50_000:
        return line
    parts, position = [], 0
    for match in re.finditer(r"(.{4,80}?)\1{4,}", line):
        size = len(match.group(1))
        copies = (match.end() - match.start()) // size
        parts += [line[position : match.start() + size], _MARK.format(f"{copies - 1} more copies of it")]
        position = match.start() + copies * size
    parts.append(line[position:])
    return "".join(parts)


def _intact(lines: list[str], kept: list[bool], protected: list[bool], out: list[str]) -> bool:
    """The safety check: every kept line survives as often as it came, and every protected block in one piece."""
    survived = Counter(out)
    if any(
        survived[line] < number
        for line, number in Counter(line for line, keep in zip(lines, kept, strict=False) if keep).items()
    ):
        return False
    position = 0
    index = 0
    while index < len(lines):
        if not protected[index]:
            index += 1
            continue
        end = index
        while end < len(lines) and protected[end]:
            end += 1
        block = lines[index:end]
        try:
            at = out.index(block[0], position)
        except ValueError:
            return False
        while out[at : at + len(block)] != block:
            try:
                at = out.index(block[0], at + 1)
            except ValueError:
                return False
        position = at + len(block)
        index = end
    return True


### --- Tool outputs


def _clean_output(command: str, output: str, rules: Sequence[LogRules], failed_tests: Sequence[str]) -> str:
    """A command's output: kept as it is when the command only shows files, cleaned when it is a run."""
    if not output or _is_read(command):
        return "\n".join(_lines(output)) if output else output
    return _clean(output, rules=rules, failed_tests=failed_tests, references=(), judge_log=False).text


def _segments(command: str) -> list[list[list[str]]]:
    """The command's chain (split at ``&&``, ``||``, ``;`` and new lines), each a pipeline of word lists.

    Quotes are respected; a heredoc's body is split like any other text, which is enough to tell
    reads from runs.
    """
    chains: list[list[list[str]]] = [[[]]]
    word, quote, index = "", "", 0
    while index < len(command):
        char = command[index]
        pair = command[index : index + 2]
        if quote:
            if char == quote:
                quote = ""
            elif char == "\\" and quote == '"':
                word += command[index : index + 2]
                index += 2
                continue
            word += char
        elif char in "'\"":
            quote = char
            word += char
        elif pair in ("&&", "||") or char in ";\n|":
            if word:
                chains[-1][-1].append(word)
                word = ""
            if char == "|" and pair != "||":
                chains[-1].append([])
            else:
                chains.append([[]])
            index += 2 if pair in ("&&", "||") else 1
            continue
        elif char.isspace():
            if word:
                chains[-1][-1].append(word)
                word = ""
        else:
            word += char
        index += 1
    if word:
        chains[-1][-1].append(word)
    return [[stage for stage in chain if stage] for chain in chains if any(chain)]


def _program(stage: list[str]) -> str:
    """The program a pipeline stage runs: its first word after variable settings and wrappers like ``sudo``."""
    words = list(stage)
    while words and (re.match(r"^\w+=", words[0]) or words[0] in ("sudo", "env", "nohup", "time", "timeout")):
        words = words[2:] if words[0] == "timeout" else words[1:]
    return Path(words[0]).name if words else ""


def _is_read(command: str) -> bool:
    """True for a command whose every program only shows or searches files (cat, sed -n, grep, git diff, ...)."""
    chains = _segments(command)
    programs = [_program(stage) for chain in chains for stage in chain]
    return bool(programs) and all(program in _READ_PROGRAMS or program == "cd" for program in programs)


def _benign(command: str, stdout: str, stderr: str, exit_code: int | None) -> tuple[str, str]:
    """``(status, note)`` for a non-zero exit that is not a failure; ``("", "")`` for a real one.

    Under ``set -o pipefail`` the status is the rightmost failing command's, so a pipeline's exit
    code is blamed on its last command only when every command before it only reads or searches.
    """
    chains = [chain for chain in _segments(command) if _program(chain[0]) != "cd"]
    if len(chains) != 1 or exit_code is None:
        return "", ""
    programs = [_program(stage) for stage in chains[0]]
    readers = all(program in _READ_PROGRAMS for program in programs[:-1])
    searching = any(
        _program(stage) == "xargs" and any(Path(word).name in _SEARCH_PROGRAMS for word in stage) for stage in chains[0]
    )
    if exit_code == 1 and programs[0] in _SEARCH_PROGRAMS and all(p in _FILTER_PROGRAMS for p in programs[1:]):
        if not stdout.strip() and not stderr.strip():
            return "benign", "the search found no match"
    if exit_code == 1 and programs[0] in ("diff", "cmp"):
        if len(programs) == 1 and stdout.strip():
            return "benign", "the files differ"
    if exit_code == 141 and len(programs) > 1:
        if readers:
            return "benign", "a later command in the pipe stopped reading early (SIGPIPE); nothing failed"
        return "unknown", (
            "a later command in the pipe stopped reading early (SIGPIPE): the command's own result is unknown"
        )
    if exit_code == 123 and searching and readers:
        if stdout.strip() and not stderr.strip() and "2>/dev/null" not in command:
            return "benign", "some of xargs's searches found no match"
    return "", ""


### --- The episode's steps


def _parse_tool_result(raw: str) -> tuple[bool | None, Any, str]:
    """Split a recorded ``ToolResult`` repr into ``(success, data, error)``.

    ``data`` is None when the repr does not parse, which happens when the recorder's cut splits an
    escape.
    """
    match = re.match(r"success=(True|False) data=", raw)
    if not match:
        return None, None, ""
    success = match.group(1) == "True"
    rest = raw[match.end() :]
    tail = rest.rfind(" extracted_content=")
    if tail < 0:
        return success, None, ""
    rest = rest[:tail]
    position = len(rest)
    while (position := rest.rfind(" error=", 0, position)) >= 0:
        try:
            data = ast.literal_eval(rest[:position])
            error = ast.literal_eval(rest[position + len(" error=") :])
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            continue
        return success, data, "" if error is None else str(error)
    return success, None, ""


def _salvage_content(raw: str) -> str:
    """The ``content`` text of a ``ToolResult`` repr that no longer parses; empty when there is none."""
    match = re.match(r"success=(?:True|False) data=\{'content': (['\"])", raw)
    if not match:
        return ""
    quote = match.group(1)
    end = raw.rfind(quote + "} error=")
    inner = raw[match.end() : end if end > match.end() else len(raw)]

    def unescape(escape: re.Match[str]) -> str:
        code = escape.group(1)
        return _ESCAPES.get(code, chr(int(code[1:], 16)) if len(code) > 1 else code)

    return _ESCAPE.sub(unescape, inner)


@dataclass(slots=True)
class _BashResult:
    """A bash result's text, split; ``warning`` is what the tool printed before ``Command:``."""

    stdout: str
    stderr: str
    exit_code: int | None
    warning: str = ""
    lost: list[str] = field(default_factory=list)


def _bash_parts(content: str) -> _BashResult | None:
    """A bash result's text split into stdout, stderr and exit code; None when it is not in the bash layout.

    The recorder may have cut the text: in its middle (the ``Stdout:`` line can be gone, the end of the
    output, ``Stderr:`` and ``Exit Code:`` survive), or at its end (``Stderr:`` and ``Exit Code:`` are gone).
    ``lost`` says which parts are missing.
    """
    warning = ""
    if not content.startswith("Command: "):
        at = content.find("\nCommand: ")
        if at < 0:
            return None
        warning, content = content[:at].strip(), content[at + 1 :]
    match = _BASH_CONTENT.match(content)
    if match:
        stdout, stderr = _empty(match.group("stdout")), _empty(match.group("stderr"))
        return _BashResult(stdout, stderr, int(match.group("code")), warning)
    code = _EXIT_CODE.search(content)
    body = content[: code.start()] if code else content
    lost = [] if code else ["the exit code"]
    before, has_stderr, stderr = body.rpartition("\nStderr: ")
    if not has_stderr:
        before, stderr = body, ""
        lost.append("stderr")
    if "\nStdout: " in before:
        stdout = before.split("\nStdout: ", 1)[1]
    else:
        cut = _CUT_MIDDLE.search(before)
        stdout = before[cut.end() :] if cut else ""
        lost.insert(0, "the start of the output" if cut else "the output")
    return _BashResult(_empty(stdout), _empty(stderr), int(code.group(1)) if code else None, warning, lost)


def _empty(stream: str) -> str:
    return "" if stream.strip() == "(empty)" else stream


def _command_of(name: str, arguments: Any) -> tuple[str, str]:
    """``(command, options)``: a bash call's command and its other arguments, or another tool's arguments."""
    if name == "bash" and isinstance(arguments, dict) and arguments.get("command"):
        rest = {key: value for key, value in arguments.items() if key != "command"}
        return str(arguments["command"]), ", ".join(f"{key}: {value}" for key, value in sorted(rest.items()))
    return (json.dumps(arguments, ensure_ascii=False, sort_keys=True) if arguments else ""), ""


def _cut_note(text: str) -> str:
    """What the recorder cut from ``text``, if anything."""
    if _CUT_END.search(text.rstrip()):
        return "the agent's message record kept only the start of this; how much it cut is not known"
    if cuts := _CUT_MIDDLE.findall(text):
        chars = sum(int(cut) for cut in cuts)
        return f"the agent's message record cut {chars} chars from the middle of this; the agent saw them"
    return ""


def _exit_status(
    command: str, stdout: str, stderr: str, exit_code: int | None, success: bool | None
) -> tuple[str, str]:
    """``(status, note)`` of a command's result."""
    if exit_code is None:
        return {True: "ok", False: "failed"}.get(success, "unknown"), ""
    if exit_code == 0:
        return "ok", ""
    status, note = _benign(command, stdout, stderr, exit_code)
    return (status, note) if status else ("failed", "")


def _tool_step(
    name: str,
    arguments: Any,
    content: str,
    success: bool | None,
    context: _Context,
    logged: _Logged | None = None,
) -> dict[str, Any]:
    """A tool step from the text the tool returned; a bash result is split into stdout, stderr and exit code.

    ``logged`` is the command log's record of the same command: it gives what the recorder cut, the
    whole command, the exit code, stderr, or the whole output.
    """
    command, options = _command_of(name, arguments)
    notes = []
    if logged is not None and _CUT_END.search(command):
        command = logged.command
        notes.append(f"the command is {_FROM_COMMAND_RECORD}, which keeps it whole")
    if (persisted := _PERSISTED.search(content)) is not None:
        notes.append(f"the output was {persisted.group('size')}; the agent saw only a preview of it")
    if cut := _cut_note(content):
        notes.append(cut)
    parts = _bash_parts(content) if name == "bash" else None
    if parts is None:
        return {
            "role": "tool",
            "tool": name,
            "command": command,
            "options": options,
            "text": "\n".join(_lines(content)),
            "status": "error" if success is False else "ok",
            "note": "; ".join(notes),
        }
    exit_code, stdout, stderr, lost = parts.exit_code, parts.stdout, parts.stderr, list(parts.lost)
    if lost and logged is not None:
        # The command log recorded the same run, both streams included: it fills in what the recorder cut away.
        known = ("the output", "stderr") + (("the exit code",) if logged.exit_code is not None else ())
        filled = [part for part in lost if part in known]
        exit_code = logged.exit_code if "the exit code" in filled else exit_code
        stdout = logged.stdout if "the output" in filled else stdout
        stderr = logged.stderr if "stderr" in filled else stderr
        lost = [part for part in lost if part not in filled]
        if filled:
            caps = _excerpt_notes(stdout if "the output" in filled else "", stderr if "stderr" in filled else "")
            notes[:0] = [f"{_FROM_COMMAND_RECORD}: {', '.join(filled)}", *caps]
    if lost:
        notes.insert(0, f"the agent's message record cut {', '.join(lost)}")
    if parts.warning:
        notes.insert(0, f"the bash tool added: {parts.warning}")
    status, reason = _exit_status(command, stdout, stderr, exit_code, success)
    return {
        "role": "tool",
        "tool": name,
        "command": command,
        "options": options,
        "text": _clean_output(command, stdout, context.rules, context.failed_tests),
        "stderr": _clean_output(command, stderr, context.rules, context.failed_tests),
        "exit_code": exit_code,
        "status": status,
        "note": "; ".join([*([reason] if reason else []), *notes]),
    }


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _arguments(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "\n".join(_text(part.get("text") if isinstance(part, dict) else part) for part in value)
    return str(value)


@dataclass(slots=True)
class _Logged:
    """One record of the command log: the whole command, its exit code and output excerpts."""

    command: str
    exit_code: int | None
    stdout: str
    stderr: str
    used: bool = False


@dataclass(frozen=True, slots=True)
class _Context:
    """What step building needs from the rest of the episode."""

    rules: tuple[LogRules, ...]
    failed_tests: tuple[str, ...]
    log: tuple[_Logged, ...]


def _command_log(result: dict[str, Any]) -> tuple[_Logged, ...]:
    """The evaluator's record of the shell commands, in ``result.json``, without the bash tool's prefix."""
    records = _dict(_dict(result.get("metadata")).get("execution")).get("command_log")
    out = []
    for record in records if isinstance(records, list) else []:
        record = _dict(record)
        if record:
            command = str(record.get("command") or "")
            command = command[len(_PIPEFAIL) :] if command.startswith(_PIPEFAIL) else command
            stdout, stderr = str(record.get("stdout_excerpt") or ""), str(record.get("stderr_excerpt") or "")
            out.append(_Logged(command.strip(), _int(record.get("exit_code")), stdout, stderr))
    return tuple(out)


def _pop_logged(log: tuple[_Logged, ...], command: str) -> _Logged | None:
    """The first unused record of ``command``, so that a command run twice gets each its own record.

    The executor strips commands; the old recorder cut a long command's end, so its kept start is matched.
    """
    key = command.strip()
    cut = _CUT_END.search(key)
    prefix = key[: cut.start()] if cut else None
    for record in log:
        same = record.command == key or bool(prefix and record.command.startswith(prefix))
        if not record.used and same:
            record.used = True
            return record
    return None


def _excerpt_notes(stdout: str, stderr: str) -> list[str]:
    """A note for each command-log excerpt that stops at the log's cap."""
    return [
        f"the command record kept only the first {_EXCERPT_CHARS:,} chars of its {name}"
        for stream, name in ((stdout, "output"), (stderr, "stderr"))
        if len(stream) >= _EXCERPT_CHARS and stream.endswith("...")
    ]


def _logged_step(record: _Logged, context: _Context, note: str) -> dict[str, Any]:
    """A step from the command log alone: the command, its exit code and the start of its output."""
    notes = [note, *_excerpt_notes(record.stdout, record.stderr)]
    status, reason = _exit_status(record.command, record.stdout, record.stderr, record.exit_code, None)
    return {
        "role": "tool",
        "tool": "shell",
        "command": record.command,
        "text": _clean_output(record.command, record.stdout, context.rules, context.failed_tests),
        "stderr": _clean_output(record.command, record.stderr, context.rules, context.failed_tests),
        "exit_code": record.exit_code,
        "status": status,
        "note": "; ".join(filter(None, [reason, *notes])),
    }


def _solver_steps(
    path: Path, context: _Context
) -> tuple[str, list[dict[str, Any]], list[str], tuple[str, ...] | None, bool]:
    """The system prompt, the steps and the notes of a role trajectory (``tr/solver.jsonl``), and the tools the
    target agent was offered, by name, from its first model call (None when that call recorded no list).

    Each ``llm`` step holds the model's reply and the head and tail of the messages it was sent; each
    ``tool`` step holds one executed call. The tool message the model was shown is preferred over the
    tool step's repr. A call to a tool that does not exist has no tool step: its error is only in the
    next ``llm`` step's tool message. A trajectory whose first ``llm`` step already omits messages was
    recorded from a restart: the commands before it come from the command log.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    line = next((line for line in text.split("\n") if line.strip()), "")
    raw = _dict(json.loads(line) if line else {}).get("steps")
    if not isinstance(raw, list):
        raise ValueError("no steps")
    raw = [step for step in raw if isinstance(step, dict)]
    calls_at = [index for index, step in enumerate(raw) if step.get("kind") == "llm"]
    system_prompt, notes = "", []
    meta = _dict(_dict(raw[calls_at[0]].get("detail")).get("meta")) if calls_at else {}
    omitted = _int(meta.get("omitted_message_count"))
    earlier = _earlier_records(raw, context.log) if omitted else []
    shown_users: set[str] = set()
    steps: list[dict[str, Any]] = []
    for number, position in enumerate(calls_at):
        detail = _dict(raw[position].get("detail"))
        # User messages: all of the first call; later, only new ones, such as a skill's reminder.
        for message in detail.get("messages") or []:
            message = _dict(message)
            content = _text(message.get("content"))
            if message.get("role") == "system" and not system_prompt:
                system_prompt = content
            elif message.get("role") == "user" and content and content not in shown_users:
                shown_users.add(content)
                steps.append({"role": "user", "text": content, "note": _cut_note(content)})
        response = _dict(detail.get("response"))
        calls = [_dict(call) for call in response.get("tool_calls") or []]
        reasoning, reply = _text(response.get("reasoning_content")), _text(response.get("content"))
        empty = "the model returned nothing; the call was made again" if not (reasoning or reply or calls) else ""
        steps.append(
            {
                "role": "assistant",
                "reasoning": reasoning,
                "text": reply,
                "calls": tuple(str(call.get("name") or "") for call in calls),
                "note": _reply_note(empty, reasoning, _cut_note(reply)),
            }
        )
        following = calls_at[number + 1] if number + 1 < len(calls_at) else len(raw)
        executed = [_dict(step.get("detail")) for step in raw[position + 1 : following] if step.get("kind") == "tool"]
        seen_by_model: dict[str, str] = {}
        if following < len(raw):
            for message in _dict(raw[following].get("detail")).get("messages") or []:
                message = _dict(message)
                if message.get("role") == "tool" and message.get("tool_call_id"):
                    seen_by_model[str(message["tool_call_id"])] = _text(message.get("content"))
        steps += _call_steps(calls, executed, seen_by_model, context)
    if omitted:
        notes.append(
            f"the agent's message record holds only the end of the episode: it starts after {omitted} messages that "
            f"were not recorded; {len(earlier)} earlier commands come from the command record"
        )
        note = f"{_FROM_COMMAND_RECORD}: the agent's message record does not hold this part of the episode"
        steps = [_logged_step(record, context, note) for record in earlier] + steps
    if cut := _cut_note(system_prompt):
        notes.append(f"the system prompt: {cut}")
    tools = _tool_names(_dict(raw[calls_at[0]].get("detail")).get("tools")) if calls_at else None
    return system_prompt, steps, notes, tools, bool(omitted)


def _tool_names(tools: Any) -> tuple[str, ...] | None:
    """The names in a model call's tool list: the names alone (``_tool_summary`` in
    ``evaluator/trajectory_paths.py``), or the whole list as JSON text in an episode saved before 2026-11-16.
    None when there is no list, or the text cannot be read (it was cut when saved)."""
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except ValueError:
            return None
    if not isinstance(tools, list):
        return None
    names = (_dict(tool).get("name") or _dict(_dict(tool).get("function")).get("name") for tool in tools)
    return tuple(dict.fromkeys(str(name) for name in names if name))


def _reply_note(empty: str, reasoning: str, reply_cut: str) -> str:
    """An assistant step's note: an empty response, what was cut from its thinking, what of its reply."""
    thinking = _cut_note(reasoning)
    parts = [empty, thinking and f"the thinking: {thinking}", reply_cut and f"the reply: {reply_cut}"]
    return "; ".join(filter(None, parts))


def _call_steps(
    calls: list[dict[str, Any]], executed: list[dict[str, Any]], seen_by_model: dict[str, str], context: _Context
) -> list[dict[str, Any]]:
    """One step per call, paired with its executed tool step: exactly by name and arguments, else by name.

    The second pass covers a tool that records its arguments changed (``"30"`` as ``30``).
    """
    paired: dict[int, dict[str, Any]] = {}
    left = list(executed)
    for number, call in enumerate(calls):
        name, arguments = str(call.get("name") or ""), _arguments(call.get("arguments"))
        match = next(
            (item for item in left if item.get("tool_name") == name and _arguments(item.get("call_args")) == arguments),
            None,
        )
        if match is not None:
            paired[number] = match
            left.remove(match)
    for number, call in enumerate(calls):
        if number not in paired:
            match = next((item for item in left if item.get("tool_name") == call.get("name")), None)
            if match is not None:
                paired[number] = match
                left.remove(match)
    steps = []
    for number, call in enumerate(calls):
        name, arguments = str(call.get("name") or ""), _arguments(call.get("arguments"))
        shown = seen_by_model.get(str(call.get("id")))
        if number in paired:
            item = paired[number]
            steps.append(_executed_step(name, arguments, str(item.get("call_result") or ""), shown, context))
        elif shown is not None:
            step = _tool_step(name, arguments, shown, None if _bash_parts(shown) else False, context)
            note = "no tool step was recorded; this is what the agent was shown"
            step["note"] = "; ".join(filter(None, [note, step["note"]]))
            steps.append(step)
        else:
            command, options = _command_of(name, arguments)
            steps.append(
                {
                    "role": "tool",
                    "tool": name,
                    "command": command,
                    "options": options,
                    "status": "unknown",
                    "note": "no result was recorded",
                }
            )
    for item in left:
        name = str(item.get("tool_name") or "")
        arguments, call_result = _arguments(item.get("call_args")), str(item.get("call_result") or "")
        steps.append(_executed_step(name, arguments, call_result, None, context))
    return steps


def _executed_step(name: str, arguments: Any, call_result: str, shown: str | None, context: _Context) -> dict[str, Any]:
    """A tool step from an executed call: what the model was shown when known, else the parsed repr."""
    success, data, error = _parse_tool_result(call_result)
    if shown is not None:
        content = shown
    elif isinstance(data, dict) and isinstance(data.get("content"), str):
        content = data["content"]
    elif data is not None:
        content = json.dumps(data, ensure_ascii=False, default=str)
    elif error:
        content = error
    else:
        content = _salvage_content(call_result) or call_result
    logged = _pop_logged(context.log, _command_of(name, arguments)[0]) if name == "bash" else None
    return _tool_step(name, arguments, content, success, context, logged)


def _earlier_records(raw: list[dict[str, Any]], log: tuple[_Logged, ...]) -> list[_Logged]:
    """The command log's records from before a trajectory that was recorded from a restart.

    The trajectory's first bash command is matched to its record in the log: the one that leaves as
    many later records of it as the trajectory runs it. A command that is not in the log (the log
    stops at 80) means every record is earlier. The records found are marked used, so that the
    trajectory's own commands are matched to the records after them.
    """
    commands = [
        str(_dict(_dict(step.get("detail")).get("call_args")).get("command") or "").strip()
        for step in raw
        if step.get("kind") == "tool" and _dict(step.get("detail")).get("tool_name") == "bash"
    ]
    found = [n for n, record in enumerate(log) if commands and record.command == commands[0]]
    runs = commands.count(commands[0]) if commands else 0
    stop = found[-runs] if found and len(found) >= runs else (found[0] if found else len(log))
    for record in log[:stop]:
        record.used = True
    return list(log[:stop])


### --- The episode's outcome, test log and patch


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return _dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def _metadata(result: dict[str, Any]) -> dict[str, Any]:
    return _dict(_dict(result.get("evaluation")).get("metadata"))


def _outcome(result: dict[str, Any], task_id: str) -> RunOutcome:
    evaluation, metadata, ended = _dict(result.get("evaluation")), _metadata(result), _dict(result.get("result"))
    reports = _dict(metadata.get("instance_report"))
    report = _dict(reports.get(task_id)) or next((item for item in reports.values() if isinstance(item, dict)), {})
    tests = report.get("tests_status")

    def names(group: str, outcome: str) -> list[str]:
        values = _dict(_dict(tests).get(group)).get(outcome)
        return [str(value) for value in values] if isinstance(values, list) else []

    changes = _dict(_dict(_dict(result.get("metadata")).get("execution")).get("workspace_changes"))
    changed = [
        f"{flag} {path}"
        for key, flag in (("added", "A"), ("modified", "M"), ("removed", "D"))
        for path in changes.get(key) or []
    ]
    passed, score = evaluation.get("passed"), result.get("score")
    termination = str(ended.get("termination_reason") or "")
    patch_applied, empty_patch = report.get("patch_successfully_applied"), metadata.get("empty_patch")
    return RunOutcome(
        task_id=task_id,
        resolved=passed if isinstance(passed, bool) else None,
        score=float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None,
        reason=str(evaluation.get("reason") or ""),
        result_type=str(ended.get("result_type") or ""),
        termination_reason=termination,
        iterations_used=_int(ended.get("iterations_used")),
        hit_step_limit=termination == "max_iterations" or ended.get("truncated_by_max_iterations") is True,
        output=_text(ended.get("output")),
        tests_reported=isinstance(tests, dict),
        failed_fail_to_pass=tuple(names("FAIL_TO_PASS", "failure")),
        failed_pass_to_pass=tuple(names("PASS_TO_PASS", "failure")),
        passed_fail_to_pass=len(names("FAIL_TO_PASS", "success")),
        passed_pass_to_pass=len(names("PASS_TO_PASS", "success")),
        patch_applied=patch_applied if isinstance(patch_applied, bool) else None,
        empty_patch=empty_patch if isinstance(empty_patch, bool) else None,
        changed_files=tuple(changed),
        method=str(evaluation.get("method") or ""),
        execution_error=str(result.get("error") or ""),
    )


def _recorded_file(task_dir: Path, recorded: Any) -> Path | None:
    """A file ``result.json`` names: this task folder's own copy when the path leads into a task folder.

    A copied task folder keeps the paths of the episode it was copied from; reading those could give
    another run's file.
    """
    if not recorded:
        return None
    path = Path(str(recorded))
    if "cases" in path.parts[:-1]:
        at = len(path.parts) - 1 - path.parts[::-1].index("cases")
        local = task_dir.joinpath(*path.parts[at + 2 :]) if at + 2 < len(path.parts) else None
        if local is not None and local.is_file():
            return local
        inside = task_dir.resolve() in path.resolve().parents
        return path if inside and path.is_file() else None
    return path if path.is_file() else None


def _test_log(result: dict[str, Any], task_dir: Path) -> tuple[str, str, str]:
    """``(text, source, note)``: the judge's whole log, else the excerpt in ``result.json``."""
    metadata = _metadata(result)
    path = _recorded_file(task_dir, metadata.get("test_output_path"))
    unreadable = ""
    if path is not None:
        try:
            return path.read_text(encoding="utf-8", errors="replace"), "full", ""
        except OSError as exc:
            unreadable = type(exc).__name__
    lost = f"could not be read ({unreadable})" if unreadable else "was not found"
    excerpt = metadata.get("test_output_excerpt")
    if not isinstance(excerpt, str) or not excerpt:
        return "", "", f"the judge's whole log {lost}, and no copy of it was kept" if unreadable else ""
    if _EXCERPT_CUT.search(excerpt):
        note = f"the judge's whole log {lost}: this is the excerpt kept with the outcome, cut in its middle"
    else:
        note = f"the judge's whole log {lost}: this is the copy kept with the outcome, which holds all of it"
    return excerpt, "excerpt", note


def _patch(result: dict[str, Any], task_dir: Path) -> tuple[str, str]:
    """``(patch, note)``: the patch ``result.json`` names, when its size is the one recorded."""
    metadata = _metadata(result)
    path = _recorded_file(task_dir, metadata.get("model_patch_path"))
    if path is None:
        return "", ""
    try:
        patch = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return "", f"the patch could not be read ({type(exc).__name__}): it is not shown"
    size = _int(metadata.get("model_patch_chars"))
    if size is not None and size != len(patch):
        return "", f"the patch has {len(patch):,} chars, not the {size:,} recorded: it is not shown"
    return patch, ""


### --- The whole run


def find_wrapper(statements: Sequence[str]) -> Wrapper:
    """The lines all ``statements`` share at their start and at their end: a benchmark's standing instruction.

    Give one statement per task, from before testing starts (the tasks' inputs) or from runs (the
    message that states the task). Fewer than two statements share nothing.
    """
    texts = [str(statement).split("\n") for statement in statements]
    if len(texts) < 2:
        return Wrapper()
    prefix: list[str] = []
    for lines in zip(*texts, strict=False):
        if any(line != lines[0] for line in lines):
            break
        prefix.append(lines[0])
    shortest = min(len(lines) for lines in texts)
    suffix: list[str] = []
    for lines in zip(*(reversed(lines[len(prefix) :]) for lines in texts), strict=False):
        if len(suffix) + len(prefix) >= shortest or any(line != lines[0] for line in lines):
            break
        suffix.insert(0, lines[0])
    return Wrapper(prefix=tuple(prefix), suffix=tuple(suffix))


def _cut_wrapper(text: str, wrapper: Wrapper) -> tuple[str, list[str]]:
    """``text`` without the wrapper's lines, where they stand as one block; and the lines that were cut."""
    lines, cut = text.split("\n"), []
    for block, last in ((wrapper.prefix, False), (wrapper.suffix, True)):
        if not block or not any(line.strip() for line in block):
            continue
        starts = [n for n in range(len(lines) - len(block) + 1) if tuple(lines[n : n + len(block)]) == block]
        if starts:
            at = starts[-1] if last else starts[0]
            mark = f"{len(block)} lines of the task wrapper cut, shown once before all the digests"
            lines[at : at + len(block)] = [_MARK.format(mark)]
            cut += block
    return "\n".join(lines), cut


def _final_message(steps: list[dict[str, Any]], output: str) -> None:
    """Make the final message, which ``result.json`` keeps whole, the episode's last reply.

    The last reply is replaced when it is the recorder's cut copy of it; the message is added when
    no reply holds it (an episode recorded only as a command log).
    """
    replies = [step for step in steps if step["role"] == "assistant"]
    if any(step.get("text", "").strip() == output.strip() for step in replies):
        return
    last = replies[-1] if replies else None
    if last is not None and _cut_copy_of(last.get("text", ""), output):
        last["text"] = output
        whole = "the agent's message record cut it; it is whole here, from the outcome record"
        last["note"] = _reply_note("", last.get("reasoning", ""), whole)
        return
    steps.append({"role": "assistant", "text": output, "note": "the final message, from the outcome record"})


def _cut_copy_of(text: str, whole: str) -> bool:
    """True when ``text`` is the recorder's cut copy of ``whole``: what it kept is ``whole``'s start and end."""
    pieces = re.split(r"\.\.\.\[truncated \d+ chars\](?:\.\.\.)?", text.strip())
    if len(pieces) < 2 or not pieces[0].strip():
        return False
    whole = whole.strip()
    return whole.startswith(pieces[0]) and whole.endswith(pieces[-1]) and len(whole) > len(pieces[0]) + len(pieces[-1])


def clean_run(
    task_dir: str | Path,
    *,
    rules: Sequence[LogRules] = (),
    passed_logs: Sequence[str] = (),
    wrapper: Wrapper = NO_WRAPPER,
    reference_answer: str = "",
    skills: Sequence[str] | None = None,
) -> CleanedRun:
    """Clean one episode from its task folder (``.../cases/c001_<id>/``, or an evidence view's ``cases/c00N``).

    ``rules`` are the benchmark's ``LogRules`` (``load_log_rules``); ``passed_logs`` the test logs of passed
    runs, for contrast (``read_test_log``); ``wrapper`` the task wrapper to cut from the messages
    (``find_wrapper``): the episode does not show its lines, which the proposer's input shows once, before all the
    digests (``Wrapper.parts``).  ``reference_answer`` is the task's, shown with the outcome: the judge's verdict
    alone does not say how far off an answer was.  ``skills`` are the harness's skills, which the target
    agent was offered (None: unknown, and the outcome does not list them).
    """
    task_dir = Path(task_dir)
    result = _read_json(task_dir / "result.json")
    task_id = str(result.get("case_id") or task_dir.name)
    outcome = replace(_outcome(result, task_id), reference_answer=reference_answer)
    notes: list[str] = []
    if not result:
        notes.append("the outcome record is missing or unreadable: the outcome is unknown")
    failed_tests = (*outcome.failed_fail_to_pass, *outcome.failed_pass_to_pass)
    context = _Context(rules=tuple(rules), failed_tests=failed_tests, log=_command_log(result))
    system_prompt, raw_steps, source, tools, restarted = "", [], "", None, False
    solver = task_dir / "tr" / "solver.jsonl"
    if solver.is_file():
        try:
            system_prompt, raw_steps, solver_notes, tools, restarted = _solver_steps(solver, context)
            source = "solver_trajectory"
            notes += solver_notes
        except (OSError, ValueError, TypeError) as exc:
            name = type(exc).__name__
            notes.append(
                f"the agent's message record could not be read ({name}); the commands come from the command record"
            )
    if not source:
        if not solver.is_file():
            notes.append("only the commands were recorded for this episode, not the messages or the thinking")
        raw_steps = [_logged_step(record, context, "") for record in context.log]
        source = "command_log"
    # Commands from the command log stand in for a part of the episode its trajectory does not hold (all of it, or
    # what came before a restart): that part's other tool calls, such as skill_tool's, were not recorded.
    partial = source == "command_log" or restarted
    if partial or any(_FROM_COMMAND_RECORD in step.get("note", "") for step in raw_steps):
        if len(context.log) >= _COMMAND_LOG_CAP:
            cap = _COMMAND_LOG_CAP
            notes.append(f"the command record keeps only the first {cap} commands; any later ones are missing")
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
    log_text, log_source, log_note = _test_log(result, task_dir)
    test_log = None
    if log_text:
        test_log = clean_log(log_text, rules=rules, failed_tests=failed_tests, references=passed_logs)
    notes += [log_note] if log_note else []
    if test_log is not None and test_log.kept_whole:
        notes.append("the cleaned test log failed the safety check, so the log is kept whole")
    patch, patch_note = _patch(result, task_dir)
    notes += [patch_note] if patch_note else []
    return CleanedRun(
        outcome=outcome,
        source=source,
        system_prompt=system_prompt,
        steps=steps,
        test_log=test_log,
        test_log_source=log_source,
        patch=patch,
        notes=tuple(notes),
        harness_use=_harness_use(steps, tools, skills, _pinned_skills(result), partial=partial),
    )


def _pinned_skills(result: dict[str, Any]) -> tuple[str, ...]:
    """The skills the evaluator pinned into every model call before the agent's first turn: a model picks them
    from the task's text (``RSISkillUseRail``, ``evaluator/runtime_adapters.py``), recorded in ``result.json``."""
    triggers = _dict(_dict(result.get("metadata")).get("execution")).get("skill_triggers")
    names = (
        str(item.get("selected_skill_name") or "")
        for item in (triggers if isinstance(triggers, list) else [])
        if isinstance(item, dict) and item.get("delivered") is True
    )
    return tuple(dict.fromkeys(name for name in names if name))


def _harness_use(
    steps: Sequence[Step],
    tools: tuple[str, ...] | None,
    skills: Sequence[str] | None,
    pinned: tuple[str, ...],
    *,
    partial: bool = False,
    skill_tool: SkillTool = SKILL_TOOL,
) -> tuple[str, ...]:
    """The outcome's lines on the tools and skills the target agent was given and used, written by code from the
    episode's records: the tool list of its first model call, its tool steps, the skills pinned at the start and its
    calls of ``skill_tool``.  A tool or skill it was given and never used is named as such, unless ``partial``: the
    record holds only part of the episode, and the rest may have used it."""
    called: dict[str, list[str]] = {}
    opened: dict[str, list[str]] = {}
    failed: dict[str, list[str]] = {}
    for step in steps:
        if step.role == "tool" and step.tool:
            called.setdefault(step.tool, []).append(step.step_id)
            if step.tool == skill_tool.name:
                (opened if step.status == "ok" else failed).setdefault(skill_name(step.command, skill_tool), []).append(
                    step.step_id
                )
    calls = "; ".join(f"{name} ×{len(ids)} ({_step_ids(ids)})" for name, ids in called.items())
    unused = [name for name in tools or () if name not in called]
    if partial:
        calls = f"{calls or 'none'} in the recorded part; the record holds only part of the episode"
    elif unused and calls:
        calls += f"; never called: {', '.join(unused)}"
    lines = [
        f"Tools given: {', '.join(tools) or 'none'}" if tools is not None else "Tools given: not recorded",
        f"Tool calls: {calls or 'none'}",
    ]
    if skills is not None:
        lines.append(f"Skills given: {', '.join(skills) or 'none'}")
    unused_skill = (
        "not pinned; the record does not show whether the agent opened it"
        if partial
        else "not pinned, and never opened by the agent"
    )
    uses = []
    for name in dict.fromkeys([*(skills or ()), *pinned, *opened, *failed]):
        how = ["pinned into every model call from the start"] if name in pinned else []
        how += [f"opened by the agent at {_step_ids(opened[name])}"] if name in opened else []
        how += [f"the agent's call to open it failed at {_step_ids(failed[name])}"] if name in failed else []
        uses.append(f"{name}: {', and '.join(how) or unused_skill}")
    if uses:
        lines.append(f"Skill use: {'; '.join(uses)}")
    return tuple(lines)


def _step_ids(ids: Sequence[str]) -> str:
    """Step ids for an outcome line: all of up to four; of more, the first three and the last."""
    return ", ".join(ids) if len(ids) <= 4 else f"{', '.join(ids[:3])}, ..., {ids[-1]}"


def skill_name(command: str, skill_tool: SkillTool = SKILL_TOOL) -> str:
    """The argument that names the skill in a call of ``skill_tool``, as the record holds it (its arguments as
    JSON)."""
    try:
        args = json.loads(command)
    except ValueError:
        return "?"
    return str(args.get(skill_tool.argument) or "?") if isinstance(args, dict) else "?"


#: How each judge compares a final answer with the reference answer, in the outcome's words.
_JUDGES = {
    "script_based": "a script; the final message must equal the reference answer exactly, with no other text",
    "llm_as_judge": "a model; it compares the final answer with the reference answer, not the exact text",
}


def render_run(run: CleanedRun) -> str:
    """The cleaned run as text: the outcome, an index of steps, the steps, the test log, the patch."""
    outcome = run.outcome
    verdict = {True: "resolved", False: "not resolved", None: "not graded"}[outcome.resolved]
    details = [f"score {outcome.score:g}"] if outcome.score is not None else []
    details += [outcome.reason] if outcome.reason else []
    if outcome.hit_step_limit:
        used = f" ({outcome.iterations_used} model calls)" if outcome.iterations_used else ""
        ended = f"by the step limit{used}"
    elif outcome.result_type == "answer":
        ended = "with a final message"
    else:
        ended = ": ".join(filter(None, [outcome.result_type or "unknown", outcome.output]))
    if outcome.empty_patch:
        patch = "empty"
    else:
        patch = {True: "applied", False: "did not apply", None: "not reported"}[outcome.patch_applied]
    lines = [
        f"# Episode {outcome.task_id}",
        f"Outcome: {verdict}" + (f" ({'; '.join(details)})" if details else ""),
    ]
    if outcome.reference_answer:
        lines.append(f"Reference answer: {outcome.reference_answer}")
        if outcome.method in _JUDGES:
            lines.append(f"Judge: {_JUDGES[outcome.method]}")
    lines.append(f"Ended: {ended}")
    lines += run.harness_use
    if outcome.tests_reported:
        groups = (
            ("Tests the fix should make pass", outcome.passed_fail_to_pass, outcome.failed_fail_to_pass),
            ("Tests that passed before", outcome.passed_pass_to_pass, outcome.failed_pass_to_pass),
        )
        for label, passing, failing in groups:
            lines.append(f"{label}: {passing} passing, {len(failing)} failing" + (":" if failing else ""))
            lines += [f"- {name}" for name in failing]
    else:
        lines.append("Tests: not reported by the judge")
    lines.append(f"Patch: {patch}")
    lines.append("Changed files: " + (", ".join(outcome.changed_files) or "none"))
    index = (
        ("Failed commands", ("failed",)),
        ("Non-zero exits that are not failures", ("benign",)),
        ("Calls that failed to run or whose result is unknown", ("error", "unknown")),
    )
    for label, statuses in index:
        ids = [step.step_id for step in run.steps if step.status in statuses]
        lines.append(f"{label}: " + (", ".join(ids) or "none"))
    if outcome.execution_error:
        lines.append(f"Evaluation error: {outcome.execution_error}")
    lines += [f"Note: {note}" for note in run.notes]
    if run.system_prompt:
        lines += ["", "## The agent's system prompt", run.system_prompt]
    lines += ["", "## Steps"]
    for step in run.steps:
        lines.append("")
        note = f" · {step.note}" if step.note else ""
        if step.role == "tool":
            status = f"exit {step.exit_code}" if step.exit_code is not None else step.status
            if step.status in ("benign", "unknown") and step.exit_code is not None:
                status += f", {step.status}"
            lines.append(f"[{step.step_id}] {step.tool or 'tool'} · {status}{note}")
            if step.command:
                lines.append(f"$ {step.command}")
            if step.options:
                lines.append(f"({step.options})")
            if step.text:
                lines.append(step.text)
            if step.stderr:
                lines += ["(stderr)", step.stderr]
            continue
        calls = f" · calls: {', '.join(step.calls)}" if step.calls else ""
        lines.append(f"[{step.step_id}] {step.role}{calls}{note}")
        if step.reasoning:
            lines += ["(thinking)", step.reasoning]
        if step.text:
            lines += [*(["(reply)"] if step.reasoning else []), step.text]
    if run.test_log is not None:
        rules = ", ".join(run.test_log.rules) or "no benchmark rules"
        lines += ["", f"## The judge's test log ({rules}; {run.test_log_source} log)", run.test_log.text]
    if run.patch:
        lines += ["", "## The agent's patch", run.patch.rstrip("\n")]
    return "\n".join(lines) + "\n"
