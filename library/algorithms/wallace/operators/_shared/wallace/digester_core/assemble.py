# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The digest, built by code from the cuts a model chose.

The digester model never writes the digest. It reads the cleaned run as ``render_run`` writes it, with a number
such as ``L0042│ `` before each line it may cut: the lines of a long tool output and of a long judge's test log,
but for those that report a failure. It replies with JSON: the numbered stretches to cut, each with a few words
on the kind of text, and a few words on what each command does. Code then writes the digest in the ``⟦ ⟧`` format
the improver reads (``proposer_core/system_prompts/improver_prompt.py``): every part of the episode under a tag naming
where it comes from, copied exactly, but for the stretches cut, each replaced by one mark with its exact size.
Code also folds what it can check itself: tool steps repeated in a row, and a long output that recurs.

- ``number_record(run) -> NumberedRecord``: what the model reads;
- ``parse_reply(text) -> Reply``: what it chose, or ``ReplyError``;
- ``build_digest(record, reply) -> str``: the digest; an empty ``Reply()`` cuts nothing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import (  # noqa: PLC2701
    CleanedRun,
    Step,
    _names_test,
    _short_names,
    render_run,
)

#: A tool step's output (stdout and stderr together) or a judge's test log shorter than this is copied whole.
MIN_CUT_TEXT_CHARS = 1000
#: A stretch is cut only when it holds this many characters: a shorter one costs about as much as its mark.
_MIN_CUT_CHARS = 300
#: Python tracebacks outside a failure report that stay whole; of each later one, its frames may be cut.
_WHOLE_TRACEBACKS = 5
#: The most lines of one failure report, or of one traceback outside a report, that stay whatever the model asks;
#: its later lines have numbers like any other. A traceback's error always stays.
_REPORT_LINES = 100
#: The most lines of an error message, from its first, that stay after a traceback outside a failure report.
_ERROR_LINES = 10
#: The most characters of report bodies and traceback frames one text keeps whatever the model asks; past it, a
#: later report or traceback keeps only its failure lines and its error.
_PROTECTED_CHARS = 20_000
#: The most characters of the model's words kept in a tag or a mark.
_WORDS_CHARS = 80
#: The most line numbers one reply may name in all; the rest are ignored (no record has this many numbered lines).
_MAX_NUMBERS = 500_000

#: A line that reports a failure, as common test runners print it.
_FAILURE = re.compile(
    r"^(?:FAIL|ERROR): "  # unittest (and Django): a report's header
    r"|^(?:FAILED|ERROR) "  # pytest: a result line; unittest: its summary, "FAILED (failures=1)"
    r"|^E {3}|^>\s+\S"  # pytest: an error line, the line that failed
    r"|^\S+:\d+: [\w.]*(?:Error|Exception|Exit|Failure|Interrupt)\b"  # pytest: a crash line
    r"|^_{3,} .*\S.* _{3,}\s*$"  # pytest: a report's header, "____ test_x ____"
    r"|^={3,} .*(?:FAILURES|ERRORS|short test summary|failed|error).* ={3,}\s*$"  # pytest: a section, the result
    r"|^(?:Failed example|Exception raised):\s*$"  # doctest
    r"|^\s*--- FAIL: |^\s?FAIL\s|^\s*● | panicked at |^test result: FAILED|^test \S+ \.\.\. FAILED$"  # Go, Jest, cargo
    r"|\.\.\. (?:FAIL|ERROR)\s*$"  # unittest -v: a failing test's line in the listing
    r"|^\S+::\S.* (?:FAILED|ERROR)(?: +\[ *\d+%\])?\s*$"  # pytest -v: a failing test's line in the listing
    r"|^[A-Z][\w.]*(?:Error|Exception): "  # a Python error printed without its traceback
    r"|^(?:error|fatal)(?:\[[\w-]+\])?: |^Error: |^npm ERR! "  # compilers, git, Node, npm
    r"|^During handling of the above exception|^The above exception was the direct cause|^Exception ignored in"
)
_TRACEBACK = re.compile(r"^[\s|+]*(?:Exception Group )?Traceback \(most recent call last\):")
#: A line that starts a new record of a log or a test listing: it ends an error message outside a report.
_RECORD = re.compile(
    r"^\s*(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\b|^\d{4}-\d\d-\d\d[ T]\d\d:\d\d"
    r"|\.\.\. (?:ok|FAIL|ERROR|skipped|expected failure)\b|(?:PASSED|FAILED|SKIPPED|XFAIL|XPASS)\b"
)
_RULER = re.compile(r"^(?:=+|-+|\*+)$")
_UNITTEST_REPORT = re.compile(r"^(?:FAIL|ERROR): \S")
_PYTEST_REPORT = re.compile(r"^_{3,} .*\S.* _{3,}\s*$")
_DOCTEST_REPORT = re.compile(r'^File "[^"]+", line \d+, in \S')
_RAN = re.compile(r"^Ran \d+ tests? in ")
_EQUALS = re.compile(r"^={3,}")
_DASHES = re.compile(r"^-{20,}\s*$")
_CAPTURED = re.compile(r"^-{3,} Captured .* -{3,}\s*$")
_STARS = re.compile(r"^\*{20,}\s*$")
_RANGE = re.compile(r"^L(\d+)(?:\s*[-–—]\s*L?(\d+))?$")
_FORMAT_BRACKETS = re.compile(r"[⟦⟧⟪⟫]")
_SYSTEM_PROMPT_HEADING = "\n\n## The agent's system prompt\n"

#: Where a text sits in the episode: ``(step id, "output")``, ``(step id, "stderr")`` or ``("", "log")``.
Place = tuple[str, str]


@dataclass(frozen=True, slots=True)
class _Text:
    """A text whose lines may be cut: a tool step's output or stderr, or the judge's test log."""

    lines: tuple[str, ...]
    #: Each line's number; None for a line that always stays (it reports a failure).
    numbers: tuple[int | None, ...]


@dataclass(frozen=True, slots=True)
class NumberedRecord:
    """A cleaned run as the digester model reads it."""

    run: CleanedRun
    #: ``render_run(run)`` with ``L0001│ ``, ``L0002│ ``... before each line the model may cut.
    text: str
    #: The texts whose lines may be cut, by place.
    texts: dict[Place, _Text]
    #: How many lines are numbered: the numbers in use are 1 to ``count``.
    count: int
    #: Each number's place.
    places: dict[int, Place]
    #: What ``render_run`` writes before "## Steps": the outcome lines, the notes, the system prompt if any.
    head: str


@dataclass(frozen=True, slots=True)
class Cut:
    """One stretch the model asked to cut: its line numbers and a few words on the kind of text."""

    numbers: frozenset[int]
    what: str
    #: True for text a reader can get nothing from (a progress bar, padding, garbled output).
    no_signal: bool = False


@dataclass(frozen=True, slots=True)
class Reply:
    """What the model chose: its cuts in its order, and a few words per action by step id. Empty: nothing cut."""

    cuts: tuple[Cut, ...] = ()
    actions: dict[str, str] = field(default_factory=dict)


class ReplyError(ValueError):
    """The model's reply is not the JSON object the digester's prompt asks for."""


def number_record(run: CleanedRun) -> NumberedRecord:
    """The episode as ``render_run`` writes it, with ``L0001│ ``, ``L0002│ ``... before each line the model may cut."""
    names = _short_names(run.outcome.failed_fail_to_pass + run.outcome.failed_pass_to_pass)
    texts: dict[Place, _Text] = {}
    places: dict[int, Place] = {}
    count = 0
    for place, text in _cuttable(run):
        lines = text.split("\n")
        stays = _stays(lines, names)
        stays[-1] = stays[-1] or not lines[-1]  # the empty line after a final newline
        numbers: list[int | None] = []
        for keep in stays:
            if keep:
                numbers.append(None)
            else:
                count += 1
                numbers.append(count)
                places[count] = place
        texts[place] = _Text(lines=tuple(lines), numbers=tuple(numbers))
    width = max(4, len(str(count)))

    def shown(place: Place, text: str) -> str:
        numbered = texts.get(place)
        if numbered is None:
            return text
        return "\n".join(
            line if number is None else f"L{number:0{width}d}│ {line}"
            for line, number in zip(numbered.lines, numbered.numbers, strict=False)
        )

    head = _head(run)
    lines = [head, "", "## Steps"]
    for step in run.steps:
        lines.append("")
        note = f" · {step.note}" if step.note else ""
        if step.role == "tool":
            lines.append(f"[{step.step_id}] {step.tool or 'tool'} · {_status(step)}{note}")
            lines += [f"$ {step.command}"] if step.command else []
            lines += [f"({step.options})"] if step.options else []
            lines += [shown((step.step_id, "output"), step.text)] if step.text else []
            lines += ["(stderr)", shown((step.step_id, "stderr"), step.stderr)] if step.stderr else []
            continue
        calls = f" · calls: {', '.join(step.calls)}" if step.calls else ""
        lines.append(f"[{step.step_id}] {step.role}{calls}{note}")
        lines += ["(thinking)", step.reasoning] if step.reasoning else []
        lines += [*(["(reply)"] if step.reasoning else []), step.text] if step.text else []
    if run.test_log is not None:
        lines += ["", f"## The judge's test log ({_log_details(run)})", shown(("", "log"), run.test_log.text)]
    if run.patch:
        lines += ["", "## The agent's patch", run.patch.rstrip("\n")]
    text = "\n".join(lines) + "\n"
    return NumberedRecord(run=run, text=text, texts=texts, count=count, places=places, head=head)


def parse_reply(text: str) -> Reply:
    """The model's reply, read leniently: its JSON object, even in a code fence or after prose. ``ReplyError`` if
    it has none, or one of the wrong shape."""
    data = _json_object(text)
    cuts: list[Cut] = []
    room = _MAX_NUMBERS
    for key, no_signal in (("cuts", False), ("no_signal", True)):
        items = data.get(key) or []
        if not isinstance(items, list):
            raise ReplyError(f'"{key}" is not a list')
        for item in items:
            numbers = _numbers(item.get("lines"), room) if isinstance(item, dict) else frozenset()
            room -= len(numbers)
            if numbers:
                cuts.append(Cut(numbers=numbers, what=_words(item.get("what")), no_signal=no_signal))
    actions = data.get("actions") or {}
    if not isinstance(actions, dict):
        raise ReplyError('"actions" is not an object')
    words = {str(step_id).strip().strip("[]").strip(): _words(value) for step_id, value in actions.items()}
    return Reply(cuts=tuple(cuts), actions={step_id: value for step_id, value in words.items() if value})


def build_digest(record: NumberedRecord, reply: Reply) -> str:
    """The digest: each part of the episode under its tag, copied exactly but for the stretches ``reply`` cuts.

    Only numbered lines are cut, a stretch of them at a time, each stretch replaced by one mark with its exact
    size; a number that names no line is ignored, and a range stays in the text where it starts. Code also folds
    identical tool steps in a row, and names a long output shown whole before instead of copying it again; a line
    the model kept in any copy of an output that recurs stays.
    """
    run = record.run
    owner = _owners(record, reply)
    outcome = record.head
    if run.system_prompt:
        outcome = outcome[: len(outcome) - len(_SYSTEM_PROMPT_HEADING + run.system_prompt)]
    own_brackets = sum(record.text.count(bracket) for bracket in "⟦⟧")
    if own_brackets:
        outcome += (
            f'\nNote: the episode\'s own text holds "⟦" or "⟧" {own_brackets} times: there they are not tags or marks'
        )
    entries = [_entry("Episode outcome", "", "", outcome)]
    if run.system_prompt:
        entries.append(_entry("Agent's system prompt", "", "", run.system_prompt))
    task = next((step.step_id for step in run.steps if step.role == "user" and step.text), "")
    shown_whole: dict[tuple[str, str], str] = {}
    steps = run.steps
    index = 0
    while index < len(steps):
        step = steps[index]
        index += 1
        if step.role == "user":
            if step.text or step.note:
                kind = "Task" if step.step_id == task else "Message to the agent"
                entries.append(_entry(kind, step.step_id, step.note, step.text))
        elif step.role != "tool":
            if step.reasoning:
                entries.append(_entry("Agent's thinking", step.step_id, step.note, step.reasoning))
            if step.text or (step.note and not step.reasoning):
                entries.append(_entry("Agent's reply", step.step_id, "" if step.reasoning else step.note, step.text))
        else:
            group = [step]
            while (ahead := _next_tool(steps, index)) is not None and _same(steps[ahead], step):
                group.append(steps[ahead])
                index = ahead + 1
            entries += _tool_entries(record, group, reply, owner, shown_whole)
    if run.test_log is not None:
        log = _cut(record.texts.get(("", "log")), run.test_log.text, owner)
        entries.append(_entry("Judge's test log", "", _log_details(run), log))
    if run.patch:
        entries.append(_entry("Agent's patch", "", "", run.patch.rstrip("\n")))
    return "\n".join(entries)


def _head(run: CleanedRun) -> str:
    """What ``render_run`` writes before "## Steps", from a copy of the episode whose steps hold only their ids and
    statuses: nothing after its last "## Steps" can then be text of the episode."""
    bare = tuple(replace(step, text="", reasoning="", command="", options="", stderr="", note="") for step in run.steps)
    return render_run(replace(run, steps=bare, test_log=None, patch="")).rpartition("\n\n## Steps\n")[0]


def _cuttable(run: CleanedRun) -> list[tuple[Place, str]]:
    """The texts whose lines may be cut, in the episode's order: long tool outputs, then a long judge's test log."""
    texts: list[tuple[Place, str]] = []
    for step in run.steps:
        if step.role == "tool" and len(step.text) + len(step.stderr) >= MIN_CUT_TEXT_CHARS:
            parts = (("output", step.text), ("stderr", step.stderr))
            texts += [((step.step_id, part), text) for part, text in parts if text]
    if run.test_log is not None and len(run.test_log.text) >= MIN_CUT_TEXT_CHARS:
        texts.append((("", "log"), run.test_log.text))
    return texts


def _stays(lines: Sequence[str], names: tuple[str, ...]) -> list[bool]:
    """The lines that stay whatever the model asks, so that every failure the text reports survives.

    Always: each line that reports a failure (``_FAILURE``) or names a test the judge found failing, and each
    Python traceback's first line and its error. Then, in the text's order and while their size stays within
    ``_PROTECTED_CHARS``: the body of each failure report (unittest's, pytest's, doctest's) and the frames of the
    first ``_WHOLE_TRACEBACKS`` tracebacks outside a report, each up to ``_REPORT_LINES`` lines (``_body``).
    """
    stays = [bool(_FAILURE.search(line)) or _names_test(line, names) for line in lines]
    in_report = [False] * len(lines)
    bodies: list[tuple[int, range]] = []
    for start, end in _reports(lines):
        for line in range(start, end):
            in_report[line] = True
        bodies.append((start, _body(start, end)))
    loose = 0
    index = 0
    while index < len(lines):
        if not _TRACEBACK.match(lines[index]):
            index += 1
            continue
        error, end = _traceback(lines, index)
        for line in (index, *range(error, end)):
            stays[line] = True
        if not in_report[index]:
            loose += 1
            if loose <= _WHOLE_TRACEBACKS:
                bodies.append((index, _body(index, error)))
        index = max(end, index + 1)
    room = _PROTECTED_CHARS
    for _, body in sorted(bodies, key=lambda item: item[0]):
        size = sum(len(lines[line]) + 1 for line in body if not stays[line])
        if size <= room:
            room -= size
            for line in body:
                stays[line] = True
    return stays


def _body(start: int, end: int) -> Sequence[int]:
    """The lines of a report, or of a traceback's frames, that may stay: all of them up to ``_REPORT_LINES``; of a
    longer one, its first ten and the others last, nearest the error (a traceback lists the outermost frame first)."""
    if end - start <= _REPORT_LINES:
        return range(start, end)
    return [*range(start, start + 10), *range(end - (_REPORT_LINES - 10), end)]


def _reports(lines: Sequence[str]) -> list[tuple[int, int]]:
    """Each failure report as ``(first line, end)``: unittest's from its "FAIL:"/"ERROR:" header to the next ruler
    of "=" or "Ran N tests"; pytest's from its "____ name ____" header to the next header, section or captured
    output; doctest's from its "File ..., line N, in ..." to the next ruler of "*"."""
    reports: list[tuple[int, int]] = []
    for start, line in enumerate(lines):
        if _UNITTEST_REPORT.match(line):
            end = start + 1
            while end < len(lines) and not _ends_unittest_report(lines, end):
                end += 1
        elif _PYTEST_REPORT.match(line):
            end = start + 1
            while end < len(lines) and not (
                _PYTEST_REPORT.match(lines[end]) or _EQUALS.match(lines[end]) or _CAPTURED.match(lines[end])
            ):
                end += 1
        elif _DOCTEST_REPORT.match(line) and lines[start + 1 : start + 2] == ["Failed example:"]:
            end = start + 1
            while end < len(lines) and not _STARS.match(lines[end]):
                end += 1
        else:
            continue
        reports.append((start, end))
    return reports


def _ends_unittest_report(lines: Sequence[str], index: int) -> bool:
    line = lines[index]
    ran_next = index + 1 < len(lines) and bool(_RAN.match(lines[index + 1]))
    return bool(_EQUALS.match(line) or _RAN.match(line) or (_DASHES.match(line) and ran_next))


def _traceback(lines: Sequence[str], index: int) -> tuple[int, int]:
    """Where the error of the traceback starting at ``index`` begins and ends.

    Its frames are the lines indented more than its first line; the error starts at the next line, and runs until
    a blank line, a ruler, a new traceback, a less indented line or (after its first line) a new log record or test
    result, at most ``_ERROR_LINES`` lines.
    """
    pad = _pad(lines[index])
    error = index + 1
    while error < len(lines) and lines[error].strip() and _pad(lines[error]) > pad:
        error += 1
    end = error
    while end < len(lines) and end - error < _ERROR_LINES and _in_error(lines[end], pad, first=end == error):
        end += 1
    return error, end


def _in_error(line: str, pad: int, *, first: bool) -> bool:
    """Whether a line after a traceback's frames still belongs to its error."""
    if not line.strip() or _pad(line) < pad:
        return False
    if _RULER.match(line.strip(" \t|+")) or _TRACEBACK.match(line):
        return False
    return first or not _RECORD.search(line)


def _pad(line: str) -> int:
    """How far a line is indented, counting the "|" and "+" of an exception group's tree as indentation."""
    return len(line) - len(line.lstrip(" \t|+"))


def _json_object(text: str) -> dict:
    """The first JSON object in ``text`` that holds a key of the reply, wherever it starts."""
    decoder = json.JSONDecoder()
    index = text.find("{")
    while index >= 0:
        try:
            value, _ = decoder.raw_decode(text, index)
        except (ValueError, RecursionError):
            value = None
        if isinstance(value, dict) and value.keys() & {"cuts", "no_signal", "actions"}:
            return value
        index = text.find("{", index + 1)
    raise ReplyError('the reply holds no JSON object with "cuts", "no_signal" or "actions"')


def _numbers(value: object, room: int) -> frozenset[int]:
    """The line numbers a cut names, at most ``room`` of them: "L0120", "L0120-L0180", several of them split by
    commas, or a list of them."""
    specs = value if isinstance(value, list) else [value]
    numbers: set[int] = set()
    for spec in specs:
        if len(numbers) >= room:
            break
        if isinstance(spec, int) and not isinstance(spec, bool):
            numbers.add(spec)
            continue
        if not isinstance(spec, str):
            continue
        for part in spec.split(","):
            match = _RANGE.match(part.strip())
            if match and len(match[0]) < 40 and len(numbers) < room:  # thousands of digits name no line
                first, last = sorted((int(match[1]), int(match[2] or match[1])))
                numbers.update(range(first, min(last, first + room - len(numbers) - 1) + 1))
    return frozenset(numbers)


def _words(value: object) -> str:
    """A few of the model's words made safe for a tag or a mark: one line, no bracket of the format, short."""
    if not isinstance(value, str):
        return ""
    text = " ".join(_FORMAT_BRACKETS.sub("", value).replace("·", "-").split())
    return text if len(text) <= _WORDS_CHARS else text[:_WORDS_CHARS].rsplit(" ", 1)[0]


def _owners(record: NumberedRecord, reply: Reply) -> dict[int, Cut]:
    """Which cut owns each numbered line: the first that names it. A run of consecutive numbers stays in the text
    where it starts, so a range that runs past the end of one output cuts nothing of the next."""
    owner: dict[int, Cut] = {}
    for cut in reply.cuts:
        place: Place | None = None
        previous = None
        for number in sorted(n for n in cut.numbers if 1 <= n <= record.count):
            if previous is None or number != previous + 1:
                place = record.places[number]
            if record.places[number] == place:
                owner.setdefault(number, cut)
            previous = number
    return owner


def _next_tool(steps: Sequence[Step], index: int) -> int | None:
    """The index of the next tool step, past assistant steps that only call tools (they have no entry), or None."""
    while (
        index < len(steps)
        and steps[index].role == "assistant"
        and not (steps[index].text or steps[index].reasoning or steps[index].note)
    ):
        index += 1
    return index if index < len(steps) and steps[index].role == "tool" else None


def _same(first: Step, second: Step) -> bool:
    """Whether two tool steps are the same call with the same result, apart from their step ids."""
    fields = ("tool", "command", "options", "text", "stderr", "exit_code", "status", "note")
    return all(getattr(first, name) == getattr(second, name) for name in fields)


def _tool_entries(
    record: NumberedRecord, group: list[Step], reply: Reply, owner: dict[int, Cut], shown_whole: dict
) -> list[str]:
    """A tool step's action and log; identical steps in a row once, with their range of steps and their count."""
    step = group[0]
    steps = step.step_id if len(group) == 1 else f"{step.step_id}–{group[-1].step_id}"
    times = f" · ×{len(group)}" if len(group) > 1 else ""
    words = next((reply.actions[other.step_id] for other in group if other.step_id in reply.actions), "")
    tool = step.tool or "tool"
    command = "\n".join(part for part in (step.command, f"({step.options})" if step.options else "") if part)
    action = _entry("Agent's action", steps, (f"{tool}: {words}" if words else tool) + times, command)
    details = _status(step) + (f" · {step.note}" if step.note else "") + times
    return [action, _entry("System log", steps, details, _log(record, group, owner, shown_whole))]


def _log(record: NumberedRecord, group: list[Step], owner: dict[int, Cut], shown_whole: dict) -> str:
    """What a tool step returned, cut where the model cut every copy of a line in ``group``; a long output already
    shown whole is named instead of copied again."""
    step = group[0]
    key = (step.text, step.stderr)
    if len(step.text) + len(step.stderr) >= MIN_CUT_TEXT_CHARS and key in shown_whole:
        return f"⟦same text as {shown_whole[key]}⟧"
    parts = []
    for part, text in (("output", step.text), ("stderr", step.stderr)):
        if text:
            numbered = record.texts.get((step.step_id, part))
            copies = [record.texts.get((other.step_id, part)) for other in group]
            parts += ["(stderr)"] if part == "stderr" else []
            parts.append(_cut(numbered, text, _in_every_copy(numbered, copies, owner)))
    log = "\n".join(parts)
    if len(step.text) + len(step.stderr) >= MIN_CUT_TEXT_CHARS and log == "\n".join(
        [step.text] * bool(step.text) + ["(stderr)", step.stderr] * bool(step.stderr)
    ):
        shown_whole[key] = step.step_id
    return log


def _in_every_copy(numbered: _Text | None, copies: list[_Text | None], owner: dict[int, Cut]) -> dict[int, Cut]:
    """``owner`` for the first copy's numbers, keeping a line's cut only where the model cut that line in every copy."""
    if numbered is None or len(copies) == 1:
        return owner
    kept: dict[int, Cut] = {}
    for index, number in enumerate(numbered.numbers):
        mine = [copy.numbers[index] for copy in copies if copy is not None]
        if number is not None and len(mine) == len(copies) and all(other in owner for other in mine):
            kept[number] = owner.get(number) or owner[mine[0]]
    return kept


def _cut(numbered: _Text | None, text: str, owner: dict[int, Cut]) -> str:
    """``text`` with each stretch of numbered lines that one cut owns replaced by its mark; short stretches stay."""
    if numbered is None:
        return text
    lines, numbers = numbered.lines, numbered.numbers
    out: list[str] = []
    index = 0
    while index < len(lines):
        cut = owner.get(numbers[index]) if numbers[index] is not None else None
        if cut is None:
            out.append(lines[index])
            index += 1
            continue
        end = index
        while end < len(lines) and numbers[end] is not None and owner.get(numbers[end]) is cut:
            end += 1
        removed = lines[index:end]
        size = len("\n".join(removed))
        if size >= _MIN_CUT_CHARS:
            out.append(_mark(cut, len(removed), size))
        else:
            out += removed
        index = end
    return "\n".join(out)


def _mark(cut: Cut, lines: int, chars: int) -> str:
    size = f"{lines:,} line{'' if lines == 1 else 's'}, {chars:,} characters"
    if cut.no_signal:
        return f"⟦no clear signal: {cut.what or 'unreadable text'}, {size}⟧"
    return f"⟦cut: {size} of {cut.what or 'output'}⟧"


def _entry(kind: str, steps: str, details: str, body: str) -> str:
    """One entry of the digest: its tag, then its text from the next line."""
    tag = "⟦" + " · ".join(part for part in (kind, steps, details) if part) + "⟧"
    return f"{tag}\n{body}" if body else tag


def _status(step: Step) -> str:
    """A tool step's status as ``render_run`` writes it: its exit code, else its status."""
    status = f"exit {step.exit_code}" if step.exit_code is not None else step.status
    if step.status in ("benign", "unknown") and step.exit_code is not None:
        status += f", {step.status}"
    return status


def _log_details(run: CleanedRun) -> str:
    """The details of the judge's test log, as ``render_run`` writes them in its heading; the episode has a test log."""
    rules = ", ".join(run.test_log.rules) or "no benchmark rules"
    return f"{rules}; {run.test_log_source} log"
