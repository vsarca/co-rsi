# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Log rules for the test runners of SWE-bench's repositories.

Each object follows the cleaner's ``LogRules`` protocol (``digester_core/cleaner.py``): ``applies`` says whether the
output is that runner's, ``reports`` names its failure reports (never changed), ``noise`` names lines that may go
with a counted marker, ``important`` names lines that report a failure or a verdict. The rules read lines only, so
they work on the judge's log and on the agent's own test runs, which are mostly piped through ``tail`` or ``head``:
no rule assumes a run's header or start line is there.

What the cleaner still enforces whatever a rule says: a line that names a failing test, mentions an error or marks a
cut stays, even when a rule calls it noise.

The runners, and which repositories use them, are in the schema in ``swebench.py``. Everything here is fitted to what
SWE-bench's own logs and the agent's runs print; another benchmark gets its own module.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

#: The first line of a Python traceback, and its last line (the exception); both start at column 0.
_PYTHON_FAILURE = re.compile(r"^(?:Traceback \(most recent call last\)|(?:[\w.]+\.)?\w*(?:Error|Exception)(?::|$))")
#: One frame of a plain Python traceback: this line and the indented lines under it.
_FRAME = re.compile(r'^\s+File ".+", line \d+(?:, in .+)?\s*$')
#: Two frames count as equal only when every line of both is the same; a block of at most this many frames
#: that repeats exactly this many times in a row or more is folded.
_MAX_BLOCK_FRAMES = 40
_MIN_COPIES = 3


def _is_rule(line: str, char: str) -> bool:
    """True for a full-width rule of ``char``: unittest prints them around a report, sympy before one."""
    line = line.rstrip()
    return len(line) >= 10 and line == char * len(line)


def repeated_frames(lines: Sequence[str]) -> list[tuple[int, int, int, int]]:
    """``(begin, end, copies, frames)`` for each run of a traceback's frames that may go.

    A traceback that recursed can print the same few frames hundreds of times. A block of at most 40 frames that
    repeats exactly, at least 3 times in a row, keeps its first copy and its last; ``begin`` to ``end`` are the
    ``copies`` copies between them, each ``frames`` frames long. Every other line of the traceback stays, in particular
    the frames around the run, the test's own frame and the exception line.

    This names runs inside failure reports too, and those stay: the cleaner never changes a report, whatever a rule
    calls noise. Only a traceback outside any report folds (an agent's own script, a crash before the tests start).
    """
    runs: list[tuple[int, int, int, int]] = []
    index, count = 0, len(lines)
    while index < count:
        if not _FRAME.match(lines[index]):
            index += 1
            continue
        spans = []  # (first line, end) of each frame of this traceback
        while index < count and _FRAME.match(lines[index]):
            end = index + 1
            while end < count and lines[end].startswith("  ") and not _FRAME.match(lines[end]):
                end += 1
            spans.append((index, end))
            index = end
        runs += _repeats(lines, spans)
    return runs


def _repeats(lines: Sequence[str], spans: list[tuple[int, int]]) -> list[tuple[int, int, int, int]]:
    """The folds of one traceback, from the first frame on: at each frame, the longest run of an exact repeat."""
    keys = [tuple(lines[begin:end]) for begin, end in spans]
    runs: list[tuple[int, int, int, int]] = []
    at = 0
    while at + _MIN_COPIES <= len(keys):
        best_copies, best_size = 0, 0
        for size in range(1, _MAX_BLOCK_FRAMES + 1):
            if at + _MIN_COPIES * size > len(keys):
                break
            block, copies = keys[at : at + size], 1
            while keys[at + copies * size : at + (copies + 1) * size] == block:
                copies += 1
            if copies >= _MIN_COPIES and copies * size > best_copies * best_size:
                best_copies, best_size = copies, size
        if best_size:
            runs.append(
                (spans[at + best_size][0], spans[at + (best_copies - 1) * best_size][0], best_copies - 2, best_size)
            )
            at += best_copies * best_size
        else:
            at += 1
    return runs


class PytestRules:
    """pytest, with or without ``tox`` around it (sphinx): reports, sections that are noise, its header, passing lines.

    Sections are found with a nesting count: ``pytest-dev``'s own tests print whole inner pytest sessions, with their
    own ``FAILURES`` and closing lines, inside the captured output of the outer ones.
    """

    name = "pytest"
    _HEADING = re.compile(r"^=+ (.+?) =+\s*$")
    _START = re.compile(r"^=+ test session starts =+\s*$")
    #: The name of a session's closing line, "1 failed, 2 passed in 0.12s" or the older "... in 0.08 seconds".
    _CLOSING = re.compile(r" in \d+(?:\.\d+)? ?s(?:econds)?(?: \([\d:]+\))?$")
    #: A verdict line of ``-q``, which has no "=": "1 passed, 3 warnings in 0.21s", "no tests ran in 0.00s".
    _QUIET_VERDICT = re.compile(
        r"^(?:\d+ (?:passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?)\b.*|no tests ran) "
        r"in \d+(?:\.\d+)? ?s(?:econds)?(?: \([\d:]+\))?\s*$"
    )
    #: The short summary's passing lines, "PASSED id" and "XPASS id ...", and ``-v``'s "id PASSED [ 50%]".
    _PASSING = re.compile(r"^(?:PASSED|XPASS) \S|^\S+::\S.* (?:PASSED|XPASS(?: \(.*\))?)(?: +\[ *\d+%\])?\s*$")
    _HEADER_LINE = re.compile(
        r"^(?:platform \S+ -- Python |cachedir: |hypothesis profile |rootdir: |configfile: |inifile: |testpaths: "
        r"|plugins: |collecting \.\.\.|collected \d+ items?\b)"
    )
    _COLLECTED = re.compile(r"^(?:collecting \.\.\.|collected \d+ items?\b)")
    _FAILURE_SECTIONS = ("FAILURES", "ERRORS")
    _SUMMARY = "short test summary info"
    #: Sections that say nothing about a failure: the passing tests' output, warnings, timings.
    _NOISE_SECTION = re.compile(r"(?i)^(?:PASSES|warnings summary|slowest(?: \d+)? durations)$")
    #: pytest's own sections; with the start line and the closing line, the only framed lines that count.
    _KNOWN_SECTION = re.compile(
        rf"(?i)^(?:FAILURES|ERRORS|PASSES|warnings summary|slowest(?: \d+)? durations|{_SUMMARY})$"
    )
    #: What may follow in such a section; anything else (grep's "--", a ``-q`` verdict, other text) ends it. The
    #: section's own heading lines (a test id, or "None" when pytest 3 has no location) are what real logs hold.
    _WARNING_LINE = re.compile(r"^(?:$|\s|\S+:\d+$|\S.*: \d+ warnings?$|-- Docs: |\S+::\S+$|None$)")
    _DURATION_LINE = re.compile(r"^(?:$|\d+(?:\.\d+)?s (?:setup|call|teardown) |\(\d+ durations < )")
    _IMPORTANT = re.compile(r"^(?:E {2,}\S|(?:FAILED|ERROR) \S|!{3,} .* !{3,}$)")

    def applies(self, lines: Sequence[str]) -> bool:
        passing = 0
        for line in lines:
            if line.startswith("=") and self._is_pytest_heading(line):
                return True
            if self._QUIET_VERDICT.match(line):
                return True
            if self._PASSING.match(line):
                passing += 1
                if passing >= 3:
                    return True
        return False

    def test_run(self, lines: Sequence[str]) -> tuple[int, int] | None:
        return None

    def reports(self, lines: Sequence[str]) -> list[tuple[int, int]]:
        return [(begin, end) for name, begin, end in self._sections(lines) if name in self._FAILURE_SECTIONS]

    def noise(self, lines: Sequence[str]) -> list[str]:
        kinds = [""] * len(lines)
        for index, line in enumerate(lines):
            if self._PASSING.match(line):
                kinds[index] = "passing-test lines"
            elif self._HEADER_LINE.match(line) or self._START.match(line):
                kinds[index] = "lines of the pytest header"
            if self._START.match(line):
                self._mark_header(lines, index, kinds)
        for name, begin, end in self._sections(lines):
            if not self._NOISE_SECTION.match(name):
                continue
            kind = f'lines of the pytest section "{name}"'
            kinds[begin] = kind
            for index in range(begin + 1, end):
                if not self._in_section(name, lines[index]):
                    break
                kinds[index] = kind
        return kinds

    def important(self, line: str) -> bool:
        if self._IMPORTANT.match(line) or _PYTHON_FAILURE.match(line) or self._QUIET_VERDICT.match(line):
            return True
        match = self._HEADING.match(line) if line.startswith("=") else None
        return bool(match and self._is_closing(match.group(1)))

    def _is_pytest_heading(self, line: str) -> bool:
        """A start line, a known section's heading, or a session's closing line (sympy's has "tests finished")."""
        match = self._HEADING.match(line)
        if match is None:
            return False
        name = match.group(1)
        return bool(self._START.match(line) or self._KNOWN_SECTION.match(name) or self._is_closing(name))

    def _is_closing(self, name: str) -> bool:
        return bool(self._CLOSING.search(name)) and not name.startswith("tests finished")

    def _sections(self, lines: Sequence[str]) -> list[tuple[str, int, int]]:
        """The sessions' top-level sections as ``(name, heading, end)``.

        Only pytest's own lines count (``_pytest_headings``): a captured ``=== Build log ===`` neither ends nor opens
        a section. An inner session's start line raises the nesting and its closing line lowers it; only headings
        outside inner sessions count. A log piped through ``tail`` has no start line and counts as one session; a
        start line inside an open FAILURES or ERRORS section is an inner session even with no outer start line.

        A closing line is the last line a session prints, so the log's last closing line (``_ends_log``), and the
        summary heading right before it, are the run's own even when an inner session above them never closed. A
        closing line inside a failure report that neither the log's end nor a new session's start line follows is
        captured output and does not end the report. A captured line that repeats one of pytest's own headings word
        for word cannot be told from the real one.
        """
        found = self._pytest_headings(lines)
        heads: list[tuple[str, int]] = []
        depth = 0
        for position, (index, name, kind) in enumerate(found):
            ends_log = self._ends_log(found, position)
            in_report = bool(heads) and heads[-1][0] in self._FAILURE_SECTIONS
            if depth > 1 and ends_log:
                depth = 1
            if kind == "start":
                if in_report and depth == 0:
                    depth = 1
                depth += 1
                if depth == 1:
                    heads.append((name, index))
            elif kind == "closing":
                before_start = position + 1 < len(found) and found[position + 1][2] == "start"
                if depth > 1:
                    depth -= 1
                elif ends_log or before_start or not in_report:
                    heads.append((name, index))
                    depth = 0
            elif depth <= 1:
                heads.append((name, index))
        return [
            (name, begin, heads[position + 1][1] if position + 1 < len(heads) else len(lines))
            for position, (name, begin) in enumerate(heads)
        ]

    def _pytest_headings(self, lines: Sequence[str]) -> list[tuple[int, str, str]]:
        """pytest's own framed lines, in order: ``(index, name, kind)``, the kind being start, closing or section."""
        found: list[tuple[int, str, str]] = []
        for index, line in enumerate(lines):
            match = self._HEADING.match(line) if line.startswith("=") else None
            if match is None or not self._is_pytest_heading(line):
                continue
            name = match.group(1)
            kind = "start" if self._START.match(line) else "closing" if self._is_closing(name) else "section"
            found.append((index, name, kind))
        return found

    def _ends_log(self, found: list[tuple[int, str, str]], position: int) -> bool:
        """True for the log's last closing line and for the summary heading right before it."""
        closing = position + 1 if found[position][1].lower() == self._SUMMARY else position
        return closing == len(found) - 1 and found[closing][2] == "closing"

    def _mark_header(self, lines: Sequence[str], start: int, kinds: list[str]) -> None:
        """Everything between the start line and "collected N items": plugins print their own header (astropy's)."""
        for index in range(start + 1, min(start + 80, len(lines))):
            if self._COLLECTED.match(lines[index]):
                kinds[start + 1 : index + 1] = ["lines of the pytest header"] * (index - start)
                return

    def _in_section(self, name: str, line: str) -> bool:
        if line == "--":
            return False
        if name.lower() == "warnings summary":
            return bool(self._WARNING_LINE.match(line))
        if name.lower().startswith("slowest"):
            return bool(self._DURATION_LINE.match(line))
        return True


class UnittestRules:
    """unittest, and Django's runtests: its ``FAIL:``/``ERROR:`` reports, its verdict and its passing lines."""

    name = "unittest"
    _RAN = re.compile(r"^Ran \d+ tests? in [\d.]+s\s*$")
    _VERDICT = re.compile(r"^(?:OK|FAILED|NO TESTS RAN)(?: \(.*\))?\s*$")
    _PASSING = re.compile(r" \.\.\. ok\s*$")
    #: A test with a docstring is printed on two lines at verbosity 2: its name, then the docstring and "... ok".
    _NAME = re.compile(r"^\w+ \([\w.]+\)\s*$")
    _REPORT = re.compile(r"^(?:FAIL|ERROR): ")
    #: unittest's own separator lines are exactly this wide.
    _RULE_WIDTH = 70

    def applies(self, lines: Sequence[str]) -> bool:
        passing = 0
        for index, line in enumerate(lines):
            # A verdict or a report's head: a run piped through ``tail`` or ``grep`` may hold only that.
            report = index and self._REPORT.match(line) and _is_rule(lines[index - 1], "=")
            if self._RAN.match(line) or report:
                return True
            if self._PASSING.search(line):
                passing += 1
                if passing >= 3:
                    return True
        return False

    def test_run(self, lines: Sequence[str]) -> tuple[int, int] | None:
        return None

    def reports(self, lines: Sequence[str]) -> list[tuple[int, int]]:
        spans = []
        for index, line in enumerate(lines):
            if index and self._REPORT.match(line) and _is_rule(lines[index - 1], "="):
                end = index + 1
                while end < len(lines) and not self._ends_report(lines, end):
                    if _is_rule(lines[end], "-") and end + 1 < len(lines) and self._RAN.match(lines[end + 1]):
                        break
                    end += 1
                spans.append((index - 1, end))
        return spans

    def noise(self, lines: Sequence[str]) -> list[str]:
        kinds = [""] * len(lines)
        for index, line in enumerate(lines):
            if self._PASSING.search(line):
                kinds[index] = "passing-test lines"
                if index and self._NAME.match(lines[index - 1]):
                    kinds[index - 1] = "passing-test lines"
        return kinds

    def important(self, line: str) -> bool:
        return bool(
            self._RAN.match(line)
            or self._VERDICT.match(line)
            or self._REPORT.match(line)
            or _PYTHON_FAILURE.match(line)
        )

    def _ends_report(self, lines: Sequence[str], at: int) -> bool:
        """A ``=`` rule that ends a report: unittest's own, full width, or any width right before the next report.

        A shorter rule anywhere else is the test's own text (an assertion message that prints one) and stays inside.
        """
        rule = lines[at].rstrip()
        if not _is_rule(rule, "="):
            return False
        return len(rule) == self._RULE_WIDTH or (at + 1 < len(lines) and bool(self._REPORT.match(lines[at + 1])))


class DjangoRules:
    """Django's test runner, beyond unittest: the lines that set up and tear down its test databases."""

    name = "django"
    _SETUP = re.compile(
        r"^\s*(?:(?:Creating|Destroying|Cloning) test database for alias .*|Creating table \w+|Applying [\w.]+\.\.\. OK"
        r"|Synchroniz(?:e|ing) .*|Running deferred SQL\.\.\.|Running migrations:|Operations to perform:"
        r"|Creating tables\.\.\.|Apply all migrations: .*|Testing against Django installed in .*"
        r"|System check identified no issues \(\d+ silenced\)\.|Importing application \w+"
        r"|Skipping setup of unused database\(s\): .*|Found \d+ test\(s\)\.|Adding (?:permission|content type) .*)\s*$"
    )

    def applies(self, lines: Sequence[str]) -> bool:
        return any(self._SETUP.match(line) for line in lines)

    def test_run(self, lines: Sequence[str]) -> tuple[int, int] | None:
        return None

    def reports(self, lines: Sequence[str]) -> list[tuple[int, int]]:
        return []

    def noise(self, lines: Sequence[str]) -> list[str]:
        return ["lines of Django's test-database setup" if self._SETUP.match(line) else "" for line in lines]

    def important(self, line: str) -> bool:
        return False


class SympyRules:
    """sympy's ``bin/test``: its reports, its verdict (one line, or wrapped on two), its header, its passing lines."""

    name = "sympy"
    _START = re.compile(r"^=+ test process starts =+\s*$")
    #: "==== tests finished: 4 passed, 1 failed, in 0.48 seconds ====", or, when too long, on two lines with no "=".
    _FINISHED = re.compile(r"^=* ?tests finished: ")
    _FINISHED_WRAPPED = re.compile(r"^in \d+(?:\.\d+)? seconds\s*$")
    _NOT_COMMIT = re.compile(r"^DO \*NOT\* COMMIT!")
    #: A report's heading: "____ path.py:test_name ____" centred at width 80; a very long name has no underscores.
    _REPORT_HEADING = re.compile(r"^_* \S+\.py:\S+ _*\s*$")
    _HEADER_LINE = re.compile(r"^(?:executable|architecture|cache|ground types|numpy|random seed|hash randomization): ")
    #: A passing or expected-to-fail test, "test_x ok", with its file's "[OK]" on the file's last test.
    _PASSING = re.compile(r"^test_\w+ (?:ok|f)\s*(?:\[OK\])?\s*$")
    _FAILED_FILE = re.compile(r"\[FAIL\]\s*$")

    def applies(self, lines: Sequence[str]) -> bool:
        return any(
            self._START.match(line)
            or self._FINISHED.match(line)
            or (line.startswith("_") and self._REPORT_HEADING.match(line))
            for line in lines
        )

    def test_run(self, lines: Sequence[str]) -> tuple[int, int] | None:
        return None

    def reports(self, lines: Sequence[str]) -> list[tuple[int, int]]:
        spans = []
        for index, line in enumerate(lines):
            if self._REPORT_HEADING.match(line):
                begin = index - 1 if index and _is_rule(lines[index - 1], "_") else index
                end = index + 1
                while end < len(lines) and not self._FINISHED.match(lines[end]):
                    follows = end + 1 < len(lines) and self._REPORT_HEADING.match(lines[end + 1])
                    if _is_rule(lines[end], "_") and follows:
                        break
                    end += 1
                spans.append((begin, end))
        return spans

    def noise(self, lines: Sequence[str]) -> list[str]:
        kinds = [""] * len(lines)
        for index, line in enumerate(lines):
            if self._PASSING.match(line):
                kinds[index] = "passing-test lines"
            elif self._START.match(line) or self._HEADER_LINE.match(line):
                kinds[index] = "lines of the sympy header"
        return kinds

    def important(self, line: str) -> bool:
        return bool(
            self._FINISHED.match(line)
            or self._FINISHED_WRAPPED.match(line)
            or self._NOT_COMMIT.match(line)
            or self._FAILED_FILE.search(line)
            or _PYTHON_FAILURE.match(line)
        )


class ShellRules:
    """What any command prints: shell errors, pip's install lines, known import-time warnings, repeated frames."""

    name = "shell"
    #: What a shell tool prints when it fails. Found in the corpus (agent commands): pip's "ERROR: ..." at column 0
    #: (pip's indented "  ERROR: pip's dependency resolver ..." is harmless and not matched), bash's "command not
    #: found", curl's "curl: (N) ...". Not in the corpus, but what a broken patch, package or build would print: git's
    #: "error:" and "fatal:", apt's "E: ", a compiler's "file:12: error:".
    _ERROR = re.compile(
        r"^(?:E: |ERROR: |(?:error|fatal): |curl: \(\d+\)|\S+:\d+(?::\d+)?: (?:fatal )?error: )|: command not found$"
    )
    #: A project name with its extras and version limits, as pip's ``Collecting`` prints it: ``foo[bar]>=1.0,<2``.
    _PIP_REQUIREMENT = r"[A-Za-z0-9](?:[\w.-]*[A-Za-z0-9])?(?:\[[^\]\s]*\])?(?:[<>=!~]=?[^\s;]*)?(?: ?@ ?\S+)?"
    #: A file or URL pip names when it fetches: ``foo-1.0-py3-none-any.whl (12 kB)``.
    _PIP_FILE = r"(?:\S+://\S+|\S+\.(?:whl(?:\.metadata)?|tar\.\w+|tgz|zip|egg))"
    #: What pip prints while it works (``pip install``, ``pip download``), from the corpus, in pip's own shape, so a
    #: script's own "Collecting all unique test sets" stays. "Successfully ..." lines are dropped too: a failure
    #: prints no such line and is kept by ``_ERROR``.
    _INSTALL = re.compile(
        rf"^\s*(?:Obtaining (?:(?:dependency information for )?\S+ from )?\S+://\S+(?: \(.*\))?"
        rf"|Collecting (?:\S+://\S+|{_PIP_REQUIREMENT})(?:;[^(]*)?(?: \(from .*\))?"
        rf"|(?:Downloading|Using cached) {_PIP_FILE}(?: \(.*\))?"
        r"|Requirement already satisfied: \S.*"
        r"|Installing collected packages: \S.*|Successfully (?:built|installed|uninstalled|downloaded) \S.*"
        r"|Attempting uninstall: \S+|Found existing installation: \S+ \S+|Uninstalling \S+-\d\S*:"
        r"|Building wheels for collected packages: \S.*|Building wheel for \S+ \(\S+\).*"
        r"|Created wheel for \S+: filename=\S.*|Stored in directory: /\S*"
        r"|Running setup\.py (?:develop|install) for \S+(?:: .*| \.\.\. .*)?"
        r"|(?:Preparing (?:editable )?metadata|Installing build dependencies|Checking if build backend supports \S+"
        r"|Getting requirements to build \S+|Building editable for \S+)(?: \(.*\))?"
        r": (?:started|finished with status 'done')"
        r"|WARNING: Running pip as the 'root' user.*|DEPRECATION: Legacy editable install.*)\s*$"
    )
    #: The four known import-time warnings, as the warnings module prints them: "path:line: Category: message".
    #: A bare "DeprecationWarning: ..." at column 0 is a traceback's exception line and is not matched.
    _KNOWN_WARNING = re.compile(
        r"^(\s*)\S+:\d+: \w*Warning: (?:Using or importing the ABCs from 'collections'"
        r"|distutils Version classes are deprecated|Deprecated call to .pkg_resources\.declare_namespace"
        r"|pkg_resources is deprecated as an API)"
    )
    #: The second line of the ``declare_namespace`` warning's message; the source echo comes after it.
    _NAMESPACE_MESSAGE = re.compile(r"^\s*Implementing implicit namespace packages \(as specified in PEP 420\)")

    def applies(self, lines: Sequence[str]) -> bool:
        return True

    def test_run(self, lines: Sequence[str]) -> tuple[int, int] | None:
        return None

    def reports(self, lines: Sequence[str]) -> list[tuple[int, int]]:
        return []

    def noise(self, lines: Sequence[str]) -> list[str]:
        kinds = ["lines of package installs" if self._INSTALL.match(line) else "" for line in lines]
        for index, line in enumerate(lines):
            match = self._KNOWN_WARNING.match(line)
            if match is not None:
                self._mark_warning(lines, index, match.group(1), kinds)
        # Repeated frames are named wherever they stand; the cleaner keeps every line of a failure report anyway, so
        # only a traceback outside any report folds (this rule applies to every output, an agent's own script included).
        for begin, end, copies, frames in repeated_frames(lines):
            kind = (
                f"lines of repeated traceback frames ({copies} {'copy' if copies == 1 else 'copies'} of a block of "
                f"{frames} {'frame' if frames == 1 else 'frames'})"
            )
            kinds[begin:end] = [kind] * (end - begin)
        return kinds

    def important(self, line: str) -> bool:
        return bool(self._ERROR.search(line))

    def _mark_warning(self, lines: Sequence[str], index: int, indent: str, kinds: list[str]) -> None:
        """The warning and the source line echoed right after it (with a two-line message, the line after that)."""
        kind = "lines of known import-time warnings"
        kinds[index] = kind
        following = index + 1
        if following < len(lines) and self._NAMESPACE_MESSAGE.match(lines[following]):
            kinds[following] = kind
            following += 1
        if (
            following < len(lines)
            and lines[following].startswith(indent + "  ")
            and not (self._KNOWN_WARNING.match(lines[following]) or _FRAME.match(lines[following]))
        ):
            kinds[following] = kind


PYTEST = PytestRules()
UNITTEST = UnittestRules()
DJANGO = DjangoRules()
SYMPY = SympyRules()
SHELL = ShellRules()
