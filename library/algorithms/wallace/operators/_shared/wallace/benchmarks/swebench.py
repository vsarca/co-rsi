# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""SWE-bench: the judge's test log, and the rule list a run's configuration names.

A run's configuration names ``LOG_RULES``::

    library.algorithms.wallace.operators._shared.wallace.benchmarks.swebench:LOG_RULES

and ``digester_core.cleaner.load_log_rules`` loads it. This docstring is the whole log format, for a reader who has
never seen one; everything was checked against 3,604 real logs of 119 tasks in 10 repositories.

THE LOG (``test_output.txt``, named by ``result.json``; never ``eval.sh``)

The judge runs one bash script in the task's container, with ``set -uxo pipefail``, and records stdout and stderr
together. ``-x`` prints every command with a ``+`` first; there is no ``-e``, so a failing step does not stop the
script. Interleaving is real: git's output can appear after the next command's ``+`` line, so a block is not safely
cut by its own opening line, but it never crosses the two markers below.

THE BLOCKS, IN ORDER

Before the Start marker (the "setup"; nothing here is the test run):
1. ``+ source /opt/miniconda3/bin/activate``, ``+ conda activate testbed``: a conda trace of 129 to 252 lines,
   ``++`` and ``+++`` lines, plus continuation lines with no ``+`` at all (``export PATH=...``,
   ``. ".../activate.d/..."``).
2. The first ``+ cd /testbed``.
3. Some Django versions: ``+ sed -i ... /etc/locale.gen``, ``+ locale-gen`` and its 3 output lines,
   ``+ export LANG=...``.
4. ``+ git config --global --add safe.directory /testbed``, ``+ cd /testbed``.
5. ``+ git status``: the working tree after the agent's patch.
6. ``+ git show``: the setup commit (message ``SWE-bench``).
7. ``+ git -c core.fileMode=false diff <base>``: the agent's patch again, plus the setup commit's own edits
   (sphinx ``tox.ini`` and ``setup.py``, astropy ``pyproject.toml``), which the agent did not make.
8. The second conda activation, then the reinstall, ``+ python -m pip install ...`` (the exact command varies by
   repository) and its output, which can be 290,000 characters of compiler lines (astropy, scikit-learn).
9. ``+ git checkout <base> <test files>`` and ``Updated N path(s) from <abbrev>``.
10. ``+ git apply -v -``: the hidden test patch comes through stdin (never printed), then ``Checking patch <file>...``,
    ``Applied patch <file> cleanly.``, sometimes ``Hunk #N succeeded at M (offset K lines).``.

Two marker lines, exactly once each, exactly as ``+ : '>>>>> Start Test Output'`` and
``+ : '>>>>> End Test Output'``. The official grader finds the test run by these two texts, wherever they stand in
a line; so does this rule.

Between them (the "test run"): the test command, then its output:
- Django: ``+ ./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1 <labels>``.
- sympy: two lines, ``+ PYTHONWARNINGS=ignore::UserWarning,ignore::SyntaxWarning`` and
  ``+ bin/test -C --verbose <files>``.
- pytest: ``+ pytest -rA <targets>``; astropy also ``+ pytest -rA -vv -o console_output_style=classic --tb=no ...``;
  seaborn ``+ pytest --no-header -rA ...``; sphinx ``+ tox --current-env -epy39 -v -- <targets>``.
After the End marker: ``+ git checkout <base> <test files>`` and ``Updated N path(s) from <abbrev>``, 3 lines in all.

THE FILE-MODE LISTING

In 23 of the 119 tasks (Django, pylint, requests, scikit-learn, sphinx, sympy), ``git show`` and ``git diff`` each
print every tracked file as three lines, ``diff --git a/x b/x``, ``old mode 100644``, ``new mode 100755``, with no
hunks: up to 6,627 files, 1.8 million characters in all (the two listings together), up to 99.1% of the log. The
cause: in the Docker images built in one batch (setup commit dated 2026-08-15) the setup commit changed every file's
mode, so ``git show`` and ``git diff`` list every file; why that batch did so cannot be checked from the logs. Before
the Start marker the listing goes with the rest of the setup. A run killed during setup has no Start marker, so
``noise`` below still names the listing (a real mode change with a hunk has an ``index`` or ``@@`` line after it and
stays); ``applies`` must not depend on the marker alone for that reason.

WHAT THE TEST RUN LOOKS LIKE (the runners; see ``runners.py``)

pytest (astropy, xarray, pylint, pytest, scikit-learn, requests, seaborn, sphinx through tox, and, by the official
parsers, flask and matplotlib, which the corpus lacks). In order, when present: ``=== test session starts ===``,
platform/rootdir/plugins lines (astropy adds its own 35-line header), ``collected N items``, one progress line per
file (``tests/x.py ..F. [ 87%]``) or, with ``-vv``, one line per test (``path::test PASSED``), then these sections:
``=== ERRORS ===`` (one block per collection or setup error), ``=== FAILURES ===`` (one report per test,
``____ test ____`` heading, ``>`` and ``E   `` lines, ``path:line: Error``, ``--- Captured stdout/stderr/log ---``),
``=== warnings summary ===``, ``=== PASSES ===`` (captured output of passing tests; in ``pytest-dev`` itself whole
inner pytest sessions), ``=== slowest N durations ===``, ``=== short test summary info ===`` (``PASSED id``,
``FAILED id - msg``, ``ERROR id``, ``SKIPPED [n] path:line: reason``, ``XFAIL id``, ``XPASS id``), then the verdict
``=== 1 failed, 2 passed in 0.12s ===``.
Pytest versions range from 3.3 to 8.3 (``in 0.08 seconds`` is the older form). Sphinx adds tox's frame around it:
``py39: commands[0]> ...``, ``py39: exit N``, ``py39: FAIL code N``, ``evaluation failed :(`` or ``py39: OK``,
``congratulations :)``.

Django (``runtests.py``, which is unittest at verbosity 2). Results go to stderr, setup to stdout, which arrives late,
so setup lines can follow the verdict. Status lines: ``test_x (mod.Cls) ... ok`` (or the two-line docstring form:
the name line, then ``Docstring ... ok``), ``... skipped '...'``, ``... expected failure``, ``... FAIL``, ``... ERROR``.
Reports: a ``=`` rule, ``FAIL: test_x (mod.Cls)`` or ``ERROR: ...`` (also ``ERROR: setUpClass (...)``), a ``-`` rule,
a traceback. Verdict: a ``-`` rule, ``Ran N tests in Xs``, a blank line, ``OK`` or ``FAILED (failures=N, errors=M)``.
Setup lines: ``Creating test database ...``, ``Applying x... OK``, ``Found N test(s).``,
``System check identified ...``.

sympy (``bin/test``). Import-time warnings; ``==== test process starts ====`` and a header (``executable:``,
``architecture:``, ``cache:``, ``ground types:``, ``random seed:``, ``hash randomization:``); one line per file
(``sympy/x.py[16] ``); per test ``test_x ok``, ``F``, ``E``, ``f`` (expected to fail), ``X``, or a skip with its
reason, the last test of a file with ``[OK]`` or ``[FAIL]`` right-aligned; reports (a ``_`` rule, then
``____ path.py:test_name ____`` centred at width 80,
then the frames, with no ``Traceback`` line, then the exception); the verdict
``==== tests finished: 4 passed, 1 failed, in 0.48 seconds ====``, or when that is too long, two lines without ``=``:
`` tests finished: ..., `` and ``in 0.86 seconds ``; ``DO *NOT* COMMIT!`` when anything failed.

WHAT IS CUT AND WHAT STAYS, AND WHY

- The whole setup goes, with one counted marker (``⟪N setup lines before the test run dropped⟫``): it is 90% of the
  characters and repeats what the digester already has (the agent's patch is shown separately and in full).
  What stays of it (``important`` below): a line that says the setup itself failed, because then the test result means
  something else. A test patch that did not apply (``error: patch failed: ...``, ``error: <file>: patch does not
  apply``, ``Hunk #N FAILED``): the hidden tests were never added. An install that failed (column-0 ``ERROR: ...``
  from pip): the tests ran against the old install. ``fatal:`` from git. Of a failed install only the column-0
  ``ERROR:`` lines stay; pip's indented cause (``    ImportError: ...``) goes with the setup, a known limit.
  What the setup does NOT keep for its own sake: the general keep-words of the cleaner (``error``, ``fail``, ...) do
  not apply outside the test run, so a line that merely holds such a word in a file name
  (``diff --git a/django/core/exceptions.py ...``) goes with the setup; indented pip lines such as
  ``  ERROR: pip's dependency resolver ...`` and compiler lines are not failures and go too.
- The test command lines right after the Start marker stay: they say what the judge ran.
- The trailer after the End marker goes (3 lines). A missing End marker (a timeout) leaves the test run open to the
  end of the file, so its last line, ``Timeout error: 1800 seconds exceeded.``, stays.
- No Start marker: nothing is known to be setup, so everything counts as test run and only the listing is removed.
- Inside the test run the runners' rules decide (``runners.py``): a failure report never changes, every line naming
  a failing test or an error stays (cleaner.py), passing lines, known setup lines, pytest's PASSES and durations
  sections go, counted, and so does the whole ``warnings summary`` section, whichever warnings it holds (the design
  lists deprecation warnings as noise; a failing test's own warning is in its report). Exact repeats of a traceback's
  frames outside any failure report also go, the first and last copy kept, with a count (``runners.repeated_frames``);
  inside a report they stay. No rule drops a ``SKIPPED`` line, but the general repeat fold of the cleaner (``_emit``:
  eight or more lines that differ only in numbers, hashes or paths keep the first and the last) can fold a long run
  of them, with a count.
  A ``+ `` line inside the test run is never treated as trace: Django's own diff output has such lines.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from library.algorithms.wallace.operators._shared.wallace.benchmarks.runners import (
    DJANGO,
    PYTEST,
    SHELL,
    SYMPY,
    UNITTEST,
)


class SwebenchRules:
    """The envelope the judge's script builds around the test run: the marker lines, the setup's real failures, the
    file-mode listing. See this module's docstring.
    """

    name = "swe-bench"
    #: As the official grader finds them: by the text, in whichever line holds it.
    _START = ">>>>> Start Test Output"
    _END = ">>>>> End Test Output"
    _DIFF_LINE = re.compile(r"^diff --git ")
    _OLD_MODE = re.compile(r"^old mode \d+\s*$")
    _NEW_MODE = re.compile(r"^new mode \d+\s*$")
    #: A line that follows a mode change when the section has content, so the three lines are not a listing.
    _CONTENT = re.compile(r"^(?:index |similarity |dissimilarity |rename |copy |--- |\+\+\+ |@@ |Binary |GIT binary)")
    #: The setup's own failures. An indented ``  ERROR: pip's ...`` or a compiler line is not one of them.
    #: ``error:``, ``fatal:`` and ``ERROR:`` repeat ``runners.ShellRules._ERROR``: harmless, and this list stays whole.
    _SETUP_FAILURE = re.compile(
        r"^(?:error: |fatal: |ERROR: |Hunk #\d+ FAILED|\d+ out of \d+ hunks? FAILED"
        r"|Timeout error: \d+ seconds exceeded)"
    )

    def applies(self, lines: Sequence[str]) -> bool:
        # Not on the markers alone: a run killed during setup has none, and its listing must still be removed.
        return any(self._START in line or self._END in line for line in lines) or bool(self._listing(lines))

    def test_run(self, lines: Sequence[str]) -> tuple[int, int] | None:
        start = next((index for index, line in enumerate(lines) if self._START in line), None)
        if start is None:
            return None
        end = next((index for index in range(start + 1, len(lines)) if self._END in lines[index]), len(lines))
        return start + 1, end

    def reports(self, lines: Sequence[str]) -> list[tuple[int, int]]:
        return []

    def noise(self, lines: Sequence[str]) -> list[str]:
        kinds = [""] * len(lines)
        for index in self._listing(lines):
            kinds[index : index + 3] = ["lines of the file-mode listing"] * 3
        return kinds

    def important(self, line: str) -> bool:
        return bool(self._SETUP_FAILURE.match(line))

    def _listing(self, lines: Sequence[str]) -> list[int]:
        """Where a ``diff --git``, ``old mode``, ``new mode`` section with no content starts."""
        found = []
        for index in range(len(lines) - 2):
            header = (
                self._DIFF_LINE.match(lines[index])
                and self._OLD_MODE.match(lines[index + 1])
                and self._NEW_MODE.match(lines[index + 2])
            )
            if header and not (index + 3 < len(lines) and self._CONTENT.match(lines[index + 3])):
                found.append(index)
        return found


SWEBENCH = SwebenchRules()

#: The rule list a run's configuration names, in the order their ``noise`` is consulted.
LOG_RULES = (SWEBENCH, PYTEST, UNITTEST, DJANGO, SYMPY, SHELL)
