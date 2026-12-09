# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The digest code builds from the model's cuts (``digester_core/assemble.py``): no model, hand-made runs."""

import re
from dataclasses import replace

import pytest

from library.algorithms.wallace.operators._shared.wallace.digester_core.assemble import (
    MIN_CUT_TEXT_CHARS,
    Cut,
    Reply,
    ReplyError,
    build_digest,
    number_record,
    parse_reply,
)
from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import (  # noqa: PLC2701
    CleanedLog,
    CleanedRun,
    Step,
    _outcome,
    render_run,
)

_NUMBER = re.compile(r"^L\d{4,}│ ", re.M)
_PASSING = [f"test_{index:02d} (app.tests.T) ... ok" for index in range(60)]
_TRACEBACK = [
    "Traceback (most recent call last):",
    '  File "app/tests.py", line 9, in test_x',
    "    self.assertEqual(f(), 2)",
    "AssertionError: 1 != 2",
]
_REPORT = [
    "=" * 70,
    "FAIL: test_x (app.tests.T)",
    "-" * 70,
    *_TRACEBACK,
    "",
    "-" * 70,
    "Ran 61 tests in 0.2s",
    "",
    "FAILED (failures=1)",
]
_TESTS = "\n".join(_PASSING + _REPORT)


def _run(*steps: Step, log: str = "", patch: str = "") -> CleanedRun:
    test_log = CleanedLog(text=log, rules=(), kept_whole=False, original_chars=len(log)) if log else None
    return CleanedRun(
        outcome=_outcome({}, "task1"),
        source="solver_trajectory",
        system_prompt="",
        steps=steps,
        test_log=test_log,
        test_log_source="full" if log else "",
        patch=patch,
        notes=(),
    )


def _tool(step_id: str, command: str, text: str, exit_code: int = 0) -> Step:
    status = "ok" if exit_code == 0 else "failed"
    return Step(
        step_id=step_id, role="tool", tool="bash", command=command, text=text, exit_code=exit_code, status=status
    )


def _user(step_id: str = "S001") -> Step:
    return Step(step_id=step_id, role="user", text="Fix f.")


def _run_with_tests() -> CleanedRun:
    return _run(
        _user(),
        Step(step_id="S002", role="assistant", reasoning="Let me run the tests.", calls=("bash",)),
        _tool("S003", "python -m unittest -v app.tests", _TESTS),
        _tool("S004", "ls", "a.py\nb.py"),
        Step(step_id="S005", role="assistant", text="The test fails."),
        log=_TESTS,
        patch="diff --git a/f.py b/f.py\n",
    )


def _output(text: str, exit_code: int = 0) -> CleanedRun:
    """A run whose one tool step prints ``text``."""
    return _run(_user(), _tool("S002", "python -m pytest", text, exit_code))


def _everything(record) -> Reply:
    return Reply(cuts=(Cut(numbers=frozenset(range(1, record.count + 1)), what="output"),))


def _log_after_cutting_everything(text: str, exit_code: int = 0) -> list[str]:
    """The lines of the one tool step's log, after a reply that asks to cut every numbered line."""
    assert len(text) >= MIN_CUT_TEXT_CHARS, "The output is long enough to be numbered"
    record = number_record(_output(text, exit_code))
    digest = build_digest(record, _everything(record))
    return digest.split(f"⟦System log · S002 · exit {exit_code}⟧\n", 1)[1].split("\n")


# -- what the model reads, and copying -----------------------------------------------------------------------------


def test_the_model_reads_the_rendered_run_with_numbers_only_on_the_lines_it_may_cut():
    assert len(_TESTS) >= MIN_CUT_TEXT_CHARS > len("a.py\nb.py"), "One long output, one short"
    run = _run_with_tests()

    record = number_record(run)

    assert _NUMBER.sub("", record.text) == render_run(run), "The numbers are the only difference"
    numbered = [line for line in record.text.split("\n") if _NUMBER.match(line)]
    assert numbered[0] == "L0001│ test_00 (app.tests.T) ... ok"
    kept = 8  # the report (its FAIL line, ruler, traceback and blank line) and the FAILED line
    assert record.count == len(numbered) == 2 * (len(_PASSING) + len(_REPORT) - kept), (
        "The long output and the judge's log, nothing else"
    )
    for line in ("FAIL: test_x (app.tests.T)", *_TRACEBACK, "FAILED (failures=1)", "a.py", "Let me run the tests."):
        assert line in record.text.split("\n"), f"{line!r} has no number, so it cannot be cut"


def test_a_reply_that_cuts_nothing_copies_every_part_of_the_run_under_its_tag():
    digest = build_digest(number_record(_run_with_tests()), Reply())

    assert digest.startswith("⟦Episode outcome⟧\n# Episode task1\n")
    for entry in (
        "⟦Task · S001⟧\nFix f.\n",
        "⟦Agent's thinking · S002⟧\nLet me run the tests.\n",
        f"⟦Agent's action · S003 · bash⟧\npython -m unittest -v app.tests\n⟦System log · S003 · exit 0⟧\n{_TESTS}\n",
        "⟦Agent's action · S004 · bash⟧\nls\n⟦System log · S004 · exit 0⟧\na.py\nb.py\n",
        "⟦Agent's reply · S005⟧\nThe test fails.\n",
        f"⟦Judge's test log · no benchmark rules; full log⟧\n{_TESTS}\n",
    ):
        assert entry in digest
    assert digest.endswith("⟦Agent's patch⟧\ndiff --git a/f.py b/f.py")
    assert "⟦cut" not in digest and "L0001" not in digest


def test_a_cut_becomes_one_mark_with_its_exact_size_and_a_failure_report_stays_whole():
    log = _log_after_cutting_everything(_TESTS)

    before = "\n".join(_PASSING + ["=" * 70])
    assert log == [
        f"⟦cut: 61 lines, {len(before):,} characters of output⟧",
        *_REPORT[1:],  # the report, then 92 characters too few to be worth a mark, then the result
    ]


def test_lines_without_a_number_cannot_be_cut_and_numbers_that_name_no_line_are_ignored():
    record = number_record(_run_with_tests())
    whole = build_digest(record, Reply())

    nowhere = Cut(numbers=frozenset({0, record.count + 1, 10**6}), what="output")
    assert build_digest(record, Reply(cuts=(nowhere,))) == whole
    short = Cut(numbers=frozenset(range(1, 10)), what="passing-test output")  # nine lines, 260 characters
    assert build_digest(record, Reply(cuts=(short,))) == whole, "A stretch under 300 characters is not worth a mark"


def test_text_with_no_clear_signal_gets_its_own_mark():
    record = number_record(_output(_TESTS))
    bar = Cut(numbers=frozenset(range(1, 21)), what="a progress bar", no_signal=True)

    digest = build_digest(record, Reply(cuts=(bar,)))

    size = len("\n".join(_PASSING[:20]))
    assert f"⟦System log · S002 · exit 0⟧\n⟦no clear signal: a progress bar, 20 lines, {size:,} characters⟧\n" in digest


def test_a_range_stays_in_the_output_where_it_starts():
    first = "\n".join(f"first output, line {number:02d} of 40" for number in range(40))
    second = "\n".join(f"second output, line {number:02d} of 40" for number in range(40))
    record = number_record(_run(_user(), _tool("S002", "cat a.txt", first), _tool("S003", "cat b.txt", second)))
    overshoot = Cut(numbers=frozenset(range(1, 46)), what="file view")  # 40 lines of S002, then 5 of S003

    digest = build_digest(record, Reply(cuts=(overshoot,)))

    assert f"⟦System log · S003 · exit 0⟧\n{second}" in digest, "Nothing of the next output is cut"


def test_the_last_empty_line_of_an_output_has_no_number():
    record = number_record(_output("\n".join(_PASSING) + "\n"))

    assert record.count == len(_PASSING)


# -- what code keeps whatever the model asks ---------------------------------------------------------------------


def test_pytest_failure_reports_sections_and_results_stay():
    passing = [f"tests/test_dates.py::test_{number:02d} PASSED{' ' * 30}[{number * 2:3d}%]" for number in range(41)]
    report = [
        "=================================== FAILURES ===================================",
        "_________________________________ test_format __________________________________",
        "",
        "    def test_format():",
        '>       assert fmt(date(2020, 1, 2)) == "2020-01-02"',
        "E       AssertionError: assert '2020-1-2' == '2020-01-02'",
        "E         - 2020-01-02",
        "E         + 2020-1-2",
        "",
        "tests/test_dates.py:12: AssertionError",
        "=========================== short test summary info ============================",
        "FAILED tests/test_dates.py::test_format - AssertionError: assert '2020-1-2' == '2020-01-02'",
        "========================= 1 failed, 41 passed in 0.12s =========================",
    ]
    header = "platform linux -- Python 3.11.4, pytest-8.0.0"
    log = _log_after_cutting_everything("\n".join([header, *passing, *report]), 1)

    assert log[0].startswith("⟦cut: 42 lines") and log[1:] == report


def test_pytest_error_and_failed_lines_of_a_short_summary_stay():
    results = [
        "ERROR tests/test_db.py::test_read - RuntimeError: cannot connect to db",
        "FAILED tests/test_db.py::test_count - assert 1 == 2",
        "==================== 1 failed, 40 passed, 1 error in 0.31s =====================",
    ]
    passing = [f"PASSED tests/test_db.py::test_{number:02d}" for number in range(40)]

    log = _log_after_cutting_everything("\n".join(passing + results), 1)

    assert log[0].startswith("⟦cut: 40 lines") and log[1:] == results


def test_pytest_verbose_lines_of_failing_tests_stay_without_a_summary():
    passing = [f"tests/test_dates.py::test_{number:02d} PASSED{' ' * 30}[{number * 2:3d}%]" for number in range(40)]
    failing = [f"tests/test_dates.py::test_format FAILED{' ' * 30}[ 41%]", "tests/test_db.py::test_read ERROR [ 42%]"]

    log = _log_after_cutting_everything("\n".join(passing[:20] + failing + passing[20:]), 1)

    assert log[1:-1] == failing, "A run killed before its summary names its failures only in these lines"
    assert log[0].startswith("⟦cut: 20 lines") and log[-1].startswith("⟦cut: 20 lines")


def test_a_unittest_assertion_diff_stays_whole_blank_lines_and_all():
    report = [
        "=" * 70,
        "FAIL: test_writer (migrations.tests.WriterTests)",
        "-" * 70,
        "Traceback (most recent call last):",
        '  File "/testbed/tests/migrations/test_writer.py", line 40, in test_writer',
        "    self.assertEqual(output, expected)",
        "AssertionError: 'from django.db import migr[312 chars]))' != 'from django.db import migr[324 chars]))'",
        "  from django.db import migrations, models",
        "  ",
        "- migrations.AddField('order', 'note', models.TextField()),",
        "+ migrations.AddField('order', 'note', models.TextField(blank=True)),",
        "?                                                        ++++++++++",
        "",
    ]

    log = _log_after_cutting_everything("\n".join(_PASSING + report + ["-" * 70, "Ran 61 tests in 0.2s"]), 1)

    assert log[1:-2] == report[1:], "From the FAIL line through the diff, before the ruler and the count of tests"


def test_logged_tracebacks_keep_their_error_and_do_not_take_the_real_failures_place():
    frames = [
        line
        for depth in range(6)
        for line in (
            f'  File "/app/layer{depth}.py", line {depth + 10}, in call_{depth}',
            f"    return call_{depth + 1}(value)",
        )
    ]
    logged = ["WARNING:root:retrying the call", "Traceback (most recent call last):", *frames, "ConnectionError: down"]
    listing = [f"test_{number:03d} (app.tests.T) ... ok" for number in range(100)]

    log = _log_after_cutting_everything("\n".join(logged * 7 + listing + _REPORT), 1)

    assert log.count("Traceback (most recent call last):") == 8 and log.count("ConnectionError: down") == 7
    assert log.count(frames[0]) == 5, "Five logged tracebacks stay whole; of the others, the frames may go"
    assert "\n".join(_REPORT[1:7]) in "\n".join(log), "The real failure's report stays whole"
    assert "test_050 (app.tests.T) ... ok" not in log, "A listing after a logged traceback can be cut"


def test_after_five_indented_tracebacks_each_error_line_still_stays():
    report = [
        "Exception raised:",
        "    Traceback (most recent call last):",
        '      File "/usr/lib/python3.11/doctest.py", line 1350, in __run',
        '        exec(compile(example.source, filename, "single", compileflags, True), test.globs)',
        '      File "<doctest app.maths.f[0]>", line 1, in <module>',
        "        f(-1)",
        "    ValueError: f needs a positive number",
        "*" * 70,
    ]

    log = _log_after_cutting_everything("\n".join(report * 8), 1)

    assert log.count("    ValueError: f needs a positive number") == 8


def test_an_exception_groups_errors_stay():
    group = [
        "  + Exception Group Traceback (most recent call last):",
        '  |   File "/app/run.py", line 9, in main',
        "  |     async with asyncio.TaskGroup() as group:",
        "  | ExceptionGroup: unhandled errors in a TaskGroup (2 sub-exceptions)",
        "  +-+---------------- 1 ----------------",
        "    | Traceback (most recent call last):",
        '    |   File "/app/run.py", line 4, in fetch',
        "    | ValueError: bad payload from a.example",
        "    +------------------------------------",
    ]

    log = _log_after_cutting_everything("\n".join(_PASSING + group), 1)

    for line in (group[3], group[7]):
        assert line in log


def test_a_line_naming_a_test_the_judge_found_failing_stays():
    named = "test_only_referenced_fields_selected (delete.tests.DeletionTests) ... FAIL"
    run = _output("\n".join(_PASSING[:30] + [named] + _PASSING[30:]))
    failing = ("test_only_referenced_fields_selected (delete.tests.DeletionTests)",)
    outcome = replace(run.outcome, failed_fail_to_pass=failing)
    record = number_record(replace(run, outcome=outcome))

    assert named in build_digest(record, _everything(record)).split("\n")


# -- repeats -------------------------------------------------------------------------------------------------------


def test_identical_tool_steps_in_a_row_are_written_once_with_their_range_and_count():
    steps = [Step(step_id="S001", role="user", text="Upload report.csv.")]
    for number in range(2, 22, 2):
        steps += [
            Step(step_id=f"S{number:03d}", role="assistant", calls=("bash",)),
            _tool(f"S{number + 1:03d}", "./upload.sh report.csv", "Errorcode 204: No Content", exit_code=1),
        ]
    steps.append(_tool("S022", "./upload.sh report.csv", "Errorcode 500", exit_code=1))

    digest = build_digest(number_record(_run(*steps)), Reply(actions={"S003": "ran the upload"}))

    assert "⟦Agent's action · S003–S021 · bash: ran the upload · ×10⟧\n./upload.sh report.csv\n" in digest
    assert "⟦System log · S003–S021 · exit 1 · ×10⟧\nErrorcode 204: No Content\n" in digest
    assert digest.endswith(
        "⟦Agent's action · S022 · bash⟧\n./upload.sh report.csv\n⟦System log · S022 · exit 1⟧\nErrorcode 500"
    ), "A step that differs is not folded"


_VIEW = "\n".join(f"{number}: line {number} of the file" for number in range(100))


def test_a_long_output_the_run_showed_whole_before_is_named_not_copied_again():
    run = _run(
        _user(),
        _tool("S002", "cat f.py", _VIEW),
        Step(step_id="S003", role="assistant", text="Again."),
        _tool("S004", "cat f.py", _VIEW),
    )

    digest = build_digest(number_record(run), Reply())

    assert "⟦System log · S004 · exit 0⟧\n⟦same text as S002⟧" in digest
    assert digest.count("99: line 99 of the file") == 1


def test_a_repeated_output_keeps_every_line_the_model_kept_in_any_copy():
    first_copy = Cut(numbers=frozenset(range(1, 101)), what="file view the agent did not use")
    calls = Step(step_id="S003", role="assistant", calls=("bash",))
    apart = _run(
        _user(),
        _tool("S002", "cat f.py", _VIEW),
        Step(step_id="S003", role="assistant", text="Again."),
        _tool("S004", "cat f.py", _VIEW),
    )
    in_a_row = _run(_user(), _tool("S002", "cat f.py", _VIEW), calls, _tool("S004", "cat f.py", _VIEW))

    for run in (apart, in_a_row):
        digest = build_digest(number_record(run), Reply(cuts=(first_copy,)))
        assert digest.count("42: line 42 of the file") == 1, "The second copy was not cut, so its lines stay"
        assert "⟦same text as" not in digest


# -- the reply -----------------------------------------------------------------------------------------------------


def test_the_reply_is_read_leniently_but_only_as_the_json_object_the_prompt_asks_for():
    reply = parse_reply(
        "Here it is, {with braces}:\n```json\n"
        '{"cuts": [{"lines": "L0003–L0005", "what": "⟦pip⟧ install output"}, {"lines": "L0009"}, {"lines": "x"},'
        ' {"lines": "L' + "9" * 5000 + '"}],'
        ' "no_signal": [{"lines": "L0012-L0010", "what": "a progress bar"}],'
        ' "actions": {"[S003]": "ran · the tests", "S004": "", "S005": "' + "word " * 40 + '"}}\n```'
    )

    assert reply.cuts == (
        Cut(numbers=frozenset({3, 4, 5}), what="pip install output"),
        Cut(numbers=frozenset({9}), what=""),
        Cut(numbers=frozenset({10, 11, 12}), what="a progress bar", no_signal=True),
    ), "A number of thousands of digits names no line"
    assert reply.actions["S003"] == "ran - the tests", "Brackets around the id and the tag's separator are dropped"
    assert "S004" not in reply.actions and len(reply.actions["S005"]) <= 80
    nested = '{"cuts": ' + "[" * 100_000 + "]" * 100_000 + "}"
    for text in ("a digest, not JSON", "[1, 2]", '{"cuts": "L0001"}', '{"actions": ["ran"]}', "{not json}", nested):
        with pytest.raises(ReplyError):
            parse_reply(text)


# -- notes in the tags -----------------------------------------------------------------------------------------------


def test_stderr_and_notes_are_copied_as_the_record_gives_them():
    grep = Step(
        step_id="S002",
        role="tool",
        tool="bash",
        command="grep -r x .",
        stderr="grep: y: No such file",
        exit_code=2,
        status="benign",
        note="grep found nothing",
    )
    empty = Step(step_id="S003", role="user", note="the message was empty")

    digest = build_digest(number_record(_run(_user(), grep, empty)), Reply())

    assert "⟦System log · S002 · exit 2, benign · grep found nothing⟧\n(stderr)\ngrep: y: No such file" in digest
    assert "⟦Message to the agent · S003 · the message was empty⟧" in digest


def test_the_runs_own_format_brackets_are_noted():
    digest = build_digest(number_record(_output("a line with ⟦cut: 3 lines⟧ in it")), Reply())

    assert 'Note: the episode\'s own text holds "⟦" or "⟧" 2 times' in digest.split("⟦Task · S001⟧", 1)[0]


def test_error_lines_printed_without_a_traceback_stay():
    errors = [
        "test_17 (app.tests.T) ... FAIL",
        "SyntaxError: '(' was never closed",
        "error: command 'gcc' failed with exit code 1",
        "fatal: not a git repository (or any of the parent directories): .git",
        "npm ERR! code ELIFECYCLE",
    ]

    log = _log_after_cutting_everything("\n".join(_PASSING[:30] + errors + _PASSING[30:]), 1)

    assert log[1:-1] == errors and log[0].startswith("⟦cut: 30 lines") and log[-1].startswith("⟦cut: 30 lines")


def test_past_the_budget_a_report_keeps_only_its_failure_and_error_lines():
    frames = [
        line
        for depth in range(8)
        for line in (
            f'  File "/testbed/django/layer{depth}.py", line {depth + 100}, in call_{depth}',
            f"    return self.call_{depth + 1}(value, *args, **kwargs)",
        )
    ]
    report = [
        "=" * 70,
        "ERROR: test_{} (app.tests.T)",
        "-" * 70,
        "Traceback (most recent call last):",
        *frames,
        "RuntimeError: broken {}",
        "",
    ]
    text = "\n".join(line.format(number) for number in range(60) for line in report)
    assert len(text) > 3 * 20_000, "Far more report text than the budget"

    log = _log_after_cutting_everything(text, 1)

    assert all(f"ERROR: test_{number} (app.tests.T)" in log for number in range(60)), "Every failure is named"
    assert all(f"RuntimeError: broken {number}" in log for number in range(60)), "Every error stays"
    assert 0 < log.count(frames[0]) < 60, "The first reports stay whole; later ones lose their frames"
    kept_whole = log.count(frames[0])
    assert len("\n".join(log)) < 0.6 * len(text), (
        f"The budget, {kept_whole} whole reports, every failure and error line, and short rulers"
    )


def test_a_reply_cannot_name_more_line_numbers_than_any_record_has():
    ranges = ", ".join(f'{{"lines": "L{start}-L{start + 199_999}"}}' for start in range(1, 40_000_001, 200_000))

    reply = parse_reply('{"cuts": [' + ranges + "]}")

    assert sum(len(cut.numbers) for cut in reply.cuts) <= 500_000
