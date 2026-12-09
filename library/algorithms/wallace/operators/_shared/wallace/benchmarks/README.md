# The log cleaner and its rules

For anyone who has never opened these files. Paths are relative to `openjiuwen/rsi/harness_rsi/wallace_harness/`.

Three words used throughout:

- **Run:** one attempt by the agent at one task.
- **Judge:** the benchmark's script that tests the agent's patch when the run ends. The **test log** is what it prints.
- **Digester:** a model call that reads one failed run and picks the parts the proposer should see.

## The short version

A run leaves a very large record: the agent's thinking, its commands, what they printed, and the test log. The **cleaner** deletes the junk from that record before the digester reads it. The cleaner is plain Python. It calls no model, summarizes nothing and rewords nothing. It deletes lines and leaves a counted marker in their place, for example `⟪316 setup lines before the test run dropped⟫`.

The cleaner has two parts:

| Part | File | What it is | Changed? |
|---|---|---|---|
| The engine | `digester_core/cleaner.py` | The code that deletes lines. It is the same for every benchmark and knows no benchmark. | No |
| The rules | `benchmarks/swebench.py`, `benchmarks/runners.py` | What one benchmark's logs look like. | New |

**A rule is a small Python class that knows one kind of log.** It is not a setting or a number. The `django` rule, for example, knows that `Creating test database for alias 'default'...` is junk. The engine knows nothing about Django, so it asks the rules.

**There is one setting: `log_rules` in the run's YAML file.** It names the rules that run uses. For SWE-bench you name the SWE-bench rules. For anything else you name nothing, and the engine does its general cleaning alone.

## What changed

The engine could always accept rules, but no rules existed and no run passed any. Every log got general cleaning only, which removes almost nothing from a SWE-bench log.

| What | Before | Now |
|---|---|---|
| `digester_core/cleaner.py` | Could accept rules, got none | The same file, not edited |
| `benchmarks/swebench.py` | Did not exist | The rules for SWE-bench's judge. Its opening comment describes the whole log format. |
| `benchmarks/runners.py` | Did not exist | The rules for the test programs SWE-bench's projects use (pytest, unittest, Django, sympy), and `shell` for any command |
| `log_rules` under `agent_proposer:` in the YAML | Did not exist | The setting that names the rules |
| `proposer_core/config.py`, `digester_core/digesters.py`, `scripts/rsi/wallace/run_wallace.py` | | Small edits that carry the setting from the YAML to the engine and print the choice when the run starts |
| `tests/unit_tests/rsi/test_swebench_rules.py` | Did not exist | 59 tests |

## How to use it

### For SWE-bench

Add this under `agent_proposer:` in the run's YAML file:

```yaml
agent_proposer:
  log_rules: [library.algorithms.wallace.operators._shared.wallace.benchmarks.swebench:LOG_RULES]
```

When the run starts, its output must contain this line:

```
digester cleaner: log rules [swe-bench, pytest, unittest, django, sympy, shell]
```

If it says `NO log rules` instead, the setting is missing or in the wrong place, and the run carries on with general cleaning. On SWE-bench tasks (any task with a `swebench` block) the run stops at start instead. A misspelled name stops the run at start with an error.

### For general output, or a benchmark with no rules yet

Leave `log_rules` out, or write `log_rules: []`. The run prints:

```
digester cleaner: NO log rules, general-only cleaning
```

General cleaning removes colour codes and shortens repeated lines (step 4 below). It cannot tell where the tests start, so it removes no setup and no passing tests.

### Using only some of the rules

`log_rules` takes any list of names. Each name is `<python module>:<variable>`, and the variable holds one rule or a list of rules. For a benchmark that runs pytest with nothing special around it:

```yaml
agent_proposer:
  log_rules:
    - library.algorithms.wallace.operators._shared.wallace.benchmarks.runners:PYTEST
    - library.algorithms.wallace.operators._shared.wallace.benchmarks.runners:SHELL
```

`runners.py` holds `PYTEST`, `UNITTEST`, `DJANGO`, `SYMPY` and `SHELL`. `swebench.py` holds `SWEBENCH` and the full list `LOG_RULES`.

The YAML has nothing else to tune, and no numbers to set. To change what gets deleted, see [Changing what gets deleted](#changing-what-gets-deleted).

## What a rule does

Each rule is a class with a `name` and five methods. Each method answers one question about a log:

| Method | The question | What the engine does with the answer | Example |
|---|---|---|---|
| `applies` | Is this log yours? | A rule that says no is ignored for this log. | `pytest` says yes when it sees `=== test session starts ===`. |
| `test_run` | Where do the tests start and end? | Deletes what is before and after them. | `swe-bench` finds `>>>>> Start Test Output` and `>>>>> End Test Output`. |
| `reports` | Where are the failure reports? | Never changes those lines. | `unittest` finds the block that starts at `FAIL: test_x`. |
| `noise` | Which lines are junk, and what are they? | Deletes them and counts them under that name. | `unittest` calls `test_x (app.tests.T) ... ok` "passing-test lines". |
| `important` | Does this line report a failure or a verdict? | Keeps it wherever it stands. | `swe-bench` picks out `error: patch failed: ...`, which means the tests were never added. |

A log uses only the rules that said yes. A Django log uses `swe-bench`, `unittest`, `django` and `shell`, while `pytest` and `sympy` say no. The test log's heading in the cleaned text lists the rules used.

### One real log, line by line

| A line in the log (test names replaced) | Who decides | What happens |
|---|---|---|
| `+ git status` | `swe-bench`: it comes before the Start line | Deleted as setup |
| `+ python -m pip install -e .` | `swe-bench`: same | Deleted as setup |
| `+ : '>>>>> Start Test Output'` | `swe-bench`: the tests begin after this line | Deleted as setup |
| `+ ./tests/runtests.py --verbosity 2 ...` | No rule deletes it | Kept |
| `Creating test database for alias 'default'...` | `django` | Deleted and counted |
| `test_a (app.tests.T) ... ok` | `unittest` | Deleted and counted |
| `test_b (app.tests.T) ... ERROR` | The engine sees the word "error" | Kept |
| The block from `ERROR: test_b` through its traceback | `unittest`: a failure report | Never changed |
| `Ran 30 tests in 0.117s` and `FAILED (errors=2, expected failures=1)` | `unittest`: the verdict | Kept |
| `+ : '>>>>> End Test Output'` and the 3 lines after it | `swe-bench`: the tests are over | Deleted and counted |

## What happens to a test log, in order

| Step | What it does | Needs a rule? |
|---|---|---|
| 1 | Removes colour codes. | No |
| 2 | Deletes what is before and after the tests. | Yes |
| 3 | Deletes the lines rules call junk. | Yes |
| 4 | Shortens repeats. Three or more identical lines in a row keep the first and a count. Eight or more lines that differ only in numbers, hashes or paths keep the first, the last and a count. A very long line that repeats one short piece, such as a progress bar, keeps that piece once. | No |

The code has one more step, which deletes lines that a passed run's log also has. It works only when the caller supplies those logs, and the digester does not.

**Never deleted, whatever a rule says:**

- Inside the tests: a line with a trouble word (error, fail, exception, traceback, assert, panic, fatal, denied, not found, cannot, no such, invalid, refused, timeout).
- Inside the tests: a line naming a test the judge reported as failing.
- Anywhere: a line a rule calls `important`, and a line that shows where a recorder cut text.
- A failure report.
- Inside the tests: the lines around a failing-test line or an `important` line, up to a blank line or a junk line.

After cleaning, the engine checks that all of these survived. If one did not, it keeps the whole log instead. Across 3,001 real SWE-bench logs that never happened.

With no rules, the whole log counts as "inside the tests".

## What each SWE-bench rule deletes and keeps

| Rule | Deletes | Always keeps |
|---|---|---|
| `swe-bench` | Everything before `>>>>> Start Test Output` (conda setup, git output, pip install, applying the test patch) and everything after `>>>>> End Test Output`. If the run died before the Start line, only git's listing of every file. | Lines saying the setup failed: `error: ...`, `fatal: ...`, `ERROR: ...` at the start of a line, `Hunk #N FAILED`, `N out of M hunks FAILED`, `Timeout error: N seconds exceeded`. |
| `pytest` | `PASSED` lines, the header, and the sections `PASSES`, `warnings summary` and `slowest durations`. | The `FAILURES` and `ERRORS` sections unchanged, `E ...` lines, `FAILED x`, `ERROR x`, the closing verdict. |
| `unittest` (Django uses it too) | `... ok` lines. | Failure reports unchanged, `Ran N tests`, `OK`, `FAILED (...)`. |
| `django` | Test-database setup lines. | Nothing extra. |
| `sympy` | `test_x ok` and expected-to-fail lines, and the header. | Failure reports unchanged, `tests finished: ...`, `[FAIL]`, `DO *NOT* COMMIT!`. |
| `shell` | pip's install lines, four known import-time warnings, and exact repeats of traceback frames outside a failure report. | Error lines such as `ERROR: ...`, `error: ...`, `fatal: ...`, `command not found`. |

## What the cleaner does to each part of a run

| Part of the run | What happens |
|---|---|
| The agent's thinking, written messages and commands | Kept word for word |
| The system prompt and the patch | Kept word for word |
| The task statement | Only the text every task shares is cut |
| Output of a command that only looks at files (`cat`, `sed`, `grep`, `ls`, `git diff`, ...) | Kept; only colour codes go |
| Output of a command that runs something (tests, scripts) | Cleaned like a test log, except that nothing counts as setup |
| The judge's test log | Fully cleaned |

After the cleaner, the digester also swaps copies of the harness's own prompt sections and skills for short marks.

So a cleaned run can still be large. The rules only shrink test logs and command output.

## The numbers

All sizes are in characters. Across 3,001 real SWE-bench test logs, the mean size was 217,997 raw, 214,192 with general cleaning, and 8,858 with the rules.

### A run where the test log was the problem: django-11848, attempt r003

```
 1,727,476  raw test log
-1,717,460  37,100 setup lines (1,704,371 of those characters are git listing every file, twice)
    -2,641  39 passing-test lines
      -147  4 lines after the tests
      -136  3 Django test-database lines
      +259  7 count markers
 ---------
     7,351  cleaned test log (131 lines kept word for word, plus the 7 markers)
```

General cleaning alone leaves this log at 1,727,476. The whole run is 2,008,014 with general cleaning and 285,810 with the rules.

### A run where the agent's thinking was the problem: django-12273, attempt r001

The whole cleaned run:

```
    747  header: task name, outcome, test counts, failed commands
  1,435  the agent's system prompt
568,626  the agent's steps, broken down below
  6,178  the test log: 6,105 cleaned, plus 73 for its heading
    849  the agent's patch
-------
577,835  the whole cleaned run
```

The agent's steps:

```
450,058  thinking
 82,594  what its commands printed
 26,802  the commands
  1,313  the task statement
  7,859  step labels and spacing
-------
568,626  the agent's steps
```

The test log:

```
 24,740  raw test log
-13,312  316 setup lines
 -2,940  56 Django test-database lines
 -2,503  27 passing-test lines
   -157  4 lines after the tests
   +277  7 count markers
-------
  6,105  cleaned test log
```

With general cleaning this run is 605,675, so the rules saved 27,840: 18,635 from the test log plus 9,221 from command output, minus 16 for a longer heading. The rest is the agent's own text, mostly thinking. The agent used all 100 model calls allowed, and its last 35 were word-for-word copies of three earlier thinking blocks, which is 219,055 of the 450,058 characters.

The digester's copy differs slightly. It cuts the text every task shares (43 here) and adds a line number to each line it may cut (9,303 here), so it reads 577,835 - 43 + 9,303 = 587,095.

## Changing what gets deleted

| To do this | Change this |
|---|---|
| Turn the rules on or off for a run | `log_rules` in the YAML |
| Keep pytest's warnings section | Remove `warnings summary` from `_NOISE_SECTION` in `PytestRules` |
| Keep passing-test lines | The `noise` method of `PytestRules`, `UnittestRules` or `SympyRules` |
| Keep Django's database lines | Remove `DJANGO` from `LOG_RULES` in `swebench.py` |
| Keep the setup before the tests | Make `SwebenchRules.test_run` return `None` |
| Delete another kind of line | Add it to that rule's `noise` |
| Never delete another kind of line | Add it to that rule's `important` |

Changes in the rule files affect only runs that name those rules. Run the tests afterwards, and update any test that pinned the old behaviour.

Three things are fixed in `digester_core/cleaner.py` and apply to every benchmark: the repeat limits of 3 and 8 lines (`_emit`), the most lines kept around an important line, 60 above and 20 below (`_paragraphs`), and the trouble words (`_KEEP_LINE`). The engine is shared, so prefer changing a rule.

## Adding the next benchmark

1. Create `benchmarks/<name>.py` with a `LOG_RULES` list. Reuse the rules in `runners.py` where the benchmark uses the same test programs, and add one class for what its judge prints around them.
2. Set `log_rules` to `library.algorithms.wallace.operators._shared.wallace.benchmarks.<name>:LOG_RULES` in that benchmark's YAML.
3. Nothing else changes: not the engine, not the wiring.

A minimal module, for a judge that prints its own two marker lines:

```python
from collections.abc import Sequence

from library.algorithms.wallace.operators._shared.wallace.benchmarks.runners import PYTEST, SHELL


class MyBenchRules:
    """What MyBench's judge prints around the tests."""

    name = "mybench"
    _START = "=== tests begin ==="
    _END = "=== tests end ==="

    def applies(self, lines: Sequence[str]) -> bool:
        return any(self._START in line for line in lines)

    def test_run(self, lines: Sequence[str]) -> tuple[int, int] | None:
        start = next((i for i, line in enumerate(lines) if self._START in line), None)
        if start is None:
            return None
        end = next((i for i in range(start + 1, len(lines)) if self._END in lines[i]), len(lines))
        return start + 1, end

    def reports(self, lines: Sequence[str]) -> list[tuple[int, int]]:
        return []

    def noise(self, lines: Sequence[str]) -> list[str]:
        return ["lines of the download progress" if line.startswith("Downloading ") else "" for line in lines]

    def important(self, line: str) -> bool:
        return line.startswith("setup failed:")


LOG_RULES = (MyBenchRules(), PYTEST, SHELL)
```

The engine keeps the protected lines listed above whatever `noise` says. Write `test_run` with care: outside the span it returns, trouble words no longer protect a line, and a line stays only if `important` picks it out.

## Checking it

Run the rule tests from the agent-core folder (59 tests):

```bash
python -m pytest -q -o addopts="" -p no:cacheprovider tests/unit_tests/rsi/test_swebench_rules.py
```

To see what the cleaner does to one run, fill in the two paths and run this from the agent-core folder. A task folder is the one that holds `result.json`, such as `.../episodes/seed/<task>/r001/cases/c001_<id>/`.

```python
from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import clean_run, load_log_rules, render_run

CASE = "<the task folder>"
OUT = "<a file to write the cleaned text to>"
rules = load_log_rules(["library.algorithms.wallace.operators._shared.wallace.benchmarks.swebench:LOG_RULES"])
with_rules = render_run(clean_run(CASE, rules=rules))
print("general cleaning:", len(render_run(clean_run(CASE))))
print("with the rules:  ", len(with_rules))
with open(OUT, "w", encoding="utf-8") as out:
    out.write(with_rules)
```

## Known limits

- Forgetting `log_rules` stops a run only when its tasks carry a `swebench` block. For any other benchmark, only the line printed at the start shows it.
- The agent's thinking is never reduced, even when it repeats itself word for word.
- Failure reports are never shortened, so a log with very long reports stays large. Of the 3,001 logs, 108 are still over 50,000 characters after cleaning, and the largest is 368,240.
- When an install fails, only pip's `ERROR:` lines at the start of a line survive. pip's indented explanation is deleted with the setup.
