# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Change 4: focus tasks and the entire triage table.

Written as specs before the build (upgrade_proposal_slopfree.md, 1.1 and 2.1);
they pass now. No particular group size or order is fixed here.
"""

import asyncio
import random

import pytest

from tests.unit_tests.library.algorithms.wallace._wallace_upgrade_helpers import (
    CountingRunner,
    assignment_for,
    make_tree,
    produce_candidate,
)


def focus_ids(assignment):
    focus = getattr(assignment, "focus_task_ids", None)
    assert focus is not None, "Change 4: each WRS draw must carry its reserved focus_task_ids"
    return set(focus)


def test_focus_tasks_are_exactly_the_tasks_at_zero_one_or_two_of_four():
    tree = make_tree({"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4})
    rng = random.Random(0)
    groups = [focus_ids(tree.draw_node(rng, draw=number)) for number in range(1, 21)]
    assert groups and all(groups), "Every issued draw needs at least one focus task"
    assert set.union(*groups) == {"zero", "one", "two"}, "Only counts 0/4, 1/4 and 2/4 are focus tasks"


def test_two_open_draws_from_one_node_each_get_focus_tasks():
    tree = make_tree({f"task{i}": 0 for i in range(12)})
    rng = random.Random(0)
    first, second = (focus_ids(tree.draw_node(rng, draw=number)) for number in (1, 2))
    assert first and second


@pytest.mark.parametrize(
    ("parent_passes", "pattern", "expected_episodes", "expected_passes"),
    [
        pytest.param(0, (False, False, False, False), 1, 0, id="zero-consistent-inherit"),
        pytest.param(0, (True, False, True, False), 4, 2, id="zero-unexpected-pass-top-up"),
        pytest.param(1, (False, False, False, False), 1, 1, id="one-first-fails-inherit"),
        pytest.param(1, (True, False, False, False), 2, 1, id="one-mixed-inherit"),
        pytest.param(1, (True, True, False, True), 4, 3, id="one-two-of-two-top-up"),
        pytest.param(2, (False, False, True, True), 4, 2, id="two-zero-of-two-top-up"),
        pytest.param(2, (False, True, False, False), 2, 2, id="two-mixed-inherit"),
        pytest.param(2, (True, True, True, False), 4, 3, id="two-two-of-two-top-up"),
        pytest.param(3, (False, False, True, False), 4, 1, id="three-zero-of-two-top-up"),
        pytest.param(3, (False, True, False, False), 2, 3, id="three-mixed-inherit"),
        pytest.param(3, (True, False, False, False), 1, 3, id="three-first-passes-inherit"),
        pytest.param(4, (True, False, False, False), 1, 4, id="four-consistent-inherit"),
        pytest.param(4, (False, True, False, True), 4, 2, id="four-unexpected-failure-top-up"),
    ],
)
def test_nonfocus_triage_table(parent_passes, pattern, expected_episodes, expected_passes, tmp_path):
    tree = make_tree({"focus": 0, "triage": parent_passes})
    before = tree.seed.commit
    runner = CountingRunner(patterns={"focus": (True,) * 4, "triage": pattern})
    candidate, ledger = asyncio.run(produce_candidate(tree, assignment_for(tree, focus=("focus",)), runner, tmp_path))
    requests = [request for request in runner.requests if request.task_id == "triage"]
    assert len(requests) == expected_episodes, "Triage should buy only the runs required by the proposal's table"
    assert [request.run_index for request in requests] == list(range(1, expected_episodes + 1)), (
        "Top up to four total runs; do not discard and restart the screening runs"
    )
    counted = candidate.counts["triage"]
    assert (counted.episodes, counted.passes) == (4, expected_passes), (
        "Retain the parent's count unless triage escalates"
    )
    assert ledger.episode_count == 4 + expected_episodes, "Copied counts must not manufacture billed episodes"
    assert tree.seed.commit == before, "Triage never updates its parent's frozen record"


def test_a_focus_task_always_gets_four_fresh_runs_even_if_its_first_run_matches(tmp_path):
    tree = make_tree({"focus": 0, "triage": 4})
    runner = CountingRunner(patterns={"focus": (False, True, True, True), "triage": (True,) * 4})
    candidate, _ = asyncio.run(produce_candidate(tree, assignment_for(tree, focus=("focus",)), runner, tmp_path))
    assert sum(request.task_id == "focus" for request in runner.requests) == 4
    assert candidate.counts["focus"].passes == 3, "Focus results are measured, never inherited"


def test_consistent_triage_keeps_real_screening_outcomes_in_the_ledger(tmp_path):
    tree = make_tree({"focus": 0, "triage": 3})
    runner = CountingRunner(patterns={"focus": (True,) * 4, "triage": (False, True, False, False)})
    candidate, ledger = asyncio.run(produce_candidate(tree, assignment_for(tree, focus=("focus",)), runner, tmp_path))
    measured = ledger.snapshot(candidate.harness_refs_path)["triage"]
    assert (measured.episodes, measured.passes) == (2, 1), "The ledger retains real check runs, not imputed successes"
    assert (candidate.counts["triage"].episodes, candidate.counts["triage"].passes) == (4, 3)
