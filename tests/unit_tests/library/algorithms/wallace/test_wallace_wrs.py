# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""WRS of the Wallace engine: the priority formula and the sequential parent draw.

Section 3 of upgrade_proposal_slopfree.md.  Defaults: λ = 0, T = [0.2, 0, 1.0],
q = 1, p_c = 2, ρ = 2, p_d = 1, f₀ = 8, p_f = 4.
"""

import math
import random

import pytest

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit, TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import TaskIndex, stored_pass_mask
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import HarnessTree, _Node
from library.algorithms.wallace.operators._shared.wallace.ingredient.wrs import NodeStanding, WrsConfig, priorities

TASKS = ("t0", "t1", "t2", "t3")
WRS = WrsConfig()


def _standing(node_id, **overrides):
    values = dict(
        node_id=node_id,
        pass_rate=0.5,
        unique=0.0,
        climbed=False,
        live_children=0,
        in_progress=0,
        derived_depth=1,
        failed_draws=0,
    )
    values.update(overrides)
    return NodeStanding(**values)


def _tree(seed_passes, *, wrs=WRS):
    tree = HarnessTree(TaskIndex(TASKS), BranchingConfig(wrs=wrs))
    mask, commit = _frozen(tree, "seed", "blank-root", seed_passes)
    tree.plant_seed("/h/seed", mask, commit=commit)
    return tree


def _frozen(tree, node_id, parent_id, passes):
    """A pass set and commit from per-task passes out of 4 runs."""
    runs = {task: TaskEpisodes(task, 4, count) for task, count in passes.items()}
    mask = stored_pass_mask(runs, tree.index, tree.config.gap_rule)
    commit = Commit.freeze(
        node_id=node_id,
        parent_id=parent_id,
        harness_refs_path=f"/h/{node_id}",
        pass_task_ids=tree.index.task_ids_of(mask),
        counts=runs,
    )
    return mask, commit


def _add(tree, node_id, *, derived, parent, passes, dead=False):
    """Commit a node made from ``derived`` under ``parent``."""
    mask, commit = _frozen(tree, node_id, parent, passes)
    node = _Node(node_id, f"/h/{node_id}", mask, derived_from_id=derived, dead=dead, commit=commit)
    tree.connect_parent_child(tree.node(parent), node)
    return node


# -- settings ----------------------------------------------------------------


def test_wrs_settings_are_read_from_the_branching_block_and_checked():
    config = BranchingConfig.from_dict({"wrs": {"promise": 1, "child_table": [0.1, 0, 0.5, 2]}})
    assert config.wrs == WrsConfig(promise=1.0, child_table=(0.1, 0.0, 0.5, 2.0))
    assert BranchingConfig.from_dict({}).wrs == WRS
    for bad in (
        {"promise": -1},
        {"climb": 0},
        {"climb": 1.5},
        {"child_table": (1.0,)},
        {"child_table": (0.2, -1.0)},
        {"in_progress_weight": 1.5},
        {"depth_reach": 0.5},
        {"depth_power": 0},
        {"failed_limit": 0},
        {"failed_power": 0},
    ):
        with pytest.raises(ValueError):
            WrsConfig(**bad)


def test_the_removed_base_priority_is_refused():
    with pytest.raises(ValueError, match="base_priority"):
        BranchingConfig.from_dict({"base_priority": 1.0})


# -- the formula ---------------------------------------------------------------


def test_child_table_interpolates_and_grows_past_its_last_entry():
    assert [WRS.child_penalty(c) for c in (0, 0.5, 1, 1.5, 2)] == pytest.approx([0.2, 0.1, 0.0, 0.5, 1.0])
    assert WRS.child_penalty(3) == pytest.approx(1.0 * (3 / 2) ** 2)


def test_failed_draw_penalty_matches_the_proposal():
    assert [WRS.failed_penalty(f) for f in (0, 3, 6, 7, 8)] == pytest.approx(
        [0.0, 0.0198, 0.3164, 0.5862, 1.0], abs=1e-4
    )


def test_a_node_with_budget_one_is_cut_off_at_two_children():
    """A node with 1 child is drawn before a fresh node; at 2 it is cut off."""
    by_children = [
        priorities([_standing("n", live_children=c), _standing("fresh")], seed_pass_rate=0.5, config=WRS)["n"]
        for c in (0, 1, 2)
    ]
    assert by_children == pytest.approx([0.8, 1.0, 0.0])


def test_c_min_keeps_some_node_at_no_child_penalty():
    """Every node has 2 children: c_eff is 0 for all, so none is cut off."""
    result = priorities(
        [_standing("a", live_children=2), _standing("b", live_children=2)], seed_pass_rate=0.5, config=WRS
    )
    assert result == pytest.approx({"a": 0.8, "b": 0.8})


def test_in_progress_children_count_by_q():
    config = WrsConfig(in_progress_weight=0.5)
    result = priorities([_standing("n", in_progress=2), _standing("fresh")], seed_pass_rate=0.5, config=config)
    assert result["n"] == pytest.approx(1.0)  # c = 0.5 * 2 = 1, T(1) = 0


def test_quality_multiplies_pass_rate_uniqueness_and_climb_raised_to_lambda():
    config = WrsConfig(promise=1.0, climb=0.5)
    node = _standing("n", pass_rate=1.0, unique=0.75, climbed=True)
    budget = (1.0 / 0.5) * 1.75 * 0.5
    result = priorities([node, _standing("fresh")], seed_pass_rate=0.5, config=config)
    assert result["n"] == pytest.approx(budget - math.sqrt(budget) * 0.2)
    # λ = 0 makes m = 1 whatever the node's results.
    flat = priorities([node, _standing("fresh")], seed_pass_rate=0.5, config=WRS)
    assert flat["n"] == pytest.approx(0.8)


def test_depth_penalizes_by_derived_from_depth_relative_to_the_tallest_live_node():
    result = priorities(
        [_standing("seed"), _standing("mid", derived_depth=2), _standing("deep", derived_depth=3, live_children=1)],
        seed_pass_rate=0.5,
        config=WRS,
    )
    assert result["deep"] == pytest.approx(1 - 2 / (2 * 3))  # T(1) = 0: the priority is the budget


# -- the tree's inputs ---------------------------------------------------------


def _grown_tree():
    """seed ← a; b and d were made from a: b climbed to the seed, d was committed dead."""
    tree = _tree({"t0": 2})
    _add(tree, "a", derived="seed", parent="seed", passes={"t0": 4})
    _add(tree, "b", derived="a", parent="seed", passes={"t0": 4, "t1": 4})
    _add(tree, "d", derived="a", parent="blank-root", passes={}, dead=True)
    return tree


def test_tree_priorities_read_failed_draws_derived_depth_and_live_children():
    priority = _grown_tree().priorities()
    assert set(priority) == {"seed", "a", "b"}  # dead nodes and the Blank root have none
    # The seed: h = 1, two live children (a, b), so T(2) = 1 cuts it off.
    assert priority["seed"] == pytest.approx(0.0)
    # a: h = 2 of H = 3; f = 2 (b climbed, d committed dead); no live child.
    depth_a = 1 - 1 / 6
    assert priority["a"] == pytest.approx(depth_a - math.sqrt(depth_a) * (0.2 + (2 / 8) ** 4))
    # b: h = 3, from what it was made from, not where it was committed.
    depth_b = 1 - 2 / 6
    assert priority["b"] == pytest.approx(depth_b - math.sqrt(depth_b) * 0.2)


def test_uniqueness_splits_each_task_among_the_live_nodes_that_pass_it():
    tree = _tree({"t0": 4}, wrs=WrsConfig(promise=1.0))
    _add(tree, "a", derived="seed", parent="seed", passes={"t0": 4, "t1": 4})
    priority = tree.priorities()
    # P(seed) = 1/4, P(a) = 2/4; U(a) = (1/2 + 1) / 4; a has no child and c_min = 0.
    budget_a = 2 * (1 + 1.5 / 4) * (1 - 1 / 4)
    assert priority["a"] == pytest.approx(budget_a - math.sqrt(budget_a) * 0.2)
    # The seed: m = 1 * (1 + (1/2) / 4); one live child, T(1) = 0.
    assert priority["seed"] == pytest.approx(1 + 0.5 / 4)


def test_a_loaded_tree_gets_the_same_priorities():
    tree = _grown_tree()
    loaded = HarnessTree(tree.index, tree.config)
    loaded.restore(tree.to_state())
    assert loaded.priorities() == pytest.approx(tree.priorities())


# -- the sequential draw -------------------------------------------------------


def test_each_draw_sees_the_in_progress_children_of_the_draws_before_it():
    tree = _grown_tree()
    rng = random.Random(3)
    draws = [tree.draw_node(rng, draw=number) for number in range(1, 5)]
    for draw in reversed(draws):
        # With this draw and the ones after it resolved, the tree is as it was when it was made.
        tree.resolve_draw(draw.node_id)
        assert tree.priorities()[draw.node_id] == pytest.approx(draw.priority)
    assert all(node.in_progress == 0 for node in tree.nodes_by_id.values())


def test_a_dropped_draw_is_not_a_failed_draw():
    tree = _grown_tree()
    before = tree.priorities()
    draw = tree.draw_node(random.Random(0), draw=1)
    assert tree.priorities() != pytest.approx(before)
    tree.resolve_draw(draw.node_id)  # never measured: dropped
    assert tree.priorities() == pytest.approx(before)


def test_resolving_a_draw_that_was_never_made_is_a_bug():
    tree = _tree({"t0": 2})
    with pytest.raises(ValueError):
        tree.resolve_draw("seed")


def test_no_draw_is_made_when_every_live_node_has_priority_0():
    """f = 8 failed draws give p_failed = 1, which cuts off a budget-1 seed."""
    tree = _tree({"t0": 2})
    for number in range(8):
        _add(tree, f"dead{number}", derived="seed", parent="blank-root", passes={}, dead=True)
    assert tree.priorities() == {"seed": 0.0}
    assert tree.draw_node(random.Random(0), draw=1) is None
