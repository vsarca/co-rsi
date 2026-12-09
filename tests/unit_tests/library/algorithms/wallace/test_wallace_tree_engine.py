# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Stage 1 of the Wallace engine: the gap rule, the climb, WRS, and the real draw loop.

Most of this runs without a model or an evaluator: the proposer and the episode
runner are the two seams stage 1 was built around, so a scripted pair of them
exercises the whole control plane.  One test instead drives the real
agent-core path -- in-process episodes, evidence building, the analyzer, the
hypothesis compiler and the optimizer -- with single-harness's own test fakes.
"""

import asyncio
import copy
import json
import random
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from openjiuwen.rsi.events import EventProgress
from openjiuwen.rsi.harness_rsi.config import AutoCoordinatingHarnessConfig

import library.algorithms.wallace.operators._shared.wallace.tree_engine as engine_module
from library.algorithms.wallace.operators._shared.wallace.digester_core.database import TaskDatabase
from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit
from library.algorithms.wallace.operators._shared.wallace.ingredient.placement import Placement, _package_diff, _Placer
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import (
    EpisodeLedger,
    classify_task,
    compare_counts,
    failed_task_ids,
    stored_pass_mask,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import _Node
from library.algorithms.wallace.operators._shared.wallace.ingredient.wrs import WrsConfig
from library.algorithms.wallace.operators._shared.wallace.tree_engine import (
    BranchEngineRequest,
    BranchingConfig,
    BranchTreeEngine,
    CandidateResult,
    Draw,
    EpisodeOutcome,
    GapRuleConfig,
    HarnessTree,
    Proposal,
    RejectedCandidate,
    TaskEpisodes,
    TaskIndex,
)
from tests.unit_tests.library.algorithms.wallace._wallace_upgrade_helpers import draws_in_a_row

_DEFAULT_WRS = WrsConfig()

GAP = GapRuleConfig()
TASKS = ("task0", "task1", "task2", "task3")


# -- the gap rule ------------------------------------------------------------


def test_gap_rule_config_checks_its_settings_and_refuses_removed_keys():
    assert GapRuleConfig.from_dict({}) == GapRuleConfig(task_episodes=4, gain_gap=2, pass_threshold=3)
    # The pass threshold scales to a task left with another run count.
    assert (GAP.pass_floor(4), GAP.pass_floor(16)) == (3, 12)
    for bad in ({"gain_gap": 0}, {"gain_gap": 5}, {"task_episodes": 0}, {"pass_threshold": 5}):
        with pytest.raises(ValueError):
            GapRuleConfig(**bad)
    # An old config must fail loudly, not run with the default task_episodes.
    with pytest.raises(ValueError, match="task_episodes"):
        GapRuleConfig.from_dict({"runs_per_task": 2})
    with pytest.raises(ValueError, match="confirmation runs are gone"):
        GapRuleConfig.from_dict({"confirmation_rounds": 1, "loss_threshold": 1})
    with pytest.raises(ValueError, match="unclear_blocks_improvement"):
        BranchingConfig.from_dict({"unclear_blocks_improvement": True})
    # The final check is gone: its keys name their replacements instead of being ignored.
    with pytest.raises(ValueError, match="held_out_episodes"):
        GapRuleConfig.from_dict({"final_check_runs": 8})
    with pytest.raises(ValueError, match="held_out_top_k"):
        BranchingConfig.from_dict({"final_check_top_k": 3})
    # Keyword-only: an old positional call (r, p, ...) cannot take on a new meaning.
    with pytest.raises(TypeError):
        GapRuleConfig(4, 3)


@pytest.mark.parametrize(
    ("node", "candidate", "expected"),
    [
        # A gap of gain_gap (2) passes or more decides; a smaller one is equal.
        (TaskEpisodes("t", 4, 1), TaskEpisodes("t", 4, 3), "gained"),
        (TaskEpisodes("t", 4, 2), TaskEpisodes("t", 4, 3), "equal"),
        (TaskEpisodes("t", 4, 4), TaskEpisodes("t", 4, 2), "lost"),
        (TaskEpisodes("t", 4, 4), TaskEpisodes("t", 4, 3), "equal"),
        # Any task can be gained or lost: the pass set plays no part.
        (TaskEpisodes("t", 4, 0), TaskEpisodes("t", 4, 4), "gained"),
        (TaskEpisodes("t", 4, 3), TaskEpisodes("t", 4, 1), "lost"),
        # No cap at 4/4: a 3/4 task cannot gain, a 1/4 task cannot lose.
        (TaskEpisodes("t", 4, 3), TaskEpisodes("t", 4, 4), "equal"),
        (TaskEpisodes("t", 4, 1), TaskEpisodes("t", 4, 0), "equal"),
        # Plain d: a run that gave no measurement is not a pass.
        (TaskEpisodes("t", 4, 4), TaskEpisodes("t", 3, 2, errors=1), "lost"),  # 2 against 4
        (TaskEpisodes("t", 4, 1), TaskEpisodes("t", 3, 3, errors=1), "gained"),  # 3 against 1
        (TaskEpisodes("t", 0, 0, errors=8), TaskEpisodes("t", 4, 2), "gained"),  # never measured: 0 passes
    ],
)
def test_classify_task(node, candidate, expected):
    assert classify_task(node, candidate, config=GAP) == expected


def test_a_gap_within_gain_gap_never_blocks_and_any_loss_does():
    index = TaskIndex(TASKS)
    node = _runs({"task0": 4, "task1": 2})
    within_gap = compare_counts(_runs({"task0": 3, "task1": 3}), node=node, node_id="n", index=index, config=GAP)
    assert (within_gap.gains, within_gap.losses, within_gap.equal) == ((), (), TASKS)
    # require_gain decides the all-equal case.
    assert within_gap.improves(require_gain=False)
    assert not within_gap.improves(require_gain=True)
    lost_one = compare_counts(
        _runs({"task0": 2, "task1": 4, "task2": 4}), node=node, node_id="n", index=index, config=GAP
    )
    assert (lost_one.gains, lost_one.losses) == (("task1", "task2"), ("task0",))
    assert lost_one.regresses
    assert not lost_one.improves(require_gain=False)


def test_a_node_keeps_its_counts_through_a_restore():
    index, tree = _three_node_tree()
    mid = tree.node("mid")
    with pytest.raises(AttributeError):
        mid.counts = {}
    restored = HarnessTree(index, BranchingConfig())
    restored.restore(tree.to_state())
    assert restored.node("mid").counts == mid.counts
    assert restored.node("mid").counts["task1"] == TaskEpisodes("task1", 4, 4)


# -- the tree and the climb --------------------------------------------------


def test_a_deep_chain_walks_up_one_parent_at_a_time():
    """On a deep chain every node knows its parent and depth, and walks up to the Blank root."""
    index = TaskIndex(TASKS)
    tree = HarnessTree(index, BranchingConfig())
    chain = [tree.blank_root, tree.plant_seed("/h/seed", 0)]
    cursor = chain[-1]
    for depth in range(2, 42):
        node = _Node(f"n{depth}", f"/h/n{depth}", 0)
        tree.connect_parent_child(cursor, node)
        chain.append(node)
        cursor = node
    assert tree.tree_height == 41
    for position, node in enumerate(chain[1:], start=1):
        assert node.parent is chain[position - 1]
        assert node.height == position
        assert node.path_to_root() == chain[position::-1]
        assert node.lineage_root() is chain[1]


def test_a_candidate_that_loses_a_later_task_climbs_above_its_derived_from_node():
    """seed{0} -> mid{0,1} -> tip{0,1,2}; a candidate losing 2 belongs under mid."""
    index, tree = _three_node_tree()
    tip = tree.node("tip")
    placement = asyncio.run(_place(tree, "cand", "tip", {"task0": 4, "task1": 4, "task3": 4}))
    assert placement.placed_under_id == "mid"
    assert placement.climbed is True
    assert placement.dead is False
    # Its own passes only: invariant 2.
    assert list(placement.pass_task_ids) == ["task0", "task1", "task3"]
    # The node it was written from is untouched: invariant 1.
    assert index.task_ids_of(tip.pass_mask) == ["task0", "task1", "task2"]


def test_climb_stops_at_the_lowest_improving_ancestor_when_answers_flip():
    """A gap smaller than gain_gap makes "C improves on X" flip more than once going up.

    Every node is placed by the engine itself, with gain_gap 2 of 4 runs.  The
    seed passes t 2/4; X passes t 1/4 and gains u (2/4 against 0/4); B gains v
    over X.  C passes t 3/4, u 1/4 and v 0/4: it loses v against B, gains t
    over X while holding u (1 against 2 is equal), and is equal to the seed on
    both t and u.  Going up from B the answers are no (B), yes (X) and no
    (seed).  The climb must stop at X, the lowest node C improves on.
    """
    tasks = ("t", "u", "v", "z")
    config = BranchingConfig()
    tree = HarnessTree(TaskIndex(tasks), config)
    _plant(tree, {"z": 4, "t": 2})
    placer = _Placer(tree, config)

    def place(name, derived, passes):
        return asyncio.run(placer.place(_candidate(name, derived, passes, tasks=tasks)))

    assert place("X", "seed", {"z": 4, "t": 1, "u": 2}).placed_under_id == "seed"
    assert place("B", "X", {"z": 4, "t": 1, "u": 2, "v": 4}).placed_under_id == "X"
    placement = place("C", "B", {"z": 4, "t": 3, "u": 1})
    assert placement.placed_under_id == "X"
    assert placement.dead is False
    # The answer above X that the walk never needed: no at the seed.
    against_seed = compare_counts(
        _runs({"z": 4, "t": 3, "u": 1}, tasks=tasks),
        node=tree.seed.counts,
        node_id="seed",
        index=tree.index,
        config=GAP,
    )
    assert not against_seed.improves(require_gain=True)
    # Its own pass set: t and z, not u at 1/4.
    assert list(placement.pass_task_ids) == ["t", "z"]


def test_losing_a_task_starts_a_new_lineage_when_its_net_passes_reach_the_threshold():
    """The seed's pass set is task0.  Losing task0 (2/4) but passing task1-task3 4/4 is a pass set of 3: +2, live."""
    _, tree = _three_node_tree()
    placement = asyncio.run(_place(tree, "trade", "seed", {"task0": 2, "task1": 4, "task2": 4, "task3": 4}))
    assert placement.placed_under_id == "blank-root"
    assert placement.blank_root_gate["passed"] is True
    assert (placement.blank_root_gate["net_passes"], placement.blank_root_gate["net_passes_needed"]) == (2, 2)
    assert placement.dead is False
    assert placement.lineage_root_id == "trade"
    assert placement.blank_root_gate["lost_against_derived_from_node"] == ["task0"]


def test_a_plain_trade_of_one_task_for_another_joins_the_tree_dead():
    """Losing task0 for task3 is a pass set of 3 against tip's 3: net 0, below 2, though it is +2 on the seed's 1:
    the gate reads the node it was drawn from.  Dead nodes stay on the tree, but never reach stage 2."""
    _, tree = _three_node_tree()
    placement = asyncio.run(_place(tree, "trade", "tip", {"task1": 4, "task2": 4, "task3": 4}))
    assert (placement.placed_under_id, placement.dead) == ("blank-root", True)
    assert placement.reason == "blank_root_gate_net_passes_below_threshold"
    assert placement.blank_root_gate["net_passes"] == 0
    assert "trade" not in [leaf.node_id for leaf in tree.live_leaves]


def test_the_loss_limit_when_turned_on_kills_a_new_lineage_that_loses_too_many_tasks():
    """The seed's pass set is t0, t1.  2/4 on both and 4/4 on t2-t5 is a pass set of 4: +2, but two tasks lost."""
    tree = HarnessTree(TaskIndex([f"t{number}" for number in range(6)]), BranchingConfig())
    _plant(tree, {"t0": 4, "t1": 4})
    passes = {"t0": 2, "t1": 2, "t2": 4, "t3": 4, "t4": 4, "t5": 4}
    limited = BranchingConfig(enforce_loss_limit=True)

    placement = asyncio.run(_place(tree, "bad", "seed", passes, limited))
    unlimited = asyncio.run(_place(tree, "bad-but-free", "seed", passes))

    assert (placement.placed_under_id, placement.dead) == ("blank-root", True)
    assert placement.reason == "blank_root_gate_loss_budget_exceeded"
    assert placement.blank_root_gate["loss_budget"] == 1
    assert (unlimited.dead, unlimited.blank_root_gate["loss_budget"]) == (False, None), "Off by default: net decides"


def test_a_candidate_passing_nothing_fails_the_blank_root_gate():
    _, tree = _three_node_tree()
    placement = asyncio.run(_place(tree, "empty", "tip", {}))
    assert placement.placed_under_id == "blank-root"
    assert placement.reason == "blank_root_gate_net_passes_below_threshold"
    assert placement.blank_root_gate["net_passes"] == -3
    assert placement.dead is True


def test_the_gate_nets_pass_sets_against_the_node_it_was_drawn_from_not_episodes_passed():
    """The seed passes task0 4/4 and the rest 2/4: 10 episodes, a pass set of 1.  Both candidates lose task0 (2/4).
    ``short`` passes 12 episodes (+2) but only task1 and task2 4/4, a pass set of 2: net +1, dead.  ``enough``
    passes 11 episodes (+1) with task1-task3 3/4, a pass set of 3: net +2, live.  The Blank root is never compared."""
    tree = HarnessTree(TaskIndex(TASKS), BranchingConfig())
    _plant(tree, {"task0": 4, "task1": 2, "task2": 2, "task3": 2})
    short = asyncio.run(_place(tree, "short", "seed", {"task0": 2, "task1": 4, "task2": 4, "task3": 2}))
    enough = asyncio.run(_place(tree, "enough", "seed", {"task0": 2, "task1": 3, "task2": 3, "task3": 3}))
    assert (short.placed_under_id, short.dead, short.blank_root_gate["net_passes"]) == ("blank-root", True, 1)
    assert short.reason == "blank_root_gate_net_passes_below_threshold"
    assert (enough.placed_under_id, enough.dead, enough.blank_root_gate["net_passes"]) == ("blank-root", False, 2)
    assert enough.pass_task_ids == ("task1", "task2", "task3")
    assert "blank-root" not in [item["node_id"] for item in enough.comparisons]
    stricter = BranchingConfig(blank_root_net_passes=3)
    raised = asyncio.run(_place(tree, "raised", "seed", {"task0": 2, "task1": 3, "task2": 3, "task3": 3}, stricter))
    assert raised.dead, "It sets the bar"


def test_show_tree_reads_the_gate_era_from_the_pass_set_sizes_placement_records():
    """The gate records both pass set sizes, and show_tree tells the eras apart by them: with the sizes the net is
    of tasks passed, with ``net_passes`` alone of episodes passed (engine version 5), and an older gate had no net."""
    import importlib.util

    path = Path(__file__).resolve().parents[3] / "scripts" / "rsi" / "wallace" / "show_tree.py"
    spec = importlib.util.spec_from_file_location("show_tree_under_test", path)
    show_tree = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(show_tree)
    tree = HarnessTree(TaskIndex(TASKS), BranchingConfig())
    _plant(tree, {"task0": 4, "task1": 2, "task2": 2, "task3": 2})
    short = asyncio.run(_place(tree, "short", "seed", {"task0": 2, "task1": 4, "task2": 4, "task3": 2}))
    gate = short.blank_root_gate
    sizes = ("pass_set_size", "derived_from_pass_set_size")
    assert [gate[key] for key in sizes] == [2, 1], "the candidate's pass set, then the seed's"

    def line(blank_root_gate: dict) -> str:
        placement = {"reason": short.reason, "blank_root_gate": blank_root_gate}
        node = {"node_id": "short", "parent_id": "blank-root", "derived_from_id": "seed", "dead": True}
        return show_tree.describe({**node, "placement": placement}, {}, "")

    episode_gate = {key: value for key, value in gate.items() if key not in sizes}
    older_gate = {key: value for key, value in episode_gate.items() if not key.startswith("net_passes")}
    assert line(gate).endswith(
        "passes too few tasks more than the node it came from | "
        "passes 2 tasks, the node it came from 1: net +1 (needs +2)"
    )
    assert line(episode_gate).endswith("episodes passed over the node it came from | net +1 episodes passed (needs +2)")
    assert " net " not in line(older_gate)


def test_every_placement_reason_has_words_in_the_reports():
    """The proposer's search tree and show_tree name every reason placement gives; the database every dead one."""
    import importlib.util
    import inspect
    import re

    from library.algorithms.wallace.operators._shared.wallace.digester_core.database import _DEAD_REASONS  # noqa: PLC2701
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.search_tree import REASONS

    path = Path(__file__).resolve().parents[3] / "scripts" / "rsi" / "wallace" / "show_tree.py"
    spec = importlib.util.spec_from_file_location("show_tree_under_test", path)
    show_tree = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(show_tree)
    source = Path(inspect.getsourcefile(_Placer)).read_text(encoding="utf-8")
    given = set(re.findall(r'"((?:candidate|blank_root_gate)_[a-z_]+)"', source)) - {"candidate_id"}
    dead = {reason for reason in given if reason.startswith("blank_root_gate_") and reason != "blank_root_gate_passed"}

    assert len(given) >= 8, "The reasons are read from placement.py"
    assert given - {"blank_root_gate_passed"} <= set(REASONS), "search_tree.REASONS"
    assert given <= set(show_tree.REASONS), "show_tree.REASONS"
    assert dead <= set(_DEAD_REASONS), "database._DEAD_REASONS"


def test_a_candidate_with_no_measured_run_cannot_join_live():
    """Every episode inconclusive: 0 passes on every task, so it loses the seed's task even with require_gain off."""
    loose = BranchingConfig(require_gain=False)
    tree = HarnessTree(TaskIndex(TASKS), loose)
    _plant(tree, {"task0": 4})
    broken = replace(
        _candidate("broken", "seed", {}), counts={task: TaskEpisodes(task, 0, 0, errors=8) for task in TASKS}
    )
    placement = asyncio.run(_Placer(tree, loose).place(broken))
    assert (placement.placed_under_id, placement.dead) == ("blank-root", True)
    assert placement.reason == "blank_root_gate_net_passes_below_threshold"


def test_a_pass_set_holds_only_the_nodes_own_passes():
    """The parent passes task0 3/4, the child 2/4: equal, so it is placed, but task0 is not in its pass set."""
    tree = HarnessTree(TaskIndex(TASKS), BranchingConfig())
    _plant(tree, {"task0": 3})
    placement = asyncio.run(_place(tree, "child", "seed", {"task0": 2, "task1": 4}))
    assert (placement.placed_under_id, placement.dead) == ("seed", False)
    assert list(placement.pass_task_ids) == ["task1"]


def test_a_diff_that_cannot_be_written_stops_placement(monkeypatch):
    """Diffing two packages never fails in a working run: when it does, placement raises instead of going on."""
    import library.algorithms.wallace.operators._shared.wallace.ingredient.placement as placement_module

    def broken(*_args, **_kwargs):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(placement_module, "_package_diff", broken)
    tree = HarnessTree(TaskIndex(TASKS), BranchingConfig())
    _plant(tree, {"task0": 3})
    with pytest.raises(UnicodeDecodeError):
        asyncio.run(_place(tree, "child", "seed", {"task0": 2, "task1": 4}))


_DRAW_DIFF = "the diff the draw wrote against tip\n"


def _packaged_three_node_tree(root: Path) -> HarnessTree:
    """``_three_node_tree`` with a real package behind every node, each section naming its node."""
    skill = {"SKILL.md": "---\nname: skill_a\ndescription: d\n---\nDo a.\n"}
    tree = HarnessTree(TaskIndex(TASKS), BranchingConfig())
    pass_mask, commit = _commit(tree, "seed", "blank-root", {"task0": 4})
    parent = tree.plant_seed(_write_items(root, "seed", {"base": "seed\n"}, skill), pass_mask, commit=commit)
    for name, passes in (("mid", {"task0": 4, "task1": 4}), ("tip", {"task0": 4, "task1": 4, "task2": 4})):
        pass_mask, commit = _commit(tree, name, parent.node_id, passes)
        node = _Node(name, _write_items(root, name, {"base": f"{name}\n"}, skill), pass_mask, commit=commit)
        tree.connect_parent_child(parent, node)
        parent = node
    return tree


def _drawn_candidate(root: Path, passes_by_task: dict[str, int], *, draw_diff: bool = True) -> CandidateResult:
    """A candidate drawn from tip, its refs in its own folder; with ``draw_diff``, the draw's diff beside them."""
    skill = {"SKILL.md": "---\nname: skill_a\ndescription: d\n---\nDo a.\n"}
    package_refs = yaml.safe_load(Path(_write_items(root, "cand", {"base": "cand\n"}, skill)).read_text("utf-8"))
    folder = root / "candidates" / "cand"
    folder.mkdir(parents=True)
    (folder / "harness_refs.yaml").write_text(yaml.safe_dump(package_refs), encoding="utf-8")
    if draw_diff:
        (folder / "change.diff").write_text(_DRAW_DIFF, encoding="utf-8")
    return replace(_candidate("cand", "tip", passes_by_task), harness_refs_path=str(folder / "harness_refs.yaml"))


def test_a_candidate_placed_under_its_derived_from_node_keeps_the_draws_diff(tmp_path):
    tree = _packaged_three_node_tree(tmp_path)
    candidate = _drawn_candidate(tmp_path, {"task0": 4, "task1": 4, "task2": 4, "task3": 4})

    placement = asyncio.run(_Placer(tree, BranchingConfig()).place(candidate))

    assert (placement.placed_under_id, placement.climbed) == ("tip", False)
    diff_path = tree.node("cand").commit.diff_path
    assert diff_path == str(tmp_path / "candidates" / "cand" / "change.diff")
    assert Path(diff_path).read_text(encoding="utf-8") == _DRAW_DIFF, "the assumed tree parent was right"


def test_a_climbed_candidates_diff_is_written_again_against_its_tree_parent(tmp_path):
    tree = _packaged_three_node_tree(tmp_path)
    candidate = _drawn_candidate(tmp_path, {"task0": 4, "task1": 4, "task3": 4})

    placement = asyncio.run(_Placer(tree, BranchingConfig()).place(candidate))

    assert (placement.placed_under_id, placement.climbed) == ("mid", True)
    diff_path = tree.node("cand").commit.diff_path
    assert diff_path == str(tmp_path / "candidates" / "cand" / "change.diff")
    text = Path(diff_path).read_text(encoding="utf-8")
    assert "--- mid/prompt_sections/base.md" in text and "-mid\n+cand\n" in text
    assert _DRAW_DIFF not in text, "one diff: the one against tip is gone"
    assert list((tmp_path / "candidates" / "cand").glob("*.diff")) == [Path(diff_path)]


def test_a_candidate_under_the_blank_root_keeps_its_diff_against_the_derived_from_node(tmp_path):
    tree = _packaged_three_node_tree(tmp_path)
    candidate = _drawn_candidate(tmp_path, {})

    placement = asyncio.run(_Placer(tree, BranchingConfig()).place(candidate))

    assert placement.placed_under_id == "blank-root"
    diff_path = tree.node("cand").commit.diff_path
    assert Path(diff_path).read_text(encoding="utf-8") == _DRAW_DIFF


def test_a_candidate_whose_draw_wrote_no_diff_gets_one_at_placement(tmp_path):
    """A proposer that makes no explanation call writes no diff: placement writes it against the tree parent."""
    tree = _packaged_three_node_tree(tmp_path)
    candidate = _drawn_candidate(tmp_path, {"task0": 4, "task1": 4, "task2": 4, "task3": 4}, draw_diff=False)

    asyncio.run(_Placer(tree, BranchingConfig()).place(candidate))

    text = Path(tree.node("cand").commit.diff_path).read_text(encoding="utf-8")
    assert "--- tip/prompt_sections/base.md" in text and "-tip\n+cand\n" in text


def test_a_draw_takes_its_focus_tasks_from_the_run_counts_not_the_pass_set():
    """A draw's focus tasks are the parent's tasks at 0, 1 or 2 of 4; the pass set is not read."""
    tree = HarnessTree(TaskIndex(TASKS), BranchingConfig(focus_split=1))
    _, commit = _commit(tree, "seed", "blank-root", {"task0": 4, "task1": 3, "task2": 2})
    # A pass set that contradicts the counts, so reading it would give task0 and task1 instead.
    tree.plant_seed("/h/seed", tree.index.mask(["task2", "task3"]), commit=commit)
    draw = tree.draw_node(random.Random(0), draw=1)
    assert draw.focus_task_ids == ("task2", "task3")


def test_failed_tasks_are_the_tasks_that_can_still_gain_the_gap():
    runs = {
        "task0": TaskEpisodes("task0", 4, 3),
        "task1": TaskEpisodes("task1", 4, 2),
        "task2": TaskEpisodes("task2", 3, 2),
    }
    # 3 of 4 can't gain 2 more runs; task2 has 2 passes whatever its run count; task3 has no record, so 0.
    assert failed_task_ids(runs, TaskIndex(TASKS), GapRuleConfig()) == ("task1", "task2", "task3")
    # With a gap of 1, 3 of 4 can still gain.
    assert failed_task_ids(runs, TaskIndex(TASKS), GapRuleConfig(gain_gap=1)) == TASKS
    # 2 runs per task and a gap of 2: only tasks at 0 of 2.
    two = {"task0": TaskEpisodes("task0", 2, 1), "task1": TaskEpisodes("task1", 2, 0)}
    config = GapRuleConfig(task_episodes=2, gain_gap=2, pass_threshold=2)
    assert failed_task_ids(two, TaskIndex(TASKS), config) == ("task1", "task2", "task3")


def test_require_gain_decides_where_a_candidate_within_the_gap_goes():
    """3/4 against tip's 4/4 on its three tasks: equal everywhere, no gain over tip."""
    _, tree = _three_node_tree()
    passes = {"task0": 3, "task1": 3, "task2": 3}
    loose = BranchingConfig(require_gain=False)
    placer = _Placer(tree, loose)
    placement = asyncio.run(placer.place(_candidate("same", "tip", passes)))
    assert (placement.placed_under_id, placement.climbed, placement.dead) == ("tip", False, False)
    assert placement.reason == "candidate_matched_derived_from_node", "A tie is not called an improvement"
    # Losing task2 to tip (0 against 4), it climbs to mid, which it ties on every task.
    lost = asyncio.run(placer.place(_candidate("lost", "tip", {"task0": 4, "task1": 4})))
    assert (lost.placed_under_id, lost.reason) == ("mid", "candidate_climbed_to_lowest_matched_ancestor")
    # With require_gain the walk goes on to mid, where task2 (3 against 0) is a gain.
    strict = asyncio.run(_place(tree, "same-strict", "tip", passes, BranchingConfig(require_gain=True)))
    assert (strict.placed_under_id, strict.climbed) == ("mid", True)


def test_stored_pass_sets_have_no_setter():
    """Invariant 1 is enforced by the type, not by discipline."""
    index = TaskIndex(TASKS)
    tree = HarnessTree(index, BranchingConfig())
    seed = tree.plant_seed("/h/seed", index.mask(["task0"]))
    with pytest.raises(AttributeError):
        seed.pass_mask = 0


# -- Priority Assignment and WRS --------------------------------------------


def test_a_seed_that_passes_nothing_is_still_drawable():
    """The seed is given one pass, so even a quality-weighted priority is above 0."""
    index = TaskIndex(TASKS)
    tree = HarnessTree(index, BranchingConfig(wrs=WrsConfig(promise=1.0)))
    tree.plant_seed("/h/seed", 0)
    assert tree.priorities()["seed"] > 0
    assert [draw.node_id for draw in draws_in_a_row(tree, 3)] == ["seed"] * 3


def test_wrs_never_draws_the_blank_root_or_a_dead_node():
    index = TaskIndex(TASKS)
    tree = HarnessTree(index, BranchingConfig())
    seed = tree.plant_seed("/h/seed", index.mask(["task0"]))
    tree.connect_parent_child(
        seed, _Node("dead", "/h/dead", index.mask(["task0", "task1", "task2", "task3"]), dead=True)
    )
    drawn = {draw.node_id for draw in draws_in_a_row(tree, 200, 1)}
    assert drawn == {"seed"}


# -- the real draw loop -----------------------------------------------------


def test_engine_grows_a_regression_safe_tree_and_picks_a_result(tmp_path):
    """A full run through the producer/consumer, placement, held-out check and publish."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    script = [
        {"task0", "task1"},  # clean gain on the seed
        {"task0", "task1", "task2"},  # gains again
        {"task0", "task2"},  # loses a later task -> climbs
        {"task1", "task2", "task3"},  # loses a seed task -> the Blank root, dead: +1 task on c0001, its draw's node
        {"task0"},  # adds nothing -> inert
        {"task0", "task1", "task3"},
    ]
    dataset_file = tmp_path / "dataset" / "cases.json"
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    dataset_file.write_text(
        json.dumps([{"case_id": task, "input": f"solve {task}"} for task in TASKS]), encoding="utf-8"
    )
    held_out_file = _write_held_out(tmp_path, HELD_OUT)
    runner = _ScriptedRunner(pass_sets)
    engine = BranchTreeEngine(
        AutoCoordinatingHarnessConfig.from_dict(
            {
                "evaluator": {"backend": "single_harness", "model_config_ref": "mock-api-key"},
                "member_optimizer": {"model_config_ref": "mock-api-key"},
                "evaluation_result_analyzer": {"model_config_ref": "mock-api-key"},
            }
        ),
        branching=BranchingConfig(
            max_draws=6,
            proposal_concurrency=2,
            random_seed=11,
            require_gain=True,  # the invariant below; off by default since 2026-11-16
        ),
        evaluator=object(),
        proposer=_ScriptedProposer(tmp_path, script, pass_sets),
        episode_runner=runner,
    )
    events: list[tuple[str, str | None]] = []

    async def on_event(event):
        node = getattr(event, "node", None)
        if node is not None:
            events.append((node.node_id, node.parent_id))

    request = BranchEngineRequest(
        dataset_files=[str(dataset_file)],
        harness_refs_path=seed_refs,
        output_dir=str(tmp_path / "run"),
        rsi_task_id="unit",
        held_out_dataset_files=[str(held_out_file)],
    )
    result = asyncio.run(engine.run(request, on_event=on_event))
    state = yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))
    nodes = {node["node_id"]: node for node in state["tree"]["nodes"]}

    assert state["status"] == "completed"
    assert result.draws_made == 6
    # Invariant 2 over the whole tree: every pass set is the node's own 3-of-4 tasks.
    for node in nodes.values():
        own = {item["task_id"] for item in node["commit"]["results"] if item["passes"] >= 3}
        assert set(node["pass_task_ids"]) == own
    # Invariant: every live node has a gain against something (require_gain).
    for placement in state["placements"]:
        if not placement["dead"]:
            assert any(item["gains"] for item in placement["comparisons"])
    # A candidate that adds nothing is on the tree, but dead.
    inert = [node for node in nodes.values() if node["dead"]]
    assert inert and all(node["parent_id"] == "blank-root" for node in inert)
    # No node passes a held-out task, so every contender ties the seed there and the training gain decides.
    check = state["held_out_check"]
    assert "final_check" not in state
    assert check["status"] == "completed"
    assert set(check["held_out_gains"].values()) == {0.0}
    assert check["gains"][check["result_node_id"]] == max(check["gains"].values()) > 0
    assert result.best_score is not None
    assert result.published_harness_refs_path
    # Events project onto the shared contract with real parent links.
    assert events[0] == ("seed", None)
    assert {parent for _, parent in events[1:]} <= {"seed", "blank-root", *nodes}
    # Held-out episodes are never pooled into the gap rule's ledger; the held-out check counts them itself,
    # at the default 4 runs of each held-out task and no rerun of a training task.
    assert runner.episodes > result.episodes_spent
    assert check["episodes"] == len(check["entrant_node_ids"]) * len(HELD_OUT) * 4
    assert runner.episodes == result.episodes_spent + check["episodes"], "every episode is counted once"
    assert not any(task in HELD_OUT for node in nodes.values() for task in node["pass_task_ids"])


def test_held_out_tasks_that_repeat_a_training_task_are_refused(tmp_path):
    seed_refs = _write_harness(tmp_path, "seed")
    dataset_file = tmp_path / "dataset" / "cases.json"
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    dataset_file.write_text(
        json.dumps([{"case_id": task, "input": f"solve {task}"} for task in TASKS]), encoding="utf-8"
    )
    runner = _ScriptedRunner({seed_refs: {"task0"}})
    engine = BranchTreeEngine(
        AutoCoordinatingHarnessConfig.from_dict({"evaluator": {"backend": "single_harness"}}),
        branching=BranchingConfig(max_draws=1),
        evaluator=object(),
        proposer=_ScriptedProposer(tmp_path, [], {}),
        episode_runner=runner,
    )
    request = BranchEngineRequest(
        dataset_files=[str(dataset_file)],
        harness_refs_path=seed_refs,
        output_dir=str(tmp_path / "run"),
        rsi_task_id="unit",
        held_out_dataset_files=[str(_write_held_out(tmp_path, ("held0", "task1")))],
    )
    with pytest.raises(ValueError, match="task1"):
        asyncio.run(engine.run(request))
    assert runner.episodes == 0


def test_resume_rebuilds_the_same_tree_without_spending_a_draw(tmp_path):
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    dataset_file = tmp_path / "dataset" / "cases.json"
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    dataset_file.write_text(
        json.dumps([{"case_id": task, "input": f"solve {task}"} for task in TASKS]), encoding="utf-8"
    )

    def build():
        return BranchTreeEngine(
            AutoCoordinatingHarnessConfig.from_dict(
                {
                    "evaluator": {"backend": "single_harness", "model_config_ref": "mock-api-key"},
                    "member_optimizer": {"model_config_ref": "mock-api-key"},
                    "evaluation_result_analyzer": {"model_config_ref": "mock-api-key"},
                }
            ),
            branching=BranchingConfig(max_draws=2),
            evaluator=object(),
            proposer=_ScriptedProposer(tmp_path, [{"task0", "task1"}, {"task0", "task2"}], pass_sets),
            episode_runner=_ScriptedRunner(pass_sets),
        )

    request = BranchEngineRequest(
        dataset_files=[str(dataset_file)],
        harness_refs_path=seed_refs,
        output_dir=str(tmp_path / "run"),
        rsi_task_id="unit",
    )
    first = asyncio.run(build().run(request))
    resumed = asyncio.run(build().run(replace_resume(request)))
    assert (resumed.node_count, resumed.draws_made) == (first.node_count, first.draws_made)


def test_a_resumed_run_keeps_its_stall_count(tmp_path):
    """A run that stopped on stalled draws, then is resumed before it finished, makes no more draws."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    dataset_file = tmp_path / "dataset" / "cases.json"
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    dataset_file.write_text(
        json.dumps([{"case_id": task, "input": f"solve {task}"} for task in TASKS]), encoding="utf-8"
    )

    def build():
        return BranchTreeEngine(
            AutoCoordinatingHarnessConfig.from_dict({"evaluator": {"backend": "single_harness"}}),
            branching=BranchingConfig(max_draws=5, stall_draw_limit=2, proposal_concurrency=1, require_gain=True),
            evaluator=object(),
            # Every candidate passes what the seed passes, so none joins live.
            proposer=_ScriptedProposer(tmp_path, [{"task0"}] * 5, pass_sets),
            episode_runner=_ScriptedRunner(pass_sets),
        )

    request = BranchEngineRequest(
        dataset_files=[str(dataset_file)],
        harness_refs_path=seed_refs,
        output_dir=str(tmp_path / "run"),
        rsi_task_id="unit",
    )
    first = asyncio.run(build().run(request))
    assert first.draws_made == 2
    # As if the run had stopped during the held-out check.
    state_path = Path(first.state_path)
    state = yaml.safe_load(state_path.read_text(encoding="utf-8"))
    state["status"] = "running"
    state_path.write_text(yaml.safe_dump(state), encoding="utf-8")
    resumed = asyncio.run(build().run(replace_resume(request)))
    assert resumed.draws_made == 2


def test_a_changed_gap_rule_refuses_to_resume_an_existing_tree(tmp_path):
    """Different thresholds mean different pass sets; the tree is not continuable."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    dataset_file = tmp_path / "dataset" / "cases.json"
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    dataset_file.write_text(
        json.dumps([{"case_id": task, "input": f"solve {task}"} for task in TASKS]), encoding="utf-8"
    )
    base = {
        "evaluator": {"backend": "single_harness", "model_config_ref": "mock-api-key"},
        "member_optimizer": {"model_config_ref": "mock-api-key"},
        "evaluation_result_analyzer": {"model_config_ref": "mock-api-key"},
    }

    def build(task_episodes, wrs=_DEFAULT_WRS):
        return BranchTreeEngine(
            AutoCoordinatingHarnessConfig.from_dict(base),
            branching=BranchingConfig(
                max_draws=1,
                gap_rule=GapRuleConfig(task_episodes=task_episodes),
                wrs=wrs,
            ),
            evaluator=object(),
            proposer=_ScriptedProposer(tmp_path, [{"task0", "task1"}], pass_sets),
            episode_runner=_ScriptedRunner(pass_sets),
        )

    request = BranchEngineRequest(
        dataset_files=[str(dataset_file)],
        harness_refs_path=seed_refs,
        output_dir=str(tmp_path / "run"),
        rsi_task_id="unit",
    )
    asyncio.run(build(4).run(request))
    with pytest.raises(ValueError, match="resume inputs do not match"):
        asyncio.run(build(6).run(replace_resume(request)))
    # The WRS settings only steer the draws from here on: a resume may change them.
    asyncio.run(build(4, WrsConfig(promise=1.0, child_table=(0.1, 0.0, 0.5, 2.0))).run(replace_resume(request)))


# -- helpers -----------------------------------------------------------------


def replace_resume(request: BranchEngineRequest) -> BranchEngineRequest:
    return replace(request, resume=True)


HELD_OUT = ("held0", "held1")


def _write_held_out(tmp_path, task_ids):
    """A held-out tasks file in its own folder, as the driver's ``--held-out-tasks`` gives it."""
    path = tmp_path / "held_out" / "cases.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([{"case_id": task, "input": f"solve {task}"} for task in task_ids]), encoding="utf-8")
    return path


class _ScriptedRunner:
    """Deterministic episodes from a pass-set table: no model, no flakiness."""

    def __init__(self, pass_sets: dict[str, set[str]]) -> None:
        self.pass_sets = pass_sets
        self.episodes = 0

    async def run(self, requests):
        outcomes = []
        for request in requests:
            self.episodes += 1
            passed = request.task_id in self.pass_sets.get(request.harness_refs_path, set())
            outcomes.append(
                EpisodeOutcome(
                    harness_refs_path=request.harness_refs_path,
                    task_id=request.task_id,
                    run_index=request.run_index,
                    status="passed" if passed else "failed",
                    passed=passed,
                    inconclusive=False,
                    score=1.0 if passed else 0.0,
                    node_ref=request.node_ref,
                )
            )
        return outcomes

    async def close(self):
        return None


class _FlakyRunner(_ScriptedRunner):
    """Like _ScriptedRunner, but the first ``flaky[(harness, task)]`` episodes of a task are inconclusive."""

    def __init__(self, pass_sets: dict[str, set[str]], flaky: dict[tuple[str, str], int]) -> None:
        super().__init__(pass_sets)
        self.flaky = dict(flaky)
        self.requests = []

    async def run(self, requests):
        self.requests.extend(requests)
        outcomes = []
        for request, outcome in zip(requests, await super().run(requests), strict=False):
            key = (request.harness_refs_path, request.task_id)
            if self.flaky.get(key, 0) > 0:
                self.flaky[key] -= 1
                outcome = replace(outcome, status="error", passed=False, inconclusive=True, score=0.0)
            outcomes.append(outcome)
        return outcomes


class _ScriptedProposer:
    """Hand out the next scripted harness in draw order."""

    def __init__(self, root: Path, script: list[set[str]], pass_sets: dict[str, set[str]]) -> None:
        self.root = root
        self.script = script
        self.pass_sets = pass_sets
        self.issued = 0

    async def propose(self, assignment: Draw, *, output_dir: Path) -> Proposal:
        if self.issued >= len(self.script):
            return Proposal(harness_refs_path="", status="exhausted")
        passes = self.script[self.issued]
        self.issued += 1
        refs = _write_harness(self.root, f"cand{self.issued}")
        self.pass_sets[refs] = passes
        return Proposal(harness_refs_path=refs, status="success")


def _write_harness(root: Path, name: str) -> str:
    package = root / "harnesses" / name
    package.mkdir(parents=True, exist_ok=True)
    (package / "manifest.json").write_text(
        json.dumps({"id": name, "package_type": "plugin", "version": "1.0.0"}), encoding="utf-8"
    )
    refs = root / "harnesses" / f"{name}_refs.yaml"
    refs.write_text(yaml.safe_dump({"version": 1, "harness_refs": {"solver": str(package)}}), encoding="utf-8")
    return str(refs)


def _runs(passes_by_task: dict[str, int], tasks=TASKS, runs: int = 4) -> dict[str, TaskEpisodes]:
    """``runs`` measured runs of every task, ``passes_by_task`` of them passing (0 when absent)."""
    return {task_id: TaskEpisodes(task_id, runs, passes_by_task.get(task_id, 0)) for task_id in tasks}


def _commit(tree: HarnessTree, name: str, parent_id: str, passes_by_task: dict[str, int]) -> tuple[int, Commit]:
    """A node's pass mask and its commit, whose results are its counts, as the engine freezes them."""
    runs = _runs(passes_by_task, tree.index.task_ids)
    pass_mask = stored_pass_mask(runs, tree.index, tree.config.gap_rule)
    commit = Commit.freeze(
        node_id=name,
        parent_id=parent_id,
        harness_refs_path=f"/h/{name}",
        pass_task_ids=tree.index.task_ids_of(pass_mask),
        counts=runs,
    )
    return pass_mask, commit


def _plant(tree: HarnessTree, passes_by_task: dict[str, int]) -> _Node:
    """Plant a seed whose pass set and counts both come from ``passes_by_task``."""
    pass_mask, commit = _commit(tree, "seed", "blank-root", passes_by_task)
    return tree.plant_seed("/h/seed", pass_mask, commit=commit)


def _node(tree: HarnessTree, name: str, passes_by_task: dict[str, int], *, parent_id: str) -> _Node:
    pass_mask, commit = _commit(tree, name, parent_id, passes_by_task)
    return _Node(name, f"/h/{name}", pass_mask, commit=commit)


def _candidate(candidate_id: str, derived_from_id: str, passes_by_task: dict[str, int], tasks=TASKS) -> CandidateResult:
    return CandidateResult(
        candidate_id=candidate_id,
        derived_from_id=derived_from_id,
        draw=1,
        harness_refs_path=f"/h/{candidate_id}",
        counts=_runs(passes_by_task, tasks),
    )


def _seed_and_mid(mid_commit: Commit) -> tuple[TaskIndex, HarnessTree]:
    """seed{task0} -> mid, with ``mid_commit`` as mid's frozen commit."""
    index = TaskIndex(TASKS)
    tree = HarnessTree(index, BranchingConfig())
    seed = _plant(tree, {"task0": 4})
    tree.connect_parent_child(seed, _Node("mid", "/h/mid", index.mask(["task0", "task1"]), commit=mid_commit))
    return index, tree


def _three_node_tree() -> tuple[TaskIndex, HarnessTree]:
    """seed{task0} -> mid{task0,task1} -> tip{task0,task1,task2}, each pass 4 of 4."""
    index = TaskIndex(TASKS)
    tree = HarnessTree(index, BranchingConfig())
    seed = _plant(tree, {"task0": 4})
    mid = _node(tree, "mid", {"task0": 4, "task1": 4}, parent_id="seed")
    tree.connect_parent_child(seed, mid)
    tip = _node(tree, "tip", {"task0": 4, "task1": 4, "task2": 4}, parent_id="mid")
    tree.connect_parent_child(mid, tip)
    return index, tree


async def _place(
    tree: HarnessTree,
    candidate_id: str,
    derived_from_id: str,
    passes_by_task: dict[str, int],
    config: BranchingConfig | None = None,
):
    placer = _Placer(tree, config or BranchingConfig())
    return await placer.place(_candidate(candidate_id, derived_from_id, passes_by_task, tasks=tree.index.task_ids))


def _refs_roots(refs_path: str) -> list[str]:
    return list(yaml.safe_load(Path(refs_path).read_text(encoding="utf-8"))["harness_refs"].values())


def _section_text(refs_path: str) -> str:
    (root,) = _refs_roots(refs_path)
    return "".join(path.read_text(encoding="utf-8") for path in sorted(Path(root).rglob("*.md")))


def test_the_episode_budget_counts_the_open_draws_and_stops_new_draws(tmp_path, monkeypatch):
    """The seed spends 16 episodes and draws 1 and 2 are made at once, each measuring 9.  When draw 1 is resolved
    the run has spent 25, under the budget of 30, but the open draw 2 has spent 9 more: no third draw is made."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    engine = _engine(
        BranchingConfig(max_draws=4, proposal_concurrency=2, episode_budget=30),
        _ScriptedProposer(tmp_path, [], pass_sets),
        _ScriptedRunner(pass_sets),
    )
    release = asyncio.Event()
    progress = []

    async def produce(*, assignment, ledger, **_):
        ledger.pool(_fake_episodes(assignment, 9))
        if assignment.draw == 2:
            await release.wait()
        return _rejected(assignment)

    monkeypatch.setattr(engine, "_produce_candidate", produce)

    async def on_event(event):
        if isinstance(event, EventProgress):
            progress.append(event.iteration)
            if event.iteration == 1:
                release.set()  # draw 1 is resolved and no new draw was made: let draw 2 finish

    result = _run_to_end(engine, _request(tmp_path, seed_refs), on_event=on_event)

    assert result.draws_made == 2
    assert result.episodes_spent == 16 + 9 + 9, "each draw's episodes join the run's ledger once, when it is resolved"
    assert progress == [0, 1, 2, 2], "one iteration per resolved draw"


def test_a_resumed_run_still_counts_its_open_draws_episodes_against_the_budget(tmp_path, monkeypatch):
    """As above, but the run stops once draw 1 is resolved, with 25 spent and the open draw 2 at 9.  On resume
    draw 2 measures again from nothing, and the budget counts its 9 meanwhile: no third draw, as in the run that
    never stopped."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    request = _request(tmp_path, seed_refs)
    decided = asyncio.Event()

    def engine(*, hold_draw_2):
        built = _engine(
            BranchingConfig(max_draws=4, proposal_concurrency=2, episode_budget=30),
            _ScriptedProposer(tmp_path, [], pass_sets),
            _ScriptedRunner(pass_sets),
        )

        async def produce(*, assignment, ledger, **_):
            ledger.pool(_fake_episodes(assignment, 9))
            if hold_draw_2 and assignment.draw == 2:
                await asyncio.Event().wait()
            return _rejected(assignment)

        monkeypatch.setattr(built, "_produce_candidate", produce)
        return built

    async def on_event(event):
        if isinstance(event, EventProgress) and event.iteration == 1:
            decided.set()

    async def stopped_after_draw_1():
        running = asyncio.create_task(engine(hold_draw_2=True).run(request, on_event=on_event))
        await asyncio.wait_for(decided.wait(), 30)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running

    asyncio.run(stopped_after_draw_1())
    state = yaml.safe_load((tmp_path / "run" / "tree_state.yaml").read_text(encoding="utf-8"))
    assert (state["draws_made"], state["episode_ledger"]["episode_count"]) == (2, 25)
    assert [(item["draw"], item["episodes"]) for item in state["open_draws"]] == [(2, 9)]

    result = _run_to_end(engine(hold_draw_2=False), replace_resume(request))

    assert (result.draws_made, result.episodes_spent) == (2, 16 + 9 + 9)


def test_inconclusive_episodes_are_rerun_until_each_task_is_measured(tmp_path):
    """A task short of task_episodes measured runs would stay short in the frozen record, so it is re-run (capped)."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    dataset_file = tmp_path / "dataset" / "cases.json"
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    dataset_file.write_text(
        json.dumps([{"case_id": task, "input": f"solve {task}"} for task in TASKS]), encoding="utf-8"
    )
    # task0: 2 inconclusive episodes, then real ones.  task1: never measurable.
    runner = _FlakyRunner(pass_sets, {(seed_refs, "task0"): 2, (seed_refs, "task1"): 99})
    engine = BranchTreeEngine(
        AutoCoordinatingHarnessConfig.from_dict({"evaluator": {"backend": "single_harness"}}),
        branching=BranchingConfig(max_draws=1),
        evaluator=object(),
        proposer=_ScriptedProposer(tmp_path, [], pass_sets),
        episode_runner=runner,
    )
    result = asyncio.run(
        engine.run(
            BranchEngineRequest(
                dataset_files=[str(dataset_file)],
                harness_refs_path=seed_refs,
                output_dir=str(tmp_path / "run"),
                rsi_task_id="unit",
            )
        )
    )
    state = yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))
    seed = next(node for node in state["tree"]["nodes"] if node["node_id"] == "seed")
    counts = {item["task_id"]: item for item in seed["commit"]["results"]}
    # task0 is topped up to 4 measured runs; the 2 inconclusive ones stay on record.
    assert (counts["task0"]["episodes"], counts["task0"]["passes"], counts["task0"]["errors"]) == (4, 4, 2)
    # task1 stops after task_episodes extra episodes and keeps the 0 runs it has.
    assert (counts["task1"]["episodes"], counts["task1"]["errors"]) == (0, 8)
    assert (counts["task2"]["episodes"], counts["task2"]["errors"]) == (4, 0)
    # 16 first runs, 2 re-runs for task0, 4 for task1: all count toward the budget.
    assert result.episodes_spent == 22
    # Re-runs are numbered after every run requested, so no run index is used twice.
    seed_runs = [(request.task_id, request.run_index) for request in runner.requests if request.purpose == "seed"]
    assert len(seed_runs) == len(set(seed_runs)) == 22


def test_a_seed_that_cannot_load_or_never_runs_stops_the_run(tmp_path):
    """The seed must pass what a candidate must pass to join the tree, and run on the benchmark."""
    seed_refs = _write_harness(tmp_path, "seed")
    dataset_file = tmp_path / "dataset" / "cases.json"
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    dataset_file.write_text(
        json.dumps([{"case_id": task, "input": f"solve {task}"} for task in TASKS]), encoding="utf-8"
    )

    def run(runner) -> None:
        engine = BranchTreeEngine(
            AutoCoordinatingHarnessConfig.from_dict({"evaluator": {"backend": "single_harness"}}),
            branching=BranchingConfig(max_draws=1),
            evaluator=object(),
            proposer=_ScriptedProposer(tmp_path, [], {}),
            episode_runner=runner,
        )
        request = BranchEngineRequest(
            dataset_files=[str(dataset_file)],
            harness_refs_path=seed_refs,
            output_dir=str(tmp_path / "run"),
            rsi_task_id="unit",
        )
        asyncio.run(engine.run(request))

    runner = _FlakyRunner({}, {(seed_refs, task): 99 for task in TASKS})
    with pytest.raises(RuntimeError, match="the seed harness ran no task to the end"):
        run(runner)
    assert {request.purpose for request in runner.requests} == {"seed"}, "no proposal is drawn"

    shutil.rmtree(tmp_path / "run")
    (tmp_path / "harnesses" / "seed" / "manifest.json").write_text('{"package_type": "plugin"}', encoding="utf-8")
    runner = _ScriptedRunner({})
    with pytest.raises(ValueError, match="seed harness 'solver' fails the checks every candidate must pass"):
        run(runner)
    assert runner.episodes == 0 and not (tmp_path / "run").exists(), "nothing runs and nothing is written"


def test_lineage_is_the_tree_parent_chain_root_first():
    index, tree = _three_node_tree()
    lineage = tree.lineage_of(tree.node("tip"))
    assert [commit.node_id for commit in lineage.chain] == ["seed", "mid", "tip"]
    assert (lineage.root.node_id, lineage.expected_parent.node_id) == ("seed", "tip")
    assert [commit.node_id for commit in lineage.between] == ["mid"]


def test_lineage_of_another_lineage_starts_at_its_own_root():
    index, tree = _three_node_tree()
    other = _Node("other", "/h/other", index.mask(["task1"]))
    tree.connect_parent_child(tree.blank_root, other)
    leaf = _Node("leaf", "/h/leaf", index.mask(["task1", "task2"]))
    tree.connect_parent_child(other, leaf)

    lineage = tree.lineage_of(leaf)
    assert [commit.node_id for commit in lineage.chain] == ["other", "leaf"]
    assert lineage.root.node_id == "other" and lineage.between == ()
    alone = tree.lineage_of(other)
    assert [commit.node_id for commit in alone.chain] == ["other"]
    assert alone.root == alone.expected_parent


def test_lineage_of_a_detached_node_is_an_error():
    index, tree = _three_node_tree()
    stray = _Node("stray", "/h/stray", index.mask(["task0"]))

    with pytest.raises(ValueError, match="stray is not attached"):
        tree.lineage_of(stray)


def test_commits_survive_a_restore(tmp_path):
    frozen = Commit(
        node_id="mid",
        parent_id="seed",
        harness_refs_path="/h/mid",
        pass_task_ids=("task0", "task1"),
        results=(TaskEpisodes(task_id="task1", episodes=8, passes=8),),
        diff_path=str(tmp_path / "change.diff"),
        derived_from_id="seed",
        hypothesis="- The agent stops early.",
        explanation="Adds a lesson.",
    )
    index, tree = _seed_and_mid(frozen)
    # The commit is frozen like the pass set: its results are the node's counts.
    with pytest.raises(AttributeError):
        tree.node("mid").commit = None
    restored = HarnessTree(index, BranchingConfig())
    restored.restore(tree.to_state())
    assert restored.node("mid").commit == frozen


def _write_items(
    root: Path,
    name: str,
    sections: dict[str, str],
    skill_files: dict[str, str],
    priorities: dict[str, int] | None = None,
) -> str:
    """A harness package whose section files sit in a folder of their own, under a manifest that lists them."""
    package = root / "harnesses" / name
    entries = []
    for section, text in sections.items():
        (package / "prompt_sections" / "layout").mkdir(parents=True, exist_ok=True)
        (package / "prompt_sections" / "layout" / f"{section}.md").write_text(text, encoding="utf-8")
        entries.append(
            {"file": f"prompt_sections/layout/{section}.md", "priority": (priorities or {}).get(section, 30)}
        )
    for path, text in skill_files.items():
        (package / "skills" / "skill_a" / path).parent.mkdir(parents=True, exist_ok=True)
        (package / "skills" / "skill_a" / path).write_text(text, encoding="utf-8")
    manifest = {"id": name, "package_type": "plugin", "prompt_sections": entries, "skills": ["skills/skill_a"]}
    (package / "manifest.json").write_text(json.dumps(manifest, indent=4), encoding="utf-8")
    refs = root / "harnesses" / f"{name}_refs.yaml"
    refs.write_text(yaml.safe_dump({"version": 1, "harness_refs": {"solver": str(package)}}), encoding="utf-8")
    return str(refs)


def test_package_diff_lists_only_the_harness_files_that_changed_under_their_virtual_paths(tmp_path):
    skill = {"SKILL.md": "---\nname: skill_a\ndescription: d\n---\nDo a.\n", "notes/a.md": "same\n"}
    parent = _write_items(tmp_path, "parent", {"base": "old\n", "same": "same\n"}, skill)
    candidate = _write_items(
        tmp_path,
        "candidate",
        {"base": "new\n", "same": "same\n", "extra": "extra\n"},
        {**skill, "notes/a.md": "changed\n"},
        priorities={"extra": 15},
    )
    # Files that belong to no item.
    candidate_package = tmp_path / "harnesses" / "candidate"
    (candidate_package / "notes.txt").write_text("loose\n", encoding="utf-8")
    (candidate_package / "prompt_sections" / "layout" / "unlisted.md").write_text("loose\n", encoding="utf-8")

    path = _package_diff(parent, candidate, parent_id="p", candidate_id="c", output=tmp_path / "change.diff")

    text = Path(path).read_text(encoding="utf-8")
    assert "--- p/prompt_sections/base.md (priority 30)\n+++ c/prompt_sections/base.md (priority 30)\n" in text
    assert "--- /dev/null\n+++ c/prompt_sections/extra.md (priority 15)\n" in text
    assert "+++ c/skills/skill_a/notes/a.md\n" in text
    assert "same.md" not in text and "SKILL.md" not in text, "an unchanged file is not listed"
    assert "manifest" not in text and "layout" not in text, "neither the manifest nor the package's layout shows"
    assert "loose" not in text and "unlisted" not in text, "a file that belongs to no item does not show"


def test_package_diff_shows_a_sections_new_priority_in_its_headers(tmp_path):
    skill = {"SKILL.md": "---\nname: skill_a\ndescription: d\n---\nDo a.\n"}
    parent = _write_items(tmp_path, "parent", {"base": "same\n"}, skill, priorities={"base": 30})
    candidate = _write_items(tmp_path, "candidate", {"base": "same\n"}, skill, priorities={"base": 50})

    path = _package_diff(parent, candidate, parent_id="p", candidate_id="c", output=tmp_path / "change.diff")

    assert Path(path).read_text(encoding="utf-8") == (
        "--- p/prompt_sections/base.md (priority 30)\n+++ c/prompt_sections/base.md (priority 50)\n"
    )


def test_three_open_draws_end_to_end(tmp_path, monkeypatch):
    """Three draws open at once from the start tree (Blank root + seed): draw, propose, measure, place, held-out check.

    The seed passes task0.  It is the only node, so all three draws are made from it before any is placed, and
    the three scripted candidates cover the three ways a placement can end:

    * c1 passes task0, task1: gains task1, loses nothing -> live child of the seed.
    * c2 passes task1, task2, task3: loses task0 -> climbs to the Blank root, passes the
      gate (a pass set of 3 against the seed's 1: net +2) -> live, new lineage.
    * c3 passes task0 only: gains nothing (with require_gain) -> climbs to the Blank root,
      fails the gate (net 0) -> on the tree, but dead.
    """
    seed_refs = _write_harness(tmp_path, "seed")
    # One table for both fakes: the proposer adds each candidate's pass set to it.
    # Held-out tasks are in it too, but only the held-out check ever runs them.
    pass_sets = {seed_refs: {"task0", "held0"}}
    dataset_file = tmp_path / "dataset" / "cases.json"
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    dataset_file.write_text(
        json.dumps([{"case_id": task, "input": f"solve {task}"} for task in TASKS]), encoding="utf-8"
    )
    held_out_file = _write_held_out(tmp_path, HELD_OUT)
    runner = _ScriptedRunner(pass_sets)
    saved = _saved_states(monkeypatch)
    engine = BranchTreeEngine(
        AutoCoordinatingHarnessConfig.from_dict({"evaluator": {"backend": "single_harness"}}),
        branching=BranchingConfig(max_draws=3, proposal_concurrency=3, random_seed=10, require_gain=True),
        evaluator=object(),
        proposer=_ScriptedProposer(
            tmp_path, [{"task0", "task1", "held0"}, {"task1", "task2", "task3"}, {"task0", "held0"}], pass_sets
        ),
        episode_runner=runner,
    )
    result = asyncio.run(
        engine.run(
            BranchEngineRequest(
                dataset_files=[str(dataset_file)],
                harness_refs_path=seed_refs,
                output_dir=str(tmp_path / "run"),
                rsi_task_id="unit",
                held_out_dataset_files=[str(held_out_file)],
            )
        )
    )
    state = yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))
    placements = {item["candidate_id"]: item for item in state["placements"]}

    assert state["status"] == "completed"
    assert result.draws_made == 3
    first_turn = next(saved_state for saved_state in saved if saved_state["open_draws"])
    assert [item["draw"] for item in first_turn["open_draws"]] == [1, 2, 3], "all three are open together"
    assert [node["node_id"] for node in first_turn["tree"]["nodes"]] == ["seed"]
    assert state["rejected_candidates"] == []
    # WRS: the Blank root has weight 0, so all three draws are the seed.
    assert {item["derived_from_id"] for item in placements.values()} == {"seed"}

    c1, c2, c3 = (placements[f"c000{i}"] for i in (1, 2, 3))
    assert (c1["placed_under_id"], c1["dead"], c1["climbed"]) == ("seed", False, False)
    assert c1["reason"] == "candidate_improved_derived_from_node"
    assert c1["pass_task_ids"] == ["task0", "task1"]  # its own passes only

    assert (c2["placed_under_id"], c2["dead"], c2["climbed"]) == ("blank-root", False, True)
    assert c2["reason"] == "candidate_started_new_lineage"
    assert c2["pass_task_ids"] == ["task1", "task2", "task3"]
    assert c2["blank_root_gate"]["net_passes"] == 2

    assert (c3["placed_under_id"], c3["dead"]) == ("blank-root", True)
    assert c3["reason"] == "blank_root_gate_net_passes_below_threshold"

    # Stored pass sets match the placements, and the seed's never changed.
    nodes = {node["node_id"]: node for node in state["tree"]["nodes"]}
    # Each node's counts are saved once, in its commit.
    assert all(len(node["commit"]["results"]) == 4 for node in nodes.values())
    assert nodes["seed"]["pass_task_ids"] == ["task0"]
    assert {node_id: nodes[node_id]["parent_id"] for node_id in placements} == {
        "c0001": "seed",
        "c0002": "blank-root",
        "c0003": "blank-root",
    }

    # Each draw of the seed got one of its three 0/4 tasks as its focus task;
    # with random_seed 10, the weight cut after each draw gave every draw a different one.
    assert [placements[f"c000{i}"]["focus_task_ids"] for i in (1, 2, 3)] == [["task3"], ["task2"], ["task1"]]

    # Episodes, task_episodes = 4, and placement runs none of its own:
    #   seed: 4 tasks x 4                                                       = 16
    #   a candidate runs its focus task 4 times and every other task once, plus
    #   3 more runs where that run differs from the seed's count (triage):
    #     c1 (focus task3): task3 4, task1 1+3 (now passes), task0 1, task2 1  = 10
    #     c2 (focus task2): task2 4, task0 1+3 (now fails), task3 1+3, task1 1+3 = 16
    #     c3 (focus task1): task1 4, task0 1, task2 1, task3 1                 =  7
    assert result.episodes_spent == 49
    # Held-out check: seed, c1 and c2 (c3 is dead) x 2 held-out tasks x 4 runs, outside the gap rule's ledger.
    check = state["held_out_check"]
    assert check["entrant_node_ids"] == ["seed", "c0002", "c0001"], "the seed, then the largest pass set first"
    assert runner.episodes == 49 + 3 * 2 * 4
    assert check["held_out_task_ids"] == list(HELD_OUT)
    # Held out, the seed and c1 pass held0 (1/2), c2 nothing (0/2).  Training, per task against the seed
    # (task0 task1 task2 task3): c1 0 +1 0 0, c2 -1 +1 +1 +1, so c1 gains 0.25 there and c2 0.5.  With beta 0.25,
    # 4 training and 2 held-out tasks: c1 (0.25*4*0.25 + 2*0) / 3 = +1/12, c2 (0.5*4*0.25 + 2*-0.5) / 3 = -1/6.
    assert check["held_out_scores"] == {"seed": 0.5, "c0001": 0.5, "c0002": 0.0}
    assert check["training_gains"] == {"seed": 0.0, "c0001": 0.25, "c0002": 0.5}
    assert check["held_out_gains"] == {"seed": 0.0, "c0001": 0.0, "c0002": -0.5}
    assert check["gains"]["c0001"] == pytest.approx(1 / 12)
    assert check["gains"]["c0002"] == pytest.approx(-1 / 6)
    assert result.result_node_id == "c0001"
    assert result.best_score == 0.5, "the result's held-out pass rate"
    assert check["held_out_episodes"]["c0001"]["held0"] == {"task_id": "held0", "episodes": 4, "passes": 4, "errors": 0}


def test_a_placement_saved_twice_shares_no_list_so_the_saved_state_has_no_yaml_aliases():
    gains = ["a"]
    placement = Placement(
        candidate_id="c0001",
        derived_from_id="seed",
        placed_under_id="seed",
        node_id="c0001",
        pass_task_ids=("a",),
        dead=False,
        reason="gain",
        climbed=False,
        lineage_root_id="seed",
        comparisons=({"node_id": "seed", "gains": gains, "losses": [], "equal": []},),
        blank_root_gate={"gains": gains},
    )

    # tree_state.yaml holds each placement twice: in its node and in the run's placements list.
    text = yaml.safe_dump({"node": placement.to_state(), "placements": [placement.to_state()]})

    assert "&id" not in text and "*id" not in text, text


def _dataset(tmp_path: Path) -> Path:
    dataset_file = tmp_path / "dataset" / "cases.json"
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    cases = [{"case_id": task, "input": f"solve {task}"} for task in TASKS]
    dataset_file.write_text(json.dumps(cases), encoding="utf-8")
    return dataset_file


def _engine(branching: BranchingConfig, proposer, runner) -> BranchTreeEngine:
    return BranchTreeEngine(
        AutoCoordinatingHarnessConfig.from_dict({"evaluator": {"backend": "single_harness"}}),
        branching=branching,
        evaluator=object(),
        proposer=proposer,
        episode_runner=runner,
    )


def _request(tmp_path: Path, seed_refs: str) -> BranchEngineRequest:
    return BranchEngineRequest(
        dataset_files=[str(_dataset(tmp_path))],
        harness_refs_path=seed_refs,
        output_dir=str(tmp_path / "run"),
        rsi_task_id="unit",
    )


def _run_to_end(engine: BranchTreeEngine, request: BranchEngineRequest, on_event=None):
    """The engine's run, failed after 60 s rather than hanging when a draw is never resolved."""
    return asyncio.run(asyncio.wait_for(engine.run(request, on_event=on_event), 60))


def _saved_states(monkeypatch) -> list[dict]:
    """Every tree_state.yaml the engine writes from now on, copied as it was written."""
    saved = []
    real_write = engine_module._write_yaml_atomic

    def spy(path, payload):
        if path.name == "tree_state.yaml":
            saved.append(copy.deepcopy(payload))
        real_write(path, payload)

    monkeypatch.setattr(engine_module, "_write_yaml_atomic", spy)
    return saved


def _fake_episodes(assignment: Draw, count: int) -> list[EpisodeOutcome]:
    """``count`` failed runs of task1 by the draw's candidate, for a fake ``_produce_candidate``."""
    return [
        EpisodeOutcome(
            harness_refs_path=f"/h/{assignment.candidate_id}",
            task_id="task1",
            run_index=run,
            status="failed",
            passed=False,
            inconclusive=False,
            score=0.0,
            node_ref=assignment.node_ref,
        )
        for run in range(1, count + 1)
    ]


def _rejected(assignment: Draw) -> RejectedCandidate:
    return RejectedCandidate(
        candidate_id=assignment.candidate_id, derived_from_id=assignment.node_id, draw=assignment.draw, reason="x"
    )


def test_the_first_draw_comes_after_the_last_seed_rerun_of_each_task(tmp_path):
    """The first draw reads the seed's counts, and those are frozen at placement (invariant 1)."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    reached, release = asyncio.Event(), asyncio.Event()

    class HeldRerun(_FlakyRunner):
        async def run(self, requests):
            if any(request.task_id == "task1" and request.run_index == 5 for request in requests):
                reached.set()
                await release.wait()
            return await super().run(requests)

    proposer = _ScriptedProposer(tmp_path, [{"task0", "task2"}], pass_sets)
    engine = _engine(
        BranchingConfig(max_draws=1),
        proposer,
        HeldRerun(pass_sets, {(seed_refs, "task1"): 1}),
    )

    async def scenario():
        running = asyncio.create_task(engine.run(_request(tmp_path, seed_refs)))
        await asyncio.wait_for(reached.wait(), 30)
        for _ in range(200):
            await asyncio.sleep(0)
        assert proposer.issued == 0, "no draw before the seed's last re-run is back"
        release.set()
        await running
        assert proposer.issued == 1

    asyncio.run(scenario())


def test_a_candidate_whose_every_episode_errored_is_refused_and_not_placed(tmp_path):
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}

    class EveryCandidateEpisodeErrors(_ScriptedRunner):
        async def run(self, requests):
            return [
                outcome
                if outcome.harness_refs_path == seed_refs
                else replace(outcome, status="error", passed=False, inconclusive=True, score=None, error="sandbox died")
                for outcome in await super().run(requests)
            ]

    engine = _engine(
        BranchingConfig(max_draws=1),
        _ScriptedProposer(tmp_path, [{"task0", "task2"}], pass_sets),
        EveryCandidateEpisodeErrors(pass_sets),
    )

    result = asyncio.run(engine.run(_request(tmp_path, seed_refs)))

    state = yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))
    assert state["status"] == "completed" and state["placements"] == []
    assert [(item["reason"], item["detail"]) for item in state["rejected_candidates"]] == [
        ("no_measurement", "sandbox died")
    ]
    assert result.result_node_id == "seed"


def test_each_draw_is_saved_when_it_is_made_and_again_when_it_is_resolved(tmp_path, monkeypatch):
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    saved = _saved_states(monkeypatch)
    state_path = tmp_path / "run" / "tree_state.yaml"
    node_events = []

    async def on_event(event):
        node = getattr(event, "node", None)
        if node is not None:
            on_disk = yaml.safe_load(state_path.read_text(encoding="utf-8"))["tree"] or {}
            node_events.append((node.node_id, node.node_id in [item["node_id"] for item in on_disk.get("nodes", [])]))

    engine = _engine(
        BranchingConfig(max_draws=2, proposal_concurrency=1),
        _ScriptedProposer(tmp_path, [{"task0", "task1"}], pass_sets),  # the second draw is refused
        _ScriptedRunner(pass_sets),
    )

    _run_to_end(engine, _request(tmp_path, seed_refs), on_event=on_event)

    turns = []
    for state in saved:
        turn = (
            state["draws_made"],
            [item["draw"] for item in state["open_draws"]],
            [node["node_id"] for node in (state["tree"] or {}).get("nodes", [])],
            len(state["rejected_candidates"]),
        )
        if not turns or turns[-1] != turn:
            turns.append(turn)
    assert turns == [
        (0, [], [], 0),
        (1, [1], ["seed"], 0),  # draw 1 is saved before it starts
        (2, [2], ["seed", "c0001"], 0),  # c0001 placed, and draw 2 made in its place
        (2, [], ["seed", "c0001"], 1),  # draw 2 refused; no draw left
    ]
    first_draw = next(state for state in saved if state["open_draws"])
    (seed,) = first_draw["tree"]["nodes"]
    assert sum(seed["focus_picks"].values()) == len(first_draw["open_draws"][0]["focus_task_ids"]), (
        "the draw's focus tasks are counted in the tree saved with it"
    )
    assert "&id" not in yaml.safe_dump(saved[-1]), "the state holds no shared list"
    # The seed's event comes as it is planted, before its first save; a candidate's after the save that holds it.
    assert node_events == [("seed", False), ("c0001", True)]


def test_each_draw_finds_every_node_placed_before_it_in_the_research_database(tmp_path):
    """The database is refilled after each placement, before the next draw starts: a draw's proposer and its
    subagents see every node the tree had when the draw was made."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    run_dir = tmp_path / "run"
    database = TaskDatabase(tmp_path / "proposer_db")
    seen = []

    class LookingProposer(_ScriptedProposer):
        async def propose(self, assignment, *, output_dir):
            seen.append([row[0] for row in database.conn.execute("SELECT nodeID FROM Nodes ORDER BY rowid;")])
            return await super().propose(assignment, output_dir=output_dir)

    async def on_event(event):
        await database.sync_on_progress(event, run_dir=run_dir)

    script = [{"task0", "task1"}, {"task0", "task1", "task2"}, {"task0", "task3"}]
    engine = _engine(
        BranchingConfig(max_draws=3, proposal_concurrency=1),
        LookingProposer(tmp_path, script, pass_sets),
        _ScriptedRunner(pass_sets),
    )

    asyncio.run(engine.run(_request(tmp_path, seed_refs), on_event=on_event))

    assert seen == [["seed"], ["seed", "c0001"], ["seed", "c0001", "c0002"]]


def test_a_stopped_run_keeps_its_placements_and_a_resume_finishes_its_open_draws(tmp_path, monkeypatch):
    """Draws 1 and 2 are open at once.  The run stops after placing c0001, while draw 2 has measured all but
    task3.  The saved ledger holds none of draw 2's episodes, so a resume measures draw 2 again from nothing,
    with the same id, derived-from node and focus tasks, and pools every episode once."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    request = _request(tmp_path, seed_refs)
    state_path = tmp_path / "run" / "tree_state.yaml"
    branching = BranchingConfig(max_draws=2, proposal_concurrency=2, focus_split=1)
    script = [{"task0", "task1"}, {"task0", "task2"}]

    class RecordingProposer(_ScriptedProposer):
        def __init__(self, issued):
            super().__init__(tmp_path, script, pass_sets)
            self.issued = issued
            self.draws = []

        async def propose(self, assignment, *, output_dir):
            self.draws.append((assignment.candidate_id, assignment.node_id, assignment.focus_task_ids))
            return await super().propose(assignment, output_dir=output_dir)

    class Task3OfCand2NeverEnds(_ScriptedRunner):
        """cand2's task3 never comes back, and cand1's waits until cand2's other three tasks are measured."""

        def __init__(self):
            super().__init__(pass_sets)
            self.cand2_batches = 0
            self.cand2_measured = asyncio.Event()

        async def run(self, requests):
            first = requests[0]
            if "cand2" in first.harness_refs_path:
                if first.task_id == "task3":
                    await asyncio.Event().wait()
                outcomes = await super().run(requests)
                self.cand2_batches += 1
                if self.cand2_batches == 3:
                    self.cand2_measured.set()
                return outcomes
            if "cand1" in first.harness_refs_path and first.task_id == "task3":
                await self.cand2_measured.wait()
            return await super().run(requests)

    first_proposer, first_runner = RecordingProposer(0), Task3OfCand2NeverEnds()

    async def stopped_midway():
        running = asyncio.create_task(_engine(branching, first_proposer, first_runner).run(request))
        for _ in range(2000):
            await asyncio.sleep(0.005)
            if state_path.is_file() and yaml.safe_load(state_path.read_text(encoding="utf-8"))["placements"]:
                break
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert asyncio.all_tasks() == {asyncio.current_task()}, "the stop cancelled every open draw"

    asyncio.run(stopped_midway())

    state = yaml.safe_load(state_path.read_text(encoding="utf-8"))
    assert state["status"] == "terminated" and state["draws_made"] == 2
    assert [node["node_id"] for node in state["tree"]["nodes"]] == ["seed", "c0001"]
    (open_draw,) = state["open_draws"]
    assert (open_draw["draw"], open_draw["node_id"]) == (2, "seed")
    # task0 once (triage keeps the seed's count), task1 and task2 four times each: measured, but not saved.
    assert first_runner.episodes - state["episode_ledger"]["episode_count"] == 1 + 4 + 4

    resumed_proposer, resumed_runner = RecordingProposer(1), _ScriptedRunner(pass_sets)
    saved = _saved_states(monkeypatch)
    result = _run_to_end(_engine(branching, resumed_proposer, resumed_runner), replace_resume(request))

    assert resumed_proposer.draws == [first_proposer.draws[1]], "draw 2 again, as it was made, and no new draw"
    # saved[0] is the resume's "running" save; saved[1], the draw loop's first, starts from the stopped state.
    assert (saved[1]["tree"], saved[1]["open_draws"]) == (state["tree"], state["open_draws"])
    final = yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))
    assert final["status"] == "completed" and final["open_draws"] == [] and result.draws_made == 2
    assert [item["candidate_id"] for item in final["placements"]] == ["c0001", "c0002"]
    assert result.episodes_spent == state["episode_ledger"]["episode_count"] + resumed_runner.episodes


def test_a_stop_right_after_a_placement_saves_a_state_that_resumes_without_doubles(tmp_path, monkeypatch):
    """A Ctrl-C can land between a draw's placement and the next save (here, inside resolve_draw).  The saved
    state must still show the draw open and unplaced, so the resume places it once, not twice."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    request = _request(tmp_path, seed_refs)
    real_resolve = HarnessTree.resolve_draw

    def stop_once(tree, node_id):
        monkeypatch.setattr(HarnessTree, "resolve_draw", real_resolve)
        asyncio.current_task().cancel()
        real_resolve(tree, node_id)

    def engine():
        return _engine(
            BranchingConfig(max_draws=1),
            _ScriptedProposer(tmp_path, [{"task0", "task1"}], pass_sets),
            _ScriptedRunner(pass_sets),
        )

    monkeypatch.setattr(HarnessTree, "resolve_draw", stop_once)
    with pytest.raises(asyncio.CancelledError):
        _run_to_end(engine(), request)
    state = yaml.safe_load((tmp_path / "run" / "tree_state.yaml").read_text(encoding="utf-8"))
    assert (state["status"], state["placements"], [item["draw"] for item in state["open_draws"]]) == (
        "terminated",
        [],
        [1],
    )

    result = _run_to_end(engine(), replace_resume(request))

    final = yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))
    assert [item["candidate_id"] for item in final["placements"]] == ["c0001"]


def test_each_measured_candidate_is_handed_to_the_proposer_for_its_digests_before_it_is_placed(tmp_path):
    """The last step of a draw: the candidate's own runs go to the proposer's digesters, live or dead, and a draw
    whose proposal was refused has none.  Draw 1 is placed live, draw 2 dead, draw 3 is refused."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    state_path = tmp_path / "run" / "tree_state.yaml"
    handed = []

    class DigestingProposer(_ScriptedProposer):
        async def digest_candidate(self, candidate):
            saved = yaml.safe_load(state_path.read_text(encoding="utf-8"))["tree"]["nodes"]
            placed = candidate.node_id in [node["node_id"] for node in saved]
            handed.append((candidate.node_id, candidate.focus_task_ids, placed))

    proposer = DigestingProposer(tmp_path, [{"task0", "task1"}, {"task0"}], pass_sets)
    branching = BranchingConfig(max_draws=3, proposal_concurrency=1, focus_split=1, require_gain=True)
    engine = _engine(branching, proposer, _ScriptedRunner(pass_sets))

    result = _run_to_end(engine, _request(tmp_path, seed_refs))

    state = yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))
    assert [(item["candidate_id"], item["dead"]) for item in state["placements"]] == [("c0001", False), ("c0002", True)]
    assert [item["candidate_id"] for item in state["rejected_candidates"]] == ["c0003"]
    assert [(node_id, placed) for node_id, _, placed in handed] == [("c0001", False), ("c0002", False)]
    assert list(handed[0][1]) == state["placements"][0]["focus_task_ids"], "with the tasks the draw aimed at"


def test_a_slot_waits_while_no_node_can_be_drawn_and_is_filled_once_a_draw_is_resolved(tmp_path):
    """c0001 passes every task, so it has no focus task and is never drawn, but as a live node with no child it
    holds the fewest children at 0.  The seed, with c0001 and one open draw, is then at priority 0: one draw at a
    time, and the free slot waits for it instead of ending the run."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    engine = _engine(
        BranchingConfig(max_draws=4, proposal_concurrency=2, require_gain=True),
        _ScriptedProposer(tmp_path, [set(TASKS), {"task0"}, {"task0"}, {"task0"}], pass_sets),
        _ScriptedRunner(pass_sets),
    )

    result = asyncio.run(engine.run(_request(tmp_path, seed_refs)))

    state = yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))
    assert result.draws_made == 4
    assert [item["derived_from_id"] for item in state["placements"]] == ["seed"] * 4
    assert sorted(item["dead"] for item in state["placements"]) == [False, True, True, True]


def test_the_wave_settings_are_refused_with_the_draw_settings_of_the_same_run():
    for key in ("wave_size", "max_waves", "stall_wave_limit"):
        with pytest.raises(ValueError, match="max_draws: .* stall_draw_limit: .* proposal_concurrency: "):
            BranchingConfig.from_dict({key: 2})
    # The old smoke block: 4 waves of 2, the default stall limit of 3 waves, and 4 proposal workers.
    with pytest.raises(ValueError, match="max_draws: 8, stall_draw_limit: 6 and proposal_concurrency: 2$"):
        BranchingConfig.from_dict({"wave_size": 2, "max_waves": 4, "proposal_concurrency": 4})


def test_a_fresh_run_is_refused_in_a_folder_that_holds_a_run(tmp_path):
    """It would take back the old run's candidates by id, drawn from other parents, and read its database."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}

    def build():
        return _engine(
            BranchingConfig(max_draws=1), _ScriptedProposer(tmp_path, [], pass_sets), _ScriptedRunner(pass_sets)
        )

    _run_to_end(build(), _request(tmp_path, seed_refs))
    with pytest.raises(ValueError, match="already holds a run"):
        _run_to_end(build(), _request(tmp_path, seed_refs))


def test_the_requests_max_draws_overrides_the_config_and_is_checked(tmp_path):
    for wrong in (0, True):
        with pytest.raises(ValueError, match="max_draws"):
            replace(_request(tmp_path, "unused"), max_draws=wrong)
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    engine = _engine(
        BranchingConfig(max_draws=5, proposal_concurrency=1),
        _ScriptedProposer(tmp_path, [{"task0", "task1"}] * 5, pass_sets),
        _ScriptedRunner(pass_sets),
    )

    result = _run_to_end(engine, replace(_request(tmp_path, seed_refs), max_draws=2))

    assert result.draws_made == 2


@pytest.mark.parametrize("error", [RuntimeError("the proposer crashed"), asyncio.CancelledError()])
def test_a_draw_that_raises_is_rejected_and_the_run_goes_on(tmp_path, error):
    """Any error inside a draw, a cancel that leaked out of the proposer included, rejects that draw only."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}

    class FirstDrawRaises(_ScriptedProposer):
        async def propose(self, assignment, *, output_dir):
            if assignment.draw == 1:
                raise error
            return await super().propose(assignment, output_dir=output_dir)

    engine = _engine(
        BranchingConfig(max_draws=2, proposal_concurrency=1),
        FirstDrawRaises(tmp_path, [{"task0", "task1"}], pass_sets),
        _ScriptedRunner(pass_sets),
    )

    result = _run_to_end(engine, _request(tmp_path, seed_refs))

    state = yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))
    assert [(item["candidate_id"], item["reason"], item["detail"]) for item in state["rejected_candidates"]] == [
        ("c0001", "candidate_production_error", str(error) or type(error).__name__)
    ]
    assert [item["candidate_id"] for item in state["placements"]] == ["c0002"]


def test_a_draw_placed_before_an_older_one_changes_nothing_and_its_slot_is_refilled_at_once(tmp_path, monkeypatch):
    """The climb example: C (c0001) is drawn from the seed and still measuring when D (c0002), drawn after it, is
    placed under the seed.  D's slot gets draw 3 while C still runs: C's episodes wait for draw 3's proposal, so
    a loop that waited for C first would hang.  C is then compared from the seed, the node it was drawn from, as
    if D were not there, and D's parent and commit stay as they were saved."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    third_draw = asyncio.Event()
    saved = _saved_states(monkeypatch)

    class ThirdDrawSeen(_ScriptedProposer):
        async def propose(self, assignment, *, output_dir):
            if assignment.draw == 3:
                third_draw.set()
            return await super().propose(assignment, output_dir=output_dir)

    class CWaitsForTheThirdDraw(_ScriptedRunner):
        async def run(self, requests):
            if "cand1" in requests[0].harness_refs_path:
                await third_draw.wait()
            return await super().run(requests)

    engine = _engine(
        BranchingConfig(max_draws=3, proposal_concurrency=2),
        ThirdDrawSeen(tmp_path, [{"task0", "task1"}, {"task0", "task2"}, {"task0", "task3"}], pass_sets),
        CWaitsForTheThirdDraw(pass_sets),
    )

    result = _run_to_end(engine, _request(tmp_path, seed_refs))

    state = yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))
    order = [item["candidate_id"] for item in state["placements"]]
    assert order.index("c0002") < order.index("c0001")
    c = state["placements"][order.index("c0001")]
    assert (c["derived_from_id"], c["placed_under_id"], c["climbed"]) == ("seed", "seed", False)
    assert [item["node_id"] for item in c["comparisons"]] == ["seed"]
    d_when_saved = next(
        node
        for saved_state in saved
        for node in (saved_state["tree"] or {}).get("nodes", [])
        if node["node_id"] == "c0002"
    )
    d_at_the_end = next(node for node in state["tree"]["nodes"] if node["node_id"] == "c0002")
    assert (d_at_the_end["parent_id"], d_at_the_end["commit"]) == (d_when_saved["parent_id"], d_when_saved["commit"])


def test_rejected_draws_count_toward_the_stall_limit_and_each_placement_is_sent_once(tmp_path):
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    node_events = []

    async def on_event(event):
        node = getattr(event, "node", None)
        if node is not None:
            node_events.append(node.node_id)

    engine = _engine(
        BranchingConfig(max_draws=6, stall_draw_limit=2, proposal_concurrency=1),
        _ScriptedProposer(tmp_path, [{"task0", "task1"}], pass_sets),  # one live candidate, then every draw is refused
        _ScriptedRunner(pass_sets),
    )

    result = _run_to_end(engine, _request(tmp_path, seed_refs), on_event=on_event)

    assert result.draws_made == 3
    assert node_events == ["seed", "c0001"]


def test_a_live_node_from_a_draw_still_open_lifts_the_stall(tmp_path):
    """Draw 1 joins dead, which reaches the stall limit of 1, so no new draw is made.  Draw 2, still open, then
    joins live: the stall is over and the free slots are filled again."""
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    first_resolved = asyncio.Event()

    class SecondWaitsForTheFirst(_ScriptedRunner):
        async def run(self, requests):
            if "cand2" in requests[0].harness_refs_path:
                await first_resolved.wait()
            return await super().run(requests)

    async def on_event(event):
        if isinstance(event, EventProgress) and event.iteration == 1:
            first_resolved.set()

    engine = _engine(
        BranchingConfig(max_draws=4, stall_draw_limit=1, proposal_concurrency=2, require_gain=True),
        _ScriptedProposer(tmp_path, [{"task0"}, {"task0", "task1"}], pass_sets),
        SecondWaitsForTheFirst(pass_sets),
    )

    result = _run_to_end(engine, _request(tmp_path, seed_refs), on_event=on_event)

    state = yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))
    placements = {item["candidate_id"]: item for item in state["placements"]}
    assert (placements["c0001"]["dead"], placements["c0001"]["reason"]) == (
        True,
        "blank_root_gate_net_passes_below_threshold",
    ), "draw 1 must join dead, or the run never stalls"
    assert placements["c0002"]["dead"] is False
    assert result.draws_made == 4


def test_growth_ends_when_no_node_can_be_drawn_and_none_is_open(tmp_path):
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: set(TASKS)}  # the seed passes every task: it has no focus task, so it is never drawn
    proposer = _ScriptedProposer(tmp_path, [{"task0"}], pass_sets)
    engine = _engine(BranchingConfig(max_draws=4), proposer, _ScriptedRunner(pass_sets))

    result = _run_to_end(engine, _request(tmp_path, seed_refs))

    assert (result.draws_made, proposer.issued) == (0, 0)
    assert yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))["status"] == "completed"


def test_merging_a_draws_ledger_pools_its_runs_and_counts_its_episodes():
    def outcome(harness, task_id, run, passed):
        return EpisodeOutcome(
            harness_refs_path=harness,
            task_id=task_id,
            run_index=run,
            status="passed" if passed else "failed",
            passed=passed,
            inconclusive=False,
            score=float(passed),
            node_ref="x",
        )

    run, draw = EpisodeLedger(), EpisodeLedger()
    run.pool([outcome("/h/a", "task0", 1, True)])
    draw.pool([outcome("/h/a", "task0", 2, False), outcome("/h/b", "task1", 1, True)])
    run.merge(draw)

    assert run.episode_count == 3
    assert run.snapshot("/h/a") == {"task0": TaskEpisodes("task0", 2, 1)}
    assert run.snapshot("/h/b") == {"task1": TaskEpisodes("task1", 1, 1)}


def test_a_state_saved_by_another_engine_version_is_refused_on_resume(tmp_path):
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    request = _request(tmp_path, seed_refs)

    def build():
        return _engine(
            BranchingConfig(max_draws=1), _ScriptedProposer(tmp_path, [], pass_sets), _ScriptedRunner(pass_sets)
        )

    result = asyncio.run(build().run(request))
    state_path = Path(result.state_path)
    state = yaml.safe_load(state_path.read_text(encoding="utf-8"))
    # Version 5 is the one whose Blank-root gate netted episodes passed: its trees must not resume under this gate.
    state["version"] = 5
    state_path.write_text(yaml.safe_dump(state), encoding="utf-8")
    with pytest.raises(ValueError, match="engine version 5"):
        asyncio.run(build().run(replace_resume(request)))


def test_a_seed_with_rerun_limit_zero_keeps_what_it_has_and_plants(tmp_path):
    seed_refs = _write_harness(tmp_path, "seed")
    pass_sets = {seed_refs: {"task0"}}
    runner = _FlakyRunner(pass_sets, {(seed_refs, "task1"): 4})
    proposer = _ScriptedProposer(tmp_path, [{"task0", "task2"}], pass_sets)
    engine = _engine(
        BranchingConfig(max_draws=1, rerun_limit=0),
        proposer,
        runner,
    )

    result = asyncio.run(engine.run(_request(tmp_path, seed_refs)))

    seed_runs = [r for r in runner.requests if r.purpose == "seed" and r.task_id == "task1"]
    assert [r.run_index for r in seed_runs] == [1, 2, 3, 4], "no re-run of an errored seed episode"
    state = yaml.safe_load(Path(result.state_path).read_text(encoding="utf-8"))
    seed = next(node for node in state["tree"]["nodes"] if node["node_id"] == "seed")
    task1 = next(item for item in seed["commit"]["results"] if item["task_id"] == "task1")
    assert (task1["episodes"], task1["errors"]) == (0, 4), "the seed keeps what it has"
    assert proposer.issued == 1, "and later draws use it"


def test_nodes_are_numbered_in_the_order_they_are_placed_and_keep_it_through_a_restore():
    """Placement order, not draw order: the draw 5 candidate placed first gets 1."""
    config = BranchingConfig()
    tree = HarnessTree(TaskIndex(TASKS), config)
    _plant(tree, {"task0": 4})
    placer = _Placer(tree, config)
    late = replace(_candidate("c0005", "seed", {"task0": 4, "task1": 4}), draw=5)
    early = replace(_candidate("c0002", "seed", {"task0": 4, "task2": 4}), draw=2)
    asyncio.run(placer.place(late))
    asyncio.run(placer.place(early))

    assert [tree.node(node_id).placed for node_id in ("seed", "c0005", "c0002")] == [0, 1, 2]

    restored = HarnessTree(TaskIndex(TASKS), config)
    restored.restore(tree.to_state())
    assert [restored.node(node_id).placed for node_id in ("seed", "c0005", "c0002")] == [0, 1, 2]
    assert restored.next_placement() == 3, "A resumed run goes on after the last number given"
