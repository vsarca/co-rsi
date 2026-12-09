# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Focus draws and triage (upgrade_proposal_slopfree.md, sections 1.1 and 2.1).

Runners, proposers and models are doubles: nothing here runs a model or a sandbox.
"""

import asyncio
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import yaml

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit, TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig, PlacementRules
from library.algorithms.wallace.operators._shared.wallace.ingredient.placement import _Placer
from library.algorithms.wallace.operators._shared.wallace.ingredient.run_state import (
    BranchEngineRequest,
    _request_fingerprint,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import (
    EpisodeLedger,
    GapRuleConfig,
    TaskIndex,
    stored_pass_mask,
    triage_checkpoint,
    triage_keeps,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw, HarnessTree
from tests.unit_tests.library.algorithms.wallace._wallace_upgrade_helpers import (
    CountingRunner,
    add_node,
    assignment_for,
    draws_in_a_row,
    make_engine,
    make_tree,
    produce_candidate,
)

# -- the triage rule ------------------------------------------------------------


def _triage(parent: int, results: tuple[bool, ...], config: GapRuleConfig) -> tuple[list[int], bool]:
    """The checkpoints a task is judged at, given C's runs in order, and whether C keeps B's count."""
    parent_runs = TaskEpisodes("task", config.task_episodes, parent)
    checkpoints = []
    checkpoint = triage_checkpoint(parent_runs, 0, 0, config)
    while checkpoint < config.task_episodes:
        checkpoints.append(checkpoint)
        passes = sum(results[:checkpoint])
        if triage_keeps(parent_runs, passes, checkpoint, config):
            return checkpoints, True
        checkpoint = triage_checkpoint(parent_runs, passes, checkpoint, config)
    return checkpoints, False


P, F = True, False

# B's passes of 4, C's runs in order, the checkpoints C is judged at, and whether it keeps B's count.
TABLE = [
    (0, (F,), [1], True),
    (0, (P,), [1], False),
    (4, (P,), [1], True),
    (4, (F,), [1], False),
    (3, (P,), [1], True),
    (3, (F, P), [1, 2], True),
    (3, (F, F), [1, 2], False),
    (1, (F,), [1], True),
    (1, (P, F), [1, 2], True),
    (1, (P, P), [1, 2], False),
    (2, (P, F), [2], True),
    (2, (F, P), [2], True),
    (2, (P, P), [2], False),
    (2, (F, F), [2], False),
]


@pytest.mark.parametrize(("parent", "results", "checkpoints", "keeps"), TABLE)
def test_triage_with_four_episodes_follows_the_table(parent, results, checkpoints, keeps):
    assert _triage(parent, results, GapRuleConfig()) == (checkpoints, keeps)


def test_triage_checkpoints_double_until_task_episodes():
    config = GapRuleConfig(task_episodes=16, gain_gap=2, pass_threshold=12)
    # Against B's 8/16, 1 run is never within 0.25 of 0.5, so it is skipped. C passing every run is
    # judged at 2, 4 and 8 runs, and then runs all 16.
    assert _triage(8, (P,) * 16, config) == ([2, 4, 8], False)
    assert _triage(8, (P, P, P, F, F, F, F, F), config) == ([2, 4], True)
    # Against B's 16/16, a failed first run is judged again at 4 runs (3/4 is close), then at 8.
    assert _triage(16, (F, P, P, F, P, P, P, P), config) == ([1, 4, 8], True)


def test_a_checkpoint_c_cannot_keep_at_is_skipped():
    config = GapRuleConfig()
    parent = TaskEpisodes("task", 4, 2)
    # At 1 run the rate is 0 or 1, never within 0.25 of 0.5: the first checkpoint is 2 runs.
    assert triage_checkpoint(parent, 0, 0, config) == 2
    # After 0/2 against 4/4 no pass count at a checkpoint below 4 can be close: run all 4.
    assert triage_checkpoint(TaskEpisodes("task", 4, 4), 0, 1, config) == 4


def test_the_tolerance_is_exact_at_its_edge_and_can_be_set():
    parent = TaskEpisodes("task", 4, 3)
    assert triage_keeps(parent, 1, 1, GapRuleConfig())  # |1 - 0.75| is exactly 0.25
    assert not triage_keeps(parent, 1, 1, GapRuleConfig(triage_tolerance=0.2))
    assert triage_keeps(TaskEpisodes("task", 10, 8), 3, 5, GapRuleConfig(task_episodes=10, triage_tolerance=0.2))
    assert GapRuleConfig.from_dict({"triage_tolerance": 0.1}).triage_tolerance == 0.1
    for wrong in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="triage_tolerance"):
            GapRuleConfig(triage_tolerance=wrong)


def test_a_zero_tolerance_keeps_b_only_on_the_same_rate():
    config = GapRuleConfig(triage_tolerance=0)
    assert _triage(4, (P,), config) == ([1], True)
    assert _triage(2, (P, F), config) == ([2], True)
    assert _triage(3, (P, P), config) == ([], False), "no checkpoint below 4 can show exactly 3/4"


def test_a_run_with_no_result_counts_as_a_failed_run():
    config = GapRuleConfig()
    # No run measured: 0 passes at the checkpoint of 1. Against B's 4/4 that differs ...
    assert not triage_keeps(TaskEpisodes("task", 4, 4), 0, 1, config)
    # ... against B's 0/4 it does not.
    assert triage_keeps(TaskEpisodes("task", 4, 0), 0, 1, config)


def test_a_triaged_task_that_never_gives_a_result_is_capped_and_counts_as_failed(tmp_path):
    tree = make_tree({"focus": 0, "triage": 4})
    runner = CountingRunner(counts={"/h/candidate": {"focus": 4}}, inconclusive={("/h/candidate", "triage")})
    candidate, _ = asyncio.run(produce_candidate(tree, assignment_for(tree, focus=("focus",)), runner, tmp_path))
    triaged = [request.run_index for request in runner.requests if request.task_id == "triage"]
    # 1 first run and 4 re-runs; a missing run differs from 4/4, so 3 more: twice task_episodes in all.
    assert triaged == list(range(1, 9))
    counted = candidate.counts["triage"]
    assert (counted.episodes, counted.passes, counted.errors) == (0, 0, 8)


def test_with_two_runs_per_task_a_task_at_one_of_two_is_measured_in_full(tmp_path):
    # With 2 runs per task, its first runs would be both runs, so C records its own count.
    config = BranchingConfig(gap_rule=GapRuleConfig(task_episodes=2, gain_gap=2, pass_threshold=2))
    tree = _seed_tree({"focus": 0, "half": 1}, config)
    runner = CountingRunner(patterns={"focus": (True, True), "half": (False, False)})
    candidate, _ = asyncio.run(produce_candidate(tree, assignment_for(tree, focus=("focus",)), runner, tmp_path))
    assert sum(request.task_id == "half" for request in runner.requests) == 2
    assert (candidate.counts["half"].episodes, candidate.counts["half"].passes) == (2, 0)


def test_a_kept_task_keeps_the_runs_its_count_came_from(tmp_path):
    tree = make_tree({"focus": 0, "kept": 4, "changed": 4})
    parent_refs = {task: _eval_ref(tmp_path / "seed" / task, task) for task in tree.index.task_ids}
    assignment = replace(assignment_for(tree, focus=("focus",)), episode_eval_ref_paths=tuple(parent_refs.values()))
    runner = _FileRunner(patterns={"focus": (True,) * 4, "kept": (True,) * 4, "changed": (False,) * 4})
    candidate, _ = asyncio.run(produce_candidate(tree, assignment, runner, tmp_path / "run"))
    refs: dict[str, list[str]] = {}
    for path in candidate.eval_ref_paths:
        refs.setdefault(_task_of(path), []).append(path)
    # The kept task's count is backed by B's run; C's own first run of it is not counted ...
    assert refs["kept"] == [parent_refs["kept"]]
    assert (candidate.counts["kept"].episodes, candidate.counts["kept"].passes) == (4, 4)
    # Tasks C measured are backed by its own runs: 4 focus runs, and 1 + 3 after a first run failed.
    assert len(refs["focus"]) == len(refs["changed"]) == 4
    assert parent_refs["focus"] not in refs["focus"] and parent_refs["changed"] not in refs["changed"]
    assert candidate.counts["changed"].passes == 0
    # ... but C's proposer evidence is only C's own runs, that first run included.
    assert sorted(_task_of(path) for path in candidate.own_eval_ref_paths) == ["changed"] * 4 + ["focus"] * 4 + ["kept"]
    assert not set(parent_refs.values()) & set(candidate.own_eval_ref_paths)


def test_a_run_with_no_result_is_never_the_proposers_evidence(tmp_path):
    tree = make_tree({"focus": 0, "broken": 0})
    runner = _FileRunner(patterns={"focus": (True,) * 4}, inconclusive={("/h/candidate", "broken")})
    candidate, _ = asyncio.run(produce_candidate(tree, assignment_for(tree, focus=("focus",)), runner, tmp_path))
    # broken never gives a result, so it keeps B's 0/4, and none of its runs is evidence.
    assert candidate.counts["broken"] == tree.seed.counts["broken"]
    assert sorted(_task_of(path) for path in candidate.own_eval_ref_paths) == ["focus"] * 4


def test_a_drawn_node_shows_its_own_runs_and_an_older_saved_node_its_counted_runs(tmp_path):
    tree = make_tree({"t": 0})
    tree.seed.eval_ref_paths = ("/runs/older/t/r001/eval_ref.yaml",)  # behind a copied count
    tree.seed.own_eval_ref_paths = ("/runs/seed/t/r001/eval_ref.yaml",)
    (draw,) = draws_in_a_row(tree, 1, 0)
    engine = make_engine(tree.config)
    evidence = SimpleNamespace(for_harness=AsyncMock(return_value=""))
    asyncio.run(
        engine._produce_candidate(
            assignment=draw,
            proposer=engine._injected_proposer,
            episode_runner=CountingRunner(),
            ledger=EpisodeLedger(),
            evidence=evidence,
            index=tree.index,
            output_dir=tmp_path,
            on_event=None,
        )
    )
    assert evidence.for_harness.await_args.kwargs["episode_eval_ref_paths"] == tree.seed.own_eval_ref_paths
    restored = HarnessTree(tree.index, tree.config)
    restored.restore(yaml.safe_load(yaml.safe_dump(tree.to_state())))
    assert restored.seed.own_eval_ref_paths == tree.seed.own_eval_ref_paths
    # A tree saved before own runs were kept falls back to the counted runs, also after it is saved again.
    state = tree.to_state()
    for record in state["nodes"]:
        del record["own_eval_ref_paths"]
    for _ in range(2):
        older = HarnessTree(tree.index, tree.config)
        older.restore(yaml.safe_load(yaml.safe_dump(state)))
        state = older.to_state()
    (draw,) = draws_in_a_row(older, 1, 0)
    assert draw.evidence_eval_ref_paths == ("/runs/older/t/r001/eval_ref.yaml",)


def test_a_placed_candidate_is_drawn_with_its_own_runs_after_a_saved_tree(tmp_path):
    tree = make_tree({"focus": 0, "kept": 0})
    runner = _FileRunner(patterns={"focus": (True,) * 4, "kept": (False,)})
    candidate, _ = asyncio.run(produce_candidate(tree, assignment_for(tree, focus=("focus",)), runner, tmp_path))
    asyncio.run(_Placer(tree, tree.config).place(candidate))
    restored = HarnessTree(tree.index, tree.config)
    restored.restore(yaml.safe_load(yaml.safe_dump(tree.to_state())))
    draws = draws_in_a_row(restored, 20, 0)
    (draw, *_) = [draw for draw in draws if draw.node_id == candidate.candidate_id]
    # kept's count is the seed's, but the draw is shown the candidate's own first run of it.
    assert draw.evidence_eval_ref_paths == candidate.own_eval_ref_paths
    assert "kept" in {_task_of(path) for path in draw.evidence_eval_ref_paths}


def test_the_seed_keeps_its_own_runs_but_not_the_ones_that_gave_no_result(tmp_path):
    tree = HarnessTree(TaskIndex(["ok", "broken"]), BranchingConfig())
    runner = _FileRunner(patterns={"ok": (True,) * 4}, inconclusive={("/h/seed", "broken")})
    seed = asyncio.run(
        make_engine(tree.config)._plant_seed(
            tree=tree,
            ledger=EpisodeLedger(),
            episode_runner=runner,
            source_refs="/h/seed",
            index=tree.index,
            output_dir=tmp_path,
            on_event=None,
        )
    )
    assert sorted(_task_of(path) for path in seed.own_eval_ref_paths) == ["ok"] * 4
    assert "broken" in {_task_of(path) for path in seed.eval_ref_paths}


# -- the focus draw -------------------------------------------------------------


@pytest.mark.parametrize(
    ("focus_tasks", "split", "size"),
    # 21 / 1.4 is just over 15 in floats; the group is still 15.
    [(7, 3, 3), (6, 3, 2), (2, 3, 1), (1, 3, 1), (5, 1, 5), (5, 2.5, 2), (21, 1.4, 15)],
)
def test_a_draws_focus_tasks_are_one_qth_of_the_failed_tasks_rounded_up(focus_tasks, split, size):
    config = BranchingConfig(focus_split=split, max_focus_tasks=focus_tasks)  # the cap out of the way
    tree = _seed_tree({**{f"task{i}": 0 for i in range(focus_tasks)}, "solved": 4}, config)
    (draw,) = draws_in_a_row(tree, 1, 0)
    assert len(draw.focus_task_ids) == size
    assert "solved" not in draw.focus_task_ids


def test_a_draw_has_at_most_max_focus_tasks_and_the_next_draws_get_the_rest():
    tree = _seed_tree({f"task{i}": 0 for i in range(24)})  # a third of 24 is 8, over the default cap of 5
    draws = draws_in_a_row(tree, 2, 0)
    assert [len(draw.focus_task_ids) for draw in draws] == [5, 5]
    assert sum(tree.seed.focus_picks.values()) == 10, "every pick is recorded, so later draws favour the others"


def test_each_pick_divides_a_tasks_weight_by_ten_and_the_next_draw_sees_it(monkeypatch):
    tree = _seed_tree({"a": 0, "b": 0, "c": 0})  # groups of 1
    generator = _FirstTasksGenerator()
    monkeypatch.setattr(np.random, "default_rng", lambda seed: generator)
    first, second = draws_in_a_row(tree, 2, 0)
    assert first.focus_task_ids == second.focus_task_ids == ("a",)
    # Equal chances at first; for the second draw, a's weight is a tenth of the others'.
    assert generator.chances == [[1 / 3, 1 / 3, 1 / 3], [0.1 / 2.1, 1 / 2.1, 1 / 2.1]]
    assert tree.seed.focus_picks == {"a": 2}


@pytest.mark.parametrize(
    ("picks", "chances"),
    [
        # Two picks are a hundredth, one a tenth.
        ({"a": 2, "c": 1}, [0.01 / 1.11, 1 / 1.11, 0.1 / 1.11]),
        # Counted from the least-picked task: 400 and 401 picks are 1 and a tenth, not both tiny.
        ({"a": 400, "b": 401, "c": 400}, [1 / 2.1, 0.1 / 2.1, 1 / 2.1]),
    ],
)
def test_a_tasks_weight_is_a_tenth_per_pick_counted_from_the_least_picked(monkeypatch, picks, chances):
    tree = _seed_tree({"a": 0, "b": 0, "c": 0})
    tree.seed.focus_picks.update(picks)
    generator = _FirstTasksGenerator()
    monkeypatch.setattr(np.random, "default_rng", lambda seed: generator)
    draws_in_a_row(tree, 1, 0)
    assert generator.chances == [chances]


def test_a_drawn_node_uses_its_own_counts_and_weights():
    # The seed fails t and passes u; x, below it, the other way round.
    tree = make_tree({"t": 0, "u": 4})
    x = add_node(tree, "x", {"t": 4, "u": 0})
    draws = draws_in_a_row(tree, 30, 0)
    assert {draw.node_id for draw in draws} == {"seed", "x"}
    assert all(draw.focus_task_ids == {"seed": ("t",), "x": ("u",)}[draw.node_id] for draw in draws)
    # Each node keeps its own pick counts.
    assert tree.seed.focus_picks == {"t": sum(draw.node_id == "seed" for draw in draws)}
    assert x.focus_picks == {"u": sum(draw.node_id == "x" for draw in draws)}


def test_a_drawn_nodes_chances_come_from_its_own_picks(monkeypatch):
    tree = make_tree({"a": 0, "b": 0})
    add_node(tree, "x", {"a": 0, "b": 0})
    tree.seed.focus_picks["a"] = 3
    generator = _FirstTasksGenerator()
    monkeypatch.setattr(np.random, "default_rng", lambda seed: generator)
    draws = draws_in_a_row(tree, 10, 0)
    first = {}
    for draw, chances in zip(draws, generator.chances, strict=True):
        first.setdefault(draw.node_id, chances)
    # The seed's three picks of a cut only the seed's weight; x has no picks yet.
    assert first == {"seed": [0.001 / 1.001, 1 / 1.001], "x": [0.5, 0.5]}


def test_triage_compares_with_the_drawn_node_not_the_root_of_its_lineage(tmp_path):
    tree = make_tree({"t": 0, "u": 4})
    x = add_node(tree, "x", {"t": 4, "u": 0})
    assignment = Draw(
        draw=1,
        node_id="x",
        harness_refs_path=x.harness_refs_path,
        focus_task_ids=("u",),
        priority=1.0,
        lineage=tree.lineage_of(x),
    )
    runner = CountingRunner(patterns={"t": (True,) * 4, "u": (False,) * 4})
    candidate, _ = asyncio.run(produce_candidate(tree, assignment, runner, tmp_path))
    # t passes as x does (4/4): one run, and C keeps x's count. Against the seed's 0/4 it would be run in full.
    assert sum(request.task_id == "t" for request in runner.requests) == 1
    assert candidate.counts["t"] == x.counts["t"]


def test_weights_never_underflow_to_zero():
    tree = _seed_tree({"a": 0, "b": 0}, BranchingConfig(focus_split=1))  # groups of 2
    tree.seed.focus_picks["a"] = 5_000
    (draw,) = draws_in_a_row(tree, 1, 0)
    assert draw.focus_task_ids == ("a", "b")


def test_a_node_with_no_focus_task_is_never_drawn():
    """No task can gain on such a node, so a draw of it would have no task to aim at."""
    tree = make_tree({"mostly": 3, "always": 4})
    assert tree.priorities()["seed"] > 0
    assert tree.draw_node(random.Random(0), draw=1) is None
    add_node(tree, "x", {"mostly": 0, "always": 4})
    assert [draw.node_id for draw in draws_in_a_row(tree, 2)] == ["x", "x"]


def test_focus_picks_survive_a_saved_tree():
    tree = _seed_tree({f"task{i}": 0 for i in range(9)})
    draws_in_a_row(tree, 2, 1)
    restored = HarnessTree(tree.index, tree.config)
    restored.restore(yaml.safe_load(yaml.safe_dump(tree.to_state())))
    assert restored.seed.focus_picks == tree.seed.focus_picks
    resumed = [draw.focus_task_ids for draw in draws_in_a_row(restored, 2, 2)]
    assert resumed == [draw.focus_task_ids for draw in draws_in_a_row(tree, 2, 2)]


def test_a_restored_tree_draws_the_parents_the_live_tree_would():
    """Nodes join in the order their candidates finish; a restored tree holds them in another order."""
    tree = make_tree({"a": 4, "b": 0, "c": 0})
    # c0002 finished first, so it joined first.
    add_node(tree, "c0002", {"a": 4, "c": 4})
    add_node(tree, "c0001", {"a": 4, "b": 4})
    restored = HarnessTree(tree.index, tree.config)
    restored.restore(tree.to_state())
    for seed in range(20):
        live = [(draw.node_id, draw.focus_task_ids) for draw in draws_in_a_row(tree, 2, seed)]
        again = [(draw.node_id, draw.focus_task_ids) for draw in draws_in_a_row(restored, 2, seed)]
        assert live == again


def test_the_held_out_check_breaks_ties_by_node_id(tmp_path):
    tree = make_tree({"a": 4, "b": 0})
    add_node(tree, "c0002", {"a": 4, "b": 4})
    add_node(tree, "c0001", {"a": 4, "b": 4})
    engine = make_engine(replace(tree.config, held_out_top_k=1))
    runner = CountingRunner(counts={"/h/c0001": {"h": 4}, "/h/seed": {"h": 4}})
    check = asyncio.run(
        engine._held_out_check(tree=tree, episode_runner=runner, held_out_task_ids=["h"], output_dir=tmp_path)
    )
    assert check["entrant_node_ids"] == ["seed", "c0001"]


# -- the setting ----------------------------------------------------------------


def test_focus_split_and_max_focus_tasks_are_read_checked_and_must_match_on_resume(tmp_path):
    assert BranchingConfig.from_dict({}).focus_split == 3
    assert BranchingConfig.from_dict({"focus_split": 2}).focus_split == 2
    for wrong in (0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="focus_split"):
            BranchingConfig(focus_split=wrong)
    assert BranchingConfig.from_dict({}).max_focus_tasks == 5
    assert BranchingConfig.from_dict({"max_focus_tasks": 2}).max_focus_tasks == 2
    with pytest.raises(ValueError, match="max_focus_tasks"):
        BranchingConfig(max_focus_tasks=0)
    assert BranchingConfig.from_dict({}).rerun_limit is None
    assert BranchingConfig.from_dict({"rerun_limit": 0}).rerun_limit == 0
    with pytest.raises(ValueError, match="rerun_limit"):
        BranchingConfig(rerun_limit=-1)
    dataset = tmp_path / "cases.json"
    dataset.write_text("[]", encoding="utf-8")
    request = BranchEngineRequest(dataset_files=[str(dataset)], harness_refs_path="/h/seed", output_dir=str(tmp_path))

    def fingerprint(**branching):
        return _request_fingerprint(
            request, "/h/seed", branching=BranchingConfig(**branching), task_backend="iterative"
        )

    assert fingerprint(focus_split=3) != fingerprint(focus_split=2)
    assert fingerprint(max_focus_tasks=5) != fingerprint(max_focus_tasks=4)
    assert fingerprint(rerun_limit=1) != fingerprint(rerun_limit=2)
    assert fingerprint(blank_root_net_passes=2) != fingerprint(blank_root_net_passes=3)


def test_the_placement_settings_default_to_the_net_pass_gate_with_no_loss_limit_and_no_required_gain():
    """Since 2026-11-16: on MATH500, candidates with many more passes died for losing two tasks to the seed."""
    default = BranchingConfig.from_dict({})
    assert (default.blank_root_net_passes, default.enforce_loss_limit, default.require_gain) == (2, False, False)
    read = BranchingConfig.from_dict({"blank_root_net_passes": 5, "enforce_loss_limit": True, "require_gain": True})
    assert (read.blank_root_net_passes, read.enforce_loss_limit, read.require_gain) == (5, True, True)


def test_the_placement_rules_are_read_off_the_settings_and_every_draw_carries_them():
    """One value for the gate, the draw and the prompt; the loss budget is None unless the limit is enforced."""
    assert BranchingConfig().placement_rules == PlacementRules(
        task_episodes=4, pass_threshold=3, gain_gap=2, require_gain=False, net_passes=2, loss_budget=None
    )
    config = BranchingConfig(
        blank_root_net_passes=3,
        blank_root_loss_budget=2,
        enforce_loss_limit=True,
        require_gain=True,
        gap_rule=GapRuleConfig(task_episodes=6, gain_gap=3, pass_threshold=5),
    )
    assert config.placement_rules == PlacementRules(
        task_episodes=6, pass_threshold=5, gain_gap=3, require_gain=True, net_passes=3, loss_budget=2
    )
    tree = _seed_tree({"a": 0, "b": 0}, config)
    assert tree.draw_node(random.Random(0), draw=1).rules == config.placement_rules


# -- helpers --------------------------------------------------------------------


def _seed_tree(counts: dict[str, int], config: BranchingConfig | None = None) -> HarnessTree:
    """A tree holding only a seed with these passes, out of the config's task_episodes."""
    config = config or BranchingConfig()
    index = TaskIndex(counts)
    tree = HarnessTree(index, config)
    runs = {task: TaskEpisodes(task, config.gap_rule.task_episodes, passes) for task, passes in counts.items()}
    mask = stored_pass_mask(runs, index, config.gap_rule)
    tree.plant_seed(
        "/h/seed",
        mask,
        commit=Commit.freeze(
            node_id="seed",
            parent_id="blank-root",
            harness_refs_path="/h/seed",
            pass_task_ids=index.task_ids_of(mask),
            counts=runs,
        ),
    )
    return tree


class _FirstTasksGenerator:
    """Stands in for numpy's generator: records each draw's chances and picks the first ``size`` tasks."""

    def __init__(self) -> None:
        self.chances: list[list[float]] = []

    def choice(self, count, *, size, replace, p):
        assert replace is False and len(p) == count
        self.chances.append(pytest.approx(list(p)))
        return np.arange(size)


class _FileRunner(CountingRunner):
    """``CountingRunner`` that writes each episode's eval_ref, as the real runners do."""

    async def run(self, requests):
        outcomes = await super().run(requests)
        written = []
        for request, outcome in zip(requests, outcomes, strict=True):
            directory = Path(request.output_dir) / f"r{request.run_index:03d}"
            written.append(replace(outcome, eval_ref_path=_eval_ref(directory, request.task_id)))
        return written


def _eval_ref(directory: Path, task_id: str) -> str:
    path = directory / "eval_ref.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"cases": [{"case_id": task_id}]}), encoding="utf-8")
    return str(path)


def _task_of(eval_ref_path: str) -> str:
    return yaml.safe_load(Path(eval_ref_path).read_text(encoding="utf-8"))["cases"][0]["case_id"]
