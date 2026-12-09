# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The Wallace orchestrator end to end on a small world (``tests.support.wallace_search``): seed, concurrent draws,
triage, placement by the Filter, the held-out pick, and a resume from the last committed search decision."""

import json
import os
import subprocess
import sys
from collections import Counter

import pytest
import yaml

from corsi.kernel.assembly import create_run, resume_run
from corsi.kernel.recipe import load_recipe
from corsi.substrate.storage.snapshot_store import FileRules, SnapshotStore
from library.algorithms.wallace.orchestrator import _WallaceRun

COMPONENTS = "tests.support.wallace_search"


@pytest.fixture
def wallace_recipe(recipe_config, tmp_path):
    seed = tmp_path / "seed"
    # A LiteAgent package, as Wallace reads a harness, beside the level the Target answers with.
    (seed / "agent.yaml").write_text("prompts:\n  system: prompts/system.md\ntools: []\n")
    (seed / "prompts").mkdir()
    (seed / "prompts" / "system.md").write_text("Reach the level the task names.\n")
    (seed / "level.txt").write_text("1\n")
    recipe_config["target"] = dict(
        source="seed",
        include=["level.txt", "agent.yaml", "prompts/**"],
        exclude=[],
        adapter=dict(module=COMPONENTS, name="Target"),
    )
    recipe_config["scope"] = dict(editable=["level.txt"], readonly=["agent.yaml", "prompts/**"], no_access=[])
    recipe_config["evaluation"]["benchmark"] = dict(module=COMPONENTS, name="Benchmark", config=dict(log="prepare.log"))
    recipe_config["orchestrator"] = dict(
        use="wallace",
        config=dict(
            metric="score",
            branching=dict(
                max_draws=4,
                proposal_concurrency=2,
                episode_workers=4,
                stall_draw_limit=0,
                held_out_top_k=2,
                held_out_episodes=1,
                gap_rule=dict(task_episodes=2, gain_gap=1, pass_threshold=2),
            ),
        ),
        operators=dict(
            diagnose=dict(module=COMPONENTS, name="Diagnose", config={}),
            optimize=dict(module=COMPONENTS, name="Optimize", config={}),
        ),
    )
    recipe_config["loop"]["max_attempts"] = 4
    # 2 draws and 4 episodes at a time, as the branching block asks for.
    recipe_config["loop"]["concurrency"] = dict(max_operator_calls=6, max_active_workers=4)
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe_config))
    return load_recipe(path)


def _events(run_dir):
    return [json.loads(line)["event"] for line in (run_dir / "archive.jsonl").read_text().splitlines()]


def _level(run_dir, snapshot_id):
    store = SnapshotStore(run_dir, FileRules(lambda _: True, "test"))
    return int(store.load(snapshot_id).files["level.txt"].content.decode())


def _logical(key):
    """A search's work key (``search:run:<n>:wallace:work:<n>:<key>``) -> the key the orchestrator gave the work."""
    return key.split(":work:", 1)[1].split(":", 1)[1] if ":work:" in key else key


def _keys(events):
    """The run's recorded facts (``runtime_recorded``): their journal keys."""
    return {
        event["metadata"]["key"]
        for event in events
        if event["kind"] == "runtime_recorded" and "key" in event.get("metadata", {})
    }


def _finished_calls(keys):
    return {key.removeprefix("call:").removesuffix(":terminal") for key in keys if key.endswith(":terminal")}


def _evaluated(events):
    """The evaluations recorded (``evaluation_recorded``): an episode's ``ep:...`` key, a held-out round's."""
    return [_logical(event.get("evaluation_id", "")) for event in events if event["kind"] == "evaluation_recorded"]


def test_a_wallace_run_grows_the_tree_and_selects_the_held_out_result(wallace_recipe, tmp_path):
    run_dir = tmp_path / "run"
    with create_run(wallace_recipe, run_dir=run_dir) as run:
        result = run.run()

    events = _events(run_dir)
    assert result["reason"] == "draw_limit"
    terminals = {e["attempt_id"]: e for e in events if e["kind"] == "attempt_finished"}
    assert sorted(terminals) == ["draw-1", "draw-2", "draw-3", "draw-4"], "Every draw is an attempt with an end"
    statuses = Counter(e["status"] for e in terminals.values())
    assert statuses["search_decided"] >= 2, "Each live candidate is committed as one of the search's decisions"
    # Draws 1 and 2 are both drawn from the seed, the only node, and both write level 2: one is a duplicate.
    # Later draws raise the level by two and write a new harness, so at least two candidates go live.
    assert statuses["no_change"] >= 1 and any("duplicate" in e["reason"] for e in terminals.values())
    # The result: the live node with the highest level, picked on the held-out tasks; the seed is level 1.
    selected = result["selected_version"]
    live = [e["candidate"]["snapshot_id"] for e in terminals.values() if e["status"] == "search_decided"]
    assert selected in live and _level(run_dir, selected) == max(_level(run_dir, s) for s in live)
    # The selection is the search's, and its evidence is a held-out round of the selected candidate's own attempt.
    chosen = terminals[result["selected_search"]["attempt_id"]]
    evidence = [_logical(ref["evaluation_id"]) for ref in chosen["search_decision"]["candidate_evaluations"]]
    assert chosen["candidate"]["snapshot_id"] == selected
    assert _logical(result["selected_search"]["evaluation"]["evaluation_id"]).startswith("heldout:")
    assert any(key.startswith("ep:") for key in evidence) and any(key.startswith("heldout:") for key in evidence)
    # Every call ran once; triage gave the candidates' non-focus tasks a first episode only when it sufficed.
    assert all(key.endswith(":start:0") for key in _keys(events) if ":start:" in key)
    keys = [_logical(e.get("evaluation_id", "")) for e in events if e["kind"] == "evaluation_recorded"]
    assert sum(key.startswith("ep:seed:") for key in keys) == 8, "The seed runs 4 tasks twice"
    assert sum(key.startswith("heldout:") for key in keys) >= 2, "The seed and its rivals run the held-out tasks"


@pytest.mark.parametrize("decisions", [3, 20], ids=["planting-the-seed", "growing"])
def test_a_killed_wallace_run_goes_on_from_its_last_committed_decision(
    wallace_recipe, tmp_path, monkeypatch, decisions
):
    results = []
    finish = _WallaceRun._finish

    def keep_the_result(self):
        results.append((self._stable_state(), self.final))
        return finish(self)

    monkeypatch.setattr(_WallaceRun, "_finish", keep_the_result)
    with create_run(wallace_recipe, run_dir=tmp_path / "whole") as run:
        whole = run.run()

    # The run's process is killed right after a search decision: while the seed's episodes are out (3), or in the
    # middle of growth, with draws open (20).
    run_dir = tmp_path / "run"
    killed = subprocess.run(
        [sys.executable, "-m", COMPONENTS, str(tmp_path / "recipe.yaml"), str(run_dir), str(decisions)],
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert killed.returncode == 82, killed.stderr
    before = _keys(_events(run_dir))
    evaluated = _evaluated(_events(run_dir))

    restored = []
    restore = _WallaceRun._restore

    def check_the_restored_state(self, packed):
        restore(self, packed)
        restored.append((self.search.index, self._save() == packed))

    monkeypatch.setattr(_WallaceRun, "_restore", check_the_restored_state)
    with resume_run(run_dir) as run:
        result = run.run()

    events = _events(run_dir)
    finished = _finished_calls(before)
    restarted = {key.rsplit(":start:", 1)[0] for key in _keys(events) - before if ":start:" in key}
    ((index, same),) = restored
    assert index == decisions and same, "The resumed run goes on from the state its last decision committed"
    assert result["reason"] == "draw_limit" and result["selected_version"] == whole["selected_version"]
    assert not restarted & finished, "No call that had ended runs again"
    since = Counter(_evaluated(events)) - Counter(evaluated)
    assert evaluated and not set(since) & set(evaluated), "No episode that had ended runs again"
    assert (decisions == 3) == (not finished), "The seed's run is killed before any call ended, growth's after some"
    assert sorted(e["attempt_id"] for e in events if e["kind"] == "attempt_finished") == [
        "draw-1",
        "draw-2",
        "draw-3",
        "draw-4",
    ]
    whole_result, resumed_result = results
    # As the run records it (``wallace:result``): in JSON, where a tuple of the settings is a list.
    assert json.loads(json.dumps(resumed_result)) == json.loads(json.dumps(whole_result)), (
        "The resumed run decides as the whole run did"
    )
