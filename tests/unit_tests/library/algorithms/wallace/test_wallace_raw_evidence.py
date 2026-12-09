# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The digesters' input (``digester_core/raw_evidence.py``): a node's runs by task, as folder paths.

No model and no engine: small run folders under ``tmp_path``.
"""

import asyncio
from pathlib import Path

import pytest
import yaml

from library.algorithms.wallace.operators._shared.wallace.digester_core.raw_evidence import (
    RawEpisode,
    RawEvidenceReader,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw


def _run(root: Path, task_ids: list[str], run: str, extra: dict[str, bytes] | None = None) -> str:
    """One run folder: an eval_ref.yaml naming ``task_ids`` and a few files. Returns the eval_ref path."""
    run_dir = root / "_".join(task_ids) / run
    files = {
        "cases/c001/result.json": b'{"status": "ok"}',
        "cases/c001/trace.json": b"{}",
        "verifier/eval.sh": b"# the hidden tests",
        **(extra or {}),
    }
    for relative, data in files.items():
        (run_dir / relative).parent.mkdir(parents=True, exist_ok=True)
        (run_dir / relative).write_bytes(data)
    eval_ref = run_dir / "eval_ref.yaml"
    eval_ref.write_text(yaml.safe_dump({"cases": [{"case_id": task_id} for task_id in task_ids]}), encoding="utf-8")
    return str(eval_ref)


def _assignment(own, episode=()):
    return Draw(
        draw=1,
        node_id="B",
        harness_refs_path="",
        focus_task_ids=(),
        priority=1.0,
        episode_eval_ref_paths=tuple(episode),
        own_eval_ref_paths=None if own is None else tuple(own),
    )


def _read(assignment, **kwargs):
    return asyncio.run(RawEvidenceReader().read(assignment, **kwargs))


def test_each_run_is_listed_by_task_then_run_and_only_its_eval_ref_is_read(tmp_path, monkeypatch):
    a2 = _run(tmp_path, ["a"], "r002")
    a1 = _run(tmp_path, ["a"], "r001")
    b1 = _run(tmp_path, ["b"], "r001")
    opened: list[str] = []
    real_open = Path.open

    def spy(self, *args, **kwargs):  # read_text and read_bytes open through Path.open too
        opened.append(self.name)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)

    raw = _read(_assignment([a2, b1, a1]))

    assert raw.node_id == "B"
    assert list(raw.tasks) == ["a", "b"]
    assert raw.tasks["a"].episodes == (
        RawEpisode(episode_dir=str(Path(a1).parent), eval_ref_path=a1),
        RawEpisode(episode_dir=str(Path(a2).parent), eval_ref_path=a2),
    ), "Runs come in r001, r002 order"
    assert sorted(opened) == ["eval_ref.yaml"] * 3, "Nothing else in a run folder is opened, the hidden tests least"


def test_only_the_asked_tasks_are_read_and_a_task_with_no_run_is_left_out(tmp_path):
    a1 = _run(tmp_path, ["a"], "r001")
    b1 = _run(tmp_path, ["b"], "r001")

    raw = _read(_assignment([a1, b1]), task_ids=["b", "never-run"])

    assert list(raw.tasks) == ["b"]
    assert [run.eval_ref_path for run in raw.tasks["b"].episodes] == [b1]


def test_a_run_that_lists_two_tasks_appears_under_each(tmp_path):
    both = _run(tmp_path, ["a", "b"], "r001")

    raw = _read(_assignment([both]))

    assert raw.tasks["a"].episodes == raw.tasks["b"].episodes
    assert raw.tasks["a"].episodes[0].eval_ref_path == both


def test_the_node_s_own_runs_are_read_and_its_counted_runs_only_when_own_runs_were_not_recorded(tmp_path):
    own = _run(tmp_path, ["a"], "r001")
    counted_elsewhere = _run(tmp_path, ["a"], "r002")

    raw = _read(_assignment([own], episode=[own, counted_elsewhere]))
    older_tree = _read(_assignment(None, episode=[own, counted_elsewhere]))

    assert [run.eval_ref_path for run in raw.tasks["a"].episodes] == [own]
    assert [run.eval_ref_path for run in older_tree.tasks["a"].episodes] == [own, counted_elsewhere]


def test_a_missing_run_raises_instead_of_being_skipped(tmp_path):
    with pytest.raises(FileNotFoundError):
        _read(_assignment([str(tmp_path / "gone" / "eval_ref.yaml")]))
