# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A measured candidate (``CandidateResult``) as JSON, as the orchestrator hands it to its placement Filter."""

from __future__ import annotations

from typing import Any

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.candidate import CandidateResult


def candidate_state(result: CandidateResult) -> dict[str, Any]:
    return {
        "candidate_id": result.candidate_id,
        "derived_from_id": result.derived_from_id,
        "draw": result.draw,
        "harness_refs_path": result.harness_refs_path,
        "counts": {task_id: item.to_state() for task_id, item in result.counts.items()},
        "eval_ref_paths": list(result.eval_ref_paths),
        "episodes": result.episodes,
        "hypothesis": result.hypothesis,
        "explanation": result.explanation,
        "focus_task_ids": list(result.focus_task_ids),
        "own_eval_ref_paths": None if result.own_eval_ref_paths is None else list(result.own_eval_ref_paths),
    }


def candidate_from_state(state: dict[str, Any]) -> CandidateResult:
    return CandidateResult(
        candidate_id=state["candidate_id"],
        derived_from_id=state["derived_from_id"],
        draw=int(state["draw"]),
        harness_refs_path=state["harness_refs_path"],
        counts={task_id: TaskEpisodes.from_state(item, task_id=task_id) for task_id, item in state["counts"].items()},
        eval_ref_paths=tuple(state["eval_ref_paths"]),
        episodes=int(state["episodes"]),
        hypothesis=state["hypothesis"],
        explanation=state["explanation"],
        focus_task_ids=tuple(state["focus_task_ids"]),
        own_eval_ref_paths=None if state["own_eval_ref_paths"] is None else tuple(state["own_eval_ref_paths"]),
    )
