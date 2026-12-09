# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""What a draw's task hands back to the coordinator: a measured candidate, or a draw that failed."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import TaskEpisodes


@dataclass(frozen=True, slots=True)
class CandidateResult:
    """A measured candidate, waiting for the coordinator to place it.

    ``counts`` holds the candidate's own counts, re-runs included, except for a
    task where triage kept the count of the node it was written from.  It
    becomes the counts frozen in the node's commit, which placement judges it
    by.  ``eval_ref_paths`` are the episodes behind those counts: for a kept task,
    that node's.  ``own_eval_ref_paths`` are the candidate's own episodes that gave
    a result, kept tasks included: only its proposer evidence reads them.
    """

    candidate_id: str
    derived_from_id: str
    draw: int
    harness_refs_path: str
    counts: dict[str, TaskEpisodes]
    eval_ref_paths: tuple[str, ...] = ()
    member_optimization_ref_path: str = ""
    analysis_ref_path: str = ""
    episodes: int = 0
    #: The draw's hypothesis about the node it was written from, and the candidate's explanation: saved in
    #: the candidate's commit when it is placed.
    hypothesis: str = ""
    explanation: str = ""
    #: The focus tasks the candidate was written for and run in full on.
    focus_task_ids: tuple[str, ...] = ()
    #: ``None`` when not recorded (a candidate built outside the engine): its
    #: node's proposer evidence then falls back to ``eval_ref_paths``.
    own_eval_ref_paths: tuple[str, ...] | None = None

    @property
    def placeable(self) -> bool:
        return bool(self.harness_refs_path)


@dataclass(frozen=True, slots=True)
class RejectedCandidate:
    """A draw that never became a node, kept as evidence for stage 3."""

    candidate_id: str
    derived_from_id: str
    draw: int
    reason: str
    detail: str = ""
    member_optimization_ref_path: str = ""

    def to_state(self) -> dict[str, Any]:
        return asdict(self)
