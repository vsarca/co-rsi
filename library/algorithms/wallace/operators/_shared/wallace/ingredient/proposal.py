# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The proposal seam: how stage 1 obtains a candidate from a derived-from node.

``Proposal`` and ``Proposer`` are the seam.  The engine's proposer is
``AgentProposer`` in ``agent_proposer.py``, one level up.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw


@dataclass(frozen=True, slots=True)
class Proposal:
    """One complete candidate harness, before it has been measured.

    ``hypothesis`` is the draw's hypothesis about B and ``explanation`` the
    candidate's; the coordinator saves both in the candidate's commit when it
    places the candidate.
    """

    harness_refs_path: str
    status: str
    member_optimization_ref_path: str = ""
    analysis_ref_path: str = ""
    optimization_hypotheses_path: str = ""
    error: str = ""
    hypothesis: str = ""
    explanation: str = ""

    @property
    def usable(self) -> bool:
        return bool(self.harness_refs_path) and self.status in {"success", "partial_success"}


class Proposer(Protocol):
    """How stage 1 obtains a candidate from a derived-from node."""

    async def propose(self, assignment: Draw, *, output_dir: Path) -> Proposal: ...
