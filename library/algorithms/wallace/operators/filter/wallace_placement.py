# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace's placement, as the Filter of a draw's candidate.

Wallace places a measured candidate in its tree by the gap rule on Train counts: it walks up from the node it was
drawn from to the lowest ancestor it improves on, or goes under the Blank root, where the Blank-root gate decides if
it starts a live lineage (``ingredient/placement.py``).  A candidate that improves on nothing joins the tree dead.

This Filter runs Wallace's own placement on the tree the orchestrator gives it, and accepts the candidate when it is
placed live.  The Wallace orchestrator calls it as it places each candidate, one at a time, with its tree at that
moment; it then places the candidate in its own tree by the same rule, and a live candidate joins the search
population.  The decision needs no file: the placement's diff of the two harnesses, which only the tree keeps, is
left empty here.

Inputs, from the Wallace orchestrator (``ctx.inputs["wallace"]``): ``tree`` (Wallace's tree state, each harness
named by its snapshot), ``candidate`` (the measured candidate), ``task_ids`` and ``branching`` (Wallace's settings).
The placement is the artifact ``wallace-placement``.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from corsi.contracts.interfaces import FilterOperator
from corsi.contracts.models import Decision
from corsi.substrate.configuration import fields
from library.algorithms.wallace.operators._shared.wallace.corsi.placement import candidate_from_state
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.ingredient.placement import _Placer  # noqa: PLC2701
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import TaskIndex
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import HarnessTree


class WallacePlacement(FilterOperator):
    retry_safe = True

    @classmethod
    def normalize_config(cls, config, *, base_dir):  # noqa: ARG003 - Wallace's settings are the orchestrator's
        return fields(config, {})

    def check(self, parent, candidate, diff, rollout, ctx):  # noqa: ARG002 - Wallace places on its tree and counts
        spec = ctx.inputs["wallace"]
        branching = BranchingConfig.from_dict(spec["branching"])
        tree = HarnessTree(TaskIndex(spec["task_ids"]), branching)
        root = Path(tempfile.mkdtemp(prefix="corsi-wallace-placement-"))
        try:
            # Harness refs where no harness is: placement then leaves its diff empty, which decides nothing.
            tree.restore(_at(spec["tree"], root))
            result = candidate_from_state(spec["candidate"])
            result = replace(result, harness_refs_path=str(root / result.harness_refs_path / "harness_refs.yaml"))
            placement = asyncio.run(_Placer(tree, branching).place(result))
        finally:
            shutil.rmtree(root, ignore_errors=True)
        ctx.record("wallace-placement", placement.to_state())
        under = placement.placed_under_id
        where = "under the Blank root" if under == tree.blank_root.node_id else f"under {under}"
        return Decision(
            accepted=not placement.dead,
            reason=f"Placed {where}, {'dead' if placement.dead else 'live'}: {placement.reason}",
        )


def _at(state: dict, root: Path) -> dict:
    """The tree state with each node's harness refs (a snapshot id) under ``root``."""
    nodes = [
        dict(node, harness_refs_path=str(root / node["harness_refs_path"] / "harness_refs.yaml"))
        for node in state.get("nodes", [])
    ]
    return dict(state, nodes=nodes)
