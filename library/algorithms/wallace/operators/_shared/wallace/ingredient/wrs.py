# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""WRS priority: the weight of every live node in the WRS draw (section 3 of upgrade_proposal_slopfree.md).

``priority(N) = max(0, B(N) - B(N)^0.5 * (p_child(N) + p_failed(N)))``, with
``B(N) = m(N) * depth(N)``.

- :class:`WrsConfig`: the settings, the ``branching.wrs`` block.
- :class:`NodeStanding`: what the formula reads about one live node.
- :func:`priorities`: the formula over every live node at once, because
  ``c_min`` and ``H`` are extremes over all of them.

Pure: the tree gathers each node's standing (:meth:`HarnessTree.priorities`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True, kw_only=True)
class WrsConfig:
    """The settings of section 3.1.

    The defaults draw a binary tree: with ``promise`` (λ) at 0 every budget is
    at most 1, so the child table cuts every node off at 2 children.  Placement
    can still commit more under a node: candidates that climb, and the seed's
    fan-out while it is the only live node (``c_min``).
    """

    #: λ: how strongly better nodes are preferred.  0 makes m = 1 for every node.
    promise: float = 0.0
    #: climb: factor, below 1, for a node that climbed above the node it was made from.
    climb: float = 0.5
    #: T: the child penalty for each child count from 0 up; the tree's shape.
    child_table: tuple[float, ...] = (0.2, 0.0, 1.0)
    #: q: how much an in-progress child counts, from 0 to 1.
    in_progress_weight: float = 1.0
    #: p_c: growth of the child penalty past the table.
    child_power: float = 2.0
    #: ρ, at least 1: the deepest node is penalized but its depth never reaches 0.
    depth_reach: float = 2.0
    #: p_d: shape of the depth penalty.
    depth_power: float = 1.0
    #: f₀: failed draws at which p_failed reaches 1.
    failed_limit: float = 8.0
    #: p_f: shape of the failed-draw penalty.
    failed_power: float = 4.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.promise) and self.promise >= 0):
            raise ValueError("wrs.promise must be a number greater than or equal to 0")
        if not 0 < self.climb <= 1:
            raise ValueError("wrs.climb must be in (0, 1]")
        if len(self.child_table) < 2 or not all(math.isfinite(v) and v >= 0 for v in self.child_table):
            raise ValueError("wrs.child_table must list at least 2 penalties, each greater than or equal to 0")
        if not 0 <= self.in_progress_weight <= 1:
            raise ValueError("wrs.in_progress_weight must be in [0, 1]")
        if not (math.isfinite(self.child_power) and self.child_power >= 0):
            raise ValueError("wrs.child_power must be a number greater than or equal to 0")
        if not (math.isfinite(self.depth_reach) and self.depth_reach >= 1):
            raise ValueError("wrs.depth_reach must be a number greater than or equal to 1")
        if not (math.isfinite(self.depth_power) and self.depth_power > 0):
            raise ValueError("wrs.depth_power must be a number greater than 0")
        if not (math.isfinite(self.failed_limit) and self.failed_limit > 0):
            raise ValueError("wrs.failed_limit must be a number greater than 0")
        if not (math.isfinite(self.failed_power) and self.failed_power > 0):
            raise ValueError("wrs.failed_power must be a number greater than 0")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WrsConfig:
        default = cls()
        return cls(
            promise=float(data.get("promise", default.promise)),
            climb=float(data.get("climb", default.climb)),
            child_table=tuple(float(v) for v in data.get("child_table", default.child_table)),
            in_progress_weight=float(data.get("in_progress_weight", default.in_progress_weight)),
            child_power=float(data.get("child_power", default.child_power)),
            depth_reach=float(data.get("depth_reach", default.depth_reach)),
            depth_power=float(data.get("depth_power", default.depth_power)),
            failed_limit=float(data.get("failed_limit", default.failed_limit)),
            failed_power=float(data.get("failed_power", default.failed_power)),
        )

    def child_penalty(self, c_eff: float) -> float:
        """T(c): read straight-line between entries, and ``T_last * (c / c_last) ** p_c`` past the last."""
        table = self.child_table
        last = len(table) - 1
        if c_eff >= last:
            return table[last] * (c_eff / last) ** self.child_power
        low = math.floor(c_eff)
        return table[low] + (table[low + 1] - table[low]) * (c_eff - low)

    def failed_penalty(self, failed_draws: int) -> float:
        """p_failed = (f / f₀) ** p_f."""
        return (failed_draws / self.failed_limit) ** self.failed_power


@dataclass(frozen=True, slots=True, kw_only=True)
class NodeStanding:
    """What the priority formula reads about one live node."""

    node_id: str
    #: P(N): mean over all tasks of passes / runs.
    pass_rate: float
    #: U(N): sum of 1 / n_t over the node's pass set, divided by the number of tasks.
    unique: float
    #: Whether the node was committed above the node it was made from.
    climbed: bool
    #: Live children, committed under the node.
    live_children: int
    #: Draws of the node whose candidate is not resolved yet.
    in_progress: int
    #: h(N): derived-from depth, 1 for the seed.
    derived_depth: int
    #: f(N): draws whose candidate was measured, then climbed above the node or was committed dead.
    failed_draws: int


def priorities(standings: Sequence[NodeStanding], *, seed_pass_rate: float, config: WrsConfig) -> dict[str, float]:
    """Priority of every live node.  ``seed_pass_rate`` must be above 0 (the seed's one-pass floor)."""
    if not standings:
        return {}
    q = config.in_progress_weight
    child_counts = {item.node_id: item.live_children + q * item.in_progress for item in standings}
    c_min = min(child_counts.values())
    tallest = max(item.derived_depth for item in standings)
    result: dict[str, float] = {}
    for item in standings:
        quality = (
            (item.pass_rate / seed_pass_rate) * (1 + item.unique) * (config.climb if item.climbed else 1.0)
        ) ** config.promise
        depth = 1 - ((item.derived_depth - 1) / (config.depth_reach * tallest)) ** config.depth_power
        budget = quality * depth
        penalty = config.child_penalty(child_counts[item.node_id] - c_min) + config.failed_penalty(item.failed_draws)
        result[item.node_id] = max(0.0, budget - math.sqrt(budget) * penalty)
    return result
