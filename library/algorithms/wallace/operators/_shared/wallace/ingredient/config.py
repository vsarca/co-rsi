# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Settings of the Wallace engine: the ``branching:`` block of an ``orchestrating.yaml``.

Also the surfaces the engine lets a candidate change.  The gap rule's own
settings (``branching.gap_rule``) are ``GapRuleConfig``, in ``task_eval``; the
WRS priority's (``branching.wrs``) are ``WrsConfig``, in ``wrs``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from library.algorithms.wallace.operators._shared.wallace.ingredient.helper import _read_yaml
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import GapRuleConfig
from library.algorithms.wallace.operators._shared.wallace.ingredient.wrs import WrsConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class PlacementRules:
    """The rules a candidate is placed by, in the numbers the proposer's prompt states them with.

    Read off the settings in one place (``BranchingConfig.placement_rules``): the Blank-root gate judges by them,
    every ``Draw`` carries them, and ``agent_prompt.search_section`` writes them out, so the prompt states the
    rules placement applies.
    """

    #: A node passes a task, which is then in its pass set, when it passes it in at least ``pass_threshold`` of
    #: its ``task_episodes`` episodes (``gap_rule``).
    task_episodes: int
    pass_threshold: int
    #: ``gap_rule.gain_gap``: passing a task in at least this many more episodes is a gain, in at least this many
    #: fewer a loss.
    gain_gap: int
    #: A candidate must gain a task to go under a node (``require_gain``).
    require_gain: bool
    #: The Blank-root gate: how many more tasks a new lineage must pass than the node it was drawn from
    #: (``blank_root_net_passes``).
    net_passes: int
    #: The most tasks a new lineage may lose against that node (``blank_root_loss_budget``); ``None`` when the gate
    #: enforces no limit (``enforce_loss_limit`` off).
    loss_budget: int | None


@dataclass(frozen=True, slots=True)
class BranchingConfig:
    """
    Read from a ``branching:`` block of the same ``orchestrating.yaml`` that
    :class:`AutoCoordinatingHarnessConfig` reads; unknown keys there are
    ignored by that loader, so the two can share one file.
    """

    #: Candidates drawn in the whole run.
    max_draws: int = 80
    episode_budget: int = 0  # ``0`` for unlimited.
    #: Draws in a row that add no live node before no new draw is made; a
    #: live node from a draw still open lifts it.
    stall_draw_limit: int = 24  # ``0`` for never stop
    #: The most draws open at once, each being written or measured: a new one
    #: is drawn as soon as one is placed or rejected.  asyncio fan-out, not a
    #: process count.
    proposal_concurrency: int = 4
    episode_workers: int = 0  # ``0`` means ``os.cpu_count()``.
    #: ``process_pool`` (one OS process per worker, for sandboxed episodes) or
    #: ``in_process`` (asyncio fan-out over one TeamEvaluator).
    episode_runner: str = "process_pool"
    #: Q: each draw's focus tasks are 1/Q of the drawn node's failed tasks,
    #: rounded up (upgrade_proposal_slopfree.md section 2.1).
    focus_split: float = 3.0
    #: The most focus tasks a draw's group may hold: each brings a digest of a failed episode into the
    #: proposer's prompt, so a node failing many tasks must not fill its context.
    max_focus_tasks: int = 5
    #: The Blank-root gate: a candidate that goes under the Blank root is a live new lineage when its pass set
    #: holds at least this many more tasks than that of the node it was drawn from (tasks passed at least
    #: ``gap_rule.pass_threshold`` times, not episodes passed).  Below it, the candidate joins the tree dead.
    blank_root_net_passes: int = 2
    #: With ``enforce_loss_limit``: the most tasks (by the gap rule) a new lineage may lose against the node it
    #: was drawn from.
    blank_root_loss_budget: int = 1
    #: C must gain a task (by ``gap_rule.gain_gap`` passes) to go under a node.  Off: a candidate that loses no
    #: task against a node (within the gap) is placed as its child.  Off by default since 2026-11-16.
    require_gain: bool = False
    #: The Blank-root gate also refuses a new lineage that loses more than ``blank_root_loss_budget`` tasks.  Off
    #: by default since 2026-11-16: the net of the pass sets alone decides (on MATH500, candidates with many more
    #: passes died for losing two tasks).
    enforce_loss_limit: bool = False
    #: Nodes that join the seed in the closing held-out check: the K with the
    #: largest pass sets run the held-out tasks, and the result is picked from them.
    held_out_top_k: int = 5
    #: Runs of every held-out task by each node in the held-out check.  Held-out
    #: episodes are outside the run ledger and the episode budget.
    held_out_episodes: int = 4
    #: β in the held-out check's gain: how much of a node's training gain over
    #: the seed is believed to carry over to unseen tasks, in [0, 1].  Training
    #: rates run high (the luckiest nodes reach the top K), so it is below 1;
    #: ``0`` picks on held-out tasks alone.
    held_out_training_weight: float = 0.25
    #: Extra episodes one task may use to replace runs that gave no measurement.
    #: ``None`` keeps ``gap_rule.task_episodes`` extra; ``0`` never re-runs.
    rerun_limit: int | None = None
    #: Seeds each WRS draw (as ``"<seed>:<draw number>"``).  A draw sees the
    #: tree as the draws that finished before it left it, which depends on
    #: timing, so the same seed does not always grow the same tree.
    random_seed: int = 0
    gap_rule: GapRuleConfig = field(default_factory=GapRuleConfig)
    wrs: WrsConfig = field(default_factory=WrsConfig)

    def __post_init__(self) -> None:
        if self.max_draws < 1:
            raise ValueError("branching.max_draws must be greater than or equal to 1")
        if self.episode_budget < 0:
            raise ValueError("branching.episode_budget must be greater than or equal to 0")
        if self.stall_draw_limit < 0:
            raise ValueError("branching.stall_draw_limit must be greater than or equal to 0")
        if self.proposal_concurrency < 1:
            raise ValueError("branching.proposal_concurrency must be greater than or equal to 1")
        if self.episode_workers < 0:
            raise ValueError("branching.episode_workers must be greater than or equal to 0")
        if self.episode_runner not in {"process_pool", "in_process"}:
            raise ValueError("branching.episode_runner must be one of: process_pool, in_process")
        if not (math.isfinite(self.focus_split) and self.focus_split >= 1):
            raise ValueError("branching.focus_split must be a number greater than or equal to 1")
        if self.max_focus_tasks < 1:
            raise ValueError("branching.max_focus_tasks must be greater than or equal to 1")
        if self.blank_root_loss_budget < 0:
            raise ValueError("branching.blank_root_loss_budget must be greater than or equal to 0")
        if self.held_out_top_k < 1:
            raise ValueError("branching.held_out_top_k must be greater than or equal to 1")
        if self.held_out_episodes < 1:
            raise ValueError("branching.held_out_episodes must be greater than or equal to 1")
        if not (math.isfinite(self.held_out_training_weight) and 0 <= self.held_out_training_weight <= 1):
            raise ValueError("branching.held_out_training_weight must be a number in [0, 1]")
        if self.rerun_limit is not None and self.rerun_limit < 0:
            raise ValueError("branching.rerun_limit must be greater than or equal to 0")

    @property
    def placement_rules(self) -> PlacementRules:
        """The placement rules these settings give."""
        return PlacementRules(
            task_episodes=self.gap_rule.task_episodes,
            pass_threshold=self.gap_rule.pass_threshold,
            gain_gap=self.gap_rule.gain_gap,
            require_gain=self.require_gain,
            net_passes=self.blank_root_net_passes,
            loss_budget=self.blank_root_loss_budget if self.enforce_loss_limit else None,
        )

    @property
    def worker_count(self) -> int:
        """Episode worker processes, resolved against the machine's cores."""
        return self.episode_workers or (os.cpu_count() or 1)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BranchingConfig:
        if "unclear_blocks_improvement" in data:
            # Refused rather than ignored, like the removed gap_rule keys: an
            # old strict-mode config would otherwise run with other rules.
            raise ValueError(
                "branching.unclear_blocks_improvement was removed: a task within gap_rule.gain_gap is "
                "equal and never blocks; require_gain decides the all-equal case"
            )
        if "base_priority" in data:
            raise ValueError(
                "branching.base_priority was removed: the WRS priority (branching.wrs) floors the seed at one pass"
            )
        if "final_check_top_k" in data:
            raise ValueError(
                "branching.final_check_top_k was removed with the final check: use held_out_top_k, and give the "
                "run held-out tasks"
            )
        if {"wave_size", "max_waves", "stall_wave_limit"} & set(data):
            # The old defaults were 8, 10 and 3: the same run in draws, worked out for this block.
            size = int(data.get("wave_size", 8))
            raise ValueError(
                "branching: wave_size, max_waves and stall_wave_limit were removed with the waves. Up to "
                "proposal_concurrency draws are open at once, and a new one is drawn as soon as one is placed or "
                f"rejected. For the same run, set max_draws: {int(data.get('max_waves', 10)) * size}, "
                f"stall_draw_limit: {int(data.get('stall_wave_limit', 3)) * size} and proposal_concurrency: "
                f"{min(int(data.get('proposal_concurrency', 4)), size)}"
            )
        default = cls()
        return cls(
            max_draws=int(data.get("max_draws", default.max_draws)),
            episode_budget=int(data.get("episode_budget", default.episode_budget)),
            stall_draw_limit=int(data.get("stall_draw_limit", default.stall_draw_limit)),
            proposal_concurrency=int(data.get("proposal_concurrency", default.proposal_concurrency)),
            episode_workers=int(data.get("episode_workers", default.episode_workers)),
            episode_runner=str(data.get("episode_runner", default.episode_runner)),
            focus_split=float(data.get("focus_split", default.focus_split)),
            max_focus_tasks=int(data.get("max_focus_tasks", default.max_focus_tasks)),
            blank_root_net_passes=int(data.get("blank_root_net_passes", default.blank_root_net_passes)),
            blank_root_loss_budget=int(data.get("blank_root_loss_budget", default.blank_root_loss_budget)),
            require_gain=bool(data.get("require_gain", default.require_gain)),
            enforce_loss_limit=bool(data.get("enforce_loss_limit", default.enforce_loss_limit)),
            held_out_top_k=int(data.get("held_out_top_k", default.held_out_top_k)),
            held_out_episodes=int(data.get("held_out_episodes", default.held_out_episodes)),
            held_out_training_weight=float(data.get("held_out_training_weight", default.held_out_training_weight)),
            rerun_limit=None if data.get("rerun_limit") is None else int(data["rerun_limit"]),
            random_seed=int(data.get("random_seed", default.random_seed)),
            gap_rule=GapRuleConfig.from_dict(data.get("gap_rule") if isinstance(data.get("gap_rule"), dict) else {}),
            wrs=WrsConfig.from_dict(data.get("wrs") if isinstance(data.get("wrs"), dict) else {}),
        )


def load_branching_config(config_path: str | Path) -> BranchingConfig:
    """Read the ``branching:`` block of an ``orchestrating.yaml``.

    The shared :func:`load_auto_coordinating_harness_config` ignores keys it
    does not know, so one file can configure both; a file without the block
    gives the defaults.
    """
    data = _read_yaml(Path(config_path).expanduser().resolve())
    block = data.get("branching")
    return BranchingConfig.from_dict(block if isinstance(block, dict) else {})
