# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The pieces the Wallace engine is built from.

The two main files sit one level up: ``tree_engine.py`` (the stage 1
coordinator and the stage 2 seam) and ``agent_proposer.py`` (the
proposer, with its helpers and prompt text in ``proposer_core/``).  Everything
else they are made of lives here, one job per module:

- ``_schema``: the data records: task runs, commits, lineages.
- ``task_eval``: per-task counts, and the gap rule that judges them.
- ``config``: the ``branching:`` settings.
- ``tree``: the tree of harnesses, and the WRS draw of derived-from nodes.
- ``wrs``: the WRS priority formula and its ``branching.wrs`` settings.
- ``placement``: where a measured candidate joins the tree.
- ``candidate``: what a draw's task hands back to the coordinator.
- ``episodes``, ``process_pool``, ``task_backend``: running a harness on a task.
- ``evidence``: one harness's runs, merged into the view the analyzer reads.
- ``proposal``: the proposer seam.
- ``held_out``: the closing held-out check, and how it picks stage 1's result.
- ``run_state``: one run's request, saved state, result, publication and report.
- ``tree_events``: the tree as events, for the web view.
- ``busy``: marker files that say what is running now, for the live usage graph.

This file re-exports the public classes and functions.  Private names (those
starting with ``_``) are not re-exported; import them from their own module.
"""

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit, LineageLog, TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.candidate import CandidateResult, RejectedCandidate
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import (
    BranchingConfig,
    PlacementRules,
    load_branching_config,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.episodes import (
    EpisodeOutcome,
    EpisodeRequest,
    EpisodeRunner,
    InProcessEpisodeRunner,
    ScriptedEpisodeRunner,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.evidence import (
    eval_refs_of_tasks,
    materialize_evidence,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.held_out import (
    held_out_entrants,
    held_out_requests,
    load_held_out_tasks,
    paired_gain,
    pick_held_out_result,
    tally_held_out,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.placement import Placement
from library.algorithms.wallace.operators._shared.wallace.ingredient.process_pool import (
    EpisodeWorkerConfig,
    ProcessPoolEpisodeRunner,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.proposal import Proposal, Proposer
from library.algorithms.wallace.operators._shared.wallace.ingredient.run_state import (
    BranchEngineRequest,
    BranchEngineResult,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_backend import (
    TaskBackend,
    TaskBackendSelector,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import (
    Comparison,
    EpisodeLedger,
    GapRuleConfig,
    TaskIndex,
    TaskVerdict,
    classify_task,
    compare_counts,
    failed_task_ids,
    mean_pass_rate,
    stored_pass_mask,
    task_episodes_of,
    triage_checkpoint,
    triage_keeps,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw, HarnessTree
from library.algorithms.wallace.operators._shared.wallace.ingredient.wrs import WrsConfig

__all__ = [
    "BranchEngineRequest",
    "BranchEngineResult",
    "BranchingConfig",
    "CandidateResult",
    "Commit",
    "Comparison",
    "EpisodeOutcome",
    "EpisodeRequest",
    "EpisodeRunner",
    "EpisodeWorkerConfig",
    "GapRuleConfig",
    "HarnessTree",
    "InProcessEpisodeRunner",
    "LineageLog",
    "Draw",
    "Placement",
    "PlacementRules",
    "ProcessPoolEpisodeRunner",
    "Proposal",
    "Proposer",
    "RejectedCandidate",
    "EpisodeLedger",
    "ScriptedEpisodeRunner",
    "TaskBackend",
    "TaskBackendSelector",
    "TaskIndex",
    "TaskEpisodes",
    "TaskVerdict",
    "WrsConfig",
    "classify_task",
    "compare_counts",
    "eval_refs_of_tasks",
    "mean_pass_rate",
    "failed_task_ids",
    "held_out_entrants",
    "held_out_requests",
    "load_branching_config",
    "load_held_out_tasks",
    "materialize_evidence",
    "paired_gain",
    "pick_held_out_result",
    "stored_pass_mask",
    "tally_held_out",
    "task_episodes_of",
    "triage_checkpoint",
    "triage_keeps",
]
