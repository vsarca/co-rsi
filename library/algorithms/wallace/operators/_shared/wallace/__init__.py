# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace engine: branch out, then condense (proposal section 3).

Stage 1 replaces the single-harness epoch/batch/attempt loop with a tree of
candidates in which no node regresses against the node it is placed under.
Stage 2 (the merge) waits on algorithm X.
"""

from library.algorithms.wallace.operators._shared.wallace.ingredient import (
    BranchEngineRequest,
    BranchEngineResult,
    BranchingConfig,
    CandidateResult,
    Comparison,
    Draw,
    EpisodeLedger,
    EpisodeOutcome,
    EpisodeRequest,
    EpisodeRunner,
    EpisodeWorkerConfig,
    GapRuleConfig,
    HarnessTree,
    InProcessEpisodeRunner,
    Placement,
    ProcessPoolEpisodeRunner,
    Proposal,
    Proposer,
    RejectedCandidate,
    ScriptedEpisodeRunner,
    TaskBackend,
    TaskBackendSelector,
    TaskEpisodes,
    TaskIndex,
    WrsConfig,
    classify_task,
    load_branching_config,
    materialize_evidence,
    stored_pass_mask,
)
from library.algorithms.wallace.operators._shared.wallace.tree_engine import BranchTreeEngine, MergeEngine

__all__ = [
    "BranchEngineRequest",
    "BranchEngineResult",
    "BranchTreeEngine",
    "BranchingConfig",
    "CandidateResult",
    "Comparison",
    "EpisodeOutcome",
    "EpisodeRequest",
    "EpisodeRunner",
    "EpisodeWorkerConfig",
    "GapRuleConfig",
    "HarnessTree",
    "InProcessEpisodeRunner",
    "MergeEngine",
    "Draw",
    "Placement",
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
    "WrsConfig",
    "classify_task",
    "load_branching_config",
    "materialize_evidence",
    "stored_pass_mask",
]
