# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Built-in orchestration entry points; policies live beside their algorithms."""

BUILTINS = {
    "composite": "library.common.orchestrators.composite",
    "evaluation": "library.common.orchestrators.evaluation",
    "default": "library.common.orchestrators.default",
    "tree_exploration": "library.common.orchestrators.tree_exploration",
    "artifact_group": "library.common.orchestrators.artifact_group",
    "multi_candidate": "library.common.orchestrators.multi_candidate",
    "population": "library.algorithms.gepa.orchestrator",
    "ace": "library.algorithms.ace.orchestrator",
    "ahe": "library.algorithms.ahe.orchestrator",
    "opro": "library.algorithms.opro.orchestrator",
    "rrsi": "library.algorithms.rrsi.orchestrator",
    "skillopt": "library.algorithms.skillopt.orchestrator",
    "dgm": "library.algorithms.dgm.orchestrator",
    "hyperagents": "library.algorithms.hyperagents.orchestrator",
    "meta_harness": "library.algorithms.meta_harness.orchestrator",
    "hgm": "library.algorithms.hgm.orchestrator",
    "wallace": "library.algorithms.wallace.orchestrator",
}


def legacy_flow(*, multi_candidate=None, population=None, ace=None, ahe=None):
    """Keep direct Kernel callers compatible while Recipe uses one entry point."""
    available = dict(multi_candidate=multi_candidate, population=population, ace=ace, ahe=ahe)
    modes = {key: value for key, value in available.items() if value is not None}
    if len(modes) > 1:
        raise ValueError("Conflicting orchestration algorithms")
    use, config = next(iter(modes.items()), ("default", {}))
    return dict(use=use, config=config)
