# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The Wallace orchestrator's config: Wallace's settings, in the blocks of its own ``orchestrating.yaml``.

- ``branching``: the tree engine (``BranchingConfig``: draws, concurrency, gap rule, Blank-root gate, held-out
  check...).  Without ``max_draws``, the run makes ``loop.max_attempts`` draws.  ``loop.concurrency`` must hold
  its draws and episodes, or be serial (``validate_loop``).
- ``agent_proposer``: the digesters and the agent proposer (``AgentProposerConfig``).  On a LiteAgent Target,
  ``liteagent_check: corsi.agents.liteagent.runner:validate_directory`` checks candidates with CO-RSI's own
  validator, and ``unsafe_code: true`` lets the proposer write tools like the stock shell tool.
- ``research_subagent``: the research subagents (``ResearchSubagentConfig``).
- ``metric``: the Benchmark score an episode passes at 1 or more (Wallace's rule for a pass).
- ``judge``: how the Benchmark grades, as the digests name it (``script_based``, ``llm_as_judge``, or empty).
- ``max_turns``: the Target's turn limit, which tells the digests when an episode ran out of turns.
- ``role``: the harness role name in Wallace's harness refs.

Models are the Recipe's: the Worker model writes candidates and the hypothesis and explanation; ``worker.models``
``digester`` and ``research``, when present, run the digesters and the research subagents.  Wallace never turns
their reasoning off and sends no output limit of its own: each model's configured settings apply.
"""

from __future__ import annotations

from corsi.substrate.configuration import ConfigurationError, fields, integer
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import AgentProposerConfig
from library.algorithms.wallace.operators._shared.wallace.subagent_core.config import ResearchSubagentConfig

DEFAULTS = dict(
    branching={},
    agent_proposer={},
    research_subagent={},
    judge="",
    max_turns=None,
    role="solver",
)
JUDGES = ("", "script_based", "llm_as_judge")


def normalize_config(config):
    value = fields(config, DEFAULTS, ("metric",))
    for key, loader in (
        ("branching", BranchingConfig.from_dict),
        ("agent_proposer", AgentProposerConfig.from_dict),
        ("research_subagent", ResearchSubagentConfig.from_dict),
    ):
        if not isinstance(value[key], dict):
            raise ConfigurationError(key, "Expected a mapping")
        try:
            loader(value[key])
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(key, str(exc)) from exc
    if not isinstance(value["metric"], str) or not value["metric"]:
        raise ConfigurationError("metric", "Expected a Benchmark metric name")
    if value["judge"] not in JUDGES:
        raise ConfigurationError("judge", f"Expected one of {', '.join(map(repr, JUDGES))}")
    if value["max_turns"] is not None:
        integer(value["max_turns"], "max_turns", 1)
    if not isinstance(value["role"], str) or not value["role"]:
        raise ConfigurationError("role", "Expected a harness role name")
    return value


def validate_loop(config, loop):
    """``loop.concurrency`` must hold the work Wallace keeps going at once.

    Wallace runs ``branching.proposal_concurrency`` draws and ``branching.episode_workers`` episodes at a time, each
    one a call or an evaluation of the run's single search: the draws and the episodes together need
    ``max_operator_calls``, the episodes need ``max_active_workers``.  The default loop runs one piece of work at a
    time, so a run that draws or measures in parallel has to say so.  ``episode_workers: 0`` means the machine's
    cores, and counts as one episode here: name a number to size the loop for the episodes as well.
    """
    branching = BranchingConfig.from_dict(dict(config["branching"]))
    episodes = branching.episode_workers or 1
    calls = branching.proposal_concurrency + episodes
    concurrency = loop.get("concurrency") or {}
    measured = f"{branching.episode_workers} episodes" if branching.episode_workers else "one episode per core"
    if concurrency.get("max_operator_calls", 1) < calls or concurrency.get("max_active_workers", 1) < episodes:
        raise ValueError(
            f"Wallace runs {branching.proposal_concurrency} draws and {measured} at a time: give loop.concurrency "
            f"max_operator_calls {calls} or more and max_active_workers {episodes} or more, or set "
            "branching.proposal_concurrency and branching.episode_workers to 1 to run one piece of work at a time"
        )


def prepare(config, **requirements):  # noqa: ARG001 - no per-task scoring is needed
    return normalize_config(config), {}, False
