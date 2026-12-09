# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Settings of the agent proposer: the ``agent_proposer:`` block of an ``orchestrating.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openjiuwen.rsi.harness_rsi.model_call import DEFAULT_MODEL_CALL_MAX_RETRIES

from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import _read_yaml

# The surfaces the agent proposer may change: text surfaces, and tools and rails, which are Python files.
_AGENT_SURFACES = ("prompt_section", "skill", "tool", "rail")
# Surfaces a configuration may add to those: ``runtime``, the Python modules of the solver's own loop, kept in the
# package's ``runtime/`` folder (``surfaces.RUNTIME_SURFACE``). A solver that does not run them ignores them.
_OPTIONAL_SURFACES = ("runtime",)

# Even when B's harness fills the prompt, show at least this much evidence.
_MIN_EVIDENCE_CHARS = 2_000


@dataclass(frozen=True, slots=True)
class AgentProposerConfig:
    """Settings of the agent proposer: the ``agent_proposer:`` YAML block."""

    #: The main agent's model, and the hypothesis and explanation calls'.
    model_config_ref: str = ""
    #: Past this many characters, the instructions drop the lineage blocks.
    max_prompt_chars: int = 600_000
    #: Most characters of one item: a harness item shown in a prompt (B, a lineage root or
    #: candidate) and the new text of a change.
    max_item_chars: int = 12_000
    #: Most characters of one skill's files shown in the instructions; the files past it are named only.
    max_skill_chars: int = 36_000
    surfaces: tuple[str, ...] = _AGENT_SURFACES
    #: The hypothesis and explanation calls' retries after their first attempt.
    max_transport_retries: int = DEFAULT_MODEL_CALL_MAX_RETRIES
    #: Most digester model calls in flight at once, over every draw of the run (``DigesterSwarm(max_calls=...)``).
    digester_concurrency: int = 8
    #: Seeds the order of the focus tasks in the procedure (with the candidate id).
    random_seed: int = 0
    #: Most model turns of one draw's main agent; the last one has no tools and must reply.
    max_iterations: int = 60
    #: The main agent is told to wrap up when this many turns with tools are left; 0 tells it nothing.
    warning_turns: int = 5
    #: Most research subagents one draw's main agent may send; a call past it is refused.
    max_research_calls: int = 12
    #: Most times the agent is sent back to fix a candidate that fails the static checks (the old
    #: system's ``stage_retry_limit``); 0 turns the repair off and a failing candidate is dropped.
    #: Unused while ``agent_proposer.FINAL_CHECKS`` is off, as it is in a run: no repair round runs, and
    #: ``from_dict`` refuses the key.
    max_repair_rounds: int = 2
    #: Most model turns of one repair round; the last one has no tools and must reply.  Unused and
    #: refused by ``from_dict`` while ``FINAL_CHECKS`` is off, like ``max_repair_rounds``.
    repair_max_iterations: int = 8
    #: The benchmark's rules for the digester's cleaner, each named as ``"package.module:NAME"``
    #: (``wallace_harness/benchmarks``); this list is the switch between benchmarks. Empty: general-only cleaning.
    log_rules: tuple[str, ...] = ()
    #: Optional: over how many of the nodes placed last the "Surface history" block counts changes per surface.
    #: ``None``: three times ``branching.proposal_concurrency``, the draws open at once (``AgentProposer``).
    surface_history_nodes: int | None = None
    #: Optional: the most characters of the "Search tree" block's tree; a longer tree is cut, the parts farthest
    #: from B first (``proposer_core/search_tree.py``).
    search_tree_chars: int = 6_000
    #: The main agent's web tools (``free_search``, ``fetch_webpage``). False: it has no web access, and its prompt
    #: does not name them.
    web_tools: bool = True
    #: True: the static checks let tools, rails and skill scripts read files, run processes and use the network
    #: (no import or call deny-list, no forbidden executable file types in skills), and the proposer's rules say so.
    #: For a solver whose harness must hold such code, such as one that reproduces its own shell and file tools.
    unsafe_code: bool = False
    #: A LiteAgent package's validator, ``"package.module:function"``, called with the package's path; it raises on a
    #: package LiteAgent would refuse.  Empty: Wallace's own reading of the files (``liteagent_layout.layout_errors``).
    #: CO-RSI sets its LiteAgent's.
    liteagent_check: str = ""

    def __post_init__(self) -> None:
        if self.surface_history_nodes is not None and self.surface_history_nodes < 1:
            raise ValueError("agent_proposer.surface_history_nodes must be greater than or equal to 1")
        if self.search_tree_chars < 1:
            raise ValueError("agent_proposer.search_tree_chars must be greater than or equal to 1")
        if not isinstance(self.web_tools, bool):
            raise ValueError("agent_proposer.web_tools must be true or false")
        if not isinstance(self.unsafe_code, bool):
            raise ValueError("agent_proposer.unsafe_code must be true or false")
        if self.liteagent_check and (not isinstance(self.liteagent_check, str) or self.liteagent_check.count(":") != 1):
            raise ValueError("agent_proposer.liteagent_check must be empty or 'package.module:function'")
        if self.max_prompt_chars < _MIN_EVIDENCE_CHARS:
            raise ValueError(f"agent_proposer.max_prompt_chars must be at least {_MIN_EVIDENCE_CHARS}")
        if self.max_item_chars < 1:
            raise ValueError("agent_proposer.max_item_chars must be greater than or equal to 1")
        if self.max_skill_chars < 1:
            raise ValueError("agent_proposer.max_skill_chars must be greater than or equal to 1")
        allowed = (*_AGENT_SURFACES, *_OPTIONAL_SURFACES)
        if not self.surfaces or any(surface not in allowed for surface in self.surfaces):
            raise ValueError(f"agent_proposer.surfaces must be a non-empty subset of {sorted(allowed)}")
        if self.max_transport_retries < 0:
            raise ValueError("agent_proposer.max_transport_retries must be greater than or equal to 0")
        if self.digester_concurrency < 1:
            raise ValueError("agent_proposer.digester_concurrency must be greater than or equal to 1")
        if self.max_iterations < 2:
            raise ValueError("agent_proposer.max_iterations must be greater than or equal to 2")
        if not 0 <= self.warning_turns < self.max_iterations:
            raise ValueError("agent_proposer.warning_turns must be at least 0 and less than max_iterations")
        if self.max_research_calls < 0:
            raise ValueError("agent_proposer.max_research_calls must be greater than or equal to 0")
        if self.max_repair_rounds < 0:
            raise ValueError("agent_proposer.max_repair_rounds must be greater than or equal to 0")
        if self.repair_max_iterations < 2:
            raise ValueError("agent_proposer.repair_max_iterations must be greater than or equal to 2")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentProposerConfig:
        # Imported here: agent_proposer imports this module.
        from library.algorithms.wallace.operators._shared.wallace.agent_proposer import FINAL_CHECKS

        for key in ("max_repair_rounds", "repair_max_iterations"):
            if key in data and not FINAL_CHECKS:
                raise ValueError(
                    f"agent_proposer.{key} has no effect while FINAL_CHECKS is off; remove the key from the YAML"
                )
        default = cls()
        surfaces = data.get("surfaces", default.surfaces)
        rules = data.get("log_rules") or ()
        history = data.get("surface_history_nodes")
        return cls(
            model_config_ref=str(data.get("model_config_ref", default.model_config_ref) or ""),
            max_prompt_chars=int(data.get("max_prompt_chars", default.max_prompt_chars)),
            max_item_chars=int(data.get("max_item_chars", default.max_item_chars)),
            max_skill_chars=int(data.get("max_skill_chars", default.max_skill_chars)),
            surfaces=tuple(str(item) for item in surfaces) if isinstance(surfaces, (list, tuple)) else (),
            max_transport_retries=int(data.get("max_transport_retries", default.max_transport_retries)),
            digester_concurrency=int(data.get("digester_concurrency", default.digester_concurrency)),
            random_seed=int(data.get("random_seed", default.random_seed)),
            max_iterations=int(data.get("max_iterations", default.max_iterations)),
            warning_turns=int(data.get("warning_turns", default.warning_turns)),
            max_research_calls=int(data.get("max_research_calls", default.max_research_calls)),
            max_repair_rounds=int(data.get("max_repair_rounds", default.max_repair_rounds)),
            repair_max_iterations=int(data.get("repair_max_iterations", default.repair_max_iterations)),
            log_rules=tuple(str(spec) for spec in ([rules] if isinstance(rules, str) else rules)),
            surface_history_nodes=None if history is None else int(history),
            search_tree_chars=int(data.get("search_tree_chars", default.search_tree_chars)),
            web_tools=data.get("web_tools", default.web_tools),
            unsafe_code=data.get("unsafe_code", default.unsafe_code),
            liteagent_check=str(data.get("liteagent_check", default.liteagent_check) or ""),
        )


def check_options(config: object) -> dict[str, object]:
    """The static checks' options a proposer's settings give: ``unsafe_code`` and ``liteagent_check``, each only when
    set, so that with neither every check runs as it always did."""
    options: dict[str, object] = {}
    if getattr(config, "unsafe_code", False):
        options["unsafe_code"] = True
    if getattr(config, "liteagent_check", ""):
        options["liteagent_check"] = config.liteagent_check
    return options


def load_agent_proposer_config(config_path: str | Path) -> AgentProposerConfig:
    """Read the ``agent_proposer:`` block of an ``orchestrating.yaml``; a missing file or block gives the defaults."""
    data = _read_yaml(Path(config_path).expanduser().resolve())
    block = data.get("agent_proposer")
    return AgentProposerConfig.from_dict(block if isinstance(block, dict) else {})
