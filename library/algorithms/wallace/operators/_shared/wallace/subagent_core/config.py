# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Settings of the research subagents: the ``research_subagent:`` block of an ``orchestrating.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import _read_yaml


@dataclass(frozen=True, slots=True)
class ResearchSubagentConfig:
    """Settings of the research subagents: the ``research_subagent:`` YAML block."""

    #: The subagents' own model.  Empty: they use the main proposer's model.
    model_config_ref: str = ""
    #: Most model turns of one research task; the last one has no tools and must report.
    max_iterations: int = 20
    #: The subagent is told to wrap up when this many turns with tools are left; 0 tells it nothing.
    warning_turns: int = 3
    #: The length the system prompt asks a report to stay within.  Nothing cuts it afterwards.
    max_report_chars: int = 4_000
    #: Most characters of the proposer's briefing a subagent gets; the lineage blocks go first, then
    #: B's harness block is cut.
    max_briefing_chars: int = 200_000

    def __post_init__(self) -> None:
        if self.max_iterations < 2:
            raise ValueError("research_subagent.max_iterations must be greater than or equal to 2")
        if not 0 <= self.warning_turns < self.max_iterations:
            raise ValueError("research_subagent.warning_turns must be at least 0 and less than max_iterations")
        if self.max_report_chars < 1:
            raise ValueError("research_subagent.max_report_chars must be greater than or equal to 1")
        if self.max_briefing_chars < 1:
            raise ValueError("research_subagent.max_briefing_chars must be greater than or equal to 1")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchSubagentConfig:
        default = cls()
        return cls(
            model_config_ref=str(data.get("model_config_ref", default.model_config_ref) or ""),
            max_iterations=int(data.get("max_iterations", default.max_iterations)),
            warning_turns=int(data.get("warning_turns", default.warning_turns)),
            max_report_chars=int(data.get("max_report_chars", default.max_report_chars)),
            max_briefing_chars=int(data.get("max_briefing_chars", default.max_briefing_chars)),
        )


def load_research_subagent_config(config_path: str | Path) -> ResearchSubagentConfig:
    """Read the ``research_subagent:`` block of an ``orchestrating.yaml``; a missing file or block gives defaults."""
    data = _read_yaml(Path(config_path).expanduser().resolve())
    block = data.get("research_subagent")
    return ResearchSubagentConfig.from_dict(block if isinstance(block, dict) else {})
