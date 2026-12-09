# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""``WallaceAnomalyRail``: the harness's model-anomaly rail, with a bigger and capped transient-retry budget.

The harness puts a ``ModelAnomalyDetectionRail`` on every DeepAgent; Wallace puts this one on each of its
agents (plain ``ReActAgent``s).  It retries a model call
that failed transiently in place (``ctx.request_retry``), so the agent keeps its conversation
and everything its tools did, and it decides from what the failure says: the status code and
headers along the exception chain (``Retry-After``, ``x-should-retry``), quota errors that never
pass, and whether part of the reply was already streamed.

Two of its defaults do not fit a Wallace agent, which makes many model calls in one run:

- ``transient_max_retries`` is 3 for the whole run, not per call.  Wallace sets it from
  ``max_transport_retries``.  The count also starts again once it runs out.
- its wait doubles with no limit (``2 s * 2**n``), which a bigger budget would make hours long.
  Here it is capped at ``max_delay_seconds``.  A server's own ``Retry-After`` (core accepts up
  to 60 s) is still waited out in full.

Its counters live on the rail, so each agent needs its own instance.  A research subagent's rails
are shared by every subagent the draw spawns, so ``fork_for_agent`` gives each spawned subagent its
own copy (``ResearchSubagent.spawn`` calls it).
"""

from __future__ import annotations

from openjiuwen.core.common.logging import logger
from openjiuwen.core.single_agent.rail.base import AgentCallbackContext
from openjiuwen.harness.rails.model_anomaly_detection_rail import ModelAnomalyDetectionRail

#: The first wait after a transient failure; it doubles each retry, up to ``max_delay_seconds``.
DEFAULT_BASE_DELAY_SECONDS = 2.0
#: The longest wait Wallace chooses itself, when the server gives no ``Retry-After``.
DEFAULT_MAX_DELAY_SECONDS = 30.0


class WallaceAnomalyRail(ModelAnomalyDetectionRail):
    """``ModelAnomalyDetectionRail`` with ``max_retries`` transient retries per run, and a capped wait."""

    def __init__(
        self,
        max_retries: int,
        *,
        base_delay_seconds: float = DEFAULT_BASE_DELAY_SECONDS,
        max_delay_seconds: float = DEFAULT_MAX_DELAY_SECONDS,
    ) -> None:
        super().__init__(transient_max_retries=max_retries, transient_base_delay_seconds=base_delay_seconds)
        self.max_delay_seconds = max(base_delay_seconds, max_delay_seconds)

    def fork_for_agent(self) -> WallaceAnomalyRail:
        """A fresh instance with the same settings, for one spawned subagent."""
        return WallaceAnomalyRail(
            self.transient_max_retries,
            base_delay_seconds=self.transient_base_delay_seconds,
            max_delay_seconds=self.max_delay_seconds,
        )

    def _request_transient_retry(self, ctx: AgentCallbackContext, decision) -> None:
        """Core's transient retry, with its own backoff capped at ``max_delay_seconds``."""
        current = self.transient_retry_count
        if current >= self.transient_max_retries:
            self.transient_retry_count = 0
            return
        if decision.retry_after_seconds is not None:
            delay = decision.retry_after_seconds
        else:
            delay = min(self.max_delay_seconds, self.transient_base_delay_seconds * (2**current))
        self.transient_retry_count = current + 1
        logger.warning(
            "[WallaceAnomalyRail] retrying model call after transient provider failure status=%s (%d/%d) "
            "after %.2fs backoff",
            decision.status_code if decision.status_code is not None else "none",
            current + 1,
            self.transient_max_retries,
            delay,
        )
        ctx.request_retry(delay_seconds=delay)
