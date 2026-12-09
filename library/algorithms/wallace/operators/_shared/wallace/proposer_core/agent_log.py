# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The agent proposer's log: every model reply and tool call of a draw's agents, one JSON line each.

``proposer/agent_log.jsonl`` in the candidate folder.  ``AgentLogRail`` writes it for the
main agent (``agent: "main"``) and for the research subagents (``agent: "task_researcher"``).
Each line has ``agent``, ``turn`` (the agent's ReAct iteration), ``event`` and:

- ``"model"``: one model reply: ``text``, ``reasoning`` and ``tool_calls`` (name and arguments).
- ``"tool"``: one tool call: ``tool``, ``args`` and ``result``, the text the agent was shown.
  The main agent's ``task_tool`` lines hold each research question and its report.
- ``"model_error"`` / ``"tool_error"``: a failed call, with ``error``, and ``retry_attempt``
  for a model call.

Lines are appended as the agents work, so a draw that fails still leaves what it did.
Research subagents run at the same time; their lines interleave, and ``session`` tells
them apart.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

from openjiuwen.core.single_agent.rail.base import AgentCallbackContext, AgentRail

from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import _error_message


class AgentLog:
    """One draw's ``agent_log.jsonl``; safe to append from several agents at once."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def append(self, entry: dict[str, Any]) -> None:
        line = json.dumps({"time": round(time.time(), 3), **entry}, ensure_ascii=False, default=str)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(line + "\n")


class AgentLogRail(AgentRail):
    """Write one agent's model replies and tool calls to an ``AgentLog``.

    Runs last (priority 1), so it logs what the other rails left.  Logging never stops
    the agent: a write that fails is dropped.
    """

    priority = 1

    def __init__(self, log: AgentLog, agent: str) -> None:
        super().__init__()
        self._log = log
        self._agent = agent

    async def after_model_call(self, ctx: AgentCallbackContext) -> None:
        response = getattr(ctx.inputs, "response", None)
        if response is None:
            return
        calls = [
            {"name": getattr(call, "name", ""), "arguments": getattr(call, "arguments", "")}
            for call in (getattr(response, "tool_calls", None) or [])
        ]
        await self._write(
            ctx,
            "model",
            text=_text(getattr(response, "content", "")),
            reasoning=_text(getattr(response, "reasoning_content", "")),
            tool_calls=calls,
        )

    async def on_model_exception(self, ctx: AgentCallbackContext) -> None:
        await self._write(ctx, "model_error", error=_error(ctx.exception), retry_attempt=ctx.retry_attempt)

    async def after_tool_call(self, ctx: AgentCallbackContext) -> None:
        inputs = ctx.inputs
        message = getattr(inputs, "tool_msg", None)
        result = getattr(message, "content", None) if message is not None else None
        if result is None:
            result = getattr(inputs, "tool_result", None)
        await self._write(
            ctx, "tool", tool=getattr(inputs, "tool_name", ""), args=getattr(inputs, "tool_args", None), result=result
        )

    async def on_tool_exception(self, ctx: AgentCallbackContext) -> None:
        inputs = ctx.inputs
        await self._write(
            ctx,
            "tool_error",
            tool=getattr(inputs, "tool_name", ""),
            args=getattr(inputs, "tool_args", None),
            error=_error(ctx.exception),
        )

    async def _write(self, ctx: AgentCallbackContext, event: str, **fields: Any) -> None:
        session = ctx.session.get_session_id() if hasattr(ctx.session, "get_session_id") else None
        try:
            await asyncio.to_thread(
                self._log.append,
                {
                    "agent": self._agent,
                    "session": session,
                    "turn": getattr(ctx.inputs, "react_iteration", None),
                    "event": event,
                    **fields,
                },
            )
        except Exception:  # noqa: BLE001 - logging must never stop the agent
            pass


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ("" if value is None else str(value))


def _error(exc: BaseException | None) -> str:
    """The error's type and message, with keys and tokens blanked."""
    if exc is None:
        return ""
    return f"{type(exc).__name__}: {_error_message(exc)}"
