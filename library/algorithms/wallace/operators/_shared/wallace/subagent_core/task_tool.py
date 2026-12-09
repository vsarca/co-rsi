# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""``ResearchTaskTool``: the proposer's ``task_tool``, which sends one research subagent per call.

It replaces the harness's ``TaskTool``, whose ``DeepAgent`` subagents scaffold a workspace on disk.
What the model sees is kept as the harness had it: the tool's name and parameters (the harness's
English card, ``browser_capabilities`` and ``resume_task_id`` included), the subagent's final reply
as the result, "Subagent finished without output." for an empty one, and the harness's error
texts, except that a missing ``task_description`` is called by its name.  Its description is Wallace's
(``agent_prompt.TASK_TOOL_DESCRIPTION``).  Several calls in
one turn run at once: the proposer runs its tool calls in parallel.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Awaitable, Callable

from openjiuwen.core.common.exception.codes import StatusCode
from openjiuwen.core.common.exception.errors import build_error
from openjiuwen.core.common.logging import logger
from openjiuwen.core.foundation.tool import Input, Output, Tool, ToolCard
from openjiuwen.core.single_agent.agents.react_agent import ReActAgent

from library.algorithms.wallace.operators._shared.wallace.proposer_core.react import release_rails

#: The tool's name, as the harness's.
TASK_TOOL = "task_tool"
#: The result of a subagent that ended with an empty reply.
EMPTY_OUTPUT = "Subagent finished without output."

#: The harness's limit on one call, in seconds, and the variable that overrides it
#: (``openjiuwen/harness/tools/subagent/task_tool.py``'s ``resolve_subagent_task_timeout_s``).  Copied, not
#: imported, so the module does not depend on the harness's task tool in another openjiuwen version.
_TIMEOUT_SECONDS = 720.0
_TIMEOUT_ENV = "OPENJIUWEN_SUBAGENT_TASK_TIMEOUT_S"
#: Subagent types that may take a ``resume_task_id`` in the harness; none of them is Wallace's.
_RESUME_TYPES = ["browser_agent", "cua_agent"]

#: The harness's English parameters for ``task_tool``, word for word.
_PARAMETERS = {
    "type": "object",
    "properties": {
        "subagent_type": {
            "type": "string",
            "description": (
                'Required subagent type; must exactly match a name from the "Available subagent types" list above. '
                "Do not use any name that is not listed there."
            ),
        },
        "task_description": {
            "type": "string",
            "description": "Required task description with full context for the subagent",
        },
        "browser_capabilities": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Additional capability categories required by browser_agent; use an empty list for core-only tasks"
            ),
        },
        "resume_task_id": {
            "type": "string",
            "description": (
                "Only when continuing the same unfinished browser or desktop (cua_agent) task, pass the "
                "resume_task_id returned by the previous task_tool call; omit it for a new task"
            ),
        },
    },
    "required": ["subagent_type", "task_description"],
}

#: Builds one fresh subagent of a type.
SpawnSubagent = Callable[[], Awaitable[ReActAgent]]


def _timeout_seconds() -> float:
    """The limit on one call: ``_TIMEOUT_ENV`` when it is a positive number, else ``_TIMEOUT_SECONDS``."""
    try:
        value = float(os.getenv(_TIMEOUT_ENV) or 0)
    except ValueError:
        value = 0.0
    return value if value > 0 else _TIMEOUT_SECONDS


def _failed(reason: str) -> Exception:
    """The harness's error for a failed call; the model sees "Tool execution error: [182505] ... error='reason'"."""
    return build_error(StatusCode.TOOL_TASK_TOOL_INVOKED, reason=reason)


class ResearchTaskTool(Tool):
    """Send one subagent per call: ``spawn[subagent_type]`` builds it, and its final reply is the result."""

    def __init__(self, spawn: dict[str, SpawnSubagent], *, description: str) -> None:
        super().__init__(
            ToolCard(
                id=TASK_TOOL,
                name=TASK_TOOL,
                description=description,
                input_params=_PARAMETERS,
                # The tool runs a whole subagent, longer than the default limit on a tool call.
                properties={"resilience": {"timeout_s": _timeout_seconds()}},
            )
        )
        self._spawn = spawn

    async def invoke(self, inputs: Input, **kwargs) -> str:
        if not isinstance(inputs, dict):
            raise _failed(f"Invalid inputs type: {type(inputs)}")
        subagent_type = inputs.get("subagent_type")
        task = inputs.get("task_description")
        if not subagent_type or not task:
            raise _failed("Both 'subagent_type' and 'task_description' are required")
        subagent_type = str(subagent_type).strip()
        if subagent_type not in self._spawn:
            raise _failed(f"Subagent type '{subagent_type}' is not available through task_tool")
        if str(inputs.get("resume_task_id") or "").strip():
            raise _failed(f"'resume_task_id' is supported only for {_RESUME_TYPES}")

        parent = kwargs.get("session")
        parent_id = parent.get_session_id() if hasattr(parent, "get_session_id") else "session"
        session_id = f"{parent_id}_sub_{subagent_type}_{uuid.uuid4().hex[:8]}"
        logger.info("[ResearchTaskTool] sending subagent %s, session=%s", subagent_type, session_id)
        agent = None
        try:
            agent = await self._spawn[subagent_type]()
            result = await agent.invoke({"query": task, "conversation_id": session_id})
        except Exception as exc:
            logger.error("[ResearchTaskTool] Subagent: %s execution failed, error=%s", subagent_type, exc)
            raise _failed(f"Subagent {subagent_type} execution failed: {exc}") from exc
        finally:
            if agent is not None:
                await release_rails(agent)
        output = result.get("output") if isinstance(result, dict) else result
        if isinstance(result, dict) and result.get("result_type") == "error":
            logger.error("[ResearchTaskTool] Subagent: %s ended in an error: %s", subagent_type, output)
            raise _failed(f"Subagent {subagent_type} execution failed: {output or 'subagent failed'}")
        text = "" if output is None else str(output)
        return text or EMPTY_OUTPUT

    async def stream(self, inputs: Input, **kwargs) -> Output:
        raise _failed("task_tool does not stream")


__all__ = ["EMPTY_OUTPUT", "TASK_TOOL", "ResearchTaskTool", "SpawnSubagent"]
