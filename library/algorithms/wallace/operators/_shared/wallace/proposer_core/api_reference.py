# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""What the agent proposer is shown of the openjiuwen API, when it may write tools or rails.

``EXAMPLES`` holds a tool and a rail, under the virtual paths the proposer knows, that pass every
check a candidate gets; the system prompt shows them (``render_examples``).  ``API`` lists the
classes the lookup tool gives the source of: those the examples import, and the types their methods
are given.  Tests keep both true: the examples pass the checks, every openjiuwen name they import is
listed, and every listed name resolves.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
from collections.abc import Sequence
from pathlib import Path

from openjiuwen.core.foundation.tool import LocalFunction, tool

from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import CODE_SURFACES, FOLDERS

LOOKUP_TOOL = "lookup_api"
EXAMPLES = Path(__file__).parent / "examples"
#: A LiteAgent package's example tool and rail: its own form of both (``liteagent_layout``).
LITEAGENT_EXAMPLES = Path(__file__).parent / "examples_liteagent"

_TOOL = "openjiuwen.core.foundation.tool"
_RAIL = "openjiuwen.core.single_agent.rail"
_LLM = "openjiuwen.core.foundation.llm"
#: Each class the lookup tool gives, and the module it is imported from.
API = {
    "Tool": _TOOL,
    "ToolCard": _TOOL,
    "ToolOutput": _TOOL,
    "AgentRail": _RAIL,
    "AgentCallbackContext": _RAIL,
    "AgentCallbackEvent": _RAIL,
    "InvokeInputs": _RAIL,
    "ModelCallInputs": _RAIL,
    "ToolCallInputs": _RAIL,
    "AssistantMessage": _LLM,
    "ToolCall": _LLM,
    "ToolMessage": _LLM,
}


def render_examples(surfaces: Sequence[str], layout: str = "plugin") -> str:
    """The example files of the code surfaces among ``surfaces``, each under its virtual path; empty with none.
    ``layout`` ``"liteagent"`` gives a LiteAgent package's own forms of them."""
    folder = LITEAGENT_EXAMPLES if layout == "liteagent" else EXAMPLES
    return "\n\n".join(
        f"{FOLDERS[surface]}/{path.name}\n```python\n{path.read_text(encoding='utf-8').strip()}\n```"
        for surface in CODE_SURFACES
        if surface in surfaces
        for path in sorted((folder / FOLDERS[surface]).glob("*.py"))
    )


def api(layout: str = "plugin") -> dict[str, str]:
    """The classes the lookup tool gives for ``layout``: a LiteAgent tool is a function, so no Tool classes."""
    if layout == "liteagent":
        return {name: module for name, module in API.items() if module != _TOOL}
    return API


def lookup(name: str, layout: str = "plugin") -> str:
    """The source of one class ``api(layout)`` lists, or a reply naming those it lists."""
    listed = api(layout)
    module = listed.get(name.strip())
    if module is None:
        return f"{name!r} is not listed. Listed: {', '.join(listed)}."
    return inspect.getsource(getattr(importlib.import_module(module), name.strip()))


def lookup_tool(layout: str = "plugin") -> LocalFunction:
    """The proposer's tool for ``lookup``."""

    @tool(
        name=LOOKUP_TOOL,
        description=(
            "Give the source of an openjiuwen class that tools and rails use, with its docstrings and type hints. "
            f"Read it for a detail the example tool and rail do not show. Classes: {', '.join(api(layout))}."
        ),
        input_params={
            "type": "object",
            "properties": {"name": {"type": "string", "description": "The class's name, such as ToolCallInputs."}},
            "required": ["name"],
        },
    )
    async def lookup_api(name: str) -> str:
        return await asyncio.to_thread(lookup, name, layout)

    return lookup_api
