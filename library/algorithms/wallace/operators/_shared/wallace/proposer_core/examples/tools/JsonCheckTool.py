"""Example tool: whether a text is valid JSON, and where it breaks."""

import json
from collections.abc import AsyncIterator
from typing import Any

from openjiuwen.core.foundation.tool import Tool, ToolCard, ToolOutput


class JsonCheckTool(Tool):
    def __init__(self) -> None:
        # The harness builds the class with no arguments. The card is what the model sees.
        super().__init__(
            ToolCard(
                name="check_json",
                description="Check whether a text is valid JSON. On an error, gives its line, column and message.",
                input_params={
                    "type": "object",
                    "properties": {"text": {"type": "string", "description": "The JSON text to check."}},
                    "required": ["text"],
                },
            )
        )

    async def invoke(self, inputs: dict[str, Any], **kwargs: Any) -> ToolOutput:
        # inputs holds the model's arguments, as input_params describes them.
        try:
            json.loads(str(inputs.get("text", "")))
        except json.JSONDecodeError as exc:
            # A failure: the model sees error.
            return ToolOutput(success=False, error=f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}")
        # A success: the model sees data["content"].
        return ToolOutput(success=True, data={"content": "valid JSON"})

    async def stream(self, inputs: dict[str, Any], **kwargs: Any) -> AsyncIterator[ToolOutput]:
        yield await self.invoke(inputs, **kwargs)
