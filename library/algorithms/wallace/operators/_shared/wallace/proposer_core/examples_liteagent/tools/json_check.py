"""Example tool: whether a text is valid JSON, and where it breaks."""

import json

# What the model sees: each tool's name, description and parameters, a JSON Schema of its arguments.
TOOLS = [
    {
        "name": "check_json",
        "description": "Check whether a text is valid JSON. On an error, gives its line, column and message.",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "The JSON text to check."}},
            "required": ["text"],
        },
    },
]


async def check_json(args, invocation):
    # args holds the model's arguments, as parameters describes them; invocation.context.working_dir is the task's
    # folder.
    try:
        json.loads(str(args.get("text", "")))
    except json.JSONDecodeError as exc:
        # An error: the model sees "Tool check_json error: " and the message.
        raise ValueError(f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}") from None
    # A result: the model sees the text returned.
    return "valid JSON"
