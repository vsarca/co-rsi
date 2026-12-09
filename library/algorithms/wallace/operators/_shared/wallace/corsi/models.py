# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CO-RSI's metered models as the models Wallace's code takes.

Wallace builds its agents (the proposer and its research subagents) on an agent-core ``Model`` and makes its
digest, hypothesis and explanation calls through a ``ChatModel`` (``async (messages) -> str``).  On CO-RSI each is
the operator call's metered model (``ctx.model``, or a ``worker.models`` model in ``ctx.models``), so every call
counts against the run's budget and shows in its usage report.

As Wallace's own model loader does (``proposer_core/model_loader.py``), a call's own output limit is dropped, and
so is the model name an agent passes with a call: the metered client calls the model the Recipe configured, with
its configured limit.  Wallace's configs leave that limit unset (``max_tokens: null``), so no output limit is sent.

Reasoning is never turned off: a call carries no reasoning setting of its own, so the model's configured
reasoning applies.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any

from openjiuwen.core.foundation.llm import (
    AssistantMessage,
    BaseMessage,
    Model,
    ModelRequestConfig,
    SystemMessage,
    UserMessage,
)

#: Call options the metered model decides itself.
_DROPPED = frozenset({"max_tokens", "max_completion_tokens", "model"})
_CLASSES = {"system": SystemMessage, "user": UserMessage, "assistant": AssistantMessage}


class MeteredAgentModel(Model):
    """An agent-core ``Model`` whose calls go to a CO-RSI metered model (``ModelCalls``)."""

    def __init__(self, calls: Any, name: str = "") -> None:  # noqa: D107 - no client of its own to configure
        self._calls = calls
        self.model_config = ModelRequestConfig(model=name or "corsi-metered")
        self.model_client_config = None

    async def invoke(self, messages: Any, **kwargs: Any) -> AssistantMessage:
        return await self._calls.invoke(messages=_typed(messages), **_options(kwargs))

    async def stream(self, messages: Any, **kwargs: Any) -> AsyncIterator[Any]:
        async for chunk in self._calls.stream(messages=_typed(messages), **_options(kwargs)):
            yield chunk


class MeteredChat:
    """Wallace's ``ChatModel`` on a CO-RSI metered model: the reply's text."""

    def __init__(self, calls: Any) -> None:
        self._calls = calls

    async def __call__(self, messages: list[dict[str, str]]) -> str:
        response = await self._calls.invoke(messages=_typed(messages), tools=None)
        return str(response.content)


def named_model(ctx: Any, name: str) -> Any:
    """The Worker's metered model named ``name`` (``worker.models.<name>``), else the call's model."""
    models: Mapping[str, Any] = getattr(ctx, "models", None) or {}
    model = models.get(name) or ctx.model
    if model is None:
        raise ValueError("Wallace's operators need a model: give the Recipe a worker")
    return model


def _typed(messages: Any) -> list[BaseMessage]:
    """Agent-core messages: a dict of the system, the user or the model (Wallace's retry asks hold the model's
    earlier reply) becomes its message class; a message object stays as it is."""
    if isinstance(messages, str):
        return [UserMessage(content=messages)]
    typed = []
    for message in messages:
        if isinstance(message, BaseMessage):
            typed.append(message)
        else:
            typed.append(_CLASSES[message["role"]](content=message["content"]))
    return typed


def _options(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in kwargs.items() if key not in _DROPPED}
