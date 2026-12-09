# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The model call: messages in, the assistant's text out.

- ``ChatModel``: the interface every call goes through; tests pass a fake one.
- ``ConfiguredChatModel``: the model an agent-core model config file names.
- ``call_chat_model``: one call, its usage counted under a stage name.  It retries
  short-lived failures (timeouts, rate limits, server errors) and empty or garbled
  replies, then raises the last error, so it never returns an empty reply.

A call's messages are a list of ``{"role": ..., "content": ...}`` dicts: the hypothesis
and explanation calls send one ``"system"`` and one ``"user"`` message.
"""

from __future__ import annotations

from typing import Protocol

from openjiuwen.rsi.harness_rsi.model_call import run_model_call_with_retries
from openjiuwen.rsi.usage import model_usage_stage

from library.algorithms.wallace.operators._shared.wallace.proposer_core.model_loader import load_model


class ChatModel(Protocol):
    """Extension point: one chat completion, messages in, the assistant's text out."""

    async def __call__(self, messages: list[dict[str, str]]) -> str: ...


class ConfiguredChatModel:
    """The model of an agent-core model config file, built per call.

    It adds no time limit of its own: the model client's ``timeout`` ends a stalled call.
    """

    def __init__(self, model_config_ref: str) -> None:
        self.model_config_ref = model_config_ref

    async def __call__(self, messages: list[dict[str, str]]) -> str:
        model = load_model(self.model_config_ref)
        response = await model.invoke(messages=messages, tools=None)
        return str(response.content)


async def call_chat_model(
    chat: ChatModel,
    messages: list[dict[str, str]],
    *,
    stage: str,
    operation_name: str,
    max_retries: int,
) -> str:
    """One call of ``chat``, its usage counted under ``stage``.

    Retried on short-lived failures (timeouts, rate limits, server errors), with a
    growing wait, and at once on an empty or garbled reply; when the retries run out
    it raises the last error, so it never returns an empty reply.  ``operation_name``
    names the call in retry logs and error messages; ``max_retries`` is the number of
    retries after the first attempt (see ``harness_rsi/model_call.py``).
    """

    async def call() -> str:
        return await chat(messages)

    return await model_usage_stage(stage)(run_model_call_with_retries)(
        call,
        operation_name=operation_name,
        max_retries=max_retries,
    )
