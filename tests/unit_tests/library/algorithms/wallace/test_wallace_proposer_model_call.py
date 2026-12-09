# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The shared model call (``proposer_core/model_call.py``) and ``ProposerBase``'s use of it.

No model and no network: a scripted chat model returns set replies and reports
one usage record per call.
"""

import pytest
from openjiuwen.rsi.harness_rsi.model_call import RetryableModelOutputError
from openjiuwen.rsi.usage import ModelUsageObserver, record_model_usage

from library.algorithms.wallace.operators._shared.wallace.proposer_core import base
from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import AgentProposerConfig
from library.algorithms.wallace.operators._shared.wallace.proposer_core.model_call import call_chat_model
from tests.unit_tests.library.algorithms.wallace._wallace_proposer_helpers import _ScriptedProposer

MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "task"}]


class _ScriptedChat:
    """A ``ChatModel`` that returns its replies in order; a reply that is an exception is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def __call__(self, messages):
        self.calls.append(messages)
        await record_model_usage(
            model="scripted", call_id=f"call-{len(self.calls)}", usage={"input_tokens": 1, "output_tokens": 1}
        )
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.mark.asyncio
async def test_an_empty_reply_is_retried_and_every_attempt_counts_under_the_stage(tmp_path):
    chat = _ScriptedChat("", "ok")
    events = []

    async def sink(event):
        events.append(event)

    async with ModelUsageObserver(sink).observe() as observer:
        await observer.bind({"task_id": "unit"}, tmp_path)
        reply = await call_chat_model(chat, MESSAGES, stage="digest", operation_name="digester.digest", max_retries=1)

    assert reply == "ok"
    assert chat.calls == [MESSAGES, MESSAGES], "The retry sends the same messages again"
    assert [event.stage_ref for event in events] == ["digest", "digest"], "Every attempt counts under the stage"


@pytest.mark.asyncio
async def test_a_reply_that_stays_empty_raises_once_the_retries_run_out():
    chat = _ScriptedChat("", "", "")
    with pytest.raises(RetryableModelOutputError):
        await call_chat_model(chat, MESSAGES, stage="digest", operation_name="digester.digest", max_retries=1)
    assert len(chat.calls) == 2, "max_retries counts the retries after the first attempt"


@pytest.mark.asyncio
async def test_an_error_that_is_not_short_lived_is_raised_without_a_retry():
    chat = _ScriptedChat(RuntimeError("boom"), "never reached")
    with pytest.raises(RuntimeError, match="boom"):
        await call_chat_model(chat, MESSAGES, stage="digest", operation_name="digester.digest", max_retries=3)
    assert len(chat.calls) == 1


@pytest.mark.asyncio
async def test_a_proposer_passes_its_chat_stage_operation_name_and_retry_setting(monkeypatch):
    seen = []

    async def fake_call_chat_model(chat, messages, *, stage, operation_name, max_retries):
        seen.append((chat, messages, stage, operation_name, max_retries))
        return "reply"

    monkeypatch.setattr(base, "call_chat_model", fake_call_chat_model)
    chat = _ScriptedChat()
    proposer = _ScriptedProposer(config=AgentProposerConfig(max_transport_retries=7), tasks_by_id={}, chat=chat)

    assert await proposer._call(MESSAGES, stage="explain") == "reply"
    assert await proposer._call(MESSAGES, stage="propose") == "reply"
    assert seen == [
        (chat, MESSAGES, "explain", "scripted_proposer.explain", 7),
        (chat, MESSAGES, "propose", "scripted_proposer.propose", 7),
    ]
