# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace's models on CO-RSI's metered model keep Wallace's request policy: the model's own output limit and name,
and reasoning never turned off."""

import asyncio

import pytest

from corsi.substrate.configuration import ConfigurationError
from library.algorithms.wallace.config import normalize_config
from library.algorithms.wallace.operators._shared.wallace.corsi.models import MeteredAgentModel, MeteredChat


class Calls:
    def __init__(self):
        self.requests = []

    async def invoke(self, **kwargs):
        self.requests.append(kwargs)
        return type("Reply", (), {"content": "ok"})()

    async def stream(self, **kwargs):
        self.requests.append(kwargs)
        yield "chunk"


def _stream(model):
    async def collect():
        return [chunk async for chunk in model.stream([{"role": "user", "content": "x"}])]

    return asyncio.run(collect())


def test_calls_carry_no_reasoning_and_no_output_limit_of_their_own():
    calls = Calls()
    asyncio.run(MeteredChat(calls)([{"role": "user", "content": "x"}]))
    model = MeteredAgentModel(calls)
    asyncio.run(model.invoke([{"role": "user", "content": "x"}], max_tokens=10, max_completion_tokens=10, model="o"))
    _stream(model)
    assert all("reasoning" not in request for request in calls.requests), "The model's own reasoning applies"
    assert all(key not in calls.requests[1] for key in ("max_tokens", "max_completion_tokens", "model"))
    assert calls.requests[0]["tools"] is None


def test_the_config_has_no_switch_to_turn_reasoning_off():
    with pytest.raises(ConfigurationError, match="keep_reasoning"):
        normalize_config(dict(metric="score", keep_reasoning=False))
