# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""``load_model`` (``proposer_core/model_loader.py``): a model config file, with RSI's request policy."""

import asyncio
import json
import os
from unittest.mock import AsyncMock, patch

import pytest
import yaml
from openjiuwen.core.foundation.llm import Model

from library.algorithms.wallace.operators._shared.wallace.proposer_core.model_loader import load_model


def _config(tmp_path, request: dict, *, nested: bool = True, **block) -> str:
    model = {
        "model_client_config": {
            "client_provider": "OpenAI",
            "api_key": "${WALLACE_TEST_KEY}",
            "api_base": "https://example.invalid/v1",
            "max_retries": 5,
        },
        "model_request_config": request,
        **block,
    }
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump({"model": model} if nested else model), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("nested", [False, True])
def test_the_policy_frees_the_output_length_keeps_reasoning_and_disables_client_retries(tmp_path, monkeypatch, nested):
    monkeypatch.setenv("WALLACE_TEST_KEY", os.getenv("WALLACE_TEST_KEY", "mock-api-key"))
    request = {
        "model": "m",
        "max_tokens": 1000,
        "max_completion_tokens": 1000,
        "reasoning_effort": "high",
        "extra_body": {"thinking": {"type": "enabled"}, "max_tokens": 5, "custom": "keep"},
    }
    path = _config(tmp_path, request, nested=nested)
    before = (tmp_path / "model.yaml").read_text(encoding="utf-8")
    model = load_model(path)
    assert model.model_config.max_tokens is None and "max_completion_tokens" not in model.model_config.model_dump()
    # Reasoning is never turned off: the block's own settings are sent as written.
    assert model.model_config.reasoning is None and model.model_config.reasoning_effort == "high"
    assert model.model_config.extra_body == {"thinking": {"type": "enabled"}, "custom": "keep"}
    assert model.model_client_config.max_retries == 0
    assert model.model_client_config.api_key == os.environ["WALLACE_TEST_KEY"], "${VAR} is read from the environment"
    assert (tmp_path / "model.yaml").read_text(encoding="utf-8") == before, "the file is never changed"


def test_rsi_keep_reasoning_has_no_effect(tmp_path):
    for keep in (True, False):
        model = load_model(_config(tmp_path, {"model": "m", "reasoning": {"mode": "enabled"}}, rsi_keep_reasoning=keep))
        assert model.model_config.reasoning.mode == "enabled"
        assert model.model_config.max_tokens is None, "the output length is still the provider's"


def test_a_call_cannot_set_its_own_output_limit(tmp_path):
    model = load_model(_config(tmp_path, {"model": "m"}))
    with patch.object(Model, "invoke", new=AsyncMock(return_value="reply")) as invoke:
        assert asyncio.run(model.invoke([], max_tokens=10, max_completion_tokens=10, tools=None)) == "reply"
    assert invoke.call_args.kwargs == {"messages": [], "tools": None}


def test_an_unusable_file_raises_naming_what_is_wrong(tmp_path):
    with pytest.raises(RuntimeError, match="model_config_ref is required"):
        load_model("")
    with pytest.raises(RuntimeError, match="not found"):
        load_model(str(tmp_path / "missing.yaml"))
    (tmp_path / "list.json").write_text(json.dumps([1]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="must decode to a mapping"):
        load_model(str(tmp_path / "list.json"))
    (tmp_path / "no_client.json").write_text(json.dumps({"model_request_config": {}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="model_client_config"):
        load_model(str(tmp_path / "no_client.json"))
