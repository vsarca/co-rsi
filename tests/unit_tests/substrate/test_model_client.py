# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Agent-core model configuration and error adaptation without network calls."""

import pytest


def test_release_client_configuration_and_messages_are_adapted_without_network(monkeypatch):
    import asyncio

    import openjiuwen.core.foundation.llm as llm

    from corsi.substrate.metering.model_client import AgentCoreClient

    captured = {}

    class Model:
        def __init__(self, client, request):
            captured.update(client=client, request=request)

        async def invoke(self, **kwargs):
            captured.update(kwargs)
            return "response"

    monkeypatch.setattr(llm, "Model", Model)
    monkeypatch.setenv("CORSI_TEST_MODEL_KEY", "offline-test-value")
    client = AgentCoreClient(
        model="configured-model",
        client_provider="OpenAI",
        api_base="https://example.invalid/v1",
        api_key_env="CORSI_TEST_MODEL_KEY",
        timeout=12,
        max_tokens=150,
    )
    assert (
        asyncio.run(
            client.invoke(
                messages=[
                    dict(role="system", content="instruction"),
                    dict(role="user", content="data"),
                ]
            )
        )
        == "response"
    )
    assert captured["client"].max_retries == 0 and captured["client"].timeout == 12
    assert captured["request"].model_name == "configured-model" and captured["request"].max_tokens == 150
    assert isinstance(captured["messages"][0], llm.SystemMessage)
    assert isinstance(captured["messages"][1], llm.UserMessage)


def test_release_client_transient_error_uses_stage_recovery():
    import asyncio

    from corsi.contracts.benchmark import AdapterError
    from corsi.substrate.metering.model_client import AgentCoreClient

    class Model:
        async def invoke(self, **kwargs):
            raise RuntimeError("wrapped provider error") from TimeoutError("transport timeout")

    client = object.__new__(AgentCoreClient)
    client.model = Model()
    with pytest.raises(AdapterError) as error:
        asyncio.run(client.invoke(messages=[]))
    assert error.value.retryable


def test_the_model_worker_reads_its_model_from_the_environment(monkeypatch):
    import asyncio

    import openjiuwen.core.foundation.llm as llm

    from corsi.substrate.configuration import ConfigurationError
    from corsi.substrate.metering.model_client import EnvironmentModelClient

    captured = {}

    class Model:
        def __init__(self, client, request):
            captured.update(client=client, request=request)

        async def invoke(self, **kwargs):
            return "response"

    names = dict(api_key_env="CORSI_TEST_KEY", base_url_env="CORSI_TEST_BASE", model_env="CORSI_TEST_MODEL")
    with pytest.raises(ConfigurationError):
        EnvironmentModelClient.normalize_config(dict(names, model_env="not a name"), base_dir=None)
    config = EnvironmentModelClient.normalize_config(names, base_dir=None)
    assert config == dict(names, timeout=600, max_tokens=4096, temperature=None, client_provider="OpenAI")
    with pytest.raises(ValueError, match="CORSI_TEST_KEY, CORSI_TEST_BASE, CORSI_TEST_MODEL"):
        EnvironmentModelClient(**config)
    monkeypatch.setattr(llm, "Model", Model)
    for name, value in (
        ("CORSI_TEST_KEY", "k"),
        ("CORSI_TEST_BASE", "https://example.invalid/v1"),
        ("CORSI_TEST_MODEL", "openai/worker"),
    ):
        monkeypatch.setenv(name, value)
    client = EnvironmentModelClient(**config)
    assert asyncio.run(client.invoke(messages=[dict(role="user", content="x")])) == "response"
    assert captured["request"].model_name == "worker" and captured["client"].api_base == "https://example.invalid/v1"
    assert captured["client"].timeout == 600 and captured["request"].max_tokens == 4096
