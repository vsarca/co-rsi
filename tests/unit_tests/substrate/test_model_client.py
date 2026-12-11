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


def test_an_agents_conversation_and_tools_reach_the_provider_and_the_reply_streams(monkeypatch):
    """An agent on the operator's model sends its replies with tool calls and the tool results as agent-core
    messages; the client passes them through, and ``stream`` gives the same call streamed."""
    import asyncio
    import json

    from openjiuwen.core.foundation.llm import (
        AssistantMessage,
        SystemMessage,
        ToolCall,
        ToolMessage,
        UserMessage,
    )

    from corsi.substrate.metering.model_client import AgentCoreClient
    from tests.support.liteagent_http import provider

    conversation = [
        SystemMessage(content="instruction"),
        UserMessage(content="Count the files."),
        AssistantMessage(
            content="",
            tool_calls=[ToolCall(id="call-1", type="function", name="shell", arguments='{"command": "ls"}')],
        ),
        ToolMessage(content="a.txt\nb.txt", tool_call_id="call-1"),
    ]
    tools = [
        dict(
            type="function",
            function=dict(
                name="shell",
                description="Run a command.",
                parameters=dict(
                    type="object",
                    properties=dict(command=dict(type="string")),
                    required=["command"],
                ),
            ),
        ),
    ]
    with provider() as (config, requests):
        monkeypatch.setenv("CORSI_TEST_MODEL_KEY", config["api_key"])
        client = AgentCoreClient(
            model=config["model_name"],
            client_provider="OpenAI",
            api_base=config["base_url"],
            api_key_env="CORSI_TEST_MODEL_KEY",
        )
        reply = asyncio.run(client.invoke(messages=conversation, tools=tools))

        async def streamed():
            return [chunk async for chunk in client.stream(messages=conversation, tools=tools)]

        chunks = asyncio.run(streamed())

    assert reply.content == "42"
    assert "".join(str(chunk.content or "") for chunk in chunks) == "42"
    sent, streamed_request = requests
    assert [message["role"] for message in sent["messages"]] == ["system", "user", "assistant", "tool"]
    call = sent["messages"][2]["tool_calls"][0]
    assert (call["id"], call["function"]["name"], json.loads(call["function"]["arguments"])) == (
        "call-1",
        "shell",
        {"command": "ls"},
    )
    assert sent["messages"][3] == {"role": "tool", "content": "a.txt\nb.txt", "tool_call_id": "call-1"}
    assert [tool["function"]["name"] for tool in sent["tools"]] == ["shell"]
    assert streamed_request["stream"] is True and streamed_request["messages"] == sent["messages"]


def test_a_dict_message_of_another_role_is_still_refused():
    import asyncio

    from corsi.substrate.metering.model_client import AgentCoreClient

    class Model:
        async def invoke(self, **kwargs):
            raise AssertionError("A refused message must not reach the model")

    client = object.__new__(AgentCoreClient)
    client.model = Model()
    with pytest.raises(KeyError):
        asyncio.run(client.invoke(messages=[dict(role="assistant", content="hi")]))


def test_the_client_sends_its_reasoning_settings_as_its_endpoint_takes_them(monkeypatch):
    """``reasoning`` and ``endpoint_profile`` reach agent-core, which writes them for the endpoint: on a vLLM
    endpoint, Qwen's chat-template switch; a call's own ``reasoning`` replaces the configured one."""
    import asyncio

    from corsi.substrate.configuration import ConfigurationError
    from corsi.substrate.metering.model_client import AgentCoreClient
    from tests.support.liteagent_http import provider

    names = dict(model="worker", client_provider="OpenAI", api_base="http://127.0.0.1:1/v1", api_key_env="CORSI_KEY")
    assert AgentCoreClient.normalize_config(names, base_dir=None) == dict(
        names, timeout=30, max_tokens=4096, temperature=None
    ), "Unset settings stay out of the configuration, so existing Recipes keep their identity"
    with pytest.raises(ConfigurationError, match="reasoning"):
        AgentCoreClient.normalize_config(dict(names, reasoning=dict(mode="sometimes")), base_dir=None)
    with pytest.raises(ConfigurationError, match="reasoning"):
        AgentCoreClient.normalize_config(dict(names, reasoning="high"), base_dir=None)
    with pytest.raises(ConfigurationError, match="endpoint_profile"):
        AgentCoreClient.normalize_config(dict(names, endpoint_profile=""), base_dir=None)
    with pytest.raises(ConfigurationError, match="max_tokens"):
        AgentCoreClient.normalize_config(dict(names, max_tokens=0), base_dir=None)
    with provider() as (llm, requests):
        config = AgentCoreClient.normalize_config(
            dict(names, api_base=llm["base_url"], reasoning=dict(mode="enabled"), endpoint_profile="vllm"),
            base_dir=None,
        )
        assert config["reasoning"] == dict(mode="enabled") and config["endpoint_profile"] == "vllm"
        monkeypatch.setenv("CORSI_KEY", llm["api_key"])
        client = AgentCoreClient(**config)
        asyncio.run(client.invoke(messages=[dict(role="user", content="x")]))
        asyncio.run(client.invoke(messages=[dict(role="user", content="x")], reasoning=dict(mode="disabled")))
    configured, overridden = requests
    assert configured["chat_template_kwargs"] == {"enable_thinking": True}
    assert overridden["chat_template_kwargs"] == {"enable_thinking": False}


def test_the_client_can_send_no_output_limit(monkeypatch):
    """``max_tokens: null`` sends no output limit, so the model's own limit applies; the default still sends 4096."""
    import asyncio

    from corsi.substrate.metering.model_client import AgentCoreClient
    from tests.support.liteagent_http import provider

    with provider() as (llm, requests):
        monkeypatch.setenv("CORSI_KEY", llm["api_key"])
        names = dict(model="worker", client_provider="OpenAI", api_base=llm["base_url"], api_key_env="CORSI_KEY")
        unlimited = AgentCoreClient.normalize_config(dict(names, max_tokens=None), base_dir=None)
        assert unlimited["max_tokens"] is None
        for config in (unlimited, AgentCoreClient.normalize_config(names, base_dir=None)):
            asyncio.run(AgentCoreClient(**config).invoke(messages=[dict(role="user", content="x")]))
    sent_unlimited, sent_default = requests
    assert "max_tokens" not in sent_unlimited and "max_completion_tokens" not in sent_unlimited
    assert sent_default["max_tokens"] == 4096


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
