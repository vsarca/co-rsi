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
