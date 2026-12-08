# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Importable agent-core client configuration; secrets are resolved only in workers."""

import os


class AgentCoreClient:
    metering = "external"
    retry_safe = True

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        from urllib.parse import urlsplit

        from corsi.substrate.configuration import ConfigurationError, fields, integer, number, text

        result = fields(
            config,
            {"timeout": 30, "max_tokens": 4096, "temperature": None},
            ("model", "client_provider", "api_base", "api_key_env"),
        )
        for key in ("model", "client_provider", "api_base", "api_key_env"):
            text(result[key], key)
        if not result["api_key_env"].isidentifier():
            raise ConfigurationError("api_key_env", "Expected an environment variable name")
        url = urlsplit(result["api_base"])
        url_error = "Expected an HTTP service URL without credentials"
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ConfigurationError("api_base", url_error)
        if url.username or url.password:
            raise ConfigurationError("api_base", url_error)
        if url.query or url.fragment:
            raise ConfigurationError("api_base", url_error)
        number(result["timeout"], "timeout")
        integer(result["max_tokens"], "max_tokens", 1)
        if result["temperature"] is not None:
            number(result["temperature"], "temperature", inclusive=True)
        return result

    def __init__(
        self,
        *,
        model,
        client_provider,
        api_base,
        api_key_env,
        timeout=30,
        max_tokens=4096,
        temperature=None,
    ):
        from openjiuwen.core.foundation.llm import Model, ModelClientConfig, ModelRequestConfig

        self.model = Model(
            ModelClientConfig(
                client_provider=client_provider,
                api_base=api_base,
                api_key=os.environ[api_key_env],
                timeout=timeout,
                max_retries=0,
                # Synchronous operators can run each request in a new event loop.
                use_shared_llm_http_client=False,
            ),
            ModelRequestConfig(model=model, max_tokens=max_tokens, temperature=temperature),
        )

    async def invoke(self, *, messages, **kwargs):
        """One model call. ``messages`` are ``{"role", "content"}`` dicts of the system and the user, or
        agent-core messages as an agent's conversation holds them (its replies with tool calls, tool results),
        passed through as they are."""
        try:
            return await self.model.invoke(messages=_typed(messages), **kwargs)
        except Exception as exc:
            _raise_transient(exc)
            raise

    async def stream(self, *, messages, **kwargs):
        """``invoke``'s call, streamed: the chunks as agent-core's model yields them."""
        try:
            async for chunk in self.model.stream(messages=_typed(messages), **kwargs):
                yield chunk
        except Exception as exc:
            _raise_transient(exc)
            raise


def _typed(messages):
    """Each message as agent-core's message class; a message that already is one stays as it is."""
    from openjiuwen.core.foundation.llm import BaseMessage, SystemMessage, UserMessage

    classes = {"system": SystemMessage, "user": UserMessage}
    typed_messages = []
    for message in messages:
        if isinstance(message, BaseMessage):
            typed_messages.append(message)
            continue
        role = message["role"]
        message_class = classes.get(role)
        if message_class is None:
            raise KeyError(role)
        typed_messages.append(message_class(content=message["content"]))
    return typed_messages


def _raise_transient(exc):
    """Raise a retryable ``AdapterError`` when ``exc`` or one of its causes is a transient model failure."""
    from corsi.contracts.benchmark import AdapterError

    cause, seen = exc, set()
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        status = getattr(cause, "status_code", None)
        transient = isinstance(cause, (TimeoutError, ConnectionError)) or (
            type(status) is int and (status in (408, 429) or 500 <= status < 600)
        )
        if transient:
            failure = AdapterError(f"Transient model failure: {type(cause).__name__}", retryable=True)
            failure.usage_metadata = getattr(exc, "usage_metadata", None)
            failure.response_model = getattr(exc, "response_model", None)
            raise failure from exc
        cause = cause.__cause__ or getattr(cause, "cause", None) or cause.__context__
