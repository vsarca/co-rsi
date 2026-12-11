# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Importable agent-core client configuration; secrets are resolved only in workers."""

import os


class AgentCoreClient:
    metering = "external"
    retry_safe = True
    #: The call settings and their defaults; the other fields name the model, its endpoint and its key.
    SETTINGS = {"timeout": 30, "max_tokens": 4096, "temperature": None, "reasoning": None, "endpoint_profile": None}

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        from urllib.parse import urlsplit

        from corsi.substrate.configuration import ConfigurationError, fields, text

        result = fields(config, cls.SETTINGS, ("model", "client_provider", "api_base", "api_key_env"))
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
        return cls.normalize_settings(result)

    @classmethod
    def normalize_settings(cls, result):
        """Check the call settings (``SETTINGS``) of a configuration that holds them all."""
        from corsi.substrate.configuration import integer, number

        number(result["timeout"], "timeout")
        # None sends no output limit: the model's own limit applies.
        if result["max_tokens"] is not None:
            integer(result["max_tokens"], "max_tokens", 1)
        if result["temperature"] is not None:
            number(result["temperature"], "temperature", inclusive=True)
        return _model_options(result)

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
        reasoning=None,
        endpoint_profile=None,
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
                **({"endpoint_profile": endpoint_profile} if endpoint_profile is not None else {}),
            ),
            ModelRequestConfig(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                **({"reasoning": reasoning} if reasoning is not None else {}),
            ),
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


def _model_options(result):
    """Check the optional agent-core model settings; an unset one is left out, so configurations written before
    these settings existed keep their identity.

    - ``reasoning``: agent-core's provider-neutral reasoning intent (``mode``: auto, enabled or disabled;
      ``effort``; ``budget_tokens``), which agent-core translates for the provider;
    - ``endpoint_profile``: the OpenAI-compatible dialect of the endpoint (for example ``vllm``), which decides
      that translation for a self-hosted server.
    """
    from corsi.substrate.configuration import ConfigurationError, text

    for key in ("reasoning", "endpoint_profile"):
        if result[key] is None:
            result.pop(key)
    if "endpoint_profile" in result:
        text(result["endpoint_profile"], "endpoint_profile")
    if "reasoning" in result:
        from openjiuwen.core.foundation.llm import ReasoningConfig

        error = "Expected agent-core reasoning settings: mode (auto, enabled, disabled), effort, budget_tokens"
        if not isinstance(result["reasoning"], dict):
            raise ConfigurationError("reasoning", error)
        try:
            ReasoningConfig.model_validate(result["reasoning"])
        except ValueError as exc:
            raise ConfigurationError("reasoning", error) from exc
    return result


class EnvironmentModelClient(AgentCoreClient):
    """The Worker's model itself, for operators that call it with their own messages or run their own agents on it:
    an Experiment's ``agent.worker`` with ``kind: llm``.

    Environment variables name the model, its endpoint and its key. They are read in the operator's process, as a
    Harness Worker reads its model's (``native_llm``), so neither the endpoint nor the key enters the Recipe or the
    run's identity. Every other setting is ``AgentCoreClient``'s.
    """

    #: The configuration fields that name the environment variables.
    ENVIRONMENT = ("api_key_env", "base_url_env", "model_env")
    #: A Worker's call may write a long reply, so its default timeout is longer than ``AgentCoreClient``'s.
    SETTINGS = dict(AgentCoreClient.SETTINGS, timeout=600)

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        from corsi.substrate.configuration import ConfigurationError, fields, text

        result = fields(config, dict(cls.SETTINGS, client_provider="OpenAI"), cls.ENVIRONMENT)
        for key in cls.ENVIRONMENT:
            text(result[key], key)
            if not result[key].isidentifier():
                raise ConfigurationError(key, "Expected an environment variable name")
        text(result["client_provider"], "client_provider")
        return cls.normalize_settings(result)

    def __init__(self, *, api_key_env, base_url_env, model_env, client_provider="OpenAI", **settings):
        unset = [name for name in (api_key_env, base_url_env, model_env) if not os.environ.get(name)]
        if unset:
            raise ValueError(f"Worker model environment is unset: {', '.join(unset)}")
        super().__init__(
            model=os.environ[model_env].removeprefix("openai/"),
            client_provider=client_provider,
            api_base=os.environ[base_url_env],
            api_key_env=api_key_env,
            **dict(self.SETTINGS, **settings),
        )
