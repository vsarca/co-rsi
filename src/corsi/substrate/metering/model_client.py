# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Importable agent-core client configuration; secrets are resolved only in workers."""

import os


class AgentCoreClient:
    metering = "external"
    retry_safe = True
    #: The call settings and their defaults; the other fields name the model, its endpoint and its key.
    SETTINGS = {"timeout": 30, "max_tokens": 4096, "temperature": None}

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
        from openjiuwen.core.foundation.llm import SystemMessage, UserMessage

        classes = {"system": SystemMessage, "user": UserMessage}
        try:
            typed_messages = []
            for message in messages:
                role = message["role"]
                message_class = classes.get(role)
                if message_class is None:
                    raise KeyError(role)
                typed_messages.append(message_class(content=message["content"]))
            return await self.model.invoke(messages=typed_messages, **kwargs)
        except Exception as exc:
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
            raise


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
