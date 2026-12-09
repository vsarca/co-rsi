# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The model an agent-core model config file names, with the request policy of every RSI model call."""

from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from openjiuwen.core.foundation.llm import Model, ModelClientConfig, ModelRequestConfig

_ENV_VAR = re.compile(r"\$\{(\w+)}")


def load_model(model_config_ref: str) -> Model:
    """The model of a YAML or JSON model config file: ``model_client_config`` (required) and
    ``model_request_config``, at the top or under ``model``; ``${VAR}`` is read from the environment.

    The request policy (``_request_policy``) is applied, and the model drops a call's own output limit.
    Raises ``RuntimeError`` naming the file when it cannot be read or does not make a model.
    """
    if not str(model_config_ref or "").strip():
        raise RuntimeError("model_config_ref is required")
    path = Path(model_config_ref).expanduser().resolve()
    if not path.is_file():
        raise RuntimeError(f"model_config_ref not found: {model_config_ref}")
    try:
        text = path.read_text(encoding="utf-8")
        raw = yaml.safe_load(text) if path.suffix.lower() in {".yaml", ".yml"} else json.loads(text)
    except Exception as exc:
        raise RuntimeError(f"failed to load model_config_ref {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise RuntimeError(f"model_config_ref must decode to a mapping: {path}")
    model = raw.get("model", raw)
    if not isinstance(model, dict):
        raise RuntimeError(f"model_config_ref model block must be a mapping: {path}")
    model = _request_policy(_expand_env_vars(model))
    client = model.get("model_client_config")
    if not isinstance(client, dict):
        raise RuntimeError("model_config_ref must contain a mapping field: model_client_config")
    try:
        return _NoCallOutputLimit(
            model_client_config=ModelClientConfig.model_validate(client),
            model_config=ModelRequestConfig.model_validate(model["model_request_config"]),
        )
    except Exception as exc:
        raise RuntimeError(f"failed to initialize model from {path}: {exc}") from exc


def _request_policy(model: dict[str, Any]) -> dict[str, Any]:
    """A copy of a model block with RSI's request policy:

    - the provider chooses the output length (``max_tokens`` None, no ``max_completion_tokens``);
    - reasoning is never turned off: the block's own reasoning settings are sent as written (a block's
      ``rsi_keep_reasoning``, from when RSI turned reasoning off by default, has no effect);
    - the client does not retry: ``call_chat_model`` and ``WallaceAnomalyRail`` own the retries, and SDK retries
      would make one visible attempt wait through many timeouts.
    """
    model = deepcopy(model)
    if model.get("model_request_config") is None:
        model["model_request_config"] = {}
    request = model["model_request_config"]
    if not isinstance(request, dict):
        raise RuntimeError("model_request_config must be a mapping when provided")
    request["max_tokens"] = None
    request.pop("max_completion_tokens", None)
    extra = request.get("extra_body")
    if isinstance(extra, dict):
        extra.pop("max_tokens", None)
        extra.pop("max_completion_tokens", None)
    client = model.get("model_client_config")
    if isinstance(client, dict):
        client["max_retries"] = 0
    return model


def _expand_env_vars(value: Any) -> Any:
    """``value`` with each ``${VAR}`` in its strings replaced by the environment's value; an unset one stays."""
    if isinstance(value, str):
        return _ENV_VAR.sub(lambda match: os.environ.get(match.group(1), match.group(0)), value)
    if isinstance(value, dict):
        return {key: _expand_env_vars(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars(item) for item in value]
    return value


class _NoCallOutputLimit(Model):
    """A model that drops the output limit a caller passes to one call, so the provider chooses it."""

    async def invoke(self, messages, **kwargs):
        return await super().invoke(messages=messages, **_without_output_limit(kwargs))

    async def stream(self, messages, **kwargs):
        async for chunk in super().stream(messages=messages, **_without_output_limit(kwargs)):
            yield chunk


def _without_output_limit(options: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in options.items() if key not in {"max_tokens", "max_completion_tokens"}}
