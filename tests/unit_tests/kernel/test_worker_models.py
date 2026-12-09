# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A Worker's named models (``worker.models``) in Recipe normalization."""

import copy

import pytest

from corsi.kernel.recipe import RecipeError, normalize_worker_binding
from tests.support.recipe import resolve

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("configuration_checks")]


def _model(tmp_path, name):
    return dict(
        client=dict(
            module="tests.support.recipe_components",
            name="OfflineModel",
            config=dict(log=str(tmp_path / f"{name}.jsonl")),
        ),
        provider="test",
        model_name=f"offline-{name}",
    )


def test_a_recipe_without_named_models_keeps_its_normalized_form(recipe_config, tmp_path):
    before = resolve(copy.deepcopy(recipe_config), tmp_path).config
    assert "models" not in before["worker"]
    recipe_config["worker"]["models"] = dict(research=_model(tmp_path, "research"))
    after = resolve(recipe_config, tmp_path).config
    assert list(after["worker"]["models"]) == ["research"]
    assert after["worker"]["models"]["research"]["client"]["name"] == "OfflineModel"
    assert after["worker"]["models"]["research"]["normalization"] == before["worker"]["normalization"]


def test_a_hotfix_worker_binding_keeps_its_named_models(recipe_config, tmp_path):
    recipe = resolve(copy.deepcopy(recipe_config), tmp_path).config
    worker = dict(copy.deepcopy(recipe_config["worker"]), models=dict(research=_model(tmp_path, "research")))
    normalized, _ = normalize_worker_binding(worker, recipe=recipe, base_dir=tmp_path)
    assert list(normalized["models"]) == ["research"]


@pytest.mark.parametrize(
    "models,message",
    [
        ({}, "nonempty mapping"),
        ({"Research": None}, "lowercase"),
        ({"research": dict(provider="test", model_name="x")}, "client"),
        ({"research": dict(provider="test", model_name="x", models={})}, "models"),
    ],
)
def test_invalid_named_models_are_refused(recipe_config, tmp_path, models, message):
    recipe_config["worker"]["models"] = models
    with pytest.raises(RecipeError, match=message):
        resolve(recipe_config, tmp_path)


def test_a_named_model_client_states_the_model_it_meters(recipe_config, tmp_path):
    named = _model(tmp_path, "research")
    named["client"] = dict(
        module="corsi.substrate.metering.model_client",
        name="AgentCoreClient",
        config=dict(
            model="another", client_provider="OpenAI", api_base="http://127.0.0.1:9/v1", api_key_env="OPENAI_API_KEY"
        ),
    )
    recipe_config["worker"]["models"] = dict(research=named)
    with pytest.raises(RecipeError, match="worker.models.research.model_name"):
        resolve(recipe_config, tmp_path)


def test_a_named_model_client_is_checked_like_the_worker_client(recipe_config, tmp_path):
    assert recipe_config.get("trainer") is None, "Named clients are checked with or without a trainer"
    named = _model(tmp_path, "research")
    named["client"]["name"] = "MissingModel"
    recipe_config["worker"]["models"] = dict(research=named)
    with pytest.raises(RecipeError, match="worker.models.research.client"):
        resolve(recipe_config, tmp_path)


def test_a_named_model_client_is_canonicalized_like_the_worker_client():
    from corsi.compatibility import recipe as compatible_recipe

    retired = dict(module="corsi.adapters.native_agent_client", name="AgentClient")
    value = dict(worker=dict(client=dict(retired), models=dict(research=dict(client=dict(retired)))))
    result = compatible_recipe(value)
    assert result["worker"]["models"]["research"]["client"] == result["worker"]["client"]
    assert result["worker"]["client"]["module"] == "corsi.adapters.workers.client"


def test_the_kernel_checks_named_model_clients(tmp_path):
    from corsi.kernel.runtime import _worker_model

    worker = _model(tmp_path, "main")
    named = _model(tmp_path, "research")
    named["client"]["config"] = dict(unknown=True)
    with pytest.raises(TypeError):
        _worker_model(dict(worker, models=dict(research=named)))
    assert _worker_model(dict(worker, models=dict(research=_model(tmp_path, "research"))))["models"]


def test_the_experience_model_has_no_named_models(recipe_config, tmp_path):
    experience_model = dict(copy.deepcopy(recipe_config["worker"]), models=dict(research=_model(tmp_path, "r")))
    recipe_config["experience"] = dict(operator=dict(module="x", name="y"), model=experience_model)
    with pytest.raises(RecipeError, match="models"):
        resolve(recipe_config, tmp_path)
