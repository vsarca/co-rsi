# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Resource scope and the public snapshot bridge at the subprocess boundary."""

import sys

import pytest
import yaml

from corsi.agents.components import backend_rules, component_for
from corsi.agents.registry import harness
from corsi.contracts.models import ScopeSpec
from corsi.run.experiment import ExperimentError, load_experiment, plan_experiment
from corsi.run.harness import _recipe
from corsi.substrate.storage.scope_guard import ScopeGuard
from tests.support.paths import PROJECT
from tests.unit_tests.run.experiment_profiles import write_experiment_profile


def test_experiment_uses_selected_manifest_and_independent_worker(tmp_path):
    path = write_experiment_profile(tmp_path / "experiment.yaml", "searchqa-pilot")
    value = yaml.safe_load(path.read_text())
    value.update(
        agent=dict(
            backend="jiuwenswarm",
            resources="resources",
            environment="runtime",
            target=dict(prompt_profile="qa_skill_v1"),
            components={"skill": ["skills/*/SKILL.md"], "prompt": ["prompts/system.md"]},
            worker=dict(backend="liteagent", max_turns=1),
        ),
        evolution=dict(strategy="bounded_patch", editable_components=["skill"], readonly_components=["prompt"]),
    )
    path.write_text(yaml.safe_dump(value))
    config = load_experiment(path)["config"]
    agent = config["agent"]
    profile = dict(
        config,
        target=agent["target"],
        worker=agent["worker"],
        resources=agent["resources"],
        components=agent["components"],
    )
    selected = harness("jiuwenswarm")
    native = dict(source_dir=str(tmp_path), python_executable=sys.executable)
    recipe = _recipe("jiuwenswarm", selected, native, profile, {})
    assert recipe["target"]["adapter"]["module"] == "corsi.adapters.targets.local"
    assert recipe["target"]["adapter"]["name"] == "LocalTarget"
    assert recipe["worker"]["client"]["config"]["backend"] == "liteagent"
    assert "source_dir" not in recipe["worker"]["client"]["config"]

    def scope(recipe):
        spec = recipe["scope"]
        return ScopeGuard(ScopeSpec(spec["editable"], spec["readonly"], spec["no_access"]))

    assert scope(recipe).resolve("skills/strict_output/SKILL.md") == "editable"
    assert scope(recipe).resolve("skills/strict_output/run.py") == "hidden"
    assert scope(recipe).resolve("skills/nested/strict_output/SKILL.md") == "hidden"
    assert scope(recipe).resolve("prompts/system.md") == "readonly"
    value["agent"]["components"] = {"prompt": ["agent.yaml"], "skill": ["skills/*/SKILL.md"]}
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match=r"agent.yaml"):
        load_experiment(path)
    value["agent"]["components"] = {"skill": ["skills/*/SKILL.md"], "prompt": ["prompts/system.md"]}
    value["evolution"]["modules"] = {"one": ["skills/strict_output/SKILL.md"]}
    path.write_text(yaml.safe_dump(value))
    config = load_experiment(path)["config"]
    profile["evolution"] = config["evolution"]
    narrowed = scope(_recipe("jiuwenswarm", selected, native, profile, {}))
    assert narrowed.resolve("skills/strict_output/SKILL.md") == "editable"
    assert narrowed.resolve("skills/another/SKILL.md") == "hidden"
    assert component_for("skills/another/SKILL.md", backend_rules(selected)) == "skill"


@pytest.mark.parametrize(
    ("category", "resource", "accepted"),
    [
        ("skill", "skills/strict_output/SKILL.md", True),
        ("skill", "prompts/system.md", False),
        ("prompt", "skills/strict_output/SKILL.md", False),
        ("custom", "skills/strict_output/SKILL.md", False),
    ],
)
def test_experiment_plan_checks_paths_within_registered_category(tmp_path, monkeypatch, category, resource, accepted):
    from corsi.agents.jiuwenswarm import environment

    monkeypatch.setattr(
        environment,
        "load_environment",
        lambda _: {
            "backend": "jiuwenswarm",
            "source_dir": str(tmp_path),
            "python_executable": sys.executable,
        },
    )
    config = tmp_path / "experiment.yaml"
    from corsi.run.experiment import _merge

    template = yaml.safe_load(
        (
            PROJECT
            / "examples/searchqa_harness/variants/jiuwenswarm-sampled/jiuwenswarm-searchqa-component-prompt.yaml"
        ).read_text()
    )
    value = _merge(
        template,
        dict(
            agent=dict(
                resources="resources",
                target=dict(prompt_profile="qa_skill_v1", allowed_tools=["read_file"]),
                components={category: [resource]},
            ),
            evolution=dict(editable_components=[category], readonly_components=[], modules={}),
        ),
    )
    config.write_text(yaml.safe_dump(value))
    destination = tmp_path / "prepared"
    if accepted:
        plan = plan_experiment(config, destination)
        assert plan["recipe"]["scope"]["editable"] == [resource]
    else:
        with pytest.raises(ExperimentError, match=f"Resource {category}: {resource}"):
            plan_experiment(config, destination)
    assert not destination.exists()


def test_a_model_worker_skips_only_the_worker_turn_check():
    from corsi.run.harness import validate_evolution_profile

    agent = dict(backend="jiuwenswarm", worker=dict(kind="llm", model_env="WORKER_MODEL_NAME"))
    # A model Worker has no turns, so no one-turn text Worker is required.
    validate_evolution_profile(agent, dict(strategy="gepa", modules={}), operators={})
    # The method checks after it still apply.
    with pytest.raises(ValueError, match="built-in LiteAgent editor"):
        validate_evolution_profile(agent, dict(strategy="ahe", modules={}), operators={})


def test_a_model_worker_names_its_models():
    from corsi.run.harness import worker_selection

    names = dict(api_key_env="OPENAI_API_KEY", base_url_env="OPENAI_BASE_URL")
    models = dict(
        research=dict(names, model_env="RESEARCH_MODEL_NAME"),
        digester=dict(names, model_env="DIGESTER_MODEL_NAME", max_tokens=2048),
    )
    worker = dict(names, kind="llm", model_env="WORKER_MODEL_NAME", models=models)
    selected = worker_selection(dict(backend="liteagent", worker=worker), {})
    # Each named model is configured as the Worker's model is, with the same defaults.
    assert list(selected["models"]) == ["digester", "research"]
    assert selected["models"]["digester"]["max_tokens"] == 2048 and selected["models"]["research"]["max_tokens"] == 4096
    assert "models" not in worker_selection(dict(backend="liteagent", worker=dict(worker, models=None)), {})
    # The Experiment keeps the selection as its agent.worker, so selecting it again changes nothing.
    assert worker_selection(dict(backend="liteagent", worker=selected), {}) == selected
    for change, error in (
        (dict(models={}), "nonempty mapping"),
        (dict(models=dict(digester=dict(models["digester"], max_turns=1))), r"models\.digester\.max_turns is not a"),
        (dict(models=dict(digester=dict(models["digester"], model_env="not a name"))), r"models\.digester\.model_env"),
        (dict(kind=None), "agent.worker.models needs a model Worker"),
    ):
        with pytest.raises(ValueError, match=error):
            worker_selection(dict(backend="liteagent", worker={**worker, **change}), {})


def test_official_hello_world_matches_the_default_broker_policy():
    config = load_experiment("builtin:hello_world/jiuwenswarm.yaml")["config"]
    policy = yaml.safe_load((PROJECT / "config/broker.yaml").read_text())["model"]
    target = config["agent"]["target"]
    assert config["system_prompt"].strip()
    assert target["reasoning_effort"] == policy["reasoning_effort"]
    assert target["max_calls"] <= policy["max_calls"]
    assert target["max_tokens"] <= policy["max_tokens"]


def test_builtin_hello_world_uses_the_public_jiuwenswarm_contract():
    from corsi.run.experiment_scope import query_experiment_scope

    config = load_experiment("builtin:hello_world/jiuwenswarm.yaml")["config"]
    assert config["agent"]["backend"] == "jiuwenswarm"
    assert config["system_prompt"].strip()
    assert config["benchmark"]["config"]["counts"] == dict(train=0, val=0, test=1)
    result = query_experiment_scope(
        config,
        {"ahe": {"evolution": {"strategy": "ahe"}}},
        method="ahe",
    )
    assert result["selection"]["kind"] == "frozen"
    assert result["selection"]["frozen_reason"] == "initial"
    assert result["methods"]["ahe"] == dict(available=False, reason="该模板只评估冻结资源")
