# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""An Experiment's model Worker (``agent.worker.kind: llm``): operators call the Worker's model itself."""

import json
from importlib.resources import files

import pytest
import yaml

from corsi.run.experiment import ExperimentError
from corsi.run.experiment_run import execute
from tests.support.liteagent_http import provider
from tests.support.liteagent_search import offline_scene as offline_scene
from tests.unit_tests.run.experiment_configurations import configuration, write_single_config

MARKER = "REUSABLE_METHOD_RULE"
MODEL_WORKER = dict(
    kind="llm",
    api_key_env="OPENAI_API_KEY",
    base_url_env="OPENAI_BASE_URL",
    model_env="WORKER_MODEL_NAME",
    max_tokens=4096,
)


def _gepa(tmp_path, worker):
    config = tmp_path / "method.yaml"
    value = configuration(
        benchmark="searchqa",
        method="gepa",
        mode="evolution",
        harness="liteagent",
        dataset="sampled",
        overrides=dict(
            benchmark=dict(config=dict(counts=dict(train=2, val=1, test=1))),
            orchestrator=dict(config=dict(num_epochs=1, reflection_minibatch_size=2)),
            agent=dict(target=dict(max_turns=1, max_tokens=256)),
        ),
    )
    value["agent"]["worker"] = worker
    template = yaml.safe_load(files("library").joinpath("algorithms/gepa/recipe.yaml").read_text())
    template["orchestrator"]["config"].update(max_metric_calls=7, reflection_minibatch_size=2)
    (tmp_path / "gepa.yaml").write_text(yaml.safe_dump(template))
    value["orchestrator"].pop("config", None)
    value["recipe"] = "gepa.yaml"
    config.write_text(yaml.safe_dump(value))
    write_single_config(config, yaml.safe_load(config.read_text()))
    return config


@pytest.mark.usefixtures("local_component_checks")
def test_operators_call_the_model_worker_directly(tmp_path, monkeypatch, offline_scene):
    workers, requests = [], []

    def reply(response):
        request = requests[-1]
        text = str(request["messages"])
        if request["model"] == "worker-test":
            workers.append(request)
            if "[GEPA: diagnose]" in text:
                output = dict(
                    summary="Improve format selection",
                    findings=[
                        dict(
                            observation="The answer used the wrong format",
                            hypothesis="The instruction needs format guidance",
                            task_ids=[],
                            paths=["prompts/system.md"],
                            components=["instruction"],
                            insufficient_evidence="",
                        )
                    ],
                )
            else:
                output = dict(
                    operations=[
                        dict(
                            op="write",
                            path="prompts/system.md",
                            content="Follow the task format. " + MARKER,
                        )
                    ]
                )
            response["choices"][0]["message"]["content"] = json.dumps(output)
        else:
            response["choices"][0]["message"]["content"] = "42" if MARKER in text else "wrong"

    config = _gepa(tmp_path, MODEL_WORKER)
    root = tmp_path / "experiment"
    with provider(transform=reply) as (llm, recorded):
        requests = recorded
        for key, value in dict(
            OPENAI_API_KEY=llm["api_key"],
            OPENAI_BASE_URL=llm["base_url"],
            MODEL_NAME="target-test",
            WORKER_MODEL_NAME="worker-test",
        ).items():
            monkeypatch.setenv(key, value)
        result, code = execute(root, config=config, offline=True, audit_final=True)

    recipe = yaml.safe_load((root / "input/recipe.yaml").read_text())
    client = recipe["worker"]["client"]
    assert (client["module"], client["name"]) == ("corsi.substrate.metering.model_client", "EnvironmentModelClient")
    assert client["config"]["model_env"] == "WORKER_MODEL_NAME"
    assert llm["api_key"] not in json.dumps(recipe) and llm["base_url"] not in json.dumps(recipe)
    assert code == 0 and result["final_complete"] and result["metrics"]["correct"] == 1
    assert workers and all(
        [message["role"] for message in request["messages"]][-1] == "user" and not request.get("tools")
        for request in workers
    ), "The operator's own messages, not a Worker agent's"
    assert any(message["role"] == "system" for message in workers[0]["messages"])


def test_a_model_worker_refuses_harness_worker_options(tmp_path, offline_scene):
    with pytest.raises((ExperimentError, ValueError), match="agent.worker.max_turns is not a model Worker option"):
        _gepa(tmp_path, dict(MODEL_WORKER, max_turns=1))
    with pytest.raises((ExperimentError, ValueError), match="agent.worker.kind"):
        _gepa(tmp_path, dict(MODEL_WORKER, kind="agent"))


def test_a_model_worker_names_its_models_in_the_recipe(tmp_path, offline_scene):
    """``agent.worker.models`` becomes the Recipe's ``worker.models``, which the kernel accepts."""
    from corsi.kernel.recipe import normalize_recipe
    from corsi.run.experiment import plan_experiment

    names = {key: MODEL_WORKER[key] for key in ("api_key_env", "base_url_env")}
    models = dict(
        digester=dict(names, model_env="DIGESTER_MODEL_NAME", max_tokens=2048),
        research=dict(names, model_env="RESEARCH_MODEL_NAME"),
    )
    plan = plan_experiment(_gepa(tmp_path, dict(MODEL_WORKER, models=models)), tmp_path / "input")
    normalize_recipe(plan["recipe"], base_dir=plan["base_dir"])
    worker = plan["recipe"]["worker"]
    assert "models" not in worker["client"]["config"]
    assert sorted(worker["models"]) == ["digester", "research"]
    digester = worker["models"]["digester"]["client"]
    assert (digester["module"], digester["name"]) == ("corsi.substrate.metering.model_client", "EnvironmentModelClient")
    assert digester["config"]["model_env"] == "DIGESTER_MODEL_NAME" and digester["config"]["max_tokens"] == 2048
