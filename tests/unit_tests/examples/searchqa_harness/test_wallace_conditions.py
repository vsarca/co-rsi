# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Published SearchQA Wallace comparison conditions."""

import pytest

from corsi.run.experiment import load_experiment
from tests.support.paths import PROJECT

ROOT = PROJECT / "examples/searchqa_harness/variants"


@pytest.mark.parametrize(
    "name,counts,editable",
    [
        ("liteagent-sampled/liteagent-searchqa-wallace.yaml", dict(train=32, val=16, test=32), ["prompt"]),
        (
            "liteagent-full/liteagent-searchqa-wallace-full.yaml",
            dict(train="all", val="all", test="all"),
            ["prompt", "skill", "tool", "code", "config"],
        ),
    ],
)
def test_wallace_conditions_load_with_their_own_operators(name, counts, editable):
    config = load_experiment(ROOT / name)["config"]
    assert config["benchmark"]["config"]["counts"] == counts
    assert config["orchestrator"]["use"] == "wallace"
    assert {stage: binding["use"] for stage, binding in config["orchestrator"]["operators"].items()} == dict(
        diagnose="wallace_digest", optimize="wallace_agent_proposer"
    )
    assert config["agent"]["worker"]["kind"] == "llm"
    # True Wallace: its digesters read each Train task's reference answer, which SearchQA offers on request.
    assert config["benchmark"]["config"]["train_reference_feedback"] is True
    assert config["evolution"]["strategy"] == "wallace"
    assert config["evolution"]["editable_components"] == editable
    # Wallace reads the whole harness: what it may not edit is read-only, never hidden.
    assert set(editable) | set(config["evolution"]["readonly_components"]) == {
        "prompt",
        "skill",
        "tool",
        "code",
        "config",
    }


@pytest.mark.parametrize(
    "name,baseline",
    [
        ("liteagent-sampled/liteagent-searchqa-wallace.yaml", "searchqa.yaml"),
        (
            "liteagent-full/liteagent-searchqa-wallace-full.yaml",
            "variants/liteagent-full/liteagent-searchqa-baseline-full.yaml",
        ),
    ],
)
def test_wallace_conditions_are_published_on_their_groups_tasks(name, baseline):
    resolved = load_experiment(f"builtin:searchqa/variants/{name}")
    assert resolved == load_experiment(ROOT / name)
    config, control = resolved["config"], load_experiment(f"builtin:searchqa/{baseline}")["config"]
    # The group's pool, split and grading; the reference answers are Train feedback, as for SkillOpt.
    benchmark = dict(config["benchmark"], config=dict(config["benchmark"]["config"]))
    del benchmark["config"]["train_reference_feedback"]
    assert benchmark == control["benchmark"]
    assert config["evaluation"] == control["evaluation"] and config["system_prompt"] == control["system_prompt"]
    for field in ("backend", "target", "resources", "environment"):
        assert config["agent"].get(field) == control["agent"].get(field)
