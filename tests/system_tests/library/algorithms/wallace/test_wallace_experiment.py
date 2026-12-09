# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace through a public Experiment: its own Diagnose (digesters, hypothesis) and Optimize (the agent proposer with
its edit tools) on the model Worker, a host LiteAgent Target, and a local model that answers each caller by its
prompt.  The proposer writes a prompt section; the candidate is placed live, wins the held-out check and the Test."""

import json
import re

import pytest

from corsi.run.experiment_run import execute
from corsi.views.reporting import read_report
from tests.support.liteagent_http import provider
from tests.support.liteagent_search import offline_scene as offline_scene
from tests.unit_tests.run.experiment_configurations import configuration, write_single_config

MARKER = "WALLACE_RULE: answer 42."
WORKER = dict(
    kind="llm",
    api_key_env="OPENAI_API_KEY",
    base_url_env="OPENAI_BASE_URL",
    model_env="WORKER_MODEL_NAME",
    max_tokens=None,
    timeout=600,
)


def _experiment(tmp_path):
    value = configuration(
        benchmark="searchqa",
        method="gepa",
        mode="evolution",
        harness="liteagent",
        dataset="sampled",
        overrides=dict(
            benchmark=dict(config=dict(counts=dict(train=2, val=1, test=1))),
            agent=dict(target=dict(max_turns=2, max_tokens=256)),
        ),
    )
    value.pop("recipe", None)
    value["agent"]["worker"] = WORKER
    value["evolution"] = dict(
        strategy="wallace",
        editable_components=["prompt", "skill"],
        edit_budget=None,
        # Wallace reads the whole harness: what it may not edit is read-only, never hidden.
        readonly_components=["tool", "code", "config"],
        objective="Improve reusable task solving using Train evidence.",
        modules=dict(prompts=["prompts/**"], skills=["skills/**"]),
    )
    value["orchestrator"] = dict(
        use="wallace",
        config=dict(
            metric="correct",
            judge="script_based",
            max_turns=2,
            branching=dict(
                max_draws=2,
                proposal_concurrency=1,
                episode_workers=2,
                held_out_top_k=1,
                held_out_episodes=1,
                gap_rule=dict(task_episodes=1, gain_gap=1, pass_threshold=1),
            ),
            agent_proposer=dict(
                surfaces=["prompt_section", "skill"],
                web_tools=False,
                max_iterations=6,
                digester_concurrency=2,
                unsafe_code=True,
                liteagent_check="corsi.agents.liteagent.runner:validate_directory",
            ),
            research_subagent=dict(max_iterations=4, warning_turns=1),
        ),
        operators=dict(diagnose=dict(use="wallace_digest"), optimize=dict(use="wallace_agent_proposer")),
    )
    value["loop"]["max_attempts"] = 2
    value["loop"]["concurrency"] = dict(max_operator_calls=3, max_active_workers=2)
    # True Wallace: the digesters see each Train task's reference answer, which SearchQA offers on request.
    value["benchmark"]["config"]["train_reference_feedback"] = True
    path = tmp_path / "wallace.yaml"
    write_single_config(path, value)
    return path


class Model:
    """The local model: answers each caller (Target, digester, hypothesis, proposer, explanation) by its prompt."""

    def __init__(self):
        self.requests = []
        self.seen = []

    def reply(self, response):
        request = self.requests[-1]
        message = response["choices"][0]
        text = json.dumps(request["messages"], ensure_ascii=False)
        tools = [tool["function"]["name"] for tool in request.get("tools") or []]
        if request["model"] == "target-test":
            self.seen.append("target")
            message["message"] = dict(role="assistant", content="42" if MARKER in text else "wrong")
            message["finish_reason"] = "stop"
            return
        if "write_draft" in tools:
            self.seen.append("proposer")
            results = [m for m in request["messages"] if m["role"] == "tool"]
            if not results:
                call = ("write_draft", dict(surface="prompt_section", name="answer_rule", text=MARKER))
            elif len(results) == 1:
                draft = re.search(r"Draft (\S+)", results[-1]["content"]).group(1)
                tasks = sorted(set(re.findall(r"train-\d+", text)))
                call = (
                    "commit_draft",
                    dict(
                        draft=draft,
                        target_task_ids=tasks[:1],
                        explanation="The digests show wrong answers; the rule states the format.",
                    ),
                )
            else:
                message["message"] = dict(role="assistant", content="Added a rule that states the answer format.")
                message["finish_reason"] = "stop"
                return
            message["message"] = dict(
                role="assistant",
                content=None,
                tool_calls=[
                    dict(
                        id=f"call-{len(results)}",
                        type="function",
                        function=dict(name=call[0], arguments=json.dumps(call[1])),
                    )
                ],
            )
            message["finish_reason"] = "tool_calls"
            return
        for marker, role, content in (
            ("You read one record", "digester", '{"cuts": [], "actions": {}}'),
            ("You read one digest", "summary", "The agent answered wrong."),
            ("You diagnose the harness", "hypothesis", "- The agent does not state the answer in the format."),
            ("You explain a change", "explanation", "The section states the answer format the tasks require."),
        ):
            if marker in text:
                self.seen.append(role)
                message["message"] = dict(role="assistant", content=content)
                message["finish_reason"] = "stop"
                return
        self.seen.append("other")
        message["message"] = dict(role="assistant", content="Nothing to report.")
        message["finish_reason"] = "stop"


@pytest.mark.usefixtures("local_component_checks")
def test_wallace_evolves_a_liteagent_harness_through_a_public_experiment(tmp_path, monkeypatch, offline_scene):
    config = _experiment(tmp_path)
    model = Model()
    root = tmp_path / "experiment"
    with provider(transform=model.reply) as (llm, recorded):
        model.requests = recorded
        for key, value in dict(
            OPENAI_API_KEY=llm["api_key"],
            OPENAI_BASE_URL=llm["base_url"],
            MODEL_NAME="target-test",
            WORKER_MODEL_NAME="worker-test",
        ).items():
            monkeypatch.setenv(key, value)
        result, code = execute(root, config=config, offline=True, audit_final=True)

    report = read_report(root / "run")
    statuses = {row["attempt_id"]: row["terminal"]["event"]["status"] for row in report["attempts"]}
    assert code == 0 and result["final_complete"], (result, statuses, model.seen)
    reasons = {row["attempt_id"]: row["terminal"]["event"].get("reason") for row in report["attempts"]}
    assert statuses["draw-1"] == "search_decided", reasons
    assert result["metrics"]["correct"] == 1 and report["selected_version"] != report["root_id"]
    assert {"digester", "hypothesis", "proposer", "explanation"} <= set(model.seen), model.seen
