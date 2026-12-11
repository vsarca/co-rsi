# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A Worker's named models reach Optimize and are metered with the Worker model."""

import asyncio
import json
from copy import deepcopy

import yaml

from corsi.kernel.assembly import create_run, resume_run
from corsi.kernel.recipe import load_recipe
from corsi.substrate.configuration import fields
from tests.support.recipe_components import OfflineModel


class ResearchModel(OfflineModel):
    """The offline model, reporting its own model name as a provider does."""

    async def invoke(self, *, messages):
        response = await super().invoke(messages=messages)
        response.response_model = "offline-research"
        return response


class NamedModelOptimize:
    """Ask the ``research`` model and the Worker model once each, then edit."""

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        return fields(config, {})

    def optimize(self, candidate, diagnosis, ctx):
        names = sorted(ctx.models)
        asyncio.run(ctx.models["research"].invoke(messages=[dict(role="user", content="research")]))
        asyncio.run(ctx.model.invoke(messages=[dict(role="user", content="propose")]))
        ctx.record("models", dict(names=names))
        candidate.write_bytes("solver.py", b"def solve():\n    return 2\n")


def _recipe(recipe_config, tmp_path):
    config = deepcopy(recipe_config)
    config["worker"]["client"]["config"] = dict(log=str(tmp_path / "worker.jsonl"))
    config["worker"]["models"] = dict(
        research=dict(
            client=dict(module=__name__, name="ResearchModel", config=dict(log=str(tmp_path / "research.jsonl"))),
            provider="test",
            model_name="offline-research",
        )
    )
    config["orchestrator"]["operators"]["optimize"] = dict(module=__name__, name="NamedModelOptimize", config={})
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _usage(run_dir):
    # Each fact is kept by its execution and again in the archive: count calls once.
    facts = {fact["call_id"]: fact for fact in (json.loads(path.read_text()) for path in run_dir.rglob("usage/*.json"))}
    return sorted((fact["provider"], fact["model"]) for fact in facts.values() if fact.get("provider") == "test")


def test_a_named_model_is_called_from_optimize_and_metered_with_the_worker(recipe_config, tmp_path):
    path = _recipe(recipe_config, tmp_path)
    run_dir = tmp_path / "run"
    with create_run(load_recipe(path), run_dir=run_dir) as run:
        run.run()
    assert len((tmp_path / "research.jsonl").read_text().splitlines()) == 1
    assert len((tmp_path / "worker.jsonl").read_text().splitlines()) == 1
    assert _usage(run_dir) == [("test", "offline"), ("test", "offline-research")]
    assert [json.loads(p.read_text()) for p in run_dir.rglob("artifacts/models.json")] == [dict(names=["research"])]

    # A finished run resumes from its archive without calling either model again.
    with resume_run(run_dir) as run:
        run.run()
    assert len((tmp_path / "research.jsonl").read_text().splitlines()) == 1
    assert len((tmp_path / "worker.jsonl").read_text().splitlines()) == 1
