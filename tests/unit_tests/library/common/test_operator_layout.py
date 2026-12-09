# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Root-level modules are reserved for shared package infrastructure."""

from tests.support.paths import PROJECT


def test_operator_helpers_are_organized_by_consumers():
    assert {path.name for path in (PROJECT / "library/common/operators").glob("*.py")} == {
        "__init__.py",
        "_artifact_task.py",
        "_task_function.py",
    }


def test_algorithm_operators_are_registered_under_their_stage():
    from corsi.kernel.registry import builtin_registry

    for entry in builtin_registry().list():
        if not entry.module.startswith("library.algorithms."):
            continue
        parts = entry.module.split(".")
        assert parts[3:5] == ["operators", entry.stage], entry
        algorithm = PROJECT / "library/algorithms" / parts[2]
        assert not (algorithm / "operators.py").exists(), entry
        assert PROJECT.joinpath(*parts).with_suffix(".py").is_file(), entry


def test_every_algorithm_has_one_recipe_and_its_own_orchestrator():
    from corsi.orchestration.assembly import load
    from corsi.run.native_methods import method_recipe

    algorithms = PROJECT / "library/algorithms"
    assert {path.name for path in algorithms.iterdir() if (path / "recipe.yaml").exists()} == {
        "gepa",
        "ace",
        "ahe",
        "rrsi",
        "opro",
        "skillopt",
            "dgm",
            "hyperagents",
            "meta_harness",
            "hgm",
            "wallace",
        }
    for method in ("gepa", "ace", "ahe", "rrsi", "opro", "skillopt", "dgm", "hyperagents", "wallace"):
        use = "population" if method == "gepa" else method
        assert load(use).__name__ == f"library.algorithms.{method}.orchestrator"
        if method != "rrsi":
            assert method_recipe(method)["orchestrator"]["use"] == use
    assert load("hgm").__name__ == "library.algorithms.hgm.orchestrator"
