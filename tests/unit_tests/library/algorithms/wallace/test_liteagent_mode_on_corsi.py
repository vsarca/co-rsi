# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace's LiteAgent mode on CO-RSI's own LiteAgent: the stock seed read as Wallace's items, Wallace's changes
written into it, CO-RSI's LiteAgent validator accepting the result, and LiteAgent's loader loading it."""

import shutil
import sys

import pytest

from corsi.agents.liteagent import materialize_benchmark
from corsi.agents.liteagent.runtime.run_agent import _load_package
from library.algorithms.wallace.operators._shared.wallace.proposer_core import api_reference
from library.algorithms.wallace.operators._shared.wallace.proposer_core.apply_changes import apply_harness_changes
from library.algorithms.wallace.operators._shared.wallace.proposer_core.reply import HarnessChange
from library.algorithms.wallace.operators._shared.wallace.proposer_core.static_checks import package_checks
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import read_harness_surfaces

VALIDATOR = "corsi.agents.liteagent.runner:validate_directory"


@pytest.fixture
def seed(tmp_path):
    return materialize_benchmark(tmp_path / "seed", profile="benchmark-evolution")


def _load(package, monkeypatch):
    """Load the candidate as CO-RSI's LiteAgent runner does: its own runtime package, as ``runtime``."""
    for name in [name for name in sys.modules if name == "runtime" or name.startswith(("runtime.", "_liteagent_"))]:
        monkeypatch.delitem(sys.modules, name)
    _load_package("runtime", package / "runtime")
    from runtime.workspace import load  # noqa: PLC0415 - the candidate's own module

    try:
        return load(package)
    finally:
        for name in [name for name in sys.modules if name == "runtime" or name.startswith(("runtime.", "_liteagent_"))]:
            sys.modules.pop(name, None)


def _checks(package):
    return package_checks("solver", package, unsafe_code=True, liteagent_check=VALIDATOR)


def test_the_stock_seed_is_wallaces_starting_harness(seed):
    surfaces = read_harness_surfaces(seed)
    assert surfaces.names("prompt_section") == ("system",)
    assert surfaces.names("skill") == ("main",)
    assert surfaces.names("tool") == ("shell",)
    assert surfaces.names("rail") == ()
    assert "agent" in surfaces.names("runtime")
    assert _checks(seed) == []


def test_wallaces_changes_load_in_liteagent(seed, monkeypatch):
    system = (seed / "prompts/system.md").read_text(encoding="utf-8")
    examples = api_reference.LITEAGENT_EXAMPLES
    changes = (
        HarnessChange("tool", "add", "json_check", text=(examples / "tools/json_check.py").read_text("utf-8")),
        HarnessChange("rail", "add", "repeated_call", text=(examples / "rails/repeated_call.py").read_text("utf-8")),
        HarnessChange("prompt_section", "add", "added_by_proposer_json", text="Check JSON with check_json."),
        HarnessChange("skill", "add", "json", text="---\ndescription: Check JSON.\n---\nUse check_json first.\n"),
    )
    for change in changes:
        apply_harness_changes(seed, read_harness_surfaces(seed), (change,))
    assert _checks(seed) == []

    loaded = _load(seed, monkeypatch)
    assert set(loaded.tools) == {"shell", "check_json"}
    assert [type(rail).__module__.rsplit("_", 1)[-1] for rail in loaded.rails][-1] == "call"
    assert loaded.system_prompt == system.rstrip() + "\n\nCheck JSON with check_json.\n"
    assert (seed / "skills/json/SKILL.md").is_file()


def test_liteagents_validator_refusal_fails_the_checks(seed):
    shutil.rmtree(seed / "rails")
    checks = _checks(seed)
    assert [check.name.split(":")[0] for check in checks] == ["liteagent_load"]
