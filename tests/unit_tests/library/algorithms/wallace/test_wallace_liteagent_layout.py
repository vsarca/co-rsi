# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A harness laid out as a LiteAgent candidate (``proposer_core/liteagent_layout.py``): its items, how changes are
written into ``agent.yaml`` and the prompt-section index, and its checks.

No model and no engine.  The fixture is CO-RSI's stock LiteAgent seed in shape: ``agent.yaml`` selecting the shell
tool, an unselected web tool file, the host file tools, the reserved rails, one skill and the runtime; its shell tool
imports nothing from CO-RSI.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import yaml

from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.proposer_core import api_reference, liteagent_layout
from library.algorithms.wallace.operators._shared.wallace.proposer_core.apply_changes import apply_harness_changes
from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import AgentProposerConfig
from library.algorithms.wallace.operators._shared.wallace.proposer_core.edit_tools import CandidateEditor
from library.algorithms.wallace.operators._shared.wallace.proposer_core.reply import HarnessChange
from library.algorithms.wallace.operators._shared.wallace.proposer_core.static_checks import package_checks
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (
    harness_files,
    read_harness_surfaces,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts import agent_prompt

SYSTEM = "Carry out the user's task using the supplied context and available tools."
SHELL = """import os
import subprocess

TOOLS = [{"name": "shell", "description": "Run a command.", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}]


async def shell(args, invocation):
    return subprocess.run(args["command"], shell=True, capture_output=True, text=True,
                          cwd=os.fspath(invocation.context.working_dir)).stdout
"""
WEB = """TOOLS = [{"name": "web_search", "description": "Search.", "parameters": {"type": "object", "properties": {}}}]


async def web_search(args, invocation):
    return ""
"""
FILES = """TOOLS = [{"name": "list_files", "description": "List.", "parameters": {"type": "object", "properties": {}}}]


async def list_files(args, invocation):
    return ""
"""
RESERVED = "from openjiuwen.core.single_agent.rail.base import AgentRail\n\n\nclass Rail(AgentRail):\n    pass\n"
SKILL = "---\nname: main\ndescription: Check the sources.\n---\n\nWrite down the fact.\n"
RAIL = """from openjiuwen.core.single_agent.rail import AgentCallbackContext, AgentRail


class Rail(AgentRail):
    async def before_model_call(self, ctx: AgentCallbackContext) -> None:
        return None
"""
WHY = {"explanation": "The digest shows the agent never checks its JSON before answering."}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _seed(root: Path) -> Path:
    files = {
        "agent.yaml": "prompts:\n  system: prompts/system.md\ntools: [shell]\n",
        "prompts/system.md": SYSTEM,
        "runtime-layout.txt": "package-v1\n",
        "tools/shell.py": SHELL,
        "tools/web.py": WEB,
        "tools/files.py": FILES,
        "rails/skills.py": RESERVED,
        "rails/subagents.py": RESERVED,
        "skills/main/SKILL.md": SKILL,
        "runtime/__init__.py": "",
        "runtime/agent.py": "async def run(question, **options):\n    return {}\n",
    }
    for path, text in files.items():
        _write(root / path, text)
    return root


def _agent(package: Path) -> dict:
    return yaml.safe_load((package / "agent.yaml").read_text(encoding="utf-8"))


def _apply(package: Path, *changes: HarnessChange) -> None:
    apply_harness_changes(package, read_harness_surfaces(package), changes)


def _kinds(checks) -> list[str]:
    return [check.name.split(":")[0] for check in checks]


# -- reading ----------------------------------------------------------------------------------------------


def test_the_stock_seed_reads_as_items_in_liteagents_places(tmp_path):
    package = _seed(tmp_path / "seed")
    surfaces = read_harness_surfaces(package)

    assert [(item.name, item.file, item.priority) for item in surfaces.prompt_sections] == [
        ("system", "prompts/system.md", 10)
    ]
    assert surfaces.names("skill") == ("main",)
    assert surfaces.names("tool") == ("shell",), "unselected web.py and the host files.py are not items"
    assert surfaces.names("rail") == (), "LiteAgent's reserved rails are not items"
    assert surfaces.names("runtime") == ("__init__", "agent")
    assert {file.path for file in harness_files(surfaces)} >= {
        "prompt_sections/system.md",
        "skills/main/SKILL.md",
        "tools/shell.py",
        "runtime/agent.py",
    }
    assert liteagent_layout.layout(package) == "liteagent"


# -- writing ----------------------------------------------------------------------------------------------


def test_the_system_prompt_stays_as_it_was_until_a_section_changes(tmp_path):
    package = _seed(tmp_path / "seed")
    _apply(package, HarnessChange("tool", "modify", "shell", text=SHELL + "# changed\n"))
    assert (package / "prompts/system.md").read_text(encoding="utf-8") == SYSTEM
    assert not (package / liteagent_layout.SECTIONS_INDEX).exists()


def test_a_section_change_indexes_the_sections_and_writes_the_system_prompt_from_them(tmp_path):
    package = _seed(tmp_path / "seed")
    _apply(
        package,
        HarnessChange("prompt_section", "add", "added_by_proposer_checks", text="Check twice.\n", priority=30),
        HarnessChange("prompt_section", "add", "added_by_proposer_first", text="First this.", priority=5),
    )

    index = yaml.safe_load((package / liteagent_layout.SECTIONS_INDEX).read_text(encoding="utf-8"))
    assert [entry["file"] for entry in index["sections"]] == [
        "prompts/sections/system.md",
        "prompts/sections/added_by_proposer_checks.md",
        "prompts/sections/added_by_proposer_first.md",
    ]
    assert (package / "prompts/system.md").read_text(encoding="utf-8") == (
        "First this.\n\n" + SYSTEM + "\n\nCheck twice.\n"
    )
    surfaces = read_harness_surfaces(package)
    assert surfaces.names("prompt_section") == ("system", "added_by_proposer_checks", "added_by_proposer_first")

    _apply(package, HarnessChange("prompt_section", "modify", "system", text="Solve it."))
    _apply(package, HarnessChange("prompt_section", "remove", "added_by_proposer_first"))
    assert (package / "prompts/system.md").read_text(encoding="utf-8") == "Solve it.\n\nCheck twice.\n"


def test_tool_files_select_and_unselect_their_tools_in_agent_yaml(tmp_path):
    package = _seed(tmp_path / "seed")
    json_tool = (api_reference.LITEAGENT_EXAMPLES / "tools/json_check.py").read_text(encoding="utf-8")

    _apply(package, HarnessChange("tool", "add", "json_check", text=json_tool))
    assert _agent(package)["tools"] == ["shell", "check_json"]
    assert read_harness_surfaces(package).names("tool") == ("json_check", "shell")

    renamed = json_tool.replace("check_json", "validate_json")
    _apply(package, HarnessChange("tool", "modify", "json_check", text=renamed))
    assert _agent(package)["tools"] == ["shell", "validate_json"], "a gone name is unselected, a new one selected"

    _apply(package, HarnessChange("tool", "remove", "json_check"))
    assert _agent(package)["tools"] == ["shell"] and not (package / "tools/json_check.py").exists()
    assert (package / "tools/web.py").read_text(encoding="utf-8") == WEB, "an unselected file is left alone"


def test_rails_are_selected_by_module_and_skills_by_folder(tmp_path):
    package = _seed(tmp_path / "seed")
    _apply(
        package,
        HarnessChange("rail", "add", "guard", text=RAIL),
        HarnessChange("skill", "add", "json", text="---\ndescription: Check JSON.\n---\nUse check_json.\n"),
    )
    assert _agent(package)["rails"] == ["guard"]
    assert read_harness_surfaces(package).names("rail") == ("guard",)
    assert read_harness_surfaces(package).names("skill") == ("json", "main")
    assert yaml.safe_load((package / "skills/json/SKILL.md").read_text(encoding="utf-8").split("---")[1]) == {
        "name": "json",
        "description": "Check JSON.",
    }

    _apply(package, HarnessChange("rail", "remove", "guard"), HarnessChange("skill", "remove", "json"))
    assert _agent(package)["rails"] == [] and not (package / "skills/json").exists()


def test_removing_a_listed_skill_unlists_it(tmp_path):
    package = _seed(tmp_path / "seed")
    config = _agent(package)
    (package / "agent.yaml").write_text(yaml.safe_dump({**config, "skills": ["main"]}), encoding="utf-8")
    _apply(package, HarnessChange("skill", "remove", "main"))
    assert _agent(package)["skills"] == []


# -- checks -----------------------------------------------------------------------------------------------


def test_the_stock_seed_passes_with_unsafe_code_its_shell_needs(tmp_path):
    package = _seed(tmp_path / "seed")
    assert _kinds(package_checks("solver", package)) == ["tool_safety"], "the shell imports os and subprocess"
    assert package_checks("solver", package, unsafe_code=True) == []


def test_the_layout_check_reads_what_liteagent_would_refuse(tmp_path):
    package = _seed(tmp_path / "seed")
    _write(package / "tools/broken.py", "async def x(args, invocation):\n    return ''\n")
    _write(package / "agent.yaml", "prompts:\n  system: prompts/system.md\ntools: [shell, missing]\nrails: [gone]\n")
    errors = [check.error for check in package_checks("solver", package, unsafe_code=True)]
    assert any("tools/broken.py must declare a non-empty literal TOOLS list" in error for error in errors)
    assert any("selects tool 'missing'" in error for error in errors)
    assert any("selects rail 'gone'" in error for error in errors)


def test_the_system_prompt_must_be_its_sections(tmp_path):
    package = _seed(tmp_path / "seed")
    _apply(package, HarnessChange("prompt_section", "add", "added_by_proposer_x", text="X."))
    _write(package / "prompts/system.md", "edited by hand")
    errors = [check.error for check in package_checks("solver", package, unsafe_code=True)]
    assert any("must be the prompt sections" in error for error in errors)


def test_a_rail_may_hook_only_what_liteagent_calls(tmp_path):
    package = _seed(tmp_path / "seed")
    _apply(
        package,
        HarnessChange(
            "rail", "add", "late", text=RAIL + "\n    async def before_invoke(self, ctx):\n        return None\n"
        ),
    )
    checks = package_checks("solver", package, unsafe_code=True)
    assert _kinds(checks) == ["rail_hooks"] and "never calls before_invoke" in checks[0].error


def refuse_marked(package: Path) -> None:
    """A stand-in for LiteAgent's validator: refuses a package holding ``REFUSE``."""
    if (Path(package) / "REFUSE").exists():
        raise ValueError("LiteAgent refuses this candidate")


def test_a_configured_validator_replaces_the_layout_check(tmp_path):
    package = _seed(tmp_path / "seed")
    check = f"{__name__}:refuse_marked"
    assert package_checks("solver", package, unsafe_code=True, liteagent_check=check) == []
    (package / "REFUSE").write_text("", encoding="utf-8")
    checks = package_checks("solver", package, unsafe_code=True, liteagent_check=check)
    assert _kinds(checks) == ["liteagent_load"] and "LiteAgent refuses this candidate" in checks[0].error


def test_the_liteagent_examples_pass_every_check(tmp_path):
    package = _seed(tmp_path / "seed")
    shutil.copy(api_reference.LITEAGENT_EXAMPLES / "tools/json_check.py", package / "tools/json_check.py")
    shutil.copy(api_reference.LITEAGENT_EXAMPLES / "rails/repeated_call.py", package / "rails/repeated_call.py")
    _write(
        package / "agent.yaml",
        "prompts:\n  system: prompts/system.md\ntools: [shell, check_json]\nrails: [repeated_call]\n",
    )
    checks = package_checks("solver", package, unsafe_code=True)
    assert checks == []
    surfaces = read_harness_surfaces(package)
    assert surfaces.names("tool") == ("json_check", "shell") and surfaces.names("rail") == ("repeated_call",)


# -- the proposer -----------------------------------------------------------------------------------------


def _editor(tmp_path: Path) -> CandidateEditor:
    package = _seed(tmp_path / "candidate")
    return CandidateEditor(
        package,
        read_harness_surfaces(package),
        config=AgentProposerConfig(surfaces=("prompt_section", "skill", "tool", "rail"), unsafe_code=True),
        known_task_ids={"task1"},
        role="solver",
    )


def test_the_agent_adds_a_tool_a_section_and_a_skill(tmp_path):
    editor = _editor(tmp_path)
    tool = (api_reference.LITEAGENT_EXAMPLES / "tools/json_check.py").read_text(encoding="utf-8")

    async def run():
        return [
            await editor.write({"surface": "tool", "name": "json_check", "text": tool}),
            await editor.commit({"draft": "d1", **WHY}),
            await editor.write(
                {"surface": "prompt_section", "name": "added_by_proposer_json", "text": "Check JSON with check_json."}
            ),
            await editor.commit({"draft": "d2", **WHY}),
            await editor.write(
                {
                    "surface": "skill",
                    "name": "json",
                    "path": "SKILL.md",
                    "text": "---\nname: json\ndescription: Check JSON.\n---\nUse check_json.\n",
                }
            ),
            await editor.commit({"draft": "d3", **WHY}),
        ]

    replies = asyncio.run(run())
    assert all(reply.startswith("Committed") for reply in replies[1::2]), replies
    package = editor.package
    assert _agent(package)["tools"] == ["shell", "check_json"]
    assert (package / "prompts/system.md").read_text(encoding="utf-8").endswith("Check JSON with check_json.\n")
    assert editor.surfaces.names("skill") == ("json", "main")


def test_a_tool_is_named_as_its_module(tmp_path):
    editor = _editor(tmp_path)
    reply = asyncio.run(editor.write({"surface": "tool", "name": "class", "text": WEB}))
    assert "must be a Python module name" in reply


def test_the_prompt_and_lookup_describe_liteagents_tools_and_rails(tmp_path):
    common = dict(
        surfaces=("prompt_section", "skill", "tool", "rail"),
        focus_task_ids=["t1"],
        max_item_chars=1000,
        rules=BranchingConfig().placement_rules,
        max_iterations=10,
        max_research_calls=2,
        write_tool="w",
        edit_tool="e",
        commit_tool="c",
        remove_tool="r",
        read_tool="rd",
        task_tool="t",
        researcher="res",
    )
    text = agent_prompt.agent_system_prompt(**common, layout="liteagent")
    assert "async def <name>(args, invocation)" in text and 'request_force_finish({"output": text})' in text
    assert "before_invoke" not in text and "Tool class" not in text
    examples = api_reference.render_examples(common["surfaces"], "liteagent")
    assert "tools/json_check.py" in examples and "rails/repeated_call.py" in examples
    assert "Tool" not in api_reference.api("liteagent") and "AgentRail" in api_reference.api("liteagent")
    assert json.dumps(api_reference.api("plugin")) == json.dumps(api_reference.API)
