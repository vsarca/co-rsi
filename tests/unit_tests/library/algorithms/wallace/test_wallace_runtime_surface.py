# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The optional runtime surface and ``agent_proposer.unsafe_code``: a solver's own loop as editable items, and
harness code that may read files, run processes and use the network.

No model and no engine: packages written under ``tmp_path``.  Wallace's own solver (DeepAgent) never runs the
runtime modules; a solver that does (such as a LiteAgent) is what the surface is for.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest
import yaml

from library.algorithms.wallace.operators._shared.wallace.proposer_core import static_checks
from library.algorithms.wallace.operators._shared.wallace.proposer_core.apply_changes import apply_harness_changes
from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import AgentProposerConfig
from library.algorithms.wallace.operators._shared.wallace.proposer_core.edit_tools import CandidateEditor
from library.algorithms.wallace.operators._shared.wallace.proposer_core.reply import HarnessChange
from library.algorithms.wallace.operators._shared.wallace.proposer_core.static_checks import package_checks
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (
    check_seed,
    harness_files,
    read_harness_surfaces,
)
from library.algorithms.wallace.operators._shared.wallace.subagent_core.research import read_node_harness

_EXAMPLES = Path(static_checks.__file__).parent / "examples"
_TOOL = "tools/JsonCheckTool.py"
_LOOP = (
    "import os\nimport subprocess\n\n\ndef run(task):\n    return subprocess.run(task, shell=True, cwd=os.getcwd())\n"
)
_WHY = {"explanation": "The loop must run each tool call in the task's folder."}


def _package(root: Path, *, tool_prefix: str = "", runtime: dict[str, str] | None = None) -> Path:
    """The example tool and rail, ``tool_prefix`` put before the tool's code, and ``runtime`` modules by file name."""
    (root / "tools").mkdir(parents=True)
    shutil.copytree(_EXAMPLES / "rails", root / "rails")
    (root / _TOOL).write_text(tool_prefix + (_EXAMPLES / _TOOL).read_text(encoding="utf-8"), encoding="utf-8")
    for name, text in (runtime or {}).items():
        (root / "runtime" / name).parent.mkdir(parents=True, exist_ok=True)
        (root / "runtime" / name).write_text(text, encoding="utf-8")
    manifest = {
        "id": "runtime-fixture",
        "package_type": "plugin",
        "version": "1.0.0",
        "tools": [{"file": _TOOL, "class_name": "JsonCheckTool"}],
        "rails": [{"file": "rails/RepeatedCallRail.py", "class_name": "RepeatedCallRail"}],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _refs(tmp_path: Path, package: Path) -> str:
    refs = tmp_path / "refs.yaml"
    refs.write_text(yaml.safe_dump({"version": 1, "harness_refs": {"solver": str(package)}}), encoding="utf-8")
    return str(refs)


def _kinds(checks) -> list[str]:
    return [check.name.split(":")[0] for check in checks]


# -- reading and writing the runtime modules ------------------------------------------------------------


def test_runtime_modules_are_items_named_by_module_under_virtual_paths(tmp_path):
    package = _package(
        tmp_path / "pkg",
        runtime={"agent.py": _LOOP, "__init__.py": "", "notes.txt": "not code", "deep/inner.py": "x = 1\n"},
    )
    manifest = (package / "manifest.json").read_text(encoding="utf-8")

    surfaces = read_harness_surfaces(package)

    assert surfaces.names("runtime") == ("__init__", "agent")
    assert surfaces.code_item("runtime", "agent").text == _LOOP
    assert {file.path for file in harness_files(surfaces)} >= {"runtime/agent.py", "runtime/__init__.py"}
    assert (package / "manifest.json").read_text(encoding="utf-8") == manifest


def test_a_package_without_a_runtime_folder_reads_as_before(tmp_path):
    surfaces = read_harness_surfaces(_package(tmp_path / "pkg"))
    assert surfaces.runtime == ()
    assert not any(file.path.startswith("runtime/") for file in harness_files(surfaces))


def test_runtime_modules_are_added_modified_and_removed_outside_the_manifest(tmp_path):
    package = _package(tmp_path / "pkg", runtime={"agent.py": _LOOP})
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))

    def apply(*changes: HarnessChange) -> None:
        apply_harness_changes(package, read_harness_surfaces(package), changes)

    apply(
        HarnessChange("runtime", "add", "helpers", text="def helper():\n    return 1\n"),
        HarnessChange("runtime", "modify", "agent", text=_LOOP + "# changed\n"),
    )
    assert (package / "runtime" / "helpers.py").read_text(encoding="utf-8").startswith("def helper")
    assert (package / "runtime" / "agent.py").read_text(encoding="utf-8").endswith("# changed\n")
    apply(HarnessChange("runtime", "remove", "helpers"))
    assert not (package / "runtime" / "helpers.py").exists()
    assert json.loads((package / "manifest.json").read_text(encoding="utf-8")) == manifest, "no runtime list"


# -- the static checks ----------------------------------------------------------------------------------


def test_runtime_modules_are_compiled_but_never_scanned(tmp_path):
    package = _package(tmp_path / "pkg", runtime={"agent.py": _LOOP})
    assert package_checks("solver", package) == [], "a runtime module may import os and subprocess"

    (package / "runtime" / "agent.py").write_text("def run(:\n", encoding="utf-8")
    assert _kinds(package_checks("solver", package)) == ["python_compile"]


def test_unsafe_code_lets_tools_import_and_call_what_the_deny_list_bans(tmp_path):
    package = _package(tmp_path / "pkg", tool_prefix="import subprocess\nimport os\nopen\n")
    assert _kinds(package_checks("solver", package)) == ["tool_safety"]
    assert package_checks("solver", package, unsafe_code=True) == []


def test_unsafe_code_lets_skills_hold_executables_and_scripts_that_run_processes(tmp_path):
    package = _package(tmp_path / "pkg")
    skill = package / "skills" / "run_tests"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: run_tests\ndescription: run the tests\n---\nRun them.\n")
    (skill / "run.sh").write_text("#!/bin/sh\npytest\n", encoding="utf-8")
    (skill / "run.py").write_text("import subprocess\nsubprocess.run(['pytest'])\n", encoding="utf-8")
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    (package / "manifest.json").write_text(json.dumps({**manifest, "skills": ["skills/run_tests"]}))

    checks = package_checks("solver", package)
    assert _kinds(checks) == ["skill_safety"]
    assert "forbidden executable file type" in checks[0].error and "dangerous import" in checks[0].error
    assert package_checks("solver", package, unsafe_code=True) == []


def test_unsafe_code_still_checks_a_skills_structure(tmp_path):
    package = _package(tmp_path / "pkg")
    skill = package / "skills" / "hidden"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: hidden\ndescription: hidden files\n---\nDo it.\n")
    (skill / ".secret").write_text("x", encoding="utf-8")
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    (package / "manifest.json").write_text(json.dumps({**manifest, "skills": ["skills/hidden"]}))
    assert "hidden path not allowed" in package_checks("solver", package, unsafe_code=True)[0].error


def test_the_seed_check_follows_unsafe_code(tmp_path):
    package = _package(tmp_path / "pkg", tool_prefix="import subprocess\n")
    with pytest.raises(ValueError, match="tool_safety"):
        check_seed(_refs(tmp_path, package))
    check_seed(_refs(tmp_path, package), unsafe_code=True)


# -- the proposer's edit tools --------------------------------------------------------------------------


def _editor(tmp_path: Path, **config) -> CandidateEditor:
    package = _package(tmp_path / "candidate", runtime={"agent.py": _LOOP})
    return CandidateEditor(
        package,
        read_harness_surfaces(package),
        config=AgentProposerConfig(**{"surfaces": ("prompt_section", "tool", "runtime"), **config}),
        known_task_ids={"task1"},
        role="solver",
    )


def test_the_agent_edits_and_adds_runtime_modules(tmp_path):
    editor = _editor(tmp_path)

    async def run():
        replies = [
            await editor.write({"surface": "runtime", "name": "agent", "text": _LOOP + "# in the task folder\n"}),
            await editor.commit({"draft": "d1", **_WHY}),
            await editor.write({"surface": "runtime", "name": "helpers", "text": "import shutil\n"}),
            await editor.commit({"draft": "d2", **_WHY}),
        ]
        return replies

    replies = asyncio.run(run())
    assert "passes the checks" in replies[0] and replies[1].startswith("Committed: modify runtime 'agent'")
    assert replies[3].startswith("Committed: add runtime 'helpers'")
    assert editor.read("runtime", "agent").endswith("# in the task folder\n")
    assert editor.surfaces.names("runtime") == ("agent", "helpers")
    assert editor.read("runtime") == "The candidate's runtime items: agent, helpers."


def test_a_runtime_module_is_named_as_python_imports_it(tmp_path):
    editor = _editor(tmp_path)
    reply = asyncio.run(editor.write({"surface": "runtime", "name": "class", "text": "x = 1\n"}))
    assert "must be a Python module name" in reply


def test_runtime_is_not_editable_unless_configured(tmp_path):
    editor = _editor(tmp_path, surfaces=("prompt_section", "tool"))
    reply = asyncio.run(editor.write({"surface": "runtime", "name": "agent", "text": _LOOP}))
    assert "surface 'runtime' is not allowed" in reply


def test_a_draft_with_unsafe_tool_code_passes_only_with_unsafe_code(tmp_path):
    tool = "import subprocess\n" + (_EXAMPLES / _TOOL).read_text(encoding="utf-8")
    for unsafe, verdict in ((False, "fails these checks"), (True, "passes the checks")):
        editor = _editor(tmp_path / str(unsafe), unsafe_code=unsafe)
        reply = asyncio.run(editor.write({"surface": "tool", "name": "JsonCheckTool", "text": tool}))
        assert verdict in reply, reply


# -- configuration and research --------------------------------------------------------------------------


def test_the_configuration_accepts_runtime_and_unsafe_code():
    config = AgentProposerConfig.from_dict({"surfaces": ["prompt_section", "runtime"], "unsafe_code": True})
    assert config.surfaces == ("prompt_section", "runtime") and config.unsafe_code is True
    assert AgentProposerConfig.from_dict({}).unsafe_code is False
    with pytest.raises(ValueError, match="unsafe_code must be true or false"):
        AgentProposerConfig.from_dict({"unsafe_code": "yes"})
    with pytest.raises(ValueError, match="surfaces must be a non-empty subset"):
        AgentProposerConfig.from_dict({"surfaces": ["loop"]})


def test_research_lists_runtime_modules_only_for_a_node_that_has_some(tmp_path):
    plain = _package(tmp_path / "plain")
    looped = _package(tmp_path / "looped", runtime={"agent.py": _LOOP})
    tree = tmp_path / "tree_state.yaml"
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    nodes = [
        {"node_id": "seed", "harness_refs_path": _refs(tmp_path / "a", plain)},
        {"node_id": "c0001", "harness_refs_path": _refs(tmp_path / "b", looped)},
    ]
    tree.write_text(yaml.safe_dump({"tree": {"nodes": nodes}}), encoding="utf-8")

    assert "runtime" not in read_node_harness(tree, "seed")
    assert "runtime: agent" in read_node_harness(tree, "c0001")
    assert read_node_harness(tree, "c0001", "runtime", "agent") == _LOOP
