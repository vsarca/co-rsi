# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A candidate's static checks (``proposer_core/static_checks.py``) on small packages under ``tmp_path``."""

import json
import shutil
from pathlib import Path

from library.algorithms.wallace.operators._shared.wallace.proposer_core import static_checks
from library.algorithms.wallace.operators._shared.wallace.proposer_core.static_checks import (
    package_checks,
    rail_contract_check,
)

_EXAMPLES = Path(static_checks.__file__).parent / "examples"
_RAIL = "rails/RepeatedCallRail.py"


def _package(root: Path, tool: str = "") -> Path:
    """A package with the example rail and one tool: the example tool, or ``tool``'s code as ``JsonCheckTool``."""
    (root / "tools").mkdir(parents=True)
    shutil.copytree(_EXAMPLES / "rails", root / "rails")
    tool_file = root / "tools" / "JsonCheckTool.py"
    if tool:
        tool_file.write_text(tool, encoding="utf-8")
    else:
        shutil.copy(_EXAMPLES / "tools" / "JsonCheckTool.py", tool_file)
    manifest = {
        "id": "checks-fixture",
        "package_type": "plugin",
        "version": "1.0.0",
        "tools": [{"file": "tools/JsonCheckTool.py", "class_name": "JsonCheckTool"}],
        "rails": [{"file": _RAIL, "class_name": "RepeatedCallRail"}],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _kinds(checks) -> list[str]:
    return [check.name.split(":")[0] for check in checks]


def _example_tool(*, before: str = "", schema_required: str = '["text"]') -> str:
    text = (_EXAMPLES / "tools" / "JsonCheckTool.py").read_text(encoding="utf-8")
    return before + text.replace('"required": ["text"]', f'"required": {schema_required}')


def test_the_example_tool_and_rail_pass_and_the_manifest_is_left_as_written(tmp_path):
    package = _package(tmp_path / "pkg")
    # A registry yaml of the old system is not read: the manifest alone says what the package holds.
    (package / "tools" / "tools.yaml").write_text("tools: []\n", encoding="utf-8")
    manifest = (package / "manifest.json").read_text(encoding="utf-8")
    assert package_checks("solver", package) == []
    assert rail_contract_check("solver", package, _RAIL) == []
    assert (package / "manifest.json").read_text(encoding="utf-8") == manifest


def test_an_unsafe_tool_fails_its_scan_and_is_never_imported(tmp_path):
    # Imported, this tool would fail to resolve: its scan must stop the checks first.
    package = _package(tmp_path / "pkg", _example_tool(before='import subprocess\nraise RuntimeError("imported")\n'))
    checks = package_checks("solver", package)
    assert _kinds(checks) == ["tool_safety"]
    assert "dangerous import 'subprocess' in tools/JsonCheckTool.py" in checks[0].error


def test_a_tool_that_fails_to_import_fails_resolution(tmp_path):
    package = _package(tmp_path / "pkg", _example_tool(before='raise RuntimeError("broken tool")\n'))
    checks = package_checks("solver", package)
    assert _kinds(checks) == ["harness_resolve"]
    assert "broken tool" in checks[0].error


def test_a_tool_that_exits_on_import_fails_resolution_and_the_process_lives_on(tmp_path):
    # ``exit()`` passes the scan; imported in the run's own process, it must fail the check, not end the run.
    for name, code in (
        ("exit", "exit(3)\n"),
        ("system_exit", "raise SystemExit(4)\n"),
        ("kbi", "raise KeyboardInterrupt\n"),
    ):
        package = _package(tmp_path / name, _example_tool(before=code))
        checks = package_checks("solver", package)
        assert _kinds(checks) == ["harness_resolve"], name
        assert checks[0].error.startswith(("SystemExit", "KeyboardInterrupt")), checks[0].error


def test_a_tool_whose_schema_requires_an_unknown_property_fails(tmp_path):
    package = _package(tmp_path / "pkg", _example_tool(schema_required='["text", "missing"]'))
    checks = package_checks("solver", package)
    assert [check.name for check in checks] == ["tool_schema:solver:check_json"]
    assert "unknown properties: ['missing']" in checks[0].error


def _with_skill(package: Path, files: dict[str, str]) -> Path:
    """``package`` with skill ``s``, listed in its manifest, holding a valid ``SKILL.md`` and ``files``."""
    skill = package / "skills" / "s"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: s\ndescription: A skill\n---\nDo it.\n", encoding="utf-8")
    for name, text in files.items():
        (skill / name).write_text(text, encoding="utf-8")
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    manifest["skills"] = [{"dir": "skills/s"}]
    (package / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return package


def test_a_safe_skill_passes_and_its_files_must_parse(tmp_path):
    package = _with_skill(_package(tmp_path / "pkg"), {"run.py": "import json\nprint(json.dumps({}))\n"})
    assert package_checks("solver", package) == []
    (package / "skills" / "s" / "data.json").write_text("{not json", encoding="utf-8")
    assert [check.name for check in package_checks("solver", package)] == ["json_parse:solver/skills/s/data.json"]


def test_an_unsafe_skill_fails_its_scan_and_stops_resolution(tmp_path):
    files = {"run.py": "import subprocess\nsubprocess.run(['ls'])\n", "setup.sh": "rm -rf /\n"}
    # A tool that fails if imported: the failed skill scan must stop the checks before resolution.
    package = _with_skill(_package(tmp_path / "pkg", _example_tool(before='raise RuntimeError("imported")\n')), files)
    checks = package_checks("solver", package)
    assert [check.name for check in checks] == ["skill_safety:solver:s"]
    for error in (
        "dangerous import 'subprocess' in skills/s/run.py",
        "dangerous call 'subprocess.run' in skills/s/run.py",
        "forbidden executable file type: skills/s/setup.sh",
    ):
        assert error in checks[0].error


def test_a_skill_with_a_hidden_file_fails_its_scan_and_one_without_skill_md_fails_to_load(tmp_path):
    package = _with_skill(_package(tmp_path / "pkg"), {".secret": "x"})
    checks = package_checks("solver", package)
    assert [check.name for check in checks] == ["skill_safety:solver:s"]
    assert "hidden path not allowed: skills/s/.secret" in checks[0].error, "named by its package path"
    (package / "skills" / "s" / "SKILL.md").unlink()
    assert _kinds(package_checks("solver", package)) == ["harness_load"]


def test_a_missing_manifest_fails_the_load(tmp_path):
    assert _kinds(package_checks("solver", tmp_path)) == ["harness_load"]


def test_a_manifest_that_does_not_parse_fails_only_the_load(tmp_path):
    package = _package(tmp_path / "pkg")
    (package / "manifest.json").write_text("{not json", encoding="utf-8")
    assert _kinds(package_checks("solver", package)) == ["harness_load"]


def test_a_syntax_error_is_reported_once_by_the_scan_that_parses_the_file(tmp_path):
    package = _with_skill(_package(tmp_path / "pkg", "class JsonCheckTool(:\n"), {"run.py": "def (:\n"})
    (package / _RAIL).write_text("class RepeatedCallRail(:\n", encoding="utf-8")
    checks = package_checks("solver", package)
    assert _kinds(checks) == ["tool_safety", "rail_safety", "skill_safety"]
    assert all("python parse failed" in check.error for check in checks)
    assert rail_contract_check("solver", package, _RAIL) == [], "the rail's scan reports it"


def test_a_tool_file_that_is_not_utf8_fails_its_scan(tmp_path):
    package = _package(tmp_path / "pkg")
    (package / "tools" / "JsonCheckTool.py").write_bytes(b"\xff\xfe\x00bad")
    checks = package_checks("solver", package)
    assert _kinds(checks) == ["tool_safety"]
    assert "can't decode" in checks[0].error


def test_a_python_file_of_no_item_is_still_compiled(tmp_path):
    package = _package(tmp_path / "pkg")
    (package / "notes.py").write_text("def (:\n", encoding="utf-8")
    assert [check.name for check in package_checks("solver", package)] == ["python_compile:solver/notes.py"]


def test_a_rail_that_reads_a_key_the_host_never_fills_fails_its_contract(tmp_path):
    package = _package(tmp_path / "pkg")
    rail = package / _RAIL
    rail.write_text(
        rail.read_text(encoding="utf-8") + "\n\ndef task_of(ctx):\n    return ctx.extra['task']\n", encoding="utf-8"
    )
    checks = rail_contract_check("solver", package, _RAIL)
    assert [check.name for check in checks] == [f"rail_runtime_contract:solver:{_RAIL}"]
    assert "ctx.extra keys ['task']" in checks[0].error
