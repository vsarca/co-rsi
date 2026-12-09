# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The virtual package (``proposer_core/surfaces.py`` and ``apply_changes.py``): a package read as flat items.

No model and no engine: packages written under ``tmp_path``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from library.algorithms.wallace.operators._shared.wallace.proposer_core.apply_changes import apply_harness_changes
from library.algorithms.wallace.operators._shared.wallace.proposer_core.reply import HarnessChange
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (
    check_seed,
    harness_files,
    read_harness_surfaces,
)

_SKILL = "---\nname: {name}\ndescription: {name} skill\n---\nDo {name}.\n"
_TOOL = "import json\n\n\nclass {name}:\n    pass\n"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _package(root: Path, **manifest) -> Path:
    _write(root / "manifest.json", json.dumps({"id": "fixture", "package_type": "plugin", **manifest}))
    return root


def _items_package(root: Path) -> Path:
    """Files named as the package likes, inside the folder of their kind."""
    _write(root / "prompt_sections" / "deep" / "advice.md", "File advice.\n")
    _write(root / "skills" / "alpha" / "SKILL.md", _SKILL.format(name="alpha"))
    _write(root / "skills" / "alpha" / "refs" / "notes.md", "Notes.\n")
    (root / "skills" / "alpha" / "logo.bin").write_bytes(b"\xff\xfe\x00\x80")
    _write(root / "tools" / "misc.py", _TOOL.format(name="CheckTool"))
    _write(root / "rails" / "r.py", _TOOL.format(name="GuardRail"))
    return _package(
        root,
        description="a plugin",
        prompt_sections=[
            {"file": "prompt_sections/deep/advice.md", "priority": 20},
        ],
        skills=["skills/alpha"],
        tools=[{"file": "tools/misc.py", "class_name": "CheckTool"}],
        rails=[{"file": "rails/r.py", "class": "GuardRail"}],
    )


def _refs(tmp_path: Path, package: Path) -> str:
    refs = tmp_path / "refs.yaml"
    refs.write_text(yaml.safe_dump({"version": 1, "harness_refs": {"solver": str(package)}}), encoding="utf-8")
    return str(refs)


# -- reading ----------------------------------------------------------------------------


def test_a_package_reads_as_flat_items_under_virtual_paths(tmp_path):
    surfaces = read_harness_surfaces(_items_package(tmp_path))

    sections = [(item.name, item.text.strip(), item.priority) for item in surfaces.prompt_sections]
    assert sections == [("advice", "File advice.", 20)]
    alpha = surfaces.skill("alpha")
    assert (alpha.description, alpha.body) == ("alpha skill", "Do alpha.")
    assert sorted(alpha.files) == ["SKILL.md", "refs/notes.md"], "a file that is not text is left out"
    assert surfaces.names("tool") == ("CheckTool",) and surfaces.names("rail") == ("GuardRail",)
    assert [(file.path, file.real) for file in harness_files(surfaces)] == [
        ("prompt_sections/advice.md", "prompt_sections/deep/advice.md"),
        ("rails/GuardRail.py", "rails/r.py"),
        ("skills/alpha/SKILL.md", "skills/alpha/SKILL.md"),
        ("skills/alpha/refs/notes.md", "skills/alpha/refs/notes.md"),
        ("tools/CheckTool.py", "tools/misc.py"),
    ]


def test_what_the_plugin_loader_rejects_cannot_be_read(tmp_path):
    _write(tmp_path / "docs" / "advice.md", "text")
    _package(tmp_path, prompt_sections=[{"file": "docs/advice.md"}])

    with pytest.raises(ValueError, match="the plugin loader rejects the package"):
        read_harness_surfaces(tmp_path)
    with pytest.raises(ValueError, match="no manifest.json"):
        read_harness_surfaces(tmp_path / "docs")


def test_every_item_that_breaks_a_rule_is_named(tmp_path):
    _write(tmp_path / "lib" / "beta" / "SKILL.md", _SKILL.format(name="beta"))
    _write(tmp_path / "code" / "a.py", _TOOL.format(name="A"))
    _write(tmp_path / "tools" / "b.py", "class B:\n    pass\n")
    _write(tmp_path / "tools" / "helper.py", "VALUE = 1\n")
    _write(
        tmp_path / "tools" / "c.py",
        "from helper import VALUE\nfrom . import b\nimport tools.b\n\n\nclass C:\n    pass\n",
    )
    _package(
        tmp_path,
        prompt_sections=[{"name": "inline", "content": {"en": "Advice."}}],
        skills=["lib/beta"],
        tools=[
            {"file": "code/a.py", "class_name": "A"},
            {"file": "tools/b.py"},
            {"file": "tools/c.py", "class_name": "C"},
        ],
    )

    with pytest.raises(ValueError) as caught:
        read_harness_surfaces(tmp_path)

    message = str(caught.value)
    for problem in (
        "prompt section 'inline' is inline; keep it in a file under prompt_sections/",
        "skill 'beta' is not in skills/",
        "tool file code/a.py is not in tools/",
        "tool file tools/b.py names no class",
        "tool 'C' imports other files of the package: helper, ., tools.b",
    ):
        assert problem in message


def test_a_seed_that_a_candidate_could_not_be_is_refused_and_left_as_it_is(tmp_path):
    package = _package(tmp_path / "seed", prompt_sections=[{"file": "prompt_sections/a.md"}])
    _write(package / "prompt_sections" / "a.md", "Advice.\n")
    _write(package / "broken.json", "{not json")
    manifest = (package / "manifest.json").read_bytes()

    with pytest.raises(
        ValueError, match="seed harness 'solver' fails the checks every candidate must pass: json_parse"
    ):
        check_seed(_refs(tmp_path, package))

    (package / "broken.json").unlink()
    check_seed(_refs(tmp_path, package))
    assert (package / "manifest.json").read_bytes() == manifest, "the seed itself is never rewritten"


# -- writing ----------------------------------------------------------------------------


def _apply(package: Path, *changes: HarnessChange) -> None:
    apply_harness_changes(package, read_harness_surfaces(package), changes)


def _manifest(package: Path) -> dict:
    return json.loads((package / "manifest.json").read_text(encoding="utf-8"))


def test_sections_are_added_modified_and_removed_where_the_package_keeps_them(tmp_path):
    package = _items_package(tmp_path)

    _apply(
        package,
        HarnessChange("prompt_section", "add", "fresh", text="Fresh advice."),
        HarnessChange("prompt_section", "modify", "advice", text="Better advice."),
    )

    surfaces = read_harness_surfaces(package)
    assert {item.name: item.text.strip() for item in surfaces.prompt_sections} == {
        "advice": "Better advice.",
        "fresh": "Fresh advice.",
    }
    assert (package / "prompt_sections" / "deep" / "advice.md").is_file()
    _apply(package, HarnessChange("prompt_section", "remove", "advice"))
    assert not (package / "prompt_sections" / "deep" / "advice.md").exists()
    assert _manifest(package)["description"] == "a plugin", "fields that are not items are kept"


def test_a_skill_gets_a_folder_and_an_entry_and_loses_both_when_removed(tmp_path):
    package = _package(tmp_path)

    _apply(package, HarnessChange("skill", "add", "gamma", text="---\ndescription: gamma skill\n---\nDo gamma."))

    assert _manifest(package)["skills"] == ["skills/gamma"]
    assert read_harness_surfaces(package).skill("gamma").body == "Do gamma."
    _apply(package, HarnessChange("skill", "remove", "gamma"))
    assert _manifest(package)["skills"] == [] and not (package / "skills" / "gamma").exists()


def test_a_skills_file_is_written_and_removed_as_it_is_given(tmp_path):
    package = _package(tmp_path)
    text = "---\nname: gamma\ndescription: gamma skill\n---\n\nDo gamma.\n"

    _apply(package, HarnessChange("skill", "add", "gamma", text=text, path="SKILL.md"))
    _apply(package, HarnessChange("skill", "modify", "gamma", text="A tip.\n", path="notes/tip.md"))

    assert _manifest(package)["skills"] == ["skills/gamma"]
    assert (package / "skills" / "gamma" / "SKILL.md").read_text(encoding="utf-8") == text
    assert read_harness_surfaces(package).skill("gamma").files["notes/tip.md"] == "A tip.\n"
    _apply(package, HarnessChange("skill", "remove", "gamma", path="notes/tip.md"))
    assert not (package / "skills" / "gamma" / "notes" / "tip.md").exists()
    assert _manifest(package)["skills"] == ["skills/gamma"], "removing a file keeps the skill"


def test_a_tool_is_added_modified_and_removed_by_its_class(tmp_path):
    package = _items_package(tmp_path)

    _apply(package, HarnessChange("tool", "add", "ExtraTool", text=_TOOL.format(name="ExtraTool")))
    assert {"file": "tools/ExtraTool.py", "class_name": "ExtraTool"} in _manifest(package)["tools"]

    _apply(package, HarnessChange("rail", "modify", "GuardRail", text=_TOOL.format(name="GuardRail") + "# more\n"))
    assert (package / "rails" / "r.py").read_text(encoding="utf-8").endswith("# more\n")
    assert read_harness_surfaces(package).names("rail") == ("GuardRail",)

    _apply(package, HarnessChange("tool", "remove", "CheckTool"))
    assert not (package / "tools" / "misc.py").exists()
    assert read_harness_surfaces(package).names("tool") == ("ExtraTool",)
