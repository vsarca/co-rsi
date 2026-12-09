# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The proposer's helpers (``proposer_core/helper.py``), one function at a time.

No model and no engine: small files and packages under ``tmp_path``.
"""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit, LineageLog, TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import (
    _clip,
    _counted,
    _frozen_results,
    _one_line,
    _package_files,
    _prepare_package,
    _read_json,
    _render_skill,
    _split_frontmatter,
    _static_check_failures,
    _write_json,
    _write_refs,
    _write_text,
    package_sha256,
    parse_reply_mapping,
    read_refs,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts.improver_prompt import CUT_MARKER

# -- files ----------------------------------------------------------------------


def test_write_text_creates_parents_and_ends_in_exactly_one_newline(tmp_path):
    path = tmp_path / "a" / "b.txt"
    _write_text(path, "x")
    assert path.read_text(encoding="utf-8") == "x\n"
    _write_text(path, "y\n")
    assert path.read_text(encoding="utf-8") == "y\n"
    _write_text(path, "é")
    assert path.read_bytes() == "é\n".encode()


def test_write_json_leaves_no_temporary_file_and_round_trips(tmp_path):
    path = tmp_path / "d" / "record.json"
    payload = {"a": 1, "é": "ü", "n": [1, 2]}
    _write_json(path, payload)
    text = path.read_text(encoding="utf-8")
    assert json.loads(text) == payload
    assert '"é": "ü"' in text and '\n  "a": 1' in text and text.endswith("}\n")
    assert [item.name for item in path.parent.iterdir()] == ["record.json"], "no temporary file is left"
    _write_json(path, {"b": 2})
    assert _read_json(path) == {"b": 2}


def test_read_json_gives_an_empty_dict_for_a_missing_invalid_or_non_object_file(tmp_path):
    assert _read_json(tmp_path / "missing.json") == {}
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert _read_json(tmp_path / "bad.json") == {}
    (tmp_path / "list.json").write_text("[1]", encoding="utf-8")
    assert _read_json(tmp_path / "list.json") == {}


# -- text -----------------------------------------------------------------------


@pytest.mark.parametrize("value, expected", [(None, ""), ("", ""), (0, ""), ("  a\n\tb   c ", "a b c"), (5, "5")])
def test_one_line_collapses_whitespace_and_gives_empty_for_falsy_values(value, expected):
    assert _one_line(value) == expected


def test_clip_keeps_short_text_and_never_exceeds_the_limit():
    assert _clip("abc", 3) == "abc"
    assert _clip("abc", 10) == "abc"
    assert _clip("x" * 100, 100) == "x" * 100
    for length in range(0, 401, 7):
        for limit in range(0, 201, 3):
            assert len(_clip("x" * length, limit)) <= limit


def test_clip_keeps_two_thirds_of_the_room_for_the_start_and_marks_the_cut():
    text = "".join(chr(97 + index % 26) for index in range(1_000))
    room = 300 - len(CUT_MARKER.format(omitted=len(text)))
    head, tail = room * 2 // 3, room - room * 2 // 3
    assert _clip(text, 300) == text[:head] + CUT_MARKER.format(omitted=len(text) - head - tail) + text[-tail:]


def test_clip_below_the_marker_length_cuts_plainly():
    assert _clip("y" * 100, 5) == "yyyyy"
    assert _clip("abc", 0) == ""


# -- packages -------------------------------------------------------------------


def test_package_files_lists_sorted_files_without_caches(tmp_path):
    for rel in (
        "b.txt",
        "a/c.txt",
        "__pycache__/x.pyc",
        "a/__pycache__/y.pyc",
        "z.pyc",
        "__pycache__/m.cpython-312.pyc.140234",
    ):
        _write(tmp_path / rel, "x")
    (tmp_path / "empty_dir").mkdir()
    assert [path.relative_to(tmp_path).as_posix() for path in _package_files(tmp_path)] == ["a/c.txt", "b.txt"]


def test_package_sha256_depends_on_relative_paths_and_bytes_only(tmp_path):
    one, two, three = tmp_path / "one", tmp_path / "two", tmp_path / "three"
    _write(one / "x.txt", "x")
    _write(one / "d" / "y.md", "y")
    _write(two / "d" / "y.md", "y")  # same files, other creation order
    _write(two / "x.txt", "x")
    _write(three / "x.txt", "x")
    _write(three / "e" / "y.md", "y")  # same names and bytes, other directory
    assert package_sha256(one) == package_sha256(two)
    assert package_sha256(one) != package_sha256(three), "the directory is part of the path"
    _write(two / "__pycache__" / "m.pyc", "cache")
    _write(two / "z.pyc", "cache")
    assert package_sha256(one) == package_sha256(two), "build caches do not count"
    original = package_sha256(one)
    _write(two / "x.txt", "X")
    assert package_sha256(two) != original
    (one / "x.txt").rename(one / "w.txt")
    assert package_sha256(one) != original


def test_prepare_package_copies_a_plugin_into_a_fresh_destination(tmp_path):
    source = _plugin_package(tmp_path / "src" / "pkg")
    _write(source / "__pycache__" / "c.pyc", "cache")
    before = _digest(source)
    destination = tmp_path / "dest"
    _write(destination / "stale.txt", "old")

    role, package = _prepare_package(_refs(tmp_path, source), destination)

    assert (role, package) == ("solver", destination / "pkg")
    assert not (destination / "stale.txt").exists()
    assert not any("__pycache__" in path.parts for path in package.rglob("*"))
    assert _digest(source) == before, "the source package is never modified"
    assert json.loads((package / "manifest.json").read_text(encoding="utf-8")) == json.loads(
        (source / "manifest.json").read_text(encoding="utf-8")
    ), "the manifest keeps what it lists"


def test_prepare_package_refuses_refs_whose_package_is_not_a_directory(tmp_path):
    with pytest.raises(ValueError, match="derived-from node's package is not a directory"):
        _prepare_package(_refs(tmp_path, tmp_path / "missing"), tmp_path / "dest")


def test_static_check_failures_are_empty_for_a_prepared_package_and_named_otherwise(tmp_path):
    _, package = _prepare_package(_refs(tmp_path, _plugin_package(tmp_path / "pkg")), tmp_path / "dest")
    assert _static_check_failures("solver", package) == []
    _write(package / "broken.yaml", "key: [unclosed\n")
    _write(package / "broken.json", "{not json")
    assert [item.split(":")[0] for item in _static_check_failures("solver", package)] == ["yaml_parse", "json_parse"]
    failures = _static_check_failures("solver", tmp_path / "not_a_dir")
    assert [item.split(":")[0] for item in failures] == ["harness_load"], "the items are not read again to fail again"


def test_write_refs_writes_a_valid_one_role_refs_file(tmp_path, monkeypatch):
    _, package = _prepare_package(_refs(tmp_path, _plugin_package(tmp_path / "pkg")), tmp_path / "dest")
    path = tmp_path / "candidate" / "harness_refs.yaml"
    assert _write_refs(path, role="solver", package=package, source_refs="parent.yaml") == str(path)
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
        "version": 1,
        "harness_refs": {"solver": str(package.resolve())},
        "source_harness_refs_path": "parent.yaml",
    }
    monkeypatch.chdir(tmp_path)
    _write_refs(path, role="solver", package=package.relative_to(tmp_path), source_refs="parent.yaml")
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["harness_refs"] == {"solver": str(package.resolve())}


def test_read_refs_gives_the_one_role_and_its_package_resolved_against_the_file(tmp_path):
    package = _plugin_package(tmp_path / "pkg")
    assert read_refs(_refs(tmp_path, package)) == ("solver", package.resolve())
    relative = tmp_path / "relative.yaml"
    relative.write_text(yaml.safe_dump({"harness_refs": {"solver": "pkg"}}), encoding="utf-8")
    assert read_refs(relative) == ("solver", package.resolve())


@pytest.mark.parametrize(
    "content",
    [{"harness_refs": {}}, {"harness_refs": {"a": "x", "b": "y"}}, {"solver": "pkg"}, ["solver"]],
)
def test_read_refs_refuses_a_file_that_does_not_name_exactly_one_harness(tmp_path, content):
    path = tmp_path / "refs.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one harness"):
        read_refs(path)
    with pytest.raises(OSError):
        read_refs(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    "reply",
    [
        '```json\n{"a": 1, "quote": "```yaml\\nx: 2\\n```"}\n```',
        "Here it is:\n```yaml\na: 1\nquote: x\n```",
        'Text, then ```\n{"a": 1, "quote": "x"}\n``` and more',
        'The answer is {"a": 1, "quote": "x"} as asked.',
        "a: 1\nquote: x",
    ],
)
def test_parse_reply_mapping_reads_each_form_a_model_replies_in(reply):
    assert parse_reply_mapping(reply)["a"] == 1


def test_parse_reply_mapping_refuses_a_reply_without_a_mapping():
    with pytest.raises(ValueError):
        parse_reply_mapping("just prose")
    with pytest.raises(ValueError):
        parse_reply_mapping('```json\n{"a": 1}\n``` and more after it')


# -- SKILL.md ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("plain body\n", ({}, "plain body")),
        ("---\nname: x\nno closing line", ({}, "---\nname: x\nno closing line")),
        ("---\nname: x\ndescription: d\n---\n\nBody\n", ({"name": "x", "description": "d"}, "Body")),
        ("---\nkey: [unclosed\n---\nBody", ({}, "Body")),
        ("---\n- a\n---\nBody", ({}, "Body")),
        ("--- \nname: x\n---\nBody", ({"name": "x"}, "Body")),
        ("---\nname: x\n", ({}, "---\nname: x")),
    ],
)
def test_split_frontmatter_separates_a_valid_mapping_from_the_body(text, expected):
    assert _split_frontmatter(text) == expected


def test_render_skill_writes_frontmatter_then_the_stripped_body_and_round_trips():
    frontmatter = {"name": "skill", "description": "Öffnen, wenn es hakt"}
    text = _render_skill(frontmatter, "  Body\n\n")
    assert text == "---\nname: skill\ndescription: Öffnen, wenn es hakt\n---\n\nBody\n"
    assert _split_frontmatter(text) == (frontmatter, "Body")


# -- frozen run counts ---------------------------------------------------------------


def test_counted_and_frozen_results_read_the_parents_commit():
    root = _commit(
        "seed",
        "blank-root",
        TaskEpisodes(task_id="t0", episodes=4, passes=4),
        TaskEpisodes(task_id="t1", episodes=4, passes=1),
    )
    parent = _commit(
        "c0001", "seed", TaskEpisodes(task_id="t1", episodes=4, passes=3), TaskEpisodes(task_id="t2", episodes=4)
    )
    assert _counted(parent) == {"t1": parent.results[0], "t2": parent.results[1]}
    assert _counted(_commit("empty", "seed")) == {}
    unrun = TaskEpisodes(task_id="t3")
    assert _counted(_commit("unrun", "seed", unrun)) == {"t3": unrun}
    assert _frozen_results(_assignment(None)) == {}
    assert _frozen_results(_assignment(LineageLog.from_chain((root, parent)))) == _counted(parent)


# -- doubles --------------------------------------------------------------------------


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _plugin_package(root: Path) -> Path:
    """A native ``manifest.json`` Plugin with one prompt section and one skill."""
    _write(root / "prompt_sections" / "lesson.md", "Old lesson.\n")
    _write(root / "skills" / "existing" / "SKILL.md", "---\nname: existing\ndescription: Existing skill\n---\nCheck.\n")
    _write(
        root / "manifest.json",
        json.dumps(
            {
                "id": "plugin-fixture",
                "package_type": "plugin",
                "version": "1.0.0",
                "prompt_sections": [{"file": "prompt_sections/lesson.md", "priority": 20}],
                "skills": [{"dir": "skills/existing", "mode": "auto_list"}],
            }
        ),
    )
    return root


def _refs(root: Path, package: Path) -> str:
    refs = root / f"{package.name}_refs.yaml"
    refs.write_text(yaml.safe_dump({"version": 1, "harness_refs": {"solver": str(package)}}), encoding="utf-8")
    return str(refs)


def _digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _commit(node_id: str, parent_id: str, *results: TaskEpisodes) -> Commit:
    return Commit(
        node_id=node_id,
        parent_id=parent_id,
        harness_refs_path=f"/h/{node_id}.yaml",
        pass_task_ids=(),
        results=results,
    )


def _assignment(lineage: LineageLog | None) -> Draw:
    return Draw(
        draw=1,
        node_id="c0001",
        harness_refs_path="/h/c0001.yaml",
        focus_task_ids=(),
        priority=1.0,
        lineage=lineage,
    )
