# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Writing the candidate: changes, written into a prepared copy of B's package.

Each change is an item change; this module decides where a new item's file goes and keeps the
package's ``manifest.json`` in step.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from library.algorithms.wallace.operators._shared.wallace.proposer_core import liteagent_layout
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import (
    MANIFEST,
    _one_line,
    _read_json,
    _render_skill,
    _split_frontmatter,
    _write_json,
    _write_text,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.reply import HarnessChange
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (
    FOLDERS,
    RUNTIME_SURFACE,
    HarnessSurfaces,
    manifest_list,
)

# A new prompt section's priority when its change gives none; the optimizer's executor gives this one too.
DEFAULT_SECTION_PRIORITY = 30


def apply_harness_changes(
    package: Path,
    surfaces: HarnessSurfaces,
    changes: Iterable[HarnessChange],
) -> None:
    """Write ``changes`` into a prepared copy of B's package, and its manifest with them; a LiteAgent package's
    ``agent.yaml`` and prompt-section index instead (``liteagent_layout``)."""
    package = package.resolve()
    if liteagent_layout.is_liteagent(package):
        for change in changes:
            if change.surface == RUNTIME_SURFACE:
                _apply_runtime_change(package, surfaces, change)
            else:
                liteagent_layout.apply_change(package, surfaces, change, _render_skill)
        return
    manifest = _read_json(package / MANIFEST)
    for change in changes:
        if change.surface == RUNTIME_SURFACE:
            # Not the loader's: the manifest has no list for runtime modules, and gets none.
            _apply_runtime_change(package, surfaces, change)
            continue
        folder = FOLDERS[change.surface]
        entries = manifest[folder] = manifest_list(manifest, folder)
        if change.surface == "prompt_section":
            _apply_section_change(package, surfaces, entries, change)
        elif change.surface == "skill":
            _apply_skill_change(package, surfaces, entries, change)
        else:
            _apply_code_change(package, surfaces, entries, change)
    _write_json(package / MANIFEST, manifest)


def _position(entries: list[Any], package: Path, key: str, file: str) -> int:
    """The entry that names ``file`` (package-relative) under ``key``; a plain string entry is its own ``dir``."""
    target = (package / file).resolve()
    return next(
        index
        for index, entry in enumerate(entries)
        if (package / (entry if isinstance(entry, str) else entry.get(key, ""))).resolve() == target
    )


def _apply_section_change(package: Path, surfaces: HarnessSurfaces, entries: list[Any], change: HarnessChange) -> None:
    if change.operation == "add":
        target = f"{FOLDERS['prompt_section']}/{change.name}.md"
        if (package / target).exists():
            raise ValueError(f"prompt section file {target} already exists")
        _write_text(package / target, change.text)
        priority = DEFAULT_SECTION_PRIORITY if change.priority is None else change.priority
        entries.append({"file": target, "priority": priority})
        return

    item = surfaces.section(change.name)
    if change.operation == "modify":
        _write_text(package / item.file, change.text)
        return

    del entries[_position(entries, package, "file", item.file)]
    (package / item.file).unlink()


def _apply_skill_file_change(
    package: Path, surfaces: HarnessSurfaces, entries: list[Any], change: HarnessChange
) -> None:
    """Write or remove one file of a skill, as it is given; ``add`` is a new skill, written from its first file."""
    if change.operation == "add":
        directory = f"{FOLDERS['skill']}/{change.name}"
        if (package / directory).exists():
            raise ValueError(f"skill directory {directory} already exists")
        _write_text(package / directory / change.path, change.text)
        entries.append(directory)
        return
    target = package / surfaces.skill(change.name).directory / change.path
    if change.operation == "modify":
        _write_text(target, change.text)
    else:
        target.unlink()


def _apply_skill_change(package: Path, surfaces: HarnessSurfaces, entries: list[Any], change: HarnessChange) -> None:
    if change.path:
        _apply_skill_file_change(package, surfaces, entries, change)
        return
    if change.operation == "add":
        directory = f"{FOLDERS['skill']}/{change.name}"
        if (package / directory).exists():
            raise ValueError(f"skill directory {directory} already exists")
        frontmatter, body = _split_frontmatter(change.text)
        description = _one_line(frontmatter.get("description"))
        content = _render_skill({"name": change.name, "description": description}, body)
        _write_text(package / directory / "SKILL.md", content)
        entries.append(directory)
        return

    item = surfaces.skill(change.name)
    skill_dir = package / item.directory
    if change.operation == "modify":
        # Keep the skill's frontmatter, its name (what the agent calls it by) and its
        # description.  Take the body from the new text, ignoring its frontmatter.
        frontmatter, _ = _split_frontmatter(item.files.get("SKILL.md", ""))
        _, body = _split_frontmatter(change.text)
        frontmatter = {
            **frontmatter,
            "name": frontmatter.get("name") or item.name,
            "description": item.description,
        }
        content = _render_skill(frontmatter, body)
        _write_text(skill_dir / "SKILL.md", content)
        return

    del entries[_position(entries, package, "dir", item.directory)]
    shutil.rmtree(skill_dir)


def _apply_runtime_change(package: Path, surfaces: HarnessSurfaces, change: HarnessChange) -> None:
    """Write or remove one runtime module: ``runtime/<module>.py``, outside the manifest."""
    if change.operation == "add":
        target = f"{FOLDERS[RUNTIME_SURFACE]}/{change.name}.py"
        if (package / target).exists():
            raise ValueError(f"runtime file {target} already exists")
        _write_text(package / target, change.text)
        return
    item = surfaces.code_item(RUNTIME_SURFACE, change.name)
    if change.operation == "modify":
        _write_text(package / item.file, change.text)
    else:
        (package / item.file).unlink()


def _apply_code_change(package: Path, surfaces: HarnessSurfaces, entries: list[Any], change: HarnessChange) -> None:
    """Write a tool or rail: its Python file, named by its class, and its manifest entry."""
    if change.operation == "add":
        target = f"{FOLDERS[change.surface]}/{change.name}.py"
        if (package / target).exists():
            raise ValueError(f"{change.surface} file {target} already exists")
        _write_text(package / target, change.text)
        entries.append({"file": target, "class_name": change.name})
        return

    item = surfaces.code_item(change.surface, change.name)
    if change.operation == "modify":
        _write_text(package / item.file, change.text)
        return

    del entries[_position(entries, package, "file", item.file)]
    (package / item.file).unlink()
