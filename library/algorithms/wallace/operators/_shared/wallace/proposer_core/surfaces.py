# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The harness as the proposers see it: flat items, read from a package by the plugin loader.

The items are prompt sections, skills, tools and rails, and the optional runtime modules.  The loader
decides which packages can be read; on top of its rules, each kind of item lives in its own folder
(``FOLDERS``), and a tool or rail file imports no other file of the package.  Runtime modules are not the
loader's: they are the Python files directly in the package's ``runtime/`` folder, the solver's own loop for a
solver that runs it (such as a LiteAgent), each named by its module name.
Inside those folders a package names its files as
it likes: the proposers never see the names.  They address an item by ``(surface, name)``, a tool
or rail by its class, and a file of a skill by its path in the skill's folder.  ``harness_files``
gives each file the virtual path that diffs and prompts show.  ``apply_changes`` writes changes back.
"""

from __future__ import annotations

import ast
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import yaml
from openjiuwen.harness.resources.extension_loader import load_plugin_package

from library.algorithms.wallace.operators._shared.wallace.proposer_core import liteagent_layout
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import (
    MANIFEST,
    _package_files,
    _prepare_package,
    _read_json,
    _split_frontmatter,
    _static_check_failures,
    read_refs,
)

#: Each surface's manifest list, which is also the folder its files live in; ``runtime`` has a folder only.
FOLDERS = {
    "prompt_section": "prompt_sections",
    "skill": "skills",
    "tool": "tools",
    "rail": "rails",
    "runtime": "runtime",
}
#: The surface of the solver's own loop: whole Python files in ``runtime/``, named by module, outside the manifest.
RUNTIME_SURFACE = "runtime"
#: The surfaces whose items are a Python file and the class in it the manifest names.
CODE_SURFACES = ("tool", "rail")
# The module name the loader gives a package's files: ``openjiuwen.extensions.harness.<package>``.
_EXTENSION_MODULE = "openjiuwen.extensions.harness."
#: The list of a candidate's drafts, at its package's root while the agent proposer works on it
#: (``edit_tools``): ``files``, each draft's package-relative file, and ``skill_folders``, the folders
#: of new skills that drafts made.  The items read here leave those files out.
DRAFT_MANIFEST = "wallace_drafts.json"


@dataclass(frozen=True, slots=True)
class PromptSectionItem:
    """One prompt section: its package-relative ``.md`` file."""

    name: str
    text: str
    file: str
    priority: int = 100  # The loader's default.


@dataclass(frozen=True, slots=True)
class SkillItem:
    """One skill: its text files by path in its folder, ``SKILL.md`` among them.

    ``other_files`` are the files that are not text, by path, with their size in bytes: they are
    named to the proposers, but cannot be shown or edited.
    """

    name: str
    description: str
    body: str
    directory: str
    files: dict[str, str] = field(default_factory=dict)
    other_files: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CodeItem:
    """One tool or rail, named by its class, or one runtime module, named by its module: its package-relative
    Python file."""

    name: str
    text: str
    file: str


@dataclass(frozen=True, slots=True)
class HarnessSurfaces:
    """A package's prompt sections, skills, tools and rails, and its runtime modules."""

    prompt_sections: tuple[PromptSectionItem, ...] = ()
    skills: tuple[SkillItem, ...] = ()
    tools: tuple[CodeItem, ...] = ()
    rails: tuple[CodeItem, ...] = ()
    runtime: tuple[CodeItem, ...] = ()

    def items(self, surface: str) -> tuple[Any, ...]:
        return {
            "prompt_section": self.prompt_sections,
            "skill": self.skills,
            "tool": self.tools,
            "rail": self.rails,
            RUNTIME_SURFACE: self.runtime,
        }[surface]

    def names(self, surface: str) -> tuple[str, ...]:
        return tuple(item.name for item in self.items(surface))

    def code_item(self, surface: str, name: str) -> CodeItem:
        for item in self.items(surface):
            if item.name == name:
                return item
        raise KeyError(f"no {surface} named {name!r}")

    # Lookups raise KeyError, never StopIteration: these run in worker
    # threads, and asyncio cannot carry a StopIteration back to the caller.
    def section(self, name: str) -> PromptSectionItem:
        for item in self.prompt_sections:
            if item.name == name:
                return item
        raise KeyError(f"no prompt section named {name!r}")

    def skill(self, name: str) -> SkillItem:
        for item in self.skills:
            if item.name == name:
                return item
        raise KeyError(f"no skill named {name!r}")


class HarnessFile(NamedTuple):
    """One file of the harness: its virtual path, its package-relative path and its text.

    A prompt section's file also has its priority, which the manifest keeps.
    """

    path: str
    real: str
    text: str
    priority: int | None = None


def manifest_list(manifest: dict[str, Any], key: str) -> list[Any]:
    """One of the manifest's lists, as the loader reads it: a single entry counts as a list of one."""
    value = manifest.get(key)
    return value if isinstance(value, list) else [] if value is None else [value]


def read_harness_surfaces(package: Path) -> HarnessSurfaces:
    """Read a package's items; raise ``ValueError`` naming what the loader or the rules here reject.

    A package laid out as a LiteAgent candidate (``liteagent_layout.is_liteagent``) is read from its ``agent.yaml``
    and its places instead of a plugin manifest; the items are the same.
    """
    package = package.resolve()
    if liteagent_layout.is_liteagent(package):
        return _read_liteagent(package)
    if not (package / MANIFEST).is_file():
        raise ValueError(f"the package has no {MANIFEST}")
    try:
        plugin = load_plugin_package(package / MANIFEST)
    except (OSError, ValueError) as exc:
        raise ValueError(f"the plugin loader rejects the package: {exc}") from exc
    entries = manifest_list(_read_json(package / MANIFEST), "prompt_sections")
    drafts = {(package / file).resolve() for file in _read_json(package / DRAFT_MANIFEST).get("files", [])}
    problems: list[str] = []
    surfaces = HarnessSurfaces(
        prompt_sections=_read_sections(package, entries, plugin.prompt_sections, problems),
        skills=_read_skills(package, plugin.skills, problems, drafts),
        tools=_read_code_items(package, "tool", plugin.tools, problems),
        rails=_read_code_items(package, "rail", plugin.rails, problems),
        runtime=_read_runtime(package, drafts),
    )
    if problems:
        raise ValueError("the package cannot be read as harness items: " + "; ".join(problems))
    return surfaces


def check_seed(harness_refs_path: str, *, unsafe_code: bool = False, liteagent_check: str = "") -> None:
    """Raise ``ValueError`` unless the seed passes the checks a candidate must pass to join the tree; with
    ``unsafe_code``, the checks of ``agent_proposer.unsafe_code``."""
    with tempfile.TemporaryDirectory() as scratch:
        # A copy: the load check rewrites the manifest it checks.
        role, package = _prepare_package(harness_refs_path, Path(scratch) / "seed")
        try:
            rails = [item.file for item in read_harness_surfaces(package).rails]
        except ValueError:
            rails = []  # The static checks report it.
        # Named by the seed's own path, not the copy's.
        copy, source = str(package.resolve()), str(read_refs(harness_refs_path)[1])
        failures = [
            failure.replace(copy, source)
            for failure in _static_check_failures(
                role, package, rails, unsafe_code=unsafe_code, liteagent_check=liteagent_check
            )
        ]
    if failures:
        raise ValueError(f"seed harness {role!r} fails the checks every candidate must pass: " + "; ".join(failures))


def harness_files(surfaces: HarnessSurfaces) -> list[HarnessFile]:
    """Every file of the harness under its virtual path, sorted by it.

    Prompt sections are ``prompt_sections/<name>.md``, skill files ``skills/<name>/<path in the skill>``,
    tools and rails ``tools/<class>.py`` and ``rails/<class>.py``, wherever the package keeps them, and runtime
    modules ``runtime/<module>.py``.
    """
    files = [
        HarnessFile(f"prompt_sections/{item.name}.md", item.file, item.text, item.priority)
        for item in surfaces.prompt_sections
    ]
    for skill in surfaces.skills:
        files.extend(
            HarnessFile(f"skills/{skill.name}/{path}", f"{skill.directory}/{path}", text)
            for path, text in skill.files.items()
        )
    for surface in CODE_SURFACES:
        files.extend(
            HarnessFile(f"{FOLDERS[surface]}/{item.name}.py", item.file, item.text) for item in surfaces.items(surface)
        )
    files.extend(
        HarnessFile(f"{FOLDERS[RUNTIME_SURFACE]}/{item.name}.py", item.file, item.text) for item in surfaces.runtime
    )
    return sorted(files)


def _read_sections(
    package: Path, entries: list[Any], specs: list[Any], problems: list[str]
) -> tuple[PromptSectionItem, ...]:
    """The loader gives one spec per manifest entry, in order, and keeps a file's sections under
    ``prompt_sections/``."""
    items: list[PromptSectionItem] = []
    for entry, spec in zip(entries, specs, strict=False):
        if "file" not in entry:
            problems.append(f"prompt section {spec.name!r} is inline; keep it in a file under prompt_sections/")
        elif spec.name in {item.name for item in items}:
            problems.append(f"two prompt sections are named {spec.name!r}")
        else:
            path = (package / entry["file"]).resolve()
            items.append(
                PromptSectionItem(
                    name=spec.name,
                    text=path.read_text(encoding="utf-8"),
                    file=path.relative_to(package).as_posix(),
                    priority=spec.priority,
                )
            )
    return tuple(items)


def _read_skills(
    package: Path, specs: list[Any], problems: list[str], drafts: set[Path] | frozenset[Path] = frozenset()
) -> tuple[SkillItem, ...]:
    """``drafts`` are the resolved files of the candidate's drafts: a skill's folder may hold some, and they are
    not the skill's."""
    items: list[SkillItem] = []
    for spec in specs:
        directory = Path(spec.dir)
        if package / FOLDERS["skill"] not in directory.parents:
            problems.append(f"skill {directory.name!r} is not in {FOLDERS['skill']}/")
            continue
        if directory.name in {item.name for item in items}:
            problems.append(f"two skills are named {directory.name!r}")
            continue
        # A file that is not text cannot be shown or edited: it is kept as it is, and named.
        files: dict[str, str] = {}
        other_files: dict[str, int] = {}
        for path in _package_files(directory):
            if path.resolve() in drafts:
                continue
            key = path.relative_to(directory).as_posix()
            try:
                files[key] = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                other_files[key] = path.stat().st_size
        frontmatter, body = _split_frontmatter(files.get("SKILL.md", ""))
        items.append(
            SkillItem(
                name=directory.name,
                description=" ".join(str(frontmatter.get("description") or "").split()),
                body=body,
                directory=directory.relative_to(package).as_posix(),
                files=files,
                other_files=other_files,
            )
        )
    return tuple(items)


def _read_code_items(package: Path, surface: str, specs: list[Any], problems: list[str]) -> tuple[CodeItem, ...]:
    folder = FOLDERS[surface]
    items: list[CodeItem] = []
    for spec in specs:
        path = Path(spec.params["file_path"])
        file = path.relative_to(package).as_posix()
        name = str(spec.params.get("class_name") or "")
        if package / folder not in path.parents:
            problems.append(f"{surface} file {file} is not in {folder}/")
        elif not name.isidentifier():
            problems.append(f"{surface} file {file} names no class")
        elif name in {item.name for item in items}:
            problems.append(f"two {surface}s are the class {name!r}")
        elif file in {item.file for item in items}:
            problems.append(f"two {surface}s are in {file}")
        else:
            text = path.read_text(encoding="utf-8")
            imports = _local_imports(path, text)
            if imports:
                problems.append(f"{surface} {name!r} imports other files of the package: {', '.join(imports)}")
            items.append(CodeItem(name=name, text=text, file=file))
    return tuple(items)


def _read_liteagent(package: Path) -> HarnessSurfaces:
    """A LiteAgent candidate's items: its indexed prompt sections (or the one implicit section), its skill folders,
    its selected tool files and rails, and its runtime modules."""
    drafts = frozenset((package / file).resolve() for file in _read_json(package / DRAFT_MANIFEST).get("files", []))
    problems: list[str] = []
    try:
        entries = liteagent_layout.section_entries(package)
        tools = liteagent_layout.selected_tool_files(package, drafts)
        rails = liteagent_layout.selected_rail_files(package)
        folders = liteagent_layout.skill_folders(package, drafts)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"the LiteAgent package cannot be read: {exc}") from exc
    sections: list[PromptSectionItem] = []
    for entry in entries:
        path = (package / entry["file"]).resolve()
        if entry["name"] in {item.name for item in sections}:
            problems.append(f"two prompt sections are named {entry['name']!r}")
        elif not path.is_file():
            problems.append(f"prompt section file {entry['file']} is missing")
        else:
            sections.append(
                PromptSectionItem(
                    name=entry["name"],
                    text=path.read_text(encoding="utf-8"),
                    file=path.relative_to(package).as_posix(),
                    priority=entry["priority"],
                )
            )
    rail_items: list[CodeItem] = []
    for name, path in rails:
        if path.is_file():
            rail_items.append(CodeItem(name=name, text=path.read_text(encoding="utf-8"), file=f"rails/{name}.py"))
        else:
            problems.append(f"agent.yaml selects rail {name!r}, but rails/{name}.py is missing")
    surfaces = HarnessSurfaces(
        prompt_sections=tuple(sections),
        skills=_read_skills(package, [SimpleNamespace(dir=str(folder)) for folder in folders], problems, drafts),
        tools=tuple(
            CodeItem(name=name, text=path.read_text(encoding="utf-8"), file=f"tools/{path.name}")
            for name, path in tools
        ),
        rails=tuple(rail_items),
        runtime=_read_runtime(package, drafts),
    )
    if problems:
        raise ValueError("the package cannot be read as harness items: " + "; ".join(problems))
    return surfaces


def _read_runtime(package: Path, drafts: set[Path] | frozenset[Path] = frozenset()) -> tuple[CodeItem, ...]:
    """The runtime modules: each ``.py`` file directly in ``runtime/``, named by its module, drafts left out.

    A package without the folder has none.  Files in folders below it, and files that are not Python, stay in the
    package as they are but are not items.
    """
    folder = package / FOLDERS[RUNTIME_SURFACE]
    if not folder.is_dir():
        return ()
    return tuple(
        CodeItem(name=path.stem, text=path.read_text(encoding="utf-8"), file=path.relative_to(package).as_posix())
        for path in sorted(folder.glob("*.py"))
        if path.is_file() and path.resolve() not in drafts
    )


def _local_imports(path: Path, text: str) -> list[str]:
    """What a tool or rail file imports from the package: the loader puts the file's folder and the one
    above on the import path, and gives the package's files modules of their own."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []  # The static checks report it.
    local = {entry.stem for folder in (path.parent, path.parent.parent) for entry in folder.iterdir()}
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            found.append("." * node.level + (node.module or ""))
            continue
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            continue
        found.extend(
            module for module in modules if module.split(".")[0] in local or module.startswith(_EXTENSION_MODULE)
        )
    return found
