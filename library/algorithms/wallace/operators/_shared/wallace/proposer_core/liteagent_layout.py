# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A harness laid out as a LiteAgent candidate: where its items live, how a change is written, what is checked.

A package with an ``agent.yaml`` and no ``manifest.json`` is a LiteAgent candidate (CO-RSI's built-in LiteAgent):
its loop reads ``agent.yaml``, the one system prompt file it names, every ``skills/<name>/SKILL.md``, the tool files
whose ``TOOLS`` names ``agent.yaml`` selects, and the rails it selects.  The items are the plugin layout's, in
LiteAgent's places:

- prompt section: ``prompts/sections/<name>.md``, listed with its priority in ``prompts/sections.yaml``.  The system
  prompt file LiteAgent reads is written from them (``render_system_prompt``).  A package without the index has one
  section, ``system``: the system prompt file itself.  It becomes an indexed section at the first section change,
  and until then the file is never rewritten, so a stock candidate runs as it was.
- skill: every ``skills/<name>/`` with a ``SKILL.md``.
- tool: a ``tools/<module>.py`` file with at least one ``TOOLS`` name that ``agent.yaml`` selects, named by module.
  The other tool files (LiteAgent's unselected ``web.py``, its host file tools in ``files.py``) are not items.
- rail: a ``rails/<module>.py`` that ``agent.yaml`` selects, named by module; it exports a ``Rail`` class.  LiteAgent's
  reserved rails (``skills.py``, ``subagents.py``) are not items.

Everything here works on files only; nothing imports or runs the candidate's code.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml

# ``helper`` imports the static checks, which import this module: what is needed from it is defined here or
# imported where it is used.
MANIFEST = "manifest.json"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import _split_frontmatter as split  # noqa: PLC0415

    return split(text)


AGENT_YAML = "agent.yaml"
SECTIONS_INDEX = "prompts/sections.yaml"
SECTIONS_FOLDER = "prompts/sections"
DEFAULT_SYSTEM_PROMPT = "prompts/system.md"
#: The implicit section of a package without ``SECTIONS_INDEX``, and its priority: first, as the agent's identity.
IMPLICIT_SECTION = "system"
IMPLICIT_PRIORITY = 10
#: LiteAgent's own rails, loaded by every candidate; not items.
RESERVED_RAILS = frozenset({"skills", "subagents"})
#: The only rail hooks LiteAgent's loop calls.
LITEAGENT_HOOKS = frozenset({"before_model_call", "after_model_call", "before_tool_call", "after_tool_call"})
#: Hooks an openjiuwen rail may define that LiteAgent never calls.
NEVER_CALLED_HOOKS = frozenset(
    {
        "before_invoke",
        "after_invoke",
        "before_task_iteration",
        "after_task_iteration",
        "after_react_iteration",
        "on_user_message",
        "before_steering_drain",
        "on_model_exception",
        "on_tool_exception",
    }
)
_NAME = re.compile(r"[A-Za-z0-9_-]+")
_TOOL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def is_liteagent(package: Path) -> bool:
    """Whether ``package`` is laid out as a LiteAgent candidate: an ``agent.yaml`` and no ``manifest.json``."""
    return (package / AGENT_YAML).is_file() and not (package / MANIFEST).is_file()


def layout(package: Path) -> str:
    """``"liteagent"`` for a LiteAgent candidate, ``"plugin"`` for a plugin package."""
    return "liteagent" if is_liteagent(package) else "plugin"


def read_agent(package: Path) -> dict[str, Any]:
    """``agent.yaml``; raise ``ValueError`` when it is not a mapping."""
    config = yaml.safe_load((package / AGENT_YAML).read_text(encoding="utf-8"))
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError(f"{AGENT_YAML} must be a mapping")
    return config


def write_agent(package: Path, config: dict[str, Any]) -> None:
    _write_text(package / AGENT_YAML, yaml.safe_dump(config, sort_keys=False, allow_unicode=True))


def selected(config: dict[str, Any], key: str) -> list[str]:
    value = config.get(key) or []
    return [str(name) for name in value] if isinstance(value, list) else []


def system_prompt_file(config: dict[str, Any]) -> str:
    prompts = config.get("prompts") or {}
    return str(prompts.get("system") or DEFAULT_SYSTEM_PROMPT) if isinstance(prompts, dict) else DEFAULT_SYSTEM_PROMPT


# -- prompt sections ------------------------------------------------------------------------------------


def section_entries(package: Path) -> list[dict[str, Any]]:
    """The sections in index order: ``{"name", "file", "priority"}``; the implicit one without an index."""
    if not (package / SECTIONS_INDEX).is_file():
        return [
            {"name": IMPLICIT_SECTION, "file": system_prompt_file(read_agent(package)), "priority": IMPLICIT_PRIORITY}
        ]
    index = _read_yaml(package / SECTIONS_INDEX)
    entries = index.get("sections") or []
    if not isinstance(entries, list):
        raise ValueError(f"{SECTIONS_INDEX} must hold a list under 'sections'")
    result = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
            raise ValueError(f"each entry of {SECTIONS_INDEX} needs a 'file'")
        result.append(
            {
                "name": Path(entry["file"]).stem,
                "file": entry["file"],
                "priority": int(entry.get("priority", 30)),
            }
        )
    return result


def render_system_prompt(texts_by_priority: Sequence[tuple[int, str]]) -> str:
    """The system prompt LiteAgent reads: the sections by priority (index order breaks ties), each right-stripped,
    with a blank line between them and a newline at the end."""
    ordered = [text for _, text in sorted(texts_by_priority, key=lambda item: item[0])]
    return "\n\n".join(text.rstrip() for text in ordered) + "\n"


def expected_system_prompt(package: Path) -> str | None:
    """What the system prompt file must hold, or None while the package has no section index."""
    if not (package / SECTIONS_INDEX).is_file():
        return None
    return render_system_prompt(
        [
            (entry["priority"], (package / entry["file"]).read_text(encoding="utf-8"))
            for entry in section_entries(package)
        ]
    )


def _index_sections(package: Path) -> list[dict[str, Any]]:
    """Make sure the package has a section index, moving the implicit section into ``SECTIONS_FOLDER``."""
    if (package / SECTIONS_INDEX).is_file():
        return section_entries(package)
    (implicit,) = section_entries(package)
    target = f"{SECTIONS_FOLDER}/{IMPLICIT_SECTION}.md"
    _write_text(package / target, (package / implicit["file"]).read_text(encoding="utf-8"))
    entries = [{"name": IMPLICIT_SECTION, "file": target, "priority": implicit["priority"]}]
    _write_index(package, entries)
    return entries


def _write_index(package: Path, entries: list[dict[str, Any]]) -> None:
    payload = {"sections": [{"file": entry["file"], "priority": entry["priority"]} for entry in entries]}
    _write_text(package / SECTIONS_INDEX, yaml.safe_dump(payload, sort_keys=False))


def write_system_prompt(package: Path) -> None:
    text = expected_system_prompt(package)
    if text is not None:
        _write_text(package / system_prompt_file(read_agent(package)), text)


# -- tools, rails and skills ------------------------------------------------------------------------------


def tool_names(text: str) -> list[str]:
    """The names a tool file's literal ``TOOLS`` list declares; [] when it declares none or cannot be read."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "TOOLS" for target in node.targets
        ):
            try:
                schemas = ast.literal_eval(node.value)
            except ValueError:
                return []
            return (
                [
                    schema["name"]
                    for schema in schemas
                    if isinstance(schema, dict) and isinstance(schema.get("name"), str)
                ]
                if isinstance(schemas, list)
                else []
            )
    return []


def selected_tool_files(package: Path, drafts: frozenset[Path] = frozenset()) -> list[tuple[str, Path]]:
    """``(module, file)`` of each tool file with a selected name, by module name."""
    names = set(selected(read_agent(package), "tools"))
    folder = package / "tools"
    if not names or not folder.is_dir():
        return []
    return [
        (path.stem, path)
        for path in sorted(folder.glob("*.py"))
        if path.resolve() not in drafts and names & set(tool_names(path.read_text(encoding="utf-8")))
    ]


def selected_rail_files(package: Path) -> list[tuple[str, Path]]:
    """``(module, file)`` of each selected rail but LiteAgent's reserved ones, in ``agent.yaml``'s order."""
    return [
        (name, package / "rails" / f"{name}.py")
        for name in selected(read_agent(package), "rails")
        if name not in RESERVED_RAILS
    ]


def skill_folders(package: Path, drafts: frozenset[Path] = frozenset()) -> list[Path]:
    """Every ``skills/<name>/`` with a ``SKILL.md`` that is not a draft: LiteAgent finds them all."""
    folder = package / "skills"
    if not folder.is_dir():
        return []
    return [path.parent for path in sorted(folder.glob("*/SKILL.md")) if path.resolve() not in drafts]


# -- writing a change ---------------------------------------------------------------------------------------


def apply_change(package: Path, surfaces: Any, change: Any, render_skill: Callable[..., str]) -> None:
    """Write one prompt section, skill, tool or rail change into a LiteAgent package, and ``agent.yaml`` and the
    section index with it.  ``surfaces`` is the package's ``HarnessSurfaces`` before the change."""
    if change.surface == "prompt_section":
        _apply_section(package, change)
    elif change.surface == "skill":
        _apply_skill(package, surfaces, change, render_skill)
    elif change.surface == "tool":
        _apply_tool(package, surfaces, change)
    elif change.surface == "rail":
        _apply_rail(package, surfaces, change)
    else:
        raise ValueError(f"surface {change.surface!r} has no place in a LiteAgent package")


def _apply_section(package: Path, change: Any) -> None:
    entries = _index_sections(package)
    by_name = {entry["name"]: entry for entry in entries}
    if change.operation == "add":
        target = f"{SECTIONS_FOLDER}/{change.name}.md"
        if (package / target).exists():
            raise ValueError(f"prompt section file {target} already exists")
        _write_text(package / target, change.text)
        entries.append(
            {"name": change.name, "file": target, "priority": 30 if change.priority is None else change.priority}
        )
    elif change.operation == "modify":
        _write_text(package / by_name[change.name]["file"], change.text)
    else:
        entry = by_name[change.name]
        (package / entry["file"]).unlink()
        entries.remove(entry)
    _write_index(package, entries)
    write_system_prompt(package)


def _apply_skill(package: Path, surfaces: Any, change: Any, render_skill: Callable[..., str]) -> None:
    directory = f"skills/{change.name}"
    if change.operation == "add":
        if (package / directory).exists():
            raise ValueError(f"skill directory {directory} already exists")
        if change.path:
            _write_text(package / directory / change.path, change.text)
        else:
            frontmatter, body = _split_frontmatter(change.text)
            description = " ".join(str(frontmatter.get("description") or "").split())
            _write_text(
                package / directory / "SKILL.md", render_skill({"name": change.name, "description": description}, body)
            )
        return
    item = surfaces.skill(change.name)
    root = package / item.directory
    if change.path:
        if change.operation == "modify":
            _write_text(root / change.path, change.text)
        else:
            (root / change.path).unlink()
        return
    if change.operation == "modify":
        frontmatter, _ = _split_frontmatter(item.files.get("SKILL.md", ""))
        _, body = _split_frontmatter(change.text)
        frontmatter = {**frontmatter, "name": frontmatter.get("name") or item.name, "description": item.description}
        _write_text(root / "SKILL.md", render_skill(frontmatter, body))
        return
    import shutil  # noqa: PLC0415

    shutil.rmtree(root)
    config = read_agent(package)
    if change.name in selected(config, "skills"):
        config["skills"] = [name for name in selected(config, "skills") if name != change.name]
        write_agent(package, config)


def _apply_tool(package: Path, surfaces: Any, change: Any) -> None:
    config = read_agent(package)
    chosen = selected(config, "tools")
    if change.operation == "add":
        target = package / "tools" / f"{change.name}.py"
        if target.exists():
            raise ValueError(f"tool file tools/{change.name}.py already exists")
        _write_text(target, change.text)
        chosen += [name for name in tool_names(change.text) if name not in chosen]
    else:
        item = surfaces.code_item("tool", change.name)
        old = tool_names(item.text)
        if change.operation == "modify":
            new = tool_names(change.text)
            _write_text(package / item.file, change.text)
            # Its names that are gone are unselected; names new to the file are selected.
            chosen = [name for name in chosen if name not in old or name in new]
            chosen += [name for name in new if name not in old and name not in chosen]
        else:
            (package / item.file).unlink()
            chosen = [name for name in chosen if name not in old]
    config["tools"] = chosen
    write_agent(package, config)


def _apply_rail(package: Path, surfaces: Any, change: Any) -> None:
    config = read_agent(package)
    chosen = selected(config, "rails")
    target = package / "rails" / f"{change.name}.py"
    if change.operation == "add":
        if target.exists():
            raise ValueError(f"rail file rails/{change.name}.py already exists")
        _write_text(target, change.text)
        chosen.append(change.name)
    elif change.operation == "modify":
        _write_text(package / surfaces.code_item("rail", change.name).file, change.text)
        return
    else:
        (package / surfaces.code_item("rail", change.name).file).unlink()
        chosen = [name for name in chosen if name != change.name]
    config["rails"] = chosen
    write_agent(package, config)


# -- checks -------------------------------------------------------------------------------------------------


def layout_errors(package: Path) -> list[str]:
    """What LiteAgent's loader would refuse, read from the files alone; ``agent_proposer.liteagent_check`` runs
    LiteAgent's own validator instead when it is set."""
    try:
        config = read_agent(package)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return [f"{AGENT_YAML} cannot be read: {exc}"]
    errors = []
    if set(config) - {"prompts", "tools", "skills", "rails", "sub_agents"}:
        errors.append(f"{AGENT_YAML} may hold only prompts, tools, skills, rails and sub_agents")
    for key in ("tools", "skills", "rails", "sub_agents"):
        names = config.get(key, [])
        if (
            not isinstance(names, list)
            or len(set(map(str, names))) != len(names)
            or any(not isinstance(name, str) or not _NAME.fullmatch(name) for name in names)
        ):
            errors.append(f"{AGENT_YAML} {key} must be distinct simple names")
    prompt = system_prompt_file(config)
    if not prompt.startswith("prompts/") or not (package / prompt).is_file():
        errors.append(f"the system prompt {prompt} must be a file under prompts/")
    declared: dict[str, str] = {}
    for path in sorted((package / "tools").glob("*.py")) if (package / "tools").is_dir() else []:
        names = tool_names(path.read_text(encoding="utf-8"))
        if not names or any(not _TOOL_NAME.fullmatch(name) for name in names):
            errors.append(f"tools/{path.name} must declare a non-empty literal TOOLS list of named tools")
        for name in names:
            if name in declared:
                errors.append(f"tool {name!r} is declared by tools/{declared[name]} and tools/{path.name}")
            declared[name] = path.name
            if name in selected(config, "tools") and not _defines_async(path, name):
                errors.append(f"tools/{path.name} needs 'async def {name}(args, invocation)' for its tool {name!r}")
    for name in selected(config, "tools"):
        if name not in declared:
            errors.append(f"{AGENT_YAML} selects tool {name!r}, which no tools/*.py declares")
    for name in selected(config, "rails"):
        path = package / "rails" / f"{name}.py"
        if not path.is_file():
            errors.append(f"{AGENT_YAML} selects rail {name!r}, but rails/{name}.py is missing")
        elif name not in RESERVED_RAILS and not _defines_class(path, "Rail"):
            errors.append(f"rails/{name}.py must define a class Rail, a subclass of AgentRail")
    for name in selected(config, "skills"):
        if not (package / "skills" / name / "SKILL.md").is_file():
            errors.append(f"{AGENT_YAML} selects skill {name!r}, but skills/{name}/SKILL.md is missing")
    for folder in skill_folders(package):
        frontmatter, _ = _split_frontmatter((folder / "SKILL.md").read_text(encoding="utf-8"))
        if frontmatter.get("name") != folder.name or not str(frontmatter.get("description") or "").strip():
            errors.append(f"skills/{folder.name}/SKILL.md needs name {folder.name!r} and a description")
    expected = expected_system_prompt(package)
    if (
        expected is not None
        and (package / prompt).is_file()
        and (package / prompt).read_text(encoding="utf-8") != expected
    ):
        errors.append(f"{prompt} must be the prompt sections in {SECTIONS_INDEX}, joined by priority")
    return errors


def never_called_hooks(text: str) -> list[str]:
    """The hooks a rail file's ``Rail`` defines that LiteAgent never calls."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    return sorted(
        {
            node.name
            for cls in tree.body
            if isinstance(cls, ast.ClassDef) and cls.name == "Rail"
            for node in cls.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in NEVER_CALLED_HOOKS
        }
    )


def _defines_async(path: Path, name: str) -> bool:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return True  # The compile check reports it.
    return any(isinstance(node, ast.AsyncFunctionDef) and node.name == name for node in tree.body)


def _defines_class(path: Path, name: str) -> bool:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return True
    return any(isinstance(node, ast.ClassDef) and node.name == name for node in tree.body)
