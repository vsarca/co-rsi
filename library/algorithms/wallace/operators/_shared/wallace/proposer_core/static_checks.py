# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The static checks a candidate package must pass on top of its items' rules (``surfaces``).

``package_checks`` runs them, ``rail_contract_check`` adds the host-contract check of one rail.
Both return only the checks that fail.  Tool and rail files are scanned for unsafe code, and each
skill for unsafe files and scripts; only a package that passes every scan is resolved, since
resolving imports and runs its code.
"""

from __future__ import annotations

import ast
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from openjiuwen.harness.resources import load_plugin_package, resolve_plugin_parts
from openjiuwen.harness.schema.build_context import BuildContext

from library.algorithms.wallace.operators._shared.wallace.proposer_core import liteagent_layout

#: What a tool or rail file may not import (the first part of the module name) or call.
_UNSAFE_IMPORTS = {"httpx", "os", "pathlib", "requests", "shutil", "socket", "subprocess", "sys", "urllib"}
_UNSAFE_CALLS = {"__import__", "compile", "eval", "exec", "input", "open"}
#: What a skill may not hold: executable file types, and what its Python scripts may not import or call.
_SKILL_FORBIDDEN_SUFFIXES = {".bat", ".cmd", ".dll", ".dylib", ".exe", ".ps1", ".sh", ".so"}
_SKILL_UNSAFE_IMPORTS = {"httpx", "requests", "socket", "subprocess", "urllib"}
_SKILL_UNSAFE_CALLS = {
    "__import__",
    "compile",
    "eval",
    "exec",
    "input",
    "os.popen",
    "os.spawn",
    "os.system",
    "shutil.move",
    "shutil.rmtree",
    "subprocess.call",
    "subprocess.check_call",
    "subprocess.check_output",
    "subprocess.Popen",
    "subprocess.run",
}
#: The most files and bytes one skill may hold.
_SKILL_MAX_FILES = 200
_SKILL_MAX_BYTES = 10 * 1024 * 1024
#: The ``ctx.extra`` keys a rail may read only if it writes them itself: the host never fills them.
_UNFILLED_EXTRA_KEYS = {"remaining_iterations", "answer_text", "task"}


@dataclass(frozen=True, slots=True)
class VerificationCheck:
    """One static check of a candidate: its name (``kind:role[:what]``), ``"passed"`` or ``"failed"``, and why it
    failed."""

    name: str = ""
    status: str = ""
    error: str = ""


def package_checks(
    role: str, package: Path, *, unsafe_code: bool = False, liteagent_check: str = ""
) -> list[VerificationCheck]:
    """The checks ``package`` fails: every Python file compiles and every YAML and JSON file parses; the plugin
    loader reads the package; its tools and rails make no unsafe import or call, and its skills pass the skill
    scan (``_unsafe_skill``); and, when they all pass, the package resolves into tools with a name and an object
    JSON Schema as input.

    ``unsafe_code`` (``agent_proposer.unsafe_code``) drops the unsafe-code parts of the scans: the import and
    call deny-lists of tools, rails and skill scripts, and the forbidden executable file types of skills.  A
    skill's structure is still checked.  Runtime modules are compiled like every Python file, never scanned.

    A LiteAgent package (``liteagent_layout``) gets its own checks instead of the plugin loader's
    (``_liteagent_checks``); ``liteagent_check`` names LiteAgent's validator."""
    # Resolved: the loader gives resolved paths, and a temporary folder may be named in short form on Windows.
    package = package.resolve()
    if liteagent_layout.is_liteagent(package):
        failed, scanned = _liteagent_checks(role, package, unsafe_code=unsafe_code, liteagent_check=liteagent_check)
        return [*failed, *_parse_checks(role, package, scanned)]
    failed, scanned = _plugin_checks(role, package, unsafe_code=unsafe_code)
    return [*failed, *_parse_checks(role, package, scanned)]


def rail_contract_check(role: str, package: Path, rail_file: str) -> list[VerificationCheck]:
    """Whether the rail in ``rail_file`` (package-relative) uses host features that do not exist: ``ctx.extra`` keys
    the host never fills, ``_next_model_tool_choice``, or a forced finish in ``after_model_call`` that does not look
    at the tool calls first or that returns the raw model response.  The code is read, never run."""
    try:
        tree = ast.parse((package / rail_file).read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return []  # The rail's scan reports it, and a rail that cannot be read cannot run.
    except OSError as exc:
        return [_failed(f"rail_runtime_contract:{role}:{rail_file}", exc)]
    reads, writes = _extra_keys(tree)
    errors = []
    if (reads - writes) & _UNFILLED_EXTRA_KEYS:
        errors.append(
            f"Host does not populate ctx.extra keys {sorted((reads - writes) & _UNFILLED_EXTRA_KEYS)}; "
            "derive rail-owned state from hooks"
        )
    if "_next_model_tool_choice" in reads | writes:
        errors.append("Host does not consume _next_model_tool_choice; use supported callback control APIs")
    for hook in ast.walk(tree):
        if isinstance(hook, (ast.FunctionDef, ast.AsyncFunctionDef)) and hook.name == "after_model_call":
            errors.extend(_force_finish_errors(hook))
    return [_failed(f"rail_runtime_contract:{role}:{rail_file}", "; ".join(errors))] if errors else []


def _failed(name: str, error: Any) -> VerificationCheck:
    return VerificationCheck(name=name, status="failed", error=str(error))


def _plugin_checks(role: str, package: Path, *, unsafe_code: bool = False) -> tuple[list[VerificationCheck], set[Path]]:
    """The loader's checks, each run only when those before it pass, and the Python files the scans parsed: they
    report those files' syntax errors, so ``_parse_checks`` leaves them out."""
    try:
        plugin = load_plugin_package(package / "manifest.json")
    except Exception as exc:  # noqa: BLE001 - the loader runs on a candidate's files: any failure fails the check
        return [_failed(f"harness_load:{role}", exc)], set()
    scanned = {Path(spec.params["file_path"]) for spec in (*plugin.tools, *plugin.rails)}
    # The skill scan parses each ``.py`` file of a skill that is not a symlink (``_unsafe_skill``).
    scanned.update(
        path
        for spec in plugin.skills
        for path in Path(spec.dir).rglob("*")
        if path.suffix == ".py" and not path.is_symlink()
    )
    unsafe = [
        _failed(f"{kind}_safety:{role}:{spec.params['file_path']}", "; ".join(errors))
        for kind, specs in (("tool", plugin.tools), ("rail", plugin.rails))
        for spec in specs
        if (errors := _unsafe_code(Path(spec.params["file_path"]), package, unsafe_code=unsafe_code))
    ]
    unsafe.extend(
        _failed(f"skill_safety:{role}:{Path(spec.dir).name}", "; ".join(errors))
        for spec in plugin.skills
        if (errors := _unsafe_skill(Path(spec.dir), _package_path(Path(spec.dir), package), unsafe_code=unsafe_code))
    )
    if unsafe:
        return unsafe, scanned
    try:
        tools = resolve_plugin_parts(plugin, BuildContext(language="en")).tools
        if any(not tool.card.id or not tool.card.name for tool in tools):
            raise ValueError("a tool has no ToolCard id or name")
        # In the try too: a schema given as a class runs the candidate's code.
        failed = [
            _failed(f"tool_schema:{role}:{tool.card.name}", error)
            for tool in tools
            if (error := _input_schema_error(tool.card.input_params))
        ]
    # Resolving imports and runs the candidate's code: any failure fails the check.  ``exit()`` or a raised
    # SystemExit or KeyboardInterrupt in that code would otherwise end the whole run, past every
    # ``except Exception`` above it.
    except (Exception, SystemExit, KeyboardInterrupt) as exc:  # noqa: BLE001
        return [_failed(f"harness_resolve:{role}", f"{type(exc).__name__}: {exc}")], scanned
    return failed, scanned


def _liteagent_checks(
    role: str, package: Path, *, unsafe_code: bool = False, liteagent_check: str = ""
) -> tuple[list[VerificationCheck], set[Path]]:
    """A LiteAgent package's checks: the safety scans of its selected tools and rails and of its skills; its rails
    define no hook LiteAgent never calls; its system prompt file is its sections; and LiteAgent's validator
    (``liteagent_check``, else ``liteagent_layout.layout_errors``) accepts it."""
    failed: list[VerificationCheck] = []
    scanned: set[Path] = set()
    try:
        code = [
            *(("tool", path) for _, path in liteagent_layout.selected_tool_files(package)),
            *(("rail", path) for _, path in liteagent_layout.selected_rail_files(package) if path.is_file()),
        ]
        folders = liteagent_layout.skill_folders(package)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return [_failed(f"liteagent_layout:{role}", exc)], scanned
    for kind, path in code:
        scanned.add(path)
        if errors := _unsafe_code(path, package, unsafe_code=unsafe_code):
            failed.append(_failed(f"{kind}_safety:{role}:{path}", "; ".join(errors)))
        if kind == "rail" and (hooks := liteagent_layout.never_called_hooks(path.read_text(encoding="utf-8"))):
            failed.append(
                _failed(
                    f"rail_hooks:{role}:{path}",
                    f"LiteAgent never calls {', '.join(hooks)}; a rail hooks only before_model_call, after_model_call, "
                    "before_tool_call and after_tool_call",
                )
            )
    for folder in folders:
        scanned.update(path for path in folder.rglob("*.py") if not path.is_symlink())
        if errors := _unsafe_skill(folder, _package_path(folder, package), unsafe_code=unsafe_code):
            failed.append(_failed(f"skill_safety:{role}:{folder.name}", "; ".join(errors)))
    if liteagent_check:
        module, _, name = liteagent_check.partition(":")
        try:
            check = getattr(importlib.import_module(module), name)
            check(package)
        # LiteAgent's validator reads the candidate's files; any failure fails the check, and an ``exit()`` in
        # code it loads must not end the run.
        except (Exception, SystemExit, KeyboardInterrupt) as exc:  # noqa: BLE001
            failed.append(_failed(f"liteagent_load:{role}", f"{type(exc).__name__}: {exc}"))
        expected = liteagent_layout.expected_system_prompt(package)
        prompt = package / liteagent_layout.system_prompt_file(liteagent_layout.read_agent(package))
        if expected is not None and (not prompt.is_file() or prompt.read_text(encoding="utf-8") != expected):
            failed.append(
                _failed(f"liteagent_layout:{role}", f"{prompt.name} must be the prompt sections, joined by priority")
            )
    else:
        failed.extend(_failed(f"liteagent_layout:{role}", error) for error in liteagent_layout.layout_errors(package))
    return failed, scanned


def _parse_checks(role: str, package: Path, scanned: set[Path]) -> list[VerificationCheck]:
    """Every Python file of the package compiles, every YAML and JSON file parses; but for the files checked
    elsewhere: ``scanned`` (the scans report their syntax errors) and ``manifest.json`` (the loader parses it)."""
    checks = (
        ("*.py", "python_compile", lambda text, path: compile(text, str(path), "exec")),
        ("*.yaml", "yaml_parse", lambda text, _: yaml.safe_load(text)),
        ("*.yml", "yaml_parse", lambda text, _: yaml.safe_load(text)),
        ("*.json", "json_parse", lambda text, _: json.loads(text)),
    )
    failed = []
    for pattern, kind, parse in checks:
        for path in package.rglob(pattern):
            if path in scanned or path == package / "manifest.json":
                continue
            try:
                parse(path.read_text(encoding="utf-8"), path)
            except Exception as exc:  # noqa: BLE001 - compile and the parsers raise many types; each is a failure
                failed.append(_failed(f"{kind}:{role}/{path.relative_to(package).as_posix()}", exc))
    return failed


def _unsafe_code(path: Path, package: Path, *, unsafe_code: bool = False) -> list[str]:
    """The unsafe imports and calls of one tool or rail file; a call is unsafe by its bare name or through
    ``builtins`` (``re.compile`` is fine).  With ``unsafe_code`` none are, and only a file outside the package
    or one that does not parse is reported."""
    if package not in path.parents:
        return [f"{path} is outside the package"]
    file = path.relative_to(package).as_posix()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=file)
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        return [f"python parse failed in {file}: {exc}"]
    if unsafe_code:
        return []
    errors = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            modules = []
        errors.extend(
            f"dangerous import '{module}' in {file}" for module in modules if module.split(".", 1)[0] in _UNSAFE_IMPORTS
        )
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                name = func.attr if func.value.id in {"builtins", "__builtins__"} else ""
            else:
                name = func.id if isinstance(func, ast.Name) else ""
            if name in _UNSAFE_CALLS:
                errors.append(f"dangerous call '{name}' in {file}")
    return errors


def _package_path(path: Path, package: Path) -> str:
    """``path`` relative to the package, as the repair message names files; an outside path as it is."""
    return path.relative_to(package).as_posix() if package in path.parents else str(path)


def _unsafe_skill(skill_dir: Path, shown: str, *, unsafe_code: bool = False) -> list[str]:
    """What makes a skill unsafe: no ``SKILL.md``; a path that is hidden, a symlink or outside the folder; an
    executable file type; a Python script with an unsafe import or call (``_SKILL_UNSAFE_*``); or more than
    ``_SKILL_MAX_FILES`` files or ``_SKILL_MAX_BYTES`` bytes.

    A path is judged inside the skill's folder and named with ``shown``, the folder's package path, in front.
    With ``unsafe_code``, executable file types are allowed and a script is only parsed.
    """
    if not skill_dir.is_dir():
        return [f"skill directory not found: {skill_dir}"]
    root = skill_dir.resolve()
    errors = [] if (skill_dir / "SKILL.md").is_file() else ["missing SKILL.md"]
    files = 0
    total_bytes = 0
    for path in sorted(skill_dir.rglob("*")):
        inner = path.relative_to(skill_dir).as_posix()
        rel = f"{shown}/{inner}"
        if root not in path.resolve().parents:
            errors.append(f"path escapes skill directory: {rel}")
            continue
        if any(part.startswith(".") for part in Path(inner).parts):
            errors.append(f"hidden path not allowed: {rel}")
        if path.is_symlink():
            errors.append(f"symlink not allowed: {rel}")
            continue
        if path.is_dir():
            continue
        files += 1
        try:
            total_bytes += path.stat().st_size
        except OSError as exc:
            errors.append(f"cannot stat {rel}: {exc}")
        if path.suffix.lower() in _SKILL_FORBIDDEN_SUFFIXES and not unsafe_code:
            errors.append(f"forbidden executable file type: {rel}")
        if path.suffix == ".py":
            errors.extend(_unsafe_skill_script(path, rel, unsafe_code=unsafe_code))
    if files > _SKILL_MAX_FILES:
        errors.append(f"file count {files} exceeds limit {_SKILL_MAX_FILES}")
    if total_bytes > _SKILL_MAX_BYTES:
        errors.append(f"total size {total_bytes} exceeds limit {_SKILL_MAX_BYTES}")
    return errors


def _unsafe_skill_script(path: Path, rel: str, *, unsafe_code: bool = False) -> list[str]:
    """The unsafe imports and calls of one skill script; a call is named with its owner (``os.system``).  With
    ``unsafe_code``, only a script that does not parse is reported."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        return [f"python parse failed in {rel}: {exc}"]
    if unsafe_code:
        return []
    errors = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [alias.name.split(".", 1)[0] for alias in node.names]
            errors.extend(f"dangerous import '{root}' in {rel}" for root in roots if root in _SKILL_UNSAFE_IMPORTS)
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".", 1)[0] in _SKILL_UNSAFE_IMPORTS:
            errors.append(f"dangerous import '{node.module}' in {rel}")
        elif isinstance(node, ast.Call) and _qualified_name(node.func) in _SKILL_UNSAFE_CALLS:
            errors.append(f"dangerous call '{_qualified_name(node.func)}' in {rel}")
    return errors


def _qualified_name(node: ast.AST) -> str:
    """A called name with its owners: ``os.system``, ``subprocess.run``; "" for anything else."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        owner = _qualified_name(node.value)
        return f"{owner}.{node.attr}" if owner else node.attr
    return ""


def _input_schema_error(schema: Any) -> str:
    """Why a tool's ``input_params`` is not a JSON Schema of an object that a model API accepts, or ""."""
    if isinstance(schema, type) and hasattr(schema, "model_json_schema"):
        schema = schema.model_json_schema()
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return "tool input_params must be a JSON Schema with top-level type: object"
    properties = schema.get("properties") or {}
    required = schema.get("required") or []
    if not isinstance(properties, dict):
        return "tool input_params.properties must be a mapping"
    if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
        return "tool input_params.required must be a list of strings"
    missing = [item for item in required if item not in properties]
    return f"tool input_params.required references unknown properties: {missing}" if missing else ""


def _extra_keys(tree: ast.AST) -> tuple[set[str], set[str]]:
    """The literal ``<x>.extra`` keys the code reads and writes: by subscript, or by ``get`` and ``pop`` (reads) and
    ``setdefault`` (a write)."""
    reads: set[str] = set()
    writes: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            owner, key, keys = node.value, node.slice, writes if isinstance(node.ctx, ast.Store) else reads
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
            if node.func.attr not in {"get", "pop", "setdefault"}:
                continue
            owner, key, keys = node.func.value, node.args[0], writes if node.func.attr == "setdefault" else reads
        else:
            continue
        if isinstance(owner, ast.Attribute) and owner.attr == "extra":
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                keys.add(key.value)
    return reads, writes


def _force_finish_errors(hook: ast.AST) -> list[str]:
    """What is wrong with the ``request_force_finish`` calls of an ``after_model_call`` hook."""
    calls = [
        node
        for node in ast.walk(hook)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "request_force_finish"
    ]
    if not calls:
        return []
    errors = []
    if not any(isinstance(node, ast.Attribute) and node.attr == "tool_calls" for node in ast.walk(hook)):
        errors.append("after_model_call must not force-finish before checking response.tool_calls")
    for call in calls:
        argument = call.args[0] if call.args else None
        response = isinstance(argument, ast.Attribute) and argument.attr == "response"
        if response and isinstance(argument.value, ast.Attribute) and argument.value.attr == "inputs":
            errors.append(
                "request_force_finish cannot return the raw model response; "
                "return a serializable result containing response.content"
            )
    return errors
