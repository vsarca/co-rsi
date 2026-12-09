# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Helpers of the proposer that are not steps of a draw.

Files, text, packages and ``SKILL.md``, and frozen run counts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit, TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core.static_checks import (
    VerificationCheck,
    package_checks,
    rail_contract_check,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts import improver_prompt as prompts

### --- Files

MANIFEST = "manifest.json"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else f"{text}\n", encoding="utf-8", newline="\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` to ``path`` at once: a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    os.replace(temporary, path)


def _read_yaml(path: str | Path) -> dict[str, Any]:
    """A YAML file's mapping; a missing file, or one that holds no mapping, gives ``{}``."""
    target = Path(path).expanduser()
    if not target.is_file():
        return {}
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


### --- Text


def _one_line(value: Any) -> str:
    return " ".join(str(value or "").split())


def _clip(text: str, limit: int) -> str:
    """Cut ``text`` to at most ``limit`` characters, keeping its start and its end.

    Two thirds of the room left after the cut marker go to the start.
    """
    if len(text) <= limit:
        return text
    # Size the marker for the largest number it could show, so the result
    # never runs over ``limit``.
    room = limit - len(_cut_marker(len(text)))
    if room <= 0:
        return text[:limit]
    head = room * 2 // 3
    tail = room - head
    return text[:head] + _cut_marker(len(text) - head - tail) + (text[-tail:] if tail else "")


def _cut_marker(omitted: int) -> str:
    return prompts.CUT_MARKER.format(omitted=omitted)


def _error_message(exc: BaseException) -> str:
    """``exc``'s message for a record or a log, with API keys and bearer tokens blanked, cut to 2,000 characters."""
    message = str(exc).strip()
    message = re.sub(r"(?i)\bsk-[A-Za-z0-9._-]{8,}", "[redacted]", message)
    message = re.sub(r"(?i)(api[_-]?key\s*[=:]\s*)\S+", r"\1[redacted]", message)
    message = re.sub(r"(?i)(authorization\s*:\s*bearer\s+)\S+", r"\1[redacted]", message)
    return message[:2_000]


#: Braces in a fence of any kind, and the text from the first ``{`` to the last ``}``.
_FENCED_BRACES = re.compile(r"```(?:json|yaml|yml)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)
_BRACES = re.compile(r"\{[\s\S]*\}")


def parse_reply_mapping(text: str) -> dict[str, Any]:
    """The mapping a model's reply holds, read in this order: a reply that opens with a JSON fence, as JSON (first,
    since quoted evidence inside can hold fences of its own); a YAML, then a JSON fence, as YAML; braces, fenced or
    bare, as JSON; else the whole reply as YAML.

    Raises ``ValueError`` (``json.JSONDecodeError`` among them) or ``yaml.YAMLError`` when it holds no mapping.
    """
    stripped = text.strip()
    json_fence = re.match(r"```json\s+", stripped, re.IGNORECASE)
    if json_fence:
        payload = stripped[json_fence.end() :]
        parsed, end = json.JSONDecoder().raw_decode(payload)
        if payload[end:].strip() != "```" or not isinstance(parsed, dict):
            raise ValueError("agent response must contain one JSON mapping")
        return parsed
    fence = re.search(r"```(?:yaml|yml)\s*([\s\S]*?)\s*```", stripped, re.IGNORECASE) or re.search(
        r"```json\s*([\s\S]*?)\s*```", stripped, re.IGNORECASE
    )
    if fence:
        parsed = yaml.safe_load(fence.group(1)) or {}
    elif _BRACES.search(stripped):
        fenced = _FENCED_BRACES.search(stripped)
        parsed = json.loads(fenced.group(1) if fenced else _BRACES.search(stripped).group(0))
    else:
        parsed = yaml.safe_load(stripped) or {}
    if not isinstance(parsed, dict):
        raise ValueError("agent response must be a YAML/JSON mapping")
    return parsed


### --- Packages


def _package_files(root: Path) -> list[Path]:
    return sorted(
        path for path in root.rglob("*") if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )


def package_sha256(package: Path) -> str:
    """One hash over every file of a package: relative paths and bytes.

    Build caches are left out, so a validation run that compiles Python files
    does not change the hash.
    """
    package = package.resolve()
    digest = hashlib.sha256()
    for path in _package_files(package):
        digest.update(path.relative_to(package).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _prepare_package(harness_refs_path: str, destination: Path) -> tuple[str, Path]:
    """Copy the one-role package ``harness_refs_path`` names into ``destination``.

    Returns ``(role, package)``, the copy at ``destination/<source dir name>``.
    ``destination`` is replaced; the source is never modified.
    """
    role, source_dir = read_refs(harness_refs_path)
    if not source_dir.is_dir():
        raise ValueError(f"the derived-from node's package is not a directory: {source_dir}")
    if destination.exists():
        shutil.rmtree(destination)
    # Keep the source's directory name: a legacy package without an id takes
    # its plugin id from it.
    package = destination / source_dir.name
    shutil.copytree(source_dir, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # A change rewrites the manifest as ``_write_json`` writes it.  The copy starts that way, so a candidate
    # whose changes leave every item as it was is the same package as B.
    manifest = package / MANIFEST
    if manifest.is_file():
        _write_json(manifest, json.loads(manifest.read_text(encoding="utf-8")))
    return role, package


def candidate_static_checks(
    role: str, package: Path, rail_files: Sequence[str] = (), *, unsafe_code: bool = False, liteagent_check: str = ""
) -> list[VerificationCheck]:
    """The static checks a candidate package fails: ``static_checks.package_checks``, whether its items can be
    read, and whether each skill's ``SKILL.md`` can be used.

    ``rail_files`` are the package-relative rails the candidate added or changed; each also gets the rail
    runtime-contract check.  ``unsafe_code`` is ``agent_proposer.unsafe_code`` (``static_checks.package_checks``).
    """
    # Imported here: ``surfaces`` imports this module.
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (  # noqa: PLC0415
        read_harness_surfaces,
    )

    checks = package_checks(role, package, unsafe_code=unsafe_code, liteagent_check=liteagent_check)
    if any(check.name.startswith("harness_load:") for check in checks):
        return checks  # The items are read with the same loader: they would fail with the same error.
    for file in rail_files:
        checks.extend(rail_contract_check(role, package, file))
    try:
        surfaces = read_harness_surfaces(package)
    except ValueError as exc:
        return [*checks, VerificationCheck(name=f"harness_items:{role}", status="failed", error=str(exc))]
    for skill in surfaces.skills:
        error = _skill_md_error(skill.name, skill.files.get("SKILL.md", ""))
        if error:
            name = f"skill_md:{role}/{skill.directory}/SKILL.md"
            checks.append(VerificationCheck(name=name, status="failed", error=error))
    return checks


def _static_check_failures(
    role: str, package: Path, rail_files: Sequence[str] = (), *, unsafe_code: bool = False, liteagent_check: str = ""
) -> list[str]:
    return [
        f"{check.name}: {check.error}"
        for check in candidate_static_checks(
            role, package, rail_files, unsafe_code=unsafe_code, liteagent_check=liteagent_check
        )
    ]


def read_refs(harness_refs_path: str | Path) -> tuple[str, Path]:
    """The one role and package a harness refs file names, as ``_write_refs`` and ``run_wallace`` write it:
    ``{harness_refs: {<role>: <package>}}``.  A relative package path is relative to the file.
    """
    path = Path(harness_refs_path).expanduser().resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    refs = data.get("harness_refs") if isinstance(data, dict) else None
    if not isinstance(refs, dict) or len(refs) != 1:
        raise ValueError(f"harness refs {path} must name exactly one harness under harness_refs")
    ((role, package),) = refs.items()
    return str(role), (path.parent / Path(str(package)).expanduser()).resolve()


def _write_refs(path: Path, *, role: str, package: Path, source_refs: str) -> str:
    _write_yaml(
        path,
        {
            "version": 1,
            "harness_refs": {role: str(package.resolve())},
            "source_harness_refs_path": source_refs,
        },
    )
    return str(path)


### --- SKILL.md


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """``SKILL.md`` text as (frontmatter mapping, body); no frontmatter gives ``{}``."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text.strip()
    end = next((index for index, line in enumerate(lines[1:], start=1) if line.strip() == "---"), -1)
    if end < 0:
        return {}, text.strip()
    try:
        loaded = yaml.safe_load("\n".join(lines[1:end])) or {}
    except yaml.YAMLError:
        loaded = {}
    return (loaded if isinstance(loaded, dict) else {}), "\n".join(lines[end + 1 :]).strip()


def _skill_md_error(name: str, text: str) -> str:
    """Why a skill's ``SKILL.md`` cannot be used, or "": it needs a frontmatter with the skill's folder name
    as ``name`` and a one-line ``description``, then instructions.
    """
    frontmatter, body = _split_frontmatter(text)
    if not frontmatter:
        return "SKILL.md must start with a YAML frontmatter between two '---' lines"
    if str(frontmatter.get("name") or "").strip() != name:
        return f"the frontmatter name must be the skill's name, {name!r}"
    if not _one_line(frontmatter.get("description")):
        return "the frontmatter needs a one-line description: when to open the skill"
    if not body:
        return "SKILL.md needs instructions after its frontmatter"
    return ""


def _render_skill(frontmatter: dict[str, Any], body: str) -> str:
    header = yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()
    return f"---\n{header}\n---\n\n{body.strip()}\n"


### --- Frozen run counts


def _counted(commit: Commit) -> dict[str, TaskEpisodes]:
    """A commit's frozen run counts, by task: the counts its pass set was built from."""
    return {item.task_id: item for item in commit.results}


def _frozen_results(assignment: Draw) -> dict[str, TaskEpisodes]:
    """B's frozen run counts; an assignment built outside the tree has none."""
    if assignment.lineage is None:
        return {}
    return _counted(assignment.lineage.expected_parent)
