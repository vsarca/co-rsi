# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""One change to B's harness, as the agent proposer's edit tools build it, and the rules for its item name.

Touches no files; ``apply_changes`` writes the changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class ChangeRules(Protocol):
    """The settings a change is checked against; ``AgentProposerConfig`` has them."""

    surfaces: tuple[str, ...]
    max_item_chars: int


@dataclass(frozen=True, slots=True)
class HarnessChange:
    """One change, already checked against B's surfaces."""

    surface: str
    operation: str
    name: str
    text: str = ""
    #: A skill's file, by its path in the skill's folder, when the change is to that file alone;
    #: ``text`` is then the file's whole text.
    path: str = ""
    #: A new prompt section's priority; ``None`` gives it the default.
    priority: int | None = None


def _canonical_name(value: str) -> str:
    """``value`` as a canonical item name: its last path part, lowercase letters and digits, each run of
    ``_``, ``-``, space or ``.`` as one ``_``; one with none of those is ``member_skill``."""
    text = str(value or "").replace("\\", "/").strip().split("/")[-1]
    chars: list[str] = []
    for char in text:
        if char.isalnum():
            chars.append(char.lower())
        elif char in {"_", "-", " ", "."} and (not chars or chars[-1] != "_"):
            chars.append("_")
    return "".join(chars).strip("_") or "member_skill"


def _change_name(raw: Any, *, operation: str, existing: tuple[str, ...], number: int, is_class: bool = False) -> str:
    """A safe item name: new and canonical for ``add``, B's own name otherwise.

    A tool's or rail's name is its class and keeps its case; it must still differ from every existing
    name in more than case, since its file is named by it.
    """
    text = str(raw or "").strip()
    if not text:
        raise ValueError(f"change {number} has no name")
    if "/" in text or "\\" in text or ".." in text:
        raise ValueError(f"change {number}: name {text!r} must be a plain name, not a path")
    if not any(char.isalnum() for char in text):
        raise ValueError(f"change {number}: name {text!r} needs at least one letter or digit")
    canonical = _canonical_name(text)
    if operation == "add":
        if text in existing or canonical in {_canonical_name(name) for name in existing}:
            raise ValueError(f"change {number}: {text!r} already exists; use modify")
        return text if is_class else canonical
    for name in existing:
        if name == text:
            return name
    for name in existing:
        if _canonical_name(name) == canonical:
            return name
    raise ValueError(f"change {number}: {operation} names {text!r}, which the parent does not have")
