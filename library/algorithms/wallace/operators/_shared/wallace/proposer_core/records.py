# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A candidate's folder: its file names, its ``record.json``, and the harnesses seen so far.

A proposer writes one folder per draw: the prepared package under ``harness/``,
the lineage root's package under ``lineage_root_harness/`` (when B is not the root),
``harness_refs.yaml`` (only for a usable candidate), and under ``proposer/`` the record
and each call's prompt and reply, and the diff the explanation call explains.  A resumed draw
whose record says success, with its ``harness_refs.yaml`` still on disk, gets that candidate
back, with its hypothesis and explanation, without a model call; any other resumed draw starts
again.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from library.algorithms.wallace.operators._shared.wallace.ingredient.proposal import Proposal
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import _error_message, _read_json

_PACKAGE_DIR = "harness"
_REFS_FILE = "harness_refs.yaml"
_RECORD_DIR = "proposer"
_RECORD_FILE = "record.json"
_PROMPT_FILE = "prompt.json"
_REPLY_FILE = "reply.txt"
_RECORD_VERSION = 2


### --- Harnesses seen so far


class _SeenHarnesses:
    """Content hashes of every derived-from node this proposer was given, and of its candidates that passed the static
    checks.

    A candidate that repeats one is rejected before it runs (``no_change`` when it
    repeats its own derived-from node, else ``duplicate``).  Rebuilt from the candidates'
    records the first time a candidates root is used, so it holds across a restart.
    """

    def __init__(self) -> None:
        # content hash -> the node or candidate id that has it
        self._owners: dict[str, str] = {}
        self._loaded: set[Path] = set()
        self._lock = asyncio.Lock()

    async def note(self, candidates_root: Path, content_sha256: str, owner: str) -> None:
        async with self._lock:
            await self._load(candidates_root)
            self._owners.setdefault(content_sha256, owner)

    async def claim(self, candidates_root: Path, content_sha256: str, owner: str) -> str:
        """Register ``owner`` for this content; return the earlier owner, or ``""``."""
        async with self._lock:
            await self._load(candidates_root)
            earlier = self._owners.get(content_sha256, "")
            if earlier and earlier != owner:
                return earlier
            self._owners[content_sha256] = owner
            return ""

    async def _load(self, candidates_root: Path) -> None:
        if candidates_root in self._loaded:
            return
        self._loaded.add(candidates_root)
        for content_sha256, owner in await asyncio.to_thread(_recorded_owners, candidates_root):
            self._owners.setdefault(content_sha256, owner)


### --- Records and results


def _reusable_proposal(record: dict[str, Any]) -> Proposal | None:
    refs = str(record.get("harness_refs_path") or "")
    if record.get("status") != "success" or not refs or not Path(refs).is_file():
        return None
    return Proposal(
        harness_refs_path=refs,
        status="success",
        hypothesis=_recorded_text(record, "hypothesis"),
        explanation=_recorded_text(record, "explanation"),
    )


def _recorded_text(record: dict[str, Any], call: str) -> str:
    """The text the record's ``hypothesis`` or ``explanation`` call wrote; "" when it wrote none."""
    entry = record.get(call)
    return str(entry.get("text") or "") if isinstance(entry, dict) else ""


def _recorded_owners(candidates_root: Path) -> list[tuple[str, str]]:
    owners: list[tuple[str, str]] = []
    if not candidates_root.is_dir():
        return owners
    for path in sorted(candidates_root.glob(f"*/{_RECORD_DIR}/{_RECORD_FILE}")):
        record = _read_json(path)
        if record.get("parent_content_sha256") and record.get("derived_from_id"):
            owners.append((str(record["parent_content_sha256"]), str(record["derived_from_id"])))
        if record.get("status") == "success" and record.get("content_sha256"):
            owners.append((str(record["content_sha256"]), str(record.get("candidate_id") or path.parent.parent.name)))
    return owners


def _rejected(status: str, exc: Exception) -> Proposal:
    return Proposal(harness_refs_path="", status=status, error=_error_message(exc))
