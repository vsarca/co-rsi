# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A draw's notes: its hypothesis and its candidate's explanation, each written by one model call.

``ProposerBase`` holds one ``NoteWriter`` and asks it for the hypothesis before the proposer writes
the candidate, and for the explanation after the candidate passed its checks, before it is tested.
``hypothesis.py`` and ``explanation.py`` build each call's messages and read its reply.

Neither call can stop a draw: when one fails, it returns "" and the draw's record says why.  A reply
that cannot be read gets one more call.  The explanation call, whose text later proposers keep
reading, is made a second time when the first fails, whatever the reason.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import NO_WRAPPER, Wrapper
from library.algorithms.wallace.operators._shared.wallace.ingredient.placement import (  # noqa: PLC2701
    _package_diff,
    change_diff_path,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core.explanation import (
    build_explanation_messages,
    parse_explanation,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import (
    _error_message,
    _write_json,
    _write_text,
    read_refs,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.hypothesis import (
    build_hypothesis_messages,
    parse_hypothesis,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (
    HarnessSurfaces,
    read_harness_surfaces,
)

#: One model call: ``call(messages, *, stage=...) -> reply text`` (``ProposerBase._call``).
ModelCall = Callable[..., Awaitable[str]]

_HYPOTHESIS_FILE = "hypothesis"
_EXPLANATION_FILE = "explanation"
#: How many times the explanation call is made when it fails.
_EXPLANATION_ROUNDS = 2


class NoteWriter:
    """Writes a draw's hypothesis and its candidate's explanation.

    ``call`` makes one model call, its usage counted under the stage it is given.  ``max_item_chars``
    and ``max_skill_chars`` bound the harness shown to either call, ``max_diff_chars`` the diff.
    """

    def __init__(
        self,
        *,
        call: ModelCall,
        max_item_chars: int,
        max_diff_chars: int,
        max_skill_chars: int | None = None,
    ) -> None:
        self.call = call
        self.max_item_chars = max_item_chars
        self.max_diff_chars = max_diff_chars
        self.max_skill_chars = max_skill_chars

    async def hypothesis(
        self,
        assignment: Draw,
        digests: dict[str, str],
        *,
        folder: Path,
        record: dict[str, Any],
        wrapper: Wrapper = NO_WRAPPER,
    ) -> str:
        """Claims about what B gets wrong, from the focus tasks' digests; "" when none.  ``wrapper`` is the task
        wrapper the digests cut, shown once before them.

        Skipped when no focus task has a digest: the results alone are no evidence of what went
        wrong.  ``record["hypothesis"]`` says what happened.
        """
        entry: dict[str, Any] = {}
        record["hypothesis"] = entry
        focus = sorted(assignment.focus_task_ids)
        if not any(digests.get(task_id, "").strip() for task_id in focus):
            entry.update({"status": "skipped", "reason": "no focus task has a digest"})
            return ""
        try:
            surfaces = await asyncio.to_thread(_read_surfaces, assignment.harness_refs_path)
            messages = build_hypothesis_messages(
                assignment,
                surfaces,
                focus,
                digests,
                max_item_chars=self.max_item_chars,
                max_skill_chars=self.max_skill_chars,
                wrapper=wrapper,
            )
            text = await self._call_until_read(
                messages, parse_hypothesis, stage="hypothesize", name=_HYPOTHESIS_FILE, folder=folder, entry=entry
            )
        except Exception as exc:  # noqa: BLE001 - the draw goes on without a hypothesis
            entry.update({"status": "failed", "error": _error_message(exc)})
            return ""
        entry.update({"status": "written", "text": text})
        return text

    async def explanation(
        self,
        assignment: Draw,
        candidate_refs: str,
        hypothesis: str,
        notes: list[dict[str, Any]],
        summaries: list[dict[str, Any]],
        *,
        folder: Path,
        record: dict[str, Any],
    ) -> str:
        """How C's change tried to fix what the hypothesis found, and why; "" when every round fails.

        From C's whole harness, its diff against B, the proposer's ``notes`` on its edits and its
        ``summaries`` of the change; it sees no results.  ``record["explanation"]`` says what happened,
        ``rounds`` included.

        Writes the candidate's one diff first, against B (assumed to be its tree parent until placement
        says otherwise); a diff that cannot be made raises, it does not just cost the explanation.
        """
        entry: dict[str, Any] = {}
        record["explanation"] = entry
        diff_text = await asyncio.to_thread(_write_change_diff, assignment, candidate_refs)
        error = ""
        for round_number in range(1, _EXPLANATION_ROUNDS + 1):
            entry["rounds"] = round_number
            try:
                name = _EXPLANATION_FILE if round_number == 1 else f"{_EXPLANATION_FILE}_round_{round_number}"
                text = await self._explain(
                    assignment,
                    candidate_refs,
                    hypothesis,
                    diff_text,
                    notes,
                    summaries,
                    name=name,
                    folder=folder,
                    entry=entry,
                )
            except Exception as exc:  # noqa: BLE001 - the candidate is still tested without its explanation
                error = _error_message(exc)
                continue
            entry.update({"status": "written", "text": text})
            return text
        entry.update({"status": "failed", "error": error})
        return ""

    async def _explain(
        self,
        assignment: Draw,
        candidate_refs: str,
        hypothesis: str,
        diff_text: str,
        notes: list[dict[str, Any]],
        summaries: list[dict[str, Any]],
        *,
        name: str,
        folder: Path,
        entry: dict[str, Any],
    ) -> str:
        """One round of the explanation call, its files named after ``name``; raises when it fails."""
        folder.mkdir(parents=True, exist_ok=True)
        surfaces = await asyncio.to_thread(_read_surfaces, candidate_refs)
        messages = build_explanation_messages(
            node_id=assignment.candidate_id,
            derived_from_id=assignment.node_id,
            hypothesis=hypothesis,
            surfaces=surfaces,
            diff_text=diff_text,
            notes=notes,
            summaries=summaries,
            max_item_chars=self.max_item_chars,
            max_diff_chars=self.max_diff_chars,
            max_skill_chars=self.max_skill_chars,
        )
        return await self._call_until_read(
            messages, parse_explanation, stage="explain", name=name, folder=folder, entry=entry
        )

    async def _call_until_read(
        self,
        messages: list[dict[str, str]],
        parse: Callable[[str], str],
        *,
        stage: str,
        name: str,
        folder: Path,
        entry: dict[str, Any],
    ) -> str:
        """One call and its parsed reply; a reply that cannot be read gets one more call.  Raises when both fail.

        Its prompt goes to ``<folder>/<name>_prompt.json`` and its replies to ``<name>_reply.txt``
        (and ``<name>_reply_2.txt``).  Transport failures are retried inside each call.
        """
        await asyncio.to_thread(_write_json, folder / f"{name}_prompt.json", {"messages": messages})
        started = time.monotonic()
        try:
            for attempt in (1, 2):
                reply = await self.call(messages, stage=stage)
                reply_file = f"{name}_reply.txt" if attempt == 1 else f"{name}_reply_{attempt}.txt"
                await asyncio.to_thread(_write_text, folder / reply_file, reply)
                try:
                    return parse(reply)
                except ValueError:
                    entry["unreadable_replies"] = entry.get("unreadable_replies", 0) + 1
                    if attempt == 2:
                        raise
        finally:
            entry["call_duration_ms"] = entry.get("call_duration_ms", 0) + max(
                0, round((time.monotonic() - started) * 1000)
            )
        raise AssertionError("unreachable")


def _write_change_diff(assignment: Draw, candidate_refs: str) -> str:
    """Write the candidate's one diff, against the node it was drawn from, and give back its text."""
    diff_path = _package_diff(
        assignment.harness_refs_path,
        candidate_refs,
        parent_id=assignment.node_id,
        candidate_id=assignment.candidate_id,
        output=change_diff_path(candidate_refs),
    )
    if not diff_path:
        raise ValueError("the diff against the derived-from node could not be made: a harness has no package")
    return Path(diff_path).read_text(encoding="utf-8")


def _read_surfaces(harness_refs_path: str) -> HarnessSurfaces:
    """The items of the harness that ``harness_refs_path`` names, read where it lies."""
    return read_harness_surfaces(read_refs(harness_refs_path)[1])
