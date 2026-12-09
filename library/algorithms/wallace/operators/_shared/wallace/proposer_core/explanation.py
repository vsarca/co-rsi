# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The explanation call: how a candidate's change tried to fix what its draw's hypothesis found, and why.

``ProposerBase`` makes the call once per candidate that passes its checks, after the proposer (and its
repairs) and before the candidate is tested; the call sees no results.  The proposer's notes are its
own words on each edit, and its summaries its own words on the whole change (its final summary, then
each repair round's); the call takes the reasons from them and what changed from the diff.
``build_explanation_messages`` builds its messages, ``parse_explanation`` reads its reply.  The fixed
text is in ``system_prompts/explanation_prompt.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import yaml

from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import _clip, parse_reply_mapping
from library.algorithms.wallace.operators._shared.wallace.proposer_core.prompt import render_harness
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import HarnessSurfaces
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts import (
    explanation_prompt as prompts,
)


def render_notes(notes: Sequence[dict[str, Any]]) -> str:
    """The proposer's notes block: one note per edit, in order.

    A note is a dict with ``operation``, ``surface``, ``name``, and optionally ``path`` (a skill's
    file), ``target_task_ids`` and ``explanation`` (the proposer's own words).
    """
    lines = [prompts.NOTES_HEADER]
    if not notes:
        lines.append(prompts.NO_NOTES)
    for number, note in enumerate(notes, start=1):
        item = f'{note.get("surface", "")} "{note.get("name", "")}"'
        if note.get("path"):
            item += f', file "{note["path"]}"'
        if note.get("round"):
            item += prompts.NOTE_REPAIR_ROUND.format(round=note["round"])
        targets = ", ".join(str(task_id) for task_id in note.get("target_task_ids") or ()) or prompts.NO_TARGETS
        text = str(note.get("explanation") or "").strip() or prompts.NO_NOTE
        lines.append(
            prompts.NOTE.format(
                number=number, operation=note.get("operation", ""), item=item, targets=targets, note=text
            )
        )
    return "\n".join(lines)


def render_summaries(summaries: Sequence[dict[str, Any]]) -> str:
    """The proposer's summaries block: its final summary, then each repair round's, in order, each whole.

    A summary is a dict with ``round`` (0 for the proposer's run, N for repair round N) and ``text``.
    """
    lines = [prompts.SUMMARIES_HEADER]
    shown = [summary for summary in summaries if str(summary.get("text") or "").strip()]
    if not shown:
        lines.append(prompts.NO_SUMMARIES)
    for summary in shown:
        number = int(summary.get("round") or 0)
        header = prompts.REPAIR_SUMMARY.format(round=number) if number else prompts.FINAL_SUMMARY
        lines.extend([header, f'<summary round="{number}">', str(summary["text"]).strip(), "</summary>"])
    return "\n".join(lines)


def build_explanation_messages(
    *,
    node_id: str,
    derived_from_id: str,
    hypothesis: str,
    surfaces: HarnessSurfaces,
    diff_text: str,
    notes: Sequence[dict[str, Any]],
    summaries: Sequence[dict[str, Any]],
    max_item_chars: int,
    max_diff_chars: int,
    max_skill_chars: int | None = None,
) -> list[dict[str, str]]:
    """The call's messages: the hypothesis, the candidate's whole harness, the diff, and the proposer's notes and
    summaries."""
    diff = diff_text.rstrip()
    user = "\n\n".join(
        [
            "\n".join(
                [
                    prompts.HYPOTHESIS_HEADER.format(derived_from_id=derived_from_id),
                    hypothesis.strip() or prompts.NO_HYPOTHESIS,
                ]
            ),
            render_harness(
                node_id,
                surfaces,
                max_item_chars=max_item_chars,
                label=prompts.HARNESS_LABEL,
                max_skill_chars=max_skill_chars,
            ),
            "\n".join(
                [
                    prompts.DIFF_HEADER.format(derived_from_id=derived_from_id, node_id=node_id),
                    "<diff>",
                    _clip(diff, max_diff_chars) if diff else prompts.NO_DIFF,
                    "</diff>",
                ]
            ),
            render_notes(notes),
            render_summaries(summaries),
            prompts.EXPLANATION_INSTRUCTION.format(node_id=node_id, derived_from_id=derived_from_id),
        ]
    )
    return [
        {"role": "system", "content": prompts.explanation_system_prompt()},
        {"role": "user", "content": user},
    ]


def parse_explanation(text: str) -> str:
    """The explanation in the reply; raise ``ValueError`` when it has none."""
    try:
        data = parse_reply_mapping(text)
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"reply is not one JSON object: {exc}") from exc
    explanation = str(data.get("explanation") or "").strip()
    if not explanation:
        raise ValueError("reply has no explanation")
    return explanation
