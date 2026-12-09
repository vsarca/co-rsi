# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The hypothesis call: claims about what the drawn node gets wrong, from this draw's focus digests.

``ProposerBase`` makes the call once per draw, before the proposer starts; the hypothesis belongs to the
candidate the draw writes.  ``build_hypothesis_messages`` builds its messages, ``parse_hypothesis`` reads
its reply.  The fixed text is in ``system_prompts/hypothesis_prompt.py``.
"""

from __future__ import annotations

import yaml

from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import NO_WRAPPER, Wrapper
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import (
    _frozen_results,
    _one_line,
    parse_reply_mapping,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.prompt import (
    _result_line,
    render_harness,
    render_task_wrapper,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import HarnessSurfaces
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts import (
    hypothesis_prompt as prompts,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts import improver_prompt


def build_hypothesis_messages(
    assignment: Draw,
    surfaces: HarnessSurfaces,
    focus: list[str],
    digests: dict[str, str],
    *,
    max_item_chars: int,
    max_skill_chars: int | None = None,
    wrapper: Wrapper = NO_WRAPPER,
) -> list[dict[str, str]]:
    """The call's messages: the node's harness, its results on the focus tasks, the task wrapper the digests cut
    (once), and one block per focus task."""
    counted = _frozen_results(assignment)
    results = [prompts.RESULTS_HEADER.format(node_id=assignment.node_id)]
    results.extend(_result_line(task_id, counted) for task_id in focus)
    blocks = [prompts.FOCUS_TASKS_HEADER.format(count=len(focus))]
    if shown := render_task_wrapper(wrapper):
        blocks.append(shown)
    for number, task_id in enumerate(focus, start=1):
        count = counted.get(task_id)
        result = (
            improver_prompt.EPISODE_COUNT.format(passes=count.passes, episodes=count.episodes)
            if count and count.episodes
            else improver_prompt.NO_EPISODES
        )
        digest = digests.get(task_id, "").strip() or prompts.NO_DIGEST
        blocks.append(prompts.FOCUS_TASK.format(number=number, task_id=task_id, result=result, digest=digest))
    user = "\n\n".join(
        [
            render_harness(
                assignment.node_id,
                surfaces,
                max_item_chars=max_item_chars,
                label=prompts.HARNESS_LABEL,
                max_skill_chars=max_skill_chars,
            ),
            "\n".join(results),
            "\n\n".join(blocks),
            prompts.HYPOTHESIS_INSTRUCTION.format(node_id=assignment.node_id),
        ]
    )
    return [
        {"role": "system", "content": prompts.hypothesis_system_prompt()},
        {"role": "user", "content": user},
    ]


def parse_hypothesis(text: str) -> str:
    """The hypothesis in the reply: its claims, one per line as a list; raise ``ValueError`` when it has none."""
    try:
        data = parse_reply_mapping(text)
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"reply is not one JSON object: {exc}") from exc
    raw = data.get("claims")
    if not isinstance(raw, list):
        raise ValueError("reply has no claims list")
    claims = [_one_line(claim) for claim in raw if isinstance(claim, str) and claim.strip()]
    if not claims:
        raise ValueError("reply has no claim")
    return "\n".join(f"- {claim}" for claim in claims)
