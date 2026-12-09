# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blocks of the agent proposer's prompts: B's harness and results, skills, and the task wrapper.

The lineage blocks are built in ``lineage``.  The fixed texts come from ``system_prompts/``.
"""

from __future__ import annotations

from dataclasses import dataclass

from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import Wrapper
from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import _clip, _frozen_results
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import HarnessSurfaces, SkillItem
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts import agent_prompt
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts import improver_prompt as prompts


@dataclass(frozen=True, slots=True)
class ContextSection:
    """One named block of the user message."""

    name: str
    text: str


def render_task_wrapper(wrapper: Wrapper) -> str:
    """The task wrapper, which the digests cut, shown once before all of them; "" when there is none."""
    parts = [agent_prompt.TASK_WRAPPER_PART.format(at=at, text=text) for at, text in wrapper.parts()]
    return agent_prompt.TASK_WRAPPER.format(parts="\n".join(parts)) if parts else ""


def render_harness(
    node_id: str,
    surfaces: HarnessSurfaces,
    *,
    max_item_chars: int,
    label: str = prompts.PARENT_HARNESS_LABEL,
    max_skill_chars: int | None = None,
) -> str:
    """The harness block: every item of all four surfaces.

    A skill is shown as its files (``render_skill``); a tool or rail as its code, named by its class.
    """
    lines = [
        prompts.HARNESS_HEADER.format(label=label, node_id=node_id),
        "",
        prompts.PROMPT_SECTIONS_HEADER.format(count=len(surfaces.prompt_sections)),
    ]
    if not surfaces.prompt_sections:
        lines.append(prompts.NONE_LISTED)
    for section in surfaces.prompt_sections:
        lines.extend(
            [
                f'<prompt_section name="{section.name}" priority="{section.priority}">',
                _clip(section.text.strip(), max_item_chars),
                "</prompt_section>",
            ]
        )
    lines.extend(["", prompts.SKILLS_HEADER.format(count=len(surfaces.skills))])
    if not surfaces.skills:
        lines.append(prompts.NONE_LISTED)
    lines.extend(
        render_skill(skill, max_file_chars=max_item_chars, max_skill_chars=max_skill_chars) for skill in surfaces.skills
    )
    for surface, header in (("tool", prompts.TOOLS_HEADER), ("rail", prompts.RAILS_HEADER)):
        items = surfaces.items(surface)
        lines.extend(["", header.format(count=len(items))])
        if not items:
            lines.append(prompts.NONE_LISTED)
        for item in items:
            lines.extend(
                [
                    f'<{surface} name="{item.name}">',
                    _clip(item.text, max_item_chars),
                    f"</{surface}>",
                ]
            )
    return "\n".join(lines)


def render_skill(skill: SkillItem, *, max_file_chars: int | None = None, max_skill_chars: int | None = None) -> str:
    """A skill as its files, each under its path in the skill's folder: ``SKILL.md`` first and as it is, its
    frontmatter included, then the others in path order.

    Each text file is cut to ``max_file_chars``.  A file past ``max_skill_chars`` of shown text, and a file that
    is not text, is named with its size in place of its text.  ``None`` shows everything.
    """
    lines = [f'<skill name="{skill.name}">']
    shown = 0
    for path in sorted(skill.files.keys() | skill.other_files.keys(), key=lambda path: (path != "SKILL.md", path)):
        if path in skill.other_files:
            text = prompts.SKILL_FILE_NOT_TEXT.format(size=skill.other_files[path])
        else:
            text = skill.files[path] if max_file_chars is None else _clip(skill.files[path], max_file_chars)
            if max_skill_chars is not None and shown + len(text) > max_skill_chars and path != "SKILL.md":
                text = prompts.SKILL_FILE_NOT_SHOWN.format(chars=len(skill.files[path]))
            else:
                shown += len(text)
        lines.extend([f'<skill_file path="{path}">', text.rstrip("\n"), "</skill_file>"])
    lines.append("</skill>")
    return "\n".join(lines)


def _result_line(task_id: str, counted: dict[str, TaskEpisodes]) -> str:
    """One task of one node: its frozen run counts."""
    item = counted.get(task_id)
    if item and item.episodes:
        result = prompts.EPISODE_COUNT.format(passes=item.passes, episodes=item.episodes)
    else:
        result = prompts.NO_EPISODES
    return f"- {task_id}: {result}"


def render_results(assignment: Draw, task_ids: list[str]) -> str:
    counted = _frozen_results(assignment)
    lines = [prompts.PARENT_RESULTS_HEADER]
    lines.extend(_result_line(task_id, counted) for task_id in task_ids)
    return "\n".join(lines)
