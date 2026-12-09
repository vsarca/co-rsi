# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Shared fixtures of the Wallace proposer tests: harness packages on disk, draws, and scripted models.

``_ScriptedProposer`` is the smallest proposer: one scripted call replies with the changes as JSON, and
``ProposerBase`` does the rest (digests, hypothesis, checks, explanation, record).  Tests of the steps
every proposer shares use it, so they need no agent.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit, TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.proposal import Proposal
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core.apply_changes import apply_harness_changes
from library.algorithms.wallace.operators._shared.wallace.proposer_core.base import ProposerBase
from library.algorithms.wallace.operators._shared.wallace.proposer_core.reply import HarnessChange
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts.explanation_prompt import (
    explanation_system_prompt,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts.hypothesis_prompt import (
    hypothesis_system_prompt,
)

TASKS = ("task0", "task1", "task2", "task3")
TASKS_BY_ID = {task: {"case_id": task, "input": f"solve {task}"} for task in TASKS}


def _reply(*changes: dict) -> str:
    """A ``_ScriptedProposer`` reply: its changes, as JSON."""
    return json.dumps({"changes": list(changes)})


class _ScriptedProposer(ProposerBase):
    """One call to ``chat`` (system prompt "") replies with the changes; ``ProposerBase`` does the rest."""

    operation_prefix = "scripted_proposer"

    async def _propose(
        self,
        assignment: Draw,
        *,
        output_dir: Path,
        record: dict[str, Any],
        hypothesis: str,
        digests: dict[str, str],
    ) -> Proposal:
        derived_from = await self._read_derived_from(assignment, output_dir=output_dir, record=record)
        if isinstance(derived_from, Proposal):
            return derived_from
        role, package, surfaces, derived_from_sha256, _detail = derived_from
        reply = json.loads(
            await self._call([{"role": "system", "content": ""}, {"role": "user", "content": ""}], stage="propose")
        )
        changes = tuple(
            HarnessChange(
                surface=change["surface"],
                operation=change["operation"],
                name=change["name"],
                text=change.get("text", ""),
            )
            for change in reply["changes"]
        )
        apply_harness_changes(package, surfaces, changes)
        return await self._finish_candidate(
            assignment,
            role=role,
            package=package,
            derived_from_sha256=derived_from_sha256,
            output_dir=output_dir,
            record=record,
        )


def _diff_file(path: Path, added: str) -> str:
    _write(
        path,
        f"--- a/prompt_sections/files/lesson.md\n+++ b/prompt_sections/files/lesson.md\n@@ -1 +1 @@\n{added}\n",
    )
    return str(path)


def _side_call(messages) -> str:
    """``ProposerBase``'s own calls: "hypothesis" or "explanation"; "" for any other call."""
    system = messages[0]["content"]
    if system == hypothesis_system_prompt():
        return "hypothesis"
    return "explanation" if system == explanation_system_prompt() else ""


def _side_reply(messages) -> str:
    """A reply to a hypothesis or explanation call; an explanation names its node."""
    if _side_call(messages) == "hypothesis":
        return json.dumps({"claims": ["The agent stops before it checks its work."]})
    node_id = re.search(r"explanation of node (\S+)'s change", messages[1]["content"]).group(1)
    return json.dumps({"explanation": f"{node_id} changes the guidance."})


class _ScriptedChat:
    """Hand out the scripted replies to the other calls in order, and keep each call's messages.

    The hypothesis and explanation calls (``ProposerBase``'s) are answered by ``_side_reply`` and kept
    apart, in ``side_messages``: the scripted replies and ``calls`` count the other calls only.
    """

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.messages: list[list[dict[str, str]]] = []
        self.side_messages: list[list[dict[str, str]]] = []

    @property
    def calls(self) -> int:
        return len(self.messages)

    async def __call__(self, messages):
        if _side_call(messages):
            self.side_messages.append(messages)
            return _side_reply(messages)
        self.messages.append(messages)
        return self.replies.pop(0)


def _plugin_package(root: Path) -> Path:
    """A native ``manifest.json`` Plugin with one prompt section and one skill."""
    _write(root / "prompt_sections" / "lesson.md", "Old lesson.\n")
    _write(root / "skills" / "existing" / "SKILL.md", "---\nname: existing\ndescription: Existing skill\n---\nCheck.\n")
    _write(
        root / "manifest.json",
        json.dumps(
            {
                "id": "plugin-fixture",
                "package_type": "plugin",
                "version": "1.0.0",
                "prompt_sections": [{"file": "prompt_sections/lesson.md", "priority": 20}],
                "skills": [{"dir": "skills/existing", "mode": "auto_list"}],
            }
        ),
    )
    return root


def _commit(
    root: Path, node_id: str, parent_id: str, refs: str, *, change: bool = True, explanation: str = ""
) -> Commit:
    """A frozen commit; with ``change``, it was drawn from its parent and has a diff file and a hypothesis."""
    return Commit(
        node_id=node_id,
        parent_id=parent_id,
        harness_refs_path=refs,
        pass_task_ids=("task0",),
        results=(TaskEpisodes(task_id="task0", episodes=2, passes=2),),
        diff_path=_diff_file(root / f"{node_id}.diff", f"+{node_id} change") if change else "",
        derived_from_id=parent_id if change else "",
        hypothesis=f"- {parent_id} stops early." if change else "",
        explanation=explanation,
    )


def _refs(root: Path, package: Path, role: str = "solver") -> str:
    refs = root / f"{package.name}_refs.yaml"
    refs.write_text(yaml.safe_dump({"version": 1, "harness_refs": {role: str(package)}}), encoding="utf-8")
    return str(refs)


def _assignment(refs: str, *, index: int = 1, focus_task_ids: tuple[str, ...] = ("task1", "task2", "task3")) -> Draw:
    return Draw(
        draw=index,
        node_id="seed",
        harness_refs_path=refs,
        focus_task_ids=focus_task_ids,
        priority=1.0,
    )


def _single_package(refs_path: str) -> Path:
    (package,) = yaml.safe_load(Path(refs_path).read_text(encoding="utf-8"))["harness_refs"].values()
    return Path(package)


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
