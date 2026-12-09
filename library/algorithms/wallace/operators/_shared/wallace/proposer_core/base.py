# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""``ProposerBase``: the steps of a draw that every Wallace proposer shares.

- ``propose``: resume from ``proposer/record.json``, the focus tasks' digests and the hypothesis,
  then the subclass's ``_propose``, then the explanation of a usable candidate, and the record.
  The hypothesis and the explanation are the draw's notes (``notes.NoteWriter``); both belong to
  the candidate.
- ``_read_derived_from``: copy and read B's package and lineage.
- ``_finish_candidate``: the static checks, no change, duplicate, and the refs.

A subclass writes the candidate in ``_propose``: ``AgentProposer`` (an agent with research
subagents) is the one subclass.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import yaml
from openjiuwen.core.common.logging import logger

from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import Wrapper
from library.algorithms.wallace.operators._shared.wallace.ingredient.proposal import Proposal
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import check_options
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import (
    _error_message,
    _prepare_package,
    _read_json,
    _static_check_failures,
    _write_json,
    _write_refs,
    package_sha256,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.lineage import (
    LineageDetail,
    read_lineage_detail,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.model_call import (
    ChatModel,
    ConfiguredChatModel,
    call_chat_model,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.notes import NoteWriter
from library.algorithms.wallace.operators._shared.wallace.proposer_core.records import (
    _PACKAGE_DIR,
    _RECORD_DIR,
    _RECORD_FILE,
    _RECORD_VERSION,
    _REFS_FILE,
    _rejected,
    _reusable_proposal,
    _SeenHarnesses,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (
    HarnessSurfaces,
    read_harness_surfaces,
)

if TYPE_CHECKING:
    from library.algorithms.wallace.operators._shared.wallace.digester_core.digesters import DigesterSwarm


class DrawSettings(Protocol):
    """The settings ``ProposerBase`` reads; ``AgentProposerConfig`` has them."""

    model_config_ref: str
    max_prompt_chars: int
    max_item_chars: int
    max_transport_retries: int
    random_seed: int


class ProposerBase:
    """The shared steps of one draw.  Subclasses write the candidate in :meth:`_propose`.

    One instance serves one engine run, and the open draws call :meth:`propose`
    concurrently; the harnesses seen so far are guarded.  ``chat`` is the model of
    the hypothesis and explanation calls; without it, ``config.model_config_ref``'s.
    ``digesters`` digests the focus tasks.
    """

    #: Names the model calls in retry logs and errors: ``<operation_prefix>.<stage>``.
    operation_prefix = "proposer"

    def __init__(
        self,
        *,
        config: DrawSettings,
        tasks_by_id: dict[str, dict[str, Any]],
        chat: ChatModel | None = None,
        digesters: DigesterSwarm | None = None,
    ) -> None:
        self.config = config
        self.tasks_by_id = dict(tasks_by_id)
        self.chat: ChatModel = chat or ConfiguredChatModel(config.model_config_ref)
        self.digesters = digesters
        self.notes = NoteWriter(
            call=self._call,
            max_item_chars=config.max_item_chars,
            max_diff_chars=config.max_prompt_chars,
            max_skill_chars=getattr(config, "max_skill_chars", None),
        )
        self._seen = _SeenHarnesses()

    async def propose(self, assignment: Draw, *, output_dir: Path) -> Proposal:
        record_dir = output_dir / _RECORD_DIR
        previous = await asyncio.to_thread(_read_json, record_dir / _RECORD_FILE)
        # A resumed run starts its open draws again, with the same candidate ids:
        # give back the candidate already written instead of paying for a second call.
        reused = await asyncio.to_thread(_reusable_proposal, previous)
        if reused is not None:
            return reused
        record: dict[str, Any] = {
            "version": _RECORD_VERSION,
            "candidate_id": assignment.candidate_id,
            "derived_from_id": assignment.node_id,
            "derived_from_harness_refs_path": assignment.harness_refs_path,
            "model_config_ref": self.config.model_config_ref,
        }
        hypothesis = ""
        try:
            digests = await self.draw_digests(assignment, record)
            hypothesis = await self.notes.hypothesis(
                assignment, digests, folder=record_dir, record=record, wrapper=self.task_wrapper
            )
            proposal = await self._propose(
                assignment, output_dir=output_dir, record=record, hypothesis=hypothesis, digests=digests
            )
        except Exception as exc:  # noqa: BLE001 - one broken draw must never stop the run
            proposal = Proposal(harness_refs_path="", status="proposer_error", error=_error_message(exc))
        explanation = ""
        if proposal.usable:
            explanation = await self.notes.explanation(
                assignment,
                proposal.harness_refs_path,
                hypothesis,
                self.proposer_notes(record),
                self.proposer_summaries(record),
                folder=record_dir,
                record=record,
            )
        proposal = replace(proposal, hypothesis=hypothesis, explanation=explanation)
        record.update(
            {
                "status": proposal.status,
                "error": proposal.error,
                "harness_refs_path": proposal.harness_refs_path,
            }
        )
        await asyncio.to_thread(_write_json, record_dir / _RECORD_FILE, record)
        return proposal

    @property
    def task_wrapper(self) -> Wrapper:
        """The task wrapper the digesters cut from every digest, for the input to show once; none without them."""
        wrapper = getattr(self.digesters, "wrapper", None)
        return wrapper if isinstance(wrapper, Wrapper) else Wrapper()

    async def draw_digests(self, assignment: Draw, record: dict[str, Any]) -> dict[str, str]:
        """The digest of each focus task's runs; none when there are no digesters or they fail.  Never raises."""
        if self.digesters is None:
            return {}
        try:
            digests = await self.digesters.run(assignment)
        except Exception as exc:  # noqa: BLE001 - the draw goes on without them
            record["digests"] = {"status": "failed", "error": _error_message(exc)}
            return {}
        digests = {str(task_id): str(text) for task_id, text in digests.items()}
        missing = sorted(set(assignment.focus_task_ids) - set(digests))
        record["digests"] = {"task_ids": sorted(digests), "missing_task_ids": missing}
        return digests

    async def digest_candidate(self, candidate: Draw) -> None:
        """Digest a measured candidate's own episodes of its focus tasks into the research database.  Never raises.

        The engine calls it at the end of a draw, before the candidate is placed: ``candidate`` is the draw with the
        candidate as its node and the candidate's own episodes.  Nothing comes back to this draw.  The digests are for
        later draws' research subagents, who can then see what the agent did with a change that was tried, also
        when the candidate dies; and when the candidate is drawn itself, its digests are already there.
        """
        if self.digesters is None:
            return
        try:
            await self.digesters.run(candidate)
        except Exception as exc:  # noqa: BLE001 - the candidate is placed without them
            logger.warning(
                "digests of candidate %s not made: %s: %s", candidate.node_id, type(exc).__name__, _error_message(exc)
            )

    def proposer_notes(self, record: dict[str, Any]) -> list[dict[str, Any]]:
        """Extension point: the proposer's notes on its edits, from its draw's record, for the explanation call.

        Each note is a dict with ``operation``, ``surface``, ``name``, and optionally ``path``,
        ``target_task_ids`` and ``explanation``; ``record["edits"]`` holds them in that form.
        A proposer that keeps none gives ``[]``, and the explanation is written from the diff alone.
        """
        edits = record.get("edits")
        return [edit for edit in edits if isinstance(edit, dict)] if isinstance(edits, list) else []

    def proposer_summaries(self, record: dict[str, Any]) -> list[dict[str, Any]]:
        """Extension point: the proposer's summaries of its change, from its draw's record, for the explanation call.

        Each is a dict with ``round`` (0 for the proposer's run, N for repair round N) and ``text``;
        ``record["summaries"]`` holds them in that form, in order.  A proposer that writes none gives ``[]``.
        """
        summaries = record.get("summaries")
        if not isinstance(summaries, list):
            return []
        return [summary for summary in summaries if isinstance(summary, dict)]

    async def _read_derived_from(
        self,
        assignment: Draw,
        *,
        output_dir: Path,
        record: dict[str, Any],
    ) -> tuple[str, Path, HarnessSurfaces, str, LineageDetail | None] | Proposal:
        """Copy B's package into the candidate folder and read it and B's lineage.

        Returns ``(role, package, surfaces, derived_from_sha256, lineage detail)``, or a
        ``package_error`` Proposal.
        """
        try:
            role, package = await asyncio.to_thread(
                _prepare_package, assignment.harness_refs_path, output_dir / _PACKAGE_DIR
            )
            surfaces = await asyncio.to_thread(read_harness_surfaces, package)
            derived_from_sha256 = await asyncio.to_thread(package_sha256, package)
        except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
            return _rejected("package_error", exc)
        record["parent_content_sha256"] = derived_from_sha256
        await self._seen.note(output_dir.parent, derived_from_sha256, assignment.node_id)

        try:
            detail = await asyncio.to_thread(read_lineage_detail, assignment, output_dir)
        except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
            return _rejected("package_error", exc)
        return role, package, surfaces, derived_from_sha256, detail

    async def _finish_candidate(
        self,
        assignment: Draw,
        *,
        role: str,
        package: Path,
        derived_from_sha256: str,
        output_dir: Path,
        record: dict[str, Any],
        rail_files: Sequence[str] = (),
        static_checks: bool = True,
    ) -> Proposal:
        """Check the changed package and, if it is a new and loadable harness, write its refs.

        ``static_checks`` False skips the static checks, for a proposer whose every change was
        checked on the whole package already (the agent proposer's ``FINAL_CHECKS``).
        """
        # The files must load: agent-core's own static checks, without the
        # repair agent.  A candidate that fails them is not placeable at all.
        # The check options are passed only when set: without them, the call is the one it always was.
        options = check_options(self.config)
        failures = (
            await asyncio.to_thread(_static_check_failures, role, package, rail_files, **options)
            if static_checks
            else []
        )
        if failures:
            record["static_check_failures"] = failures
            return Proposal(harness_refs_path="", status="invalid_harness_refs", error="; ".join(failures[:3]))

        content_sha256 = await asyncio.to_thread(package_sha256, package)
        record["content_sha256"] = content_sha256
        if content_sha256 == derived_from_sha256:
            return Proposal(
                harness_refs_path="", status="no_change", error="the changes leave the derived-from node as it was"
            )
        earlier = await self._seen.claim(output_dir.parent, content_sha256, assignment.candidate_id)
        if earlier:
            return Proposal(harness_refs_path="", status="duplicate", error=f"same harness as {earlier}")

        refs = await asyncio.to_thread(
            _write_refs,
            output_dir / _REFS_FILE,
            role=role,
            package=package,
            source_refs=assignment.harness_refs_path,
        )
        return Proposal(harness_refs_path=refs, status="success")

    def focus_order(self, assignment: Draw, focus_task_ids: list[str]) -> list[str]:
        """Extension point: the order in which the focus tasks get the evidence room.

        Shuffled with the settings' ``random_seed`` and the candidate id: a replayed
        draw sees the same tasks.  The order matters only when not every focus task fits.
        """
        order = list(focus_task_ids)
        random.Random(f"{self.config.random_seed}:{assignment.candidate_id}").shuffle(order)
        return order

    async def _call(self, messages: list[dict[str, str]], *, stage: str) -> str:
        """One model call, counted under ``stage``: "hypothesize" or "explain" for the notes."""
        return await call_chat_model(
            self.chat,
            messages,
            stage=stage,
            operation_name=f"{self.operation_prefix}.{stage}",
            max_retries=self.config.max_transport_retries,
        )

    async def _propose(
        self,
        assignment: Draw,
        *,
        output_dir: Path,
        record: dict[str, Any],
        hypothesis: str,
        digests: dict[str, str],
    ) -> Proposal:
        """Extension point: write the candidate into ``output_dir`` and return its Proposal.

        ``hypothesis`` is the draw's hypothesis about B ("" when none) and ``digests`` the focus
        tasks' digests (task id -> digest).
        """
        raise NotImplementedError
