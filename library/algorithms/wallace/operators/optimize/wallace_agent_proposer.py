# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace's Optimize: the agent proposer writes the draw's candidate, then the explanation of its change.

The rest of a Wallace draw after its digests and hypothesis (``wallace_digest``): the agent proposer, a main agent
with research subagents, edits a copy of the derived-from node's harness with Wallace's edit tools and checks, with
its repair rounds (``AgentProposer._propose``); a usable candidate gets the explanation call.  The candidate's files
are then written into CO-RSI's candidate workspace, so the candidate is a snapshot like any other.

The research subagents read the research database and any node's harness as they are at the moment they read them
(``corsi.run_state``), as in a Wallace run.  A candidate whose content another draw already wrote is a duplicate,
across every draw of the run.

The outcome is the artifact ``wallace-proposal`` (``status``: Wallace's ``success``, ``no_change``,
``duplicate``, ``invalid_harness_refs``, ``package_error`` or ``proposer_error``; ``error``; ``hypothesis``;
``explanation``; the content hashes), and the draw's record (``proposer/record.json`` in Wallace) is
``wallace-record``.  Only a ``success`` changes the workspace.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any

from corsi.contracts.interfaces import OptimizeOperator
from corsi.substrate.configuration import fields
from library.algorithms.wallace.operators._shared.wallace.corsi.call import WallaceCall
from library.algorithms.wallace.operators._shared.wallace.ingredient.proposal import Proposal
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import _error_message, read_refs  # noqa: PLC2701

PLAN_FORMAT = "wallace.v1"


class WallaceAgentProposer(OptimizeOperator):
    required_plan_format = PLAN_FORMAT
    required_capabilities = ("model",)

    @classmethod
    def normalize_config(cls, config, *, base_dir):  # noqa: ARG003 - Wallace's settings are the orchestrator's
        return fields(config, {})

    def optimize(self, candidate, diagnosis, ctx):
        spec = dict(ctx.inputs["wallace"])
        plan = json.loads(diagnosis.plan)
        outcome, record, files = asyncio.run(_propose(spec, plan, ctx))
        ctx.record("wallace-record", record)
        ctx.record("wallace-proposal", outcome)
        if files is None:
            return
        before = set(candidate.list_paths())
        for path, content in files.items():
            if path not in before or candidate.read_bytes(path) != content:
                candidate.write_bytes(path, content)
        for path in sorted(before - set(files)):
            candidate.delete(path)


async def _propose(spec: dict[str, Any], plan: dict[str, Any], ctx: Any):
    """Wallace's ``ProposerBase.propose`` from its ``_propose``: ``(outcome, record, files)``, the files of the
    candidate's package when the proposal is usable, else None."""
    call = WallaceCall(ctx)
    try:
        draw = await asyncio.to_thread(call.draw, spec)
        proposer = call.proposer(call.swarm())
        output_dir = call.candidate_dir(draw)
        record = dict(plan["record"])
        hypothesis, digests = plan["hypothesis"], plan["digests"]
        try:
            proposal = await proposer._propose(  # noqa: SLF001 - the step after the digests and hypothesis
                draw, output_dir=output_dir, record=record, hypothesis=hypothesis, digests=digests
            )
        except Exception as exc:  # noqa: BLE001 - as ProposerBase.propose: a broken draw is a rejected proposal
            proposal = Proposal(harness_refs_path="", status="proposer_error", error=_error_message(exc))
        explanation = ""
        if proposal.usable:
            explanation = await proposer.notes.explanation(
                draw,
                proposal.harness_refs_path,
                hypothesis,
                proposer.proposer_notes(record),
                proposer.proposer_summaries(record),
                folder=output_dir / "proposer",
                record=record,
            )
        proposal = replace(proposal, hypothesis=hypothesis, explanation=explanation)
        record.update(
            {"status": proposal.status, "error": proposal.error, "harness_refs_path": proposal.harness_refs_path}
        )
        files = None
        if proposal.usable:
            _, package = read_refs(proposal.harness_refs_path)
            files = {
                path.relative_to(package).as_posix(): path.read_bytes()
                for path in sorted(package.rglob("*"))
                # Compiled files a check may leave are not the harness.
                if path.is_file() and "__pycache__" not in path.relative_to(package).parts
            }
        outcome = dict(
            status=proposal.status,
            error=proposal.error,
            hypothesis=hypothesis,
            explanation=explanation,
            parent_content_sha256=record.get("parent_content_sha256", ""),
            content_sha256=record.get("content_sha256", ""),
        )
        return outcome, json.loads(json.dumps(record, default=str)), files
    finally:
        call.close()
