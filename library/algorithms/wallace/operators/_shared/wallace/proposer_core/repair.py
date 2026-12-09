# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The agent proposer's repair: the static checks of a finished candidate, and the message that sends the agent back.

The checks are ``helper.candidate_static_checks``.  Their failures go back to the agent that wrote
the candidate, in its own session, with the failed checks, the package's files and the contents of
the files the checks point at.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import candidate_static_checks
from library.algorithms.wallace.operators._shared.wallace.proposer_core.static_checks import VerificationCheck
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (
    HarnessFile,
    harness_files,
    read_harness_surfaces,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts import agent_prompt


def failed_static_checks(
    role: str, package: Path, rail_files: Sequence[str] = (), *, unsafe_code: bool = False, liteagent_check: str = ""
) -> list[VerificationCheck]:
    """The static checks of ``package`` that fail: the checks ``helper._static_check_failures`` reports.

    ``rail_files`` are the rails the candidate added or changed; they get the runtime-contract check too.
    ``unsafe_code`` is ``agent_proposer.unsafe_code``.
    """
    return candidate_static_checks(role, package, rail_files, unsafe_code=unsafe_code, liteagent_check=liteagent_check)


#: What a path to the package itself becomes in a text for the agent.
_PACKAGE_ROOT = "the harness"


def virtual_paths(text: str, package: Path, harness: Sequence[HarnessFile]) -> str:
    """``text`` with every path of ``package`` the agent should not see replaced: ``harness``'s files by their
    virtual paths, absolute or package-relative, with either separator; then the package's own path.

    The agent knows the harness by its virtual files, not by the package's own layout or where it is.
    """
    root = package.resolve()
    for file in sorted(harness, key=lambda file: len(file.real), reverse=True):
        absolute = root / file.real
        for form in (str(absolute), absolute.as_posix(), file.real, file.real.replace("/", "\\")):
            text = text.replace(form, file.path)
    for form in sorted({str(root), root.as_posix(), str(package), package.as_posix()}, key=len, reverse=True):
        text = text.replace(form, _PACKAGE_ROOT)
    return text


def render_check_failures(checks: list[VerificationCheck]) -> list[str]:
    """``name: error`` for each failed check, the form ``record.json`` keeps."""
    return [f"{check.name}: {check.error}" for check in checks]


#: The repair message lists at most this many failed checks, each error cut to this many characters.
_SUMMARY_CHECKS = 12
_SUMMARY_ERROR_CHARS = 500


def _summarize(checks: list[VerificationCheck]) -> str:
    """The failed checks as the repair message lists them: ``- name: status | error``, one per line."""
    lines = []
    for check in checks[:_SUMMARY_CHECKS]:
        error = check.error.replace("\r", " ").strip()
        if len(error) > _SUMMARY_ERROR_CHARS:
            error = f"{error[: _SUMMARY_ERROR_CHARS - 3].rstrip()}..."
        lines.append(f"- {check.name}: {check.status}" + (f" | {error}" if error else ""))
    if len(checks) > _SUMMARY_CHECKS:
        lines.append(f"- ... {len(checks) - _SUMMARY_CHECKS} more failed checks omitted")
    return "\n".join(lines) or "- no failed checks"


def render_repair_message(
    package: Path,
    checks: list[VerificationCheck],
    *,
    round_number: int,
    max_rounds: int,
    max_iterations: int,
    surfaces: Sequence[str],
) -> str:
    """The user message of one repair round: the failed ``checks`` of ``package`` and the files they point at.

    ``surfaces`` are the kinds of item the agent can edit, named in the message.
    """
    # The checks' paths are translated, and the files they name are shown from the items.
    harness = harness_files(read_harness_surfaces(package))
    summary = virtual_paths(_summarize(checks), package, harness)
    files = "\n".join(f"- {file.path}" for file in harness) or "- no files found"
    file_context = (
        "\n\n".join(f"### {file.path}\n\n```text\n{file.text}\n```" for file in harness if file.path in summary)
        or "No failed check pointed to a harness file."
    )
    return agent_prompt.REPAIR_MESSAGE.format(
        round=round_number,
        max_rounds=max_rounds,
        max_iterations=max_iterations,
        surfaces=", ".join(f"{surface.replace('_', ' ')}s" for surface in surfaces),
        failed_summary=summary,
        files=files,
        file_context=file_context,
    )
