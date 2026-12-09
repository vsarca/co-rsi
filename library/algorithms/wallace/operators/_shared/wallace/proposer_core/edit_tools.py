# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The agent proposer's edit tools: drafts of items, and the calls that write them into the candidate.

An item is addressed by ``(surface, name)``, and a file of a skill by ``(surface, name, path)``,
its path in the skill's folder: the only file system the agent sees.  ``write`` takes an item's
whole new text, a new item included, as a new draft; ``edit`` makes a new draft from an earlier one
by replacing one exact piece of its text.  Each new draft is checked at once: the static checks run
on a copy of the candidate with the draft committed.  A draft never changes.  A draft made by
``edit`` cannot be edited: no two edits in a row, so a mistake is fixed in at most one edit, or the
whole text is written again.  ``commit`` writes a draft that passed into the candidate; ``remove``
removes an item; ``read`` gives an item's full text, or a draft's.

A draft is a real file of the candidate's package, next to the file it would become, named
``<that file>.draft-<id>``; ``surfaces.DRAFT_MANIFEST`` lists them.  The agent never sees those
names, only the item's virtual path.  A new skill starts with a draft of its ``SKILL.md``, which
makes the skill's folder; the skill's other files are drafted into it, and it joins the manifest
when its ``SKILL.md`` is committed.  ``CandidateEditor.finish`` saves the package with its drafts
for the record, then takes the drafts out (``clean_drafts``): their files, and the folders of new
skills whose ``SKILL.md`` was never committed.

Each item is changed once per round, by one ``commit`` or ``remove``: the agent's run is round 0,
each repair round has its own count.  Every check runs on a copy with the drafts taken out, the
candidate as it will be tested, and a ``commit`` or ``remove`` that makes any check fail is refused:
B passes every check (the seed is checked before the run, and only candidates that pass
join the tree), so the candidate always does too.

A write is all or nothing: ``apply_changes`` writes the item's file, then the manifest, so the
package is copied first and put back if any step fails.

Its agent-facing text uses prompt language, whose words can differ from the code's: see
``wallace_harness/PROMPT_TERMS.md``.
"""

from __future__ import annotations

import asyncio
import keyword
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from openjiuwen.core.foundation.tool import LocalFunction, ToolCard, tool
from openjiuwen.harness.prompts.sections import SectionName
from openjiuwen.harness.tools.filesystem import EditFileTool

from library.algorithms.wallace.operators._shared.wallace.proposer_core import liteagent_layout
from library.algorithms.wallace.operators._shared.wallace.proposer_core.apply_changes import (
    DEFAULT_SECTION_PRIORITY,
    apply_harness_changes,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import check_options
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import (
    MANIFEST,
    _read_json,
    _write_json,
    _write_text,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.prompt import render_skill
from library.algorithms.wallace.operators._shared.wallace.proposer_core.repair import (
    failed_static_checks,
    virtual_paths,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.reply import (  # noqa: PLC2701
    ChangeRules,
    HarnessChange,
    _change_name,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.static_checks import VerificationCheck
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (
    CODE_SURFACES,
    DRAFT_MANIFEST,
    FOLDERS,
    RUNTIME_SURFACE,
    HarnessFile,
    HarnessSurfaces,
    harness_files,
    manifest_list,
    read_harness_surfaces,
)

WRITE_TOOL = "write_draft"
EDIT_TOOL = "edit_draft"
COMMIT_TOOL = "commit_draft"
REMOVE_TOOL = "remove_harness_item"
READ_TOOL = "read_harness_item"

#: Prefix of the temporary folders: a write's backup copy of the package, and the copies the checks run on.
_SNAPSHOT_PREFIX = "wallace_edit_"
_SKILL_FILE = "SKILL.md"
#: A draft's file is the file it would become, with this and the draft's id after its name.
_DRAFT_SUFFIX = ".draft-"
#: One part of a new file's path in a skill: letters, digits, "_", "-" and ".", not starting with "." or "-".
_PATH_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
#: Names Windows keeps for devices, with any extension: never a file's.
_RESERVED_NAMES = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{n}" for n in range(10)), *(f"lpt{n}" for n in range(10))}
)
#: Prompt section names the solver's own system prompt uses.  A section named ``identity`` makes the
#: plugin loader refuse the harness in every episode; one named ``skills`` is silently overwritten.
_TAKEN_SECTION_NAMES = frozenset({SectionName.IDENTITY, SectionName.SKILLS})


@dataclass(frozen=True, slots=True)
class Draft:
    """One draft: the change it would make, its file in the package, and the checks it failed when drafted.

    ``edited_from`` is the draft it was edited from, for a draft the edit tool made: it cannot be edited.
    """

    id: str
    change: HarnessChange
    file: str
    failures: tuple[str, ...] = ()
    edited_from: str = ""


def _replace(text: str, old: str, new: str, *, replace_all: bool, markdown: bool) -> str:
    """``EditFileTool``'s replacement on ``text``: ``old`` must match once, or ``replace_all``.

    Raise ``LookupError`` when ``old`` is not in ``text``, ``ValueError`` on another bad call.
    """
    if old == new:
        raise ValueError("old_string and new_string are identical; no changes would be made")
    old = EditFileTool._desanitize(old)  # noqa: SLF001
    new = EditFileTool._desanitize(new)  # noqa: SLF001
    if not markdown:
        new = EditFileTool._strip_trailing_whitespace(new)  # noqa: SLF001
    match = old
    if old not in text:
        # Quote tolerance: the text may have curly quotes where old_string has straight ones, or the reverse.
        index = EditFileTool._normalize_quotes(text).find(EditFileTool._normalize_quotes(old))  # noqa: SLF001
        if index == -1:
            raise LookupError
        match = text[index : index + len(old)]
        new = EditFileTool._preserve_quote_style(old, match, new)  # noqa: SLF001
    count = text.count(match)
    if count > 1 and not replace_all:
        raise ValueError(
            f"old_string matches {count} times; give more surrounding text to make it unique, "
            "or set replace_all to replace every match"
        )
    return text.replace(match, new) if replace_all else text.replace(match, new, 1)


def _inside(root: Path, relative: str) -> Path:
    """``root / relative``, resolved; raise ``ValueError`` if it is not inside ``root``."""
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"{relative!r} is not inside the harness")
    return target


def _skill_dir(entry: Any) -> str:
    """A manifest's skill entry's folder: a plain string entry is its own folder."""
    return entry if isinstance(entry, str) else str(entry.get("dir", "") if isinstance(entry, dict) else "")


def _register_skill(package: Path, folder: str) -> None:
    """Add ``folder``, a new skill's, to the package's manifest; a LiteAgent package finds it by its ``SKILL.md``."""
    if liteagent_layout.is_liteagent(package):
        return
    manifest = _read_json(package / MANIFEST)
    manifest[FOLDERS["skill"]] = [*manifest_list(manifest, FOLDERS["skill"]), folder]
    _write_json(package / MANIFEST, manifest)


def _prune(package: Path, directory: Path) -> None:
    """Remove ``directory`` and the folders above it, up to the package, while they are empty."""
    root = package.resolve()
    while directory != root and directory.is_relative_to(root) and directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()
        directory = directory.parent


def clean_drafts(package: Path) -> list[str]:
    """Take the drafts out of ``package``: their files, and the folders of new skills the manifest does not list.

    Returns the folders removed.  A package without drafts is left as it is.
    """
    listing = package / DRAFT_MANIFEST
    if not listing.is_file():
        return []
    drafts = _read_json(listing)
    for file in drafts.get("files", []):
        path = _inside(package, file)
        path.unlink(missing_ok=True)
        _prune(package, path.parent)
    if liteagent_layout.is_liteagent(package):
        # A LiteAgent package's skills are the folders with a SKILL.md.
        registered = {
            _inside(package, f"{FOLDERS['skill']}/{path.parent.name}")
            for path in (package / FOLDERS["skill"]).glob("*/SKILL.md")
        }
    else:
        registered = {
            _inside(package, _skill_dir(entry))
            for entry in manifest_list(_read_json(package / MANIFEST), FOLDERS["skill"])
            if _skill_dir(entry)
        }
    removed = []
    for folder in drafts.get("skill_folders", []):
        path = _inside(package, folder)
        if path not in registered and path.exists():
            shutil.rmtree(path)
            removed.append(folder)
    listing.unlink()
    return removed


def _snapshot(package: Path, scratch: Path | None = None) -> Path:
    """Copy ``package`` into a new temporary folder in ``scratch`` (None: the system's); the folder is returned."""
    folder = Path(tempfile.mkdtemp(prefix=_SNAPSHOT_PREFIX, dir=scratch))
    shutil.copytree(package, folder / "package")
    return folder


def _restore(package: Path, snapshot: Path) -> None:
    """Put ``package`` back as ``_snapshot`` found it."""
    shutil.rmtree(package)
    shutil.copytree(snapshot / "package", package)


def _describe(change: HarnessChange) -> str:
    """What ``change`` does, as the replies say it: ``add file 'SKILL.md' of skill 'run_tests'``."""
    where = f" file {change.path!r} of" if change.path else ""
    return f"{change.operation}{where} {change.surface} {change.name!r}"


def _virtual_path(change: HarnessChange) -> str:
    """The item's path as ``surfaces.harness_files`` names it, which is how the agent knows it."""
    if change.surface == "prompt_section":
        return f"{FOLDERS['prompt_section']}/{change.name}.md"
    if change.surface == "skill":
        return f"{FOLDERS['skill']}/{change.name}/{change.path}"
    return f"{FOLDERS[change.surface]}/{change.name}.py"


def _render(check: VerificationCheck, role: str) -> str:
    """A failed check as the agent is told it; a failure to write the change has no name.  The package's
    ``role`` is dropped from the name: the prompts never name it (``PROMPT_TERMS.md``)."""
    if not check.name:
        return str(check.error)
    # The role is the name's second part: "tool_schema:<role>:<item>", "harness_load:<role>", "<kind>:<role>/<file>".
    # An item that happens to share the role's name keeps it.
    kind, _, rest = check.name.partition(":")
    if rest == role:
        rest = ""
    elif rest.startswith((f"{role}:", f"{role}/")):
        rest = rest[len(role) + 1 :]
    return f"{kind}:{rest}: {check.error}" if rest else f"{kind}: {check.error}"


def _check_name_part(part: str, what: str) -> None:
    """Raise ``ValueError`` unless ``part`` is safe as one part of a file's path on every system."""
    if not _PATH_PART.fullmatch(part) or part.endswith(".") or _DRAFT_SUFFIX in part:
        raise ValueError(
            f"{what} {part!r} may hold only letters, digits, '_', '-' and '.', must start with a letter, "
            "a digit or '_', and must not end with '.'"
        )
    if part.split(".")[0].lower() in _RESERVED_NAMES:
        raise ValueError(f"{what} {part!r} is a name Windows keeps for a device")


class CandidateEditor:
    """The candidate package one draw's agent edits, its drafts, and the calls written so far.

    The calls run one at a time, in a worker thread.  ``config.max_item_chars`` bounds the text one
    draft gives.  ``role`` is the package's role, which the static checks name.  ``round`` is the
    round the calls belong to: 0 for the proposer session's first round, then each repair round's number.
    ``repair_rounds`` says whether repair rounds can follow it; the tools mention them only then.  ``scratch``
    is the folder for the temporary copies of the package (None: the system's temporary folder); the
    copies are removed when done, but a process killed meanwhile leaves them there for its owner to clear.
    """

    def __init__(
        self,
        package: Path,
        surfaces: HarnessSurfaces,
        *,
        config: ChangeRules,
        known_task_ids: set[str],
        role: str,
        scratch: Path | None = None,
        repair_rounds: bool = False,
    ) -> None:
        self.package = package
        self.repair_rounds = repair_rounds
        self.scratch = scratch
        self.surfaces = surfaces
        self.config = config
        self.known_task_ids = known_task_ids
        self.role = role
        self.round = 0
        #: Every call written, in order, with the agent's explanation of it: what the record keeps.
        self.edits: list[dict[str, Any]] = []
        #: The calls ``finish`` dropped: the files of new skills whose ``SKILL.md`` was never committed.
        self.dropped: list[dict[str, Any]] = []
        #: Every draft, by its id, in order.
        self.drafts: dict[str, Draft] = {}
        # The folders of new skills that drafts made, package-relative.
        self._skill_folders: list[str] = []
        self._lock = asyncio.Lock()

    def changed_items(self) -> list[tuple[str, str]]:
        """The items changed so far, ``(surface, name)``, each once, in the order first changed."""
        return list(dict.fromkeys((edit["surface"], edit["name"]) for edit in self.edits))

    def changed_rail_files(self) -> list[str]:
        """The package files of the rails changed so far and still there; they get the rail contract check."""
        return self._rail_files(self.surfaces, self.changed_items())

    def current_changes(self) -> list[tuple[str, str, str | None]]:
        """Each changed item as it is now, ``(surface, name, text)``; ``text`` is None for a removed item.

        A new skill whose ``SKILL.md`` is not committed yet is not in the candidate: it is left out.
        """
        changes: list[tuple[str, str, str | None]] = []
        for surface, name in self.changed_items():
            if name in self.surfaces.names(surface):
                changes.append((surface, name, self.read(surface, name)))
            elif self._last_operation(surface, name) == "remove":
                changes.append((surface, name, None))
        return changes

    def draft_records(self) -> list[dict[str, Any]]:
        """Every draft, in order, without its text: what the record keeps of them."""
        return [
            {
                "draft": draft.id,
                "operation": draft.change.operation,
                "surface": draft.change.surface,
                "name": draft.change.name,
                "path": draft.change.path,
                "file": draft.file,
                "chars": len(draft.change.text),
                "failures": list(draft.failures),
                "edited_from": draft.edited_from,
            }
            for draft in self.drafts.values()
        ]

    def failed_checks(self) -> list[VerificationCheck]:
        """The checks the candidate fails as it will be tested, without its drafts; runs in a worker thread."""
        return self._check(None)

    def finish(self, saved: Path) -> None:
        """Save the package with its drafts to ``saved``, then take the drafts out of it; runs in a worker thread.

        Calls to a new skill whose ``SKILL.md`` was never committed go with its folder: they move from
        ``edits`` to ``dropped``.
        """
        if not (self.package / DRAFT_MANIFEST).is_file():
            return
        if saved.exists():
            shutil.rmtree(saved)
        shutil.copytree(self.package, saved, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        removed = {PurePosixPath(folder).name for folder in clean_drafts(self.package)}
        self.surfaces = read_harness_surfaces(self.package)
        self.dropped = [edit for edit in self.edits if edit["surface"] == "skill" and edit["name"] in removed]
        self.edits = [edit for edit in self.edits if edit not in self.dropped]

    # -- the calls ------------------------------------------------------------------

    async def write(self, raw: dict[str, Any]) -> str:
        """Write an item's whole new text as a draft, and check the candidate as it would be with it."""
        async with self._lock:
            text = str(raw.get("text") or "")
            try:
                self._check_length(text, "text")
            except ValueError as exc:
                return f"Not drafted: {exc}"
            return await self._new_draft(raw, text)

    async def edit(self, raw: dict[str, Any]) -> str:
        """Make a new draft from an earlier one, with one exact piece of its text replaced.

        The earlier draft must not have been made by an edit itself: no two edits in a row.
        """
        async with self._lock:
            try:
                key = str(raw.get("draft") or "").strip()
                source = self._find_draft(key)
                if source.edited_from:
                    raise ValueError(
                        f"draft {key} was made by {EDIT_TOOL} (from draft {source.edited_from}), and a draft made "
                        f"by {EDIT_TOOL} cannot be edited again: no two edits in a row. Write the whole text with "
                        f"{WRITE_TOOL}, or edit draft {source.edited_from}"
                    )
                new_string = str(raw.get("new_string") or "")
                self._check_length(new_string, "new_string")
                old_string = str(raw.get("old_string") or "")
                if not old_string:
                    raise ValueError(f"old_string is empty; write a whole new text with {WRITE_TOOL}")
                change = source.change
                markdown = change.surface == "prompt_section" or change.path.lower().endswith((".md", ".mdx"))
                try:
                    text = _replace(
                        change.text, old_string, new_string, replace_all=bool(raw.get("replace_all")), markdown=markdown
                    )
                except LookupError:
                    raise ValueError(
                        f"old_string is not in draft {key}; give its exact text (read it with {READ_TOOL}, draft {key})"
                    ) from None
            except ValueError as exc:
                return f"Not drafted: {exc}"
            # A section the draft added may have been committed since: then it keeps the priority it got.
            new = change.name not in self.surfaces.names(change.surface)
            address = {
                "surface": change.surface,
                "name": change.name,
                "path": change.path,
                "priority": change.priority if new else None,
            }
            return await self._new_draft(address, text, edited_from=key)

    async def commit(self, raw: dict[str, Any]) -> str:
        """Write a draft that passed its checks into the candidate."""
        async with self._lock:
            try:
                self._check_explanation(raw)
                key = str(raw.get("draft") or "").strip()
                draft = self._find_draft(key)
                if draft.failures:
                    raise ValueError(
                        f"draft {key} fails its checks; fix it with {EDIT_TOOL} or {WRITE_TOOL}, then commit the "
                        "new draft"
                    )
                change = draft.change
                self._check_unchanged(change.surface, change.name, change.path)
            except ValueError as exc:
                return f"Not committed: {exc}"
            fields: dict[str, Any] = {"draft": draft.id, "text": change.text}
            if change.priority is not None:
                fields["priority"] = change.priority
            return await self._write(COMMIT_TOOL, change, raw, fields)

    async def remove(self, raw: dict[str, Any]) -> str:
        """Remove an item, or one file of a skill other than its ``SKILL.md``."""
        async with self._lock:
            try:
                self._check_explanation(raw)
                surface, name, path = self._address(raw, existing=True, path_required=False)
                if path == _SKILL_FILE:
                    raise ValueError(f"a skill needs its {_SKILL_FILE}; leave path empty to remove the whole skill")
                skill = self.surfaces.skill(name) if path else None
                if skill is not None and path not in skill.files and path not in skill.other_files:
                    raise ValueError(f"skill {name!r} has no file {path!r}")
                self._check_unchanged(surface, name, path)
            except ValueError as exc:
                return f"Not removed: {exc}"
            change = HarnessChange(surface=surface, operation="remove", name=name, path=path)
            return await self._write(REMOVE_TOOL, change, raw, {})

    def read(self, surface: str = "", name: str = "", path: str = "", draft: str = "") -> str:
        """The full current text of one item of the candidate, of one file of a skill, or of a draft.

        A skill without ``path`` is all its files, each under its path.  An empty ``name`` lists the
        surface's items.  ``draft``, a draft's id, reads that draft instead.
        """
        if draft.strip():
            found = self.drafts.get(draft.strip())
            if found is None:
                return f"No draft {draft.strip()!r}; the drafts are: {', '.join(self.drafts) or 'none'}."
            return f"Draft {found.id} ({_describe(found.change)}, {_virtual_path(found.change)}):\n{found.change.text}"
        if surface not in self.config.surfaces:
            return f"No surface {surface!r}; the surfaces are: {', '.join(self.config.surfaces)}."
        if not name:
            names = self.surfaces.names(surface)
            if not names:
                return f"The candidate has no {surface}."
            return f"The candidate's {surface} items: {', '.join(names)}."
        try:
            if surface == "skill" and not path:
                return render_skill(self.surfaces.skill(name))
            return self._text(surface, name, path)
        except (KeyError, ValueError) as exc:
            return f"Not found: {exc.args[0]}"

    # -- internals --------------------------------------------------------------------

    def _find_draft(self, key: str) -> Draft:
        draft = self.drafts.get(key)
        if draft is None:
            raise ValueError(f"there is no draft {key!r}; the drafts are: {', '.join(self.drafts) or 'none'}")
        return draft

    async def _new_draft(self, raw: dict[str, Any], text: str, *, edited_from: str = "") -> str:
        """Check ``raw``'s address, then store ``text`` as a new draft and check it; the reply.  Runs under the lock."""
        try:
            surface, name, path = self._address(raw, existing=False)
            self._check_unchanged(surface, name, path)
            if not text.strip():
                raise ValueError(f"text is empty; remove an item with {REMOVE_TOOL}")
            operation = "modify" if name in self.surfaces.names(surface) else "add"
            if surface == "skill" and operation == "add" and not self._drafted_skill(name):
                if path != _SKILL_FILE:
                    raise ValueError(
                        f"skill {name!r} does not exist; a new skill starts with a draft of its {_SKILL_FILE}"
                    )
                if (self.package / FOLDERS["skill"] / name).exists():
                    raise ValueError(f"the harness already has a folder skills/{name}; give the skill another name")
            if surface == "skill" and operation == "modify" and path in self.surfaces.skill(name).other_files:
                raise ValueError(f"file {path!r} of skill {name!r} is not text: it cannot be written")
            priority = raw.get("priority")
            if priority is not None:
                if surface != "prompt_section" or operation != "add":
                    raise ValueError("priority is given only when a new prompt section is drafted")
                try:
                    priority = int(priority)
                except (TypeError, ValueError):
                    raise ValueError(f"priority {priority!r} must be a whole number") from None
        except ValueError as exc:
            return f"Not drafted: {exc}"
        change = HarnessChange(surface=surface, operation=operation, name=name, text=text, path=path, priority=priority)
        for earlier in self.drafts.values():
            if earlier.change == change:
                return f"Not drafted: this text is draft {earlier.id} again. {self._verdict(earlier)}"
        draft_id = f"d{len(self.drafts) + 1}"
        file = self._draft_file(draft_id, change)
        try:
            await asyncio.to_thread(self._store, file, change)
        except (OSError, ValueError) as exc:
            stored = HarnessFile(_virtual_path(change), file, "")
            return f"Not drafted: {self._virtual(str(exc), self.package, extra=(stored,))}"
        failures = await asyncio.to_thread(self._check, change)
        draft = Draft(
            id=draft_id,
            change=change,
            file=file,
            failures=tuple(_render(check, self.role) for check in failures),
            edited_from=edited_from,
        )
        self.drafts[draft_id] = draft
        return self._verdict(draft)

    @staticmethod
    def _check_explanation(raw: dict[str, Any]) -> None:
        if not str(raw.get("explanation") or "").strip():
            raise ValueError("explanation is empty; say why you make this change")

    def _address(self, raw: dict[str, Any], *, existing: bool, path_required: bool = True) -> tuple[str, str, str]:
        """The call's ``(surface, name, path)``; ``path`` is a skill's only.  Raise ``ValueError`` on a bad one.

        With ``existing``, the item must be the candidate's; otherwise it may be new.  A new item's
        name and a new file's path become paths in the package, so each part must be safe as one.
        """
        surface = str(raw.get("surface") or "").strip()
        if surface not in self.config.surfaces:
            raise ValueError(f"surface {surface!r} is not allowed; allowed: {list(self.config.surfaces)}")
        names = self.surfaces.names(surface)
        is_class = surface in CODE_SURFACES
        number = len(self.edits) + 1
        adding = False
        try:
            name = _change_name(raw.get("name"), operation="modify", existing=names, number=number, is_class=is_class)
        except ValueError:
            if existing:
                raise
            adding = True
        if adding:
            name = _change_name(raw.get("name"), operation="add", existing=names, number=number, is_class=is_class)
            if is_class and (not name.isidentifier() or keyword.iskeyword(name)):
                if liteagent_layout.is_liteagent(self.package):
                    raise ValueError(
                        f"name {name!r} must be a Python module name: a tool or rail file is named by its module"
                    )
                raise ValueError(f"name {name!r} must be a Python class name: a tool or rail is named by its class")
            if surface == RUNTIME_SURFACE and (not name.isidentifier() or keyword.iskeyword(name)):
                raise ValueError(f"name {name!r} must be a Python module name: a runtime module is named by its module")
            _check_name_part(name, "name")
            if surface == "prompt_section" and name in _TAKEN_SECTION_NAMES:
                raise ValueError(f"name {name!r}: the agent's own system prompt already uses that name; choose another")
        path = ""
        if surface == "skill":
            path = str(raw.get("path") or "").strip()
            if path_required and not path:
                raise ValueError(f"a skill's file needs its path in the skill's folder, such as {_SKILL_FILE}")
            outside = "\\" in path or path.startswith("/") or ".." in PurePosixPath(path).parts
            if path and outside:
                raise ValueError(f"path {path!r} must be a relative path inside the skill's folder")
            path = PurePosixPath(path).as_posix() if path else ""
            known = self.surfaces.skill(name) if name in names else None
            unknown = known is None or (path not in known.files and path not in known.other_files)
            if path and unknown:
                for part in path.split("/"):
                    _check_name_part(part, "each part of a path, here")
        return surface, name, path

    def _check_unchanged(self, surface: str, name: str, path: str) -> None:
        """Raise ``ValueError`` if the item was already changed in this round.

        A skill's files are items of their own; removing a whole skill (no ``path``) changes all of them.
        """
        for edit in self.edits:
            if edit["round"] != self.round or (edit["surface"], edit["name"]) != (surface, name):
                continue
            if surface == "skill" and path:
                if edit["path"] and edit["path"] != path:
                    continue
            what = f"file {path!r} of {surface} {name!r}" if path else f"{surface} {name!r}"
            if self.round == 0:
                raise ValueError(f"{what} was already changed, and each item is changed once")
            raise ValueError(f"{what} was already changed in this repair round, and each item is changed once in it")

    def _last_operation(self, surface: str, name: str) -> str:
        operations = [edit["operation"] for edit in self.edits if (edit["surface"], edit["name"]) == (surface, name)]
        return operations[-1] if operations else ""

    def _drafted_skill(self, name: str) -> str:
        """The folder of ``name`` if it is a new skill that drafts made and the manifest does not list yet, else ""."""
        folder = f"{FOLDERS['skill']}/{name}"
        return folder if folder in self._skill_folders and name not in self.surfaces.names("skill") else ""

    def _text(self, surface: str, name: str, path: str) -> str:
        """The current text of an item, or of a file of a skill; raise ``ValueError`` if there is none."""
        if surface == "prompt_section":
            return self.surfaces.section(name).text
        if surface in CODE_SURFACES or surface == RUNTIME_SURFACE:
            return self.surfaces.code_item(surface, name).text
        skill = self.surfaces.skill(name)
        if path in skill.other_files:
            raise ValueError(f"file {path!r} of skill {name!r} is not text: it cannot be read or edited")
        if path not in skill.files:
            raise ValueError(f"skill {name!r} has no file {path!r}; its files are: {', '.join(skill.files)}")
        return skill.files[path]

    def _check_length(self, text: str, field: str) -> None:
        if len(text) > self.config.max_item_chars:
            raise ValueError(
                f"{field} has {len(text)} characters; one draft may give at most {self.config.max_item_chars}"
            )

    @staticmethod
    def _rail_files(surfaces: HarnessSurfaces, changed: list[tuple[str, str]]) -> list[str]:
        return [
            surfaces.code_item("rail", name).file
            for surface, name in dict.fromkeys(changed)
            if surface == "rail" and name in surfaces.names("rail")
        ]

    def _virtual(
        self,
        text: str,
        root: Path,
        surfaces: HarnessSurfaces | None = None,
        extra: tuple[HarnessFile, ...] = (),
    ) -> str:
        """``text`` with every path of the package at ``root`` as the agent knows it: drafts' files included."""
        drafts = [HarnessFile(_virtual_path(draft.change), draft.file, "") for draft in self.drafts.values()]
        return virtual_paths(text, root, [*harness_files(surfaces or self.surfaces), *drafts, *extra])

    def _verdict(self, draft: Draft) -> str:
        """The reply about ``draft``, from the write or edit tool."""
        made = f", edited from draft {draft.edited_from}" if draft.edited_from else ""
        head = f"Draft {draft.id} ({_describe(draft.change)}{made})"
        if not draft.failures:
            return f"{head} passes the checks. Commit it with {COMMIT_TOOL} when it is final."
        failures = "\n".join(f"- {failure}" for failure in draft.failures)
        if draft.edited_from:
            fix = (
                f"It was made by {EDIT_TOOL}, so it cannot be edited again: write the whole text with {WRITE_TOOL}, "
                f"or edit draft {draft.edited_from}"
            )
        else:
            fix = f"Fix them with {EDIT_TOOL} on this draft, or write the whole text again with {WRITE_TOOL}"
        return f"{head} fails these checks, so it cannot be committed. {fix}:\n{failures}"

    def _draft_file(self, draft_id: str, change: HarnessChange) -> str:
        """The package-relative file of a draft: the file the change would write, with the draft's suffix."""
        if change.surface == "skill":
            known = change.operation == "modify"
            directory = self.surfaces.skill(change.name).directory if known else f"{FOLDERS['skill']}/{change.name}"
            target = f"{directory}/{change.path}"
        elif change.operation == "modify":
            item = self.surfaces.section(change.name) if change.surface == "prompt_section" else None
            target = item.file if item else self.surfaces.code_item(change.surface, change.name).file
        else:
            extension = ".md" if change.surface == "prompt_section" else ".py"
            target = f"{FOLDERS[change.surface]}/{change.name}{extension}"
        return f"{target}{_DRAFT_SUFFIX}{draft_id}"

    def _store(self, file: str, change: HarnessChange) -> None:
        """Write a draft's ``file``, package-relative, and list it.  Runs in a worker thread."""
        target = _inside(self.package, file)
        if change.surface == "skill" and change.operation == "add":
            folder = f"{FOLDERS['skill']}/{change.name}"
            if folder not in self._skill_folders:
                self._skill_folders.append(folder)
        # Listed before it is written: a file half written is still taken out.
        listed = [*(draft.file for draft in self.drafts.values()), file]
        _write_json(self.package / DRAFT_MANIFEST, {"files": listed, "skill_folders": self._skill_folders})
        _write_text(target, change.text)

    def _commit_into(self, package: Path, change: HarnessChange) -> None:
        """Write ``change`` into ``package``, the candidate or a copy of it, as a commit or remove does.

        A file of a new skill drafts made goes into its folder; its ``SKILL.md`` also lists the folder
        in the manifest, which makes it a skill of the harness.
        """
        folder = self._drafted_skill(change.name) if change.surface == "skill" else ""
        if not folder:
            apply_harness_changes(package, self.surfaces, (change,))
            return
        _write_text(_inside(package, f"{folder}/{change.path}"), change.text)
        if change.path == _SKILL_FILE:
            _register_skill(package, folder)

    def _skill_md_draft(self, name: str) -> str:
        """The text of the last draft of a new skill's ``SKILL.md``, the last that passed if one did."""
        drafts = [
            draft
            for draft in self.drafts.values()
            if (draft.change.surface, draft.change.name, draft.change.path) == ("skill", name, _SKILL_FILE)
        ]
        return ([draft for draft in drafts if not draft.failures] or drafts)[-1].change.text

    def _check(self, change: HarnessChange | None) -> list[VerificationCheck]:
        """The checks that fail on the candidate with ``change`` committed (None: as it is), without its drafts.

        They run on a copy, as the candidate will be tested.  A file of a new skill whose ``SKILL.md``
        is not committed yet is checked in the skill, with its last ``SKILL.md`` draft.  The failures
        name the harness as the agent knows it.  Runs in a worker thread.
        """
        if self.scratch is not None:
            self.scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=_SNAPSHOT_PREFIX, dir=self.scratch, ignore_cleanup_errors=True
        ) as folder:
            # The copy keeps the package's folder name, which the loader reads the plugin's id from.  Resolved:
            # the loader resolves the paths it gives, and a temporary folder may be named in short form on Windows.
            copy = Path(folder).resolve() / self.package.name
            shutil.copytree(self.package, copy)
            try:
                if change is not None:
                    self._commit_into(copy, change)
                    skill = self._drafted_skill(change.name) if change.surface == "skill" else ""
                    if skill and change.path != _SKILL_FILE:
                        skill_md = _inside(copy, f"{skill}/{_SKILL_FILE}")
                        if not skill_md.exists():
                            _write_text(skill_md, self._skill_md_draft(change.name))
                        _register_skill(copy, skill)
                clean_drafts(copy)
                surfaces = read_harness_surfaces(copy)
            except (OSError, ValueError, KeyError) as exc:
                return [VerificationCheck(name="", status="failed", error=self._virtual(str(exc), copy))]
            changed = [*self.changed_items(), *([(change.surface, change.name)] if change else [])]
            return [
                VerificationCheck(
                    name=self._virtual(check.name, copy, surfaces),
                    status=check.status,
                    error=self._virtual(str(check.error or ""), copy, surfaces),
                )
                for check in failed_static_checks(
                    self.role,
                    copy,
                    self._rail_files(surfaces, changed),
                    # Passed only when set: without them, the call is the one it always was.
                    **check_options(self.config),
                )
            ]

    async def _write(self, tool_name: str, change: HarnessChange, raw: dict[str, Any], fields: dict[str, Any]) -> str:
        """Check one call on a copy, then write it into the package and record it; the tool's reply.

        Runs under the lock.
        """
        done, refused = ("Committed", "Not committed") if tool_name == COMMIT_TOOL else ("Removed", "Not removed")
        failed = await asyncio.to_thread(self._check, change)
        if failed:
            if not failed[0].name:
                return f"{refused}: {failed[0].error}"
            lines = "\n".join(f"- {_render(check, self.role)}" for check in failed)
            return f"{refused}: with this change the candidate fails these checks:\n{lines}"
        if self.scratch is not None:
            await asyncio.to_thread(self.scratch.mkdir, parents=True, exist_ok=True)
        snapshot = await asyncio.to_thread(_snapshot, self.package, self.scratch)
        try:
            try:
                await asyncio.to_thread(self._commit_into, self.package, change)
                surfaces = await asyncio.to_thread(read_harness_surfaces, self.package)
            except (OSError, ValueError, KeyError) as exc:
                # The write may have gone part of the way: put the package back.
                await asyncio.to_thread(_restore, self.package, snapshot)
                return f"{refused}: {self._virtual(str(exc), self.package)}"
            except BaseException:
                # Anything else, a cancellation included, also leaves the package as it was.
                _restore(self.package, snapshot)
                raise
        finally:
            await asyncio.to_thread(shutil.rmtree, snapshot, ignore_errors=True)
        self.surfaces = surfaces

        raw_targets = raw.get("target_task_ids") or []
        raw_targets = raw_targets if isinstance(raw_targets, list) else [raw_targets]
        targets = list(dict.fromkeys(str(value).strip() for value in raw_targets if str(value).strip()))
        dropped = [task_id for task_id in targets if task_id not in self.known_task_ids]
        self.edits.append(
            {
                "tool": tool_name,
                "round": self.round,
                "operation": change.operation,
                "surface": change.surface,
                "name": change.name,
                "path": change.path,
                **fields,
                "target_task_ids": [task_id for task_id in targets if task_id in self.known_task_ids],
                "explanation": str(raw["explanation"]).strip(),
            }
        )
        text = f"{done}: {_describe(change)}."
        if change.surface == "skill" and self._drafted_skill(change.name):
            text += f" The skill joins the candidate when its {_SKILL_FILE} is committed."
        if dropped:
            text += f" These target_task_ids are not tasks and were dropped: {', '.join(dropped)}."
        return text

    def tools(self) -> list[LocalFunction]:
        """The five tools: write, edit and commit a draft, remove an item, and read."""
        surfaces = list(self.config.surfaces)
        limit = self.config.max_item_chars
        address = {
            "surface": {"type": "string", "enum": surfaces},
            "name": {
                "type": "string",
                "description": (
                    "The item's name; for a tool or rail, its file's module name (tools/<name>.py, rails/<name>.py)."
                    if liteagent_layout.is_liteagent(self.package)
                    else "The item's name; for a tool or rail, the class the file defines."
                ),
            },
            "path": {
                "type": "string",
                "description": f"Skills only: the file's path in the skill's folder, such as {_SKILL_FILE}.",
            },
        }
        reasons = {
            "target_task_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "The focus tasks this change is meant to improve.",
            },
            "explanation": {
                "type": "string",
                "description": (
                    "Why you make this change, the failure it answers and the evidence it rests on (a digest or "
                    "a research report), and what it should make the agent do differently. Later proposers "
                    "learn from it why the change was made."
                ),
            },
        }
        once = (
            f"Each item is changed once{' (a repair round counts its own)' if self.repair_rounds else ''}, "
            f"by one {COMMIT_TOOL} or "
            f"{REMOVE_TOOL}: do it only when the change is final. The reply says what was done, or why not."
        )
        checked = (
            "The new draft changes nothing in the candidate. It is checked at once, with the static checks the "
            "candidate gets, and the reply gives its id and each check it fails. Get it right the first time: "
            "fixing a draft is for real mistakes, not for trying variants."
        )

        @tool(
            card=ToolCard(
                name=WRITE_TOOL,
                description=(
                    "Write a draft of the whole text of an item of the candidate harness: a new item, or a full "
                    f"rewrite of one. For a tool or rail that is the whole Python file. The text has at most {limit} "
                    f"characters. {checked} A new skill starts with a draft of its {_SKILL_FILE}; then its files and "
                    f"its {_SKILL_FILE} can be drafted and committed in any order."
                ),
                input_params={
                    "type": "object",
                    "properties": {
                        **address,
                        "text": {"type": "string", "description": "The full text."},
                        "priority": {
                            "type": "integer",
                            "description": (
                                "The prompt_section surface only, and only for a new section: its place in the agent's "
                                f"system prompt, lowest first. A new section gets {DEFAULT_SECTION_PRIORITY} if "
                                f"not given."
                            ),
                        },
                    },
                    "required": ["surface", "name", "text"],
                },
                parallel_safe=False,
            )
        )
        async def write_draft(**kwargs: Any) -> str:
            return await self.write(kwargs)

        @tool(
            card=ToolCard(
                name=EDIT_TOOL,
                description=(
                    "Make a new draft from an earlier draft by replacing one exact piece of its text. old_string must "
                    "match the earlier draft's text exactly, once, unless replace_all is set; new_string has at most "
                    f"{limit} characters. A draft made by {EDIT_TOOL} cannot be edited: no two edits in a row. To fix "
                    f"an edited draft, write the whole text with {WRITE_TOOL}, or edit the draft it was made from. "
                    f"{checked}"
                ),
                input_params={
                    "type": "object",
                    "properties": {
                        "draft": {
                            "type": "string",
                            "description": f"The id of the draft to edit, such as d1; not one {EDIT_TOOL} made.",
                        },
                        "old_string": {"type": "string", "description": "The exact text of the draft to replace."},
                        "new_string": {"type": "string", "description": "The text to put in its place."},
                        "replace_all": {"type": "boolean", "description": "Replace every match of old_string."},
                    },
                    "required": ["draft", "old_string", "new_string"],
                },
                parallel_safe=False,
            )
        )
        async def edit_draft(**kwargs: Any) -> str:
            return await self.edit(kwargs)

        @tool(
            card=ToolCard(
                name=COMMIT_TOOL,
                description=f"Commit a draft that passed its checks: write it into the candidate harness. {once}",
                input_params={
                    "type": "object",
                    "properties": {
                        "draft": {"type": "string", "description": "The draft's id, such as d1."},
                        **reasons,
                    },
                    "required": ["draft", "explanation"],
                },
                parallel_safe=False,
            )
        )
        async def commit_draft(**kwargs: Any) -> str:
            return await self.commit(kwargs)

        @tool(
            card=ToolCard(
                name=REMOVE_TOOL,
                description=(
                    "Remove an item of the candidate harness, or one file of a skill other than its "
                    f"{_SKILL_FILE} (leave path empty to remove the whole skill). {once}"
                ),
                input_params={
                    "type": "object",
                    "properties": {**address, **reasons},
                    "required": ["surface", "name", "explanation"],
                },
                parallel_safe=False,
            )
        )
        async def remove_harness_item(**kwargs: Any) -> str:
            return await self.remove(kwargs)

        @tool(
            name=READ_TOOL,
            description=(
                "Read the full current text of an item of the candidate harness, with your changes so far; "
                "a skill gives all its files unless path names one. Leave name empty to list a surface's items. "
                "Give draft, a draft's id, to read that draft instead. Read only text you do not have: an item "
                "your instructions cut, or a draft no longer in your context. Never read back a draft or a change "
                "you just made: you wrote its text, and the reply already said what was done."
            ),
            input_params={
                "type": "object",
                "properties": {
                    **address,
                    "name": {"type": "string", "description": "Empty to list the items."},
                    "draft": {"type": "string", "description": "A draft's id, such as d1, to read that draft."},
                },
                "required": [],
            },
        )
        async def read_harness_item(
            surface: str | None = "", name: str | None = "", path: str | None = "", draft: str | None = ""
        ) -> str:
            # The framework gives None for an argument the call leaves out.
            return self.read(surface or "", name or "", path or "", draft or "")

        return [write_draft, edit_draft, commit_draft, remove_harness_item, read_harness_item]
