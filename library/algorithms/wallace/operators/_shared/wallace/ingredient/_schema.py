"""
Data schemas of the Wallace engine:
- TaskEpisodes: pooled episodes of one harness on one task.
- Commit: a node as frozen when it joined the tree.
- LineageLog: B and its tree parents up to the root of its lineage (proposal 3.2, steps 1 and 5).

Data only: this module must never import ``tree_engine``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TaskEpisodes:
    """Pooled outcome of running one harness on one task some number of times."""

    task_id: str
    episodes: int = 0
    passes: int = 0
    errors: int = 0

    @property
    def failures(self) -> int:
        return self.episodes - self.passes

    def to_state(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "episodes": self.episodes, "passes": self.passes, "errors": self.errors}

    @classmethod
    def from_state(cls, state: Mapping[str, Any], *, task_id: str | None = None) -> TaskEpisodes:
        """Read one saved record; ``task_id`` when the record is keyed by it instead of holding it."""
        return cls(
            task_id=str(state["task_id"] if task_id is None else task_id),
            episodes=int(state.get("episodes", 0) or 0),
            passes=int(state.get("passes", 0) or 0),
            errors=int(state.get("errors", 0) or 0),
        )

    def pooled_with(self, other: TaskEpisodes) -> TaskEpisodes:
        if other.task_id != self.task_id:
            raise ValueError("cannot pool episodes of two different tasks")
        return TaskEpisodes(
            task_id=self.task_id,
            episodes=self.episodes + other.episodes,
            passes=self.passes + other.passes,
            errors=self.errors + other.errors,
        )


@dataclass(frozen=True, slots=True)
class Commit:
    """Frozen result to feed into Improver Agents.

    Nothing in it changes after placement.

    ``hypothesis`` and ``explanation`` belong to the draw that made the node: the
    hypothesis is what that draw's hypothesis call found wrong with ``derived_from_id``,
    and the explanation is how the node's change tried to fix it.  ``derived_from_id``
    is not always ``parent_id``: a candidate that climbed is placed above it.
    """

    node_id: str
    parent_id: str  # placed-under node A, after placement and any climb
    harness_refs_path: str
    pass_task_ids: tuple[str, ...]
    results: tuple[TaskEpisodes, ...]
    #: The node's one diff: against ``parent_id``, or against ``derived_from_id`` for a lineage root.
    diff_path: str = ""
    #: The node the draw that made this node started from (B); "" for the seed.
    derived_from_id: str = ""
    hypothesis: str = ""
    explanation: str = ""

    @classmethod
    def freeze(
        cls,
        *,
        node_id: str,
        parent_id: str,
        harness_refs_path: str,
        pass_task_ids: Iterable[str],
        counts: Mapping[str, TaskEpisodes],
        diff_path: str = "",
        derived_from_id: str = "",
        hypothesis: str = "",
        explanation: str = "",
    ) -> Commit:
        """A node's commit: its pass set and the counts that pass set was built from."""
        return cls(
            node_id=node_id,
            parent_id=parent_id,
            harness_refs_path=harness_refs_path,
            pass_task_ids=tuple(pass_task_ids),
            results=tuple(sorted(counts.values(), key=lambda item: item.task_id)),
            diff_path=diff_path,
            derived_from_id=derived_from_id,
            hypothesis=hypothesis,
            explanation=explanation,
        )


@dataclass(frozen=True, slots=True)
class LineageLog:
    """B and its tree parents, from the root of B's lineage down to B.

    Ancestor 0 is the root of B's lineage: the seed on the main line, or the
    top node of a lineage under the Blank root.  It has no parent to diff
    against, so it is shown in full, like B.
    """

    root: Commit  # ancestor 0: full harness, no change
    between: tuple[Commit, ...]  # ancestors 1 .. n-1, in order from the root: diff only
    # ancestor n = B, the node the next candidate C is written from: C's parent
    # unless C climbs.  The same commit as ``root`` when B is the root.
    expected_parent: Commit

    @classmethod
    def from_chain(cls, chain: Sequence[Commit]) -> LineageLog:
        """Build from commits ordered root first and B last."""
        if not chain:
            raise ValueError("a lineage log needs at least one commit")
        return cls(root=chain[0], between=tuple(chain[1:-1]), expected_parent=chain[-1])

    @property
    def chain(self) -> tuple[Commit, ...]:
        """Every commit once, root first and B last."""
        if self.expected_parent.node_id == self.root.node_id:
            return (self.root,)
        return (self.root, *self.between, self.expected_parent)
