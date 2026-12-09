# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A Wallace run's state as content-addressed blocks, so that each search decision commits little.

The orchestrator commits its whole state at every search decision (``orchestrator``), and a run has thousands: one
for each set of episodes that ends.  Most of the state changes slowly (the tree, the counts of every placed harness)
or a little at a time (a measurement's tasks, the episode queue).  ``Blocks.pack`` cuts every list and mapping into
blocks of at most ``BLOCK`` items, in a tree of blocks for a long one, and records each block of more than ``INLINE``
bytes once, under its digest (``wallace:block:<sha256>``), leaving the digest in its place.  A block that did not
change is the record already there, so a decision commits what changed and the few blocks above it.
``Blocks.unpack`` reads a packed state back.

A mapping is kept as its list of ``[key, value]`` pairs: the journal saves a record's mappings with their keys sorted,
and Wallace's mappings are in an order of their own (draws, episodes, tasks).  A list is cut from its start, so a list
that grows at its end (or a mapping that gains keys) leaves its earlier blocks as they were.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

#: Items in a block.
BLOCK = 64
#: A block of more than this many bytes of JSON is recorded on its own; a smaller one stays in its parent.
INLINE = 1024
#: The key of a block's marker: ``{MARK: ["ref", digest]}``, ``{MARK: ["pairs", [[key, value], ...]]}`` (a mapping, or
#: one block of a long one) or ``{MARK: ["concat", [block, ...]]}`` (the blocks of a long list or mapping, in order).
MARK = "$wallace-block"


class Blocks:
    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        #: Digests recorded (or read) in this process: a block already recorded is not recorded again.
        self._known: set[str] = set()

    def pack(self, value: Any) -> Any:
        if isinstance(value, dict):
            pairs = [[key, self.pack(item)] for key, item in value.items()]
            if len(pairs) <= BLOCK:
                return self._seal({MARK: ["pairs", pairs]})
            return self._tree(
                [self._seal({MARK: ["pairs", pairs[at : at + BLOCK]]}) for at in range(0, len(pairs), BLOCK)]
            )
        if isinstance(value, (list, tuple)):
            items = [self.pack(item) for item in value]
            if len(items) <= BLOCK:
                return self._seal(items)
            return self._tree([self._seal(items[at : at + BLOCK]) for at in range(0, len(items), BLOCK)])
        return value

    def unpack(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self.unpack(item) for item in value]
        if not isinstance(value, dict):
            return value
        kind, payload = value[MARK]
        if kind == "ref":
            record = self.runtime.load_record(f"wallace:block:{payload}")
            if record is None:
                raise ValueError(f"A Wallace state block is missing: {payload}")
            self._known.add(payload)
            return self.unpack(record["value"])
        if kind == "pairs":
            return {key: self.unpack(item) for key, item in payload}
        parts = [self.unpack(part) for part in payload]
        if parts and isinstance(parts[0], dict):
            return {key: item for part in parts for key, item in part.items()}
        return [item for part in parts for item in part]

    def _tree(self, parts: list[Any]) -> Any:
        while len(parts) > BLOCK:
            parts = [self._seal({MARK: ["concat", parts[at : at + BLOCK]]}) for at in range(0, len(parts), BLOCK)]
        return self._seal({MARK: ["concat", parts]})

    def _seal(self, block: Any) -> Any:
        # In order: two mappings that differ only in their order are two blocks.
        text = json.dumps(block, separators=(",", ":"), allow_nan=False)
        if len(text) <= INLINE:
            return block
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest not in self._known:
            self.runtime.record(f"wallace:block:{digest}", dict(value=block))
            self._known.add(digest)
        return {MARK: ["ref", digest]}
