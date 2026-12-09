# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The digester layer: raw run data in, clean data for the database and instructions for the proposer out.

- ``digesters``: ``DigesterSwarm``, one digester coroutine per focus task, on its first failed episode.
- ``database``: ``TaskDatabase``, the proposer database: each node's attempt and own results, and the digests.
- ``raw_evidence``: ``RawEvidenceReader``: a node's episodes by task and then by run, their folders and
  ``eval_ref.yaml`` paths; nothing in a run folder is read but its ``eval_ref.yaml``.
- ``system_prompt``: ``DIGESTER_PROMPT``, the digester's system prompt: the model chooses the cuts.
- ``assemble``: ``number_record``, ``parse_reply`` and ``build_digest``: code builds the digest from those cuts.
- ``cleaner``: ``clean_run(task_dir) -> CleanedRun`` and ``render_run``: one episode without its noise, as text.
"""
