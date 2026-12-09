# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The proposer's pieces and prompt text; its workflow is ``wallace_harness/agent_proposer.py``.

One job per module; ``README.md`` here draws how they fit together:

- ``config``: the ``agent_proposer:`` settings.
- ``model_call``: the chat-model interface, the configured model, and one call with retries.
- ``model_loader``: a model built from a model config file, with RSI's request policy.
- ``surfaces``: a harness as flat items (prompt sections, skills, tools, rails), read by the plugin loader.
- ``prompt``: the blocks of B's harness and results, skills and the task wrapper.
- ``lineage``: the lineage blocks.
- ``notes``: ``NoteWriter``, a draw's hypothesis and explanation calls.
- ``hypothesis``: the hypothesis call's messages and the parsing of its reply.
- ``explanation``: the explanation call's messages and the parsing of its reply.
- ``base``: ``ProposerBase``, the draw steps every proposer shares.
- ``reply``: one checked change to B's harness, and the rules for its item name.
- ``apply_changes``: those changes, written into the candidate package.
- ``records``: a candidate's folder: its file names, its record, and the harnesses seen so far.
- ``helper``: files, text, packages, ``SKILL.md`` and frozen run counts.
- ``static_checks``: the static checks a candidate package must pass beyond its items' rules.
- ``system_prompts``: the fixed text of the model calls.

No module here imports ``agent_proposer`` at load time, which imports them.
"""
