# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The main proposer's subagents.

- ``research``: ``build_research_subagent``, the research subagent: it reads the research database (the
  whole tree's digests, attempted fixes and counts) with its query tool, reads any node's harness with its
  harness tool, and reports back what it learned.
- ``config``: ``ResearchSubagentConfig``, the ``research_subagent:`` YAML block.
- ``system_prompt``: the research subagent's fixed text.
"""
