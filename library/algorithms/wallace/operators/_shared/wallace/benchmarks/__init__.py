# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""What each benchmark's logs look like, for the digester's cleaner (``digester_core/cleaner.py``).

The cleaner is one engine that knows no benchmark and no test runner. What a benchmark and its test runners print comes
from here: one module per benchmark, each exposing ``LOG_RULES``, a list of ``LogRules`` objects (the protocol is in
``cleaner.py``). A run's configuration names the module's list, and that name is the switch between benchmarks:

    agent_proposer:
      log_rules: [library.algorithms.wallace.operators._shared.wallace.benchmarks.swebench:LOG_RULES]

Naming nothing means general-only cleaning. ``cleaner.load_log_rules`` loads the named lists.

- ``swebench``: SWE-bench; its docstring is the full format of the judge's log.
- ``runners``: the rules for the test runners of SWE-bench's repositories (pytest, unittest, Django, sympy, shell).

To add the next benchmark: write one new module here with a ``LOG_RULES`` list, using ``runners`` where its test
runners are the same and adding what its judge prints around them; then set ``log_rules`` to
``<this package>.<module>:LOG_RULES`` in that benchmark's configuration. Nothing else changes.
"""
