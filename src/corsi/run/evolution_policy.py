# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Validate the editable resources and method settings for Harness evolution."""

from corsi.agents.components import validate_evolution_resources
from corsi.run.native_methods import METHODS
from corsi.substrate.configuration import fields, integer, text

_REQUIRED = ("strategy", "editable_components", "readonly_components")


def _defaults(strategy):
    if not isinstance(strategy, str):
        raise ValueError("Unsupported evolution strategy")
    common = dict(edit_budget=4, max_evidence_chars=30000)
    if strategy in ("bounded_patch", "component_rca"):
        defaults = dict(
            common,
            objective="Improve general task solving using Train evidence; never hardcode answers.",
            modules={},
        )
    else:
        if strategy not in METHODS:
            raise ValueError("Unsupported evolution strategy")
        defaults = dict(
            common,
            objective="Improve reusable task solving using Train evidence.",
            modules={},
        )
    return defaults


def allowed_fields(strategy):
    return (*_REQUIRED, *_defaults(strategy))


def normalize(config, declarations=None):
    from corsi.compatibility import aliases

    config = aliases(config, {"observable_components": "readonly_components"})
    if not isinstance(config, dict):
        raise ValueError("evolution must be a mapping")
    strategy = config.get("strategy")
    result = fields(config, _defaults(strategy), _REQUIRED)
    editable, readonly = validate_evolution_resources(
        result, declarations, allow_subtrees=strategy in ("ahe", "dgm", "hyperagents", "meta_harness", "wallace")
    )
    if strategy not in ("ahe", "dgm", "hyperagents", "meta_harness", "wallace") or result["edit_budget"] is not None:
        integer(result["edit_budget"], "edit_budget", 1)
    integer(result["max_evidence_chars"], "max_evidence_chars", 1)
    text(result["objective"], "objective")
    if strategy in METHODS:
        modules = result["modules"]
        paths = {p for values in modules.values() for p in values}
        if strategy == "skillopt":
            if editable != ["skill"] or readonly:
                raise ValueError("SkillOpt can observe and edit only skill")
            if paths and any(not path.startswith("skills/") for path in paths):
                raise ValueError("SkillOpt modules must be Skill paths")
        elif strategy not in ("ahe", "dgm", "hyperagents", "meta_harness", "wallace"):
            if editable != ["prompt"] or len(paths) != 1:
                raise ValueError("Instruction methods require one prompt file")
        if strategy in ("ahe", "dgm", "hyperagents", "meta_harness", "wallace"):
            if not paths:
                raise ValueError(f"{strategy.upper()} requires explicit editable module files")
    return result
