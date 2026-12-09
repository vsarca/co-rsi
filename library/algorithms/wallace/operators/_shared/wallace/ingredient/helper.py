# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""File and eval-ref helpers the engine needs, kept here so it does not import single-harness code.

Copied unchanged from ``single_harness/iterative.py``, ``single_harness/events_translate.py``
(``harness_artifacts``) and ``member_optimizer/optimizer.py`` (``_read_input_harness_refs``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml
from openjiuwen.rsi.harness_rsi.data_loader import load_json_cases


def load_cases(dataset_files: list[str]) -> list[dict[str, Any]]:
    """Load and validate the dataset cases accepted by this engine."""

    cases: list[dict[str, Any]] = []
    for dataset_file in dataset_files:
        path = Path(dataset_file).expanduser().resolve()
        for index, case in enumerate(load_json_cases(path), start=1):
            cases.append({**case, "case_path": str(path), "case_index": index})
    case_ids = [str(case.get("case_id", "") or "").strip() for case in cases]
    if any(not case_id for case_id in case_ids):
        raise ValueError("single-harness dataset cases must have non-empty case_id values")
    seen_case_ids: set[str] = set()
    duplicates: set[str] = set()
    for case_id in case_ids:
        if case_id in seen_case_ids:
            duplicates.add(case_id)
        seen_case_ids.add(case_id)
    if duplicates:
        raise ValueError(f"single-harness dataset contains duplicate case ids: {sorted(duplicates)}")
    return cases


def _validate_single_harness_refs(harness_refs_path: str) -> None:
    path = Path(harness_refs_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"harness refs must be a mapping: {path}")
    refs = data.get("harness_refs")
    if isinstance(refs, dict):
        normalized = {str(role): str(ref) for role, ref in refs.items() if str(ref).strip()}
    else:
        normalized = {
            str(role): str(ref)
            for role, ref in data.items()
            if isinstance(ref, str) and role not in {"version", "source_harness_refs_path"}
        }
    if len(normalized) != 1:
        raise ValueError(
            f"single harness optimization requires exactly one harness ref; got {len(normalized)} "
            f"from {harness_refs_path}"
        )


def _read_input_harness_refs(harness_refs_path: str) -> dict[str, str]:
    """Read input harness refs as a simple role->path mapping."""
    if not harness_refs_path:
        return {}
    p = Path(harness_refs_path).expanduser().resolve()
    if not p.exists():
        return {}
    if p.is_dir():
        return {entry.name: str(entry.resolve()) for entry in sorted(p.iterdir()) if entry.is_dir()}
    try:
        with open(p, encoding="utf-8") as f:
            if p.suffix.lower() in {".yaml", ".yml"}:
                data = yaml.safe_load(f) or {}
            else:
                data = json.load(f)
        if not isinstance(data, dict):
            return {}
        refs = data.get("harness_refs", {})
        roles = data.get("roles", [])
        role_refs: dict[str, str] = {}
        if isinstance(roles, list):
            for role_entry in roles:
                if not isinstance(role_entry, dict):
                    continue
                role = str(role_entry.get("role", "") or "")
                ref = role_entry.get("harness_ref_path", "")
                if not ref and isinstance(refs, dict):
                    ref = refs.get(role, "")
                if role and isinstance(ref, str):
                    role_refs[role] = _resolve_harness_ref_value(ref, p)
        if role_refs:
            return role_refs
        if isinstance(refs, dict):
            resolved_refs: dict[str, str] = {}
            for key, value in refs.items():
                normalized_key = str(key)
                if isinstance(value, str) and normalized_key:
                    resolved_refs[normalized_key] = _resolve_harness_ref_value(value, p)
            return resolved_refs
        resolved_refs = {}
        metadata_keys = {"version", "source", "source_harness_refs_path"}
        for role, ref in data.items():
            normalized_role = str(role)
            if isinstance(ref, str) and normalized_role not in metadata_keys:
                resolved_refs[normalized_role] = _resolve_harness_ref_value(ref, p)
        return resolved_refs
    except Exception:
        return {}


def _resolve_harness_ref_value(value: str, refs_path: Path) -> str:
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path.resolve())
    return str((refs_path.parent / path).resolve())


def harness_artifacts(refs_path: str) -> list[dict[str, str]]:
    """Describe the refs file and its plugin directories, never the whole run."""
    if not refs_path:
        return []
    artifacts = [{"role": "HARNESS_REFS", "path": refs_path, "format": "yaml"}]
    path = Path(refs_path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        return artifacts
    if not isinstance(data, dict):
        return artifacts
    refs = data.get("harness_refs", data)
    if isinstance(refs, dict):
        for raw in refs.values():
            if not isinstance(raw, str):
                continue
            package = Path(raw).expanduser()
            if not package.is_absolute():
                package = path.parent / package
            if package.is_dir() and (package / "harness_config.yaml").is_file():
                artifacts.append({"role": "PRIMARY", "path": str(package.resolve()), "format": "dir"})
    return artifacts


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().resolve().open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_candidate_error(exc: Exception) -> dict[str, str]:
    message = str(exc).strip()
    message = re.sub(r"(?i)\bsk-[A-Za-z0-9._-]{8,}", "[redacted]", message)
    message = re.sub(r"(?i)(api[_-]?key\s*[=:]\s*)\S+", r"\1[redacted]", message)
    message = re.sub(r"(?i)(authorization\s*:\s*bearer\s+)\S+", r"\1[redacted]", message)
    return {
        "error_type": type(exc).__name__,
        "message": message[:2_000],
    }


def _eval_case_scores(eval_ref_path: str | Path) -> dict[str, float]:
    payload = _read_yaml(eval_ref_path)
    scores: dict[str, float] = {}
    for case in payload.get("cases", []):
        if not isinstance(case, dict):
            continue
        case_id = str(case.get("case_id", "") or "")
        score = _number(case.get("score"))
        if case_id and score is not None:
            scores[case_id] = score
    return scores


def _eval_ref_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    payload = _read_yaml(path)
    cases = payload.get("cases", [])
    return bool(cases) and all(
        isinstance(case, dict) and Path(str(case.get("result_path", ""))).is_file() for case in cases
    )


def _error_case_ids(eval_ref_path: str | Path) -> set[str]:
    payload = _read_yaml(eval_ref_path)
    error_case_ids: set[str] = set()
    for case in payload.get("cases", []):
        if not isinstance(case, dict):
            continue
        case_id = str(case.get("case_id", "") or "")
        if case_id and str(case.get("status", "")).lower() == "error":
            error_case_ids.add(case_id)
    return error_case_ids


def _skipped_case_ids(eval_ref_path: str | Path) -> set[str]:
    payload = _read_yaml(eval_ref_path)
    skipped_case_ids: set[str] = set()
    for case in payload.get("cases", []):
        if not isinstance(case, dict):
            continue
        case_id = str(case.get("case_id", "") or "")
        metadata = case.get("metadata", {})
        metadata = metadata if isinstance(metadata, dict) else {}
        skipped = str(case.get("status", "")).lower() == "skipped" or metadata.get("infrastructure_skip") is True
        if case_id and skipped:
            skipped_case_ids.add(case_id)
    return skipped_case_ids


def _llm_case_passed(case: dict[str, Any]) -> bool | None:
    """LLM graders apply their configured threshold without rewriting numeric scores."""
    metadata = case.get("metadata", {})
    if isinstance(metadata, dict) and metadata.get("evaluation_method") == "llm_as_judge":
        return _eval_case_explicit_passed(case)
    return None


def _passing_case_ids(eval_ref_path: str | Path) -> set[str]:
    passing: set[str] = set()
    for case in _read_yaml(eval_ref_path).get("cases", []):
        if not isinstance(case, dict) or str(case.get("status", "")).lower() in {"failed", "error", "skipped"}:
            continue
        metadata = case.get("metadata", {})
        if isinstance(metadata, dict) and metadata.get("infrastructure_skip") is True:
            continue
        explicit = _llm_case_passed(case)
        score = _number(case.get("score"))
        passed = explicit if explicit is not None else score is not None and score >= 1.0
        if passed and case.get("case_id"):
            passing.add(str(case["case_id"]))
    return passing


def _eval_case_explicit_passed(case: dict[str, Any]) -> bool | None:
    metadata = case.get("metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    value = metadata.get("evaluation_passed")
    return value if isinstance(value, bool) else None


def _failed_machine_evidence(eval_ref_path: str) -> list[str]:
    failures: list[str] = []
    payload = _read_yaml(eval_ref_path)
    for case in payload.get("cases", []):
        if not isinstance(case, dict):
            continue
        result = _read_json(str(case.get("result_path", "") or ""))
        metadata = (result.get("evaluation") or {}).get("metadata") or {}
        evidence = metadata.get("artifact_runtime_evidence") or {}
        for observation in evidence.get("observations", []) if isinstance(evidence, dict) else []:
            if isinstance(observation, dict) and str(observation.get("status", "")).lower() in {"failed", "error"}:
                failures.append(f"{case.get('case_id', 'unknown')}:{observation.get('type', 'machine_evidence')}")
    return sorted(set(failures))


def _read_yaml(path: str | Path) -> dict[str, Any]:
    target = Path(path).expanduser()
    if not target.is_file():
        return {}
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


def _read_json(path: str | Path) -> dict[str, Any]:
    target = Path(path).expanduser()
    if not target.is_file():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_yaml_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
