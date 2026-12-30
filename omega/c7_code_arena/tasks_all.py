"""Unified 24-task registry across all 6 diverse engineering domains for C7-CODE."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from schema import DOMAINS, CodeTask

PUBLIC_PROJECTION_PATH = Path(__file__).resolve().parent / "public_tasks_projection.json"


def build_all_tasks() -> Tuple[CodeTask, ...]:
    from tasks_c11 import build_c11_tasks
    from tasks_multifile import build_multifile_tasks
    from tasks_numbit import build_numbit_tasks
    from tasks_py import build_py_tasks

    tasks: List[CodeTask] = []
    tasks.extend(build_c11_tasks())
    tasks.extend(build_py_tasks())
    tasks.extend(build_numbit_tasks())
    tasks.extend(build_multifile_tasks())

    # Strict invariants: 24 distinct tasks, 4 per domain across all 6 domains, 6 canaries (1 per domain)
    seen = set()
    by_dom = {d: 0 for d in DOMAINS}
    can_by_dom = {d: 0 for d in DOMAINS}
    for t in tasks:
        if t.task_id in seen:
            raise ValueError(f"Duplicate task_id: {t.task_id}")
        seen.add(t.task_id)
        if t.domain not in by_dom:
            raise ValueError(f"Unknown domain {t.domain!r} on {t.task_id}")
        by_dom[t.domain] += 1
        if t.is_canary:
            can_by_dom[t.domain] += 1
        if t.public_test_count < 4 or t.hidden_test_count < 8:
            raise ValueError(f"Task {t.task_id} below min test counts ({t.public_test_count}/{t.hidden_test_count})")
        if set(t.starter_files.keys()) != set(t.reference_files.keys()):
            raise ValueError(f"Starter/reference file set mismatch on {t.task_id}")

    if len(tasks) != 24:
        raise ValueError(f"Expected 24 total tasks, got {len(tasks)} ({by_dom})")
    for d in DOMAINS:
        if by_dom[d] != 4:
            raise ValueError(f"Domain {d} has {by_dom[d]} tasks (expected 4)")
        if can_by_dom[d] != 1:
            raise ValueError(f"Domain {d} has {can_by_dom[d]} canary tasks (expected 1)")
    return tuple(tasks)


def build_canary_tasks() -> Tuple[CodeTask, ...]:
    return tuple(t for t in build_all_tasks() if t.is_canary)


def strip_hidden_and_reference(tasks: Sequence[CodeTask]) -> Tuple[CodeTask, ...]:
    """Return search-safe copies with reference_files, reference_notes, and hidden_test_files stripped."""
    from dataclasses import replace

    return tuple(
        replace(t, reference_files={}, hidden_test_files={}, reference_notes="")
        for t in tasks
    )


def export_public_projection(out_path: Path = PUBLIC_PROJECTION_PATH) -> Dict[str, Any]:
    """Offline exporter: materializes a physically isolated public-only task projection JSON.

    Contains ZERO reference_files, ZERO hidden_test_files, and ZERO reference_notes.
    Live GPU search loads ONLY this JSON so private task modules are never imported!
    """
    full_tasks = build_all_tasks()
    pub_tasks = strip_hidden_and_reference(full_tasks)
    msha = manifest_sha256(full_tasks)
    if manifest_sha256(pub_tasks) != msha:
        raise RuntimeError("Public projection manifest_sha256 diverged from full suite!")
    payload: Dict[str, Any] = {
        "schema": "c7_code_public_projection.v1",
        "manifest_sha256": msha,
        "n_tasks": len(pub_tasks),
        "tasks": [
            {
                "task_id": t.task_id,
                "domain": t.domain,
                "language": t.language,
                "is_canary": t.is_canary,
                "title": t.title,
                "prompt_spec": t.prompt_spec,
                "starter_files": dict(t.starter_files),
                "public_test_files": dict(t.public_test_files),
                "public_test_count": t.public_test_count,
                "hidden_test_count": t.hidden_test_count,
                "c11_sources": list(t.c11_sources),
                "c11_public_driver": t.c11_public_driver,
                "c11_hidden_driver": t.c11_hidden_driver,
                "py_public_driver": t.py_public_driver,
                "py_hidden_driver": t.py_hidden_driver,
                "timeout_sec": t.timeout_sec,
            }
            for t in pub_tasks
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def load_public_projection(
    path: Path = PUBLIC_PROJECTION_PATH, *, canary_only: bool = False,
) -> Tuple[Tuple[CodeTask, ...], str]:
    """Load physically isolated public tasks WITHOUT importing any private task module."""
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("schema") != "c7_code_public_projection.v1":
        raise RuntimeError(f"Invalid public projection schema: {obj.get('schema')!r}")
    tasks: List[CodeTask] = []
    for raw in obj["tasks"]:
        for forbidden in ("reference_files", "hidden_test_files", "reference_notes"):
            if forbidden in raw:
                raise RuntimeError(f"Public projection contains forbidden private key {forbidden!r}")
        tasks.append(
            CodeTask(
                task_id=str(raw["task_id"]),
                domain=str(raw["domain"]),
                language=str(raw["language"]),
                is_canary=bool(raw["is_canary"]),
                title=str(raw["title"]),
                prompt_spec=str(raw["prompt_spec"]),
                starter_files=dict(raw["starter_files"]),
                reference_files={},
                public_test_files=dict(raw["public_test_files"]),
                hidden_test_files={},
                public_test_count=int(raw["public_test_count"]),
                hidden_test_count=int(raw["hidden_test_count"]),
                c11_sources=tuple(raw["c11_sources"]),
                c11_public_driver=str(raw["c11_public_driver"]),
                c11_hidden_driver=str(raw["c11_hidden_driver"]),
                py_public_driver=str(raw["py_public_driver"]),
                py_hidden_driver=str(raw["py_hidden_driver"]),
                timeout_sec=float(raw["timeout_sec"]),
                reference_notes="",
            )
        )
    msha = manifest_sha256(tasks)
    if msha != obj.get("manifest_sha256"):
        raise RuntimeError(f"Public projection manifest_sha256 mismatch: {msha} != {obj.get('manifest_sha256')}")
    if canary_only:
        tasks = [t for t in tasks if t.is_canary]
    return tuple(tasks), msha


def build_public_tasks(*, canary_only: bool = False, projection_path: Optional[Path] = None) -> Tuple[CodeTask, ...]:
    """Search-phase task loader: uses physically isolated public JSON projection (zero private imports)."""
    p = PUBLIC_PROJECTION_PATH if projection_path is None else projection_path
    if not p.is_file():
        raise FileNotFoundError(
            f"Public projection {p} not found; run offline exporter `python3 tasks_all.py --export-public`"
        )
    ts, _ = load_public_projection(p, canary_only=canary_only)
    return ts


def manifest_sha256(tasks: Sequence[CodeTask] | None = None) -> str:
    ts = build_all_tasks() if tasks is None else tasks
    payload = json.dumps(
        [{"task_id": t.task_id, "domain": t.domain, "digest": t.canonical_digest()} for t in ts],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hidden_suite_sha256(tasks: Sequence[CodeTask] | None = None) -> str:
    ts = build_all_tasks() if tasks is None else tasks
    payload = json.dumps(
        [{"task_id": t.task_id, "hidden_digest": t.hidden_digest()} for t in ts],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
