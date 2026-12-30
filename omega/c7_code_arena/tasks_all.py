"""Unified 24-task registry across all 6 diverse engineering domains for C7-CODE."""

from __future__ import annotations

import hashlib
import json
from typing import List, Sequence, Tuple

from schema import DOMAINS, CodeTask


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


def build_public_tasks(*, canary_only: bool = False) -> Tuple[CodeTask, ...]:
    """Search-phase task loader: guarantees zero hidden test or reference fix code in memory."""
    ts = build_canary_tasks() if canary_only else build_all_tasks()
    return strip_hidden_and_reference(ts)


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
