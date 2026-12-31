"""Strict fail-closed surgical multi-file patch parser & applier for C7-CODE.

Supported grammar (terminated by explicit END line, or clean block end on EOG stop):
  Format A (preferred surgical SEARCH/REPLACE, repeatable across files):
    FILE <relpath>
    <<<<<<< SEARCH
    <exact existing lines>
    =======
    <replacement lines>
    >>>>>>> REPLACE
    END

  Format B (whole-file replacement for concise files):
    FULL_FILE <relpath>
    <new full contents>
    <<<<<<< END_FILE
    END

Fail-closed guarantees:
  - Rejects truncated outputs (`finish` in {"length", "budget_exhausted"} without explicit END).
  - Rejects path traversal (`..`, leading `/`, backslashes) and any file outside starter_files.
  - Rejects non-unique SEARCH matches (0 or >1 occurrences) so edits are never ambiguous.
  - Rejects trailing non-whitespace prose after END or outside patch blocks.
  - Rejects no-op patches (workspace SHA-256 unchanged).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Dict, List, Mapping, Optional, Tuple


@dataclass(frozen=True)
class PatchOp:
    kind: str         # "search_replace" or "full_file"
    path: str
    search: str       # empty for full_file
    replace: str


@dataclass(frozen=True)
class PatchResult:
    ok: bool
    files: Dict[str, str]
    ops: Tuple[PatchOp, ...]
    changed_files: Tuple[str, ...]
    workspace_cid: str
    error: str = ""


_FILE_RE = re.compile(r"^FILE:?\s+([^\s]+)\s*$")
_FULL_FILE_RE = re.compile(r"^FULL_FILE:?\s+([^\s]+)\s*$")


def workspace_digest(files: Mapping[str, str]) -> str:
    payload = json.dumps(
        sorted((k, v.replace("\r\n", "\n")) for k, v in files.items()),
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_relpath(relpath: str, allowed_files: Mapping[str, str]) -> Optional[str]:
    if not relpath or relpath.startswith("/") or relpath.startswith("\\") or "\\" in relpath:
        return f"illegal path {relpath!r}"
    parts = relpath.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return f"path traversal rejected: {relpath!r}"
    if relpath not in allowed_files:
        return f"unknown or read-only file {relpath!r} (editable: {sorted(allowed_files.keys())})"
    return None


def _strip_single_outer_fence(text: str) -> str:
    """If the entire reply is wrapped in a single markdown fence, unwrap it cleanly."""
    s = text.strip()
    if not s.startswith("```"):
        return text
    lines = s.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1])
    return text


def select_task_patch_format(starter_files: Mapping[str, str]) -> str:
    """Astra Pass 2 §2.3 starter-selected single compact grammar (12 FULL_FILE, 12 SEARCH_REPLACE)."""
    if len(starter_files) == 1 and len(next(iter(starter_files.values())).splitlines()) <= 220:
        return "full_file"
    return "search_replace"


def parse_and_apply_patch(
    raw_text: str,
    base_files: Mapping[str, str],
    *,
    finish: str = "stop_seq",
    max_ops: int = 16,
    allowed_format: Optional[str] = None,
) -> PatchResult:
    norm_base = {k: v.replace("\r\n", "\n") for k, v in base_files.items()}
    base_cid = workspace_digest(norm_base)

    text = raw_text.replace("\r\n", "\n")
    text = _strip_single_outer_fence(text)
    lines = text.split("\n")

    # Find explicit END terminator (line strictly equal to "END")
    end_idx: Optional[int] = None
    in_block = False
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if s == "<<<<<<< SEARCH":
            in_block = True
        elif s in (">>>>>>> REPLACE", "<<<<<<< END_FILE"):
            in_block = False
        elif not in_block and s == "END":
            end_idx = idx
            break

    # Truncated generation MUST have reached explicit END; otherwise fail closed.
    if finish not in ("stop", "stop_seq") and end_idx is None:
        return PatchResult(
            ok=False, files=dict(norm_base), ops=(), changed_files=(),
            workspace_cid=base_cid, error=f"truncated/unterminated patch (finish={finish})",
        )

    if end_idx is not None:
        trailing = "\n".join(lines[end_idx + 1 :]).strip()
        if trailing:
            return PatchResult(
                ok=False, files=dict(norm_base), ops=(), changed_files=(),
                workspace_cid=base_cid, error="trailing text after END",
            )
        lines = lines[:end_idx]

    ops: List[PatchOp] = []
    cur_file: Optional[str] = next(iter(norm_base.keys())) if len(norm_base) == 1 else None
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1
            continue

        m_file = _FILE_RE.match(s)
        if m_file:
            if allowed_format == "full_file":
                return PatchResult(False, dict(norm_base), (), (), base_cid, "FILE/SEARCH_REPLACE disallowed under full_file grammar")
            rel = m_file.group(1)
            err = _validate_relpath(rel, norm_base)
            if err:
                return PatchResult(False, dict(norm_base), (), (), base_cid, err)
            cur_file = rel
            i += 1
            continue

        m_full = _FULL_FILE_RE.match(s)
        if m_full:
            if allowed_format == "search_replace":
                return PatchResult(False, dict(norm_base), (), (), base_cid, "FULL_FILE disallowed under search_replace grammar")
            rel = m_full.group(1)
            err = _validate_relpath(rel, norm_base)
            if err:
                return PatchResult(False, dict(norm_base), (), (), base_cid, err)
            i += 1
            body: List[str] = []
            closed = False
            while i < n:
                if lines[i].strip() == "<<<<<<< END_FILE":
                    closed = True
                    i += 1
                    break
                body.append(lines[i])
                i += 1
            if not closed:
                return PatchResult(
                    False, dict(norm_base), (), (), base_cid,
                    f"FULL_FILE {rel} missing <<<<<<< END_FILE terminator",
                )
            content = "\n".join(body)
            if content and not content.endswith("\n"):
                content += "\n"
            ops.append(PatchOp("full_file", rel, "", content))
            if len(ops) > max_ops:
                return PatchResult(False, dict(norm_base), (), (), base_cid, f"too many patch ops (>{max_ops})")
            continue

        if s == "<<<<<<< SEARCH":
            if allowed_format == "full_file":
                return PatchResult(False, dict(norm_base), (), (), base_cid, "SEARCH/REPLACE disallowed under full_file grammar")
            if cur_file is None:
                return PatchResult(
                    False, dict(norm_base), (), (), base_cid,
                    "SEARCH block without preceding FILE <relpath> header in multi-file task",
                )
            i += 1
            search_lines: List[str] = []
            found_sep = False
            while i < n:
                if lines[i].strip() == "=======":
                    found_sep = True
                    i += 1
                    break
                search_lines.append(lines[i])
                i += 1
            if not found_sep:
                return PatchResult(
                    False, dict(norm_base), (), (), base_cid,
                    f"SEARCH block for {cur_file} missing ======= separator",
                )
            replace_lines: List[str] = []
            found_end = False
            while i < n:
                if lines[i].strip() == ">>>>>>> REPLACE":
                    found_end = True
                    i += 1
                    break
                replace_lines.append(lines[i])
                i += 1
            if not found_end:
                return PatchResult(
                    False, dict(norm_base), (), (), base_cid,
                    f"SEARCH block for {cur_file} missing >>>>>>> REPLACE terminator",
                )
            if not search_lines:
                return PatchResult(
                    False, dict(norm_base), (), (), base_cid,
                    f"empty SEARCH block for {cur_file}",
                )
            ops.append(
                PatchOp(
                    kind="search_replace",
                    path=cur_file,
                    search="\n".join(search_lines),
                    replace="\n".join(replace_lines),
                )
            )
            if len(ops) > max_ops:
                return PatchResult(False, dict(norm_base), (), (), base_cid, f"too many patch ops (>{max_ops})")
            continue

        return PatchResult(
            False, dict(norm_base), (), (), base_cid,
            f"unexpected prose/token outside patch block: {s[:80]!r}",
        )

    if not ops:
        return PatchResult(False, dict(norm_base), (), (), base_cid, "no patch operations found")

    patched = dict(norm_base)
    changed_set = set()
    for op_idx, op in enumerate(ops):
        if op.kind == "full_file":
            if patched[op.path] != op.replace:
                patched[op.path] = op.replace
                changed_set.add(op.path)
            continue

        cur_src = patched[op.path]
        cnt = cur_src.count(op.search)
        if cnt == 0:
            return PatchResult(
                False, dict(norm_base), (), (), base_cid,
                f"op {op_idx} SEARCH snippet not found in {op.path}",
            )
        if cnt > 1:
            return PatchResult(
                False, dict(norm_base), (), (), base_cid,
                f"op {op_idx} SEARCH snippet ambiguous ({cnt} matches) in {op.path}",
            )
        new_src = cur_src.replace(op.search, op.replace, 1)
        if new_src != cur_src:
            patched[op.path] = new_src
            changed_set.add(op.path)

    new_cid = workspace_digest(patched)
    if new_cid == base_cid:
        return PatchResult(False, dict(norm_base), (), (), base_cid, "no-op patch (no bytes changed)")

    return PatchResult(
        ok=True,
        files=patched,
        ops=tuple(ops),
        changed_files=tuple(sorted(changed_set)),
        workspace_cid=new_cid,
        error="",
    )
