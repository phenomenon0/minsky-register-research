#!/usr/bin/env python3
"""
verify_vault_graph.py — Standalone validator for the Minsky Ceiling 7.0+ Obsidian Vault.

Checks all vault nodes (skipping GRAPH_DESIGN_PROPOSAL.md):
  1. Exact 29-node inventory (or reports missing nodes clearly).
  2. Valid YAML frontmatter with required fields and unified 5-tag epistemic_tag.
  3. Zero broken [[wikilinks]] across frontmatter and body.
  4. 100% symmetric parent <-> children DAG rooted at 00_MOC_Minsky_Ceiling_7_Roof (0 orphans, 0 cycles).
  5. At least one Mermaid or ASCII mechanism diagram per node.
  6. Zero HTML tags (<br>, <b>, etc.) and zero unquoted special-char labels in Mermaid blocks.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


VAULT_DIR = Path(__file__).resolve().parent
ROOT_NODE = "00_MOC_Minsky_Ceiling_7_Roof"
SKIP_FILES = {"GRAPH_DESIGN_PROPOSAL.md"}
ALLOWED_EPISTEMIC_TAGS = {
    "RECORDED-RECEIPT",
    "INDEPENDENTLY-REPRODUCED",
    "ABSTRACTLY-PROVED-LEAN",
    "MODELED-ANALYTICAL-OR-STYLIZED",
    "UNRESOLVED-STAGE-BC",
}
REQUIRED_KEYS = {
    "id",
    "title",
    "level",
    "parent",
    "children",
    "related",
    "sources",
    "things",
    "epistemic_tag",
    "tags",
}
WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:[#|][^\]]*)?\]\]")
MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL)
ASCII_BLOCK_RE = re.compile(r"```(?:text|ascii|plain)?\s*\n(.*?)```", re.DOTALL)
HTML_TAG_RE = re.compile(r"</?(?:br|b|i|u|span|div|strong|em|sub|sup|p|code)\b[^>]*>", re.IGNORECASE)
# Unquoted Mermaid bracket/paren node labels like A[Foo (Bar)] instead of A["Foo (Bar)"]
MERMAID_UNQUOTED_SPECIAL_RE = re.compile(
    r"(?:^|[\s>])([A-Za-z0-9_]+)\[([^\"\[\]\n]*[()/][^\"\[\]\n]*)\]"
)


def parse_simple_yaml(fm_text: str) -> Dict[str, Any]:
    """Minimal dependency-free YAML frontmatter parser for flat scalars & lists."""
    data: Dict[str, Any] = {}
    current_key: Optional[str] = None
    for raw in fm_text.splitlines():
        line = raw.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        if re.match(r"^\s+-\s+", line):
            if current_key is None:
                continue
            item = re.sub(r"^\s+-\s+", "", line).strip()
            item = _unquote(item)
            if not isinstance(data.get(current_key), list):
                data[current_key] = []
            data[current_key].append(item)
            continue
        m = re.match(r"^([A-Za-z0-9_]+):\s*(.*)$", line)
        if m:
            k, v = m.group(1), m.group(2).strip()
            current_key = k
            if v == "":
                data[k] = []
            elif v == "[]":
                data[k] = []
            elif v.lower() == "null":
                data[k] = None
            elif v.startswith("[") and v.endswith("]"):
                inner = v[1:-1].strip()
                data[k] = [_unquote(x.strip()) for x in inner.split(",") if x.strip()] if inner else []
            else:
                data[k] = _unquote(v)
    return data


def _unquote(s: str) -> str:
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    return s


def extract_wikilink_stem(s: Optional[str]) -> Optional[str]:
    if not s or not isinstance(s, str):
        return None
    m = WIKILINK_RE.search(s)
    return m.group(1).strip() if m else None


def verify_vault(vault_dir: Path = VAULT_DIR) -> Dict[str, Any]:
    md_files = sorted(
        p for p in vault_dir.rglob("*.md")
        if p.name not in SKIP_FILES and ".obsidian" not in p.parts
    )
    nodes_by_stem: Dict[str, Path] = {}
    duplicate_stems: List[str] = []
    for p in md_files:
        if p.stem in nodes_by_stem:
            duplicate_stems.append(p.stem)
        nodes_by_stem[p.stem] = p

    errors: List[str] = []
    warnings: List[str] = []
    parsed: Dict[str, Dict[str, Any]] = {}
    parents: Dict[str, Optional[str]] = {}
    children_map: Dict[str, List[str]] = {}
    total_wikilinks = 0
    mermaid_count = 0
    ascii_count = 0

    if duplicate_stems:
        errors.append(f"Duplicate node stems: {duplicate_stems}")

    for stem, path in sorted(nodes_by_stem.items()):
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---\n"):
            errors.append(f"{stem}: missing YAML frontmatter opening '---'")
            continue
        end_idx = text.find("\n---\n", 4)
        if end_idx == -1:
            errors.append(f"{stem}: missing YAML frontmatter closing '---'")
            continue
        fm_raw = text[4:end_idx]
        body = text[end_idx + 5:]
        fm = parse_simple_yaml(fm_raw)
        parsed[stem] = fm

        # 1. Required keys & epistemic tag
        missing_keys = sorted(REQUIRED_KEYS - set(fm.keys()))
        if missing_keys:
            errors.append(f"{stem}: missing frontmatter keys {missing_keys}")
        etag = fm.get("epistemic_tag")
        if etag not in ALLOWED_EPISTEMIC_TAGS:
            errors.append(f"{stem}: invalid epistemic_tag '{etag}' (allowed: {sorted(ALLOWED_EPISTEMIC_TAGS)})")

        # 2. Parent / children extraction
        p_val = fm.get("parent")
        if stem == ROOT_NODE:
            if p_val is not None:
                errors.append(f"{stem}: root node must have parent: null (got {p_val!r})")
            parents[stem] = None
        else:
            p_stem = extract_wikilink_stem(p_val)
            if not p_stem:
                errors.append(f"{stem}: non-root node missing valid parent wikilink (got {p_val!r})")
            parents[stem] = p_stem

        c_raw = fm.get("children", [])
        if not isinstance(c_raw, list):
            errors.append(f"{stem}: children must be a list")
            c_raw = []
        c_stems: List[str] = []
        for item in c_raw:
            cs = extract_wikilink_stem(item)
            if not cs:
                errors.append(f"{stem}: invalid child wikilink {item!r}")
            else:
                c_stems.append(cs)
        children_map[stem] = c_stems

        # 3. Wikilink integrity (frontmatter + body)
        for target in WIKILINK_RE.findall(text):
            t_clean = target.strip()
            total_wikilinks += 1
            if t_clean not in nodes_by_stem:
                errors.append(f"{stem}: broken wikilink [[{t_clean}]]")

        # 4. Diagrams & Mermaid hygiene
        m_blocks = MERMAID_BLOCK_RE.findall(body)
        a_blocks = [b for b in ASCII_BLOCK_RE.findall(body) if b not in m_blocks]
        mermaid_count += len(m_blocks)
        ascii_count += len(a_blocks)
        if not m_blocks and not a_blocks:
            errors.append(f"{stem}: missing Mermaid or ASCII mechanism diagram")

        for idx, mb in enumerate(m_blocks):
            if HTML_TAG_RE.search(mb):
                errors.append(f"{stem}: Mermaid block #{idx+1} contains forbidden HTML tag")
            for m in MERMAID_UNQUOTED_SPECIAL_RE.finditer(mb):
                errors.append(
                    f"{stem}: Mermaid block #{idx+1} has unquoted special-char label on node {m.group(1)}[{m.group(2)}]"
                )

    # 5. Bidirectional parent <-> children symmetry & DAG reachability from ROOT_NODE
    if ROOT_NODE not in nodes_by_stem:
        errors.append(f"Root node {ROOT_NODE}.md not found")
    else:
        for stem, p_stem in parents.items():
            if p_stem is None:
                continue
            if p_stem not in nodes_by_stem:
                errors.append(f"{stem}: parent [[{p_stem}]] does not exist")
            elif stem not in children_map.get(p_stem, []):
                errors.append(f"{stem}: parent [[{p_stem}]] does not list [[{stem}]] in its children")

        for stem, c_list in children_map.items():
            if len(c_list) != len(set(c_list)):
                errors.append(f"{stem}: duplicate entries in children list")
            for cs in c_list:
                if cs not in nodes_by_stem:
                    errors.append(f"{stem}: child [[{cs}]] does not exist")
                elif parents.get(cs) != stem:
                    errors.append(f"{stem}: child [[{cs}]] has parent [[{parents.get(cs)}]] instead of [[{stem}]]")

        # Reachability + cycle detection from ROOT_NODE
        visited: Set[str] = set()
        visiting: Set[str] = set()

        def dfs(u: str) -> None:
            visiting.add(u)
            visited.add(u)
            for v in children_map.get(u, []):
                if v in visiting:
                    errors.append(f"Cycle detected in parent/children tree at {u} -> {v}")
                elif v not in visited and v in nodes_by_stem:
                    dfs(v)
            visiting.remove(u)

        dfs(ROOT_NODE)
        orphans = sorted(set(nodes_by_stem.keys()) - visited)
        if orphans:
            errors.append(f"Orphan nodes unreachable from {ROOT_NODE}: {orphans}")

    if len(nodes_by_stem) != 29:
        errors.append(f"Expected 29 vault nodes, found {len(nodes_by_stem)}")

    report = {
        "vault_dir": str(vault_dir),
        "node_count": len(nodes_by_stem),
        "expected_node_count": 29,
        "total_wikilinks_checked": total_wikilinks,
        "mermaid_diagrams": mermaid_count,
        "ascii_diagrams": ascii_count,
        "errors_count": len(errors),
        "warnings_count": len(warnings),
        "pass": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }
    return report


def main() -> int:
    report = verify_vault()
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
