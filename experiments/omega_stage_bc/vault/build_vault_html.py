#!/usr/bin/env python3
"""
build_vault_html.py — Compile the 29-node Minsky Ceiling 7.0+ Obsidian Vault
into a single self-contained, offline, zero-CDN interactive HTML viewer (`index.html`).

Features:
  - Parses all 29 vault markdown nodes with YAML frontmatter, wikilinks, tables, math,
    code blocks, ASCII diagrams, and all 25 Mermaid diagrams (compiled deterministically
    to crisp monochrome-first inline SVGs using CSS theme variables).
  - Interactive layered Full-Vault Knowledge Graph (zoom/pan, hierarchy vs. all-links
    vs. 3 curated reading trails, hover neighborhood focus, side-peek preview card).
  - Note Canvas with A ⊂ B ⊂ C zoom breadcrumbs, Zoom Out / Zoom In cards, local 1-hop
    ego graph, computed Backlinks, Things (grounded repo artifacts with SHA-256), and
    full-text live search.
  - Calm Notion/Obsidian Light & Dark themes (zero rainbow slop, 100% real buttons/links).
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


VAULT_DIR = Path(__file__).resolve().parent
C7_ROOT = VAULT_DIR.parent
OUT_HTML = VAULT_DIR / "index.html"
ROOT_NODE = "00_MOC_Minsky_Ceiling_7_Roof"
SKIP_FILES = {"GRAPH_DESIGN_PROPOSAL.md"}

WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#([^\]|]+))?(?:\|([^\]]+))?\]\]")

FOLDER_ORDER = [
    ("00_MOC", "00 · Master Map"),
    ("01_Roof_and_Laws", "01 · Roof & Laws"),
    ("02_Four_Ranked_Loops", "02 · Four Ranked Loops"),
    ("02_Four_Ranked_Loops/Loop_D_Specialists", "02b · Loop D Specialists"),
    ("03_Mechanisms_and_Things", "03 · Mechanisms & Things"),
    ("04_Sources_Lineage", "04 · Primary Sources"),
    ("05_Tutorials", "05 · Tutorials & Repro"),
]

READING_TRAILS = [
    {
        "id": "trail-exec",
        "name": "5-Min Executive Zoom-Out",
        "subtitle": "Roof, verification law, 4 ranked loops, 20 killed myths",
        "nodes": [
            "00_MOC_Minsky_Ceiling_7_Roof",
            "01_Defensible_Roof_Kg",
            "02_Verification_Bottleneck",
            "03_Governing_Transactional_Law",
            "05_Loops_Overview",
            "04_Twenty_Killed_Myths",
        ],
    },
    {
        "id": "trail-mech",
        "name": "15-Min Mechanism Tutorial",
        "subtitle": "Transaction walkthrough, 112 B ABI, 6 seals, 3-level TCB, repro",
        "nodes": [
            "26_Tutorial_1_Transaction_Walkthrough",
            "14_LlbExtensionV1_112B",
            "15_Six_Seals_Single_Materializer",
            "16_Three_Level_TCB",
            "17_Effect_Matrix_KV_Provenance",
            "27_Tutorial_2_Specialist_Decision_Tree",
            "28_Tutorial_3_Reproduce_Stage_A_Next_B0_B1",
        ],
    },
    {
        "id": "trail-lineage",
        "name": "Deep Research Lineage",
        "subtitle": "Early computation & neural nets to 2025-2026 frontier & loops",
        "nodes": [
            "22_Lineage_Early_Computation",
            "23_Lineage_Early_Neural_Nets",
            "24_Lineage_Frontier_Specialists_TTT",
            "25_Lineage_Frontier_RSI_AntiCollapse",
            "06_Loop_A_Kernel_RSI",
            "07_Loop_B_Parent_Memory_Discovery",
            "08_Loop_C_Typed_Search_HGM",
            "09_Loop_D_Specialists_Hub",
        ],
    },
]

SHORT_LABELS = {
    "00_MOC_Minsky_Ceiling_7_Roof": "00 · Ceiling 7.0+ Roof",
    "01_Defensible_Roof_Kg": "01 · Defensible Roof K_g",
    "02_Verification_Bottleneck": "02 · Verification Bottleneck",
    "03_Governing_Transactional_Law": "03 · Transactional Law",
    "04_Twenty_Killed_Myths": "04 · 20 Killed Myths",
    "05_Loops_Overview": "05 · Four Ranked Loops",
    "06_Loop_A_Kernel_RSI": "06 · Loop A: Kernel RSI",
    "07_Loop_B_Parent_Memory_Discovery": "07 · Loop B: Parent Memory",
    "08_Loop_C_Typed_Search_HGM": "08 · Loop C: Typed Search",
    "09_Loop_D_Specialists_Hub": "09 · Loop D: Specialists",
    "10_Specialist_From_Docs": "10 · From Docs",
    "11_Specialist_In_Time_JIT": "11 · In-Time / JIT",
    "12_Specialist_From_Verified_Traces": "12 · Verified Traces",
    "13_Compile_vs_Interpret_Law": "13 · Compile vs Interpret",
    "14_LlbExtensionV1_112B": "14 · 112 B Descriptor",
    "15_Six_Seals_Single_Materializer": "15 · 6 Seals Materializer",
    "16_Three_Level_TCB": "16 · 3-Level TCB",
    "17_Effect_Matrix_KV_Provenance": "17 · 7×6 Effect Matrix",
    "18_Atomic_Additive_Work_Ledger": "18 · Atomic Work Ledger",
    "19_Lossless_Belnap_Compaction": "19 · Belnap Compaction",
    "20_Eight_Active_LOO_GC": "20 · 8-Active LOO GC",
    "21_Lean_437_Diff_Corpus": "21 · Lean 4.37 Diff",
    "22_Lineage_Early_Computation": "22 · Early Computation",
    "23_Lineage_Early_Neural_Nets": "23 · Early Neural Nets",
    "24_Lineage_Frontier_Specialists_TTT": "24 · Frontier Specialists",
    "25_Lineage_Frontier_RSI_AntiCollapse": "25 · Frontier RSI",
    "26_Tutorial_1_Transaction_Walkthrough": "26 · Tut 1: Tx Crash",
    "27_Tutorial_2_Specialist_Decision_Tree": "27 · Tut 2: Gate Tree",
    "28_Tutorial_3_Reproduce_Stage_A_Next_B0_B1": "28 · Tut 3: Repro & Next",
}


# ---------------------------------------------------------------------------
# Frontmatter & File Parsing
# ---------------------------------------------------------------------------
def _unquote(s: str) -> str:
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    return s


def parse_simple_yaml(fm_text: str) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    current_key: Optional[str] = None
    for raw in fm_text.splitlines():
        line = raw.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        if re.match(r"^\s+-\s+", line):
            if current_key is None:
                continue
            item = _unquote(re.sub(r"^\s+-\s+", "", line).strip())
            if not isinstance(data.get(current_key), list):
                data[current_key] = []
            data[current_key].append(item)
            continue
        m = re.match(r"^([A-Za-z0-9_]+):\s*(.*)$", line)
        if m:
            k, v = m.group(1), m.group(2).strip()
            current_key = k
            if v in ("", "[]"):
                data[k] = []
            elif v.lower() == "null":
                data[k] = None
            elif v.startswith("[") and v.endswith("]"):
                inner = v[1:-1].strip()
                data[k] = [_unquote(x.strip()) for x in inner.split(",") if x.strip()] if inner else []
            else:
                data[k] = _unquote(v)
    return data


def extract_stem(val: Optional[str]) -> Optional[str]:
    if not val or not isinstance(val, str):
        return None
    m = WIKILINK_RE.search(val)
    return m.group(1).strip() if m else None


def file_short_sha(rel_path: str) -> Optional[str]:
    clean = rel_path.split("#")[0].strip()
    p = C7_ROOT / clean
    if p.is_file():
        return hashlib.sha256(p.read_bytes()).hexdigest()[:8]
    return None


# ---------------------------------------------------------------------------
# Monochrome-First Mermaid -> Inline SVG Compiler
# ---------------------------------------------------------------------------
def wrap_text(text: str, max_chars: int = 24) -> List[str]:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return [""]
    words = text.split(" ")
    lines: List[str] = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= max_chars:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    # Split any single overlong token cleanly
    final: List[str] = []
    for ln in lines:
        if len(ln) <= max_chars + 6:
            final.append(ln)
        else:
            for i in range(0, len(ln), max_chars):
                final.append(ln[i : i + max_chars])
    return final


def classify_node_tone(label: str) -> str:
    low = label.lower()
    if any(k in low for k in ("banned", "reject", "abort", "fail", "refuted", "fallback", "quarantined")):
        return "warn"
    if any(
        k in low
        for k in (
            "memcmp",
            "22/22",
            "admit",
            "atomic commit",
            "compounding ratio",
            "accepted state",
            "promoted",
            "promote new",
            "pinned llb_ext",
            "l0:",
            "materialize",
        )
    ):
        return "accent"
    return "neutral"


def svg_text_block(
    cx: float,
    cy: float,
    lines: List[str],
    font_size: float = 11.5,
    line_h: float = 15.0,
    fill: str = "var(--ink)",
    weight: str = "500",
    anchor: str = "middle",
) -> str:
    n = len(lines)
    start_y = cy - ((n - 1) * line_h) / 2.0 + font_size * 0.34
    parts = [
        f'<text x="{cx:.1f}" y="{start_y:.1f}" text-anchor="{anchor}" '
        f'font-size="{font_size}" font-weight="{weight}" fill="{fill}" '
        f'font-family="var(--font-sans)">'
    ]
    for i, ln in enumerate(lines):
        dy = "0" if i == 0 else f"{line_h:.1f}"
        parts.append(f'<tspan x="{cx:.1f}" dy="{dy}">{html.escape(ln)}</tspan>')
    parts.append("</text>")
    return "".join(parts)


def svg_defs(uid: str) -> str:
    return (
        "<defs>"
        f'<marker id="arr-{uid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--ink-muted)"/>'
        "</marker>"
        f'<marker id="arr-acc-{uid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--accent)"/>'
        "</marker>"
        f'<marker id="arr-warn-{uid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--warn)"/>'
        "</marker>"
        f'<pattern id="hatch-{uid}" width="6" height="6" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">'
        '<line x1="0" y1="0" x2="0" y2="6" stroke="var(--border)" stroke-width="1.2"/>'
        "</pattern>"
        "</defs>"
    )


def _node_style_attrs(tone: str, uid: str) -> Tuple[str, str, str]:
    if tone == "accent":
        return "var(--accent-soft)", "var(--accent)", "1.6"
    if tone == "warn":
        return "var(--warn-soft)", "var(--warn)", "1.4"
    return "var(--surface)", "var(--ink-faint)", "1.2"


def compile_sequence_svg(code: str, uid: str) -> str:
    participants: List[Tuple[str, str]] = []
    p_index: Dict[str, int] = {}
    events: List[Tuple[str, Any]] = []

    for raw in code.splitlines()[1:]:
        line = raw.strip()
        if not line:
            continue
        mp = re.match(r'^participant\s+(\w+)\s+as\s+"([^"]+)"$', line)
        if mp:
            pid, label = mp.group(1), mp.group(2)
            p_index[pid] = len(participants)
            participants.append((pid, label))
            continue
        mn = re.match(r'^Note\s+over\s+(\w+)\s*,\s*(\w+)\s*:\s*"([^"]+)"$', line)
        if mn:
            events.append(("note", (mn.group(1), mn.group(2), mn.group(3))))
            continue
        mm = re.match(r'^(\w+)\s*(->>|-->>|->)\s*(\w+)\s*:\s*"([^"]+)"$', line)
        if mm:
            events.append(("msg", (mm.group(1), mm.group(3), mm.group(4), "--" in mm.group(2))))
            continue

    n_p = max(len(participants), 1)
    col_w = 215.0
    margin_x = 30.0
    box_w = 176.0
    box_h = 46.0
    top_y = 22.0
    w = margin_x * 2 + (n_p - 1) * col_w + box_w
    xs = [margin_x + box_w / 2.0 + i * col_w for i in range(n_p)]

    cur_y = top_y + box_h + 36.0
    ev_layout: List[Tuple[str, float, Any]] = []
    for kind, payload in events:
        if kind == "note":
            ev_layout.append((kind, cur_y, payload))
            cur_y += 46.0
        else:
            src, dst, txt, dashed = payload
            span = abs(p_index.get(dst, 0) - p_index.get(src, 0))
            max_ch = 36 if span <= 1 else 58
            lines = wrap_text(txt, max_ch)
            h_need = max(46.0, 26.0 + len(lines) * 14.0)
            ev_layout.append((kind, cur_y + (len(lines) - 1) * 7.0, (src, dst, lines, dashed)))
            cur_y += h_need

    foot_y = cur_y + 10.0
    h = foot_y + box_h + 20.0

    els = [svg_defs(uid)]
    # Lifelines
    for i, (pid, label) in enumerate(participants):
        cx = xs[i]
        els.append(
            f'<line x1="{cx:.1f}" y1="{top_y + box_h:.1f}" x2="{cx:.1f}" y2="{foot_y:.1f}" '
            'stroke="var(--border-strong)" stroke-width="1.3" stroke-dasharray="4 4"/>'
        )
    # Header & Footer boxes
    for i, (pid, label) in enumerate(participants):
        cx = xs[i]
        lines = wrap_text(label, 21)
        tone = "accent" if pid in ("TX", "REC") else "neutral"
        fill, stroke, sw = _node_style_attrs(tone, uid)
        for by in (top_y, foot_y):
            els.append(
                f'<rect x="{cx - box_w/2:.1f}" y="{by:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" '
                f'rx="7" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            )
            els.append(svg_text_block(cx, by + box_h / 2.0, lines, font_size=11.0, line_h=14.0, weight="600"))

    # Events
    for kind, y, payload in ev_layout:
        if kind == "note":
            p1, p2, txt = payload
            x1 = min(xs[p_index[p1]], xs[p_index[p2]]) - 52.0
            x2 = max(xs[p_index[p1]], xs[p_index[p2]]) + 52.0
            nw = x2 - x1
            els.append(
                f'<rect x="{x1:.1f}" y="{y - 16:.1f}" width="{nw:.1f}" height="32" rx="6" '
                'fill="var(--warn-soft)" stroke="var(--warn)" stroke-width="1.2" stroke-dasharray="4 3"/>'
            )
            els.append(
                svg_text_block((x1 + x2) / 2.0, y, [txt], font_size=10.5, fill="var(--warn)", weight="600")
            )
        else:
            src, dst, lines, dashed = payload
            x1 = xs[p_index[src]]
            x2 = xs[p_index[dst]]
            dir_s = 1 if x2 >= x1 else -1
            xa = x1 + dir_s * 5.0
            xb = x2 - dir_s * 7.0
            dash_attr = ' stroke-dasharray="5 3"' if dashed else ""
            is_sig = any("SIGKILL" in l for l in lines)
            stroke = "var(--warn)" if is_sig else "var(--ink-muted)"
            marker = f"url(#arr-warn-{uid})" if is_sig else f"url(#arr-{uid})"
            els.append(
                f'<line x1="{xa:.1f}" y1="{y:.1f}" x2="{xb:.1f}" y2="{y:.1f}" '
                f'stroke="{stroke}" stroke-width="1.5"{dash_attr} marker-end="{marker}"/>'
            )
            mid_x = (xa + xb) / 2.0
            lw = max(len(l) for l in lines) * 6.0 + 14.0
            lh = len(lines) * 13.5 + 6.0
            label_cy = y - lh / 2.0 - 5.0
            els.append(
                f'<rect x="{mid_x - lw/2:.1f}" y="{label_cy - lh/2:.1f}" width="{lw:.1f}" height="{lh:.1f}" '
                'rx="4" fill="var(--bg)" fill-opacity="0.92"/>'
            )
            els.append(
                svg_text_block(
                    mid_x,
                    label_cy,
                    lines,
                    font_size=10.5,
                    line_h=13.5,
                    fill="var(--warn)" if is_sig else "var(--ink)",
                    weight="500",
                )
            )

    return (
        f'<svg class="mermaid-svg" viewBox="0 0 {w:.0f} {h:.0f}" '
        f'style="width:100%;max-width:{w:.0f}px;height:auto;display:block;margin:0 auto" '
        f'role="img" aria-label="Sequence mechanism diagram">{"".join(els)}</svg>'
    )


def compile_state_svg(code: str, uid: str) -> str:
    edges: List[Tuple[str, str, str]] = []
    states_order: List[str] = []

    def add_state(s: str) -> None:
        if s not in states_order:
            states_order.append(s)

    for raw in code.splitlines()[1:]:
        line = raw.strip()
        if not line:
            continue
        m = re.match(r'^(\[\*\]|\w+)\s*-->\s*(\[\*\]|\w+)(?:\s*:\s*"?([^"]+)"?)?$', line)
        if m:
            u, v, lbl = m.group(1), m.group(2), (m.group(3) or "").strip()
            u_id = "__START__" if u == "[*]" else u
            v_id = "__END__" if v == "[*]" else v
            add_state(u_id)
            add_state(v_id)
            edges.append((u_id, v_id, lbl))

    # Specialized clean horizontal-flow layout for our 2 state diagrams (03 & 20)
    # Build forward ranks ignoring self-loops and back-edges
    adj: Dict[str, List[str]] = defaultdict(list)
    for u, v, _ in edges:
        if u != v:
            adj[u].append(v)

    rank: Dict[str, int] = {}
    q: deque[str] = deque()
    if "__START__" in states_order:
        rank["__START__"] = 0
        q.append("__START__")
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in rank:
                rank[v] = rank[u] + 1
                q.append(v)
    for s in states_order:
        rank.setdefault(s, 0)
    if "__END__" in rank:
        rank["__END__"] = max(r for k, r in rank.items() if k != "__END__") + 1

    # Layout vertically (top-to-bottom) with clean right-side edge annotations — super crisp & readable!
    cols_by_rank: Dict[int, List[str]] = defaultdict(list)
    for s in states_order:
        cols_by_rank[rank[s]].append(s)

    max_rank = max(cols_by_rank.keys()) if cols_by_rank else 0
    box_w = 152.0
    box_h = 40.0
    row_gap = 68.0
    col_gap = 210.0

    # Compute node positions
    pos: Dict[str, Tuple[float, float]] = {}
    max_cols = max(len(v) for v in cols_by_rank.values()) if cols_by_rank else 1
    center_x = 180.0 if max_cols == 1 else 280.0
    top_pad = 36.0
    for r in range(max_rank + 1):
        nodes_r = cols_by_rank[r]
        y = top_pad + r * (box_h + row_gap) + box_h / 2.0
        if len(nodes_r) == 1:
            pos[nodes_r[0]] = (center_x, y)
        else:
            span = (len(nodes_r) - 1) * col_gap
            for i, s in enumerate(nodes_r):
                pos[s] = (center_x - span / 2.0 + i * col_gap, y)

    # Compute canvas bounds with room for side labels and back-edges
    n_back = sum(1 for u, v, _ in edges if u != v and rank[v] < rank[u])
    min_x = min(p[0] for p in pos.values()) - box_w / 2.0 - (95.0 + 78.0 * n_back)
    max_x = max(p[0] for p in pos.values()) + box_w / 2.0 + 300.0
    shift_x = 36.0 - min_x if min_x < 36.0 else 0.0
    for s in pos:
        pos[s] = (pos[s][0] + shift_x, pos[s][1])
    w = max_x + shift_x + 24.0
    h = top_pad + (max_rank + 1) * (box_h + row_gap) + 10.0

    els = [svg_defs(uid)]

    # Draw edges
    back_idx = 0
    for u, v, lbl in edges:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        is_warn = any(k in (v + " " + lbl).lower() for k in ("abort", "reject", "quarantined", "retire"))
        stroke = "var(--warn)" if is_warn else "var(--ink-muted)"
        marker = f"url(#arr-warn-{uid})" if is_warn else f"url(#arr-{uid})"

        if u == v:
            # Self-loop on right flank
            rx1 = x1 + box_w / 2.0
            path = (
                f"M {rx1:.1f} {y1 - 8:.1f} "
                f"C {rx1 + 56:.1f} {y1 - 28:.1f}, {rx1 + 56:.1f} {y1 + 28:.1f}, {rx1 + 2:.1f} {y1 + 10:.1f}"
            )
            els.append(
                f'<path d="{path}" fill="none" stroke="{stroke}" stroke-width="1.4" marker-end="{marker}"/>'
            )
            if lbl:
                lines = wrap_text(lbl, 30)
                lx = rx1 + 54.0
                els.append(
                    svg_text_block(lx, y1, lines, font_size=10.5, line_h=13.5, fill="var(--ink-muted)", anchor="start")
                )
        elif rank[v] < rank[u]:
            # Back-edge routed cleanly along left flank
            back_idx += 1
            flank_x = min(x1, x2) - box_w / 2.0 - 54.0 * back_idx
            sx = x1 - box_w / 2.0
            tx = x2 - box_w / 2.0 - 2.0
            path = f"M {sx:.1f} {y1:.1f} C {flank_x:.1f} {y1:.1f}, {flank_x:.1f} {y2:.1f}, {tx:.1f} {y2:.1f}"
            els.append(
                f'<path d="{path}" fill="none" stroke="var(--accent)" stroke-width="1.4" '
                f'stroke-dasharray="5 3" marker-end="url(#arr-acc-{uid})"/>'
            )
            if lbl:
                lines = wrap_text(lbl, 20)
                mid_y = (y1 + y2) / 2.0 + (18.0 if back_idx == 2 else -12.0)
                lw = max(len(l) for l in lines) * 5.8 + 14.0
                lh = len(lines) * 13.0 + 8.0
                lx = max(lw / 2.0 + 10.0, flank_x + 6.0)
                els.append(
                    f'<rect x="{lx - lw/2:.1f}" y="{mid_y - lh/2:.1f}" width="{lw:.1f}" height="{lh:.1f}" '
                    'rx="4" fill="var(--bg)" fill-opacity="0.95" stroke="var(--border)" stroke-width="0.8"/>'
                )
                els.append(
                    svg_text_block(lx, mid_y, lines, font_size=10.0, line_h=13.0, fill="var(--accent)")
                )
        else:
            # Forward edge
            r1 = 9.0 if u == "__START__" else box_h / 2.0
            r2 = 12.0 if v == "__END__" else box_h / 2.0
            sy = y1 + r1
            ty = y2 - r2 - 2.0
            mid_y = (sy + ty) / 2.0
            if abs(x1 - x2) < 1.0:
                path = f"M {x1:.1f} {sy:.1f} L {x2:.1f} {ty:.1f}"
                lbl_x = x1 + 14.0
                anchor = "start"
            else:
                path = f"M {x1:.1f} {sy:.1f} C {x1:.1f} {mid_y:.1f}, {x2:.1f} {mid_y:.1f}, {x2:.1f} {ty:.1f}"
                lbl_x = (x1 + x2) / 2.0 + (16.0 if x2 > x1 else -16.0)
                anchor = "start" if x2 > x1 else "end"
            els.append(
                f'<path d="{path}" fill="none" stroke="{stroke}" stroke-width="1.5" marker-end="{marker}"/>'
            )
            if lbl:
                lines = wrap_text(lbl, 34)
                els.append(
                    svg_text_block(
                        lbl_x,
                        mid_y,
                        lines,
                        font_size=10.5,
                        line_h=13.5,
                        fill="var(--warn)" if is_warn else "var(--ink-muted)",
                        anchor=anchor,
                    )
                )

    # Draw state nodes on top
    for s in states_order:
        cx, cy = pos[s]
        if s == "__START__":
            els.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" fill="var(--ink)"/>')
        elif s == "__END__":
            els.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="10" fill="none" stroke="var(--ink)" stroke-width="1.6"/>'
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="var(--ink)"/>'
            )
        else:
            tone = classify_node_tone(s)
            fill, stroke, sw = _node_style_attrs(tone, uid)
            els.append(
                f'<rect x="{cx - box_w/2:.1f}" y="{cy - box_h/2:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" '
                f'rx="10" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            )
            els.append(svg_text_block(cx, cy, [s], font_size=12.0, weight="600"))

    return (
        f'<svg class="mermaid-svg" viewBox="0 0 {w:.0f} {h:.0f}" '
        f'style="width:100%;max-width:{min(w, 740):.0f}px;height:auto;display:block;margin:0 auto" '
        f'role="img" aria-label="State transition diagram">{"".join(els)}</svg>'
    )


def _parse_node_token(tok: str) -> Tuple[str, Optional[str], str]:
    tok = tok.strip()
    m = re.match(r'^([A-Za-z0-9_]+)\s*\["([^"]+)"\]$', tok)
    if m:
        return m.group(1), m.group(2), "rect"
    m = re.match(r'^([A-Za-z0-9_]+)\s*\{"([^"]+)"\}$', tok)
    if m:
        return m.group(1), m.group(2), "diamond"
    m = re.match(r'^([A-Za-z0-9_]+)\s*\[([^\]]+)\]$', tok)
    if m:
        return m.group(1), m.group(2).strip('"'), "rect"
    m = re.match(r'^([A-Za-z0-9_]+)$', tok)
    if m:
        return m.group(1), None, "rect"
    return tok, tok, "rect"


def compile_flowchart_svg(code: str, uid: str) -> str:
    lines_raw = [ln.strip() for ln in code.splitlines() if ln.strip()]
    header = lines_raw[0]
    direction = "LR" if "LR" in header else "TD"

    nodes: Dict[str, Dict[str, Any]] = {}
    node_order: List[str] = []
    edges: List[Tuple[str, str, str, bool]] = []  # u, v, label, dashed

    def reg_node(tok: str) -> str:
        nid, lbl, shape = _parse_node_token(tok)
        if nid not in nodes:
            nodes[nid] = {"id": nid, "label": lbl or nid, "shape": shape}
            node_order.append(nid)
        else:
            if lbl:
                nodes[nid]["label"] = lbl
            if shape == "diamond":
                nodes[nid]["shape"] = "diamond"
        return nid

    edge_re = re.compile(
        r'^(.+?)\s*(?:-->\|"([^"]+)"\| |-->\|([^|]+)\||-\.\s*"([^"]+)"\s*\.->|-->|-.->)\s*(.+)$'
    )
    for ln in lines_raw[1:]:
        # Check edges carefully: support -->|"lbl"|, -. "lbl" .->, -->
        m = re.match(r'^(.+?)\s*-->\s*\|"([^"]*)"\|\s*(.+)$', ln)
        if m:
            u = reg_node(m.group(1))
            v = reg_node(m.group(3))
            edges.append((u, v, m.group(2).strip(), False))
            continue
        m = re.match(r'^(.+?)\s*-\.\s*"([^"]*)"\s*\.->\s*(.+)$', ln)
        if m:
            u = reg_node(m.group(1))
            v = reg_node(m.group(3))
            edges.append((u, v, m.group(2).strip(), True))
            continue
        m = re.match(r'^(.+?)\s*-->\s*(.+)$', ln)
        if m:
            u = reg_node(m.group(1))
            v = reg_node(m.group(2))
            edges.append((u, v, "", False))
            continue
        # Standalone node declaration
        if re.match(r'^[A-Za-z0-9_]+\s*[\[\{]', ln):
            reg_node(ln)

    # Topological layering (detecting back-edges via DFS so cycles like 08 never loop)
    adj: Dict[str, List[str]] = defaultdict(list)
    indeg: Dict[str, int] = {n: 0 for n in node_order}
    for u, v, _, _ in edges:
        adj[u].append(v)
        indeg[v] = indeg.get(v, 0) + 1

    # Detect back-edges relative to source-first DFS
    visited: set[str] = set()
    in_stack: set[str] = set()
    back_edges: set[Tuple[str, str]] = set()
    roots = [n for n in node_order if indeg[n] == 0] or node_order[:1]

    def dfs(u: str) -> None:
        visited.add(u)
        in_stack.add(u)
        for v in adj[u]:
            if v in in_stack:
                back_edges.add((u, v))
            elif v not in visited:
                dfs(v)
        in_stack.remove(u)

    for r in roots + node_order:
        if r not in visited:
            dfs(r)

    # Longest-path rank assignment on DAG (excluding back-edges)
    rank: Dict[str, int] = {n: 0 for n in node_order}
    for _ in range(len(node_order)):
        changed = False
        for u, v, _, _ in edges:
            if (u, v) in back_edges:
                continue
            if rank[v] < rank[u] + 1:
                rank[v] = rank[u] + 1
                changed = True
        if not changed:
            break

    # Size each node cleanly
    max_ch = 22 if direction == "LR" else 34
    for nid, nd in nodes.items():
        lines = wrap_text(nd["label"], max_ch)
        nd["lines"] = lines
        longest = max(len(l) for l in lines)
        bw = max(124.0, longest * 6.7 + 26.0)
        bh = max(44.0, len(lines) * 15.5 + 18.0)
        if nd["shape"] == "diamond":
            bw += 28.0
            bh += 12.0
        nd["w"] = bw
        nd["h"] = bh

    layers: Dict[int, List[str]] = defaultdict(list)
    for nid in node_order:
        layers[rank[nid]].append(nid)
    max_r = max(layers.keys()) if layers else 0

    # Improve ordering within layers to reduce crossings (barycenter by predecessors)
    for r in range(1, max_r + 1):
        prev_pos = {n: i for i, n in enumerate(layers[r - 1])}

        def bkey(nid: str) -> Tuple[float, int]:
            preds = [prev_pos[u] for u, v, _, _ in edges if v == nid and u in prev_pos]
            # For TD decision tree: keep non-leaf continuation spine to the left, leaf rejects to the right
            out_deg = sum(1 for u, v, _, _ in edges if u == nid and (u, v) not in back_edges)
            if direction == "TD" and len(layers[r]) == 2:
                return (0.0 if out_deg > 0 else 1.0, node_order.index(nid))
            return (sum(preds) / len(preds) if preds else 999.0, node_order.index(nid))

        layers[r].sort(key=bkey)

    pos: Dict[str, Tuple[float, float]] = {}
    els = [svg_defs(uid)]

    if direction == "LR":
        # Compute per-rank column widths and inter-rank gaps accommodating edge labels
        col_w = [max(nodes[n]["w"] for n in layers[r]) for r in range(max_r + 1)]
        gap_x: List[float] = []
        for r in range(max_r):
            lbls = [
                lbl for u, v, lbl, _ in edges
                if (u, v) not in back_edges and rank[u] == r and rank[v] == r + 1 and lbl
            ]
            if lbls:
                longest_el = max(max(len(l) for l in wrap_text(x, 20)) for x in lbls)
                gap_x.append(max(92.0, longest_el * 6.0 + 36.0))
            else:
                gap_x.append(54.0)

        pad_x = 24.0
        pad_y = 32.0
        row_gap = 34.0
        col_cx: List[float] = []
        cur_x = pad_x
        for r in range(max_r + 1):
            col_cx.append(cur_x + col_w[r] / 2.0)
            cur_x += col_w[r] + (gap_x[r] if r < max_r else 0.0)
        total_w = cur_x + pad_x

        col_h = [
            sum(nodes[n]["h"] for n in layers[r]) + max(0, len(layers[r]) - 1) * row_gap
            for r in range(max_r + 1)
        ]
        max_h = max(col_h) if col_h else 80.0
        has_back = bool(back_edges)
        has_skip = any((u, v) not in back_edges and rank[v] - rank[u] > 1 for u, v, _, _ in edges)
        total_h = max_h + pad_y * 2 + (44.0 if (has_back or has_skip) else 0.0)

        for r in range(max_r + 1):
            cur_y = pad_y + (max_h - col_h[r]) / 2.0
            for nid in layers[r]:
                nh = nodes[nid]["h"]
                pos[nid] = (col_cx[r], cur_y + nh / 2.0)
                cur_y += nh + row_gap

        # Draw edges (separating parallel edges sharing the same (u, v) cleanly)
        mid_canvas_y = pad_y + max_h / 2.0
        pair_totals: Dict[Tuple[str, str], int] = defaultdict(int)
        for u, v, _, _ in edges:
            pair_totals[(u, v)] += 1
        pair_seen: Dict[Tuple[str, str], int] = defaultdict(int)

        for u, v, lbl, dashed in edges:
            ux, uy = pos[u]
            vx, vy = pos[v]
            uw = nodes[u]["w"]
            vw = nodes[v]["w"]
            p_tot = pair_totals[(u, v)]
            p_idx = pair_seen[(u, v)]
            pair_seen[(u, v)] += 1
            is_warn = any(k in (lbl + " " + nodes[v]["label"]).lower() for k in ("fail", "refut", "banned", "mismatch", "reject", "pre-decision"))
            stroke = "var(--warn)" if is_warn else ("var(--accent)" if dashed else "var(--ink-muted)")
            marker = (
                f"url(#arr-warn-{uid})"
                if is_warn
                else (f"url(#arr-acc-{uid})" if dashed else f"url(#arr-{uid})")
            )
            dash_attr = ' stroke-dasharray="5 3"' if dashed else ""

            if (u, v) in back_edges:
                by = total_h - 18.0
                sx, sy = ux, uy + nodes[u]["h"] / 2.0
                tx, ty = vx, vy + nodes[v]["h"] / 2.0 + 3.0
                path = f"M {sx:.1f} {sy:.1f} C {sx:.1f} {by:.1f}, {tx:.1f} {by:.1f}, {tx:.1f} {ty:.1f}"
                els.append(
                    f'<path d="{path}" fill="none" stroke="var(--accent)" stroke-width="1.4" '
                    f'stroke-dasharray="5 3" marker-end="url(#arr-acc-{uid})"/>'
                )
            else:
                x1 = ux + uw / 2.0
                x2 = vx - vw / 2.0 - 2.0
                mid_x = (x1 + x2) / 2.0
                if p_tot > 1 and abs(uy - vy) < 1.5 and rank[v] - rank[u] == 1:
                    offset = (p_idx - (p_tot - 1) / 2.0) * 44.0
                    cy_ctrl = uy + offset
                    path = f"M {x1:.1f} {uy + offset * 0.25:.1f} Q {mid_x:.1f} {cy_ctrl:.1f}, {x2:.1f} {vy + offset * 0.25:.1f}"
                    ly = uy + offset * 0.72
                elif abs(uy - vy) < 1.5 and rank[v] - rank[u] == 1:
                    path = f"M {x1:.1f} {uy:.1f} L {x2:.1f} {vy:.1f}"
                    ly = uy
                elif rank[v] - rank[u] > 1:
                    # Skip-layer edge: route cleanly below bottom row or above top row to bypass middle columns
                    if uy >= mid_canvas_y:
                        arc_y = max(uy, pad_y + max_h) + 28.0
                        path = f"M {x1:.1f} {uy:.1f} C {x1 + 50:.1f} {arc_y:.1f}, {x2 - 50:.1f} {arc_y:.1f}, {x2:.1f} {vy:.1f}"
                        ly = arc_y - 4.0
                    else:
                        arc_y = max(14.0, min(uy, vy) - 38.0)
                        path = f"M {x1:.1f} {uy:.1f} C {x1 + 50:.1f} {arc_y:.1f}, {x2 - 50:.1f} {arc_y:.1f}, {x2:.1f} {vy:.1f}"
                        ly = arc_y + 6.0
                else:
                    path = f"M {x1:.1f} {uy:.1f} C {mid_x:.1f} {uy:.1f}, {mid_x:.1f} {vy:.1f}, {x2:.1f} {vy:.1f}"
                    ly = (uy + vy) / 2.0
                els.append(
                    f'<path d="{path}" fill="none" stroke="{stroke}" stroke-width="1.5"{dash_attr} marker-end="{marker}"/>'
                )
                if lbl:
                    el_lines = wrap_text(lbl, 20)
                    el_w = max(len(l) for l in el_lines) * 5.7 + 12.0
                    el_h = len(el_lines) * 12.5 + 6.0
                    # Place cleanly on the curve midpoint (with halo masking line) — avoids fanning label collisions
                    els.append(
                        f'<rect x="{mid_x - el_w/2:.1f}" y="{ly - el_h/2:.1f}" width="{el_w:.1f}" height="{el_h:.1f}" '
                        'rx="4" fill="var(--bg)" fill-opacity="0.96"/>'
                    )
                    els.append(
                        svg_text_block(
                            mid_x,
                            ly,
                            el_lines,
                            font_size=9.8,
                            line_h=12.5,
                            fill="var(--warn)" if is_warn else "var(--ink-muted)",
                        )
                    )
    else:
        # TD layout
        row_h = [max(nodes[n]["h"] for n in layers[r]) for r in range(max_r + 1)]
        gap_y: List[float] = []
        for r in range(max_r):
            has_lbl = any(
                lbl for u, v, lbl, d in edges
                if (u, v) not in back_edges and not d and rank[u] == r and rank[v] == r + 1 and lbl
            )
            gap_y.append(54.0 if has_lbl else 38.0)

        col_gap = 26.0
        pad_x = 34.0
        pad_y = 24.0
        row_w = [
            sum(nodes[n]["w"] for n in layers[r]) + max(0, len(layers[r]) - 1) * col_gap
            for r in range(max_r + 1)
        ]
        max_w = max(row_w) if row_w else 240.0
        has_back = bool(back_edges)
        has_dashed = any(d for _, _, _, d in edges)
        left_extra = 120.0 if has_back else 0.0
        right_extra = 220.0 if has_dashed else 0.0
        total_w = max_w + pad_x * 2 + left_extra + right_extra

        row_cy: List[float] = []
        cur_y = pad_y
        for r in range(max_r + 1):
            row_cy.append(cur_y + row_h[r] / 2.0)
            cur_y += row_h[r] + (gap_y[r] if r < max_r else 0.0)
        total_h = cur_y + pad_y

        base_cx = pad_x + left_extra + max_w / 2.0
        for r in range(max_r + 1):
            cur_x = base_cx - row_w[r] / 2.0
            for nid in layers[r]:
                nw = nodes[nid]["w"]
                pos[nid] = (cur_x + nw / 2.0, row_cy[r])
                cur_x += nw + col_gap

        # Draw edges
        for u, v, lbl, dashed in edges:
            ux, uy = pos[u]
            vx, vy = pos[v]
            uh = nodes[u]["h"]
            vh = nodes[v]["h"]
            is_warn = any(k in (lbl + " " + nodes[v]["label"]).lower() for k in ("no ", "reject", "timeout", "regression", "keep kv"))
            stroke = "var(--warn)" if is_warn else ("var(--accent)" if dashed else "var(--ink-muted)")
            marker = (
                f"url(#arr-warn-{uid})"
                if is_warn
                else (f"url(#arr-acc-{uid})" if dashed else f"url(#arr-{uid})")
            )

            if (u, v) in back_edges:
                flank_x = min(ux - nodes[u]["w"] / 2.0, vx - nodes[v]["w"] / 2.0) - 46.0
                sx = ux - nodes[u]["w"] / 2.0
                tx = vx - nodes[v]["w"] / 2.0 - 2.0
                path = f"M {sx:.1f} {uy:.1f} C {flank_x:.1f} {uy:.1f}, {flank_x:.1f} {vy:.1f}, {tx:.1f} {vy:.1f}"
                els.append(
                    f'<path d="{path}" fill="none" stroke="var(--warn)" stroke-width="1.4" '
                    f'stroke-dasharray="5 3" marker-end="url(#arr-warn-{uid})"/>'
                )
                if lbl:
                    el_lines = wrap_text(lbl, 18)
                    mid_y = (uy + vy) / 2.0
                    el_w = max(len(l) for l in el_lines) * 5.6 + 10.0
                    el_h = len(el_lines) * 12.5 + 6.0
                    lx = max(el_w / 2.0 + 8.0, flank_x + 4.0)
                    els.append(
                        f'<rect x="{lx - el_w/2:.1f}" y="{mid_y - el_h/2:.1f}" width="{el_w:.1f}" height="{el_h:.1f}" '
                        'rx="4" fill="var(--bg)" fill-opacity="0.95" stroke="var(--border)" stroke-width="0.8"/>'
                    )
                    els.append(svg_text_block(lx, mid_y, el_lines, font_size=9.8, line_h=12.5, fill="var(--warn)"))
            elif dashed:
                # Route dashed invariant cleanly along right flank
                flank_x = max(ux + nodes[u]["w"] / 2.0, vx + nodes[v]["w"] / 2.0) + 34.0
                sx = ux + nodes[u]["w"] / 2.0
                tx = vx + nodes[v]["w"] / 2.0 + 2.0
                path = f"M {sx:.1f} {uy:.1f} C {flank_x:.1f} {uy:.1f}, {flank_x:.1f} {vy:.1f}, {tx:.1f} {vy:.1f}"
                els.append(
                    f'<path d="{path}" fill="none" stroke="var(--accent)" stroke-width="1.5" '
                    f'stroke-dasharray="5 3" marker-end="url(#arr-acc-{uid})"/>'
                )
                if lbl:
                    el_lines = wrap_text(lbl, 26)
                    mid_y = (uy + vy) / 2.0
                    els.append(
                        svg_text_block(
                            flank_x + 8.0, mid_y, el_lines, font_size=10.2, line_h=13.5, fill="var(--accent)", anchor="start", weight="600"
                        )
                    )
            else:
                y1 = uy + uh / 2.0
                y2 = vy - vh / 2.0 - 2.0
                mid_y = (y1 + y2) / 2.0
                if abs(ux - vx) < 1.5:
                    path = f"M {ux:.1f} {y1:.1f} L {vx:.1f} {y2:.1f}"
                else:
                    path = f"M {ux:.1f} {y1:.1f} C {ux:.1f} {mid_y:.1f}, {vx:.1f} {mid_y:.1f}, {vx:.1f} {y2:.1f}"
                els.append(
                    f'<path d="{path}" fill="none" stroke="{stroke}" stroke-width="1.5" marker-end="{marker}"/>'
                )
                if lbl:
                    el_lines = wrap_text(lbl, 26)
                    el_w = max(len(l) for l in el_lines) * 5.6 + 10.0
                    el_h = len(el_lines) * 12.5 + 5.0
                    lx = (ux + vx) / 2.0
                    if abs(ux - vx) < 1.5:
                        els.append(
                            f'<rect x="{lx - el_w/2:.1f}" y="{mid_y - el_h/2:.1f}" width="{el_w:.1f}" height="{el_h:.1f}" '
                            'rx="4" fill="var(--bg)" fill-opacity="0.95"/>'
                        )
                        els.append(
                            svg_text_block(lx, mid_y, el_lines, font_size=9.8, line_h=12.5, fill="var(--warn)" if is_warn else "var(--ink-muted)")
                        )
                    else:
                        els.append(
                            f'<rect x="{lx - el_w/2:.1f}" y="{mid_y - el_h/2:.1f}" width="{el_w:.1f}" height="{el_h:.1f}" '
                            'rx="4" fill="var(--bg)" fill-opacity="0.95"/>'
                        )
                        els.append(
                            svg_text_block(lx, mid_y, el_lines, font_size=9.8, line_h=12.5, fill="var(--warn)" if is_warn else "var(--ink-muted)")
                        )

    # Draw node boxes on top
    for nid in node_order:
        nd = nodes[nid]
        cx, cy = pos[nid]
        bw, bh = nd["w"], nd["h"]
        tone = classify_node_tone(nd["label"])
        fill, stroke, sw = _node_style_attrs(tone, uid)
        if nd["shape"] == "diamond":
            pts = (
                f"{cx:.1f},{cy - bh/2:.1f} {cx + bw/2:.1f},{cy:.1f} "
                f"{cx:.1f},{cy + bh/2:.1f} {cx - bw/2:.1f},{cy:.1f}"
            )
            els.append(
                f'<polygon points="{pts}" fill="var(--surface-2)" stroke="var(--accent)" stroke-width="1.5"/>'
            )
        else:
            dash = ' stroke-dasharray="4 3"' if tone == "warn" else ""
            els.append(
                f'<rect x="{cx - bw/2:.1f}" y="{cy - bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                f'rx="7" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
            )
        els.append(svg_text_block(cx, cy, nd["lines"], font_size=11.0, line_h=14.5, weight="500"))

    min_w = min(int(total_w), 760) if total_w > 940 else 0
    min_style = f"min-width:{min_w}px;" if min_w else ""
    return (
        f'<svg class="mermaid-svg" viewBox="0 0 {total_w:.0f} {total_h:.0f}" '
        f'style="width:100%;{min_style}max-width:{min(total_w, 960):.0f}px;height:auto;display:block;margin:0 auto" '
        f'role="img" aria-label="Architecture mechanism diagram">{"".join(els)}</svg>'
    )


def compile_mermaid_to_svg(code: str, uid: str) -> str:
    first = next((ln.strip() for ln in code.splitlines() if ln.strip()), "")
    if first.startswith("sequenceDiagram"):
        return compile_sequence_svg(code, uid)
    if first.startswith("stateDiagram"):
        return compile_state_svg(code, uid)
    return compile_flowchart_svg(code, uid)


# ---------------------------------------------------------------------------
# Lightweight Markdown + Inline Math + Wikilink Renderer
# ---------------------------------------------------------------------------
LATEX_SYMBOLS = {
    r"\cdot": "·",
    r"\times": "×",
    r"\in": "∈",
    r"\notin": "∉",
    r"\cap": "∩",
    r"\cup": "∪",
    r"\subset": "⊂",
    r"\subseteq": "⊆",
    r"\ge": "≥",
    r"\geq": "≥",
    r"\le": "≤",
    r"\leq": "≤",
    r"\ne": "≠",
    r"\neq": "≠",
    r"\approx": "≈",
    r"\pm": "±",
    r"\to": "→",
    r"\rightarrow": "→",
    r"\Rightarrow": "⇒",
    r"\iff": "⟺",
    r"\emptyset": "∅",
    r"\infty": "∞",
    r"\Theta": "Θ",
    r"\Omega": "Ω",
    r"\Delta": "Δ",
    r"\Sigma": "Σ",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\ell": "ℓ",
    r"\sup": "sup",
    r"\inf": "inf",
    r"\max": "max",
    r"\min": "min",
    r"\ln": "ln",
    r"\log": "log",
}


def render_math_expr(expr: str) -> str:
    s = expr.strip()
    # Replace \text{...} and \mathrm{...}
    s = re.sub(r"\\(?:text|mathrm|operatorname)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"<strong>\1</strong>", s)
    for k, v in LATEX_SYMBOLS.items():
        s = re.sub(re.escape(k) + r"(?![A-Za-z])", v, s)
    # Escape remaining HTML safely except our tags
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = s.replace("&lt;strong&gt;", "<strong>").replace("&lt;/strong&gt;", "</strong>")
    # Subscripts & superscripts
    s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9*])", r"<sup>\1</sup>", s)
    s = s.replace(r"\{", "{").replace(r"\}", "}").replace(r"\,", " ")
    return f'<span class="math">{s}</span>'


def render_inline(text: str, titles_by_stem: Dict[str, str]) -> str:
    # Protect inline code first
    code_slots: List[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        inner = m.group(1)
        # Inside inline code, if it contains [[wikilink]], render the wikilinks nicely outside code
        if "[[" in inner and "]]" in inner:
            # Handle Zoom Navigation lines like `Parent: [[00_MOC...]]`
            parts = WIKILINK_RE.split(inner)
            # Fall through if complex; otherwise render inline
            replaced = WIKILINK_RE.sub(lambda wm: _render_wikilink(wm, titles_by_stem), html.escape(inner))
            code_slots.append(f'<span class="meta-inline">{replaced}</span>')
        else:
            code_slots.append(f"<code>{html.escape(inner)}</code>")
        return f"\x00CODE{len(code_slots)-1}\x00"

    s = re.sub(r"`([^`]+)`", _stash_code, text)

    # Protect inline math $...$
    math_slots: List[str] = []

    def _stash_math(m: re.Match[str]) -> str:
        math_slots.append(render_math_expr(m.group(1)))
        return f"\x00MATH{len(math_slots)-1}\x00"

    s = re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)", _stash_math, s)

    # Escape HTML
    s = html.escape(s)

    # Wikilinks [[stem|alias]]
    s = WIKILINK_RE.sub(lambda wm: _render_wikilink(wm, titles_by_stem), s)

    # Bold & italic
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)

    # Restore slots
    for i, mhtml in enumerate(math_slots):
        s = s.replace(f"\x00MATH{i}\x00", mhtml)
    for i, chtml in enumerate(code_slots):
        s = s.replace(f"\x00CODE{i}\x00", chtml)
    return s


def _render_wikilink(m: re.Match[str], titles_by_stem: Dict[str, str]) -> str:
    stem = m.group(1).strip()
    alias = m.group(3)
    label = alias.strip() if alias else SHORT_LABELS.get(stem, titles_by_stem.get(stem, stem))
    if stem in titles_by_stem:
        return (
            f'<button type="button" class="wikilink" data-nav="{html.escape(stem)}" '
            f'title="{html.escape(titles_by_stem[stem])}">{html.escape(label)}</button>'
        )
    return f'<span class="wikilink-missing">{html.escape(label)}</span>'


def render_markdown(body: str, stem: str, titles_by_stem: Dict[str, str]) -> Tuple[str, str]:
    """Return (lead_paragraph_plain, rendered_html_body). Strips duplicate H1 and Zoom nav banner."""
    lines = body.splitlines()
    out: List[str] = []
    lead_plain = ""
    i = 0
    diag_idx = 0
    skipped_h1 = False

    while i < len(lines):
        ln = lines[i]
        stripped = ln.strip()

        # Skip empty
        if not stripped:
            i += 1
            continue

        # Skip top H1 (rendered cleanly in article header)
        if not skipped_h1 and stripped.startswith("# "):
            skipped_h1 = True
            i += 1
            continue

        # Skip redundant Zoom Navigation / Zoom Out line (already rendered in interactive Breadcrumb + Zoom cards)
        if stripped.startswith("**Zoom Navigation:**") or stripped.startswith("**Zoom Out:**") or stripped.startswith("> **Zoom Out:**") or stripped.startswith("> **Zoom Navigation:**"):
            i += 1
            continue

        # Fenced code block (mermaid, ascii/text, bash/c/lean)
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            block_lines: List[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block_lines.append(lines[i])
                i += 1
            i += 1  # consume closing fence
            code_txt = "\n".join(block_lines)
            if lang == "mermaid":
                diag_idx += 1
                uid = f"{stem[:12]}-{diag_idx}"
                uid = re.sub(r"[^A-Za-z0-9_-]", "", uid)
                svg = compile_mermaid_to_svg(code_txt, uid)
                out.append(
                    f'<figure class="diagram-card">'
                    f'<div class="diagram-scroll">{svg}</div>'
                    f'<figcaption class="diagram-caption">Mechanism diagram · rendered inline SVG</figcaption>'
                    f"</figure>"
                )
            elif lang in ("text", "ascii", "plain", ""):
                out.append(
                    f'<figure class="ascii-card">'
                    f'<pre><code>{html.escape(code_txt)}</code></pre>'
                    f'<figcaption class="diagram-caption">Structured layout / tabular specification</figcaption>'
                    f"</figure>"
                )
            else:
                out.append(
                    f'<div class="code-card"><div class="code-lang">{html.escape(lang)}</div>'
                    f'<pre><code>{html.escape(code_txt)}</code></pre></div>'
                )
            continue

        # Headings
        hm = re.match(r"^(#{2,4})\s+(.*)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            out.append(f"<h{lvl}>{render_inline(hm.group(2), titles_by_stem)}</h{lvl}>")
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            out.append(f"<blockquote>{render_inline(' '.join(q_lines), titles_by_stem)}</blockquote>")
            continue

        # Table
        if "|" in stripped and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]):
            def split_row(r: str) -> List[str]:
                r = r.strip()
                if r.startswith("|"):
                    r = r[1:]
                if r.endswith("|"):
                    r = r[:-1]
                return [c.strip() for c in r.split("|")]

            headers = split_row(lines[i])
            aligns_raw = split_row(lines[i + 1])
            aligns = []
            for a in aligns_raw:
                if a.endswith(":") and a.startswith(":"):
                    aligns.append("center")
                elif a.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(split_row(lines[i]))
                i += 1
            th_html = "".join(
                f'<th style="text-align:{aligns[c] if c < len(aligns) else "left"}">'
                f"{render_inline(hcell, titles_by_stem)}</th>"
                for c, hcell in enumerate(headers)
            )
            tr_html = []
            for r in rows:
                tds = "".join(
                    f'<td style="text-align:{aligns[c] if c < len(aligns) else "left"}">'
                    f"{render_inline(cell, titles_by_stem)}</td>"
                    for c, cell in enumerate(r)
                )
                tr_html.append(f"<tr>{tds}</tr>")
            out.append(
                f'<div class="table-wrap"><table><thead><tr>{th_html}</tr></thead>'
                f'<tbody>{"".join(tr_html)}</tbody></table></div>'
            )
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                item_txt = re.sub(r"^\s*[-*]\s+", "", lines[i]).strip()
                items.append(f"<li>{render_inline(item_txt, titles_by_stem)}</li>")
                i += 1
            out.append(f"<ul>{''.join(items)}</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_txt = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                items.append(f"<li>{render_inline(item_txt, titles_by_stem)}</li>")
                i += 1
            out.append(f"<ol>{''.join(items)}</ol>")
            continue

        # Paragraph
        p_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("```")
                or nxt.startswith(">")
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or ("|" in nxt and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]))
            ):
                break
            p_lines.append(nxt)
            i += 1
        p_text = " ".join(p_lines)
        if not lead_plain:
            lead_plain = re.sub(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", lambda m: m.group(2) or SHORT_LABELS.get(m.group(1), m.group(1)), p_text)
            lead_plain = re.sub(r"[`*]", "", lead_plain)
            out.append(f'<p class="lead">{render_inline(p_text, titles_by_stem)}</p>')
        else:
            out.append(f"<p>{render_inline(p_text, titles_by_stem)}</p>")

    return lead_plain, "\n".join(out)


# ---------------------------------------------------------------------------
# Deterministic Layered Graph Coordinates (Zero Spaghetti Overlap)
# ---------------------------------------------------------------------------
def compute_graph_positions() -> Dict[str, Tuple[int, int]]:
    """Hand-tuned spacious hierarchical coordinates (1440 x 860 virtual canvas)."""
    return {
        # Tier 0: Root Apex
        "00_MOC_Minsky_Ceiling_7_Roof": (720, 74),

        # Tier 1: Four Major Branches beneath Root
        # Primary Sources (far left cluster)
        "22_Lineage_Early_Computation": (110, 215),
        "23_Lineage_Early_Neural_Nets": (275, 215),
        "24_Lineage_Frontier_Specialists_TTT": (110, 310),
        "25_Lineage_Frontier_RSI_AntiCollapse": (275, 310),

        # Roof & Laws (center-left)
        "01_Defensible_Roof_Kg": (475, 225),
        "02_Verification_Bottleneck": (645, 225),
        "03_Governing_Transactional_Law": (560, 345),
        "04_Twenty_Killed_Myths": (815, 225),

        # Four Ranked Loops (center-right)
        "05_Loops_Overview": (1010, 265),

        # Tutorials (far right)
        "26_Tutorial_1_Transaction_Walkthrough": (1275, 225),
        "27_Tutorial_2_Specialist_Decision_Tree": (1275, 305),
        "28_Tutorial_3_Reproduce_Stage_A_Next_B0_B1": (1275, 385),

        # Tier 2a: 8 Concrete Mechanisms under 03_Governing_Transactional_Law (2 tidy rows of 4)
        "14_LlbExtensionV1_112B": (125, 525),
        "15_Six_Seals_Single_Materializer": (305, 525),
        "16_Three_Level_TCB": (485, 525),
        "17_Effect_Matrix_KV_Provenance": (665, 525),

        "18_Atomic_Additive_Work_Ledger": (125, 635),
        "19_Lossless_Belnap_Compaction": (305, 635),
        "20_Eight_Active_LOO_GC": (485, 635),
        "21_Lean_437_Diff_Corpus": (665, 635),

        # Tier 2b: Loops A, B, C, D under 05_Loops_Overview
        "06_Loop_A_Kernel_RSI": (885, 455),
        "07_Loop_B_Parent_Memory_Discovery": (1055, 455),
        "08_Loop_C_Typed_Search_HGM": (1225, 455),
        "09_Loop_D_Specialists_Hub": (1055, 575),

        # Tier 3: Loop D Specialists under 09_Loop_D_Specialists_Hub (spacious 166px pitch, 0 overlap)
        "10_Specialist_From_Docs": (825, 725),
        "11_Specialist_In_Time_JIT": (991, 725),
        "12_Specialist_From_Verified_Traces": (1157, 725),
        "13_Compile_vs_Interpret_Law": (1323, 725),
    }


def load_vault() -> Dict[str, Any]:
    md_files = sorted(
        p for p in VAULT_DIR.rglob("*.md")
        if p.name not in SKIP_FILES and ".obsidian" not in p.parts
    )
    raw_nodes: Dict[str, Tuple[Path, Dict[str, Any], str]] = {}
    titles_by_stem: Dict[str, str] = {}

    for p in md_files:
        text = p.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{p} missing YAML frontmatter"
        end_idx = text.find("\n---\n", 4)
        fm = parse_simple_yaml(text[4:end_idx])
        body = text[end_idx + 5 :]
        raw_nodes[p.stem] = (p, fm, body)
        titles_by_stem[p.stem] = str(fm.get("title", p.stem))

    positions = compute_graph_positions()
    nodes_out: Dict[str, Dict[str, Any]] = {}
    backlinks: Dict[str, List[str]] = defaultdict(list)

    # First collect all body wikilinks for backlinks
    for stem, (p, fm, body) in raw_nodes.items():
        refs = set()
        for m in WIKILINK_RE.finditer(body):
            t = m.group(1).strip()
            if t in raw_nodes and t != stem:
                refs.add(t)
        for key in ("parent", "children", "related", "sources"):
            val = fm.get(key)
            if isinstance(val, str):
                t = extract_stem(val)
                if t and t in raw_nodes and t != stem:
                    refs.add(t)
            elif isinstance(val, list):
                for item in val:
                    t = extract_stem(item)
                    if t and t in raw_nodes and t != stem:
                        refs.add(t)
        for t in sorted(refs):
            backlinks[t].append(stem)

    for stem, (p, fm, body) in sorted(raw_nodes.items()):
        rel = p.relative_to(VAULT_DIR)
        folder = "00_MOC" if len(rel.parts) == 1 else "/".join(rel.parts[:-1])
        parent = extract_stem(fm.get("parent"))
        children = [c for c in (extract_stem(x) for x in fm.get("children", [])) if c]
        related = [r for r in (extract_stem(x) for x in fm.get("related", [])) if r]
        sources = [s for s in (extract_stem(x) for x in fm.get("sources", [])) if s]
        things_list = []
        for th in fm.get("things", []):
            clean = th.split("#")[0].strip()
            things_list.append(
                {
                    "label": th,
                    "href": (C7_ROOT / clean).as_uri(),
                    "sha": file_short_sha(th),
                }
            )
        lead_plain, body_html = render_markdown(body, stem, titles_by_stem)
        search_plain = re.sub(r"<[^>]+>", " ", body_html)
        search_plain = re.sub(r"\s+", " ", html.unescape(search_plain)).strip()

        gx, gy = positions.get(stem, (720, 420))
        nodes_out[stem] = {
            "stem": stem,
            "id": fm.get("id", stem),
            "title": titles_by_stem[stem],
            "short": SHORT_LABELS.get(stem, titles_by_stem[stem]),
            "level": str(fm.get("level", "")),
            "folder": folder,
            "rel_path": rel.as_posix(),
            "file_uri": p.as_uri(),
            "parent": parent,
            "children": children,
            "related": related,
            "sources": sources,
            "backlinks": sorted(set(backlinks[stem])),
            "things": things_list,
            "epistemic_tag": fm.get("epistemic_tag", ""),
            "tags": fm.get("tags", []),
            "lead": lead_plain,
            "html": body_html,
            "search": (titles_by_stem[stem] + " " + stem + " " + search_plain).lower(),
            "gx": gx,
            "gy": gy,
        }

    # Build folder groups
    groups = []
    for fkey, flabel in FOLDER_ORDER:
        items = [s for s in sorted(nodes_out.keys()) if nodes_out[s]["folder"] == fkey]
        if items:
            groups.append({"key": fkey, "label": flabel, "nodes": items})

    return {
        "root": ROOT_NODE,
        "node_count": len(nodes_out),
        "groups": groups,
        "trails": READING_TRAILS,
        "nodes": nodes_out,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Minsky Ceiling 7.0+ — Knowledge Graph Vault</title>
<style>
  :root {
    --bg: #FFFFFF;
    --sidebar: #F7F7F5;
    --surface: #FBFAF8;
    --surface-2: #F1F0EC;
    --ink: #37352F;
    --ink-muted: #6B6860;
    --ink-faint: #9A968E;
    --border: #E6E5E1;
    --border-strong: #D3D1CB;
    --accent: #2563EB;
    --accent-soft: rgba(37, 99, 235, 0.08);
    --accent-ring: rgba(37, 99, 235, 0.25);
    --warn: #B45309;
    --warn-soft: rgba(180, 83, 9, 0.09);
    --shadow-sm: 0 1px 2px rgba(15, 15, 15, 0.04);
    --shadow-md: 0 6px 24px rgba(15, 15, 15, 0.08);
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", Roboto, Helvetica, Arial, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --radius: 8px;
  }
  [data-theme="dark"] {
    --bg: #191919;
    --sidebar: #202020;
    --surface: #242424;
    --surface-2: #2C2C2C;
    --ink: #E3E2DF;
    --ink-muted: #A3A19B;
    --ink-faint: #74726C;
    --border: #313131;
    --border-strong: #454545;
    --accent: #60A5FA;
    --accent-soft: rgba(96, 165, 250, 0.12);
    --accent-ring: rgba(96, 165, 250, 0.30);
    --warn: #D97706;
    --warn-soft: rgba(217, 119, 6, 0.14);
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.25);
    --shadow-md: 0 8px 28px rgba(0, 0, 0, 0.45);
  }
  *, *::before, *::after { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: var(--bg); color: var(--ink);
    font-family: var(--font-sans); font-size: 15px; line-height: 1.65;
    -webkit-font-smoothing: antialiased;
  }
  button {
    font-family: inherit; color: inherit; background: none; border: none;
    cursor: pointer; padding: 0; font-size: inherit;
  }
  button:focus-visible, a:focus-visible, input:focus-visible {
    outline: 2px solid var(--accent); outline-offset: 2px;
  }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }

  /* App Shell */
  .app {
    display: grid;
    grid-template-columns: 268px minmax(0, 1fr) 280px;
    grid-template-rows: 52px minmax(0, 1fr);
    height: 100vh; width: 100%; overflow: hidden;
  }
  .app.graph-mode {
    grid-template-columns: 268px minmax(0, 1fr);
  }
  .app.graph-mode .right-rail { display: none; }

  /* Top Bar */
  .topbar {
    grid-column: 1 / -1;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 0 16px; border-bottom: 1px solid var(--border);
    background: var(--bg); z-index: 30; min-width: 0;
  }
  .topbar-left {
    display: flex; align-items: center; gap: 8px; min-width: 0; flex: 1;
  }
  .topbar-right {
    display: flex; align-items: center; gap: 6px; flex-shrink: 0;
  }
  .icon-btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    height: 32px; padding: 0 10px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--bg);
    color: var(--ink); font-size: 13px; font-weight: 500;
    transition: background 0.12s, border-color 0.12s;
  }
  .icon-btn:hover { background: var(--surface-2); border-color: var(--border-strong); }
  .icon-btn:disabled { opacity: 0.38; cursor: default; }
  .icon-btn.active {
    background: var(--accent-soft); border-color: var(--accent); color: var(--accent);
  }
  .mobile-only { display: none; }

  /* Zoom Breadcrumb Bar */
  .breadcrumbs {
    display: flex; align-items: center; gap: 4px;
    overflow-x: auto; scrollbar-width: none; min-width: 0;
    font-size: 13px; color: var(--ink-muted); padding: 2px 0;
  }
  .breadcrumbs::-webkit-scrollbar { display: none; }
  .crumb-btn {
    white-space: nowrap; padding: 3px 7px; border-radius: 5px;
    color: var(--ink-muted); font-weight: 500;
  }
  .crumb-btn:hover { background: var(--surface-2); color: var(--ink); }
  .crumb-btn.current { color: var(--ink); font-weight: 600; }
  .crumb-sep { color: var(--ink-faint); user-select: none; }

  /* Segmented Mode Switch */
  .seg {
    display: inline-flex; padding: 2px; border-radius: 7px;
    background: var(--surface-2); border: 1px solid var(--border);
  }
  .seg-btn {
    padding: 4px 11px; border-radius: 5px; font-size: 12.5px; font-weight: 500;
    color: var(--ink-muted);
  }
  .seg-btn.active {
    background: var(--bg); color: var(--ink); box-shadow: var(--shadow-sm);
  }

  /* Left Navigation Sidebar */
  .left-rail {
    background: var(--sidebar); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; min-height: 0; overflow: hidden;
  }
  .vault-brand {
    padding: 14px 16px 10px; border-bottom: 1px solid var(--border);
  }
  .vault-title {
    font-size: 13.5px; font-weight: 600; color: var(--ink); letter-spacing: -0.01em;
  }
  .vault-sub {
    font-size: 11.5px; color: var(--ink-muted); margin-top: 2px;
  }
  .search-wrap { padding: 10px 12px; border-bottom: 1px solid var(--border); }
  .search-input {
    width: 100%; padding: 7px 10px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--bg);
    color: var(--ink); font-size: 13px;
  }
  .search-input::placeholder { color: var(--ink-faint); }
  .nav-scroll { flex: 1; overflow-y: auto; padding: 10px 8px 24px; }

  .nav-section-label {
    font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--ink-faint); padding: 10px 8px 5px;
  }
  .trail-btn {
    width: 100%; text-align: left; padding: 7px 9px; border-radius: 6px;
    display: block; margin-bottom: 2px;
  }
  .trail-btn:hover { background: var(--surface-2); }
  .trail-btn.active { background: var(--accent-soft); }
  .trail-name { font-size: 12.5px; font-weight: 500; color: var(--ink); display: block; }
  .trail-btn.active .trail-name { color: var(--accent); }
  .trail-desc { font-size: 11px; color: var(--ink-muted); display: block; margin-top: 1px; line-height: 1.35; }

  .folder-group { margin-top: 6px; }
  .folder-toggle {
    width: 100%; display: flex; align-items: center; justify-content: space-between;
    padding: 5px 8px; border-radius: 5px; font-size: 11.5px; font-weight: 600;
    color: var(--ink-muted); text-align: left;
  }
  .folder-toggle:hover { background: var(--surface-2); color: var(--ink); }
  .folder-items { padding-left: 4px; margin-top: 2px; }
  .folder-items.collapsed { display: none; }
  .nav-node {
    width: 100%; display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 5px 8px; border-radius: 5px; text-align: left;
    font-size: 12.8px; color: var(--ink); line-height: 1.35;
  }
  .nav-node:hover { background: var(--surface-2); }
  .nav-node.active {
    background: var(--accent-soft); color: var(--accent); font-weight: 600;
  }
  .nav-dot {
    width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0;
    background: var(--border-strong);
  }
  .nav-node.active .nav-dot { background: var(--accent); }
  .nav-dot.warn { background: var(--warn); }

  /* Main Note Canvas */
  .main-pane {
    min-width: 0; min-height: 0; overflow-y: auto; background: var(--bg);
    display: flex; flex-direction: column;
  }
  .trail-banner {
    display: none; align-items: center; justify-content: space-between; gap: 12px;
    padding: 9px 24px; background: var(--surface); border-bottom: 1px solid var(--border);
    font-size: 12.5px; flex-wrap: wrap;
  }
  .trail-banner.visible { display: flex; }
  .trail-banner-info { display: flex; align-items: center; gap: 8px; color: var(--ink); }
  .trail-step-pill {
    font-family: var(--font-mono); font-size: 11px; padding: 2px 7px;
    border-radius: 4px; background: var(--accent-soft); color: var(--accent); font-weight: 600;
  }
  .trail-banner-actions { display: flex; align-items: center; gap: 6px; }

  .note-wrap {
    width: 100%; max-width: 780px; margin: 0 auto;
    padding: 36px 40px 72px;
  }
  .note-meta-row {
    display: flex; align-items: center; flex-wrap: wrap; gap: 8px;
    margin-bottom: 10px; font-size: 12px; color: var(--ink-muted);
  }
  .meta-level {
    font-family: var(--font-mono); font-size: 11px; font-weight: 600;
    color: var(--ink-muted); padding: 2px 7px; border-radius: 4px;
    background: var(--surface-2); border: 1px solid var(--border);
  }
  .epistemic-pill {
    font-family: var(--font-mono); font-size: 11px; padding: 2px 8px;
    border-radius: 4px; border: 1px solid var(--border); color: var(--ink-muted);
    background: var(--surface);
  }
  .epistemic-pill.warn {
    color: var(--warn); background: var(--warn-soft); border-color: var(--warn);
  }
  .note-h1 {
    font-size: 30px; line-height: 1.2; font-weight: 700; letter-spacing: -0.025em;
    margin: 0 0 14px; color: var(--ink);
  }
  .lead {
    font-size: 16.5px; line-height: 1.62; color: var(--ink-muted);
    margin: 0 0 24px; padding-bottom: 20px; border-bottom: 1px solid var(--border);
  }
  .note-body h2 {
    font-size: 19px; font-weight: 650; letter-spacing: -0.015em;
    margin: 30px 0 12px; color: var(--ink);
  }
  .note-body h3 {
    font-size: 16px; font-weight: 600; margin: 22px 0 8px; color: var(--ink);
  }
  .note-body p { margin: 0 0 14px; }
  .note-body ul, .note-body ol { margin: 0 0 16px; padding-left: 22px; }
  .note-body li { margin-bottom: 6px; }
  .note-body blockquote {
    margin: 16px 0; padding: 10px 16px; border-left: 3px solid var(--border-strong);
    background: var(--surface); color: var(--ink-muted); border-radius: 0 6px 6px 0;
  }
  .note-body code {
    font-family: var(--font-mono); font-size: 0.87em;
    background: var(--surface-2); padding: 1.5px 5px; border-radius: 4px;
    color: var(--ink);
  }
  .math {
    font-family: Georgia, "Times New Roman", serif; font-style: italic;
    padding: 0 1px;
  }
  .math sub, .math sup { font-style: normal; font-size: 0.75em; }

  /* Diagrams & Code */
  .diagram-card, .ascii-card {
    margin: 22px 0; padding: 18px 18px 12px;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius);
  }
  .diagram-scroll { overflow-x: auto; padding: 4px 0; }
  .ascii-card pre, .code-card pre {
    margin: 0; overflow-x: auto; font-family: var(--font-mono);
    font-size: 12.2px; line-height: 1.52; color: var(--ink);
  }
  .ascii-card pre code, .code-card pre code {
    background: none; padding: 0; font-size: inherit;
  }
  .code-card {
    margin: 18px 0; padding: 12px 16px; background: var(--surface);
    border: 1px solid var(--border); border-radius: var(--radius);
  }
  .code-lang {
    font-family: var(--font-mono); font-size: 10.5px; text-transform: uppercase;
    color: var(--ink-faint); margin-bottom: 6px;
  }
  .diagram-caption {
    margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--border);
    font-size: 11.5px; color: var(--ink-faint);
  }

  /* Tables */
  .table-wrap {
    margin: 18px 0; overflow-x: auto; border: 1px solid var(--border);
    border-radius: var(--radius);
  }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  th, td {
    padding: 9px 12px; border-bottom: 1px solid var(--border); vertical-align: top;
  }
  th {
    background: var(--surface); font-weight: 600; color: var(--ink);
    white-space: nowrap;
  }
  tbody tr:last-child td { border-bottom: none; }
  tbody tr:hover { background: var(--surface); }

  /* Wikilinks */
  .wikilink {
    display: inline; padding: 1px 5px; border-radius: 4px;
    color: var(--accent); background: var(--accent-soft);
    font-weight: 500; text-align: left;
  }
  .wikilink:hover { text-decoration: underline; }

  /* Zoom Out / Zoom In Footer Cards */
  .zoom-section {
    margin-top: 38px; padding-top: 24px; border-top: 1px solid var(--border);
  }
  .zoom-heading {
    font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--ink-faint); margin: 0 0 10px;
  }
  .zoom-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 10px;
    margin-bottom: 18px;
  }
  .zoom-card {
    display: flex; flex-direction: column; align-items: flex-start; gap: 4px;
    padding: 12px 14px; border-radius: var(--radius); text-align: left;
    border: 1px solid var(--border); background: var(--surface);
    transition: border-color 0.12s, background 0.12s;
  }
  .zoom-card:hover { border-color: var(--accent); background: var(--accent-soft); }
  .zoom-card-dir {
    font-family: var(--font-mono); font-size: 10.5px; color: var(--ink-faint);
  }
  .zoom-card-title { font-size: 13.5px; font-weight: 600; color: var(--ink); line-height: 1.3; }
  .zoom-card-lead {
    font-size: 12px; color: var(--ink-muted); line-height: 1.4;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
  }

  /* Right Context Rail */
  .right-rail {
    background: var(--sidebar); border-left: 1px solid var(--border);
    overflow-y: auto; padding: 16px 14px 32px; min-height: 0;
  }
  .rail-block { margin-bottom: 20px; }
  .rail-title {
    font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--ink-faint); margin: 0 0 8px;
  }
  .ego-box {
    background: var(--bg); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 8px;
  }
  .ego-node { cursor: pointer; }
  .ego-node:hover rect { stroke: var(--accent); }
  .rail-list { display: flex; flex-direction: column; gap: 4px; }
  .rail-link {
    width: 100%; text-align: left; padding: 6px 8px; border-radius: 5px;
    font-size: 12.5px; color: var(--ink); background: transparent;
    border: 1px solid transparent; line-height: 1.35;
  }
  .rail-link:hover { background: var(--surface-2); border-color: var(--border); }
  .thing-link {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 6px 8px; border-radius: 5px; background: var(--bg);
    border: 1px solid var(--border); font-family: var(--font-mono);
    font-size: 11px; color: var(--ink); word-break: break-all;
  }
  .thing-link:hover { border-color: var(--accent); text-decoration: none; }
  .thing-sha {
    font-size: 10px; color: var(--ink-faint); flex-shrink: 0;
  }

  /* Full Knowledge Graph View */
  .graph-pane {
    display: none; position: relative; min-width: 0; min-height: 0;
    background: var(--bg); overflow: hidden; flex-direction: column;
  }
  .app.graph-mode .main-pane { display: none; }
  .app.graph-mode .graph-pane { display: flex; }

  .graph-toolbar {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 10px 16px; border-bottom: 1px solid var(--border);
    background: var(--surface); flex-wrap: wrap; z-index: 10;
  }
  .graph-filters, .graph-zoom-ctrls { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .graph-stage {
    flex: 1; position: relative; overflow: hidden; cursor: grab;
    background-image: radial-gradient(var(--border) 1px, transparent 1px);
    background-size: 22px 22px;
  }
  .graph-stage.panning { cursor: grabbing; }
  #full-graph-svg { width: 100%; height: 100%; display: block; }

  .g-edge { transition: opacity 0.14s, stroke 0.14s; }
  .g-node { cursor: pointer; transition: opacity 0.14s; }
  .g-node.dimmed, .g-edge.dimmed { opacity: 0.14; }
  .g-node:focus-visible rect { stroke: var(--accent); stroke-width: 2.5; }

  /* Graph Side-Peek Card */
  .graph-peek {
    position: absolute; top: 14px; left: 14px; width: 310px; max-width: calc(100% - 28px);
    background: var(--bg); border: 1px solid var(--border-strong);
    border-radius: 10px; box-shadow: var(--shadow-md); padding: 14px 16px;
    display: none; z-index: 20;
  }
  .graph-peek.visible { display: block; }
  .peek-header { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .peek-meta { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .peek-title { font-size: 15px; font-weight: 650; margin: 4px 0 8px; line-height: 1.3; }
  .peek-lead { font-size: 12.8px; color: var(--ink-muted); margin: 0 0 12px; line-height: 1.48; }
  .peek-actions { display: flex; gap: 8px; }
  .btn-primary {
    padding: 7px 12px; border-radius: 6px; background: var(--accent);
    color: #FFFFFF; font-size: 12.5px; font-weight: 600;
  }
  .btn-primary:hover { opacity: 0.92; }

  .graph-legend {
    position: absolute; bottom: 12px; left: 14px;
    background: var(--bg); border: 1px solid var(--border); border-radius: 7px;
    padding: 6px 11px; font-size: 11.5px; color: var(--ink-muted);
    display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
    box-shadow: var(--shadow-sm);
  }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .leg-line { width: 16px; height: 2px; display: inline-block; }

  /* Mobile Responsive Drawer */
  .drawer-backdrop {
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.38); z-index: 40;
  }
  @media (max-width: 1120px) {
    .app { grid-template-columns: 248px minmax(0, 1fr); }
    .right-rail { display: none; }
  }
  @media (max-width: 780px) {
    .app, .app.graph-mode { grid-template-columns: minmax(0, 1fr); }
    .mobile-only { display: inline-flex; }
    .left-rail {
      position: fixed; top: 52px; bottom: 0; left: 0; width: 290px; max-width: 84vw;
      z-index: 50; transform: translateX(-102%); transition: transform 0.18s ease;
      box-shadow: var(--shadow-md);
    }
    .left-rail.open { transform: translateX(0); }
    .drawer-backdrop.open { display: block; }
    .note-wrap { padding: 20px 16px 56px; }
    .note-h1 { font-size: 23px; }
    .hide-mobile { display: none; }
    .graph-legend { font-size: 10.5px; gap: 8px; max-width: calc(100% - 28px); }
  }
</style>
</head>
<body>
<div class="app" id="app">
  <!-- Top Bar -->
  <header class="topbar">
    <div class="topbar-left">
      <button type="button" class="icon-btn mobile-only" id="btn-menu" aria-label="Toggle navigation menu">Menu</button>
      <button type="button" class="icon-btn" id="btn-back" aria-label="Go back" title="Back (Alt+Left)">←</button>
      <button type="button" class="icon-btn" id="btn-fwd" aria-label="Go forward" title="Forward (Alt+Right)">→</button>
      <nav class="breadcrumbs" id="breadcrumbs" aria-label="Zoom hierarchy path"></nav>
    </div>
    <div class="topbar-right">
      <div class="seg" role="tablist" aria-label="View mode">
        <button type="button" class="seg-btn active" id="tab-note" role="tab" aria-selected="true">Note</button>
        <button type="button" class="seg-btn" id="tab-graph" role="tab" aria-selected="false">Full Graph</button>
      </div>
      <button type="button" class="icon-btn" id="btn-theme" aria-label="Toggle Light and Dark theme" title="Toggle theme">Dark</button>
    </div>
  </header>

  <div class="drawer-backdrop" id="drawer-backdrop"></div>

  <!-- Left Rail -->
  <aside class="left-rail" id="left-rail" aria-label="Vault navigation">
    <div class="vault-brand">
      <div class="vault-title">Minsky Ceiling 7.0+ Vault</div>
      <div class="vault-sub" id="vault-stats">29 nodes · A ⊂ B ⊂ C zoom graph</div>
    </div>
    <div class="search-wrap">
      <input type="search" id="search-input" class="search-input" placeholder="Filter 29 nodes… (press /)" aria-label="Filter vault nodes">
    </div>
    <div class="nav-scroll">
      <div class="nav-section-label">Reading Trails</div>
      <div id="trails-list"></div>
      <div class="nav-section-label">Vault Hierarchy</div>
      <div id="folder-tree"></div>
    </div>
  </aside>

  <!-- Main Note View -->
  <main class="main-pane" id="main-pane">
    <div class="trail-banner" id="trail-banner">
      <div class="trail-banner-info">
        <span class="trail-step-pill" id="trail-step-pill">1 / 6</span>
        <strong id="trail-banner-name"></strong>
      </div>
      <div class="trail-banner-actions">
        <button type="button" class="icon-btn" id="trail-prev">← Prev</button>
        <button type="button" class="icon-btn" id="trail-next">Next →</button>
        <button type="button" class="icon-btn" id="trail-exit">Exit</button>
      </div>
    </div>
    <article class="note-wrap" id="note-article"></article>
  </main>

  <!-- Right Context Rail -->
  <aside class="right-rail" id="right-rail" aria-label="Local graph and provenance">
    <div class="rail-block">
      <h2 class="rail-title">Local 1-Hop Zoom Graph</h2>
      <div class="ego-box" id="ego-graph"></div>
    </div>
    <div class="rail-block" id="rail-sources-block">
      <h2 class="rail-title">Primary Sources</h2>
      <div class="rail-list" id="rail-sources"></div>
    </div>
    <div class="rail-block" id="rail-things-block">
      <h2 class="rail-title">Grounded Things (Disk)</h2>
      <div class="rail-list" id="rail-things"></div>
    </div>
    <div class="rail-block" id="rail-backlinks-block">
      <h2 class="rail-title">Referenced By (Backlinks)</h2>
      <div class="rail-list" id="rail-backlinks"></div>
    </div>
  </aside>

  <!-- Interactive Full Knowledge Graph View -->
  <section class="graph-pane" id="graph-pane" aria-label="Interactive full vault knowledge graph">
    <div class="graph-toolbar">
      <div class="graph-filters" role="group" aria-label="Graph edge filter">
        <button type="button" class="icon-btn active" data-gfilter="tree">Hierarchy (A ⊂ B ⊂ C)</button>
        <button type="button" class="icon-btn" data-gfilter="all">All Links</button>
        <button type="button" class="icon-btn" data-gfilter="trail-exec">Trail 1: 5m</button>
        <button type="button" class="icon-btn" data-gfilter="trail-mech">Trail 2: 15m</button>
        <button type="button" class="icon-btn" data-gfilter="trail-lineage">Trail 3: Lineage</button>
      </div>
      <div class="graph-zoom-ctrls">
        <button type="button" class="icon-btn" id="gz-out" aria-label="Zoom out">−</button>
        <button type="button" class="icon-btn" id="gz-fit" aria-label="Reset zoom to fit">Fit</button>
        <button type="button" class="icon-btn" id="gz-in" aria-label="Zoom in">+</button>
      </div>
    </div>
    <div class="graph-stage" id="graph-stage">
      <svg id="full-graph-svg" viewBox="0 0 1440 810" preserveAspectRatio="xMidYMid meet"></svg>
      <div class="graph-peek" id="graph-peek" role="region" aria-label="Selected node preview">
        <div class="peek-header">
          <div class="peek-meta">
            <span class="meta-level" id="peek-level"></span>
            <span class="epistemic-pill" id="peek-epistemic"></span>
          </div>
          <button type="button" class="icon-btn" id="peek-close" aria-label="Close preview">✕</button>
        </div>
        <div class="peek-title" id="peek-title"></div>
        <p class="peek-lead" id="peek-lead"></p>
        <div class="peek-actions">
          <button type="button" class="btn-primary" id="peek-open">Open Note →</button>
          <button type="button" class="icon-btn" id="peek-parent" style="display:none">↑ Parent</button>
        </div>
      </div>
      <div class="graph-legend">
        <span class="leg-item"><span class="leg-line" style="background:var(--ink-muted)"></span>Hierarchy (A ⊂ B ⊂ C)</span>
        <span class="leg-item"><span class="leg-line" style="border-top:2px dashed var(--accent)"></span>Active Trail / Related</span>
        <span class="leg-item"><span class="nav-dot warn"></span>Stage B/C Unresolved</span>
        <span class="hide-mobile">Drag to pan · Wheel to zoom · Click to peek · Double-click to open</span>
      </div>
    </div>
  </section>
</div>

<script>
const VAULT = __VAULT_JSON__;

const state = {
  current: VAULT.root,
  mode: "note", // "note" | "graph"
  theme: "light",
  history: [VAULT.root],
  histIdx: 0,
  activeTrail: null, // { id, index }
  query: "",
  graphFilter: "tree",
  peekNode: null,
  vb: { x: 0, y: 0, w: 1440, h: 810 },
};

const $ = (id) => document.getElementById(id);

function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function getAncestry(stem) {
  const path = [];
  const seen = new Set();
  let cur = stem;
  while (cur && VAULT.nodes[cur] && !seen.has(cur)) {
    seen.add(cur);
    path.unshift(cur);
    cur = VAULT.nodes[cur].parent;
  }
  return path;
}

function navigate(stem, opts = {}) {
  if (!VAULT.nodes[stem]) return;
  state.current = stem;
  if (!opts.fromHistory) {
    state.history = state.history.slice(0, state.histIdx + 1);
    if (state.history[state.history.length - 1] !== stem) {
      state.history.push(stem);
      state.histIdx = state.history.length - 1;
    }
  }
  if (opts.openNote !== false && state.mode === "graph") {
    setMode("note");
  }
  if (state.activeTrail) {
    const tr = VAULT.trails.find(t => t.id === state.activeTrail.id);
    if (tr) {
      const idx = tr.nodes.indexOf(stem);
      if (idx >= 0) state.activeTrail.index = idx;
    }
  }
  closeMobileDrawer();
  renderAll();
  $("main-pane").scrollTop = 0;
  try { history.replaceState(null, "", "#" + encodeURIComponent(stem)); } catch {}
}

function setMode(mode) {
  state.mode = mode;
  $("app").classList.toggle("graph-mode", mode === "graph");
  $("tab-note").classList.toggle("active", mode === "note");
  $("tab-note").setAttribute("aria-selected", String(mode === "note"));
  $("tab-graph").classList.toggle("active", mode === "graph");
  $("tab-graph").setAttribute("aria-selected", String(mode === "graph"));
  if (mode === "graph") {
    renderFullGraph();
  }
}

function setTheme(theme) {
  state.theme = theme;
  document.documentElement.setAttribute("data-theme", theme);
  $("btn-theme").textContent = theme === "light" ? "Dark" : "Light";
}

function renderBreadcrumbs() {
  const chain = getAncestry(state.current);
  const bc = $("breadcrumbs");
  bc.innerHTML = chain.map((s, idx) => {
    const n = VAULT.nodes[s];
    const isCur = idx === chain.length - 1;
    const sep = idx > 0 ? '<span class="crumb-sep" aria-hidden="true">›</span>' : "";
    return `${sep}<button type="button" class="crumb-btn ${isCur ? "current" : ""}" data-nav="${esc(s)}">${esc(n.short)}</button>`;
  }).join("");
  $("btn-back").disabled = state.histIdx <= 0;
  $("btn-fwd").disabled = state.histIdx >= state.history.length - 1;
}

function renderSidebar() {
  const q = state.query.trim().toLowerCase();
  // Trails
  $("trails-list").innerHTML = VAULT.trails.map(tr => {
    const active = state.activeTrail && state.activeTrail.id === tr.id;
    return `<button type="button" class="trail-btn ${active ? "active" : ""}" data-trail="${esc(tr.id)}">
      <span class="trail-name">${esc(tr.name)} (${tr.nodes.length})</span>
      <span class="trail-desc">${esc(tr.subtitle)}</span>
    </button>`;
  }).join("");

  // Folder Tree
  $("folder-tree").innerHTML = VAULT.groups.map(grp => {
    const matching = grp.nodes.filter(s => !q || VAULT.nodes[s].search.includes(q));
    if (q && matching.length === 0) return "";
    const itemsHtml = matching.map(s => {
      const n = VAULT.nodes[s];
      const active = s === state.current ? "active" : "";
      const warn = n.epistemic_tag === "UNRESOLVED-STAGE-BC" ? "warn" : "";
      return `<button type="button" class="nav-node ${active}" data-nav="${esc(s)}">
        <span>${esc(n.short)}</span><span class="nav-dot ${warn}" aria-hidden="true"></span>
      </button>`;
    }).join("");
    return `<div class="folder-group">
      <button type="button" class="folder-toggle" data-folder="${esc(grp.key)}">
        <span>${esc(grp.label)}</span><span>${matching.length}</span>
      </button>
      <div class="folder-items">${itemsHtml}</div>
    </div>`;
  }).join("");
}

function renderTrailBanner() {
  const banner = $("trail-banner");
  if (!state.activeTrail) {
    banner.classList.remove("visible");
    return;
  }
  const tr = VAULT.trails.find(t => t.id === state.activeTrail.id);
  if (!tr) { banner.classList.remove("visible"); return; }
  banner.classList.add("visible");
  $("trail-banner-name").textContent = tr.name;
  $("trail-step-pill").textContent = `${state.activeTrail.index + 1} / ${tr.nodes.length}`;
  $("trail-prev").disabled = state.activeTrail.index <= 0;
  $("trail-next").disabled = state.activeTrail.index >= tr.nodes.length - 1;
}

function renderNote() {
  const n = VAULT.nodes[state.current];
  const isWarn = n.epistemic_tag === "UNRESOLVED-STAGE-BC";
  const lvlLabel = n.level === "tutorial" ? "TUTORIAL" : `LEVEL ${n.level}`;

  let zoomHtml = "";
  const parentNode = n.parent ? VAULT.nodes[n.parent] : null;
  const childNodes = n.children.map(c => VAULT.nodes[c]).filter(Boolean);
  const relNodes = n.related.map(r => VAULT.nodes[r]).filter(Boolean);

  if (parentNode || childNodes.length || relNodes.length) {
    zoomHtml += '<section class="zoom-section" aria-label="Zoom navigation">';
    if (parentNode) {
      zoomHtml += `<h3 class="zoom-heading">Zoom Out (Parent)</h3>
        <div class="zoom-grid">
          <button type="button" class="zoom-card" data-nav="${esc(parentNode.stem)}">
            <span class="zoom-card-dir">↑ PARENT · LEVEL ${esc(parentNode.level)}</span>
            <span class="zoom-card-title">${esc(parentNode.short)}</span>
            <span class="zoom-card-lead">${esc(parentNode.lead)}</span>
          </button>
        </div>`;
    }
    if (childNodes.length) {
      zoomHtml += `<h3 class="zoom-heading">Zoom In (Children · ${childNodes.length})</h3>
        <div class="zoom-grid">` +
        childNodes.map(ch => `
          <button type="button" class="zoom-card" data-nav="${esc(ch.stem)}">
            <span class="zoom-card-dir">↓ CHILD · ${ch.level === "tutorial" ? "TUTORIAL" : "LEVEL " + esc(ch.level)}</span>
            <span class="zoom-card-title">${esc(ch.short)}</span>
            <span class="zoom-card-lead">${esc(ch.lead)}</span>
          </button>`).join("") + `</div>`;
    }
    if (relNodes.length) {
      zoomHtml += `<h3 class="zoom-heading">Lateral Connections (Related)</h3>
        <div class="zoom-grid">` +
        relNodes.map(rn => `
          <button type="button" class="zoom-card" data-nav="${esc(rn.stem)}">
            <span class="zoom-card-dir">↔ RELATED</span>
            <span class="zoom-card-title">${esc(rn.short)}</span>
            <span class="zoom-card-lead">${esc(rn.lead)}</span>
          </button>`).join("") + `</div>`;
    }
    zoomHtml += "</section>";
  }

  $("note-article").innerHTML = `
    <div class="note-meta-row">
      <span class="meta-level">${esc(lvlLabel)}</span>
      <span class="epistemic-pill ${isWarn ? "warn" : ""}">${esc(n.epistemic_tag)}</span>
      <span>${esc(n.rel_path)}</span>
    </div>
    <h1 class="note-h1">${esc(n.title)}</h1>
    <div class="note-body">${n.html}</div>
    ${zoomHtml}
  `;
}

function renderRightRail() {
  const n = VAULT.nodes[state.current];
  // Local 1-hop ego SVG
  const W = 248, H = 224;
  const cx = W / 2, cy = 104;
  const pNode = n.parent ? VAULT.nodes[n.parent] : null;
  const kids = n.children.slice(0, 5).map(c => VAULT.nodes[c]).filter(Boolean);
  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block" role="img" aria-label="Local 1-hop neighborhood">`;

  if (pNode) {
    svg += `<line x1="${cx}" y1="38" x2="${cx}" y2="${cy - 18}" stroke="var(--border-strong)" stroke-width="1.4"/>`;
    svg += `<g class="ego-node" data-nav="${esc(pNode.stem)}" tabindex="0" role="button" aria-label="Zoom out to ${esc(pNode.title)}">
      <rect x="${cx - 94}" y="8" width="188" height="30" rx="6" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.2"/>
      <text x="${cx}" y="27" text-anchor="middle" font-size="10.5" fill="var(--ink-muted)" font-family="var(--font-sans)">↑ ${esc(pNode.short.slice(0, 26))}</text>
    </g>`;
  } else {
    svg += `<text x="${cx}" y="26" text-anchor="middle" font-size="10.5" fill="var(--ink-faint)" font-family="var(--font-sans)">Root Apex (Level 0)</text>`;
  }

  // Children below
  if (kids.length > 0) {
    const kCount = kids.length;
    const span = Math.min(200, (kCount - 1) * 52);
    kids.forEach((ch, idx) => {
      const kx = kCount === 1 ? cx : (cx - span / 2 + idx * (span / (kCount - 1)));
      const ky = 178 + (idx % 2) * 20;
      svg += `<path d="M ${cx} ${cy + 18} C ${cx} ${cy + 46}, ${kx} ${ky - 30}, ${kx} ${ky - 12}" fill="none" stroke="var(--border-strong)" stroke-width="1.2"/>`;
      const shortNum = ch.short.split("·")[0].trim();
      svg += `<g class="ego-node" data-nav="${esc(ch.stem)}" tabindex="0" role="button" aria-label="Zoom in to ${esc(ch.title)}">
        <rect x="${kx - 22}" y="${ky - 12}" width="44" height="24" rx="5" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.1"/>
        <text x="${kx}" y="${ky + 4}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--ink)" font-family="var(--font-mono)">${esc(shortNum)}</text>
      </g>`;
    });
    if (n.children.length > 5) {
      svg += `<text x="${cx}" y="${H - 4}" text-anchor="middle" font-size="9.5" fill="var(--ink-faint)" font-family="var(--font-sans)">+${n.children.length - 5} more children below</text>`;
    }
  } else {
    svg += `<text x="${cx}" y="176" text-anchor="middle" font-size="10.5" fill="var(--ink-faint)" font-family="var(--font-sans)">Leaf Mechanism / Source</text>`;
  }

  // Current center node
  svg += `<rect x="${cx - 104}" y="${cy - 18}" width="208" height="36" rx="7" fill="var(--accent-soft)" stroke="var(--accent)" stroke-width="1.8"/>
    <text x="${cx}" y="${cy + 4}" text-anchor="middle" font-size="11.2" font-weight="650" fill="var(--accent)" font-family="var(--font-sans)">${esc(n.short.slice(0, 27))}</text>`;
  svg += "</svg>";
  $("ego-graph").innerHTML = svg;

  // Sources
  $("rail-sources-block").style.display = n.sources.length ? "block" : "none";
  $("rail-sources").innerHTML = n.sources.map(s => {
    const sn = VAULT.nodes[s];
    return sn ? `<button type="button" class="rail-link" data-nav="${esc(s)}">${esc(sn.short)}</button>` : "";
  }).join("");

  // Things
  $("rail-things-block").style.display = n.things.length ? "block" : "none";
  $("rail-things").innerHTML = n.things.map(t => `
    <a class="thing-link" href="${esc(t.href)}" target="_blank" rel="noopener">
      <span>${esc(t.label)}</span>
      ${t.sha ? `<span class="thing-sha">${esc(t.sha)}</span>` : ""}
    </a>`).join("");

  // Backlinks
  $("rail-backlinks-block").style.display = n.backlinks.length ? "block" : "none";
  $("rail-backlinks").innerHTML = n.backlinks.map(b => {
    const bn = VAULT.nodes[b];
    return bn ? `<button type="button" class="rail-link" data-nav="${esc(b)}">${esc(bn.short)}</button>` : "";
  }).join("");
}

// ---------------------------------------------------------------------------
// Interactive Full Knowledge Graph (Zoom / Pan / Filter / Side-Peek)
// ---------------------------------------------------------------------------
function renderFullGraph() {
  const svg = $("full-graph-svg");
  const filter = state.graphFilter;
  const activeTrailObj = VAULT.trails.find(t => t.id === filter);
  const trailSet = activeTrailObj ? new Set(activeTrailObj.nodes) : null;

  const nodes = Object.values(VAULT.nodes);
  const edges = [];

  // Tree edges (parent -> child)
  nodes.forEach(n => {
    n.children.forEach(c => {
      if (VAULT.nodes[c]) edges.push({ u: n.stem, v: c, kind: "tree" });
    });
  });

  if (filter === "all") {
    const seen = new Set();
    nodes.forEach(n => {
      [...n.related, ...n.sources].forEach(t => {
        if (!VAULT.nodes[t]) return;
        const key = [n.stem, t].sort().join("|");
        if (!seen.has(key) && n.parent !== t && VAULT.nodes[t].parent !== n.stem) {
          seen.add(key);
          edges.push({ u: n.stem, v: t, kind: "cross" });
        }
      });
    });
  }

  if (activeTrailObj) {
    for (let i = 0; i < activeTrailObj.nodes.length - 1; i++) {
      edges.push({ u: activeTrailObj.nodes[i], v: activeTrailObj.nodes[i + 1], kind: "trail" });
    }
  }

  // Subtle zone labels in background (rendered AFTER edges with clean bg pill so lines never cross text)
  const zones = [
    { x: 192, y: 170, txt: "PRIMARY SOURCES (L4)" },
    { x: 640, y: 170, txt: "ROOF & GOVERNING LAWS (L1)" },
    { x: 395, y: 472, txt: "8 CONCRETE MECHANISMS (L3b)" },
    { x: 1055, y: 400, txt: "FOUR RANKED LOOPS (L2) & SPECIALISTS (L3a)" },
    { x: 1275, y: 178, txt: "TUTORIALS" },
  ];

  let htmlParts = [
    `<defs>
      <marker id="g-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 1 2 L 8 5 L 1 8 z" fill="var(--accent)"/>
      </marker>
    </defs>`,
  ];

  // Edges
  edges.forEach(e => {
    const a = VAULT.nodes[e.u], b = VAULT.nodes[e.v];
    const mx = (a.gx + b.gx) / 2;
    const my = (a.gy + b.gy) / 2;
    const d = e.kind === "tree"
      ? `M ${a.gx} ${a.gy} C ${a.gx} ${my}, ${b.gx} ${my}, ${b.gx} ${b.gy}`
      : `M ${a.gx} ${a.gy} Q ${mx} ${my - 26}, ${b.gx} ${b.gy}`;
    let stroke = "var(--border-strong)", sw = 1.4, dash = "", marker = "", op = "1";
    if (e.kind === "cross") { stroke = "var(--border)"; sw = 1.0; dash = 'stroke-dasharray="3 3"'; op = "0.7"; }
    if (e.kind === "trail") { stroke = "var(--accent)"; sw = 2.4; dash = 'stroke-dasharray="6 4"'; marker = 'marker-end="url(#g-arr)"'; }
    if (trailSet && e.kind === "tree") op = "0.18";
    htmlParts.push(
      `<path class="g-edge" data-u="${esc(e.u)}" data-v="${esc(e.v)}" d="${d}" fill="none" stroke="${stroke}" stroke-width="${sw}" ${dash} ${marker} opacity="${op}"/>`
    );
  });

  // Zone badges on top of edges with crisp halo
  zones.forEach(z => {
    const zw = z.txt.length * 6.5 + 16;
    htmlParts.push(`<rect x="${z.x - zw/2}" y="${z.y - 11}" width="${zw}" height="16" rx="4" fill="var(--bg)" fill-opacity="0.92"/>`);
    htmlParts.push(`<text x="${z.x}" y="${z.y}" text-anchor="middle" font-size="10" font-weight="650" letter-spacing="0.07em" fill="var(--ink-faint)" font-family="var(--font-sans)">${esc(z.txt)}</text>`);
  });

  // Nodes
  nodes.forEach(n => {
    const isRoot = n.stem === VAULT.root;
    const isCur = n.stem === state.current;
    const isWarn = n.epistemic_tag === "UNRESOLVED-STAGE-BC";
    const inTrail = trailSet ? trailSet.has(n.stem) : true;
    const bw = isRoot ? 210 : 152;
    const bh = isRoot ? 44 : 36;
    let fill = "var(--bg)", stroke = "var(--border-strong)", sw = 1.3, txtFill = "var(--ink)";
    if (isCur) { fill = "var(--accent-soft)"; stroke = "var(--accent)"; sw = 2.2; txtFill = "var(--accent)"; }
    else if (isRoot) { fill = "var(--surface)"; stroke = "var(--ink)"; sw = 1.8; }
    else if (trailSet && inTrail) { fill = "var(--accent-soft)"; stroke = "var(--accent)"; sw = 1.8; }
    else if (isWarn) { fill = "var(--warn-soft)"; stroke = "var(--warn)"; sw = 1.4; }

    const trailIdx = activeTrailObj ? activeTrailObj.nodes.indexOf(n.stem) : -1;
    const badge = trailIdx >= 0
      ? `<circle cx="${n.gx + bw/2 - 6}" cy="${n.gy - bh/2 + 6}" r="9" fill="var(--accent)"/>
         <text x="${n.gx + bw/2 - 6}" y="${n.gy - bh/2 + 9.5}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#fff" font-family="var(--font-mono)">${trailIdx + 1}</text>`
      : "";

    htmlParts.push(
      `<g class="g-node ${!inTrail ? "dimmed" : ""}" data-gnode="${esc(n.stem)}" tabindex="0" role="button" aria-label="${esc(n.title)}">
        <rect x="${n.gx - bw/2}" y="${n.gy - bh/2}" width="${bw}" height="${bh}" rx="${isRoot ? 9 : 7}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>
        <text x="${n.gx}" y="${n.gy + 4}" text-anchor="middle" font-size="${isRoot ? 12 : 10.6}" font-weight="${isRoot || isCur ? 650 : 500}" fill="${txtFill}" font-family="var(--font-sans)">${esc(n.short)}</text>
        ${badge}
      </g>`
    );
  });

  svg.innerHTML = htmlParts.join("");
  applyViewBox();
}

function applyViewBox() {
  $("full-graph-svg").setAttribute("viewBox", `${state.vb.x} ${state.vb.y} ${state.vb.w} ${state.vb.h}`);
}

function showGraphPeek(stem) {
  const n = VAULT.nodes[stem];
  if (!n) return;
  state.peekNode = stem;
  $("peek-level").textContent = n.level === "tutorial" ? "TUTORIAL" : `LEVEL ${n.level}`;
  const ep = $("peek-epistemic");
  ep.textContent = n.epistemic_tag;
  ep.classList.toggle("warn", n.epistemic_tag === "UNRESOLVED-STAGE-BC");
  $("peek-title").textContent = n.title;
  $("peek-lead").textContent = n.lead;
  const pBtn = $("peek-parent");
  if (n.parent) {
    pBtn.style.display = "inline-flex";
    pBtn.dataset.nav = n.parent;
  } else {
    pBtn.style.display = "none";
  }
  $("graph-peek").classList.add("visible");
}

function highlightGraphHover(stem) {
  const svg = $("full-graph-svg");
  if (!stem) {
    svg.querySelectorAll(".g-node, .g-edge").forEach(el => el.classList.remove("dimmed"));
    if (state.graphFilter.startsWith("trail-")) renderFullGraph();
    return;
  }
  const n = VAULT.nodes[stem];
  const keep = new Set([stem, ...getAncestry(stem), ...n.children, ...n.related, ...n.sources]);
  svg.querySelectorAll(".g-node").forEach(el => {
    el.classList.toggle("dimmed", !keep.has(el.dataset.gnode));
  });
  svg.querySelectorAll(".g-edge").forEach(el => {
    const hit = el.dataset.u === stem || el.dataset.v === stem || (keep.has(el.dataset.u) && keep.has(el.dataset.v));
    el.classList.toggle("dimmed", !hit);
  });
}

function closeMobileDrawer() {
  $("left-rail").classList.remove("open");
  $("drawer-backdrop").classList.remove("open");
}

function renderAll() {
  renderBreadcrumbs();
  renderSidebar();
  renderTrailBanner();
  renderNote();
  renderRightRail();
  if (state.mode === "graph") renderFullGraph();
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------
document.addEventListener("click", (ev) => {
  const navBtn = ev.target.closest("[data-nav]");
  if (navBtn) {
    const stem = navBtn.dataset.nav;
    if (stem) navigate(stem);
    return;
  }
  const trailBtn = ev.target.closest("[data-trail]");
  if (trailBtn) {
    const tid = trailBtn.dataset.trail;
    const tr = VAULT.trails.find(t => t.id === tid);
    if (tr) {
      state.activeTrail = { id: tid, index: 0 };
      navigate(tr.nodes[0]);
    }
    return;
  }
  const folderBtn = ev.target.closest("[data-folder]");
  if (folderBtn) {
    const items = folderBtn.nextElementSibling;
    if (items) items.classList.toggle("collapsed");
    return;
  }
  const gFilter = ev.target.closest("[data-gfilter]");
  if (gFilter) {
    state.graphFilter = gFilter.dataset.gfilter;
    document.querySelectorAll("[data-gfilter]").forEach(b => b.classList.toggle("active", b === gFilter));
    renderFullGraph();
    return;
  }
  const gNode = ev.target.closest("[data-gnode]");
  if (gNode) {
    showGraphPeek(gNode.dataset.gnode);
    return;
  }
});

document.addEventListener("dblclick", (ev) => {
  const gNode = ev.target.closest("[data-gnode]");
  if (gNode) navigate(gNode.dataset.gnode, { openNote: true });
});

$("full-graph-svg").addEventListener("mouseover", (ev) => {
  const gNode = ev.target.closest("[data-gnode]");
  if (gNode) highlightGraphHover(gNode.dataset.gnode);
});
$("full-graph-svg").addEventListener("mouseout", (ev) => {
  if (ev.target.closest("[data-gnode]") && !ev.relatedTarget?.closest("[data-gnode]")) {
    highlightGraphHover(null);
  }
});

// Pan & Zoom on Graph Stage
let dragging = false, dragStart = { x: 0, y: 0, vx: 0, vy: 0 };
$("graph-stage").addEventListener("mousedown", (ev) => {
  if (ev.target.closest("[data-gnode]") || ev.target.closest(".graph-peek")) return;
  dragging = true;
  $("graph-stage").classList.add("panning");
  dragStart = { x: ev.clientX, y: ev.clientY, vx: state.vb.x, vy: state.vb.y };
});
window.addEventListener("mousemove", (ev) => {
  if (!dragging) return;
  const rect = $("full-graph-svg").getBoundingClientRect();
  const scaleX = state.vb.w / Math.max(rect.width, 1);
  const scaleY = state.vb.h / Math.max(rect.height, 1);
  state.vb.x = dragStart.vx - (ev.clientX - dragStart.x) * scaleX;
  state.vb.y = dragStart.vy - (ev.clientY - dragStart.y) * scaleY;
  applyViewBox();
});
window.addEventListener("mouseup", () => {
  dragging = false;
  $("graph-stage").classList.remove("panning");
});
$("graph-stage").addEventListener("wheel", (ev) => {
  ev.preventDefault();
  const factor = ev.deltaY > 0 ? 1.12 : 0.89;
  zoomGraph(factor);
}, { passive: false });

function zoomGraph(factor) {
  const nw = Math.min(2400, Math.max(480, state.vb.w * factor));
  const nh = nw * (810 / 1440);
  state.vb.x += (state.vb.w - nw) / 2;
  state.vb.y += (state.vb.h - nh) / 2;
  state.vb.w = nw;
  state.vb.h = nh;
  applyViewBox();
}

$("gz-in").onclick = () => zoomGraph(0.84);
$("gz-out").onclick = () => zoomGraph(1.18);
$("gz-fit").onclick = () => { state.vb = { x: 0, y: 0, w: 1440, h: 810 }; applyViewBox(); };

$("peek-close").onclick = () => $("graph-peek").classList.remove("visible");
$("peek-open").onclick = () => { if (state.peekNode) navigate(state.peekNode, { openNote: true }); };
$("peek-parent").onclick = () => {
  const p = $("peek-parent").dataset.nav;
  if (p) showGraphPeek(p);
};

$("tab-note").onclick = () => setMode("note");
$("tab-graph").onclick = () => setMode("graph");
$("btn-theme").onclick = () => setTheme(state.theme === "light" ? "dark" : "light");
$("btn-menu").onclick = () => {
  $("left-rail").classList.toggle("open");
  $("drawer-backdrop").classList.toggle("open");
};
$("drawer-backdrop").onclick = closeMobileDrawer;

$("btn-back").onclick = () => {
  if (state.histIdx > 0) {
    state.histIdx--;
    navigate(state.history[state.histIdx], { fromHistory: true, openNote: false });
  }
};
$("btn-fwd").onclick = () => {
  if (state.histIdx < state.history.length - 1) {
    state.histIdx++;
    navigate(state.history[state.histIdx], { fromHistory: true, openNote: false });
  }
};

$("trail-prev").onclick = () => {
  if (!state.activeTrail) return;
  const tr = VAULT.trails.find(t => t.id === state.activeTrail.id);
  if (tr && state.activeTrail.index > 0) {
    state.activeTrail.index--;
    navigate(tr.nodes[state.activeTrail.index]);
  }
};
$("trail-next").onclick = () => {
  if (!state.activeTrail) return;
  const tr = VAULT.trails.find(t => t.id === state.activeTrail.id);
  if (tr && state.activeTrail.index < tr.nodes.length - 1) {
    state.activeTrail.index++;
    navigate(tr.nodes[state.activeTrail.index]);
  }
};
$("trail-exit").onclick = () => { state.activeTrail = null; renderAll(); };

$("search-input").addEventListener("input", (ev) => {
  state.query = ev.target.value;
  renderSidebar();
});

document.addEventListener("keydown", (ev) => {
  if (ev.target.tagName === "INPUT") {
    if (ev.key === "Escape") ev.target.blur();
    return;
  }
  if (ev.key === "/") { ev.preventDefault(); $("search-input").focus(); }
  else if (ev.key === "g") { setMode(state.mode === "graph" ? "note" : "graph"); }
  else if (ev.key === "Escape") {
    const p = VAULT.nodes[state.current]?.parent;
    if (state.mode === "graph") $("graph-peek").classList.remove("visible");
    else if (p) navigate(p);
  }
});

// Init from hash if valid & support deep-link hashchange navigation
function syncFromHash() {
  const h = decodeURIComponent(location.hash.replace(/^#/, ""));
  if (h && VAULT.nodes[h] && h !== state.current) {
    navigate(h, { openNote: true });
  }
}
window.addEventListener("hashchange", syncFromHash);
const initialHash = decodeURIComponent(location.hash.replace(/^#/, ""));
if (initialHash && VAULT.nodes[initialHash]) {
  state.current = initialHash;
  state.history = [initialHash];
}
renderAll();
</script>
</body>
</html>
"""


def main() -> None:
    vault_data = load_vault()
    vault_json = json.dumps(vault_data, ensure_ascii=False).replace("</", "<\\/")
    out = HTML_TEMPLATE.replace("__VAULT_JSON__", vault_json)
    OUT_HTML.write_text(out, encoding="utf-8")

    # Sanity assertions
    assert "```mermaid" not in out, "Raw mermaid block leaked into HTML!"
    svg_count = out.count("class=\\\"mermaid-svg\\\"")
    print(
        json.dumps(
            {
                "out_html": str(OUT_HTML),
                "bytes": len(out.encode("utf-8")),
                "node_count": vault_data["node_count"],
                "compiled_mermaid_svgs": svg_count,
                "trails": len(vault_data["trails"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
