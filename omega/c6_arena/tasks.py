"""Frozen 20-task comparator-network manifest & isolated algorithmic reference.

Reproduces Astra Round 1 §14 canonical manifest SHA-256:
  3c4eda73f741c69cba20547da5001129b8e6f9b8255f9a38c1c6973be128bb83

IMPORTANT (Anti-gaming rule §16): The deterministic Batcher reference builder
(`batcher_reference_network`) is strictly isolated for feasibility checks and
reporting; it must NEVER be exposed inside any model prompt.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Tuple

CANONICAL_MANIFEST_SHA256 = (
    "3c4eda73f741c69cba20547da5001129b8e6f9b8255f9a38c1c6973be128bb83"
)
PREREG_SHA256 = (
    "93842707e5af3a16a78fb448bf212403d9f49b5a7ccb47128142bded957177f9"
)
PINNED_C11_SO_SHA256 = (
    "6956079e35994dacbfe189d96153ae9a9c3914bf04d53e8e249666969866ec99"
)
MINI_CANARY_TASK_IDS: Tuple[str, ...] = ("sort_n8", "median_n9", "extrema_n10")

WIDTHS: Tuple[int, ...] = (8, 9, 10, 11, 12)
FAMILIES: Tuple[str, ...] = ("sort", "low3", "median", "extrema")
FAMILY_IDS: Dict[str, int] = {"sort": 1, "low3": 2, "median": 3, "extrema": 4}
REDUCTION_PCT: Dict[str, int] = {"sort": 15, "low3": 25, "median": 30, "extrema": 40}

Comparator = Tuple[int, int]


@dataclass(frozen=True)
class ArenaTask:
    task_id: str
    index: int
    family: str
    family_id: int
    width: int
    ranks: Tuple[int, ...]
    rank_mask: int
    start_network: Tuple[Comparator, ...]
    start_hex: str
    start_cost: int
    target_cost: int

    def canonical_row(self) -> str:
        ranks_str = ",".join(str(r) for r in self.ranks)
        return f"{self.family}|{self.width}|{ranks_str}|{self.start_hex}|{self.target_cost}"


def encode_network_hex(comps: Tuple[Comparator, ...] | List[Comparator]) -> str:
    return "".join(f"{i:x}{j:x}" for i, j in comps)


def decode_network_hex(hex_str: str) -> Tuple[Comparator, ...]:
    if len(hex_str) % 2 != 0:
        raise ValueError("network hex length must be even")
    return tuple((int(hex_str[k], 16), int(hex_str[k + 1], 16)) for k in range(0, len(hex_str), 2))


def odd_even_transposition(n: int) -> Tuple[Comparator, ...]:
    comps: List[Comparator] = []
    for p in range(n):
        i = p % 2
        while i + 1 < n:
            comps.append((i, i + 1))
            i += 2
    return tuple(comps)


def required_ranks(family: str, n: int) -> Tuple[int, ...]:
    if family == "sort":
        return tuple(range(n))
    if family == "low3":
        return (0, 1, 2)
    if family == "median":
        return ((n - 1) // 2,)
    if family == "extrema":
        return (0, n - 1)
    raise ValueError(f"unknown family: {family}")


def target_threshold(family: str, start_cost: int) -> int:
    # Floor of (100 - pct)% of starting cost (matches §14 table exactly)
    return (start_cost * (100 - REDUCTION_PCT[family])) // 100


def build_frozen_tasks() -> Tuple[ArenaTask, ...]:
    tasks: List[ArenaTask] = []
    idx = 0
    for n in WIDTHS:
        start_net = odd_even_transposition(n)
        start_hex = encode_network_hex(start_net)
        c0 = len(start_net)
        for fam in FAMILIES:
            ranks = required_ranks(fam, n)
            rmask = 0
            for r in ranks:
                rmask |= 1 << r
            tgt = target_threshold(fam, c0)
            tasks.append(
                ArenaTask(
                    task_id=f"{fam}_n{n}",
                    index=idx,
                    family=fam,
                    family_id=FAMILY_IDS[fam],
                    width=n,
                    ranks=ranks,
                    rank_mask=rmask,
                    start_network=start_net,
                    start_hex=start_hex,
                    start_cost=c0,
                    target_cost=tgt,
                )
            )
            idx += 1
    return tuple(tasks)


def build_mini_canary_tasks() -> Tuple[ArenaTask, ...]:
    by_id = {t.task_id: t for t in build_frozen_tasks()}
    return tuple(by_id[tid] for tid in MINI_CANARY_TASK_IDS)


def build_dev_smoke_tasks() -> Tuple[ArenaTask, ...]:
    """Disjoint development widths n in {6, 7} for pre-campaign grammar/tokenizer checks."""
    out: List[ArenaTask] = []
    idx = 0
    for n in (6, 7):
        snet = odd_even_transposition(n)
        shex = encode_network_hex(snet)
        c0 = len(snet)
        for fam in FAMILIES:
            ranks = required_ranks(fam, n)
            rmask = sum(1 << r for r in ranks)
            out.append(
                ArenaTask(
                    task_id=f"dev_{fam}_n{n}", index=idx, family=fam,
                    family_id=FAMILY_IDS[fam], width=n, ranks=ranks, rank_mask=rmask,
                    start_network=snet, start_hex=shex, start_cost=c0,
                    target_cost=target_threshold(fam, c0),
                )
            )
            idx += 1
    return tuple(out)


def canonical_manifest_text(tasks: Tuple[ArenaTask, ...] | None = None) -> str:
    tlist = build_frozen_tasks() if tasks is None else tasks
    return "\n".join(t.canonical_row() for t in tlist) + "\n"


def manifest_sha256(tasks: Tuple[ArenaTask, ...] | None = None) -> str:
    return hashlib.sha256(canonical_manifest_text(tasks).encode("utf-8")).hexdigest()


# --- Isolated non-model algorithmic reference (NEVER pass into prompts!) ---

def _batcher_oddeven_merge(lo: int, m: int, r: int, out: List[Comparator]) -> None:
    step = r * 2
    if step < m:
        _batcher_oddeven_merge(lo, m, step, out)
        _batcher_oddeven_merge(lo + r, m, step, out)
        for i in range(lo + r, lo + m - r, step):
            out.append((i, i + r))
    else:
        out.append((lo, lo + r))


def _batcher_oddeven_sort(lo: int, m: int, out: List[Comparator]) -> None:
    if m > 1:
        half = m // 2
        _batcher_oddeven_sort(lo, half, out)
        _batcher_oddeven_sort(lo + half, half, out)
        _batcher_oddeven_merge(lo, m, 1, out)


def _prune_backward(comps: List[Comparator], req_ranks: Tuple[int, ...]) -> Tuple[Comparator, ...]:
    live = set(req_ranks)
    kept: List[Comparator] = []
    for i, j in reversed(comps):
        if i in live or j in live:
            kept.append((i, j))
            live.add(i)
            live.add(j)
    kept.reverse()
    return tuple(kept)


def batcher_reference_network(task: ArenaTask) -> Tuple[Comparator, ...]:
    n = task.width
    if task.family == "extrema":
        # Direct min/max tournament: pair adjacent wires, route mins -> 0, maxs -> n-1
        comps: List[Comparator] = []
        mins: List[int] = []
        maxs: List[int] = []
        for i in range(0, n - 1, 2):
            comps.append((i, i + 1))
            mins.append(i)
            maxs.append(i + 1)
        if n % 2 == 1:
            mins.append(n - 1)
            maxs.append(n - 1)
        for w in mins[1:]:
            comps.append((0, w))
        for w in reversed(maxs):
            if w != n - 1:
                comps.append((w, n - 1))
        return tuple(comps)
    p2 = 1
    while p2 < n:
        p2 *= 2
    raw: List[Comparator] = []
    _batcher_oddeven_sort(0, p2, raw)
    trimmed = [(i, j) for (i, j) in raw if i < n and j < n]
    return _prune_backward(trimmed, task.ranks)
