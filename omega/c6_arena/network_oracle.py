"""Exact bit-parallel Knuth 0-1 comparator-network oracle & bounded edit parser.

Evaluates ALL 2^n (<= 4,096) binary inputs simultaneously in microseconds via
bit-parallel AND/OR wire operations, extracts deterministic lowest-index failing
counterexamples, computes dependency depth & canonical domain-separated CIDs,
and parses the bounded network-edit proposal grammar fail-closed.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from tasks import ArenaTask, Comparator, encode_network_hex

MAX_EDIT_COMMANDS = 8
MAX_COMPARATORS = 96
CANDIDATE_CID_DOMAIN = "llb.c6_arena.net.v1"

# Precomputed bit-parallel truth tables per width n in {8..12}
_TRUTH_CACHE: Dict[int, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}


def _get_truth_tables(n: int) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Return (input_wire_bits[0..n-1], sorted_rank_bits[0..n-1]) over all 2^n binary vectors.

    Bit `m` (`0 <= m < 2^n`) represents binary input vector where wire `w` has bit `(m >> w) & 1`.
    In the sorted output (ascending: 0s first, then 1s), output rank `r` is 1 iff
    `popcount(m) >= n - r`.
    """
    cached = _TRUTH_CACHE.get(n)
    if cached is not None:
        return cached
    total = 1 << n
    in_wires = [0] * n
    rank_ref = [0] * n
    for m in range(total):
        bit = 1 << m
        ones = m.bit_count()
        for w in range(n):
            if (m >> w) & 1:
                in_wires[w] |= bit
        for r in range(n - ones, n):
            rank_ref[r] |= bit
    res = (tuple(in_wires), tuple(rank_ref))
    _TRUTH_CACHE[n] = res
    return res


def candidate_cid_bytes(width: int, comps: Tuple[Comparator, ...]) -> bytes:
    """Domain-separated FIPS 180-4 SHA-256 matching C11 `llb_cid_from_domain` byte-for-byte."""
    dom = CANDIDATE_CID_DOMAIN.encode("ascii")
    payload = f"{width}|{encode_network_hex(comps)}".encode("ascii")
    h = hashlib.sha256()
    h.update(b"LLB-OECP2-CID-v1")
    h.update(struct.pack("<I", len(dom)))
    h.update(dom)
    h.update(struct.pack("<Q", len(payload)))
    h.update(payload)
    return h.digest()


def network_depth(width: int, comps: Tuple[Comparator, ...]) -> int:
    wire_d = [0] * width
    max_d = 0
    for i, j in comps:
        d = (wire_d[i] if wire_d[i] >= wire_d[j] else wire_d[j]) + 1
        wire_d[i] = d
        wire_d[j] = d
        if d > max_d:
            max_d = d
    return max_d


def validate_network(width: int, comps: Tuple[Comparator, ...]) -> Optional[str]:
    if len(comps) > MAX_COMPARATORS:
        return f"comparator count {len(comps)} exceeds max {MAX_COMPARATORS}"
    for idx, (i, j) in enumerate(comps):
        if not (0 <= i < j < width):
            return f"invalid comparator ({i},{j}) at index {idx} for width {width}"
    return None


@dataclass(frozen=True)
class OracleResult:
    ok: bool
    width: int
    n_comps: int
    depth: int
    cid_bytes: bytes
    cid_hex: str
    failing_input_mask: int = 0
    expected_mask: int = 0
    observed_mask: int = 0
    error: Optional[str] = None


def evaluate_single_input(width: int, comps: Tuple[Comparator, ...], input_mask: int) -> int:
    state = input_mask
    for i, j in comps:
        bi = (state >> i) & 1
        bj = (state >> j) & 1
        if bi > bj:
            state ^= (1 << i) | (1 << j)
    return state


def verify_network(task: ArenaTask, comps: Tuple[Comparator, ...]) -> OracleResult:
    n = task.width
    err = validate_network(n, comps)
    cid = candidate_cid_bytes(n, comps)
    if err is not None:
        return OracleResult(
            ok=False, width=n, n_comps=len(comps), depth=0,
            cid_bytes=cid, cid_hex=cid.hex(), error=err,
        )
    in_wires, rank_ref = _get_truth_tables(n)
    wires = list(in_wires)
    for i, j in comps:
        a = wires[i]
        b = wires[j]
        wires[i] = a & b
        wires[j] = a | b

    diff_union = 0
    for r in task.ranks:
        diff_union |= wires[r] ^ rank_ref[r]

    depth = network_depth(n, comps)
    if diff_union == 0:
        return OracleResult(
            ok=True, width=n, n_comps=len(comps), depth=depth,
            cid_bytes=cid, cid_hex=cid.hex(),
        )

    # Deterministic lowest-index failing binary input mask
    fail_m = (diff_union & -diff_union).bit_length() - 1
    obs_full = evaluate_single_input(n, comps, fail_m)
    ones = fail_m.bit_count()
    exp_mask = 0
    obs_mask = 0
    for r in task.ranks:
        if r >= n - ones:
            exp_mask |= 1 << r
        if (obs_full >> r) & 1:
            obs_mask |= 1 << r
    return OracleResult(
        ok=False, width=n, n_comps=len(comps), depth=depth,
        cid_bytes=cid, cid_hex=cid.hex(),
        failing_input_mask=fail_m, expected_mask=exp_mask, observed_mask=obs_mask,
    )


@dataclass(frozen=True)
class ParseResult:
    ok: bool
    network: Tuple[Comparator, ...] = ()
    n_commands: int = 0
    error: Optional[str] = None


def _parse_hex_pairs(tok: str, width: int) -> Tuple[Optional[List[Comparator]], Optional[str]]:
    if not tok or len(tok) % 2 != 0:
        return None, f"malformed hex comparator stream '{tok[:24]}'"
    pairs: List[Comparator] = []
    for k in range(0, len(tok), 2):
        ch_i, ch_j = tok[k], tok[k + 1]
        if ch_i not in "0123456789abcdefABCDEF" or ch_j not in "0123456789abcdefABCDEF":
            return None, f"non-hex wire digit in '{tok[k:k+2]}'"
        i, j = int(ch_i, 16), int(ch_j, 16)
        if not (0 <= i < j < width):
            return None, f"wire pair ({i},{j}) out of ordered range 0 <= i < j < {width}"
        pairs.append((i, j))
    return pairs, None


def parse_and_apply_proposal(
    text: str, base_network: Tuple[Comparator, ...], width: int
) -> ParseResult:
    """Strictly parse bounded edit grammar (DELETE/REPLACE/INSERT/FULL + END)."""
    cur = list(base_network)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ParseResult(ok=False, error="empty proposal")

    saw_end = False
    n_cmds = 0
    for idx_ln, ln in enumerate(lines):
        if ln == "END":
            if idx_ln != len(lines) - 1:
                return ParseResult(ok=False, error="nonblank trailing content after END")
            saw_end = True
            break
        parts = ln.split()
        op = parts[0]
        if op not in ("DELETE", "REPLACE", "INSERT", "FULL"):
            return ParseResult(ok=False, error=f"unknown command '{op}'")
        n_cmds += 1
        if n_cmds > MAX_EDIT_COMMANDS:
            return ParseResult(ok=False, error=f"exceeded max {MAX_EDIT_COMMANDS} edit commands")

        try:
            if op == "DELETE":
                if len(parts) != 3:
                    return ParseResult(ok=False, error="DELETE requires 2 integer bounds")
                a, b = int(parts[1]), int(parts[2])
                if not (0 <= a <= b <= len(cur)):
                    return ParseResult(ok=False, error=f"DELETE range [{a},{b}) out of bounds {len(cur)}")
                del cur[a:b]
            elif op == "REPLACE":
                if len(parts) != 4:
                    return ParseResult(ok=False, error="REPLACE requires a b hex")
                a, b = int(parts[1]), int(parts[2])
                if not (0 <= a <= b <= len(cur)):
                    return ParseResult(ok=False, error=f"REPLACE range [{a},{b}) out of bounds {len(cur)}")
                pairs, perr = _parse_hex_pairs(parts[3], width)
                if perr is not None or pairs is None:
                    return ParseResult(ok=False, error=perr)
                cur[a:b] = pairs
            elif op == "INSERT":
                if len(parts) != 3:
                    return ParseResult(ok=False, error="INSERT requires pos hex")
                pos = int(parts[1])
                if not (0 <= pos <= len(cur)):
                    return ParseResult(ok=False, error=f"INSERT pos {pos} out of bounds {len(cur)}")
                pairs, perr = _parse_hex_pairs(parts[2], width)
                if perr is not None or pairs is None:
                    return ParseResult(ok=False, error=perr)
                cur[pos:pos] = pairs
            elif op == "FULL":
                if len(parts) != 2:
                    return ParseResult(ok=False, error="FULL requires 1 hex payload")
                pairs, perr = _parse_hex_pairs(parts[1], width)
                if perr is not None or pairs is None:
                    return ParseResult(ok=False, error=perr)
                cur = list(pairs)
        except ValueError as exc:
            return ParseResult(ok=False, error=f"integer parse error: {exc}")

        if len(cur) > MAX_COMPARATORS:
            return ParseResult(ok=False, error=f"network length {len(cur)} exceeds max {MAX_COMPARATORS}")

    if not saw_end or n_cmds == 0:
        return ParseResult(ok=False, error="missing END terminator or zero edit commands")
    net = tuple(cur)
    verr = validate_network(width, net)
    if verr is not None:
        return ParseResult(ok=False, error=verr)
    return ParseResult(ok=True, network=net, n_commands=n_cmds)
