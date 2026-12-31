"""Single-Authority C11 LlbEvidenceStore ctypes Bridge & 232 B Proof Witness Verifier.

Resolves Astra Round 2 §§10.2, 12.3 & Astra Round 3A §5.3:
  1. Single C11 Belnap/CvRDT Authority: Python allocates and mutates the exact C11
     `LlbEvidenceStore` (`llb_continuation.h` @ `539f93f`) via `ctypes` (`CONFLICTED -> NO_WINNER`).
  2. Dual Python + C11 Unverified-Ingestion Allowlist: raw event ingestion validates 32/64-bit ABI
     integer ranges BEFORE narrowing and enforces `{CANDIDATE_SUPPORT, MATH_REFUTATION, EXEC_ERROR}`
     at BOTH Python and C11 (`llb_c11_ev_ingest_fields`) boundaries.
  3. C11 Problem-Bound Proof Verification: `C11RecurrenceGoalSpec` embeds `problem_cid[32]`, and
     `llb_c11_verify_and_ingest_recurrence_232b` enforces `spec.problem_cid == store.problem_cid`
     directly inside C11 before computing `goal_cid` and running `Check(...) == LLB_CHK_OK`.
  4. Shared Canonical Witness Registry: stores sharing a `problem_cid` share a canonical bijective
     `branch_id <-> witness_id` (`0..63`) registry by default, and merges fail closed if any two
     stores ever carry conflicting `witness_id -> branch_id` bindings.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
import ctypes
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import os
from pathlib import Path
import subprocess
from typing import Sequence


DEFAULT_BUILD_DIR = Path("/tmp/minsky-omega-build/w3-proof-witnesses")
DEFAULT_SO_PATH = DEFAULT_BUILD_DIR / "libllb_evidence.so"
THIS_DIR = Path(__file__).resolve().parent

_U32_MAX = 0xFFFFFFFF
_U64_MAX = 0xFFFFFFFFFFFFFFFF


class LlbContStatus(IntEnum):
    OK = 0
    ERR_ARG = -1
    ERR_OOM = -2
    ERR_CAPACITY = -15


class LlbPdagStatus(IntEnum):
    OK = 0
    ERR_ARG = -1
    ERR_CAPACITY = -2
    ERR_CYCLE = -3
    ERR_NOT_FOUND = -4
    ERR_BAD_HEADER = -5
    ERR_GOAL_CID = -6
    ERR_WORLD_CID = -7
    ERR_CHECKER_CID = -8
    ERR_BAD_EVENT = -9
    ERR_INTEGRITY = -10
    ERR_CHECK_FAILED = -11
    ERR_IO = -12
    ERR_OVERFLOW = -13
    ERR_PROBLEM_CID = -14


class C11BelnapState(IntEnum):
    UNKNOWN = 0
    SUPPORTED = 1
    REFUTED = 2
    CONFLICTED = 3


class C11EvidenceKind(IntEnum):
    CANDIDATE_SUPPORT = 1
    VERIFIED_SUPPORT = 2
    MATH_REFUTATION = 3
    EXEC_ERROR = 4


_UNVERIFIED_KIND_ALLOWLIST = frozenset(
    {
        int(C11EvidenceKind.CANDIDATE_SUPPORT),
        int(C11EvidenceKind.MATH_REFUTATION),
        int(C11EvidenceKind.EXEC_ERROR),
    }
)


class PartitionMismatchError(ValueError):
    """Raised when merging or ingesting across distinct (problem_cid, world_cid) partitions."""


class UnverifiedEscalationError(PermissionError):
    """Raised when Python tries to mint VERIFIED_SUPPORT without a C11-checked 232 B witness."""


class EvidenceCapacityError(RuntimeError):
    """Raised when C11 LlbEvidenceStore hits bounded capacity (256 atoms / 64 claims / 64 nogoods)."""


class WitnessAliasConflictError(ValueError):
    """Raised when merging stores whose witness registries map the same witness_id to distinct branches."""


class _C11ClaimCellStruct(ctypes.Structure):
    _fields_ = [
        ("claim_id", ctypes.c_uint64),
        ("support_set", ctypes.c_uint64),
        ("verified_support_set", ctypes.c_uint64),
        ("refute_set", ctypes.c_uint64),
        ("exec_error_set", ctypes.c_uint64),
        ("active_premise_union", ctypes.c_uint64),
        ("total_support_weight", ctypes.c_uint64),
        ("verified_support_weight", ctypes.c_uint64),
        ("support_count", ctypes.c_uint32),
        ("verified_support_count", ctypes.c_uint32),
        ("refute_count", ctypes.c_uint32),
        ("exec_error_count", ctypes.c_uint32),
        ("invalidated_count", ctypes.c_uint32),
        ("state", ctypes.c_uint32),
    ]


class C11RecurrenceGoalSpec(ctypes.Structure):
    _fields_ = [
        ("problem_cid", ctypes.c_uint8 * 32),
        ("modulus", ctypes.c_int64),
        ("seed_a", ctypes.c_int64),
        ("mul_b", ctypes.c_int64),
        ("mul_c", ctypes.c_int64),
        ("target_sum", ctypes.c_int64),
        ("target_sum_sq", ctypes.c_int64),
        ("target_prod", ctypes.c_int64),
        ("n_steps", ctypes.c_uint32),
    ]

    def set_problem_cid(self, problem_cid: bytes) -> None:
        if len(problem_cid) != 32:
            raise ValueError("problem_cid must be exact 32-byte SHA-256 CID")
        for idx, b in enumerate(problem_cid):
            self.problem_cid[idx] = b

    def get_problem_cid(self) -> bytes:
        return bytes(self.problem_cid)


@dataclass(frozen=True)
class ClaimCellView:
    claim_id: int
    state: C11BelnapState
    support_set: int
    verified_support_set: int
    refute_set: int
    exec_error_set: int
    active_premise_union: int
    total_support_weight: int
    verified_support_weight: int
    support_count: int
    verified_support_count: int
    refute_count: int
    exec_error_count: int
    invalidated_count: int


class CanonicalWitnessRegistry:
    """Bijective problem-scoped witness allocator (`0 <= witness_id < 64`), zero bit-aliasing."""

    MAX_WITNESSES = 64

    def __init__(self, problem_cid: bytes) -> None:
        if len(problem_cid) != 32:
            raise ValueError("problem_cid must be exact 32-byte SHA-256 CID")
        self.problem_cid = bytes(problem_cid)
        self._branch_to_wid: dict[str, int] = {}
        self._wid_to_branch: dict[int, str] = {}
        self._reserved_raw_wids: set[int] = set()

    def register(
        self,
        branch_id: str,
        extra_reserved: AbstractSet[int] = frozenset(),
    ) -> int:
        if not isinstance(branch_id, str) or not branch_id:
            raise ValueError("branch_id must be a non-empty string")
        existing = self._branch_to_wid.get(branch_id)
        if existing is not None:
            return existing
        for wid in range(self.MAX_WITNESSES):
            if (
                wid not in self._wid_to_branch
                and wid not in self._reserved_raw_wids
                and wid not in extra_reserved
            ):
                self._branch_to_wid[branch_id] = wid
                self._wid_to_branch[wid] = branch_id
                return wid
        raise EvidenceCapacityError(
            f"Witness registry full ({self.MAX_WITNESSES}); refusing modulo aliasing for {branch_id!r}"
        )

    def reserve_raw_id(self, witness_id: int) -> None:
        iwid = _require_int_in_range("witness_id", witness_id, 0, self.MAX_WITNESSES - 1)
        if iwid not in self._wid_to_branch:
            self._reserved_raw_wids.add(iwid)

    def branch_for_wid(self, witness_id: int) -> str | None:
        return self._wid_to_branch.get(witness_id)

    def bind_explicit(self, witness_id: int, branch_id: str) -> None:
        if not isinstance(branch_id, str) or not branch_id:
            raise ValueError("branch_id must be a non-empty string")
        iwid = _require_int_in_range("witness_id", witness_id, 0, self.MAX_WITNESSES - 1)
        if iwid in self._reserved_raw_wids:
            raise WitnessAliasConflictError(
                f"witness_id={iwid} already reserved by raw/envelope ingestion, cannot bind to {branch_id!r}"
            )
        existing_branch = self._wid_to_branch.get(iwid)
        if existing_branch is not None and existing_branch != branch_id:
            raise WitnessAliasConflictError(
                f"witness_id={iwid} already bound to {existing_branch!r}, cannot rebind to {branch_id!r}"
            )
        existing_wid = self._branch_to_wid.get(branch_id)
        if existing_wid is not None and existing_wid != iwid:
            raise WitnessAliasConflictError(
                f"branch_id={branch_id!r} already bound to witness_id={existing_wid} != {iwid}"
            )
        self._wid_to_branch[iwid] = branch_id
        self._branch_to_wid[branch_id] = iwid

    def snapshot_wid_map(self) -> dict[int, str]:
        return dict(self._wid_to_branch)

    def snapshot_branch_map(self) -> dict[str, int]:
        return dict(self._branch_to_wid)

    def snapshot_reserved_raw_wids(self) -> set[int]:
        return set(self._reserved_raw_wids)


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_SHARED_WITNESS_REGISTRIES: dict[bytes, CanonicalWitnessRegistry] = {}


def get_shared_witness_registry(problem_cid: bytes) -> CanonicalWitnessRegistry:
    reg = _SHARED_WITNESS_REGISTRIES.get(problem_cid)
    if reg is None:
        reg = CanonicalWitnessRegistry(problem_cid)
        _SHARED_WITNESS_REGISTRIES[problem_cid] = reg
    return reg


def shared_lib_sha256(so_path: Path | str = DEFAULT_SO_PATH) -> str:
    resolved = ensure_c11_shared_lib(so_path).resolve()
    return hashlib.sha256(resolved.read_bytes()).hexdigest()


def verify_shared_lib_sha256(expected_hex: str, so_path: Path | str = DEFAULT_SO_PATH) -> str:
    actual = shared_lib_sha256(so_path)
    if actual != expected_hex.lower():
        raise ValueError(f"Shared library SHA-256 mismatch: actual={actual} != expected={expected_hex}")
    return actual


def _require_int_in_range(name: str, val: int, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}")
    iv = int(val)
    if iv < lo or iv > hi:
        raise ValueError(f"{name}={iv} outside representable C ABI range [{lo}, {hi}]")
    return iv


class C11CheckerKind(IntEnum):
    NONE = 0
    RECURRENCE_CERT = 1
    PATCH_BUILD_TEST = 2
    COUNTEREXAMPLE_REFUTE = 3
    NETWORK_CORRECT = 4
    NETWORK_COUNTEREXAMPLE = 5


class C11NetworkGoalSpec(ctypes.Structure):
    _fields_ = [
        ("problem_cid", ctypes.c_uint8 * 32),
        ("width", ctypes.c_uint16),
        ("req_rank_mask", ctypes.c_uint16),
        ("target_comps", ctypes.c_uint16),
        ("max_comps", ctypes.c_uint16),
        ("family_id", ctypes.c_uint32),
        ("n_comps", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16),
        ("comps_ij", ctypes.c_uint8 * 192),
    ]

    @classmethod
    def from_comps(
        cls,
        problem_cid: bytes,
        width: int,
        req_rank_mask: int,
        target_comps: int,
        family_id: int,
        comps: Sequence[tuple[int, int]],
        max_comps: int = 96,
    ) -> C11NetworkGoalSpec:
        if len(problem_cid) != 32:
            raise ValueError("problem_cid must be 32 bytes")
        if len(comps) > 96:
            raise ValueError("network exceeds max 96 comparators")
        arr_p = (ctypes.c_uint8 * 32).from_buffer_copy(problem_cid)
        arr_c = (ctypes.c_uint8 * 192)()
        for idx, (i, j) in enumerate(comps):
            arr_c[idx * 2] = int(i) & 0xFF
            arr_c[idx * 2 + 1] = int(j) & 0xFF
        return cls(
            problem_cid=arr_p,
            width=int(width),
            req_rank_mask=int(req_rank_mask),
            target_comps=int(target_comps),
            max_comps=int(max_comps),
            family_id=int(family_id),
            n_comps=len(comps),
            reserved=0,
            comps_ij=arr_c,
        )


MASTER_HOST_DIR = Path(
    os.environ.get("LLB_MASTER_HOST_DIR", "/home/omen/worktrees/eureka-minsky-omega-join/host")
)


def _c11_sources_digest() -> str:
    h = hashlib.sha256()
    src = THIS_DIR / "llb_evidence_exports.c"
    if src.is_file():
        h.update(b"llb_evidence_exports.c")
        h.update(src.read_bytes())
    hdr_dir = MASTER_HOST_DIR if (MASTER_HOST_DIR / "llb_minsky_omega.h").is_file() else THIS_DIR
    # Hash EVERY llb_*.h master header so any upstream header change invalidates .so cache!
    for p in sorted(hdr_dir.glob("llb_*.h")):
        h.update(p.name.encode("ascii"))
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def ensure_c11_shared_lib(so_path: Path | str = DEFAULT_SO_PATH) -> Path:
    target = Path(so_path)
    if target == DEFAULT_SO_PATH:
        target = target.with_name(f"libllb_evidence_{_c11_sources_digest()}.so")
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    src = THIS_DIR / "llb_evidence_exports.c"
    inc_dir = MASTER_HOST_DIR if (MASTER_HOST_DIR / "llb_minsky_omega.h").is_file() else THIS_DIR
    cc = "/usr/bin/clang-21" if Path("/usr/bin/clang-21").is_file() else "cc"
    cmd = [
        cc,
        "-std=c11",
        "-O2",
        "-g",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-function",
        f"-I{inc_dir}",
        str(src),
        "-lpthread",
        "-lm",
        "-o",
        str(target),
    ]
    subprocess.run(cmd, check=True)
    return target


def load_c11_evidence_lib(
    so_path: Path | str = DEFAULT_SO_PATH,
    expected_sha256: str | None = None,
) -> ctypes.CDLL:
    resolved = ensure_c11_shared_lib(so_path).resolve()
    digest_now = hashlib.sha256(resolved.read_bytes()).hexdigest()
    pin = expected_sha256 or os.environ.get("LLB_EVIDENCE_SO_SHA256")
    if pin and digest_now != pin.lower():
        raise ValueError(f"Pinned shared library SHA-256 mismatch: actual={digest_now} != expected={pin}")
    cached = _LIB_CACHE.get(resolved)
    if cached is not None:
        if getattr(cached, "_verified_sha256", None) != digest_now:
            raise RuntimeError(f"Loaded shared library digest changed on disk: {resolved}")
        return cached

    lib = ctypes.CDLL(str(resolved))
    lib._verified_sha256 = digest_now  # type: ignore[attr-defined]
    lib._resolved_path = str(resolved)  # type: ignore[attr-defined]

    lib.llb_c11_sizeof_evidence_store.argtypes = []
    lib.llb_c11_sizeof_evidence_store.restype = ctypes.c_size_t

    lib.llb_c11_sizeof_claim_cell.argtypes = []
    lib.llb_c11_sizeof_claim_cell.restype = ctypes.c_size_t

    lib.llb_c11_ev_init.argtypes = [ctypes.c_void_p]
    lib.llb_c11_ev_init.restype = None

    lib.llb_c11_ev_ingest_fields.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.llb_c11_ev_ingest_fields.restype = ctypes.c_int

    lib.llb_c11_ev_record_nogood.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.llb_c11_ev_record_nogood.restype = ctypes.c_int

    lib.llb_c11_ev_premises_valid.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.llb_c11_ev_premises_valid.restype = ctypes.c_int

    lib.llb_c11_ev_merge.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.llb_c11_ev_merge.restype = ctypes.c_int

    lib.llb_c11_ev_merge_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
    ]
    lib.llb_c11_ev_merge_batch.restype = ctypes.c_int

    lib.llb_c11_ev_claim_state.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.llb_c11_ev_claim_state.restype = ctypes.c_int

    lib.llb_c11_ev_get_claim_cell.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(_C11ClaimCellStruct),
    ]
    lib.llb_c11_ev_get_claim_cell.restype = ctypes.c_int

    lib.llb_c11_ev_select_winner.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.llb_c11_ev_select_winner.restype = ctypes.c_int

    lib.llb_c11_ev_n_atoms.argtypes = [ctypes.c_void_p]
    lib.llb_c11_ev_n_atoms.restype = ctypes.c_uint32

    lib.llb_c11_ev_n_claims.argtypes = [ctypes.c_void_p]
    lib.llb_c11_ev_n_claims.restype = ctypes.c_uint32

    lib.llb_c11_ev_n_nogoods.argtypes = [ctypes.c_void_p]
    lib.llb_c11_ev_n_nogoods.restype = ctypes.c_uint32

    lib.llb_c11_ev_compute_cid.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.llb_c11_ev_compute_cid.restype = ctypes.c_int

    lib.llb_c11_cid_from_domain.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
    ]
    lib.llb_c11_cid_from_domain.restype = None

    lib.llb_c11_build_recurrence_witness_232b.argtypes = [
        ctypes.POINTER(C11RecurrenceGoalSpec),
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
    ]
    lib.llb_c11_build_recurrence_witness_232b.restype = ctypes.c_int

    lib.llb_c11_verify_and_ingest_recurrence_232b.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(C11RecurrenceGoalSpec),
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.llb_c11_verify_and_ingest_recurrence_232b.restype = ctypes.c_int

    lib.llb_c11_build_network_witness_232b.argtypes = [
        ctypes.POINTER(C11NetworkGoalSpec),
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint16,
        ctypes.c_uint16,
        ctypes.c_uint16,
        ctypes.c_char_p,
    ]
    lib.llb_c11_build_network_witness_232b.restype = ctypes.c_int

    lib.llb_c11_verify_and_ingest_network_232b.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(C11NetworkGoalSpec),
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.llb_c11_verify_and_ingest_network_232b.restype = ctypes.c_int

    lib.llb_c11_omega_coord_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.llb_c11_omega_coord_open.restype = ctypes.c_void_p

    lib.llb_c11_omega_coord_close.argtypes = [ctypes.c_void_p]
    lib.llb_c11_omega_coord_close.restype = None

    lib.llb_c11_omega_coord_kv_len.argtypes = [ctypes.c_void_p]
    lib.llb_c11_omega_coord_kv_len.restype = ctypes.c_uint32

    lib.llb_c11_omega_tx_max_tokens.argtypes = []
    lib.llb_c11_omega_tx_max_tokens.restype = ctypes.c_uint32

    lib.llb_c11_omega_tx_commit_network.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(C11NetworkGoalSpec),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.llb_c11_omega_tx_commit_network.restype = ctypes.c_int

    if ctypes.sizeof(_C11ClaimCellStruct) != lib.llb_c11_sizeof_claim_cell():
        raise RuntimeError(
            f"ABI mismatch on LlbClaimCell: python={ctypes.sizeof(_C11ClaimCellStruct)} "
            f"!= c11={lib.llb_c11_sizeof_claim_cell()}"
        )

    _LIB_CACHE[resolved] = lib
    return lib


def c11_cid_from_domain(
    domain: str,
    payload: bytes | str,
    so_path: Path | str = DEFAULT_SO_PATH,
) -> bytes:
    lib = load_c11_evidence_lib(so_path)
    raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    out = ctypes.create_string_buffer(32)
    lib.llb_c11_cid_from_domain(domain.encode("utf-8"), raw, len(raw), out)
    return out.raw


def build_c11_recurrence_witness_232b(
    spec: C11RecurrenceGoalSpec,
    world_cid: bytes,
    claim_id: int,
    witness_id: int,
    x6: Sequence[int],
    request_id: int = 1,
    world_epoch: int = 1,
    premise_mask: int = 0,
    so_path: Path | str = DEFAULT_SO_PATH,
) -> bytes:
    if len(world_cid) != 32:
        raise ValueError("world_cid must be 32 bytes")
    if len(x6) != 6:
        raise ValueError("x6 must have 6 integer elements")
    _require_int_in_range("claim_id", claim_id, 0, _U64_MAX)
    _require_int_in_range("witness_id", witness_id, 0, _U64_MAX)
    _require_int_in_range("request_id", request_id, 0, _U64_MAX)
    _require_int_in_range("world_epoch", world_epoch, 0, _U64_MAX)
    _require_int_in_range("premise_mask", premise_mask, 0, _U64_MAX)

    lib = load_c11_evidence_lib(so_path)
    arr = (ctypes.c_int64 * 6)(*(int(v) for v in x6))
    out = ctypes.create_string_buffer(232)
    rc = lib.llb_c11_build_recurrence_witness_232b(
        ctypes.byref(spec),
        world_cid,
        ctypes.c_uint64(request_id),
        ctypes.c_uint64(world_epoch),
        ctypes.c_uint64(claim_id),
        ctypes.c_uint64(witness_id),
        ctypes.c_uint64(premise_mask),
        arr,
        out,
    )
    if rc != 0:
        raise ValueError(f"Failed to build 232 B recurrence witness: rc={rc}")
    return out.raw


class C11AuthoritativeEvidenceStore:
    """Python cognition wrapper backed 100% by C11 `LlbEvidenceStore` (`libllb_evidence.so`)."""

    MAX_WITNESSES = 64

    def __init__(
        self,
        problem_id: str | bytes = "default_problem",
        world_cid: bytes | None = None,
        world_epoch: int = 1,
        witness_registry: CanonicalWitnessRegistry | None = None,
        so_path: Path | str = DEFAULT_SO_PATH,
    ) -> None:
        self._so_path = Path(so_path)
        self._lib = load_c11_evidence_lib(self._so_path)
        self._store_size = int(self._lib.llb_c11_sizeof_evidence_store())
        self._buf = (ctypes.c_uint8 * self._store_size)()
        self._ptr = ctypes.cast(self._buf, ctypes.c_void_p)
        self._lib.llb_c11_ev_init(self._ptr)

        if isinstance(problem_id, bytes) and len(problem_id) == 32:
            self.problem_cid = bytes(problem_id)
        else:
            self.problem_cid = c11_cid_from_domain("oecp2.problem.v1", problem_id, self._so_path)

        if world_cid is None:
            self.world_cid = c11_cid_from_domain("oecp2.world_snapshot.v1", b"default_world", self._so_path)
        else:
            if len(world_cid) != 32:
                raise ValueError("world_cid must be exact 32-byte SHA-256 CID")
            self.world_cid = bytes(world_cid)

        self.world_epoch = _require_int_in_range("world_epoch", world_epoch, 0, _U64_MAX)
        if witness_registry is None:
            self.witness_registry = get_shared_witness_registry(self.problem_cid)
        else:
            if witness_registry.problem_cid != self.problem_cid:
                raise PartitionMismatchError("witness_registry.problem_cid mismatches store.problem_cid")
            self.witness_registry = witness_registry
        self._local_wid_to_branch: dict[int, str] = {}
        self._local_raw_wids: set[int] = set()

    @property
    def n_atoms(self) -> int:
        return int(self._lib.llb_c11_ev_n_atoms(self._ptr))

    @property
    def n_claims(self) -> int:
        return int(self._lib.llb_c11_ev_n_claims(self._ptr))

    @property
    def n_nogoods(self) -> int:
        return int(self._lib.llb_c11_ev_n_nogoods(self._ptr))

    def raw_bytes(self) -> bytes:
        return bytes(self._buf)

    def store_cid(self) -> bytes:
        out = ctypes.create_string_buffer(32)
        rc = self._lib.llb_c11_ev_compute_cid(self._ptr, out)
        if rc != int(LlbContStatus.OK):
            raise RuntimeError(f"llb_c11_ev_compute_cid failed with rc={rc}")
        return out.raw

    def store_cid_hex(self) -> str:
        return self.store_cid().hex()

    def register_branch_witness(self, branch_id: str) -> int:
        wid = self.witness_registry.register(branch_id, extra_reserved=self._local_raw_wids)
        self._local_wid_to_branch[wid] = branch_id
        return wid

    def _observe_ingested_witness_id(self, witness_id: int) -> None:
        bname = self._local_wid_to_branch.get(witness_id)
        if bname is None:
            bname = self.witness_registry.branch_for_wid(witness_id)
        if bname is not None:
            self._local_wid_to_branch[witness_id] = bname
        else:
            self._local_raw_wids.add(witness_id)
            self.witness_registry.reserve_raw_id(witness_id)

    def _check_status(self, rc: int) -> None:
        if rc == int(LlbContStatus.OK):
            return
        if rc == int(LlbContStatus.ERR_CAPACITY):
            raise EvidenceCapacityError("C11 LlbEvidenceStore capacity exceeded (store left untouched)")
        raise ValueError(f"C11 LlbEvidenceStore rejected operation with status={rc}")

    def ingest_raw(
        self,
        claim_id: int,
        witness_id: int,
        kind: C11EvidenceKind | int,
        premise_mask: int = 0,
        weight_q16: int = 65536,
        world_id: int | None = None,
    ) -> None:
        """Ingests a non-VERIFIED_SUPPORT event into C11 LlbEvidenceStore.

        Validates integer ranges BEFORE C ABI narrowing and enforces the unverified-event
        allowlist `{CANDIDATE_SUPPORT, MATH_REFUTATION, EXEC_ERROR}` at both Python and C11!
        """
        ikind = _require_int_in_range("kind", int(kind) if isinstance(kind, C11EvidenceKind) else kind, 0, _U32_MAX)
        if ikind == int(C11EvidenceKind.VERIFIED_SUPPORT):
            raise UnverifiedEscalationError(
                "Direct VERIFIED_SUPPORT ingestion is forbidden; pass a 232 B OECP-2 proof witness "
                "through C11 Check(g, world_cid, checker_cid, witness) == 1."
            )
        if ikind not in _UNVERIFIED_KIND_ALLOWLIST:
            raise ValueError(f"Unsupported unverified evidence kind={ikind}")

        iclaim = _require_int_in_range("claim_id", claim_id, 0, _U64_MAX)
        iwid = _require_int_in_range("witness_id", witness_id, 0, _U64_MAX)
        iprem = _require_int_in_range("premise_mask", premise_mask, 0, _U64_MAX)
        iweight = _require_int_in_range("weight_q16", weight_q16, 1, _U32_MAX)

        wid_world = self.world_epoch if world_id is None else _require_int_in_range("world_id", world_id, 0, _U64_MAX)
        if wid_world != self.world_epoch:
            raise PartitionMismatchError(
                f"Event world_id={wid_world} mismatches store world_epoch={self.world_epoch}"
            )
        rc = self._lib.llb_c11_ev_ingest_fields(
            self._ptr,
            ctypes.c_uint64(iclaim),
            ctypes.c_uint64(iwid),
            ctypes.c_uint64(iprem),
            ctypes.c_uint64(wid_world),
            ctypes.c_uint32(ikind),
            ctypes.c_uint32(iweight),
        )
        self._check_status(rc)
        self._observe_ingested_witness_id(iwid)

    def ingest_branch_event(
        self,
        claim_id: int,
        branch_id: str,
        kind: C11EvidenceKind | int,
        premise_mask: int = 0,
        confidence: float = 1.0,
    ) -> int:
        wid = self.register_branch_witness(branch_id)
        w_q16 = max(1, min(_U32_MAX, int(round(float(confidence) * 65536.0))))
        self.ingest_raw(
            claim_id=claim_id,
            witness_id=wid,
            kind=kind,
            premise_mask=premise_mask,
            weight_q16=w_q16,
        )
        return wid

    def verify_and_ingest_recurrence_witness(
        self,
        spec: C11RecurrenceGoalSpec,
        wire_envelope_232b: bytes,
    ) -> None:
        """Verifies `spec.problem_cid == self.problem_cid` + 232 B witness in C11 and ingests."""
        raw = bytes(wire_envelope_232b)
        rc = self._lib.llb_c11_verify_and_ingest_recurrence_232b(
            self._ptr,
            self.problem_cid,
            ctypes.byref(spec),
            self.world_cid,
            ctypes.c_uint64(self.world_epoch),
            raw,
            len(raw),
        )
        if rc == int(LlbPdagStatus.OK):
            env_wid = int.from_bytes(raw[136:144], "little")
            self._observe_ingested_witness_id(env_wid)
            return
        if rc == int(LlbPdagStatus.ERR_PROBLEM_CID):
            raise PartitionMismatchError(
                "C11 verifier rejected witness: spec.problem_cid mismatches store.problem_cid"
            )
        if rc == int(LlbPdagStatus.ERR_CAPACITY):
            raise EvidenceCapacityError("C11 LlbEvidenceStore capacity exceeded during witness ingest")
        raise ValueError(f"232 B proof witness rejected fail-closed by C11 verifier (rc={rc})")

    def build_and_ingest_network_witness(
        self,
        spec: C11NetworkGoalSpec,
        checker_kind: C11CheckerKind | int,
        witness_id: int,
        input_mask: int = 0,
        expected_mask: int = 0,
        observed_mask: int = 0,
        premise_mask: int = 0,
        request_id: int = 1,
    ) -> bytes:
        """Build a 232 B C11 network witness frame and verify+ingest it fail-closed in C11."""
        iwid = _require_int_in_range("witness_id", witness_id, 0, 63)
        out = ctypes.create_string_buffer(232)
        rc_b = self._lib.llb_c11_build_network_witness_232b(
            ctypes.byref(spec),
            ctypes.c_uint32(int(checker_kind)),
            self.world_cid,
            ctypes.c_uint64(request_id),
            ctypes.c_uint64(self.world_epoch),
            ctypes.c_uint64(iwid),
            ctypes.c_uint64(premise_mask),
            ctypes.c_uint16(input_mask),
            ctypes.c_uint16(expected_mask),
            ctypes.c_uint16(observed_mask),
            out,
        )
        if rc_b != int(LlbPdagStatus.OK):
            raise ValueError(f"C11 network witness build failed (rc={rc_b})")
        raw = out.raw
        self.verify_and_ingest_network_witness(
            spec, checker_kind, raw, expected_request_id=request_id
        )
        return raw

    def verify_and_ingest_network_witness(
        self,
        spec: C11NetworkGoalSpec,
        checker_kind: C11CheckerKind | int,
        wire_envelope_232b: bytes,
        expected_request_id: int = 0,
    ) -> None:
        raw = bytes(wire_envelope_232b)
        rc = self._lib.llb_c11_verify_and_ingest_network_232b(
            self._ptr,
            self.problem_cid,
            ctypes.byref(spec),
            ctypes.c_uint32(int(checker_kind)),
            self.world_cid,
            ctypes.c_uint64(self.world_epoch),
            ctypes.c_uint64(expected_request_id),
            raw,
            len(raw),
        )
        if rc == int(LlbPdagStatus.OK):
            env_wid = int.from_bytes(raw[136:144], "little")
            self._observe_ingested_witness_id(env_wid)
            return
        if rc == int(LlbPdagStatus.ERR_PROBLEM_CID):
            raise PartitionMismatchError("C11 network verifier rejected problem_cid mismatch")
        if rc == int(LlbPdagStatus.ERR_CAPACITY):
            raise EvidenceCapacityError("C11 LlbEvidenceStore capacity exceeded")
        raise ValueError(f"232 B network witness rejected fail-closed by C11 verifier (rc={rc})")

    def record_nogood(self, premise_mask: int) -> None:
        iprem = _require_int_in_range("premise_mask", premise_mask, 1, _U64_MAX)
        rc = self._lib.llb_c11_ev_record_nogood(self._ptr, ctypes.c_uint64(iprem))
        self._check_status(rc)

    def is_premise_valid(self, premise_mask: int) -> bool:
        iprem = _require_int_in_range("premise_mask", premise_mask, 0, _U64_MAX)
        return bool(self._lib.llb_c11_ev_premises_valid(self._ptr, ctypes.c_uint64(iprem)))

    @staticmethod
    def _extract_bidirectional_view(
        store: C11AuthoritativeEvidenceStore,
    ) -> tuple[dict[int, str], dict[str, int], set[int]]:
        w2b = store.witness_registry.snapshot_wid_map()
        b2w = store.witness_registry.snapshot_branch_map()
        if len(w2b) != len(b2w):
            raise WitnessAliasConflictError("Corrupted non-bijective witness registry detected")
        for wid, bname in w2b.items():
            if b2w.get(bname) != wid:
                raise WitnessAliasConflictError(
                    f"Inconsistent bidirectional mapping for witness_id={wid} / branch={bname!r}"
                )
        for wid, bname in store._local_wid_to_branch.items():
            prev_b = w2b.get(wid)
            if prev_b is not None and prev_b != bname:
                raise WitnessAliasConflictError(
                    f"Local witness_id={wid} ({bname!r}) conflicts with registry ({prev_b!r})"
                )
            prev_w = b2w.get(bname)
            if prev_w is not None and prev_w != wid:
                raise WitnessAliasConflictError(
                    f"Local branch_id={bname!r} (wid={wid}) conflicts with registry (wid={prev_w})"
                )
            w2b[wid] = bname
            b2w[bname] = wid
        raw_wids = store.witness_registry.snapshot_reserved_raw_wids() | set(store._local_raw_wids)
        overlap = raw_wids & w2b.keys()
        if overlap:
            bad = min(overlap)
            raise WitnessAliasConflictError(
                f"witness_id={bad} simultaneously reserved as raw ID and bound to {w2b[bad]!r}"
            )
        return w2b, b2w, raw_wids

    @classmethod
    def _validate_and_combine_registries(
        cls,
        stores: Sequence[C11AuthoritativeEvidenceStore],
    ) -> tuple[dict[int, str], dict[str, int], set[int]]:
        first = stores[0]
        combined_w2b: dict[int, str] = {}
        combined_b2w: dict[str, int] = {}
        combined_raw: set[int] = set()

        for s in stores:
            if (
                s.problem_cid != first.problem_cid
                or s.world_cid != first.world_cid
                or s.world_epoch != first.world_epoch
            ):
                raise PartitionMismatchError(
                    "Refusing CvRDT merge across distinct (problem_cid, world_cid, world_epoch) partitions"
                )
            s_w2b, s_b2w, s_raw = cls._extract_bidirectional_view(s)
            for wid, bname in s_w2b.items():
                if wid in combined_raw:
                    raise WitnessAliasConflictError(
                        f"Conflicting witness_id={wid}: anonymous raw ID vs branch {bname!r}"
                    )
                cur_b = combined_w2b.get(wid)
                if cur_b is not None and cur_b != bname:
                    raise WitnessAliasConflictError(
                        f"Conflicting witness_id={wid} across merged stores ({cur_b!r} vs {bname!r})"
                    )
            for bname, wid in s_b2w.items():
                cur_w = combined_b2w.get(bname)
                if cur_w is not None and cur_w != wid:
                    raise WitnessAliasConflictError(
                        f"Conflicting branch_id={bname!r} across merged stores (wid={cur_w} vs wid={wid})"
                    )
            for rwid in s_raw:
                if rwid in combined_w2b:
                    raise WitnessAliasConflictError(
                        f"Conflicting witness_id={rwid}: branch {combined_w2b[rwid]!r} vs anonymous raw ID"
                    )
            combined_w2b.update(s_w2b)
            combined_b2w.update(s_b2w)
            combined_raw.update(s_raw)

        return combined_w2b, combined_b2w, combined_raw

    def _assert_merge_compatible(self, other: C11AuthoritativeEvidenceStore) -> None:
        self._validate_and_combine_registries((self, other))

    def merge_in_place(self, other: C11AuthoritativeEvidenceStore) -> None:
        combined_w2b, _, combined_raw = self._validate_and_combine_registries((self, other))
        rc = self._lib.llb_c11_ev_merge(self._ptr, other._ptr)
        self._check_status(rc)
        for rwid in sorted(combined_raw):
            self.witness_registry.reserve_raw_id(rwid)
            self._local_raw_wids.add(rwid)
        for wid, bname in sorted(combined_w2b.items()):
            self.witness_registry.bind_explicit(wid, bname)
            self._local_wid_to_branch[wid] = bname

    @classmethod
    def merge_batch(
        cls,
        stores: Sequence[C11AuthoritativeEvidenceStore],
    ) -> C11AuthoritativeEvidenceStore:
        if not stores:
            raise ValueError("merge_batch requires at least one store")
        first = stores[0]
        combined_w2b, _, combined_raw = cls._validate_and_combine_registries(stores)
        same_reg = all(s.witness_registry is first.witness_registry for s in stores)
        target_reg = first.witness_registry if same_reg else CanonicalWitnessRegistry(first.problem_cid)

        out = cls(
            problem_id=first.problem_cid,
            world_cid=first.world_cid,
            world_epoch=first.world_epoch,
            witness_registry=target_reg,
            so_path=first._so_path,
        )
        arr = (ctypes.c_void_p * len(stores))(*(s._ptr for s in stores))
        rc = out._lib.llb_c11_ev_merge_batch(out._ptr, arr, ctypes.c_uint32(len(stores)))
        out._check_status(rc)
        for rwid in sorted(combined_raw):
            out.witness_registry.reserve_raw_id(rwid)
            out._local_raw_wids.add(rwid)
        for wid, bname in sorted(combined_w2b.items()):
            out.witness_registry.bind_explicit(wid, bname)
            out._local_wid_to_branch[wid] = bname
        return out

    def claim_state(self, claim_id: int) -> C11BelnapState:
        iclaim = _require_int_in_range("claim_id", claim_id, 0, _U64_MAX)
        st = self._lib.llb_c11_ev_claim_state(self._ptr, ctypes.c_uint64(iclaim))
        return C11BelnapState(st)

    def get_claim_cell(self, claim_id: int) -> ClaimCellView | None:
        iclaim = _require_int_in_range("claim_id", claim_id, 0, _U64_MAX)
        cell = _C11ClaimCellStruct()
        found = self._lib.llb_c11_ev_get_claim_cell(
            self._ptr, ctypes.c_uint64(iclaim), ctypes.byref(cell)
        )
        if not found:
            return None
        return ClaimCellView(
            claim_id=int(cell.claim_id),
            state=C11BelnapState(cell.state),
            support_set=int(cell.support_set),
            verified_support_set=int(cell.verified_support_set),
            refute_set=int(cell.refute_set),
            exec_error_set=int(cell.exec_error_set),
            active_premise_union=int(cell.active_premise_union),
            total_support_weight=int(cell.total_support_weight),
            verified_support_weight=int(cell.verified_support_weight),
            support_count=int(cell.support_count),
            verified_support_count=int(cell.verified_support_count),
            refute_count=int(cell.refute_count),
            exec_error_count=int(cell.exec_error_count),
            invalidated_count=int(cell.invalidated_count),
        )

    def select_winner(self, incumbent_claim_id: int | None = None) -> tuple[bool, int | None]:
        out_cid = ctypes.c_uint64(0)
        has_inc = 1 if incumbent_claim_id is not None else 0
        inc_val = _require_int_in_range("incumbent_claim_id", incumbent_claim_id, 0, _U64_MAX) if has_inc else 0
        ok = self._lib.llb_c11_ev_select_winner(
            self._ptr,
            ctypes.c_uint64(inc_val),
            ctypes.c_int(has_inc),
            ctypes.byref(out_cid),
        )
        if ok == 1:
            return True, int(out_cid.value)
        return False, None


class C11OmegaTxCoordinator:
    """Durable C11 LlbOmegaCoordinator / LlbOmegaTx / WorldSTM wrapper for C6-ARENA."""

    def __init__(
        self,
        base_dir: Path | str,
        meta_dir: Path | str,
        initial_pos: int = 0,
        initial_next_token: int = 0,
        so_path: Path | str = DEFAULT_SO_PATH,
    ) -> None:
        self._lib = load_c11_evidence_lib(so_path)
        Path(base_dir).mkdir(parents=True, exist_ok=True)
        Path(meta_dir).mkdir(parents=True, exist_ok=True)
        ep = ctypes.c_uint64(0)
        wcid = ctypes.create_string_buffer(32)
        ccid = ctypes.create_string_buffer(32)
        ptr = self._lib.llb_c11_omega_coord_open(
            str(base_dir).encode("utf-8"),
            str(meta_dir).encode("utf-8"),
            ctypes.c_uint32(initial_pos),
            ctypes.c_int32(initial_next_token),
            ctypes.byref(ep),
            wcid,
            ccid,
        )
        if not ptr:
            raise RuntimeError(f"llb_c11_omega_coord_open failed for {base_dir}")
        self._ptr = ptr
        self.world_epoch = int(ep.value)
        self.world_cid = wcid.raw
        self.commit_cid = ccid.raw
        self.max_tokens = int(self._lib.llb_c11_omega_tx_max_tokens())

    @property
    def kv_len(self) -> int:
        if not self._ptr:
            return 0
        return int(self._lib.llb_c11_omega_coord_kv_len(self._ptr))

    def commit_network(
        self,
        spec: C11NetworkGoalSpec,
        worker: int,
        lane: int,
        tok_ids: Sequence[int],
        terminal_next_token: int,
        rng_counter: int,
        net_hex: str,
        c11_src: str,
        manifest_json: str,
        wire232: bytes,
        premise_mask: int = 0,
        expected_request_id: int = 0,
    ) -> tuple[int, bytes, bytes, int]:
        if not self._ptr:
            raise RuntimeError("C11OmegaTxCoordinator is closed")
        n_toks = len(tok_ids)
        if n_toks <= 0:
            raise ValueError("tok_ids must be non-empty for durable LlbOmegaTx commit")
        arr_t = (ctypes.c_int32 * n_toks)(*[int(x) for x in tok_ids])
        out_ep = ctypes.c_uint64(0)
        out_w = ctypes.create_string_buffer(32)
        out_c = ctypes.create_string_buffer(32)
        out_db = ctypes.c_uint64(0)
        rc = self._lib.llb_c11_omega_tx_commit_network(
            self._ptr,
            ctypes.byref(spec),
            ctypes.c_uint32(worker),
            ctypes.c_uint32(lane),
            ctypes.c_uint64(premise_mask),
            arr_t,
            ctypes.c_uint32(n_toks),
            ctypes.c_int32(terminal_next_token),
            ctypes.c_uint64(rng_counter),
            net_hex.encode("ascii"),
            c11_src.encode("utf-8"),
            manifest_json.encode("utf-8"),
            bytes(wire232),
            ctypes.c_uint64(expected_request_id),
            ctypes.byref(out_ep),
            out_w,
            out_c,
            ctypes.byref(out_db),
        )
        if rc != 0:
            raise RuntimeError(f"llb_c11_omega_tx_commit_network failed fail-closed (rc={rc})")
        self.world_epoch = int(out_ep.value)
        self.world_cid = out_w.raw
        self.commit_cid = out_c.raw
        return self.world_epoch, self.world_cid, self.commit_cid, int(out_db.value)

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.llb_c11_omega_coord_close(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()
