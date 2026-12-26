"""Single-Authority C11 LlbEvidenceStore ctypes Bridge & 232 B Proof Witness Verifier.

Resolves Astra Round 2 §10.2 & §12.3:
  1. Eliminates the divergent Python Belnap lattice (`minsky_cognition.py:BelnapEvidenceLattice`,
     which previously admitted a single `CONFLICTED` claim as a winner). Python now allocates and
     mutates the exact C11 `LlbEvidenceStore` (`llb_continuation.h` @ `539f93f`) via `ctypes`.
  2. Eliminates `print(x)` self-assertion tier escalation: `VERIFIED_SUPPORT` CANNOT be minted via
     raw `ingest_unverified(...)` / `add_event(...)` — it can ONLY enter the C11 store by passing a
     `232 B` `OECP-2` Transferable Proof Witness Envelope through C11 `Check(g, world, checker, w) == 1`.
  3. Enforces `(problem_cid, world_cid, world_id)` partition binding, bijective witness-bit
     allocation (`0 <= witness_id < 64`, zero `& 63` aliasing), and atomic fail-closed capacity
     handling (`LLB_CONT_ERR_CAPACITY = -15` leaves store bytes untouched).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
import os
from pathlib import Path
import subprocess
from typing import Sequence


DEFAULT_BUILD_DIR = Path("/tmp/minsky-omega-build/w3-proof-witnesses")
DEFAULT_SO_PATH = DEFAULT_BUILD_DIR / "libllb_evidence.so"
THIS_DIR = Path(__file__).resolve().parent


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


class PartitionMismatchError(ValueError):
    """Raised when merging or ingesting across distinct (problem_cid, world_cid) partitions."""


class UnverifiedEscalationError(PermissionError):
    """Raised when Python tries to mint VERIFIED_SUPPORT without a C11-checked 232 B witness."""


class EvidenceCapacityError(RuntimeError):
    """Raised when C11 LlbEvidenceStore hits bounded capacity (256 atoms / 64 claims / 64 nogoods)."""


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
        ("modulus", ctypes.c_int64),
        ("seed_a", ctypes.c_int64),
        ("mul_b", ctypes.c_int64),
        ("mul_c", ctypes.c_int64),
        ("target_sum", ctypes.c_int64),
        ("target_sum_sq", ctypes.c_int64),
        ("target_prod", ctypes.c_int64),
        ("n_steps", ctypes.c_uint32),
    ]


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


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def ensure_c11_shared_lib(so_path: Path | str = DEFAULT_SO_PATH) -> Path:
    target = Path(so_path)
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    src = THIS_DIR / "llb_evidence_exports.c"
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
        f"-I{THIS_DIR}",
        str(src),
        "-o",
        str(target),
    ]
    subprocess.run(cmd, check=True)
    return target


def load_c11_evidence_lib(so_path: Path | str = DEFAULT_SO_PATH) -> ctypes.CDLL:
    resolved = ensure_c11_shared_lib(so_path).resolve()
    cached = _LIB_CACHE.get(resolved)
    if cached is not None:
        return cached

    lib = ctypes.CDLL(str(resolved))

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
    lib.llb_c11_ev_compute_cid.restype = None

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
        ctypes.POINTER(C11RecurrenceGoalSpec),
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.llb_c11_verify_and_ingest_recurrence_232b.restype = ctypes.c_int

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
        so_path: Path | str = DEFAULT_SO_PATH,
    ) -> None:
        self._so_path = Path(so_path)
        self._lib = load_c11_evidence_lib(self._so_path)
        self._store_size = int(self._lib.llb_c11_sizeof_evidence_store())
        self._buf = (ctypes.c_uint8 * self._store_size)()
        self._ptr = ctypes.cast(self._buf, ctypes.c_void_p)
        self._lib.llb_c11_ev_init(self._ptr)

        if isinstance(problem_id, bytes) and len(problem_id) == 32:
            self.problem_cid = problem_id
        else:
            self.problem_cid = c11_cid_from_domain("oecp2.problem.v1", problem_id, self._so_path)

        if world_cid is None:
            self.world_cid = c11_cid_from_domain("oecp2.world_snapshot.v1", b"default_world", self._so_path)
        else:
            if len(world_cid) != 32:
                raise ValueError("world_cid must be exact 32-byte SHA-256 CID")
            self.world_cid = bytes(world_cid)

        self.world_epoch = int(world_epoch)
        self._branch_to_witness: dict[str, int] = {}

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
        self._lib.llb_c11_ev_compute_cid(self._ptr, out)
        return out.raw

    def store_cid_hex(self) -> str:
        return self.store_cid().hex()

    def register_branch_witness(self, branch_id: str) -> int:
        """Bijective witness allocator (`0 <= witness_id < 64`), zero bit-aliasing."""
        existing = self._branch_to_witness.get(branch_id)
        if existing is not None:
            return existing
        wid = len(self._branch_to_witness)
        if wid >= self.MAX_WITNESSES:
            raise EvidenceCapacityError(
                f"Witness registry full ({self.MAX_WITNESSES}); refusing modulo aliasing for {branch_id!r}"
            )
        self._branch_to_witness[branch_id] = wid
        return wid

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

        `VERIFIED_SUPPORT` is strictly blocked here — callers MUST supply a checked 232 B
        proof witness envelope via `verify_and_ingest_recurrence_witness(...)` so `print(x)`
        self-assertions can never escalate to `VERIFIED_SUPPORT` (Astra Round 2 §10.2).
        """
        if int(kind) == int(C11EvidenceKind.VERIFIED_SUPPORT):
            raise UnverifiedEscalationError(
                "Direct VERIFIED_SUPPORT ingestion is forbidden; pass a 232 B OECP-2 proof witness "
                "through C11 Check(g, world_cid, checker_cid, witness) == 1."
            )
        if claim_id < 0 or witness_id < 0:
            raise ValueError("claim_id and witness_id must be non-negative")
        wid_world = self.world_epoch if world_id is None else int(world_id)
        if wid_world != self.world_epoch:
            raise PartitionMismatchError(
                f"Event world_id={wid_world} mismatches store world_epoch={self.world_epoch}"
            )
        rc = self._lib.llb_c11_ev_ingest_fields(
            self._ptr,
            ctypes.c_uint64(claim_id),
            ctypes.c_uint64(witness_id),
            ctypes.c_uint64(premise_mask),
            ctypes.c_uint64(wid_world),
            ctypes.c_uint32(int(kind)),
            ctypes.c_uint32(int(weight_q16)),
        )
        self._check_status(rc)

    def ingest_branch_event(
        self,
        claim_id: int,
        branch_id: str,
        kind: C11EvidenceKind | int,
        premise_mask: int = 0,
        confidence: float = 1.0,
    ) -> int:
        wid = self.register_branch_witness(branch_id)
        w_q16 = max(1, int(round(float(confidence) * 65536.0)))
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
        """Verifies a 232 B OECP-2 witness in C11 (`Check == 1`) and ingests `VERIFIED_SUPPORT`."""
        raw = bytes(wire_envelope_232b)
        rc = self._lib.llb_c11_verify_and_ingest_recurrence_232b(
            self._ptr,
            ctypes.byref(spec),
            self.world_cid,
            ctypes.c_uint64(self.world_epoch),
            raw,
            len(raw),
        )
        if rc == int(LlbPdagStatus.OK):
            return
        if rc == int(LlbPdagStatus.ERR_CAPACITY):
            raise EvidenceCapacityError("C11 LlbEvidenceStore capacity exceeded during witness ingest")
        raise ValueError(f"232 B proof witness rejected fail-closed by C11 verifier (rc={rc})")

    def record_nogood(self, premise_mask: int) -> None:
        if premise_mask <= 0:
            raise ValueError("DDB nogood premise_mask must be non-zero")
        rc = self._lib.llb_c11_ev_record_nogood(self._ptr, ctypes.c_uint64(premise_mask))
        self._check_status(rc)

    def is_premise_valid(self, premise_mask: int) -> bool:
        return bool(self._lib.llb_c11_ev_premises_valid(self._ptr, ctypes.c_uint64(premise_mask)))

    def _assert_same_partition(self, other: C11AuthoritativeEvidenceStore) -> None:
        if (
            self.problem_cid != other.problem_cid
            or self.world_cid != other.world_cid
            or self.world_epoch != other.world_epoch
        ):
            raise PartitionMismatchError(
                "Refusing CvRDT merge across distinct (problem_cid, world_cid, world_epoch) partitions"
            )

    def merge_in_place(self, other: C11AuthoritativeEvidenceStore) -> None:
        self._assert_same_partition(other)
        rc = self._lib.llb_c11_ev_merge(self._ptr, other._ptr)
        self._check_status(rc)

    @classmethod
    def merge_batch(
        cls,
        stores: Sequence[C11AuthoritativeEvidenceStore],
    ) -> C11AuthoritativeEvidenceStore:
        if not stores:
            raise ValueError("merge_batch requires at least one store")
        first = stores[0]
        for s in stores[1:]:
            first._assert_same_partition(s)

        out = cls(
            problem_id=first.problem_cid,
            world_cid=first.world_cid,
            world_epoch=first.world_epoch,
            so_path=first._so_path,
        )
        arr = (ctypes.c_void_p * len(stores))(*(s._ptr for s in stores))
        rc = out._lib.llb_c11_ev_merge_batch(out._ptr, arr, ctypes.c_uint32(len(stores)))
        out._check_status(rc)
        return out

    def claim_state(self, claim_id: int) -> C11BelnapState:
        st = self._lib.llb_c11_ev_claim_state(self._ptr, ctypes.c_uint64(claim_id))
        return C11BelnapState(st)

    def get_claim_cell(self, claim_id: int) -> ClaimCellView | None:
        cell = _C11ClaimCellStruct()
        found = self._lib.llb_c11_ev_get_claim_cell(
            self._ptr, ctypes.c_uint64(claim_id), ctypes.byref(cell)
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
        inc_val = int(incumbent_claim_id) if incumbent_claim_id is not None else 0
        ok = self._lib.llb_c11_ev_select_winner(
            self._ptr,
            ctypes.c_uint64(inc_val),
            ctypes.c_int(has_inc),
            ctypes.byref(out_cid),
        )
        if ok == 1:
            return True, int(out_cid.value)
        return False, None
