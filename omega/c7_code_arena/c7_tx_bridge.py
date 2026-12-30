"""C11 LlbOmegaTx + LlbWorldStm + 232 B OECP-2 witness ctypes bridge for C7-CODE.

Compiles `c7_tx_exports.c` directly against the unified Minsky-Omega v2 engine headers
(`/home/omen/worktrees/eureka-minsky-omega/host/llb_minsky_omega.h`) into `/tmp`,
leaving C6-ARENA's pinned shared library completely untouched.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
from typing import Dict, Mapping, Sequence, Tuple


THIS_DIR = Path(__file__).resolve().parent
def _default_host_dir() -> Path:
    env = os.environ.get("LLB_UNIFIED_HOST_DIR")
    if env:
        return Path(env)
    # Prefer V2.2 deadline-aware headers when present (unified first, then v22 worktree)
    unified = Path("/home/omen/worktrees/eureka-minsky-omega/host")
    v22 = Path("/home/omen/worktrees/eureka-minsky-omega-v22/host")
    u_tx = unified / "llb_omega_tx.h"
    if u_tx.is_file() and "llb_omega_tx_publish_with_deadline" in u_tx.read_text(encoding="utf-8", errors="ignore"):
        return unified
    v22_tx = v22 / "llb_omega_tx.h"
    if v22_tx.is_file() and "llb_omega_tx_publish_with_deadline" in v22_tx.read_text(encoding="utf-8", errors="ignore"):
        return v22
    return unified


UNIFIED_HOST_DIR = _default_host_dir()
BUILD_DIR = Path(os.environ.get("LLB_C7_BUILD_DIR", "/var/tmp/minsky-omega-build/c7-code-arena"))
_LIB_CACHE: Dict[Path, ctypes.CDLL] = {}


class C7EvidenceCapacityError(RuntimeError):
    """Raised when C11 LlbEvidenceStore hits bounded 256-atom capacity."""


class C7TxDeadlineExpired(RuntimeError):
    """Raised when C11 LlbOmegaTx rejects publication before link() due to monotonic deadline."""


def _sources_digest() -> str:
    h = hashlib.sha256()
    src = THIS_DIR / "c7_tx_exports.c"
    h.update(b"c7_tx_exports.c")
    h.update(src.read_bytes())
    if not (UNIFIED_HOST_DIR / "llb_minsky_omega.h").is_file():
        raise FileNotFoundError(f"Unified engine header not found in {UNIFIED_HOST_DIR}")
    for p in sorted(UNIFIED_HOST_DIR.glob("llb_*.h")):
        h.update(p.name.encode("ascii"))
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def ensure_c7_shared_lib() -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    target = BUILD_DIR / f"libllb_c7_tx_{_sources_digest()}.so"
    if target.is_file():
        return target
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
        f"-I{UNIFIED_HOST_DIR}",
        str(THIS_DIR / "c7_tx_exports.c"),
        "-lpthread",
        "-lm",
        "-o",
        str(target),
    ]
    subprocess.run(cmd, check=True)
    return target


def c7_shared_lib_sha256() -> str:
    return hashlib.sha256(ensure_c7_shared_lib().read_bytes()).hexdigest()


def load_c7_tx_lib() -> ctypes.CDLL:
    so = ensure_c7_shared_lib().resolve()
    cached = _LIB_CACHE.get(so)
    if cached is not None:
        return cached
    lib = ctypes.CDLL(str(so))

    lib.llb_c7_sizeof_evidence_store.argtypes = []
    lib.llb_c7_sizeof_evidence_store.restype = ctypes.c_size_t
    lib.llb_c7_ev_init.argtypes = [ctypes.c_void_p]
    lib.llb_c7_ev_init.restype = None
    lib.llb_c7_ev_n_atoms.argtypes = [ctypes.c_void_p]
    lib.llb_c7_ev_n_atoms.restype = ctypes.c_uint32
    lib.llb_c7_ev_n_claims.argtypes = [ctypes.c_void_p]
    lib.llb_c7_ev_n_claims.restype = ctypes.c_uint32
    lib.llb_c7_ev_compute_cid.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.llb_c7_ev_compute_cid.restype = ctypes.c_int

    lib.llb_c7_cid_from_domain.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    lib.llb_c7_cid_from_domain.restype = None

    lib.llb_c7_ev_ingest_raw.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.llb_c7_ev_ingest_raw.restype = ctypes.c_int

    lib.llb_c7_build_and_ingest_code_witness_232b.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_char_p,
    ]
    lib.llb_c7_build_and_ingest_code_witness_232b.restype = ctypes.c_int

    lib.llb_c7_omega_coord_open.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_char_p, ctypes.c_char_p,
    ]
    lib.llb_c7_omega_coord_open.restype = ctypes.c_void_p
    lib.llb_c7_omega_coord_close.argtypes = [ctypes.c_void_p]
    lib.llb_c7_omega_coord_close.restype = None
    lib.llb_c7_omega_coord_kv_len.argtypes = [ctypes.c_void_p]
    lib.llb_c7_omega_coord_kv_len.restype = ctypes.c_uint32
    lib.llb_c7_omega_coord_branch_cap.argtypes = [ctypes.c_void_p]
    lib.llb_c7_omega_coord_branch_cap.restype = ctypes.c_uint32
    lib.llb_c7_omega_coord_history_cap.argtypes = [ctypes.c_void_p]
    lib.llb_c7_omega_coord_history_cap.restype = ctypes.c_uint32
    lib.llb_c7_omega_tx_max_tokens.argtypes = []
    lib.llb_c7_omega_tx_max_tokens.restype = ctypes.c_uint32
    lib.llb_c7_omega_tx_err_deadline.argtypes = []
    lib.llb_c7_omega_tx_err_deadline.restype = ctypes.c_int

    lib.llb_c7_omega_tx_commit_files_ex.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.llb_c7_omega_tx_commit_files_ex.restype = ctypes.c_int

    lib.llb_c7_omega_tx_commit_files.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_char_p, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.llb_c7_omega_tx_commit_files.restype = ctypes.c_int

    _LIB_CACHE[so] = lib
    return lib


def cid_from_domain(domain: str, payload: bytes | str) -> bytes:
    lib = load_c7_tx_lib()
    raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    out = ctypes.create_string_buffer(32)
    lib.llb_c7_cid_from_domain(domain.encode("utf-8"), raw, len(raw), out)
    return out.raw


class C7EvidenceStore:
    """Authoritative C11 LlbEvidenceStore + 232 B OECP-2 code-test witness builder/verifier."""

    def __init__(self, problem_id: str, world_cid: bytes, world_epoch: int) -> None:
        self._lib = load_c7_tx_lib()
        sz = int(self._lib.llb_c7_sizeof_evidence_store())
        self._buf = (ctypes.c_uint8 * sz)()
        self._ptr = ctypes.cast(self._buf, ctypes.c_void_p)
        self._lib.llb_c7_ev_init(self._ptr)
        self.problem_cid = cid_from_domain("oecp2.c7_problem.v1", problem_id)
        if len(world_cid) != 32:
            raise ValueError("world_cid must be 32 bytes")
        self.world_cid = bytes(world_cid)
        self.world_epoch = int(world_epoch)

    @property
    def n_atoms(self) -> int:
        return int(self._lib.llb_c7_ev_n_atoms(self._ptr))

    @property
    def n_claims(self) -> int:
        return int(self._lib.llb_c7_ev_n_claims(self._ptr))

    def store_cid_hex(self) -> str:
        out = ctypes.create_string_buffer(32)
        rc = self._lib.llb_c7_ev_compute_cid(self._ptr, out)
        if rc != 0:
            raise RuntimeError(f"llb_c7_ev_compute_cid failed: rc={rc}")
        return out.raw.hex()

    def ingest_exec_error(self, witness_id: int) -> None:
        rc = self._lib.llb_c7_ev_ingest_raw(
            self._ptr, 0, int(witness_id) & 63, 0, self.world_epoch, 4, 65536
        )
        if rc == -15:
            raise C7EvidenceCapacityError("C11 evidence store capacity reached")
        if rc != 0:
            raise RuntimeError(f"llb_c7_ev_ingest_raw failed: rc={rc}")

    def build_and_ingest_code_witness(
        self,
        workspace_cid_hex: str,
        *,
        request_id: int,
        witness_id: int,
        passed: int,
        total: int,
        public_ok: bool,
        is_c11: bool,
        sanitizer_error: bool,
        timeout: bool,
        compile_error: bool,
        wall_sec: float,
        returncode: int,
    ) -> bytes:
        ws_bytes = bytes.fromhex(workspace_cid_hex)
        if len(ws_bytes) != 32:
            raise ValueError("workspace_cid_hex must be 64 hex chars (32 bytes)")
        flags = (
            (1 if public_ok else 0)
            | (2 if is_c11 else 0)
            | (4 if sanitizer_error else 0)
            | (8 if timeout else 0)
            | (16 if compile_error else 0)
        )
        wall_us = max(0, min(0xFFFFFFFF, int(round(wall_sec * 1e6))))
        out = ctypes.create_string_buffer(232)
        rc = self._lib.llb_c7_build_and_ingest_code_witness_232b(
            self._ptr,
            self.problem_cid,
            self.world_cid,
            ws_bytes,
            ctypes.c_uint64(request_id),
            ctypes.c_uint64(self.world_epoch),
            ctypes.c_uint64(witness_id & 63),
            ctypes.c_uint64(0),
            ctypes.c_uint16(passed),
            ctypes.c_uint16(total),
            ctypes.c_uint32(flags),
            ctypes.c_uint32(wall_us),
            ctypes.c_int32(int(returncode)),
            out,
        )
        if rc == -2:
            raise C7EvidenceCapacityError("C11 evidence store capacity reached")
        if rc != 0:
            raise RuntimeError(f"llb_c7_build_and_ingest_code_witness_232b failed: rc={rc}")
        return out.raw


class C7OmegaTxCoordinator:
    """Real multi-file C11 LlbOmegaCoordinator + LlbWorldStm 2PC wrapper."""

    def __init__(
        self,
        base_dir: Path | str,
        meta_dir: Path | str,
        *,
        initial_pos: int = 0,
        initial_next_token: int = 0,
    ) -> None:
        self._lib = load_c7_tx_lib()
        Path(base_dir).mkdir(parents=True, exist_ok=True)
        Path(meta_dir).mkdir(parents=True, exist_ok=True)
        ep = ctypes.c_uint64(0)
        wcid = ctypes.create_string_buffer(32)
        ccid = ctypes.create_string_buffer(32)
        ptr = self._lib.llb_c7_omega_coord_open(
            str(base_dir).encode("utf-8"),
            str(meta_dir).encode("utf-8"),
            ctypes.c_uint32(initial_pos),
            ctypes.c_int32(initial_next_token),
            ctypes.byref(ep),
            wcid,
            ccid,
        )
        if not ptr:
            raise RuntimeError(f"llb_c7_omega_coord_open failed for {base_dir}")
        self._ptr = ptr
        self.world_epoch = int(ep.value)
        self.world_cid = wcid.raw
        self.commit_cid = ccid.raw
        self.branch_token_cap = int(self._lib.llb_c7_omega_coord_branch_cap(self._ptr))
        self.history_token_cap = int(self._lib.llb_c7_omega_coord_history_cap(self._ptr))
        self.max_tokens = self.branch_token_cap

    @property
    def kv_len(self) -> int:
        if not self._ptr:
            return 0
        return int(self._lib.llb_c7_omega_coord_kv_len(self._ptr))

    def commit_files_with_deadline(
        self,
        *,
        problem_cid: bytes,
        worker: int,
        lane: int,
        tok_ids: Sequence[int],
        terminal_next_token: int,
        rng_counter: int,
        files: Mapping[str, str],
        manifest_json: str,
        wire232: bytes,
        expected_request_id: int,
        deadline_mono_ns: int = 0,
    ) -> Tuple[int, bytes, bytes, int, int, int, bool]:
        if not self._ptr:
            raise RuntimeError("C7OmegaTxCoordinator is closed")
        n_toks = len(tok_ids)
        if n_toks <= 0:
            raise ValueError("tok_ids must be non-empty")
        arr_t = (ctypes.c_int32 * n_toks)(*[int(x) for x in tok_ids])

        items = [(k, v.encode("utf-8")) for k, v in sorted(files.items())]
        items.append(("manifest.json", manifest_json.encode("utf-8")))
        n_files = len(items)
        path_bufs = [p.encode("utf-8") for p, _ in items]
        data_bufs = [d for _, d in items]
        arr_paths = (ctypes.c_char_p * n_files)(*path_bufs)
        arr_datas = (ctypes.c_char_p * n_files)(*data_bufs)
        arr_lens = (ctypes.c_size_t * n_files)(*[len(d) for d in data_bufs])

        out_ep = ctypes.c_uint64(0)
        out_w = ctypes.create_string_buffer(32)
        out_c = ctypes.create_string_buffer(32)
        out_db = ctypes.c_uint64(0)
        out_pub_ns = ctypes.c_uint64(0)
        out_fsync_ns = ctypes.c_uint64(0)
        out_late = ctypes.c_uint32(0)
        rc = self._lib.llb_c7_omega_tx_commit_files_ex(
            self._ptr,
            problem_cid,
            ctypes.c_uint32(worker),
            ctypes.c_uint32(lane),
            ctypes.c_uint64(0),
            arr_t,
            ctypes.c_uint32(n_toks),
            ctypes.c_int32(terminal_next_token),
            ctypes.c_uint64(rng_counter),
            ctypes.c_uint32(n_files),
            arr_paths,
            arr_datas,
            arr_lens,
            bytes(wire232),
            ctypes.c_uint64(expected_request_id),
            ctypes.c_uint64(max(0, int(deadline_mono_ns))),
            ctypes.byref(out_ep),
            out_w,
            out_c,
            ctypes.byref(out_db),
            ctypes.byref(out_pub_ns),
            ctypes.byref(out_fsync_ns),
            ctypes.byref(out_late),
        )
        if rc == int(self._lib.llb_c7_omega_tx_err_deadline()):
            raise C7TxDeadlineExpired("LlbOmegaTx rejected publication before link() due to monotonic deadline")
        if rc != 0:
            raise RuntimeError(f"llb_c7_omega_tx_commit_files_ex failed fail-closed (rc={rc})")
        self.world_epoch = int(out_ep.value)
        self.world_cid = out_w.raw
        self.commit_cid = out_c.raw
        return (
            self.world_epoch, self.world_cid, self.commit_cid, int(out_db.value),
            int(out_pub_ns.value), int(out_fsync_ns.value), bool(out_late.value),
        )

    def commit_files(
        self,
        *,
        problem_cid: bytes,
        worker: int,
        lane: int,
        tok_ids: Sequence[int],
        terminal_next_token: int,
        rng_counter: int,
        files: Mapping[str, str],
        manifest_json: str,
        wire232: bytes,
        expected_request_id: int,
    ) -> Tuple[int, bytes, bytes, int]:
        ep, wcid, ccid, dbytes, _, _, _ = self.commit_files_with_deadline(
            problem_cid=problem_cid, worker=worker, lane=lane, tok_ids=tok_ids,
            terminal_next_token=terminal_next_token, rng_counter=rng_counter,
            files=files, manifest_json=manifest_json, wire232=wire232,
            expected_request_id=expected_request_id, deadline_mono_ns=0,
        )
        return ep, wcid, ccid, dbytes

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.llb_c7_omega_coord_close(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()
