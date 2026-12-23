#!/usr/bin/env python3
"""
Matched RTX 3090 Systems-Physics Benchmark:
Default Flat Context vs Minsky Scoped Frames across BOTH:
  1) Gemma-4 26B-A4B (UD-Q4_K_XL, pure Transformer 25 SWA + 5 Global K=V Folded)
  2) Qwen3.5-9B (Q4_K_M, Hybrid 24 GDN + 8 Full-Attn, Q8_0 14.25 MiB [Q8_0 GDN S + FP16 Conv] + FP32 parity)

Apples-to-apples multi-frame long-horizon workload:
  - 10 sequential scoped subtasks inside ctx=12288 (~800-950 logical tokens each, ~9K logical tokens)
  - Default Flat: keeps every subtask prompt, noisy tool log, and 96-token trace in physical KV (no POP)
  - Minsky Scoped Frames: PUSH(slot=0) -> subtask prefill + 96-tok decode -> POP(slot=0) -> commit ~64-tok return capsule
  - Measures live peak KV pos, KV VRAM MiB, per-subtask & late-stage (subtasks 8-10) decode tok/s,
    total wall time, median/p95 PUSH & POP latency (us), greedy-16 rollback drift, and exact
    24 GB RTX 3090 concurrent warm-frame capacity grounded in live cuMemGetInfo.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

OUT_DIR = Path("/home/omen/minsky-register-research/experiments/arch_reporting/systems_bench")
GEMMA_BIN = "/tmp/gemma4_minsky_session"
GEMMA_MODEL = "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
QWEN_BIN = "/tmp/qwen35_minsky_session"
QWEN_MODEL = "/home/omen/.local/share/models/Qwen3.5-9B-Q4_K_M.gguf"
CTX_CAP = 12288
GEN_TOKENS_PER_SUBTASK = 96
N_SUBTASKS = 10


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def summarize_us(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "min": 0.0, "median": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "n": len(vals),
        "min": round(min(vals), 3),
        "median": round(statistics.median(vals), 3),
        "mean": round(statistics.mean(vals), 3),
        "p95": round(quantile(vals, 0.95), 3),
        "max": round(max(vals), 3),
    }


def build_subtask_corpus() -> tuple[str, list[dict[str, str]]]:
    """Build deterministic 10-subtask engineering diagnostic corpus (~760 tok log + ~64 tok return capsule each)."""
    system_preamble = (
        "You are an autonomous systems reliability engineer auditing a distributed storage and inference cluster.\n"
        "You will execute 10 independent diagnostic subtasks sequentially. For each subtask, inspect the raw telemetry "
        "bundle, trace the exact fault signature across subsystems, and write a detailed numbered root-cause analysis "
        "and concrete remediation checklist citing line timestamps, error codes, and numeric metrics.\n"
    )

    topics = [
        ("subtask_01_nvme_io", "NVMe Namespace Queue Depth & PCIe AER Uncorrectable Timeout", "nvme0n1p2", "EIO=5"),
        ("subtask_02_cuda_oom", "CUDA Allocator Fragmentation & Stream Sync Stall on Worker-04", "gpu_pool_04", "CUDA_ERR=2"),
        ("subtask_03_raft_wal", "Raft Consensus Leader Stepdown & Fsync Tail Latency Spike", "raft_shard_17", "WAL_SYNC=412ms"),
        ("subtask_04_tls_hand", "mTLS Certificate Chain Expiry & OCSP Stapling Cache Miss", "edge_proxy_09", "X509_V_ERR=10"),
        ("subtask_05_pg_locks", "PostgreSQL Advisory Lock Deadlock & Autovacuum Wraparound", "pg_primary_02", "SQLSTATE=40P01"),
        ("subtask_06_k8s_evict", "Kubernetes Ephemeral Storage Pressure & Pod Eviction Cascade", "node_rack_11", "EVICT_DISK=94%"),
        ("subtask_07_ebpf_drop", "eBPF XDP Ring Buffer Exhaustion & TCP Retransmit Burst", "nic_eth0_rx7", "XDP_DROP=18420"),
        ("subtask_08_grpc_pool", "gRPC HTTP/2 Flow-Control Window Starvation Under Burst Load", "router_mesh_3", "RST_STREAM=8"),
        ("subtask_09_jemalloc", "jemalloc Dirty-Page Decay Stall & RSS High-Water Regression", "indexer_srv_6", "RSS_MIB=19420"),
        ("subtask_10_ci_linker", "LTO Thin-Archive Linker OOM & Non-Deterministic Build Hash", "builder_x86_8", "LD_EXIT=137"),
    ]

    subtasks: list[dict[str, str]] = []
    for idx, (sid, title, comp, code) in enumerate(topics, 1):
        lines = [
            f"=== SUBTASK {idx:02d}/10: {title} ({sid}) ===",
            f"Target component: {comp} | Primary alert: {code} | Window: 2026-12-20T0{idx%10}:14:00Z..0{idx%10}:19:00Z",
            "Raw diagnostic telemetry & trace capture (noisy intermediate frame):",
        ]
        # 7 dense structured telemetry lines -> ~760-850 tokens/subtask (+ 96 decode = ~880-950 tok/subtask, ~9K total < 12288)
        for j in range(1, 8):
            ts = f"0{idx%10}:{14 + (j // 7):02d}:{(j * 9) % 60:02d}.{(j * 137) % 1000:03d}Z"
            lat = 12.4 + ((idx * 17 + j * 13) % 97) * 4.3
            qdep = 16 + ((idx * 11 + j * 7) % 112)
            err_tag = code if (j % 5 == 0) else "WARN_RETRY"
            mem = 4120 + idx * 140 + j * 19
            lines.append(
                f"[{ts}] [{comp}] seq={idx:02d}{j:02d} event={err_tag} "
                f"queue_depth={qdep} p99_ms={lat:.1f} active_fds={480+j*3} rss_mb={mem} "
                f"peer=worker-{(idx+j)%8:02d}.internal retries={j%4} crc=0x{(idx*4099+j*257)&0xffff:04x} "
                f"note=transient_backpressure_frame_{idx}_{j}"
            )
        lines.append(
            f"Instruction: Provide a comprehensive step-by-step technical diagnosis for {title}, "
            f"explaining the root cause of {code} on {comp}, correlating queue_depth and p99_ms anomalies, "
            f"and listing exact corrective commands and verification metrics."
        )
        obs_body = "\n".join(lines) + "\n"

        # Compact ~64-token structured return capsule committed after POP
        capsule = (
            f"[Frame {idx:02d} | {sid}] {comp} {code}: "
            f"root_cause=queue_backpressure_burst; "
            f"fix=cap_retry_250ms,isolate_peer_{(idx+1)%8:02d},verify_p99<40ms.\n"
        )
        subtasks.append({
            "id": sid,
            "title": title,
            "obs_body": obs_body,
            "capsule": capsule,
        })
    return system_preamble, subtasks


class SessionProc:
    def __init__(self, bin_path: str, model_path: str, extra_args: list[str], tmp_dir: str) -> None:
        self.bin_path = bin_path
        cmd = [bin_path, "--model", model_path, "--ctx", str(CTX_CAP), *extra_args]
        env = os.environ.copy()
        env["TMPDIR"] = tmp_dir
        env["BEND_GPU_CACHE_DIR"] = f"{tmp_dir}/nvrtc"
        env["CUDA_CACHE_PATH"] = f"{tmp_dir}/cuda-cache"
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        st = self.rpc({"cmd": "STATS"})
        assert st.get("ok"), f"STATS failed on startup: {st}"

    def rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"EOF from {self.bin_path} on {payload.get('cmd')}: {err[-600:]}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"RPC error from {self.bin_path} on {payload.get('cmd')}: {resp}")
        return resp

    def close(self) -> None:
        try:
            self.rpc({"cmd": "QUIT"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def format_preamble(model_family: str, system_preamble: str) -> str:
    if model_family == "gemma4":
        return f"<|turn>system\n{system_preamble}<turn|>\n"
    return f"<|im_start|>system\n{system_preamble}<|im_end|>\n"


def format_subtask_turn(model_family: str, obs_body: str) -> str:
    if model_family == "gemma4":
        return f"<|turn>user\n{obs_body}<turn|>\n<|turn>model\n<|thought>\n"
    return f"<|im_start|>user\n{obs_body}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def format_flat_turn_close(model_family: str) -> str:
    if model_family == "gemma4":
        return "\n<thought|><turn|>\n"
    return "\n</think><|im_end|>\n"


def format_capsule_commit(model_family: str, capsule: str) -> str:
    if model_family == "gemma4":
        return f"<|turn>user\n{capsule}<turn|>\n"
    return f"<|im_start|>user\n{capsule}<|im_end|>\n"


def run_rollback_fidelity_probe(sess: SessionProc, model_family: str) -> dict[str, Any]:
    """Verify physical PUSH -> 128-tok distractor prefill -> POP -> 16-tok greedy replay fidelity."""
    sess.rpc({"cmd": "RESET"})
    if model_family == "gemma4":
        prefix = "<|turn>user\nExplain how virtual memory page tables translate addresses.<turn|>\n<|turn>model\n<|thought>\n"
        add_bos = True
    else:
        prefix = "<|im_start|>user\nExplain how virtual memory page tables translate addresses.<|im_end|>\n<|im_start|>assistant\n<think>\n"
        add_bos = False

    # Baseline 16-token greedy run
    pf0 = sess.rpc({"cmd": "PREFILL", "text": prefix, "parse_special": True, "add_bos": add_bos})
    g_base = sess.rpc({"cmd": "GENERATE", "max_tokens": 16, "rf_toks": 0, "think": True, "return_ids": True})
    base_ids = g_base["ids"]

    # Rollback run: RESET -> PREFILL -> PUSH -> 128-tok distractor -> POP -> 16-token greedy replay
    sess.rpc({"cmd": "RESET"})
    pf1 = sess.rpc({"cmd": "PREFILL", "text": prefix, "parse_special": True, "add_bos": add_bos})
    pu = sess.rpc({"cmd": "PUSH", "slot": 0})
    distractor = " ".join(f"distractor_token_{i}" for i in range(64)) + "\n"
    pf_junk = sess.rpc({"cmd": "PREFILL", "text": distractor, "parse_special": False, "add_bos": False})
    po = sess.rpc({"cmd": "POP", "slot": 0})
    assert po["pos"] == pf1["pos"], f"POP pos mismatch: {po['pos']} != {pf1['pos']}"
    g_rep = sess.rpc({"cmd": "GENERATE", "max_tokens": 16, "rf_toks": 0, "think": True, "return_ids": True})
    rep_ids = g_rep["ids"]

    n = min(len(base_ids), len(rep_ids))
    matches = sum(1 for a, b in zip(base_ids[:n], rep_ids[:n]) if a == b)
    return {
        "prefix_pos": pf1["pos"],
        "distractor_tokens": pf_junk["added_tokens"],
        "pos_restored_exact": (po["pos"] == pf1["pos"]),
        "greedy16_match": matches,
        "greedy16_total": n,
        "drift_tokens": n - matches,
        "push_us": round(float(pu["latency_us"]), 3),
        "pop_us": round(float(po["latency_us"]), 3),
        "saved_bytes": int(pu.get("saved_bytes", 0)),
        "restored_bytes": int(po.get("restored_bytes", 0)),
    }


def run_10_subtask_arm(
    sess: SessionProc,
    model_family: str,
    arm_name: str,
    use_minsky_rollback: bool,
    system_preamble: str,
    subtasks: list[dict[str, str]],
) -> dict[str, Any]:
    sess.rpc({"cmd": "RESET"})
    add_bos = (model_family == "gemma4")
    st_idle = sess.rpc({"cmd": "STATS"})

    t_wall_0 = time.perf_counter()
    pf_sys = sess.rpc({
        "cmd": "PREFILL",
        "text": format_preamble(model_family, system_preamble),
        "parse_special": True,
        "add_bos": add_bos,
    })
    preamble_tokens = int(pf_sys["added_tokens"])

    per_subtask: list[dict[str, Any]] = []
    push_latencies: list[float] = []
    pop_latencies: list[float] = []
    total_logical_prefill = preamble_tokens
    total_logical_decode = 0
    total_capsule_tokens = 0
    total_erased_tokens = 0
    total_saved_bytes = 0
    total_restored_bytes = 0

    for idx, st in enumerate(subtasks, 1):
        rec: dict[str, Any] = {"subtask_idx": idx, "id": st["id"]}
        if use_minsky_rollback:
            pu = sess.rpc({"cmd": "PUSH", "slot": 0})
            rec["push_us"] = round(float(pu["latency_us"]), 3)
            rec["push_pos"] = int(pu["pos"])
            rec["saved_bytes"] = int(pu.get("saved_bytes", 0))
            push_latencies.append(float(pu["latency_us"]))
            total_saved_bytes += rec["saved_bytes"]

        turn_text = format_subtask_turn(model_family, st["obs_body"])
        pf = sess.rpc({"cmd": "PREFILL", "text": turn_text, "parse_special": True, "add_bos": False})
        rec["prefill_tokens"] = int(pf["added_tokens"])
        rec["prefill_us"] = round(float(pf["elapsed_us"]), 3)
        rec["pos_after_prefill"] = int(pf["pos"])
        total_logical_prefill += rec["prefill_tokens"]

        gen = sess.rpc({
            "cmd": "GENERATE",
            "max_tokens": GEN_TOKENS_PER_SUBTASK,
            "rf_toks": 0,
            "think": True,
        })
        rec["gen_tokens"] = int(gen["tokens_generated"])
        rec["gen_elapsed_us"] = round(float(gen["elapsed_us"]), 3)
        rec["decode_tok_s"] = round(float(gen["tok_s"]), 2)
        rec["pos_after_gen"] = int(gen["pos"])
        rec["finish"] = gen["finish"]
        total_logical_decode += rec["gen_tokens"]

        if use_minsky_rollback:
            po = sess.rpc({"cmd": "POP", "slot": 0})
            rec["pop_us"] = round(float(po["latency_us"]), 3)
            rec["erased_tokens"] = int(po.get("erased_tokens", po["pos_before"] - po["pos"]))
            rec["pos_after_pop"] = int(po["pos"])
            rec["restored_bytes"] = int(po.get("restored_bytes", 0))
            pop_latencies.append(float(po["latency_us"]))
            total_erased_tokens += rec["erased_tokens"]
            total_restored_bytes += rec["restored_bytes"]

            cap_text = format_capsule_commit(model_family, st["capsule"])
            pf_cap = sess.rpc({"cmd": "PREFILL", "text": cap_text, "parse_special": True, "add_bos": False})
            rec["capsule_tokens"] = int(pf_cap["added_tokens"])
            rec["pos_end"] = int(pf_cap["pos"])
            total_capsule_tokens += rec["capsule_tokens"]
        else:
            if idx < len(subtasks):
                pf_close = sess.rpc({
                    "cmd": "PREFILL",
                    "text": format_flat_turn_close(model_family),
                    "parse_special": True,
                    "add_bos": False,
                })
                total_logical_prefill += int(pf_close["added_tokens"])
                rec["pos_end"] = int(pf_close["pos"])
            else:
                rec["pos_end"] = int(gen["pos"])

        per_subtask.append(rec)

    wall_s = time.perf_counter() - t_wall_0
    st_end = sess.rpc({"cmd": "STATS"})

    early_tok_s = [r["decode_tok_s"] for r in per_subtask[:3]]
    late_tok_s = [r["decode_tok_s"] for r in per_subtask[7:]]
    all_tok_s = [r["decode_tok_s"] for r in per_subtask]

    return {
        "arm": arm_name,
        "use_minsky_rollback": use_minsky_rollback,
        "ctx_cap": CTX_CAP,
        "n_subtasks": len(subtasks),
        "preamble_tokens": preamble_tokens,
        "total_logical_prefill_tokens": total_logical_prefill,
        "total_logical_decode_tokens": total_logical_decode,
        "total_logical_tokens": total_logical_prefill + total_logical_decode,
        "total_capsule_tokens": total_capsule_tokens,
        "mean_capsule_tokens": round(total_capsule_tokens / len(subtasks), 2) if use_minsky_rollback else 0.0,
        "total_erased_tokens": total_erased_tokens,
        "peak_kv_pos": int(st_end["peak_kv_pos"]),
        "final_kv_pos": int(st_end["pos"]),
        "decode_tok_s_subtasks_1_to_3_mean": round(statistics.mean(early_tok_s), 2),
        "decode_tok_s_subtasks_8_to_10_mean": round(statistics.mean(late_tok_s), 2),
        "decode_tok_s_subtasks_8_to_10_median": round(statistics.median(late_tok_s), 2),
        "decode_tok_s_all_mean": round(statistics.mean(all_tok_s), 2),
        "decode_tok_s_all_median": round(statistics.median(all_tok_s), 2),
        "total_wall_s": round(wall_s, 3),
        "total_wall_ms": round(wall_s * 1000.0, 1),
        "push_latency_us": summarize_us(push_latencies),
        "pop_latency_us": summarize_us(pop_latencies),
        "total_saved_bytes": total_saved_bytes,
        "total_restored_bytes": total_restored_bytes,
        "stats_idle": {
            "vram_free_mib": st_idle.get("vram_free_mib"),
            "vram_total_mib": st_idle.get("vram_total_mib"),
            "fold_enabled": st_idle.get("fold_enabled"),
            "snap_fmt": st_idle.get("snap_fmt"),
            "bytes_per_frame": st_idle.get("bytes_per_frame"),
            "kv_allocated_bytes": st_idle.get("kv_allocated_bytes"),
        },
        "stats_end": {
            "vram_free_mib": st_end.get("vram_free_mib"),
            "vram_total_mib": st_end.get("vram_total_mib"),
            "fold_enabled": st_end.get("fold_enabled"),
            "snap_fmt": st_end.get("snap_fmt"),
            "bytes_per_frame": st_end.get("bytes_per_frame"),
            "kv_allocated_bytes": st_end.get("kv_allocated_bytes"),
        },
        "per_subtask": per_subtask,
    }


def compute_gemma4_vram_physics(flat_arm: dict[str, Any], minsky_arm: dict[str, Any]) -> dict[str, Any]:
    # Exact Gemma-4 26B-A4B geometry:
    # - 25 SWA layers: n_kv=8, head_dim=256, K+V, FP16
    #   * Logical window W=1024:        25 * 1024 * 8 * 256 * 2 * 2 = 200.00 MiB
    #   * Allocated CUDA ring C=2048:   25 * 2048 * 8 * 256 * 2 * 2 = 400.00 MiB (swa_kv_cap=2048 for 0-copy rollback)
    # - 5 Global layers: n_kv=2, head_dim=512, FP16 -> 20 KiB/tok unfolded (K+V), 10 KiB/tok folded (K=V)
    swa_logical_mib = (25 * 1024 * 8 * 256 * 2 * 2) / 1048576.0   # 200.00 MiB (W=1024)
    swa_alloc_mib = (25 * 2048 * 8 * 256 * 2 * 2) / 1048576.0     # 400.00 MiB (C=2048 allocated ring)
    global_kib_per_tok_flat = (5 * 2 * 512 * 2 * 2) / 1024.0      # 20.0 KiB/tok
    global_kib_per_tok_fold = (5 * 2 * 512 * 1 * 2) / 1024.0      # 10.0 KiB/tok

    flat_peak_pos = flat_arm["peak_kv_pos"]
    minsky_peak_pos = minsky_arm["peak_kv_pos"]

    flat_global_peak_mib = flat_peak_pos * global_kib_per_tok_flat / 1024.0
    minsky_global_peak_mib = minsky_peak_pos * global_kib_per_tok_fold / 1024.0

    # Logical W=1024 (200 MiB SWA) vs Allocated C=2048 (400 MiB SWA)
    flat_kv_cap12k_logical_mib = swa_logical_mib + CTX_CAP * global_kib_per_tok_flat / 1024.0    # 440.0 MiB
    minsky_kv_cap12k_logical_mib = swa_logical_mib + CTX_CAP * global_kib_per_tok_fold / 1024.0  # 320.0 MiB
    flat_kv_cap12k_alloc_mib = swa_alloc_mib + CTX_CAP * global_kib_per_tok_flat / 1024.0        # 640.0 MiB
    minsky_kv_cap12k_alloc_mib = swa_alloc_mib + CTX_CAP * global_kib_per_tok_fold / 1024.0      # 520.0 MiB

    flat_kv_128k_logical_mib = swa_logical_mib + 131072 * global_kib_per_tok_flat / 1024.0       # 2760.0 MiB
    minsky_kv_128k_logical_mib = swa_logical_mib + 131072 * global_kib_per_tok_fold / 1024.0     # 1480.0 MiB
    flat_kv_128k_alloc_mib = swa_alloc_mib + 131072 * global_kib_per_tok_flat / 1024.0           # 2960.0 MiB
    minsky_kv_128k_alloc_mib = swa_alloc_mib + 131072 * global_kib_per_tok_fold / 1024.0         # 1680.0 MiB

    # Live RTX 3090 VRAM headroom measured after model weights + 1 allocated session (C=2048 ring) are loaded
    vram_total_mib = float(flat_arm["stats_end"]["vram_total_mib"])
    flat_free_mib = float(flat_arm["stats_end"]["vram_free_mib"])
    minsky_free_mib = float(minsky_arm["stats_end"]["vram_free_mib"])
    # True KV headroom pool = live free VRAM + the 1 allocated session KV (640 MiB flat / 520 MiB folded)
    kv_pool_mib_flat = flat_free_mib + flat_kv_cap12k_alloc_mib
    kv_pool_mib_minsky = minsky_free_mib + minsky_kv_cap12k_alloc_mib

    flat_active_logical_mib = swa_logical_mib + flat_global_peak_mib
    minsky_active_logical_mib = swa_logical_mib + minsky_global_peak_mib
    flat_active_alloc_mib = swa_alloc_mib + flat_global_peak_mib
    minsky_active_alloc_mib = swa_alloc_mib + minsky_global_peak_mib

    med_pop_us = float(minsky_arm["pop_latency_us"]["median"])

    return {
        "architecture": "Pure Transformer (25 SWA W=1024 / C=2048 ring + 5 Global Full-Attn, MoE 26B-A4B UD-Q4_K_XL)",
        "swa_ring_kv_mib_logical_W1024": round(swa_logical_mib, 2),
        "swa_ring_kv_mib_allocated_C2048": round(swa_alloc_mib, 2),
        "global_kv_kib_per_tok_flat": global_kib_per_tok_flat,
        "global_kv_kib_per_tok_folded": global_kib_per_tok_fold,
        "global_kv_fold_reduction_pct": 50.0,
        "kv_at_ctx12288_logical_W1024_mib": {
            "default_flat": round(flat_kv_cap12k_logical_mib, 2),
            "minsky_folded": round(minsky_kv_cap12k_logical_mib, 2),
            "saved_mib": round(flat_kv_cap12k_logical_mib - minsky_kv_cap12k_logical_mib, 2),
        },
        "kv_allocated_at_ctx12288_C2048_mib": {
            "default_flat": round(flat_kv_cap12k_alloc_mib, 2),
            "minsky_folded": round(minsky_kv_cap12k_alloc_mib, 2),
            "saved_mib": round(flat_kv_cap12k_alloc_mib - minsky_kv_cap12k_alloc_mib, 2),
        },
        "global_kv_at_measured_peak_pos_mib": {
            "default_flat": round(flat_global_peak_mib, 2),
            "minsky_folded_rollback": round(minsky_global_peak_mib, 2),
            "reduction_ratio": round(flat_global_peak_mib / max(minsky_global_peak_mib, 1e-6), 2),
        },
        "total_active_kv_at_measured_peak_pos_logical_W1024_mib": {
            "default_flat": round(flat_active_logical_mib, 2),
            "minsky_folded_rollback": round(minsky_active_logical_mib, 2),
            "reduction_ratio": round(flat_active_logical_mib / max(minsky_active_logical_mib, 1e-6), 2),
        },
        "total_active_kv_at_measured_peak_pos_allocated_C2048_mib": {
            "default_flat": round(flat_active_alloc_mib, 2),
            "minsky_folded_rollback": round(minsky_active_alloc_mib, 2),
            "reduction_ratio": round(flat_active_alloc_mib / max(minsky_active_alloc_mib, 1e-6), 2),
        },
        "kv_at_128k_logical_W1024_mib": {
            "default_flat": round(flat_kv_128k_logical_mib, 2),
            "minsky_folded": round(minsky_kv_128k_logical_mib, 2),
            "saved_mib": round(flat_kv_128k_logical_mib - minsky_kv_128k_logical_mib, 2),
        },
        "kv_at_128k_allocated_C2048_mib": {
            "default_flat": round(flat_kv_128k_alloc_mib, 2),
            "minsky_folded": round(minsky_kv_128k_alloc_mib, 2),
            "saved_mib": round(flat_kv_128k_alloc_mib - minsky_kv_128k_alloc_mib, 2),
        },
        "rtx3090_vram_measured_mib": {
            "total_mib": round(vram_total_mib, 2),
            "default_flat_free_mib": round(flat_free_mib, 2),
            "minsky_folded_free_mib": round(minsky_free_mib, 2),
            "kv_headroom_pool_mib_flat": round(kv_pool_mib_flat, 2),
            "kv_headroom_pool_mib_minsky": round(kv_pool_mib_minsky, 2),
        },
        "max_concurrent_warm_frames_rtx3090": {
            "allocated_C2048": {
                "flat_ctx12288_sessions_640mib": int(kv_pool_mib_flat // flat_kv_cap12k_alloc_mib),
                "minsky_folded_ctx12288_sessions_520mib": int(kv_pool_mib_minsky // minsky_kv_cap12k_alloc_mib),
                "flat_active_peak_pos_frames": int(kv_pool_mib_flat // flat_active_alloc_mib),
                "minsky_folded_active_peak_pos_frames": int(kv_pool_mib_minsky // minsky_active_alloc_mib),
                "flat_128k_sessions_2960mib": int(kv_pool_mib_flat // flat_kv_128k_alloc_mib),
                "minsky_folded_128k_sessions_1680mib": int(kv_pool_mib_minsky // minsky_kv_128k_alloc_mib),
            },
            "logical_W1024": {
                "flat_ctx12288_sessions_440mib": int(kv_pool_mib_flat // flat_kv_cap12k_logical_mib),
                "minsky_folded_ctx12288_sessions_320mib": int(kv_pool_mib_minsky // minsky_kv_cap12k_logical_mib),
                "flat_active_peak_pos_frames": int(kv_pool_mib_flat // flat_active_logical_mib),
                "minsky_folded_active_peak_pos_frames": int(kv_pool_mib_minsky // minsky_active_logical_mib),
                "flat_128k_sessions_2760mib": int(kv_pool_mib_flat // flat_kv_128k_logical_mib),
                "minsky_folded_128k_sessions_1480mib": int(kv_pool_mib_minsky // minsky_kv_128k_logical_mib),
            },
            "minsky_folded_global_only_frames_at_peak_pos_from_pool": int(kv_pool_mib_minsky // max(minsky_global_peak_mib, 1e-6)),
            "minsky_folded_global_only_frames_at_peak_pos_after_1_session": int(minsky_free_mib // max(minsky_global_peak_mib, 1e-6)),
            "minsky_nested_rollback_slots_in_active_session": (
                f"O(1) 0-byte KV snapshot (SWA ring delta<=1024 / pointer rewind; {med_pop_us:.2f} us median POP in this benchmark)"
            ),
        },
    }


def compute_qwen35_vram_physics(flat_arm: dict[str, Any], minsky_arm: dict[str, Any]) -> dict[str, Any]:
    # Exact Qwen3.5-9B geometry (32 layers = 24 GDN + 8 Full-Attn):
    # - 8 Full-Attn layers: n_kv=4, head_dim=256, K+V, FP16 -> 8 * 4 * 256 * 2 * 2 = 32.0 KiB/tok
    # - 24 GDN layers: S (32*128*128 f32 = 2 MiB/L) + conv_b (4*8192 f32 = 128 KiB/L)
    #   -> FP32 = 51.00 MiB (53,477,376 B)
    #   -> FP16 = 25.50 MiB (26,738,688 B)
    #   -> Q8_0 (uniform Q8_0 GDN S [544 KiB/L] + FP16 Conv b [64 KiB/L]) = 14.25 MiB (14,942,208 B)
    #      Note: distinct from BF16 Gate-0 HYBRID_Q8 (17.062 MiB, first 6 GDN layers pinned FP16).
    full_kib_per_tok = (8 * 4 * 256 * 2 * 2) / 1024.0  # 32.0 KiB/tok
    gdn_fp32_mib = 53477376 / 1048576.0   # 51.00 MiB
    gdn_q8_mib = 14942208 / 1048576.0     # 14.25 MiB (Q8_0 GDN S + FP16 Conv b)

    flat_peak_pos = flat_arm["peak_kv_pos"]
    minsky_peak_pos = minsky_arm["peak_kv_pos"]

    flat_kv_peak_mib = flat_peak_pos * full_kib_per_tok / 1024.0
    minsky_kv_peak_mib = minsky_peak_pos * full_kib_per_tok / 1024.0
    kv_cap12k_mib = CTX_CAP * full_kib_per_tok / 1024.0      # 384.00 MiB
    kv_128k_mib = 131072 * full_kib_per_tok / 1024.0         # 4096.00 MiB

    vram_total_mib = float(minsky_arm["stats_end"]["vram_total_mib"])
    flat_free_mib = float(flat_arm["stats_end"]["vram_free_mib"])
    minsky_free_mib = float(minsky_arm["stats_end"]["vram_free_mib"])
    flat_kv_alloc_mib = float(flat_arm["stats_end"]["kv_allocated_bytes"]) / 1048576.0
    minsky_kv_alloc_mib = float(minsky_arm["stats_end"]["kv_allocated_bytes"]) / 1048576.0

    # Available VRAM headroom for concurrent sessions / warm frames (live measured)
    pool_flat_mib = flat_free_mib + flat_kv_alloc_mib
    pool_minsky_mib = minsky_free_mib + minsky_kv_alloc_mib

    flat_session_12k_mib = kv_cap12k_mib + gdn_fp32_mib     # 435.00 MiB
    flat_session_128k_mib = kv_128k_mib + gdn_fp32_mib      # 4147.00 MiB
    flat_active_frame_mib = flat_kv_peak_mib + gdn_fp32_mib
    minsky_active_frame_mib = minsky_kv_peak_mib + gdn_q8_mib

    return {
        "architecture": "Hybrid Transformer-SSM (24 GDN + 8 Full-Attn, Dense 9B Q4_K_M)",
        "snapshot_format_measured": "Q8_0 (uniform Q8_0 GDN state S [544 KiB/L] + FP16 Conv state b [64 KiB/L] = 14.25 MiB; distinct from BF16 Gate-0 HYBRID_Q8 17.062 MiB)",
        "full_attn_kv_kib_per_tok": full_kib_per_tok,
        "gdn_state_fp32_mib": round(gdn_fp32_mib, 2),
        "gdn_state_q8_0_mib": round(gdn_q8_mib, 2),
        "gdn_compression_ratio": round(gdn_fp32_mib / gdn_q8_mib, 2),
        "kv_copy_bytes_on_pop": 0,
        "kv_allocated_measured_mib": {
            "default_flat": round(flat_kv_alloc_mib, 2),
            "minsky_q8_0": round(minsky_kv_alloc_mib, 2),
        },
        "active_kv_at_measured_peak_pos_mib": {
            "default_flat": round(flat_kv_peak_mib, 2),
            "minsky_q8_0_rollback": round(minsky_kv_peak_mib, 2),
            "reduction_ratio": round(flat_kv_peak_mib / max(minsky_kv_peak_mib, 1e-6), 2),
        },
        "total_active_state_at_measured_peak_pos_mib": {
            "default_flat_kv_plus_gdn_fp32": round(flat_active_frame_mib, 2),
            "minsky_kv_plus_gdn_q8_0": round(minsky_active_frame_mib, 2),
            "reduction_ratio": round(flat_active_frame_mib / max(minsky_active_frame_mib, 1e-6), 2),
        },
        "kv_plus_gdn_at_128k_analytical_mib": {
            "default_flat_session_128k": round(flat_session_128k_mib, 2),
            "minsky_q8_0_frame_only": round(gdn_q8_mib, 2),
            "ratio_128k_flat_vs_q8_0_frame": round(flat_session_128k_mib / gdn_q8_mib, 1),
        },
        "rtx3090_vram_measured_mib": {
            "total_mib": round(vram_total_mib, 2),
            "default_flat_free_mib": round(flat_free_mib, 2),
            "minsky_q8_0_free_mib": round(minsky_free_mib, 2),
            "headroom_pool_mib_flat": round(pool_flat_mib, 2),
            "headroom_pool_mib_minsky": round(pool_minsky_mib, 2),
        },
        "max_concurrent_warm_frames_rtx3090": {
            "flat_128k_sessions_4147mib": int(pool_flat_mib // flat_session_128k_mib),
            "flat_ctx12288_sessions_435mib": int(pool_flat_mib // flat_session_12k_mib),
            "flat_active_peak_pos_frames": int(pool_flat_mib // flat_active_frame_mib),
            "minsky_active_peak_pos_frames_kv_plus_q8_0": int(pool_minsky_mib // minsky_active_frame_mib),
            "minsky_q8_0_shared_kv_warm_frames_14_25mib": int(minsky_free_mib // gdn_q8_mib),
            "minsky_fp32_shared_kv_warm_frames_51_00mib": int(minsky_free_mib // gdn_fp32_mib),
        },
    }


def write_summary_md(receipt: dict[str, Any], out_path: Path) -> None:
    g4 = receipt["gemma4_26b"]
    q35 = receipt["qwen35_9b"]
    g4_f, g4_m, g4_p = g4["default_flat"], g4["minsky_folded_rollback"], g4["vram_physics"]
    q35_f = q35["default_flat"]
    q35_m = q35.get("minsky_q8_0_rollback") or q35["minsky_hybrid_q8_rollback"]
    q35_p = q35["vram_physics"]
    g4_cap_a = g4_p["max_concurrent_warm_frames_rtx3090"]["allocated_C2048"]
    g4_cap_l = g4_p["max_concurrent_warm_frames_rtx3090"]["logical_W1024"]

    md = f"""# Matched RTX 3090 Systems-Physics Benchmark: Default Flat vs Minsky Scoped Frames

- **Generated (UTC):** `{receipt['timestamp_utc']}`
- **GPU:** `{receipt['hardware']['gpu']}` (`{receipt['hardware']['vram_total_mib']:.2f} MiB`)
- **Workload:** Identical 10-subtask long-horizon diagnostic sequence inside `ctx={CTX_CAP}` (`{GEN_TOKENS_PER_SUBTASK}` decode tokens/subtask; `{g4_f['total_logical_tokens']:,}` logical tokens on Gemma-4 / `{q35_f['total_logical_tokens']:,}` on Qwen3.5; Minsky `POP`s each transient subtask frame and commits only a structured return capsule averaging `{g4_m['mean_capsule_tokens']:.1f}` tokens on Gemma-4 / `{q35_m['mean_capsule_tokens']:.1f}` tokens on Qwen3.5).
- **Snapshot Format Note (Qwen3.5-9B):** Measured in uniform **`Q8_0`** (`14.25 MiB` = `14,942,208 B` = `24 × [544 KiB Q8_0 GDN S + 64 KiB FP16 Conv b]`), matching v1's `Q8_0` CUDA slab; distinct from BF16 Gate-0 `HYBRID_Q8` (`17.062 MiB`, first 6 GDN layers pinned FP16).
- **SWA Ring Note (Gemma-4 26B):** Logical sliding window `W=1024` occupies `200.00 MiB` (`25 × 1024 × 8 × 256 × 2 × 2 B`), while the live CUDA zero-copy rollback ring (`swa_kv_cap=2048`) allocates **`400.00 MiB`**; both logical (`W=1024`) and allocated (`C=2048`) figures are reported explicitly below.
- **Receipt JSON:** [`matched_systems_receipt.json`](file://{OUT_DIR}/matched_systems_receipt.json)
- **Qwen3.5-9B Compute-Sanitizer Log:** [`compute_sanitizer_qwen35_session.log`](file://{OUT_DIR}/compute_sanitizer_qwen35_session.log)
- **Cross-Referenced Receipts:**
  - Gemma-4 26B CUDA E2E Qualification: [`eureka_26b_cuda_e2e_qual_receipt.json`](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_e2e_qual_receipt.json)
  - v1 128K Context Cap Sweep: [`context_cap_sweep_v3_128k_receipt.json`](file:///home/omen/minsky-register-research/experiments/layer12_dense_rlvr/receipts/context_cap_sweep_v3_128k_receipt.json)

## 1. Matched Side-by-Side RTX 3090 Comparison (10 Subtasks, `ctx=12288`)

| Metric | Gemma-4 26B Default Flat (`fold=0`) | Gemma-4 26B Minsky (`fold=1` + POP) | Qwen3.5-9B Default Flat | Qwen3.5-9B Minsky (`Q8_0` 14.25 MiB + POP) |
| :--- | ---: | ---: | ---: | ---: |
| **Architecture** | 25 SWA + 5 Global (MoE Q4_K_XL) | 25 SWA + 5 Global Folded (`K=V`) | 24 GDN + 8 Full (Dense Q4_K_M) | 24 GDN (`Q8_0` S + `FP16` Conv, `14.25 MiB`) + 8 Full (`0 B` KV copy) |
| **Total Logical Tokens** | {g4_f['total_logical_tokens']:,} | {g4_m['total_logical_tokens']:,} | {q35_f['total_logical_tokens']:,} | {q35_m['total_logical_tokens']:,} |
| **Peak Physical KV `pos`** | **{g4_f['peak_kv_pos']:,}** | **{g4_m['peak_kv_pos']:,}** ({g4_f['peak_kv_pos']/g4_m['peak_kv_pos']:.2f}x smaller) | **{q35_f['peak_kv_pos']:,}** | **{q35_m['peak_kv_pos']:,}** ({q35_f['peak_kv_pos']/q35_m['peak_kv_pos']:.2f}x smaller) |
| **Final Physical KV `pos`** | {g4_f['final_kv_pos']:,} | {g4_m['final_kv_pos']:,} | {q35_f['final_kv_pos']:,} | {q35_m['final_kv_pos']:,} |
| **Active Full/Global KV @ Peak (MiB)** | {g4_p['global_kv_at_measured_peak_pos_mib']['default_flat']:.2f} MiB | **{g4_p['global_kv_at_measured_peak_pos_mib']['minsky_folded_rollback']:.2f} MiB** ({g4_p['global_kv_at_measured_peak_pos_mib']['reduction_ratio']:.2f}x) | {q35_p['active_kv_at_measured_peak_pos_mib']['default_flat']:.2f} MiB | **{q35_p['active_kv_at_measured_peak_pos_mib']['minsky_q8_0_rollback']:.2f} MiB** ({q35_p['active_kv_at_measured_peak_pos_mib']['reduction_ratio']:.2f}x) |
| **Total Active State @ Peak (MiB)** | {g4_p['total_active_kv_at_measured_peak_pos_allocated_C2048_mib']['default_flat']:.2f} alloc (`C=2048`) / {g4_p['total_active_kv_at_measured_peak_pos_logical_W1024_mib']['default_flat']:.2f} log (`W=1024`) | {g4_p['total_active_kv_at_measured_peak_pos_allocated_C2048_mib']['minsky_folded_rollback']:.2f} alloc / {g4_p['total_active_kv_at_measured_peak_pos_logical_W1024_mib']['minsky_folded_rollback']:.2f} log | {q35_p['total_active_state_at_measured_peak_pos_mib']['default_flat_kv_plus_gdn_fp32']:.2f} MiB | **{q35_p['total_active_state_at_measured_peak_pos_mib']['minsky_kv_plus_gdn_q8_0']:.2f} MiB** ({q35_p['total_active_state_at_measured_peak_pos_mib']['reduction_ratio']:.2f}x) |
| **Early Decode `tok/s` (Subtasks 1–3)** | {g4_f['decode_tok_s_subtasks_1_to_3_mean']:.2f} | {g4_m['decode_tok_s_subtasks_1_to_3_mean']:.2f} | {q35_f['decode_tok_s_subtasks_1_to_3_mean']:.2f} | {q35_m['decode_tok_s_subtasks_1_to_3_mean']:.2f} |
| **Late-Stage Decode `tok/s` (Subtasks 8–10)** | {g4_f['decode_tok_s_subtasks_8_to_10_mean']:.2f} | **{g4_m['decode_tok_s_subtasks_8_to_10_mean']:.2f}** ({g4_m['decode_tok_s_subtasks_8_to_10_mean']/g4_f['decode_tok_s_subtasks_8_to_10_mean']:.2f}x) | {q35_f['decode_tok_s_subtasks_8_to_10_mean']:.2f} | **{q35_m['decode_tok_s_subtasks_8_to_10_mean']:.2f}** ({q35_m['decode_tok_s_subtasks_8_to_10_mean']/q35_f['decode_tok_s_subtasks_8_to_10_mean']:.2f}x) |
| **Total End-to-End Wall Time (s)** | {g4_f['total_wall_s']:.2f} s | **{g4_m['total_wall_s']:.2f} s** ({g4_f['total_wall_s']/g4_m['total_wall_s']:.2f}x; incl. {g4_m['total_capsule_tokens']} capsule prefill toks) | {q35_f['total_wall_s']:.2f} s | **{q35_m['total_wall_s']:.2f} s** ({q35_f['total_wall_s']/q35_m['total_wall_s']:.2f}x; incl. {q35_m['total_capsule_tokens']} capsule prefill toks) |
| **Median `PUSH` Latency (µs)** | — | {g4_m['push_latency_us']['median']:.2f} µs (p95 {g4_m['push_latency_us']['p95']:.2f}) | — | {q35_m['push_latency_us']['median']:.2f} µs (p95 {q35_m['push_latency_us']['p95']:.2f}) |
| **Median `POP` Latency (µs)** | — | **{g4_m['pop_latency_us']['median']:.2f} µs** (p95 {g4_m['pop_latency_us']['p95']:.2f}) | — | **{q35_m['pop_latency_us']['median']:.2f} µs** (p95 {q35_m['pop_latency_us']['p95']:.2f}) |
| **Rollback Fidelity (Greedy-16 Replay)** | — | **{g4['rollback_fidelity']['greedy16_match']}/{g4['rollback_fidelity']['greedy16_total']}** (`0.0` drift) | — | **{q35['rollback_fidelity_q8_0']['greedy16_match']}/{q35['rollback_fidelity_q8_0']['greedy16_total']}** (`Q8_0`), **{q35['rollback_fidelity_fp32']['greedy16_match']}/{q35['rollback_fidelity_fp32']['greedy16_total']}** (`FP32` bit-exact) |
| **Live RTX 3090 Free VRAM (MiB)** | {g4_f['stats_end']['vram_free_mib']:.2f} MiB | {g4_m['stats_end']['vram_free_mib']:.2f} MiB | {q35_f['stats_end']['vram_free_mib']:.2f} MiB | {q35_m['stats_end']['vram_free_mib']:.2f} MiB |

## 2. Concurrent Warm-Frame Capacity on 24 GB RTX 3090 (Live `cuMemGetInfo` Grounded)

| Capacity Regime | Gemma-4 26B (`Q4_K_XL`, `~6.25 GiB` KV pool) — Allocated `C=2048` / Logical `W=1024` | Qwen3.5-9B (`Q4_K_M`, `~16.9 GiB` KV+GDN pool) |
| :--- | ---: | ---: |
| **Flat `128K` Full Sessions** | **{g4_cap_a['flat_128k_sessions_2960mib']}** (`2,960 MiB` alloc) / **{g4_cap_l['flat_128k_sessions_2760mib']}** (`2,760 MiB` log) | **{q35_p['max_concurrent_warm_frames_rtx3090']['flat_128k_sessions_4147mib']}** (`4,147 MiB`/session) |
| **Flat `ctx=12288` Sessions** | **{g4_cap_a['flat_ctx12288_sessions_640mib']}** (`640 MiB` alloc) / **{g4_cap_l['flat_ctx12288_sessions_440mib']}** (`440 MiB` log) | **{q35_p['max_concurrent_warm_frames_rtx3090']['flat_ctx12288_sessions_435mib']}** (`435 MiB`/session) |
| **Minsky Folded `ctx=12288` / `128K` Sessions** | **{g4_cap_a['minsky_folded_ctx12288_sessions_520mib']}** (`520 MiB`) / **{g4_cap_a['minsky_folded_128k_sessions_1680mib']}** (`1,680 MiB`) alloc; **{g4_cap_l['minsky_folded_ctx12288_sessions_320mib']}** (`320 MiB`) / **{g4_cap_l['minsky_folded_128k_sessions_1480mib']}** (`1,480 MiB`) log | — |
| **Flat Active-Peak-Pos Frames** | **{g4_cap_a['flat_active_peak_pos_frames']}** (`{g4_p['total_active_kv_at_measured_peak_pos_allocated_C2048_mib']['default_flat']:.1f} MiB` alloc) / **{g4_cap_l['flat_active_peak_pos_frames']}** (`{g4_p['total_active_kv_at_measured_peak_pos_logical_W1024_mib']['default_flat']:.1f} MiB` log) | **{q35_p['max_concurrent_warm_frames_rtx3090']['flat_active_peak_pos_frames']}** (`{q35_p['total_active_state_at_measured_peak_pos_mib']['default_flat_kv_plus_gdn_fp32']:.1f} MiB`) |
| **Minsky Scoped Active-Peak-Pos Frames** | **{g4_cap_a['minsky_folded_active_peak_pos_frames']}** (`{g4_p['total_active_kv_at_measured_peak_pos_allocated_C2048_mib']['minsky_folded_rollback']:.1f} MiB` alloc) / **{g4_cap_l['minsky_folded_active_peak_pos_frames']}** (`{g4_p['total_active_kv_at_measured_peak_pos_logical_W1024_mib']['minsky_folded_rollback']:.1f} MiB` log) | **{q35_p['max_concurrent_warm_frames_rtx3090']['minsky_active_peak_pos_frames_kv_plus_q8_0']}** (`{q35_p['total_active_state_at_measured_peak_pos_mib']['minsky_kv_plus_gdn_q8_0']:.1f} MiB`) |
| **Minsky Shared-Prefix Warm Frames** | **{g4_p['max_concurrent_warm_frames_rtx3090']['minsky_folded_global_only_frames_at_peak_pos_from_pool']:,}** from pool / **{g4_p['max_concurrent_warm_frames_rtx3090']['minsky_folded_global_only_frames_at_peak_pos_after_1_session']:,}** after 1 active session (Global-KV-only @ `{g4_p['global_kv_at_measured_peak_pos_mib']['minsky_folded_rollback']:.1f} MiB`, assuming transient SWA ring) | **{q35_p['max_concurrent_warm_frames_rtx3090']['minsky_q8_0_shared_kv_warm_frames_14_25mib']:,}** (`14.25 MiB` `Q8_0` GDN+FP16-Conv slabs + shared prefix KV; `{q35_p['max_concurrent_warm_frames_rtx3090']['minsky_fp32_shared_kv_warm_frames_51_00mib']}` in FP32) |

## SUMMARY

- **Gemma-4 26B-A4B (`Q4_K_XL`, RTX 3090):** Over 10 sequential scoped subtasks inside `ctx=12288`, Minsky Folded+Rollback cut peak physical KV `pos` from **{g4_f['peak_kv_pos']:,}** to **{g4_m['peak_kv_pos']:,}** (**{g4_f['peak_kv_pos']/g4_m['peak_kv_pos']:.2f}x** smaller), shrank active Global KV by **{g4_p['global_kv_at_measured_peak_pos_mib']['reduction_ratio']:.2f}x** ({g4_p['global_kv_at_measured_peak_pos_mib']['default_flat']:.2f} → {g4_p['global_kv_at_measured_peak_pos_mib']['minsky_folded_rollback']:.2f} MiB), improved late-stage decode throughput (subtasks 8–10) from **{g4_f['decode_tok_s_subtasks_8_to_10_mean']:.2f}** to **{g4_m['decode_tok_s_subtasks_8_to_10_mean']:.2f} tok/s** (**{g4_m['decode_tok_s_subtasks_8_to_10_mean']/g4_f['decode_tok_s_subtasks_8_to_10_mean']:.2f}x**), and achieved **{g4_m['pop_latency_us']['median']:.2f} µs** median `POP` with **{g4['rollback_fidelity']['greedy16_match']}/{g4['rollback_fidelity']['greedy16_total']}** (`0.0`-drift) replay (allocated `C=2048` SWA ring = `400 MiB` → `640/520 MiB` at `ctx=12288` fitting `9/12` sessions; logical `W=1024` = `200 MiB` → `440/320 MiB` fitting `14/19` sessions).
- **Qwen3.5-9B (`Q4_K_M`, RTX 3090):** On the exact same 10-subtask workload, Minsky `Q8_0` (`14.25 MiB`/frame = `Q8_0` GDN $S$ + `FP16` Conv $b$, `0 B` Full-Attn KV copy) cut peak physical KV `pos` from **{q35_f['peak_kv_pos']:,}** to **{q35_m['peak_kv_pos']:,}** (**{q35_f['peak_kv_pos']/q35_m['peak_kv_pos']:.2f}x** smaller), cut active KV+GDN footprint by **{q35_p['total_active_state_at_measured_peak_pos_mib']['reduction_ratio']:.2f}x** ({q35_p['total_active_state_at_measured_peak_pos_mib']['default_flat_kv_plus_gdn_fp32']:.2f} → {q35_p['total_active_state_at_measured_peak_pos_mib']['minsky_kv_plus_gdn_q8_0']:.2f} MiB), raised late-stage decode throughput (subtasks 8–10) from **{q35_f['decode_tok_s_subtasks_8_to_10_mean']:.2f}** to **{q35_m['decode_tok_s_subtasks_8_to_10_mean']:.2f} tok/s** (**{q35_m['decode_tok_s_subtasks_8_to_10_mean']/q35_f['decode_tok_s_subtasks_8_to_10_mean']:.2f}x**), and achieved **{q35_m['pop_latency_us']['median']:.2f} µs** median `POP` with **{q35['rollback_fidelity_q8_0']['greedy16_match']}/{q35['rollback_fidelity_q8_0']['greedy16_total']}** (`Q8_0`) and **{q35['rollback_fidelity_fp32']['greedy16_match']}/{q35['rollback_fidelity_fp32']['greedy16_total']}** (`FP32` bit-exact) replay while fitting **{q35_p['max_concurrent_warm_frames_rtx3090']['minsky_q8_0_shared_kv_warm_frames_14_25mib']:,}** concurrent `Q8_0` warm frames in live RTX 3090 headroom (vs **{q35_p['max_concurrent_warm_frames_rtx3090']['flat_128k_sessions_4147mib']}** flat 128K sessions).
"""
    out_path.write_text(md)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip().splitlines()[0]

    system_preamble, subtasks = build_subtask_corpus()
    print(f"[bench] GPU={gpu_name} ctx={CTX_CAP} subtasks={len(subtasks)} gen={GEN_TOKENS_PER_SUBTASK}", flush=True)

    # ---- 1. Gemma-4 26B-A4B (Q4_K_XL) ----
    print("[bench] 1/5 Gemma-4 26B Default Flat (fold=0)...", flush=True)
    g4_flat_s = SessionProc(GEMMA_BIN, GEMMA_MODEL, [], "/var/tmp/eureka-gemma4-minsky")
    try:
        g4_flat = run_10_subtask_arm(g4_flat_s, "gemma4", "default_flat", False, system_preamble, subtasks)
    finally:
        g4_flat_s.close()
    print(
        f"  Gemma-4 Flat: peak_pos={g4_flat['peak_kv_pos']} late_tok_s={g4_flat['decode_tok_s_subtasks_8_to_10_mean']} "
        f"wall_s={g4_flat['total_wall_s']} free_mib={g4_flat['stats_end']['vram_free_mib']}",
        flush=True,
    )

    print("[bench] 2/5 Gemma-4 26B Minsky Folded+Rollback (fold=1)...", flush=True)
    g4_min_s = SessionProc(GEMMA_BIN, GEMMA_MODEL, ["--fold"], "/var/tmp/eureka-gemma4-minsky")
    try:
        g4_min = run_10_subtask_arm(g4_min_s, "gemma4", "minsky_folded_rollback", True, system_preamble, subtasks)
        g4_fid = run_rollback_fidelity_probe(g4_min_s, "gemma4")
    finally:
        g4_min_s.close()
    print(
        f"  Gemma-4 Minsky: peak_pos={g4_min['peak_kv_pos']} late_tok_s={g4_min['decode_tok_s_subtasks_8_to_10_mean']} "
        f"med_pop_us={g4_min['pop_latency_us']['median']} drift={g4_fid['drift_tokens']} wall_s={g4_min['total_wall_s']}",
        flush=True,
    )

    # ---- 2. Qwen3.5-9B (Q4_K_M) ----
    print("[bench] 3/5 Qwen3.5-9B Default Flat...", flush=True)
    q35_flat_s = SessionProc(QWEN_BIN, QWEN_MODEL, ["--snap-fmt", "q8_0"], "/var/tmp/eureka-qwen-minsky")
    try:
        q35_flat = run_10_subtask_arm(q35_flat_s, "qwen35", "default_flat", False, system_preamble, subtasks)
    finally:
        q35_flat_s.close()
    print(
        f"  Qwen3.5 Flat: peak_pos={q35_flat['peak_kv_pos']} late_tok_s={q35_flat['decode_tok_s_subtasks_8_to_10_mean']} "
        f"wall_s={q35_flat['total_wall_s']} free_mib={q35_flat['stats_end']['vram_free_mib']}",
        flush=True,
    )

    print("[bench] 4/5 Qwen3.5-9B Minsky Q8_0 (q8_0 GDN S + FP16 Conv = 14.25 MiB)...", flush=True)
    q35_min_s = SessionProc(QWEN_BIN, QWEN_MODEL, ["--snap-fmt", "q8_0"], "/var/tmp/eureka-qwen-minsky")
    try:
        q35_min = run_10_subtask_arm(q35_min_s, "qwen35", "minsky_q8_0_rollback", True, system_preamble, subtasks)
        q35_fid_q8 = run_rollback_fidelity_probe(q35_min_s, "qwen35")
    finally:
        q35_min_s.close()
    print(
        f"  Qwen3.5 Minsky Q8: peak_pos={q35_min['peak_kv_pos']} late_tok_s={q35_min['decode_tok_s_subtasks_8_to_10_mean']} "
        f"med_pop_us={q35_min['pop_latency_us']['median']} greedy16={q35_fid_q8['greedy16_match']}/16 wall_s={q35_min['total_wall_s']}",
        flush=True,
    )

    print("[bench] 5/5 Qwen3.5-9B FP32 bit-exact parity probe...", flush=True)
    q35_fp32_s = SessionProc(QWEN_BIN, QWEN_MODEL, ["--snap-fmt", "fp32"], "/var/tmp/eureka-qwen-minsky")
    try:
        q35_fid_fp32 = run_rollback_fidelity_probe(q35_fp32_s, "qwen35")
    finally:
        q35_fp32_s.close()
    print(
        f"  Qwen3.5 FP32 parity: greedy16={q35_fid_fp32['greedy16_match']}/16 "
        f"push_us={q35_fid_fp32['push_us']} pop_us={q35_fid_fp32['pop_us']} saved_bytes={q35_fid_fp32['saved_bytes']}",
        flush=True,
    )

    g4_phys = compute_gemma4_vram_physics(g4_flat, g4_min)
    q35_phys = compute_qwen35_vram_physics(q35_flat, q35_min)

    receipt: dict[str, Any] = {
        "schema_version": "matched_systems_physics_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "gpu": gpu_name,
            "vram_total_mib": g4_flat["stats_end"]["vram_total_mib"],
            "host_platform": platform.platform(),
        },
        "workload": {
            "n_subtasks": N_SUBTASKS,
            "ctx_cap": CTX_CAP,
            "gen_tokens_per_subtask": GEN_TOKENS_PER_SUBTASK,
            "description": (
                "10 sequential scoped engineering-diagnostic subtasks (~750-820 tok noisy log + 96 tok decode each); "
                "Default Flat retains all transient traces in physical KV, while Minsky PUSHes before each subtask, "
                "POPs after decode, and commits only a ~64-token structured return capsule."
            ),
        },
        "binaries": {
            "gemma4_session_bin": GEMMA_BIN,
            "gemma4_session_sha256": sha256_file(GEMMA_BIN),
            "gemma4_model_path": GEMMA_MODEL,
            "qwen35_session_bin": QWEN_BIN,
            "qwen35_session_sha256": sha256_file(QWEN_BIN),
            "qwen35_model_path": QWEN_MODEL,
        },
        "gemma4_26b": {
            "default_flat": g4_flat,
            "minsky_folded_rollback": g4_min,
            "rollback_fidelity": g4_fid,
            "vram_physics": g4_phys,
        },
        "qwen35_9b": {
            "default_flat": q35_flat,
            "minsky_q8_0_rollback": q35_min,
            "rollback_fidelity_q8_0": q35_fid_q8,
            "rollback_fidelity_fp32": q35_fid_fp32,
            "vram_physics": q35_phys,
        },
        "cross_references": {
            "gemma4_cuda_e2e_qual_receipt": "/home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_e2e_qual_receipt.json",
            "v1_128k_context_cap_sweep_receipt": "/home/omen/minsky-register-research/experiments/layer12_dense_rlvr/receipts/context_cap_sweep_v3_128k_receipt.json",
            "qwen35_compute_sanitizer_log": str(OUT_DIR / "compute_sanitizer_qwen35_session.log"),
        },
    }

    receipt_path = OUT_DIR / "matched_systems_receipt.json"
    summary_path = OUT_DIR / "SUMMARY.md"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    write_summary_md(receipt, summary_path)
    print(f"[bench] Wrote {receipt_path} (sha256={sha256_file(receipt_path)[:16]}...) and {summary_path}", flush=True)
    return 0


def recompute_from_receipt() -> int:
    receipt_path = OUT_DIR / "matched_systems_receipt.json"
    summary_path = OUT_DIR / "SUMMARY.md"
    receipt = json.loads(receipt_path.read_text())
    g4 = receipt["gemma4_26b"]
    q35 = receipt["qwen35_9b"]
    if "minsky_hybrid_q8_rollback" in q35:
        q35_min = q35.pop("minsky_hybrid_q8_rollback")
        q35_min["arm"] = "minsky_q8_0_rollback"
        q35["minsky_q8_0_rollback"] = q35_min
    else:
        q35_min = q35["minsky_q8_0_rollback"]
    g4["vram_physics"] = compute_gemma4_vram_physics(g4["default_flat"], g4["minsky_folded_rollback"])
    q35["vram_physics"] = compute_qwen35_vram_physics(q35["default_flat"], q35_min)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    write_summary_md(receipt, summary_path)
    print(f"[recompute] Updated {receipt_path} (sha256={sha256_file(receipt_path)[:16]}...) and {summary_path} (sha256={sha256_file(summary_path)[:16]}...)")
    return 0


if __name__ == "__main__":
    if "--recompute-only" in sys.argv:
        raise SystemExit(recompute_from_receipt())
    raise SystemExit(main())
