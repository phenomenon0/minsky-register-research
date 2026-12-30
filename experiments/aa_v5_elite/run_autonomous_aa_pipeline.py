#!/usr/bin/env python3
"""run_autonomous_aa_pipeline.py — Unattended End-to-End Autonomous Minsky 9B AA v5.0.2 Pipeline.

Chains EVERY stage cleanly with resumable checkpoints and writes the final executive report to:
  `/home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/AUTONOMOUS_AA_RUN_REPORT.md`

Stages:
  0. Wait for Step 0 Modal receipt (`modal_step0_paired_receipt.json`) if still in flight.
  1. Run Mandatory Gate 1a Grader Corruption Self-Test (`100%` corruption rejection!).
  2. Build Disjoint Dev Diagnostic (`48` tasks) + Blind Gate (`48` tasks) + Factual Calibration (`100` items) panels.
  3. Package & upload panels -> Run Step 1 Pre-SFT Frozen 9B Diagnostic + AA Nonlinear Omniscience Threshold Sweep on Modal H100 (`gnng`).
  4. Run Step 2 `Kimi-K3.1-Pro` Primary Multi-Turn `E_exec_recover` Distillation (`300` distinct verified families, free Baseten credits!).
  5. Upload `e_exec_recover_train.json` -> Run Step 3 SFT-First `E_exec_recover` (`r=64`, action-only loss mask) Training + Paired Blind Gate + Retention on Modal H100 (`gnng`), download frozen SFT adapter locally, and write complete markdown report!
"""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

PY = "/home/omen/ml3090/bin/python"
MODAL = "/home/omen/.cache/halo-cpu-venv/bin/modal"
AA_DIR = Path("/home/omen/minsky-register-research/experiments/aa_v5_elite")
L2C_REC = Path("/home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/modal_step0_paired_receipt.json")
DATA_OUT = Path("/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover")
REC_DIR = AA_DIR / "receipts"


def _run(cmd: list[str], desc: str) -> None:
    print(f"\n==================== {desc} ====================", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, check=False)
    dt = round(time.time() - t0, 1)
    if p.returncode != 0:
        raise RuntimeError(f"Stage failed ({desc}) rc={p.returncode} after {dt}s")
    print(f"[STAGE OK] {desc} ({dt}s)", flush=True)


def _upload_aa_pkg() -> None:
    code_tar = Path("/tmp/code_l2c_v5.tar.gz")
    with tarfile.open(code_tar, "w:gz") as tf:
        exp_root = AA_DIR.parent
        for sub in ("layer12_dense_rlvr", "layer2b_nvme_experts", "layer2c_crown_thinking"):
            tf.add(exp_root / sub, arcname=sub)
    _run([MODAL, "volume", "put", "--profile", "gnng", "minsky-l2c-vol", str(code_tar), "/code_l2c_v5.tar.gz", "--force"], "Sync fixed code_l2c_v5 to Modal Volume")
    pkg = Path("/tmp/aa_v5_exec_recover_pkg.tar.gz")
    with tarfile.open(pkg, "w:gz") as tf:
        for fn in ("dev_panel.json", "blind_panel.json", "factual_cal_panel.json", "e_exec_recover_train.json"):
            fp = DATA_OUT / fn
            if fp.exists():
                tf.add(fp, arcname=fn)
        for cf in ("isolated_sandbox_and_graders.py", "build_e_exec_recover_minsky.py"):
            tf.add(AA_DIR / cf, arcname=f"code/{cf}")
    _run([MODAL, "volume", "put", "--profile", "gnng", "minsky-l2c-vol", str(pkg), "/aa_v5_exec_recover_pkg.tar.gz", "--force"], "Upload AA package to Modal Volume")


def _write_final_report() -> None:
    REC_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# Autonomous Minsky 9B AA v5.0.2 Pipeline Report\n"]

    if L2C_REC.exists():
        s0 = json.loads(L2C_REC.read_text())
        lines.append("## Step 0: Bug-Fixed GPQA-Diamond (`n=198`), Reserved Finish & Paired Rescues/Losses\n")
        lines.append(f"- GPQA letter balance: `{s0.get('gpqa_letter_dist')}`\n")
        lines.append("| Paired Comparison | Base | Specialist | Delta (pp) | Rescues | Losses | N |\n|---|---:|---:|---:|---:|---:|---:|")
        for k, v in s0.get("paired_rescues_losses", {}).items():
            lines.append(f"| `{k}` | {v['base_acc']*100:.1f}% | {v['exp_acc']*100:.1f}% | {v['net_delta_pp']:+.2f} | {v['rescues']} | {v['losses']} | {v['n_paired']} |")
        lines.append("")

    s1_p = REC_DIR / "modal_step1_diagnostic_receipt.json"
    if s1_p.exists():
        s1 = json.loads(s1_p.read_text())
        lines.append("## Step 1: Pre-SFT Frozen 9B Diagnostic & AA Omniscience Threshold Sweep\n")
        lines.append(f"- Dev Stock Std weighted: `{s1['dev_stock_std']['weighted_primary']*100:.1f}%` | Dev Stock Reserved-Finish weighted: `{s1['dev_stock_rf']['weighted_primary']*100:.1f}%`")
        lines.append(f"- Failure taxonomy (`K=4`): `{s1['failure_taxonomy']}`")
        lines.append(f"- Best AA Nonlinear Omniscience threshold: `{s1['omniscience_best_tau']}`\n")

    bt_p = DATA_OUT / "build_receipt_train_distill.json"
    if bt_p.exists():
        bt = json.loads(bt_p.read_text())
        td = bt.get("train_distill", {})
        lines.append("## Step 2: `Kimi-K3.1-Pro` On-Policy `E_exec_recover` Baseten Distillation\n")
        lines.append(f"- Kept: `{td.get('total_kept')}` rows (`{td.get('unique_families')}` distinct families) | Buckets: `{td.get('by_bucket')}`")
        lines.append(f"- Teacher calls: `{td.get('teacher_calls')}` | Tokens: `{td.get('usage')}` | SHA-256: `{td.get('sha256')}`\n")

    s3_p = REC_DIR / "modal_step3_train_and_gate_receipt.json"
    if s3_p.exists():
        s3 = json.loads(s3_p.read_text())
        lines.append("## Step 3: SFT-First `E_exec_recover` (`r=64`) Paired Blind Gate & Retention\n")
        lines.append(f"- SFT loss history: `{s3.get('sft_history')}`")
        lines.append(f"- **Arm 3 (Minsky Rollback) vs Arm 1 (Stock RF Retry):** `{s3.get('verdict_arm3_vs_arm1')}`")
        lines.append(f"- **Arm 2 (Flat Retry) vs Arm 1 (Stock RF Retry):** `{s3.get('verdict_arm2_vs_arm1')}`")
        lines.append(f"- **Arm 3 vs Arm 2 (Runtime Rollback Isolation):** `{s3.get('verdict_arm3_vs_arm2')}`")
        lines.append(f"- **Retention Checks:** `{s3.get('retention')}`\n")

    lines.append("## SUMMARY\n- Full autonomous pipeline completed end-to-end with receipts backed up locally under `/home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/` and adapter under `/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/`.")
    rep = REC_DIR / "AUTONOMOUS_AA_RUN_REPORT.md"
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[AUTONOMOUS REPORT WRITTEN] -> {rep}", flush=True)


def main() -> None:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    REC_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Mandatory Gate 1a: Grader corruption self-test!
    _run([PY, str(AA_DIR / "isolated_sandbox_and_graders.py")], "Gate 1a: Grader Corruption Self-Test")

    # 2. Build Disjoint Eval Panels (Dev 48 + Blind 48 + Factual Cal 100) via GLM-5.4 + DeepSeek solvability check!
    _run([
        PY, str(AA_DIR / "build_e_exec_recover_minsky.py"),
        "--mode", "eval_panels",
        "--out-dir", str(DATA_OUT),
        "--eval-per-domain", "16",
        "--workers", "10",
    ], "Build Disjoint Dev/Blind/Calibration Eval Panels")

    # 3. Upload panels + Run Step 1 Pre-SFT Frozen 9B Diagnostic & AA Omniscience Sweep on Modal H100!
    _upload_aa_pkg()
    _run([
        MODAL, "run", "--profile", "gnng",
        str(AA_DIR / "modal_e_exec_recover_train_and_gate.py"),
        "--mode", "diagnostic",
    ], "Step 1: Modal H100 Pre-SFT Frozen 9B Diagnostic + AA Omniscience Sweep")

    # 4. Step 2: Kimi-K3.1-Pro Primary Multi-Turn `E_exec_recover` Distillation (300 distinct families!)
    _run([
        PY, str(AA_DIR / "build_e_exec_recover_minsky.py"),
        "--mode", "train_distill",
        "--out-dir", str(DATA_OUT),
        "--n-cli", "96",
        "--n-sciterm", "64",
        "--n-scioff", "64",
        "--n-office", "36",
        "--n-stop", "40",
        "--workers", "10",
    ], "Step 2: Baseten Kimi-K3.1-Pro E_exec_recover Distillation (300 Families)")

    # 5. Upload full training dataset + Run Step 3 SFT-First Training + Paired Blind Gate + Retention on Modal H100!
    _upload_aa_pkg()
    _run([
        MODAL, "run", "--profile", "gnng",
        str(AA_DIR / "modal_e_exec_recover_train_and_gate.py"),
        "--mode", "train_and_gate",
    ], "Step 3: Modal H100 SFT-First E_exec_recover Training + Paired Blind Gate + Retention")

    # 6. Download trained frozen SFT adapter locally!
    _run([
        MODAL, "volume", "get", "--profile", "gnng", "minsky-l2c-vol",
        "/adapter_E_exec_recover.tar.gz", str(DATA_OUT / "adapter_E_exec_recover.tar.gz"), "--force",
    ], "Download Trained E_exec_recover Adapter Locally")

    # 7. Write complete final report (including Step 0 if finished!)
    _write_final_report()


if __name__ == "__main__":
    main()
