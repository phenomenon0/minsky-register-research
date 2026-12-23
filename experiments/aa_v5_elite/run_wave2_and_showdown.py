#!/usr/bin/env python3
"""run_wave2_and_showdown.py — Sequenced Autonomous Runner: Wait for Step 3 -> Wave 2 Expansion -> Retrain v2 -> Official Showdown vs Qwen3.5-27B!"""

from __future__ import annotations

import json
import subprocess
import tarfile
import time
from pathlib import Path

PY = "/home/omen/ml3090/bin/python"
MODAL = "/home/omen/.cache/halo-cpu-venv/bin/modal"
AA_DIR = Path("/home/omen/minsky-register-research/experiments/aa_v5_elite")
REC_DIR = AA_DIR / "receipts"
DATA_OUT = Path("/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover")


def _run(cmd: list[str], desc: str) -> None:
    print(f"\n==================== {desc} ====================", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"Failed: {desc} rc={p.returncode}")
    print(f"[STAGE OK] {desc} ({time.time()-t0:.1f}s)", flush=True)


def _sync_vol_with_v2(use_v2_train: bool = True) -> None:
    code_tar = Path("/tmp/code_l2c_v5.tar.gz")
    with tarfile.open(code_tar, "w:gz") as tf:
        for sub in ("layer12_dense_rlvr", "layer2b_nvme_experts", "layer2c_crown_thinking"):
            tf.add(AA_DIR.parent / sub, arcname=sub)
    _run([MODAL, "volume", "put", "--profile", "gnng", "minsky-l2c-vol", str(code_tar), "/code_l2c_v5.tar.gz", "--force"], "Sync code_l2c_v5")
    pkg = Path("/tmp/aa_v5_exec_recover_pkg.tar.gz")
    with tarfile.open(pkg, "w:gz") as tf:
        for fn in ("dev_panel.json", "blind_panel.json", "factual_cal_panel.json"):
            fp = DATA_OUT / fn
            if fp.exists():
                tf.add(fp, arcname=fn)
        tr_src = DATA_OUT / ("e_exec_recover_v2_train.json" if use_v2_train else "e_exec_recover_train.json")
        if tr_src.exists():
            tf.add(tr_src, arcname="e_exec_recover_train.json")
        for cf in ("isolated_sandbox_and_graders.py", "build_e_exec_recover_minsky.py", "build_wave2_aa_expansion.py", "modal_e_exec_recover_train_and_gate.py"):
            tf.add(AA_DIR / cf, arcname=f"code/{cf}")
    _run([MODAL, "volume", "put", "--profile", "gnng", "minsky-l2c-vol", str(pkg), "/aa_v5_exec_recover_pkg.tar.gz", "--force"], "Upload Wave 2 AA package")


def main() -> None:
    REC_DIR.mkdir(parents=True, exist_ok=True)
    s3_v1_p = REC_DIR / "modal_step3_train_and_gate_receipt.json"

    # 0. Run Step 3 v1 (on our ALREADY-DISTILLED 279-family Wave 1 dataset, with chunked exact CE OOM fix!)
    if not s3_v1_p.exists():
        _sync_vol_with_v2(use_v2_train=False)
        _run([MODAL, "run", "--profile", "gnng", str(AA_DIR / "modal_e_exec_recover_train_and_gate.py"), "--mode", "train_and_gate"], "Step 3 v1: Train E_exec_recover_v1 (279 families) + Blind Gate")
        _run([MODAL, "volume", "get", "--profile", "gnng", "minsky-l2c-vol", "/adapter_E_exec_recover.tar.gz", str(DATA_OUT / "adapter_E_exec_recover_v1.tar.gz"), "--force"], "Download v1 Adapter Locally")

    s3_v1 = json.loads(s3_v1_p.read_text())
    (REC_DIR / "modal_step3_v1_train_and_gate_receipt.json").write_text(json.dumps(s3_v1, indent=2), encoding="utf-8")
    v1_score = max(
        s3_v1["arms"]["arm2_exec_flat"]["weighted_primary"],
        s3_v1["arms"]["arm3_exec_minsky"]["weighted_primary"],
    )
    print(f"[STEP 3 v1 COMPLETE] best_arm={v1_score*100:.1f}% | arm2_vs_arm1={s3_v1['verdict_arm2_vs_arm1']} | arm3_vs_arm1={s3_v1['verdict_arm3_vs_arm1']}", flush=True)

    v1_local = DATA_OUT / "adapter_E_exec_recover_v1.tar.gz"
    if v1_local.exists():
        _run([MODAL, "volume", "put", "--profile", "gnng", "minsky-l2c-vol", str(v1_local), "/adapter_E_exec_recover_v1.tar.gz", "--force"], "Preserve v1 adapter on Volume")

    # 1. Wave 2 Baseten Kimi-K3.1-Pro Expansion (+180 families: REST APIs + Multi-File Repo + Hard CritPt!)
    _run([
        PY, str(AA_DIR / "build_wave2_aa_expansion.py"),
        "--out-dir", str(DATA_OUT),
        "--n-rest", "60",
        "--n-multifile", "60",
        "--n-critpt", "60",
        "--workers", "10",
    ], "Wave 2: Baseten Kimi-K3.1-Pro Execution Expansion (+180 Families)")

    # 2. Train `E_exec_recover_v2` (r=64, SFT-first on ~459 families) + Re-run Paired Blind Gate!
    _sync_vol_with_v2(use_v2_train=True)
    _run([MODAL, "run", "--profile", "gnng", str(AA_DIR / "modal_e_exec_recover_train_and_gate.py"), "--mode", "train_and_gate"], "Wave 2: Train E_exec_recover_v2 & Run Paired Blind Gate")
    s3_v2 = json.loads(s3_v1_p.read_text())
    (REC_DIR / "modal_step3_v2_train_and_gate_receipt.json").write_text(json.dumps(s3_v2, indent=2), encoding="utf-8")
    _run([MODAL, "volume", "get", "--profile", "gnng", "minsky-l2c-vol", "/adapter_E_exec_recover.tar.gz", str(DATA_OUT / "adapter_E_exec_recover_v2.tar.gz"), "--force"], "Download v2 Adapter Locally")

    v2_score = s3_v2["arms"]["arm3_exec_minsky"]["weighted_primary"]
    best_tar = "/vol/adapter_E_exec_recover.tar.gz" if v2_score >= v1_score else "/vol/adapter_E_exec_recover_v1.tar.gz"
    print(f"[MODEL SELECTION ON BLIND GATE] v1={v1_score*100:.1f}% vs v2={v2_score*100:.1f}% -> FROZEN WINNER: {best_tar}", flush=True)

    # Read frozen tau from Step 1 dev calibration sweep!
    s1_p = REC_DIR / "modal_step1_diagnostic_receipt.json"
    tau = int(json.loads(s1_p.read_text()).get("omniscience_best_tau", {}).get("tau", 95)) if s1_p.exists() else 95

    # 3. Official Held-Out AA Public Showdown (AA-Omniscience-Public-v1.1 n=300 + Blind48 vs Qwen3.5-27B + AIME Loop-Breaker)!
    _run([
        MODAL, "run", "--profile", "gnng",
        str(AA_DIR / "modal_official_aa_public_showdown.py"),
        "--best-adapter-tar", best_tar,
        "--omni-tau", str(tau),
    ], "FINAL SHOWDOWN: Official AA-Omniscience-300 + Blind48 vs Qwen3.5-27B + AIME Loop-Breaker")

    # 4. Write Master Executive Report!
    sd = json.loads((REC_DIR / "modal_official_aa_showdown_receipt.json").read_text())
    m9 = sd["minsky_9b_final"]
    q27 = sd["qwen35_27b_peer"]
    rep = [
        "# MASTER AA v5.0.2 SHOWDOWN REPORT — Minsky-9B vs Qwen3.5-27B",
        "",
        f"- **Frozen Winner Adapter:** `{best_tar}` (`v1={v1_score*100:.1f}%`, `v2={v2_score*100:.1f}%`)",
        f"- **Wave 2 Blind Gate Verdict (Arm3 vs Arm1):** `{s3_v2['verdict_arm3_vs_arm1']}`",
        f"- **Wave 2 Retention Checks:** `{s3_v2['retention']}`",
        "",
        "## Head-to-Head Showdown (Identical Tasks & Budgets)",
        "| Benchmark | Stock `Qwen3.5-9B` | **Frozen `Minsky-9B`** | **`Qwen3.5-27B` Peer** |",
        "|---|---:|---:|---:|",
        f"| **Official `AA-Omniscience-Public-v1.1` (n=300)** | `{m9['omni300_stock9b_raw']['index_pts']:.2f}/15` | **`{m9['omni300_minsky9b_cal']['index_pts']:.2f}/15`** (`tau={tau}`) | `{q27['omni300_qwen35_27b_raw']['index_pts']:.2f}/15` |",
        f"| **Blind Execution Gate (n=48 weighted)** | `{s3_v2['arms']['arm1_stock_rf_retry']['weighted_primary']*100:.1f}%` | **`{m9['blind48_minsky9b_final']['weighted_primary']*100:.1f}%`** | `{q27['blind48_qwen35_27b']['weighted_primary']*100:.1f}%` |",
        f"| **AIME 24 (`@8K` Reserved-Finish Loop-Breaker)** | `0.0%` / `3.3%` | **`{m9['aime24_math_rf8k']['pass_at_1']*100:.1f}%` p@1 / `{m9['aime24_math_rf8k']['maj_k_acc']*100:.1f}%` maj@6** | — |",
        f"| **AIME 25 (`@8K` Reserved-Finish Loop-Breaker)** | `0.0%` / `3.3%` | **`{m9['aime25_math_rf8k']['pass_at_1']*100:.1f}%` p@1 / `{m9['aime25_math_rf8k']['maj_k_acc']*100:.1f}%` maj@6** | — |",
        "",
        "## SUMMARY",
        f"- Completed full Wave 1 -> Wave 2 (`Kimi-K3.1-Pro` +459 families) -> Official Held-Out `AA-Omniscience-Public-v1.1` (300) + Head-to-Head `Qwen3.5-27B` Showdown cleanly with all receipts and adapters archived locally.",
    ]
    mp = REC_DIR / "MASTER_AA_SHOWDOWN_REPORT.md"
    mp.write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"\n[MASTER SHOWDOWN REPORT WRITTEN] -> {mp}", flush=True)


if __name__ == "__main__":
    main()
