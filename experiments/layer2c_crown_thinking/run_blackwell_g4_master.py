#!/usr/bin/env python3
"""run_blackwell_g4_master.py — End-to-End Layer 2c Crown (Qwen3.5-9B) + Paired 27B/35B-A3B Showdown Runner.

Executes sequentially in isolated subprocesses (clean VRAM between every stage!) on the 102 GB Blackwell G4:
  1. Train E_math_think (9B r=64 BF16 LoRA: 400 Baseten verified self-check SFT + 200 balanced DAPO + 24 RLVR)
  2. Train E_code_think (9B r=64 BF16 LoRA: 350 Baseten sandbox+rollback SFT + 250 balanced DeepCoder + 24 RLVR)
  3. Train E_stem_think (9B r=64 BF16 LoRA: 2-teacher unanimous PhD 10-choice SFT + PhD 10-choice RLVR)
  4. Full Anti-Cheat Qwen3.5-9B Crown Eval (5-arm A/B/C/D/E hidden LCB, 7K long-prefix C vs D, 30-task Composite
     2-Specialist E_math->E_code, MMLU-Pro STEM, AIME 24/25 + Stock-8K fair check, MATH-500)
  5. Paired Head-to-Head Baselines on exact same test IDs & hidden private_test_cases:
       - Qwen/Qwen3.5-27B (BF16, ~54 GB VRAM)
       - Qwen/Qwen3.5-35B-A3B (BF16, ~70 GB VRAM)

Automatically mirrors every completed adapter and receipt to `/content/drive/MyDrive/minsky_l2c_blackwell` if mounted,
and logs everything cleanly to `/content/minsky_l2c/pipeline.log`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/content/minsky_l2c")
EXP = ROOT / "experiments" / "layer2c_crown_thinking"
DATA = ROOT / "data"
BT = ROOT / "baseten_data"
ADAPT = ROOT / "adapters"
REC = ROOT / "receipts"
DRIVE = Path("/content/drive/MyDrive/minsky_l2c_blackwell")


def sync_to_drive(tag: str) -> None:
    if not Path("/content/drive/MyDrive").exists():
        return
    DRIVE.mkdir(parents=True, exist_ok=True)
    for sub in ("receipts", "adapters"):
        src = ROOT / sub
        dst = DRIVE / sub
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)
    print(f"[DRIVE SYNC] Mirrored receipts+adapters after {tag} -> {DRIVE}", flush=True)


def clear_hf_model_cache(repo_id: str) -> None:
    """Free HF disk space between 9B -> 27B -> 35B-A3B stages so Colab never hits ENOSPC."""
    slug = "models--" + repo_id.replace("/", "--")
    hub_dir = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub" / slug
    if hub_dir.exists():
        shutil.rmtree(hub_dir, ignore_errors=True)
        print(f"[DISK CLEANUP] Removed cached {hub_dir}", flush=True)


def run_step(name: str, cmd: list[str], *, skip_if: Path | None = None) -> None:
    if skip_if is not None and skip_if.exists():
        print(f"\n=== [SKIP {name}] Already complete: {skip_if} ===", flush=True)
        return
    t0 = time.time()
    print(f"\n==================== [{name}] START ====================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    r = subprocess.run(cmd, env=env)
    dt = time.time() - t0
    print(f"==================== [{name}] EXIT={r.returncode} ({dt/60:.1f} min) ====================", flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"Step {name} failed with exit code {r.returncode}")
    sync_to_drive(name)


def main() -> None:
    t_all = time.time()
    REC.mkdir(parents=True, exist_ok=True)
    ADAPT.mkdir(parents=True, exist_ok=True)

    # Check hot-updated E_stem_10choice_phd.json if uploaded later to /content/
    hot_stem = Path("/content/E_stem_10choice_phd.json")
    if hot_stem.exists():
        shutil.copy2(hot_stem, BT / "E_stem_10choice_phd.json")
        print(f"[HOT UPDATE] Copied latest {hot_stem} into {BT}", flush=True)

    # 1. Train E_math_think (9B)
    run_step(
        "TRAIN_E_MATH_THINK_9B",
        [
            sys.executable, str(EXP / "train_crown_thinking.py"),
            "--expert", "E_math",
            "--bundle", str(DATA / "E_math_bundle.json"),
            "--sources-dir", str(DATA),
            "--baseten-dir", str(BT),
            "--model", "Qwen/Qwen3.5-9B",
            "--out-dir", str(ADAPT),
            "--lora-r", "64",
            "--sft-lr", "3e-5",
            "--sft-samples", "600",
            "--min-sft-len", "900",
            "--max-seq-len", "4096",
            "--rlvr-steps", "24",
            "--rlvr-group", "6",
            "--rlvr-max-new", "3584",
        ],
        skip_if=ADAPT / "E_math_think" / "rlvr_metrics.json",
    )

    # 2. Train E_code_think (9B)
    run_step(
        "TRAIN_E_CODE_THINK_9B",
        [
            sys.executable, str(EXP / "train_crown_thinking.py"),
            "--expert", "E_code",
            "--bundle", str(DATA / "E_code_bundle.json"),
            "--sources-dir", str(DATA),
            "--baseten-dir", str(BT),
            "--model", "Qwen/Qwen3.5-9B",
            "--out-dir", str(ADAPT),
            "--lora-r", "64",
            "--sft-lr", "3e-5",
            "--sft-samples", "600",
            "--min-sft-len", "900",
            "--max-seq-len", "4096",
            "--rlvr-steps", "24",
            "--rlvr-group", "6",
            "--rlvr-max-new", "3584",
        ],
        skip_if=ADAPT / "E_code_think" / "rlvr_metrics.json",
    )

    # Re-check if 250/250 E_stem_10choice_phd.json was hot-uploaded while math/code trained!
    if hot_stem.exists():
        shutil.copy2(hot_stem, BT / "E_stem_10choice_phd.json")
        print(f"[HOT UPDATE] Refreshed {BT / 'E_stem_10choice_phd.json'} before E_stem_think!", flush=True)

    # 3. Train E_stem_think (9B) on 2-teacher unanimous PhD 10-choice STEM!
    run_step(
        "TRAIN_E_STEM_THINK_9B",
        [
            sys.executable, str(EXP / "train_crown_thinking.py"),
            "--expert", "E_stem",
            "--bundle", str(DATA / "E_stem_bundle.json"),
            "--sources-dir", str(DATA),
            "--baseten-dir", str(BT),
            "--model", "Qwen/Qwen3.5-9B",
            "--out-dir", str(ADAPT),
            "--lora-r", "64",
            "--sft-lr", "3e-5",
            "--sft-samples", "200",
            "--min-sft-len", "250",
            "--max-seq-len", "4096",
            "--rlvr-steps", "24",
            "--rlvr-group", "6",
            "--rlvr-max-new", "3584",
        ],
        skip_if=ADAPT / "E_stem_think" / "rlvr_metrics.json",
    )

    # 4. Full Decisive Anti-Cheat Qwen3.5-9B Layer 2c Crown Evaluation!
    run_step(
        "EVAL_CROWN_9B_FULL",
        [
            sys.executable, str(EXP / "eval_crown_suite.py"),
            "--model", "Qwen/Qwen3.5-9B",
            "--data-root", str(DATA),
            "--adapters-root", str(ADAPT),
            "--baseten-dir", str(BT),
            "--receipt", str(REC / "layer2c_crown_9b_blackwell_receipt.json"),
            "--suites", "lcb_5arm,lcb_long_cd,composite_2spec,mmlu_stem,aime24,aime25,math500",
            "--k-branches", "6",
            "--code-attempts", "4",
            "--max-new-tokens", "4096",
            "--eval-math500-n", "50",
            "--eval-stem-n", "60",
            "--eval-lcb-n", "40",
            "--eval-long-cd-n", "10",
            "--stock-fair-8k",
        ],
    )

    # Stage 2 Paired 27B/35B-A3B baselines are OPT-IN (`--run-stage2` or RUN_STAGE2=1) so Minsky-9B runs first!
    if "--run-stage2" not in sys.argv and os.environ.get("RUN_STAGE2", "0") != "1":
        print(f"\n[MINSKY-9B COMPLETE] Skipping Stage 2 (27B/35B-A3B) per user request. Total wall={(time.time()-t_all)/60:.1f} min.", flush=True)
        return

    # 5A. Paired Head-to-Head Baseline: Qwen/Qwen3.5-27B (BF16 ~54 GB on 102 GB Blackwell!)
    clear_hf_model_cache("Qwen/Qwen3.5-9B")
    run_step(
        "EVAL_PAIRED_QWEN35_27B",
        [
            sys.executable, str(EXP / "eval_crown_suite.py"),
            "--model", "Qwen/Qwen3.5-27B",
            "--data-root", str(DATA),
            "--adapters-root", str(ADAPT),
            "--baseten-dir", str(BT),
            "--receipt", str(REC / "paired_baseline_qwen35_27b_receipt.json"),
            "--suites", "lcb_5arm,composite_2spec,mmlu_stem,aime24,aime25,math500",
            "--k-branches", "1",
            "--code-attempts", "4",
            "--max-new-tokens", "4096",
            "--eval-math500-n", "50",
            "--eval-stem-n", "60",
            "--eval-lcb-n", "40",
            "--stock-only",
        ],
    )

    # 5B. Paired Head-to-Head Baseline: Qwen/Qwen3.5-35B-A3B (BF16 ~70 GB on 102 GB Blackwell!)
    clear_hf_model_cache("Qwen/Qwen3.5-27B")
    run_step(
        "EVAL_PAIRED_QWEN35_35B_A3B",
        [
            sys.executable, str(EXP / "eval_crown_suite.py"),
            "--model", "Qwen/Qwen3.5-35B-A3B",
            "--data-root", str(DATA),
            "--adapters-root", str(ADAPT),
            "--baseten-dir", str(BT),
            "--receipt", str(REC / "paired_baseline_qwen35_35b_a3b_receipt.json"),
            "--suites", "lcb_5arm,composite_2spec,mmlu_stem,aime24,aime25,math500",
            "--k-branches", "1",
            "--code-attempts", "4",
            "--max-new-tokens", "4096",
            "--eval-math500-n", "50",
            "--eval-stem-n", "60",
            "--eval-lcb-n", "40",
            "--stock-only",
        ],
    )

    print(f"\nALL BLACKWELL G4 CROWN + 27B/35B-A3B SHOWDOWN COMPLETE in {(time.time()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
