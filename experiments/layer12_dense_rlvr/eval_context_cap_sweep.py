#!/usr/bin/env python3
"""eval_context_cap_sweep.py (v3) — Steelmanned Flat-SFT vs. Minsky-v3 Context-Cap Ladder (2K -> 128K)
& Anti-Cheat Random-Depth Buried-Needle 50K / 98K / 191K Virtual-Context Ablation.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel

WORK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK_DIR))

from colab_driver import load_hf_model_and_tokenizer
from minsky_isa import DEFAULT_PAGE_CHARS, slice_file_page
from train_layer2a import evaluate_arm


def _extract_heldout_bodies(base_q2_items: list[dict[str, Any]]) -> list[str]:
    file_pool: list[str] = []
    seen = set()
    for it in base_q2_items:
        for _fn, body in (it.get("task_env") or {}).get("files", {}).items():
            # Remove any MODULE RECORD blocks so fresh needles are buried cleanly
            clean = str(body)
            if "/* === END MODULE RECORD === */" in clean:
                parts = clean.split("/* === END MODULE RECORD === */")
                clean = "\n".join(p.split("/* === MODULE RECORD:")[0] for p in parts).strip()
            h = hash(clean[:400])
            if len(clean) >= 400 and h not in seen:
                seen.add(h)
                file_pool.append(clean)
    assert len(file_pool) >= 8, f"Not enough held-out source files ({len(file_pool)})"
    return file_pool


def build_q2_long_buried_items(
    base_q2_items: list[dict[str, Any]],
    *,
    n_files: int,
    n_pages_per_file: int,
    n_tasks: int,
    label: str,
    page_chars: int = DEFAULT_PAGE_CHARS,
    seed: int = 20261216,
) -> list[dict[str, Any]]:
    """Build unseen-repo multi-page tasks (~50K / ~98K / ~191K virtual tokens) where each file's
    MODULE RECORD (UPSTREAM_MODULE + BUILD_SIGNATURE) is buried at a RANDOM page depth (anti-cheat!).
    Both Flat-SFT and Minsky-v3 get the exact same `<read_file name="X" page="P"/>` tool.
    """
    rng = random.Random(seed + n_files * 31 + n_pages_per_file * 101)
    pool = _extract_heldout_bodies(base_q2_items)
    out_items: list[dict[str, Any]] = []

    for t in range(n_tasks):
        mod_ids, fnames = [], []
        for idx in range(n_files):
            letter = chr(ord("a") + (idx % 26))
            suffix = "" if idx < 26 else "2"
            mod_ids.append(f"MOD_{letter.upper()}{suffix}{idx:02d}")
            fnames.append(f"mod_{letter}{suffix}{idx:02d}.c")

        perm = list(range(n_files))
        rng.shuffle(perm)
        upstream_of = {perm[i]: perm[(i + 1) % n_files] for i in range(n_files)}
        sigs = [f"SIG-{rng.randint(1000,9999)}-{rng.choice(['AX','BF','CQ','DK','EZ','MN','LU','VH'])}" for _ in range(n_files)]

        files_map: dict[str, str] = {}
        depths: list[float] = []
        for idx in range(n_files):
            up_id = mod_ids[upstream_of[idx]]
            port = rng.randint(2000, 9000)
            wt = rng.randint(11, 97)
            needle_block = (
                f"/* === MODULE RECORD: {mod_ids[idx]} ({fnames[idx]}) === */\n"
                f'#define MODULE_ID "{mod_ids[idx]}"\n'
                f'#define UPSTREAM_MODULE "{up_id}"\n'
                f"#define BASE_PORT {port}\n"
                f"#define ROUTE_WEIGHT {wt}\n"
                f'#define BUILD_SIGNATURE "{sigs[idx]}"\n'
                f"/* === END MODULE RECORD === */\n"
            )
            sections = []
            for k in range(n_pages_per_file):
                chunk = pool[(t * 17 + idx * 7 + k) % len(pool)]
                sections.append(f"/* --- section {k+1}/{n_pages_per_file} ({fnames[idx]}) --- */\n" + chunk[:1500])
            # Bury needle at random page depth across [0 .. n_pages_per_file-1]!
            target_sec = rng.randint(0, n_pages_per_file - 1)
            sec_lines = sections[target_sec].splitlines()
            ins_at = rng.randint(1, max(1, len(sec_lines) - 1))
            sec_lines.insert(ins_at, "\n" + needle_block)
            sections[target_sec] = "\n".join(sec_lines)
            full_txt = "\n\n".join(sections)
            files_map[fnames[idx]] = full_txt
            depths.append(round(full_txt.find(sigs[idx]) / max(1, len(full_txt)), 3))

        root_i = rng.randint(0, n_files - 1)
        hop1_i = upstream_of[root_i]
        hop2_i = upstream_of[hop1_i]
        prompt = (
            f'Repository files available via <read_file name="..." page="P"/>: [{", ".join(fnames)}].\n'
            f"Starting at module {mod_ids[root_i]}, follow UPSTREAM_MODULE twice (root -> hop1 -> hop2). "
            f"First map all module dependencies in the repository (scanning pages as needed to locate each MODULE RECORD), "
            f"then retrieve the exact BUILD_SIGNATURE of the hop2 module."
        )
        out_items.append(
            {
                "id": f"{label}_{t}",
                "quadrant": "Q2",
                "prompt": prompt,
                "gold": sigs[hop2_i],
                "answer_type": "str",
                "needle_depths": depths,
                "flat_kv_est": sum(len(v) for v in files_map.values()) // 4,
                "task_env": {"files": files_map, "page_chars": page_chars},
            }
        )
    return out_items


def _run_arm_safe(
    peft_model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    arm: str,  # "flat_sft" | "flat_stock" | "minsky"
    cap: int,
    max_new: int,
) -> dict[str, Any]:
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    try:
        if arm == "minsky":
            peft_model.set_adapter("default")
            res = evaluate_arm(
                peft_model, tok, items, mode="minsky",
                max_new_tokens=max_new, max_ops=512, working_kv_cap=cap,
                snap_fmt="hybrid_q8", step_by_step_inject=False,
            )
        elif arm == "flat_sft":
            peft_model.set_adapter("flat_sft")
            res = evaluate_arm(
                peft_model, tok, items, mode="flat_kv_cap",
                max_new_tokens=max_new, max_ops=512, working_kv_cap=cap,
                step_by_step_inject=False,
            )
        else:
            with peft_model.disable_adapter():
                res = evaluate_arm(
                    peft_model, tok, items, mode="flat_kv_cap",
                    max_new_tokens=max_new, max_ops=512, working_kv_cap=cap,
                    step_by_step_inject=False,
                )
        if torch.cuda.is_available():
            res["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        return res
    except torch.cuda.OutOfMemoryError as exc:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "mode": arm, "n": len(items), "acc": 0.0, "trunc_rate": 1.0,
            "mean_peak_kv": cap, "mean_final_kv": cap, "mean_wall_s": 0.0,
            "oom": True, "error": str(exc)[:200], "op_totals": {}, "items": [],
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--adapter-dir", default="/content/minsky_runs_v3/full_run/grpo_lora")
    ap.add_argument("--flat-sft-dir", default="/content/minsky_runs_v3/full_run/flat_sft_lora")
    ap.add_argument("--dataset", default="/content/minsky_l12/layer2a_bundle_v3.json")
    ap.add_argument("--out", default="/content/minsky_runs_v3/context_cap_sweep_v3_128k_receipt.json")
    ap.add_argument("--n-sweep-a", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    payload = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    eval_suites = payload["eval_suites"]

    model, tok = load_hf_model_and_tokenizer(args.model, dtype_str="bfloat16")
    peft_model = PeftModel.from_pretrained(model, args.adapter_dir, is_trainable=False)
    has_flat_sft = bool(args.flat_sft_dir and Path(args.flat_sft_dir).exists())
    if has_flat_sft:
        peft_model.load_adapter(args.flat_sft_dir, adapter_name="flat_sft", is_trainable=False)
    peft_model.eval()
    flat_arm = "flat_sft" if has_flat_sft else "flat_stock"
    print(f"[SWEEP-V3] Comparing {flat_arm} vs Minsky-v3 across 2K -> 128K", flush=True)

    # Sweep A: Matched working-KV cap ladder on multi-page buried-needle repos & 4x OOD Q1!
    caps_a = [2048, 4096, 8192, 16384, 32768, 131072]
    sweep_a: dict[str, Any] = {}
    for sname in ("q2_real_repo_multipage_load", "q1_reg_ood_4x"):
        sub = eval_suites[sname][: args.n_sweep_a]
        sweep_a[sname] = {}
        for cap in caps_a:
            print(f"[SWEEP-A] {sname} cap={cap} (n={len(sub)})...", flush=True)
            flat_r = _run_arm_safe(peft_model, tok, sub, arm=flat_arm, cap=cap, max_new=2560)
            minsky_r = _run_arm_safe(peft_model, tok, sub, arm="minsky", cap=cap, max_new=2560)
            sweep_a[sname][str(cap)] = {flat_arm: flat_r, "minsky": minsky_r}
            print(
                f"[SWEEP-A] {sname:28s} cap={cap:6d} | "
                f"{flat_arm}={flat_r['acc']*100:5.1f}% (tr={flat_r['trunc_rate']*100:3.0f}%, kv={flat_r['mean_peak_kv']:6.0f}, {flat_r['mean_wall_s']:5.1f}s) | "
                f"Minsky={minsky_r['acc']*100:5.1f}% (tr={minsky_r['trunc_rate']*100:3.0f}%, kv={minsky_r['mean_peak_kv']:6.0f}, vram={minsky_r.get('peak_vram_mib',0):.0f}M, {minsky_r['mean_wall_s']:5.1f}s, ops={minsky_r['op_totals']})",
                flush=True,
            )

    # Sweep B: True Long-Context Buried-Needle Scale-Out (~50K, ~100K, ~190K virtual tokens!)
    base_q2_eval = eval_suites["q2_real_repo_multipage_load"] + eval_suites["q2_real_repo_selective_load"]
    scales = [
        ("q2_50k_buried", 12, 8, 3, [4096, 8192, 16384, 32768, 131072]),
        ("q2_100k_buried", 16, 12, 3, [4096, 8192, 16384, 65536, 131072]),
        ("q2_190k_buried", 20, 18, 2, [4096, 8192, 32768, 131072]),
    ]
    sweep_b: dict[str, Any] = {}
    for label, n_files, np_pf, n_tasks, caps_b in scales:
        xl_items = build_q2_long_buried_items(
            base_q2_eval, n_files=n_files, n_pages_per_file=np_pf, n_tasks=n_tasks, label=label
        )
        exact_virt_toks = [
            sum(len(tok.encode(v, add_special_tokens=False)) for v in x["task_env"]["files"].values())
            for x in xl_items
        ]
        virt_avg = round(sum(exact_virt_toks) / len(exact_virt_toks), 1)
        all_d = [d for x in xl_items for d in x["needle_depths"]]
        sweep_b[label] = {
            "n_files": n_files,
            "pages_per_file": np_pf,
            "mean_exact_virtual_tokens": virt_avg,
            "needle_depth_range": [min(all_d), max(all_d)],
            "caps": {},
        }
        for cap in caps_b:
            print(f"[SWEEP-B] {label} (exact ~{virt_avg:.0f} virt toks, depths={min(all_d):.2f}..{max(all_d):.2f}) cap={cap}...", flush=True)
            flat_r = _run_arm_safe(peft_model, tok, xl_items, arm=flat_arm, cap=cap, max_new=3584)
            minsky_r = _run_arm_safe(peft_model, tok, xl_items, arm="minsky", cap=cap, max_new=3584)
            sweep_b[label]["caps"][str(cap)] = {flat_arm: flat_r, "minsky": minsky_r}
            print(
                f"[SWEEP-B] {label:16s} cap={cap:6d} (~{virt_avg:6.0f} virt) | "
                f"{flat_arm}={flat_r['acc']*100:5.1f}% (tr={flat_r['trunc_rate']*100:3.0f}%, kv={flat_r['mean_peak_kv']:6.0f}, {flat_r['mean_wall_s']:5.1f}s) | "
                f"Minsky={minsky_r['acc']*100:5.1f}% (tr={minsky_r['trunc_rate']*100:3.0f}%, kv={minsky_r['mean_peak_kv']:6.0f}, vram={minsky_r.get('peak_vram_mib',0):.0f}M, {minsky_r['mean_wall_s']:5.1f}s, ops={minsky_r['op_totals']})",
                flush=True,
            )
            Path(args.out).write_text(
                json.dumps(
                    {
                        "model_id": args.model,
                        "adapter_dir": args.adapter_dir,
                        "flat_sft_dir": args.flat_sft_dir if has_flat_sft else None,
                        "sweep_a_caps": caps_a,
                        "sweep_a": sweep_a,
                        "sweep_b": sweep_b,
                        "wall_s": round(time.time() - t0, 2),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    print(f"\n[CONTEXT CAP SWEEP V3 128K SAVED] {args.out} (wall_s={round(time.time() - t0, 2)})", flush=True)


if __name__ == "__main__":
    main()
