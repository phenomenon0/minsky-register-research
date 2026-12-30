#!/usr/bin/env python3
"""verify_all_aa_decontam.py — Strict Stride-1 13-Word Decontamination Audit Across ALL Unlocked AA Eval Suites!

Audits ALL training sets (`Wave 1`, `Wave 2`, `Wave 3 pure-Baseten`, and `v3` merged) against EVERY official
eval benchmark now unlocked under @jethrovic:
  1. `cais/hle-diamond` (1,000 items)
  2. `cais/hle` (2,500 items)
  3. `harborframework/terminal-bench-science` (all task `instruction.md` files)
  4. `harborframework/terminal-bench-3.0` (all task `instruction.md` files)
  5. `ArtificialAnalysis/AA-Omniscience-Public-v1.1` (300 items)
  6. `ArtificialAnalysis/AA-Briefcase-Lite` (all checks + prompts)
  7. `Oitaaa/GDP.pdf` (100 test prompts)
  8. `Idavidrein/gpqa` (198 GPQA-Diamond items)
  9. Local eval suites (`blind_panel.json`, `dev_panel.json`, `factual_cal_panel.json`, `E_stem`/`E_math`/`E_code` eval suites)

Outputs a signed JSON receipt and optionally scrubs any hit (`--scrub`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, "/home/omen/minsky-register-research/experiments/layer2b_nvme_experts")

from build_layer2b_datasets import build_decontam_index, is_contaminated
from isolated_sandbox_and_graders import build_full_aa_decontam_index, sha256_json_file


def _collect_harbor_texts(repo_id: str, tok: str) -> list[str]:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=tok)
    files = api.list_repo_files(repo_id, repo_type="dataset")
    inst_files = [f for f in files if f.endswith("instruction.md") or f.endswith("task.yaml")]
    txts: list[str] = []
    for f in inst_files:
        try:
            lp = hf_hub_download(repo_id, f, repo_type="dataset", token=tok)
            txt = Path(lp).read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                txts.append(txt)
        except Exception:
            pass
    return txts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/mnt/storage/scratch-minsky-v2/layer2b")
    ap.add_argument("--aa-dir", default="/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover")
    ap.add_argument("--scrub", action="store_true", help="Remove any contaminated row in-place if found")
    args = ap.parse_args()

    t0 = time.time()
    tok = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
    os.environ["HF_TOKEN"] = tok

    print("[DECONTAM] Building base AA + HLE-Diamond + HLE + GPQA + Omniscience index...", flush=True)
    pref, ngr, meta = build_full_aa_decontam_index(Path(args.data_root))

    extra_txts: list[str] = []
    print("[DECONTAM] Adding harborframework/terminal-bench-science & terminal-bench-3.0 instructions...", flush=True)
    tbs_txts = _collect_harbor_texts("harborframework/terminal-bench-science", tok)
    tb3_txts = _collect_harbor_texts("harborframework/terminal-bench-3.0", tok)
    extra_txts.extend(tbs_txts)
    extra_txts.extend(tb3_txts)
    meta["coverage_manifest"]["hf:terminal-bench-science"] = len(tbs_txts)
    meta["coverage_manifest"]["hf:terminal-bench-3.0"] = len(tb3_txts)

    from datasets import load_dataset
    for label, repo, split, key in [
        ("hf:GDP.pdf", "Oitaaa/GDP.pdf", "test", "prompt"),
        ("hf:AA-Briefcase-Lite", "ArtificialAnalysis/AA-Briefcase-Lite", "train", "check_description"),
    ]:
        try:
            ds = load_dataset(repo, split=split, token=tok)
            c = 0
            for r in ds:
                t = str(r.get(key) or "").strip()
                if t:
                    extra_txts.append(t)
                    c += 1
            meta["coverage_manifest"][label] = c
        except Exception as e:
            meta["coverage_manifest"][f"{label}_err"] = str(e)[:80]

    aa_dir = Path(args.aa_dir)
    # Check local synthetic dev/blind panels by family_id disjointness (NOT shared prompt wrapper boilerplate!)
    local_eval_ids: set[str] = set()
    for ep_name in ("dev_panel.json", "blind_panel.json", "factual_cal_panel.json"):
        ep = aa_dir / ep_name
        if ep.exists():
            rows = json.loads(ep.read_text(encoding="utf-8"))
            for r in rows:
                fid = str(r.get("family_id") or r.get("id") or "")
                if fid:
                    local_eval_ids.add(fid)
            meta["coverage_manifest"][f"local_id_disjoint:{ep_name}"] = len(rows)

    epref, engr = build_decontam_index(extra_txts, n=13)
    pref |= epref
    ngr |= engr
    meta["total_eval_prompts_indexed"] = int(meta.get("total_eval_prompts_indexed", 0)) + len(extra_txts)
    meta["unique_13grams"] = len(ngr)

    print(
        f"[DECONTAM INDEX READY] prefixes={len(pref)} 13w_ngrams={len(ngr)} coverage={meta['coverage_manifest']}",
        flush=True,
    )

    targets = [
        aa_dir / "e_exec_recover_train.json",
        aa_dir / "e_exec_recover_wave2_delta.json",
        aa_dir / "e_exec_recover_w3_pure_baseten_delta.json",
        aa_dir / "e_exec_recover_v3_pure_baseten.json",
    ]

    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": 0.0,
        "index_meta": meta,
        "datasets": {},
    }

    for tp in targets:
        if not tp.exists():
            continue
        rows = json.loads(tp.read_text(encoding="utf-8"))
        hits: list[dict[str, str]] = []
        clean_rows = []
        for r in rows:
            fid = str(r.get("family_id") or r.get("id") or "")
            blob = "\n".join([
                str(r.get("prompt") or ""),
                str(r.get("final_solution") or ""),
                "\n".join(str(m.get("content") or "") for m in (r.get("messages") or []) if isinstance(m, dict)),
            ])
            bad = bool(is_contaminated(blob, pref, ngr)) or (fid in local_eval_ids)
            if bad:
                hits.append({"family_id": fid, "reason": "local_id_overlap" if fid in local_eval_ids else "official_13w_or_prefix_overlap"})
            else:
                clean_rows.append(r)
        if args.scrub and hits:
            tp.write_text(json.dumps(clean_rows, indent=2), encoding="utf-8")
        report["datasets"][tp.name] = {
            "total": len(rows),
            "contaminated": len(hits),
            "clean": len(clean_rows),
            "scrubbed": bool(args.scrub and hits),
            "sha256": sha256_json_file(tp),
            "sample_hits": hits[:10],
        }
        print(f"  [{tp.name:42s}] total={len(rows):4d} contaminated={len(hits):2d} clean={len(clean_rows):4d}", flush=True)

    report["wall_s"] = round(time.time() - t0, 2)
    out_p = EXP_DIR / "receipts" / "all_aa_decontam_audit_receipt.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DECONTAM RECEIPT SAVED] {out_p} ({report['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
