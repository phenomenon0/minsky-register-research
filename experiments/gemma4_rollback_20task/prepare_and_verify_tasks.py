#!/usr/bin/env python3
"""prepare_and_verify_tasks.py — Download, pull, and base-verify official Terminal-Bench 2.1 tasks.

CPU-ONLY Phase A script:
  - Downloads instruction.md, task.toml, and tests/ (STRICTLY EXCLUDING solution/)
    from official `harborframework/terminal-bench-2.1` on HuggingFace.
  - Pulls each task's official prebuilt container image via rootless `podman`.
  - Boots an isolated container, probes shell readiness, and runs the official
    `bash /tests/test.sh` on the unmodified base container to prove FAIL-ON-BASE (`reward == 0`).
  - Runs 13-word overlap decontamination check against prior Minsky training corpora.
  - Emits `tasks_20_manifest.json` (and SHA-256) + `results/base_verify_receipt.json`
    for the verified 20/20 suite BEFORE any LLM execution.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

EXP_DIR = Path("/home/omen/minsky-register-research/experiments/gemma4_rollback_20task")
TASKS_DIR = EXP_DIR / "tasks_cache"
RESULTS_DIR = EXP_DIR / "results"
DATASET_REPO = "harborframework/terminal-bench-2.1"

# 24 objectively pre-screened CPU-only, text-only, diverse single-container TB-2.1 candidates
# (ordered by primary 20 target + 4 backup slots in case any image/verifier fails rootless podman)
CANDIDATES = [
    # Core 20 across 8 diverse domains (software-engineering, debugging, security,
    # system-administration, data-processing, file-operations, scientific-computing, mathematics)
    "fix-git",                     # 1. software-engineering (easy, 5m)
    "prove-plus-comm",             # 2. software-engineering / formal Coq (easy, 5m)
    "cobol-modernization",         # 3. software-engineering / COBOL->Py (easy, 20m)
    "overfull-hbox",               # 4. debugging / LaTeX (easy, 60m)
    "crack-7z-hash",               # 5. security / 7z recovery (medium, 5m)
    "raman-fitting",               # 6. scientific-computing / curve fit (medium, 5m)
    "constraints-scheduling",      # 7. personal-assistant / CSP solver (medium, 15m)
    "polyglot-c-py",               # 8. software-engineering / C+Py (medium, 20m)
    "vulnerable-secret",           # 9. security / binary RE (medium, 20m)
    "openssl-selfsigned-cert",     # 10. security / TLS/OpenSSL (medium, 20m)
    "merge-diff-arc-agi-task",     # 11. debugging / git merge + Py (medium, 20m)
    "nginx-request-logging",       # 12. system-administration / nginx (medium, 20m)
    "git-leak-recovery",           # 13. software-engineering / git forensics (medium, 30m)
    "extract-elf",                 # 14. file-operations / Node ELF parser (medium, 30m)
    "sanitize-git-repo",           # 15. security / repo sanitization (medium, 30m)
    "custom-memory-heap-crash",    # 16. debugging / C++ Release heap bug (medium, 30m)
    "multi-source-data-merger",    # 17. data-processing / JSON+CSV+Parquet (medium, 30m)
    "db-wal-recovery",             # 18. file-operations / SQLite WAL (medium, 45m)
    "regex-log",                   # 19. data-processing / regex logs (medium, 45m)
    "largest-eigenval",            # 20. mathematics / NumPy linear alg (medium, 60m)
    # 4 deterministic backups if any of the first 20 fails podman boot/verify
    "sqlite-db-truncate",          # B1. debugging / SQLite binary recovery (medium, 60m)
    "log-summary-date-ranges",     # B2. data-processing / dated logs (medium, 75m)
    "kv-store-grpc",               # B3. software-engineering / gRPC (medium, 15m)
    "query-optimize",              # B4. data-science / SQLite SQL perf (medium, 60m)
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def download_task_files(api: HfApi, all_files: list[str], name: str, tok: str) -> dict[str, Any]:
    pfx = f"tasks/{name}/"
    tfiles = [f for f in all_files if f.startswith(pfx)]
    tdir = TASKS_DIR / name
    tdir.mkdir(parents=True, exist_ok=True)
    saved = []
    for rf in tfiles:
        rel = rf[len(pfx):]
        # STRICT anti-leakage guard: NEVER download solution/ or authoring/
        if rel.startswith("solution/") or rel.startswith("authoring/") or "/solution/" in rf:
            continue
        if rel not in ("instruction.md", "task.toml") and not rel.startswith("tests/"):
            continue
        lp = hf_hub_download(DATASET_REPO, rf, repo_type="dataset", token=tok)
        dst = tdir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lp, dst)
        saved.append(rel)

    td = tomllib.loads((tdir / "task.toml").read_text(encoding="utf-8"))
    inst = (tdir / "instruction.md").read_text(encoding="utf-8")
    md = td.get("metadata", {})
    env = td.get("environment", {})
    ver = td.get("verifier", {})
    img = env.get("docker_image", "")
    if img and "/" in img and not img.startswith(("docker.io/", "ghcr.io/", "quay.io/", "localhost/")):
        img_ref = f"docker.io/{img}"
    else:
        img_ref = img

    return {
        "name": name,
        "dataset": DATASET_REPO,
        "difficulty": md.get("difficulty", ""),
        "category": md.get("category", ""),
        "expert_time_estimate_min": md.get("expert_time_estimate_min"),
        "docker_image": img_ref,
        "verifier_timeout_sec": float(ver.get("timeout_sec", 900.0)),
        "instruction_chars": len(inst),
        "instruction_sha256": _sha256_bytes(inst.encode("utf-8")),
        "task_dir": str(tdir),
        "tests_dir": str(tdir / "tests"),
        "files_saved": sorted(saved),
    }


def pull_and_base_verify(meta: dict[str, Any]) -> dict[str, Any]:
    name = meta["name"]
    img = meta["docker_image"]
    t0 = time.time()
    res = dict(meta)

    # 1. Pull image
    p_pull = subprocess.run(
        ["podman", "pull", "-q", img],
        capture_output=True, text=True, timeout=240,
    )
    pull_s = round(time.time() - t0, 2)
    res["pull_s"] = pull_s
    if p_pull.returncode != 0:
        res["status"] = "PULL_FAIL"
        res["error"] = (p_pull.stderr or p_pull.stdout)[-400:]
        return res

    # Inspect image digest + size + workdir
    p_ins = subprocess.run(
        ["podman", "image", "inspect", "--format", "{{.Id}}|{{.Size}}|{{.Config.WorkingDir}}", img],
        capture_output=True, text=True, timeout=30,
    )
    if p_ins.returncode == 0 and "|" in p_ins.stdout:
        parts = p_ins.stdout.strip().split("|")
        res["image_id"] = parts[0]
        res["image_size_mb"] = round(int(parts[1]) / (1024 * 1024), 1)
        res["workdir"] = parts[2] if len(parts) > 2 else ""

    # 2. Shell boot probe
    p_probe = subprocess.run(
        ["podman", "run", "--rm", img, "bash", "-lc", "pwd && ls -la | head -n 5"],
        capture_output=True, text=True, timeout=30,
    )
    if p_probe.returncode != 0:
        res["status"] = "BOOT_FAIL"
        res["error"] = (p_probe.stderr or p_probe.stdout)[-400:]
        return res
    res["boot_probe_ok"] = True
    res["probe_pwd"] = p_probe.stdout.splitlines()[0].strip() if p_probe.stdout.splitlines() else ""

    # 3. Base fail-on-base verification via official /tests/test.sh
    log_dir = RESULTS_DIR / "base_verify_logs" / name
    shutil.rmtree(log_dir, ignore_errors=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    t_v0 = time.time()
    try:
        p_ver = subprocess.run(
            [
                "podman", "run", "--rm",
                "-v", f"{meta['tests_dir']}:/tests:ro,Z",
                "-v", f"{log_dir}:/logs/verifier:rw,Z",
                img,
                "bash", "/tests/test.sh",
            ],
            capture_output=True, text=True, timeout=180,
        )
        ver_s = round(time.time() - t_v0, 2)
        ver_out = (p_ver.stdout or "") + "\n" + (p_ver.stderr or "")
        (log_dir / "base_test.log").write_text(ver_out, encoding="utf-8", errors="ignore")
        reward_p = log_dir / "reward.txt"
        reward_raw = reward_p.read_text(encoding="utf-8").strip() if reward_p.exists() else "MISSING"
        res["base_verify_s"] = ver_s
        res["base_reward"] = reward_raw
        res["base_ver_rc"] = p_ver.returncode
        res["base_log_tail"] = "\n".join(ver_out.strip().splitlines()[-8:])
        if reward_raw in ("0", "0.0"):
            res["status"] = "OK_FAIL_ON_BASE"
        else:
            res["status"] = f"UNEXPECTED_BASE_REWARD_{reward_raw}"
    except subprocess.TimeoutExpired:
        res["base_verify_s"] = round(time.time() - t_v0, 2)
        res["status"] = "BASE_VERIFY_TIMEOUT"
        res["base_reward"] = "TIMEOUT"

    return res


def check_decontam_against_prior_training(selected: list[dict[str, Any]]) -> dict[str, Any]:
    """Check 13-word n-gram overlap between our 20 instructions and prior Minsky training sets."""
    def norm_words(txt: str) -> list[str]:
        return re.findall(r"[a-z0-9_]+", txt.lower())

    task_ngrams: dict[str, set[tuple[str, ...]]] = {}
    for t in selected:
        inst = (Path(t["task_dir"]) / "instruction.md").read_text(encoding="utf-8")
        ws = norm_words(inst)
        ng = {tuple(ws[i:i + 13]) for i in range(max(0, len(ws) - 12))}
        task_ngrams[t["name"]] = ng

    train_files = [
        Path("/mnt/storage/scratch-minsky-v2/layer2a_bundle_v2.json"),
        Path("/mnt/storage/scratch-minsky-v2/layer2a_bundle_v3.json"),
        Path("/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/e_exec_recover_train.json"),
        Path("/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/e_exec_recover_v3_pure_baseten.json"),
    ]
    checked = []
    hits = []
    for tf in train_files:
        if not tf.exists():
            continue
        txt = tf.read_text(encoding="utf-8", errors="ignore")
        ws = norm_words(txt)
        tset = {tuple(ws[i:i + 13]) for i in range(max(0, len(ws) - 12))}
        checked.append({"file": str(tf), "words": len(ws), "ngrams_13": len(tset)})
        for name, ng in task_ngrams.items():
            overlap = ng & tset
            if overlap:
                hits.append({"task": name, "train_file": str(tf), "overlap_13grams": len(overlap)})

    return {
        "zero_training_model": True,
        "note": "Model is strictly STOCK Gemma-4 26B-A4B-it Q4_K_XL (ZERO training); audited against prior Minsky corpora for belt-and-suspenders hygiene.",
        "checked_corpora": checked,
        "hits": hits,
        "clean": len(hits) == 0,
    }


def main() -> None:
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tok = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
    api = HfApi(token=tok)
    print(f"[PHASE A] Listing {DATASET_REPO}...", flush=True)
    all_files = api.list_repo_files(DATASET_REPO, repo_type="dataset")

    print(f"[PHASE A] Downloading metadata & tests (excluding solution/) for {len(CANDIDATES)} candidates...", flush=True)
    metas = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(download_task_files, api, all_files, name, tok): name for name in CANDIDATES}
        by_name = {}
        for fut in as_completed(futs):
            m = fut.result()
            by_name[m["name"]] = m
        metas = [by_name[n] for n in CANDIDATES]

    print(f"[PHASE A] Pulling official images & running base fail-on-base verifier via rootless podman (4 workers)...", flush=True)
    results_by_name: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(pull_and_base_verify, m): m["name"] for m in metas}
        for fut in as_completed(futs):
            r = fut.result()
            results_by_name[r["name"]] = r
            print(
                f"  [{r['status']:22s}] {r['name']:28s} pull={r.get('pull_s',0):5.1f}s "
                f"verify={r.get('base_verify_s',0):5.1f}s reward={r.get('base_reward','?')} "
                f"size={r.get('image_size_mb','?')}MB",
                flush=True,
            )

    ordered = [results_by_name[n] for n in CANDIDATES]
    ok_tasks = [r for r in ordered if r["status"] == "OK_FAIL_ON_BASE"]
    print(f"\n[SUMMARY] Verified OK_FAIL_ON_BASE: {len(ok_tasks)}/{len(CANDIDATES)}", flush=True)

    if len(ok_tasks) < 20:
        print(f"ERROR: Only {len(ok_tasks)} tasks passed base verification (need >= 20)!", file=sys.stderr)
        (RESULTS_DIR / "base_verify_receipt.json").write_text(json.dumps(ordered, indent=2), encoding="utf-8")
        sys.exit(1)

    selected_20 = ok_tasks[:20]
    decontam = check_decontam_against_prior_training(selected_20)
    print(f"[DECONTAM] clean={decontam['clean']} hits={len(decontam['hits'])}", flush=True)

    # Save full base verification receipt
    receipt = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": DATASET_REPO,
        "candidates_tested": len(ordered),
        "candidates_ok_fail_on_base": len(ok_tasks),
        "selected_count": len(selected_20),
        "decontam": decontam,
        "all_candidates": ordered,
    }
    (RESULTS_DIR / "base_verify_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    # Save frozen 20-task manifest
    manifest = {
        "schema_version": "1.0",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": DATASET_REPO,
        "selection_rule": "First 20 tasks in pre-registered CPU-only diverse candidate list that pass rootless podman pull, shell boot probe, and official tests/test.sh fail-on-base (reward==0) BEFORE any LLM execution.",
        "n_tasks": len(selected_20),
        "tasks": [
            {
                "idx": i + 1,
                "name": t["name"],
                "dataset": t["dataset"],
                "category": t["category"],
                "difficulty": t["difficulty"],
                "expert_time_estimate_min": t["expert_time_estimate_min"],
                "docker_image": t["docker_image"],
                "image_id": t.get("image_id", ""),
                "image_size_mb": t.get("image_size_mb", 0),
                "workdir": t.get("workdir", ""),
                "probe_pwd": t.get("probe_pwd", ""),
                "instruction_chars": t["instruction_chars"],
                "instruction_sha256": t["instruction_sha256"],
                "base_verify_s": t["base_verify_s"],
                "base_reward": t["base_reward"],
                "task_dir": t["task_dir"],
                "tests_dir": t["tests_dir"],
            }
            for i, t in enumerate(selected_20)
        ],
    }
    manifest_p = EXP_DIR / "tasks_20_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    m_sha = _sha256_file(manifest_p)
    (EXP_DIR / "tasks_20_manifest.sha256").write_text(f"{m_sha}  tasks_20_manifest.json\n", encoding="utf-8")
    print(f"[MANIFEST FROZEN] {manifest_p} sha256={m_sha}", flush=True)


if __name__ == "__main__":
    main()
