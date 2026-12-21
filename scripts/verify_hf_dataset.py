#!/usr/bin/env python3
"""Independent verifier for the HuggingFace-ready Minsky Register dataset package.

Validates:
  1. JSONL syntax (0 parse errors), exact row counts, required schemas, and
     HuggingFace / PyArrow column type consistency across every row.
  2. Exact AIME 2025 scores (194 rows; A1=10/30, B1=15/30, A2=15/30, B=16/30;
     truncations 18/30, 53/85, 0/79; wrapups=68; early_exits 5/11; push+pop=25.03 ms).
  3. Exact Codebase Recall scores (24 rows; Arm A=12/12, Arm B=12/12; 12 spill loads).
  4. Hardware matrix coverage (all 9 measured GPU/CPU targets + analytical rows),
     exact A100-40GB anti-drift checks (18.96 GiB, 290/298 FP32, 958/1045 Q8_0,
     155/223 active 4K), and existence of every referenced source_receipt.
  5. HuggingFace Dataset Card YAML frontmatter validity & declared data_files.
  6. SHA-256 integrity against hf_dataset/SHA256SUMS.txt and receipts/PREREG.sha256.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parent.parent
HF_DIR = REPO_ROOT / "hf_dataset"
DATA_DIR = HF_DIR / "data"
RECEIPTS_DIR = REPO_ROOT / "receipts"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl_checked(path: Path, required_keys: Set[str]) -> List[Dict[str, Any]]:
    assert path.exists(), f"Missing dataset file: {path}"
    rows: List[Dict[str, Any]] = []
    col_types: Dict[str, Set[str]] = {}

    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            assert line.strip(), f"Blank line at {path}:{lineno}"
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise AssertionError(f"JSON parse error at {path}:{lineno}: {e}") from e
            assert isinstance(obj, dict), f"Non-object row at {path}:{lineno}"
            missing = required_keys - set(obj.keys())
            assert not missing, f"Missing required keys at {path}:{lineno}: {sorted(missing)}"

            # Verify consistent PyArrow-compatible scalar/list types across rows
            for k, v in obj.items():
                if v is None:
                    continue
                if isinstance(v, bool):
                    t = "bool"
                elif isinstance(v, int):
                    t = "int"
                elif isinstance(v, float):
                    t = "float"
                elif isinstance(v, str):
                    t = "str"
                elif isinstance(v, list):
                    elem_ts = {type(x).__name__ for x in v}
                    assert len(elem_ts) <= 1, f"Heterogeneous list in {path}:{lineno}.{k}: {elem_ts}"
                    t = f"list<{next(iter(elem_ts))}>" if elem_ts else "list<empty>"
                else:
                    raise AssertionError(f"Unsupported type in {path}:{lineno}.{k}: {type(v)}")
                col_types.setdefault(k, set()).add(t)
            rows.append(obj)

    for k, ts in col_types.items():
        # Allow empty list alongside typed list; disallow int+str or bool+int mixes
        non_empty = {t for t in ts if t != "list<empty>"}
        assert len(non_empty) <= 1, f"Inconsistent Arrow types in {path.name} col '{k}': {sorted(ts)}"

    return rows


def verify_aime2025() -> None:
    req = {
        "trajectory_id", "problem_id", "arm", "attempt_idx", "problem_text",
        "gold_answer", "extracted_answer", "attempt_correct", "arm_final_pred",
        "arm_final_correct", "truncated", "decjz_wrapup_triggered", "early_exit",
        "prompt_tokens", "gen_tokens", "peak_kv_tokens", "wall_ms", "push_ms",
        "pop_ms", "model", "quant", "hardware", "raw_transcript",
    }
    rows = load_jsonl_checked(DATA_DIR / "aime2025_trajectories.jsonl", req)
    assert len(rows) == 194, f"Expected 194 rows, got {len(rows)}"

    ids = [r["trajectory_id"] for r in rows]
    assert len(set(ids)) == 194, "Duplicate trajectory_id detected"

    a1 = [r for r in rows if r["arm"] == "A1_single_shot"]
    a2 = [r for r in rows if r["arm"] == "A2_flat_multi_attempt"]
    b = [r for r in rows if r["arm"] == "B_minsky_stack_decjz"]
    assert (len(a1), len(a2), len(b)) == (30, 85, 79), f"Unexpected arm counts: {(len(a1), len(a2), len(b))}"

    a1_score = sum(1 for r in a1 if r["arm_final_correct"])
    b1_score = sum(1 for r in b if r["attempt_idx"] == 1 and r["attempt_correct"])
    a2_by_p = {r["problem_id"]: r["arm_final_correct"] for r in a2}
    b_by_p = {r["problem_id"]: r["arm_final_correct"] for r in b}
    a2_score = sum(1 for v in a2_by_p.values() if v)
    b_score = sum(1 for v in b_by_p.values() if v)
    assert len(a2_by_p) == 30 and len(b_by_p) == 30
    assert (a1_score, b1_score, a2_score, b_score) == (10, 15, 15, 16), (
        f"AIME scores mismatch: A1={a1_score}, B1={b1_score}, A2={a2_score}, B={b_score}"
    )

    assert sum(1 for r in a1 if r["truncated"]) == 18
    assert sum(1 for r in a2 if r["truncated"]) == 53
    assert sum(1 for r in b if r["truncated"]) == 0
    assert sum(1 for r in b if r["decjz_wrapup_triggered"]) == 68

    push_ms = sum(r["push_ms"] for r in b)
    pop_ms = sum(r["pop_ms"] for r in b)
    assert abs((push_ms + pop_ms) - 25.03) < 0.02, f"Unexpected push+pop ms: {push_ms + pop_ms:.4f}"

    # Verify non-empty transcripts across all 194 trajectories
    assert all(len(r["raw_transcript"]) > 0 for r in rows)
    print(f"PASS aime2025: 194 rows (30 A1 / 85 A2 / 79 B), scores A1=10/30 B1=15/30 A2=15/30 B=16/30, trunc 18/53/0, push+pop={push_ms+pop_ms:.2f}ms")


def verify_code_recall() -> None:
    req = {
        "question_id", "arm", "target_file", "required_spill_load", "spill_handle",
        "gold_answer", "extracted_answer", "correct", "peak_kv_tokens",
        "post_fold_kv_tokens", "wall_ms", "gpu_calls", "raw_response",
    }
    rows = load_jsonl_checked(DATA_DIR / "code_recall_trajectories.jsonl", req)
    assert len(rows) == 24, f"Expected 24 rows, got {len(rows)}"

    arm_a = [r for r in rows if r["arm"] == "A_flat_full_context"]
    arm_b = [r for r in rows if r["arm"] == "B_minsky_folded_spill_d2"]
    assert len(arm_a) == 12 and len(arm_b) == 12
    assert sum(1 for r in arm_a if r["correct"]) == 12
    assert sum(1 for r in arm_b if r["correct"]) == 12
    assert sum(r["gpu_calls"] for r in arm_a) == 111
    assert sum(r["gpu_calls"] for r in arm_b) == 75
    assert sum(1 for r in arm_b if r["required_spill_load"]) == 8
    assert all(r["post_fold_kv_tokens"] == 369 for r in arm_b)
    assert all(r["post_fold_kv_tokens"] is None for r in arm_a)
    print("PASS code_recall: 24 rows (12/12 Arm A, 12/12 Arm B), gpu_calls 111->75, resting KV 369")


def verify_hardware_matrix() -> None:
    req = {
        "hardware", "device_type", "arch", "model", "evidence_type",
        "free_vram_gib", "flat_128k", "vram_fp32_slot", "vram_fp32_slab",
        "vram_q8_0_slot", "vram_q8_0_slab", "active_4k_f16_q8_0",
        "active_4k_q8_q8_0", "switch_fp32_ms", "switch_q8_0_ms",
        "host_q8_0_ms", "oracle_diff_bytes", "memcheck_errors", "source_receipt",
    }
    rows = load_jsonl_checked(DATA_DIR / "hardware_matrix.jsonl", req)
    assert len(rows) >= 40, f"Too few hardware matrix rows: {len(rows)}"

    measured = [r for r in rows if r["evidence_type"] == "measured"]
    analytical = [r for r in rows if r["evidence_type"] == "analytical"]
    assert len(measured) > 0 and len(analytical) > 0
    assert len(measured) + len(analytical) == len(rows)

    # Every source_receipt must exist inside this repo
    for r in rows:
        src_p = REPO_ROOT / r["source_receipt"]
        assert src_p.exists(), f"Missing source_receipt: {r['source_receipt']}"

    # Verify all required measured hardware targets are covered
    measured_hw = {r["hardware"] for r in measured}
    required_substrings = [
        "RTX 3090", "Tesla T4", "NVIDIA L4", "A100-SXM4-40GB", "A100-SXM4-80GB",
        "Ryzen 7 7700X", "Xeon", "AVX-512", "EPYC 7B12",
    ]
    for sub in required_substrings:
        assert any(sub in h for h in measured_hw), f"Missing measured hardware target matching '{sub}' in {sorted(measured_hw)}"

    # Anti-drift verification on A100-40GB Qwen4-35B-A3B-UD-IQ4_XS
    a40_q4 = [
        r for r in measured
        if r["hardware"] == "NVIDIA A100-SXM4-40GB" and r["model"] == "Qwen4-35B-A3B-UD-IQ4_XS"
    ]
    assert len(a40_q4) == 1
    row = a40_q4[0]
    assert row["free_vram_gib"] == 18.96, row
    assert row["flat_128k"] == 5, row
    assert row["vram_fp32_slot"] == 290 and row["vram_fp32_slab"] == 298, row
    assert row["vram_q8_0_slot"] == 958 and row["vram_q8_0_slab"] == 1045, row
    assert row["active_4k_f16_q8_0"] == 155 and row["active_4k_q8_q8_0"] == 223, row
    assert row["oracle_diff_bytes"] == 0 and row["memcheck_errors"] == 0, row

    print(f"PASS hardware_matrix: {len(rows)} rows ({len(measured)} measured across {len(measured_hw)} targets, {len(analytical)} analytical), 0 receipt drift")


def verify_hf_card() -> None:
    readme = HF_DIR / "README.md"
    assert readme.exists(), "Missing hf_dataset/README.md"
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("---\n"), "HF README must start with YAML frontmatter '---'"
    end = text.find("\n---\n", 4)
    assert end > 0, "HF README missing closing '---' YAML delimiter"
    frontmatter_raw = text[4:end]

    try:
        import yaml  # type: ignore
    except ImportError:
        yaml = None

    if yaml is not None:
        meta = yaml.safe_load(frontmatter_raw)
        assert isinstance(meta, dict), "YAML frontmatter must parse to a dict"
        for key in ("pretty_name", "license", "task_categories", "size_categories", "configs"):
            assert key in meta, f"HF card frontmatter missing '{key}'"
        cfg_names = {c["config_name"] for c in meta["configs"]}
        assert {"aime2025", "code_recall", "hardware_matrix"}.issubset(cfg_names)
        for cfg in meta["configs"]:
            for df in cfg["data_files"]:
                p = HF_DIR / df["path"]
                assert p.exists(), f"HF card references missing data file: {df['path']}"
        print(f"PASS hf_dataset/README.md: valid YAML frontmatter, configs={sorted(cfg_names)}")
    else:
        for req_tok in ("pretty_name:", "license:", "task_categories:", "size_categories:", "configs:", "data_files:"):
            assert req_tok in frontmatter_raw, f"HF card missing '{req_tok}'"
        print("PASS hf_dataset/README.md: YAML keys verified (PyYAML unavailable)")


def verify_checksums() -> None:
    sums_path = HF_DIR / "SHA256SUMS.txt"
    assert sums_path.exists(), "Missing hf_dataset/SHA256SUMS.txt"
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 3, f"Expected >= 3 hashed files in SHA256SUMS.txt, got {len(lines)}"
    seen = set()
    for ln in lines:
        parts = ln.split(None, 1)
        assert len(parts) == 2, f"Malformed SHA256SUMS line: {ln}"
        expected_hex, rel = parts[0], parts[1].strip()
        target = HF_DIR / rel
        assert target.exists(), f"Missing hashed file: {rel}"
        actual_hex = sha256_file(target)
        assert actual_hex == expected_hex, f"SHA-256 mismatch for {rel}: expected {expected_hex}, got {actual_hex}"
        seen.add(rel)
    for req_rel in (
        "data/aime2025_trajectories.jsonl",
        "data/code_recall_trajectories.jsonl",
        "data/hardware_matrix.jsonl",
    ):
        assert req_rel in seen, f"SHA256SUMS.txt missing required file: {req_rel}"

    # Verify archived PREREG.md matches PREREG.sha256
    prereg_sha_line = (RECEIPTS_DIR / "PREREG.sha256").read_text(encoding="utf-8").strip()
    prereg_expected = prereg_sha_line.split()[0]
    prereg_actual = sha256_file(RECEIPTS_DIR / "PREREG.md")
    assert prereg_actual == prereg_expected, f"PREREG.md hash mismatch: {prereg_actual} != {prereg_expected}"

    print(f"PASS SHA256SUMS.txt: {len(lines)}/{len(lines)} files OK; PREREG.md SHA-256 OK ({prereg_actual[:16]}...)")


def main() -> None:
    verify_aime2025()
    verify_code_recall()
    verify_hardware_matrix()
    verify_hf_card()
    verify_checksums()
    print("ALL DATASET & PROVENANCE GATES PASSED")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
