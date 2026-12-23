"""tasks_and_verifiers.py — Deterministic Verifiable Q1/Q2/Q3 Task Suites, SFT Generators
(Segment-Exact Multi-Turn Trajectories), and Exact Verifiers for Layer 2a Minsky RLVR.

Quadrants (matching frozen PREREG.md):
  - Q1 (Direct Minsky Registers): Multi-register exact state-machine / counter / loop execution.
       Train N=12..36, ID Eval N=12..36, OOD 4x Eval N=80..180.
  - Q2 (Scoped Frames + Learned <LOAD h>): Multi-file codebase/config dependency recall.
       Q2a: fold files with <minsky_push>/<minsky_pop>, answer without reload.
       Q2b: fold files, then selectively emit <minsky_load h="H"/> for ONE un-summarized field!
       Zero external filename oracle — model tracks handles from <minsky_ret h="H">.
  - Q3 (POP vs COMMIT Reasoning): Hard verifiable multi-step math/number-theory problems
       teaching when to <minsky_pop> a dead-end vs <minsky_commit/> a winning derivation
       (plus optional Baseten DeepSeek-V4.1-Flash verified teacher augmentation, and
       strictly eval-only AIME 2025 from receipts/aime2025_problems.json).
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any

from minsky_isa import (
    CausalSegment,
    DEFAULT_PAGE_CHARS,
    MinskyVM,
    RE_TOOL_CALL,
    SegmentTreeRecorder,
    format_file_content_tag,
    format_recalled_tag,
    format_reg_batch_val_tag,
    format_reg_val_tag,
    format_ret_tag,
    format_tool_obs_tag,
    slice_file_page,
)

MINSKY_SYSTEM_PROMPT = """You are an autonomous reasoning and tool-use agent running on the Minsky Register Runtime.
Available runtime operations (emit verbatim ONLY when helpful; for short/trivial questions or clean 1-step math, answer directly with zero runtime ops):
1. <minsky_push budget="N"/> — checkpoint KV+recurrent state before a noisy page read, tool call, register chunk, or exploratory branch.
2. <minsky_pop>compact summary</minsky_pop> — erase the current branch's scratchpad/page/tool output from active KV, archive it losslessly under handle h, and receive <minsky_ret h="h">compact summary</minsky_ret>. Registers R[3..31] persist across pop unless rollback_regs="1" is set.
3. <minsky_commit/> — permanently keep the current branch in the main context without erasing it (use when a derivation is succeeding).
4. <minsky_load h="H"/> — recall the exact archived text of spill handle H into a nested frame (never reload an already-loaded handle).
5. <minsky_reg>op r v; ...</minsky_reg> (or <minsky_reg op="set|inc|dec|add|sub|mul|mod|get|cmp" r="K" v="V"/>) — execute exact 64-bit integer ops on R[3..31] in 0 GPU FLOPs (e.g. <minsky_reg>set 3 0; add 3 15; inc 4; mul 4 1000; add 4 r3</minsky_reg>).
6. <read_file name="filename" page="P"/> — inspect page P (default 1) of a repository file when a file manifest is provided.
7. <tool_call>{"name": "...", "arguments": {...}}</tool_call> — invoke a provided API tool when tools are supplied.

For final answers to quantitative/code/recall questions, end with:
FINAL_ANSWER: <exact_answer>"""

FLAT_SYSTEM_PROMPT = """You are a precise reasoning and tool-use assistant.
If a file manifest is provided, inspect files page by page via <read_file name="filename" page="P"/> (default page 1).
If API tools are provided, invoke them via <tool_call>{"name": "...", "arguments": {...}}</tool_call>.
For final answers to quantitative/code/recall questions, end with:
FINAL_ANSWER: <exact_answer>"""

RE_FINAL_ANSWER = re.compile(r"FINAL_ANSWER:\s*([^\n\r]+)")


def extract_final_answer(text: str) -> str | None:
    matches = RE_FINAL_ANSWER.findall(text)
    if not matches:
        return None
    ans = matches[-1].strip()
    # Strip trailing punctuation/backticks/boxed wrappers cleanly
    ans = ans.strip("`").strip()
    if ans.startswith("\\boxed{") and ans.endswith("}"):
        ans = ans[7:-1].strip()
    return ans


def _extract_tool_calls(text: str) -> list[dict[str, Any]]:
    calls = []
    for raw in RE_TOOL_CALL.findall(text):
        try:
            obj = json.loads(raw.strip())
            if isinstance(obj, dict) and "name" in obj:
                calls.append({"name": str(obj["name"]), "arguments": obj.get("arguments", {}) or {}})
        except Exception:
            continue
    return calls


def _bfcl_val_match(pred_v: Any, allowed: list[Any]) -> bool:
    for a in allowed:
        if a == "" and pred_v is None:
            return True
        if pred_v == a:
            return True
        try:
            if isinstance(a, (int, float)) and isinstance(pred_v, (int, float)) and abs(float(pred_v) - float(a)) < 1e-6:
                return True
            if str(pred_v).strip().lower() == str(a).strip().lower():
                return True
        except Exception:
            pass
    return False


def verify_answer(pred_text: str, gold: str, answer_type: str = "int", full_transcript: str = "") -> bool:
    blob = full_transcript or pred_text
    if answer_type == "bfcl_irrelevance":
        # Must NOT emit any <tool_call>
        return len(_extract_tool_calls(blob)) == 0 and len(pred_text.strip()) > 0

    if answer_type == "tool_sequence":
        try:
            exp = json.loads(gold)
            got = _extract_tool_calls(blob)
            exp_names = [e["name"] for e in exp]
            got_names = [g["name"] for g in got]
            # Check all required tool names were invoked in valid order (subsequence)
            it = iter(got_names)
            return all(name in it for name in exp_names)
        except Exception:
            return False

    if answer_type == "bfcl_ast":
        try:
            gt_list = json.loads(gold)  # list of {func_name: {param: [allowed_vals...]}}
            got = _extract_tool_calls(blob)
            if len(got) < len(gt_list):
                return False
            used = [False] * len(got)
            for gt_entry in gt_list:
                fname, param_spec = next(iter(gt_entry.items()))
                matched = False
                for idx, call in enumerate(got):
                    if used[idx]:
                        continue
                    cname = call["name"]
                    if cname != fname and cname.split(".")[-1] != fname.split(".")[-1]:
                        continue
                    args = call["arguments"]
                    ok_all = True
                    for pk, allowed in param_spec.items():
                        if pk not in args:
                            if "" in allowed or None in allowed:
                                continue
                            ok_all = False
                            break
                        if not _bfcl_val_match(args[pk], allowed):
                            ok_all = False
                            break
                    if ok_all:
                        used[idx] = True
                        matched = True
                        break
                if not matched:
                    return False
            return True
        except Exception:
            return False

    if answer_type == "bfcl_turn0":
        try:
            gt_calls = json.loads(gold)  # list of strings like "cd(folder='doc')"
            got = _extract_tool_calls(blob)
            exp_names = [re.match(r"([a-zA-Z0-9_\.]+)\(", s.strip()).group(1) for s in gt_calls if "(" in s]
            got_names = [g["name"].split(".")[-1] for g in got]
            it = iter(got_names)
            return len(exp_names) > 0 and all(en.split(".")[-1] in it for en in exp_names)
        except Exception:
            return False

    pred = extract_final_answer(pred_text)
    if pred is None:
        return False
    if answer_type == "int":
        try:
            p_clean = pred.replace(",", "").rstrip(".")
            g_clean = str(gold).replace(",", "").strip()
            return int(p_clean) == int(g_clean)
        except ValueError:
            return False
    return pred.strip().lower() == str(gold).strip().lower()


# =============================================================================
# SFT Segment Builder (Converts Gold Multi-Turn Script -> Exact CausalSegments!)
# =============================================================================
def build_gold_sft_segments(
    tokenizer: Any,
    prompt_text: str,
    actions: list[tuple[str, str]],
    task_env: dict[str, Any] | None = None,
    *,
    system_prompt: str = MINSKY_SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Convert a gold multi-turn script (Minsky or Flat-SFT) into exact CausalSegments for Stage-1 SFT.

    Simulates the EXACT live runtime (`PUSH`/`POP`/`COMMIT`/`LOAD`/`REG`/`REG_BATCH`/`READ_FILE`/`TOOL_CALL`)
    so every SFT segment has 100% identical RoPE positions & GDN context to live rollouts!
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt_text},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            prompt_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if not isinstance(prompt_ids, list):
            prompt_ids = list(prompt_ids["input_ids"])
    else:
        prompt_ids = tokenizer.encode(f"SYSTEM:\n{system_prompt}\nUSER:\n{prompt_text}\nASSISTANT:\n", add_special_tokens=True)

    vm = MinskyVM()
    rec = SegmentTreeRecorder(prompt_ids)
    from minsky_isa import parse_trailing_op

    for role, text in actions:
        if role == "gen":
            ids = tokenizer.encode(text, add_special_tokens=False)
            rec.append_generated(ids, [0.0] * len(ids))
            parsed = parse_trailing_op(text)
            if parsed is not None:
                op = parsed["op"]
                if op == "push":
                    vm.push(saved_pos=len(rec.active_ids), budget=parsed["budget"])
                elif op == "pop":
                    assert vm.depth > 0, f"Invalid gold POP at depth 0 in {text}"
                    next_h = len(vm.spills) + 1
                    ret_str = format_ret_tag(next_h, parsed["summary"])
                    ret_ids = tokenizer.encode(ret_str, add_special_tokens=False)
                    saved_pos = vm.frames[-1].saved_pos
                    evicted_ids = rec.on_pop(saved_pos, vm.depth, ret_ids)
                    evicted_text = tokenizer.decode(evicted_ids, skip_special_tokens=False)
                    vm.pop(evicted_ids, evicted_text, parsed["summary"], rollback_regs=bool(parsed.get("rollback_regs", False)))
                elif op == "commit":
                    assert vm.depth > 0, "Invalid gold COMMIT at depth 0"
                    vm.commit()
                elif op == "load":
                    status, entry = vm.load_spill(parsed["handle"], block_duplicate=True)
                    assert status == "ok" and entry is not None, f"Invalid gold LOAD handle {parsed['handle']} ({status})"
                    vm.push(saved_pos=len(rec.active_ids), budget=512)
                    rec_str = format_recalled_tag(parsed["handle"], entry.text)
                    rec.append_injected(tokenizer.encode(rec_str, add_special_tokens=False))
                elif op == "read_file":
                    fname = parsed["name"]
                    req_page = int(parsed.get("page", 1))
                    body = (task_env or {}).get("files", {}).get(fname, "")
                    assert body, f"Missing file {fname} in task_env"
                    page_chars = int((task_env or {}).get("page_chars", DEFAULT_PAGE_CHARS))
                    ptxt, cp, tp = slice_file_page(str(body), page=req_page, page_chars=page_chars)
                    assert ptxt, f"Out-of-range gold page {req_page}/{tp} for {fname}"
                    rec.append_injected(
                        tokenizer.encode(format_file_content_tag(fname, ptxt, page=cp, total_pages=tp), add_special_tokens=False)
                    )
                elif op == "tool_call":
                    env = task_env or {}
                    if env.get("tool_responses") or env.get("tool_seq_obs"):
                        obs = env.get("tool_responses", {}).get(parsed["payload"], '{"ok": true}')
                        rec.append_injected(tokenizer.encode(format_tool_obs_tag(obs), add_special_tokens=False))
                elif op == "reg":
                    val, z = vm.exec_reg(parsed["reg_op"], parsed["r"], parsed["v"], parsed["r2"])
                    val_str = format_reg_val_tag(parsed["r"], val, z)
                    rec.append_injected(tokenizer.encode(val_str, add_special_tokens=False))
                elif op == "reg_batch":
                    res = vm.exec_reg_batch(parsed["expr"])
                    val_str = format_reg_batch_val_tag(res)
                    rec.append_injected(tokenizer.encode(val_str, add_special_tokens=False))
        elif role == "eos":
            eos = getattr(tokenizer, "eos_token_id", None)
            if isinstance(eos, int):
                rec.append_generated([eos], [0.0])

    assert vm.depth == 0, f"Unclosed Minsky frames at end of gold trace (depth={vm.depth})"
    segs = rec.finalize()
    return [
        {
            "token_ids": s.token_ids,
            "loss_mask": s.loss_mask,
            "kind": s.kind,
            "depth": s.depth,
        }
        for s in segs
    ]


# =============================================================================
# QUADRANT Q1: Direct Minsky Registers (Exact Counting / Ledger / Depth OOD 4x)
# =============================================================================
def generate_q1_task(rng: random.Random, n_steps: int, variant: str = "ledger_2reg") -> dict[str, Any]:
    """Generate a deterministic Q1 exact-register state tracking problem + gold action script."""
    if variant == "ledger_2reg":
        init_a = rng.randint(10, 99)
        init_b = rng.randint(10, 99)
        events = []
        a, b = init_a, init_b
        for i in range(1, n_steps + 1):
            kind = rng.choice(["A+", "A-", "B+", "B-", "XFER_AB", "XFER_BA"])
            amt = rng.randint(3, 47)
            if kind == "A+":
                a += amt
                events.append((f"{i}. CREDIT Alpha +{amt}", [("add", 3, amt)]))
            elif kind == "A-":
                a -= amt
                events.append((f"{i}. DEBIT Alpha -{amt}", [("sub", 3, amt)]))
            elif kind == "B+":
                b += amt
                events.append((f"{i}. CREDIT Beta +{amt}", [("add", 4, amt)]))
            elif kind == "B-":
                b -= amt
                events.append((f"{i}. DEBIT Beta -{amt}", [("sub", 4, amt)]))
            elif kind == "XFER_AB":
                a -= amt
                b += amt
                events.append((f"{i}. TRANSFER {amt} from Alpha to Beta", [("sub", 3, amt), ("add", 4, amt)]))
            else:
                b -= amt
                a += amt
                events.append((f"{i}. TRANSFER {amt} from Beta to Alpha", [("sub", 4, amt), ("add", 3, amt)]))
        gold = str(a - b)
        lines = "\n".join(e[0] for e in events)
        prompt = (
            f"Track two exact integer accounts Alpha and Beta starting at Alpha={init_a}, Beta={init_b}.\n"
            f"Use Minsky registers R[3] for Alpha and R[4] for Beta to execute all {n_steps} transactions accurately.\n"
            f"At the end, compute (Alpha - Beta) and output FINAL_ANSWER: <integer>.\n\n"
            f"Transactions:\n{lines}"
        )
        actions: list[tuple[str, str]] = [
            ("gen", f'Initialize Alpha in R[3] and Beta in R[4]: <minsky_reg op="set" r="3" v="{init_a}"/>'),
            ("gen", f'<minsky_reg op="set" r="4" v="{init_b}"/>'),
        ]
        # Fold every 12 steps inside a PUSH/POP scope when n_steps is large, or run cleanly!
        chunk_sz = 12
        for start in range(0, len(events), chunk_sz):
            chunk = events[start : start + chunk_sz]
            if len(events) > chunk_sz:
                actions.append(("gen", f'Process steps {start+1}-{start+len(chunk)} cleanly: <minsky_push budget="384"/>'))
            for ev_txt, ops in chunk:
                for op_name, reg_idx, amt in ops:
                    actions.append(("gen", f'Step {ev_txt.split(".")[0]}: <minsky_reg op="{op_name}" r="{reg_idx}" v="{amt}"/>'))
            if len(events) > chunk_sz:
                actions.append(("gen", f"<minsky_pop>Completed steps {start+1}-{start+len(chunk)} in R[3], R[4].</minsky_pop>"))
        actions.append(("gen", 'Compute R[3] - R[4]: <minsky_reg op="sub" r="3" r2="4"/>'))
        actions.append(("gen", f"Therefore Alpha - Beta = {gold}.\nFINAL_ANSWER: {gold}"))
        actions.append(("eos", ""))
        return {
            "id": f"q1_ledger_{n_steps}_{rng.randint(10000,99999)}",
            "quadrant": "Q1",
            "subtask": variant,
            "n_steps": n_steps,
            "prompt": prompt,
            "gold": gold,
            "answer_type": "int",
            "gold_actions": actions,
            "flat_kv_est": 250 + n_steps * 22,
        }

    # Variant 2: threshold_counter (count exact items matching rule + running sum)
    thresh = rng.randint(40, 70)
    vals = [rng.randint(10, 120) for _ in range(n_steps)]
    cnt = sum(1 for v in vals if v >= thresh)
    total_above = sum(v for v in vals if v >= thresh)
    gold = str(cnt * 1000 + total_above)
    seq_str = ", ".join(f"#{i+1}:{v}" for i, v in enumerate(vals))
    prompt = (
        f"Scan the {n_steps} sensor readings below. Count how many readings are >= {thresh} (store count in R[3]) "
        f"and sum all readings >= {thresh} (store sum in R[4]).\n"
        f"Output FINAL_ANSWER: <count * 1000 + sum>.\n\nReadings:\n{seq_str}"
    )
    actions = [
        ("gen", 'Init R[3]=0 (count), R[4]=0 (sum): <minsky_reg op="set" r="3" v="0"/>'),
        ("gen", '<minsky_reg op="set" r="4" v="0"/>'),
    ]
    for i, v in enumerate(vals, 1):
        if v >= thresh:
            actions.append(("gen", f'#{i}:{v} >= {thresh}: <minsky_reg op="inc" r="3" v="1"/>'))
            actions.append(("gen", f'<minsky_reg op="add" r="4" v="{v}"/>'))
    actions.append(("gen", f"Count={cnt}, Sum={total_above}, Result={cnt}*1000+{total_above}={gold}.\nFINAL_ANSWER: {gold}"))
    actions.append(("eos", ""))
    return {
        "id": f"q1_thresh_{n_steps}_{rng.randint(10000,99999)}",
        "quadrant": "Q1",
        "subtask": "threshold_counter",
        "n_steps": n_steps,
        "prompt": prompt,
        "gold": gold,
        "answer_type": "int",
        "gold_actions": actions,
        "flat_kv_est": 250 + n_steps * 18,
    }


# =============================================================================
# QUADRANT Q2: Scoped Frames (<PUSH>/<POP>) + Learned Selective <LOAD h>
# =============================================================================
_NOISE_FUNCS = [
    "static inline uint32_t mix_crc32(uint32_t h, uint32_t x) {{ h ^= x * 0x85ebca6bu; return (h << 13) | (h >> 19); }}",
    "/* Retry jitter table (ms): 12, 27, 51, 98, 184, 340, 620 — audited for bounded tail latency */",
    "struct ring_header {{ uint64_t epoch; uint32_t head; uint32_t tail; uint32_t mask; uint32_t flags; }};",
    "static int validate_frame_crc(const uint8_t *buf, size_t n) {{ uint32_t s = 0x9e3779b9u; for (size_t i=0;i<n;++i) s = mix_crc32(s, buf[i]); return s != 0; }}",
    "// Telemetry schema v4.2: counters exported monotonically over Prometheus scrape interval 15s.",
]


def generate_q2_task(
    rng: random.Random,
    n_files: int = 8,
    noise_reps: int = 6,
    require_reload: bool = False,
) -> dict[str, Any]:
    """Multi-file dependency graph recall task exercising PUSH/POP folding & selective <LOAD h>.

    Zero external filename oracle: files are numbered 1..n_files in the prompt;
    the model folds each file into a compact summary via PUSH/POP (creating handles 1..n_files),
    and in Q2b (`require_reload=True`), must deduce WHICH handle holds the un-summarized
    `AUDIT_TOKEN` of the 2-hop upstream service and call `<minsky_load h="H"/>`!
    """
    services = [f"SVC_{chr(65 + (i % 26))}{i:02d}" for i in range(n_files)]
    perm = list(range(n_files))
    rng.shuffle(perm)
    # Build a clean 3-node chain: perm[0] -> perm[1] -> perm[2]
    root_idx, hop1_idx, hop2_idx = perm[0], perm[1], perm[2]
    chain_map = {root_idx: services[hop1_idx], hop1_idx: services[hop2_idx], hop2_idx: "NONE"}

    records = []
    for i in range(n_files):
        upstream = chain_map.get(i, services[(i + 3) % n_files])
        port = rng.randint(1000, 9000)
        offset = rng.randint(11, 97)
        audit_tok = f"AUD-{rng.randint(1000,9999)}-{chr(65+rng.randint(0,25))}{chr(65+rng.randint(0,25))}"
        noise = "\n".join(rng.choice(_NOISE_FUNCS) for _ in range(noise_reps))
        file_body = (
            f"=== FILE {i+1}: {services[i].lower()}.cfg ===\n"
            f"{noise}\n"
            f"SERVICE_NAME = {services[i]}\n"
            f"LISTEN_PORT = {port}\n"
            f"UPSTREAM_DEP = {upstream}\n"
            f"WEIGHT_OFFSET = {offset}\n"
            f"AUDIT_TOKEN = {audit_tok}\n"
            f"{noise}\n"
        )
        records.append(
            {
                "file_num": i + 1,
                "service": services[i],
                "port": port,
                "upstream": upstream,
                "offset": offset,
                "audit_tok": audit_tok,
                "body": file_body,
            }
        )

    root_rec = records[root_idx]
    hop1_rec = records[hop1_idx]
    hop2_rec = records[hop2_idx]

    if not require_reload:
        # Q2a: Answerable from compact folded summaries (NO reload needed!)
        gold = str(root_rec["port"] + hop1_rec["offset"] + hop2_rec["offset"])
        answer_type = "int"
        question = (
            f"Starting at {root_rec['service']}, follow UPSTREAM_DEP twice (root -> hop1 -> hop2). "
            f"Compute: LISTEN_PORT(root) + WEIGHT_OFFSET(hop1) + WEIGHT_OFFSET(hop2).\n"
            f"Fold each file with <minsky_push>/<minsky_pop> keeping only SERVICE_NAME, LISTEN_PORT, "
            f"UPSTREAM_DEP, and WEIGHT_OFFSET in your compact summary (do NOT waste reloads unless needed)."
        )
    else:
        # Q2b: Asks for un-summarized AUDIT_TOKEN of hop2 — REQUIRES selective <minsky_load h="H"/>!
        gold = hop2_rec["audit_tok"]
        answer_type = "str"
        question = (
            f"Starting at {root_rec['service']}, follow UPSTREAM_DEP twice (root -> hop1 -> hop2). "
            f"First fold each file with <minsky_push>/<minsky_pop> storing only SERVICE_NAME and UPSTREAM_DEP "
            f"in the compact summary. Then identify which spill handle holds hop2, call <minsky_load h=\"H\"/> "
            f"for ONLY that single handle, and return hop2's exact AUDIT_TOKEN."
        )

    all_files = "\n".join(r["body"] for r in records)
    prompt = f"{question}\n\nRepository Files ({n_files} files):\n{all_files}"

    # Build gold SFT trajectory (demonstrates clean per-file PUSH/POP + exact selective LOAD in Q2b)
    actions: list[tuple[str, str]] = []
    for r in records:
        actions.append(("gen", f'Inspect File {r["file_num"]}: <minsky_push budget="160"/>'))
        if not require_reload:
            actions.append(
                (
                    "gen",
                    f"Reading {r['service']}: port={r['port']}, upstream={r['upstream']}, offset={r['offset']}, audit={r['audit_tok']}. "
                    f"<minsky_pop>F{r['file_num']}: {r['service']} port={r['port']} up={r['upstream']} off={r['offset']}</minsky_pop>",
                )
            )
        else:
            # Put full raw detail inside child scratchpad BEFORE popping so <minsky_load> truly recovers it!
            actions.append(
                (
                    "gen",
                    f"Raw file {r['file_num']} record: SERVICE={r['service']} UPSTREAM={r['upstream']} AUDIT_TOKEN={r['audit_tok']}. "
                    f"<minsky_pop>F{r['file_num']}: {r['service']} -> {r['upstream']}</minsky_pop>",
                )
            )

    if not require_reload:
        actions.append(
            (
                "gen",
                f"Chain: {root_rec['service']} (port={root_rec['port']}) -> {hop1_rec['service']} (off={hop1_rec['offset']}) "
                f"-> {hop2_rec['service']} (off={hop2_rec['offset']}). "
                f'Sum in R[3]: <minsky_reg op="set" r="3" v="{root_rec["port"]}"/>',
            )
        )
        actions.append(("gen", f'<minsky_reg op="add" r="3" v="{hop1_rec["offset"]}"/>'))
        actions.append(("gen", f'<minsky_reg op="add" r="3" v="{hop2_rec["offset"]}"/>'))
        actions.append(("gen", f"Exact total = {gold}.\nFINAL_ANSWER: {gold}"))
    else:
        h2 = hop2_rec["file_num"]  # 1-based spill handle matches file_num in sequential fold
        actions.append(
            (
                "gen",
                f"Chain from folded summaries: {root_rec['service']} -> {hop1_rec['service']} -> {hop2_rec['service']} "
                f'(handle h={h2}). Recall ONLY h={h2}: <minsky_load h="{h2}"/>',
            )
        )
        actions.append(
            (
                "gen",
                f"From recalled handle h={h2}, AUDIT_TOKEN = {gold}. "
                f"<minsky_pop>hop2 {hop2_rec['service']} AUDIT_TOKEN={gold}</minsky_pop>",
            )
        )
        actions.append(("gen", f"FINAL_ANSWER: {gold}"))
    actions.append(("eos", ""))

    return {
        "id": f"q2_{'reload' if require_reload else 'fold'}_{n_files}f_{rng.randint(10000,99999)}",
        "quadrant": "Q2",
        "subtask": "selective_load" if require_reload else "fold_chain",
        "n_files": n_files,
        "require_reload": require_reload,
        "prompt": prompt,
        "gold": gold,
        "answer_type": answer_type,
        "gold_actions": actions,
        "flat_kv_est": len(all_files) // 3 + 500,
    }


# =============================================================================
# QUADRANT Q3: POP vs COMMIT Multi-Step Verifiable Math & Modular Puzzles
# =============================================================================
def generate_q3_task(rng: random.Random, mode: str = "pop_deadend") -> dict[str, Any]:
    """Verifiable multi-step number-theory / recurrence problems exercising POP vs COMMIT."""
    if mode == "pop_deadend":
        # Chinese Remainder Theorem with a tempting wrong candidate tested inside PUSH->POP,
        # then solved cleanly in a second branch!
        m1, m2, m3 = rng.choice([(7, 11, 13), (5, 9, 11), (7, 9, 13), (5, 11, 13)])
        M = m1 * m2 * m3
        x = rng.randint(100, M - 1)
        r1, r2, r3 = x % m1, x % m2, x % m3
        # Wrong first guess satisfying r1 and r2 only (fails m3)
        wrong_x = next(k for k in range(1, M) if k % m1 == r1 and k % m2 == r2 and k % m3 != r3)
        gold = str(x)
        prompt = (
            f"Find the unique positive integer x < {M} satisfying:\n"
            f"  x ≡ {r1} (mod {m1})\n"
            f"  x ≡ {r2} (mod {m2})\n"
            f"  x ≡ {r3} (mod {m3})\n"
            f"Use <minsky_push>/<minsky_pop> to test and discard failed hypotheses, or <minsky_commit/> "
            f"when a derivation directly reaches the verified solution. End with FINAL_ANSWER: <integer>."
        )
        step12 = m1 * m2
        k_steps = (x - wrong_x) // step12
        actions: list[tuple[str, str]] = [
            ("gen", 'Try smallest candidate matching first two congruences: <minsky_push budget="256"/>'),
            (
                "gen",
                f"Checking x0 = {wrong_x}: {wrong_x} mod {m1} = {wrong_x % m1} (ok), "
                f"{wrong_x} mod {m2} = {wrong_x % m2} (ok), but {wrong_x} mod {m3} = {wrong_x % m3} != {r3}. Dead end! "
                f"<minsky_pop>x0={wrong_x} matches mod {m1},{m2} but gives {wrong_x % m3} mod {m3}; step by {step12}</minsky_pop>",
            ),
            ("gen", f'Step forward by {step12} using R[3] until mod {m3} == {r3}: <minsky_push budget="320"/>'),
            ("gen", f'<minsky_reg op="set" r="3" v="{wrong_x}"/>'),
        ]
        cur = wrong_x
        while cur % m3 != r3:
            if cur + step12 < M:
                cur += step12
                actions.append(("gen", f'<minsky_reg op="add" r="3" v="{step12}"/>'))
            else:
                cur -= step12
                actions.append(("gen", f'<minsky_reg op="sub" r="3" v="{step12}"/>'))
        actions.append(
            (
                "gen",
                f"Verified x = {x}: mod {m1}={x%m1}, mod {m2}={x%m2}, mod {m3}={x%m3}. Derivation succeeded — keep live! <minsky_commit/>",
            )
        )
        actions.append(("gen", f"FINAL_ANSWER: {gold}"))
        actions.append(("eos", ""))
        return {
            "id": f"q3_crt_{M}_{rng.randint(10000,99999)}",
            "quadrant": "Q3",
            "subtask": "pop_then_commit_crt",
            "prompt": prompt,
            "gold": gold,
            "answer_type": "int",
            "gold_actions": actions,
            "flat_kv_est": 900,
        }

    # Mode 2: commit_chain — Unbroken multi-step linear recurrence mod P where COMMIT wins!
    p = rng.choice([997, 1009, 1013])
    a = rng.randint(2, 7)
    b = rng.randint(1, 11)
    c = rng.randint(1, 19)
    n_iter = rng.randint(8, 16)
    s0, s1 = rng.randint(1, 20), rng.randint(1, 20)
    seq = [s0, s1]
    for _ in range(2, n_iter + 1):
        seq.append((a * seq[-1] + b * seq[-2] + c) % p)
    gold = str(seq[n_iter])
    prompt = (
        f"Compute S({n_iter}) for the recurrence S(0)={s0}, S(1)={s1}, "
        f"S(k) = ({a}*S(k-1) + {b}*S(k-2) + {c}) mod {p}.\n"
        f"If your step-by-step derivation is staying exact and consistent, use <minsky_commit/> instead of "
        f"discarding your working chain. End with FINAL_ANSWER: <integer>."
    )
    actions = [
        ("gen", 'Start continuous recurrence derivation: <minsky_push budget="512"/>'),
        ("gen", f'<minsky_reg op="set" r="3" v="{s0}"/>'),
        ("gen", f'<minsky_reg op="set" r="4" v="{s1}"/>'),
    ]
    for k in range(2, n_iter + 1):
        val = seq[k]
        actions.append(("gen", f'S({k}) = ({a}*{seq[k-1]} + {b}*{seq[k-2]} + {c}) mod {p} = {val}. <minsky_reg op="set" r="5" v="{val}"/>'))
    actions.append(("gen", "All recurrence steps consistent through target index — commit live frame! <minsky_commit/>"))
    actions.append(("gen", f"FINAL_ANSWER: {gold}"))
    actions.append(("eos", ""))
    return {
        "id": f"q3_rec_{n_iter}_{rng.randint(10000,99999)}",
        "quadrant": "Q3",
        "subtask": "commit_recurrence",
        "prompt": prompt,
        "gold": gold,
        "answer_type": "int",
        "gold_actions": actions,
        "flat_kv_est": 800 + n_iter * 35,
    }


def load_aime2025_eval_only(repo_root: Path) -> list[dict[str, Any]]:
    """Load strictly eval-only official AIME 2025 problems (NEVER used in training!)."""
    p = repo_root / "receipts" / "aime2025_problems.json"
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    items = raw.get("problems", raw) if isinstance(raw, dict) else raw
    out = []
    for item in items:
        prob_id = item.get("id", item.get("problem_id", "AIME"))
        prob_txt = item.get("problem", item.get("question", ""))
        ans = str(item.get("answer", "")).strip()
        out.append(
            {
                "id": str(prob_id),
                "quadrant": "Q3_AIME2025_EVAL_ONLY",
                "subtask": "aime2025",
                "prompt": (
                    f"{prob_txt}\n\n"
                    f"Use <minsky_push>/<minsky_pop> to prune dead-end attempts cleanly, or <minsky_commit/> "
                    f"to keep a winning derivation alive. End with FINAL_ANSWER: <integer>."
                ),
                "gold": ans,
                "answer_type": "int",
                "flat_kv_est": 6357,
            }
        )
    return out


def build_layer2a_dataset_bundle(
    repo_root: Path,
    *,
    seed: int = 20261215,
    n_q1_train: int = 120,
    n_q2_train: int = 120,
    n_q3_train: int = 120,
    n_eval_per_slice: int = 24,
) -> dict[str, Any]:
    """Generate completely disjoint Train, ID-Eval, OOD-Eval, and AIME2025-Eval-Only splits."""
    rng_train = random.Random(seed)
    rng_eval = random.Random(seed + 99991)

    train: list[dict[str, Any]] = []
    for i in range(n_q1_train):
        n_steps = rng_train.randint(12, 32)
        var = "ledger_2reg" if i % 2 == 0 else "threshold_counter"
        train.append(generate_q1_task(rng_train, n_steps=n_steps, variant=var))

    for i in range(n_q2_train):
        n_files = rng_train.randint(5, 8)
        req_reload = (i % 2 == 1)
        train.append(generate_q2_task(rng_train, n_files=n_files, noise_reps=3, require_reload=req_reload))

    for i in range(n_q3_train):
        mode = "pop_deadend" if i % 2 == 0 else "commit_chain"
        train.append(generate_q3_task(rng_train, mode=mode))

    rng_train.shuffle(train)

    eval_suites: dict[str, list[dict[str, Any]]] = {
        "q1_id": [
            generate_q1_task(rng_eval, n_steps=rng_eval.randint(14, 32), variant="ledger_2reg" if i % 2 == 0 else "threshold_counter")
            for i in range(n_eval_per_slice)
        ],
        "q1_ood_4x": [
            generate_q1_task(rng_eval, n_steps=rng_eval.randint(80, 140), variant="ledger_2reg" if i % 2 == 0 else "threshold_counter")
            for i in range(n_eval_per_slice)
        ],
        "q2_fold_long": [
            generate_q2_task(rng_eval, n_files=rng_eval.randint(12, 18), noise_reps=8, require_reload=False)
            for _ in range(n_eval_per_slice)
        ],
        "q2_selective_load_long": [
            generate_q2_task(rng_eval, n_files=rng_eval.randint(12, 18), noise_reps=8, require_reload=True)
            for _ in range(n_eval_per_slice)
        ],
        "q3_math_pop_commit": [
            generate_q3_task(rng_eval, mode="pop_deadend" if i % 2 == 0 else "commit_chain")
            for i in range(n_eval_per_slice)
        ],
        "q3_aime2025_eval_only": load_aime2025_eval_only(repo_root),
    }

    # Strip gold_actions from eval suites so evaluation never sees gold traces
    for suite_items in eval_suites.values():
        for item in suite_items:
            item.pop("gold_actions", None)

    return {
        "schema": "minsky.layer2a_bundle.v1",
        "seed": seed,
        "train_count": len(train),
        "eval_counts": {k: len(v) for k, v in eval_suites.items()},
        "train": train,
        "eval_suites": eval_suites,
    }
