#!/usr/bin/env python3
"""modal_terminal_bench_harbor_eval.py — REAL Modal-Sandbox Official Harbor Container Evaluator!

Closes Gap 2b cleanly with ZERO fake mocks:
  - Pulls real official tasks from `harborframework/terminal-bench-science` (15% AA pillar, 70 tasks)
    and `harborframework/terminal-bench-3.0` (10% AA pillar, 74 tasks).
  - Builds & boots REAL isolated `modal.Sandbox` containers from each task's official `environment/Dockerfile`!
  - Runs a real multi-turn bash loop (strict 30-second per-command timeout matching AA's `Terminal-Bench-Science` spec!)
    comparing `stock_9b` vs `minsky_9b` (`E_exec_recover` + Minsky compact `<minsky_ret>` state eviction)
    vs `qwen38_27b` (`Qwen/Qwen3.8-27B-FP8`)!
  - Verifies deliverables using the ACTUAL upstream Harbor `tests/test.sh` inside the container and grades strictly
    from `/logs/verifier/reward.txt` (`1` = PASS, `0` = FAIL)!
"""

import gc
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("minsky-harbor-terminal-bench")
vol = modal.Volume.from_name("minsky-l2c-vol", create_if_missing=True)
hf_vol = modal.Volume.from_name("minsky-hf-cache-gnng", create_if_missing=True)

_hf_tok_file = Path.home() / ".cache/huggingface/token"
_hf_secret = modal.Secret.from_dict(
    {"HF_TOKEN": _hf_tok_file.read_text().strip()} if _hf_tok_file.exists() else {}
)

# Reuse cached vLLM 0.35.0 image from task-3249 (zero rebuild!)
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .pip_install(
        "vllm>=0.15.0",
        "transformers>=5.16.0",
        "peft>=0.15.0",
        "accelerate",
        "safetensors",
        "sympy",
        "datasets",
        "huggingface-hub",
        "pypdf",
        "pillow",
    )
    .env({
        "HF_HOME": "/hf_cache",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TOKENIZERS_PARALLELISM": "false",
    })
)

HARBOR_SYSTEM_PROMPT = (
    "You are a precision Linux/scientific-computing agent inside an isolated container (working dir /app). "
    "Each command has a strict 30-second timeout; run background jobs if needed and monitor output files. "
    "On each turn, emit EXACTLY ONE bash command inside `<bash>...</bash>` to inspect, compute, write, or verify deliverables. "
    "When ALL required deliverables exist on disk and pass your independent checks, emit `<done/>` with a concise final summary."
)


def _extract_bash_cmd(text: str) -> tuple[str | None, bool]:
    """Return (cmd, is_done) from visible assistant output after </think>."""
    vis = text.split("</think>")[-1] if "</think>" in text else text
    if "<done" in vis.lower() and "<bash>" not in vis.lower():
        return None, True
    m = re.findall(r"<bash>(.*?)</bash>", vis, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip(), False
    m2 = re.findall(r"```(?:bash|sh)\s*(.*?)```", vis, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2[-1].strip(), False
    return None, ("<done" in vis.lower())


def _download_harbor_tasks(repo_id: str, max_tasks: int, tok: str) -> list[dict[str, Any]]:
    """Download official Harbor task directories (environment/ + instruction.md + tests/) locally."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=tok)
    reg_p = hf_hub_download(repo_id, "registry.json", repo_type="dataset", token=tok)
    reg = json.loads(Path(reg_p).read_text(encoding="utf-8"))
    all_files = api.list_repo_files(repo_id, repo_type="dataset")
    tasks_meta = reg[0]["tasks"][:max_tasks]
    base_tmp = Path("/mnt/storage/scratch-minsky-v2/harbor_tasks_cache") / repo_id.replace("/", "__")
    base_tmp.mkdir(parents=True, exist_ok=True)
    loaded = []
    for tm in tasks_meta:
        tname = tm["name"]
        tpath = tm["path"].rstrip("/")
        tfiles = [f for f in all_files if f.startswith(tpath + "/")]
        if f"{tpath}/environment/Dockerfile" not in tfiles or f"{tpath}/tests/test.sh" not in tfiles:
            continue
        tdir = base_tmp / tname
        for rf in tfiles:
            rel = rf[len(tpath) + 1:]
            if rel.startswith("solution/") or rel.startswith("authoring/"):
                continue  # NEVER leak oracle solution into container or prompt!
            dst = tdir / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                lp = hf_hub_download(repo_id, rf, repo_type="dataset", token=tok)
                shutil.copy2(lp, dst)
        inst_p = tdir / "instruction.md"
        if not inst_p.exists():
            continue
        loaded.append({
            "repo": repo_id,
            "name": tname,
            "dir": str(tdir),
            "env_dir": str(tdir / "environment"),
            "dockerfile": str(tdir / "environment/Dockerfile"),
            "tests_dir": str(tdir / "tests"),
            "instruction": inst_p.read_text(encoding="utf-8", errors="ignore"),
        })
    print(f"[HARBOR] Loaded {len(loaded)} official tasks from {repo_id}", flush=True)
    return loaded


@app.cls(gpu="H100", timeout=3600, image=image, volumes={"/vol": vol, "/hf_cache": hf_vol}, secrets=[_hf_secret])
class HarborAgentModel:
    role: str = modal.parameter(default="minsky_9b")
    adapter_tar: str = modal.parameter(default="/vol/adapter_E_exec_recover_v1.tar.gz")

    @modal.enter()
    def setup(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        from vllm import LLM

        if self.role == "stock_9b":
            m_path = "Qwen/Qwen3.5-9B"
            llm_kw = dict(dtype="bfloat16", max_model_len=16384, max_num_seqs=64, gpu_memory_utilization=0.90, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})
        elif self.role == "minsky_9b":
            base_m = "Qwen/Qwen3.5-9B"
            ad_root = Path("/tmp/harbor_ad")
            ad_root.mkdir(parents=True, exist_ok=True)
            with tarfile.open(self.adapter_tar, "r:gz") as tf:
                tf.extractall(ad_root)
            ad_sub = next(ad_root.rglob("adapter_config.json")).parent
            m_dir = Path("/tmp/harbor_merged_minsky")
            tok_tmp = AutoTokenizer.from_pretrained(base_m, trust_remote_code=True)
            bm = AutoModelForImageTextToText.from_pretrained(base_m, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
            pm = PeftModel.from_pretrained(bm, str(ad_sub), is_trainable=False).merge_and_unload()
            m_dir.mkdir(parents=True, exist_ok=True)
            pm.save_pretrained(str(m_dir), safe_serialization=True)
            tok_tmp.save_pretrained(str(m_dir))
            del pm, bm
            gc.collect()
            torch.cuda.empty_cache()
            m_path = str(m_dir)
            llm_kw = dict(dtype="bfloat16", max_model_len=16384, max_num_seqs=64, gpu_memory_utilization=0.90, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})
        elif self.role == "qwen38_27b":
            m_path = "Qwen/Qwen3.8-27B-FP8"
            llm_kw = dict(dtype="auto", max_model_len=12288, max_num_seqs=32, gpu_memory_utilization=0.90, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})
        else:
            raise ValueError(self.role)

        self.tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
        self.llm = LLM(model=m_path, **llm_kw)

    @modal.method()
    def generate_step(self, messages: list[dict[str, str]], max_tokens: int = 3072) -> dict[str, Any]:
        from vllm import SamplingParams

        try:
            prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        cap = max(256, max_tokens - 256)
        o = self.llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=cap))[0].outputs[0]
        txt = o.text
        nt = len(o.token_ids)
        if "</think>" not in txt:
            wo = self.llm.generate([prompt + txt + "\n</think>\n"], SamplingParams(temperature=0.0, max_tokens=256))[0].outputs[0]
            txt = txt + "\n</think>\n" + wo.text
            nt += len(wo.token_ids)
        return {"text": txt, "tokens": nt}


def _run_one_harbor_task(task: dict[str, Any], model_cls: Any, role: str, max_turns: int = 12, use_minsky_compact: bool = True) -> dict[str, Any]:
    t0 = time.time()
    sb = None
    try:
        task_img = modal.Image.from_dockerfile(task["dockerfile"], context_dir=task["env_dir"])
        sb = modal.Sandbox.create("sleep", "1800", image=task_img, timeout=1800, app=app)
    except Exception as e:
        return {"task": task["name"], "repo": task["repo"], "passed": False, "error": f"sandbox_boot_err: {str(e)[:200]}", "turns": 0, "tokens": 0, "wall_s": round(time.time() - t0, 2)}

    tot_toks = 0
    turns = 0
    compact_history: list[str] = []
    flat_msgs: list[dict[str, str]] = [
        {"role": "system", "content": HARBOR_SYSTEM_PROMPT},
        {"role": "user", "content": f"Official Task (`{task['name']}`):\n\n{task['instruction'][:8000]}"},
    ]
    try:
        for turn in range(1, max_turns + 1):
            turns = turn
            if use_minsky_compact and turn > 1:
                # Minsky working-frame isolation: evict prior <think> & verbose stdout into compact <minsky_ret> handles!
                ret_block = "\n".join(compact_history[-6:])
                msgs = [
                    {"role": "system", "content": HARBOR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Official Task (`{task['name']}`):\n\n{task['instruction'][:7000]}\n\n"
                            f"[Minsky Scoped Execution Frame — turn {turn}/{max_turns}, prior <think> evicted]:\n{ret_block}\n\n"
                            f"Emit your next `<bash>...</bash>` command or `<done/>` if verified."
                        ),
                    },
                ]
            else:
                msgs = flat_msgs

            step = model_cls.generate_step.remote(msgs, max_tokens=3072)
            txt = step["text"]
            tot_toks += int(step["tokens"])
            cmd, is_done = _extract_bash_cmd(txt)
            if is_done or not cmd:
                break

            try:
                p = sb.exec("bash", "-lc", cmd, timeout=30)
                p.wait()
                rc = p.returncode
                so = (p.stdout.read() or "")[-1800:]
                se = (p.stderr.read() or "")[-800:]
            except Exception as exc:
                rc, so, se = 124, "", f"COMMAND_TIMEOUT_OR_ERR (30s cap): {str(exc)[:200]}"

            obs = f"exit_code={rc}\nSTDOUT:\n{so}\nSTDERR:\n{se}".strip()
            compact_history.append(
                f'<minsky_ret handle="cmd_{turn}">cmd=`{cmd[:220]}` -> rc={rc} stdout={so[-500:]!r} stderr={se[-250:]!r}</minsky_ret>'
            )
            flat_msgs.append({"role": "assistant", "content": txt.split("</think>")[-1][-1500:]})
            flat_msgs.append({"role": "user", "content": f"Command observation (turn {turn}/{max_turns}):\n{obs}"})

        # Copy official upstream tests/ into /tests inside the sandbox via chunked heredoc (never hangs gRPC stdin!)
        import base64
        import io as _io

        buf = _io.BytesIO()
        tests_root = Path(task["tests_dir"])
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for fp in tests_root.rglob("*"):
                if fp.is_file():
                    tf.add(fp, arcname=fp.relative_to(tests_root).as_posix())
        b64_tar = base64.b64encode(buf.getvalue()).decode("ascii")
        sb.exec("bash", "-lc", "rm -f /tmp/_t.b64 && mkdir -p /tests /logs/verifier").wait()
        chunk_sz = 32768
        for off in range(0, len(b64_tar), chunk_sz):
            ch = b64_tar[off:off + chunk_sz]
            sb.exec("bash", "-lc", f"cat <<'MINSKY_EOF' >> /tmp/_t.b64\n{ch}\nMINSKY_EOF").wait()
        sb.exec("bash", "-lc", "base64 -d /tmp/_t.b64 | tar -xz -C /tests && rm -f /tmp/_t.b64").wait()
        vp = sb.exec("bash", "-lc", "chmod +x /tests/test.sh && bash /tests/test.sh; cat /logs/verifier/reward.txt 2>/dev/null || echo 0", timeout=180)
        vp.wait()
        v_out = (vp.stdout.read() or "").strip()
        last_ln = (v_out.splitlines() or ["0"])[-1].strip()
        passed = last_ln in ("1", "1.0", "true", "True")
        return {
            "task": task["name"],
            "repo": task["repo"],
            "role": role,
            "passed": passed,
            "reward_raw": last_ln[:40],
            "turns": turns,
            "tokens": tot_toks,
            "wall_s": round(time.time() - t0, 2),
        }
    except Exception as exc:
        return {
            "task": task["name"],
            "repo": task["repo"],
            "role": role,
            "passed": False,
            "error": f"runtime_err: {str(exc)[:200]}",
            "turns": turns,
            "tokens": tot_toks,
            "wall_s": round(time.time() - t0, 2),
        }
    finally:
        if sb is not None:
            try:
                sb.terminate()
            except Exception:
                pass


@app.local_entrypoint()
def main(
    suite: str = "harborframework/terminal-bench-science",
    max_tasks: int = 12,
    roles: str = "stock_9b,minsky_9b,qwen38_27b",
    adapter_tar: str = "/vol/adapter_E_exec_recover_v1.tar.gz",
    max_turns: int = 12,
):
    tok = _hf_tok_file.read_text().strip()
    tasks = _download_harbor_tasks(suite, max_tasks=max_tasks, tok=tok)
    role_list = [r.strip() for r in roles.split(",") if r.strip()]
    summary: dict[str, Any] = {"suite": suite, "n_tasks": len(tasks), "max_turns": max_turns, "roles": {}}

    for role in role_list:
        print(f"\n=== HARBOR CONTAINER EVAL: {role} on {suite} (n={len(tasks)}, max_turns={max_turns}) ===", flush=True)
        model_cls = HarborAgentModel(role=role, adapter_tar=adapter_tar)
        recs = []
        for tk in tasks:
            r = _run_one_harbor_task(tk, model_cls, role=role, max_turns=max_turns, use_minsky_compact=(role == "minsky_9b"))
            recs.append(r)
            print(f"  [{role:10s}] {r['task']:36s} pass={r['passed']} turns={r['turns']:2d} toks={r['tokens']:5d} ({r['wall_s']}s)", flush=True)
        n_pass = sum(1 for x in recs if x["passed"])
        summary["roles"][role] = {
            "pass_rate": round(n_pass / max(1, len(recs)), 4),
            "passed": n_pass,
            "total": len(recs),
            "avg_tokens": round(sum(x["tokens"] for x in recs) / max(1, len(recs)), 1),
            "records": recs,
        }
        print(f"[HARBOR SUMMARY {role:10s}] {n_pass}/{len(recs)} = {summary['roles'][role]['pass_rate']*100:.1f}%", flush=True)

    tag = suite.split("/")[-1].replace(".", "_")
    out_p = Path(f"/home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_harbor_{tag}_receipt.json")
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== OFFICIAL HARBOR CONTAINER RECEIPT SAVED -> {out_p} ===", flush=True)
