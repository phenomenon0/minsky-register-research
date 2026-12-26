# MINSKY-OMEGA — Autoresearch Campaign Ledger

- **Start Time (Local):** 2026-12-26 01:07 CST
- **Budget:** 4–6 hours autonomous autoresearch (target 5h structured waves, banking verified wins on isolated branches)
- **Code Worktree (Eureka):** `/home/omen/worktrees/eureka-minsky-omega` (base branch: `feat/minsky-omega-base` @ `cafba10`)
- **Lab Worktree (Research):** `/home/omen/worktrees/minsky-omega-lab` (base branch: `feat/minsky-omega-autoresearch` @ `9298add`)
- **Scratch Builds:** `/tmp/minsky-omega-build/` (strictly zero builds inside source worktrees)
- **Hardware:** AMD Ryzen 7 7700X (16 threads), 30 GiB RAM, NVIDIA RTX 3090 24 GiB (`sm_86`), Colab Ultra (`1,642.53` free units on standby)
- **Models on Disk:** `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`, `google_gemma-4-26B-A4B-it-Q5_K_M.gguf`, `gemma-4-e4b-it-obliterated-q4_k_m.gguf`, `Qwen3.5-9B-Q4_K_M.gguf`, `Qwen3.5-0.8B-Q4_K_M.gguf`, `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`, `Qwen3.8-27B-UD-IQ4_XS.gguf`
- **Swarm Triad:** Gemini Neon XHigh (Coordinator + Classics/Silicon), Gemini Carbon High (Frontier Scout + Distributed/Agent Builder), OpenAI GPT-6.3 Astra (`codex exec -m gpt-6.3-astra --effort xhigh`) as Co-Architect & Via Negativa Critic.

## Baseline Architectural Ceiling (`v1/v2` @ `cafba10`)
- **Layer 1 (Verified):** LIFO `PUSH`/`POP`/`COMMIT` (`Q8_0` 14.25 MiB GDN on Qwen; `C=2048` zero-copy SWA + `Paged-SWA-CoW` `llb_gemma4_paged.h` on Gemma-4), `50%` scalar-folded global `K=V`, 32-reg `int64` `DECJZ` VM (`llb_minsky_reg.h`), 4L KV-borrowing MTP drafter (`llb_gemma4_mtp.h`), immutable-$W_0$ NVMe `ATTACH` + `7,680 B` router bias `b_f`, `FrozenDirectionalEncoder` K-Lines, `TransactionalTMSGraph`.
- **Known Baseline Failures / Ceilings (to shatter):**
  1. **AIME 2025 (`n=30`, stock Gemma-4 26B):** Flat 3-attempt = `14/30` (46.7%) beat Minsky Counterfactual 3-branch = `12/30` (40.0%) (`FAIL_KILL_GATE`) due to rigid 2048 caps killing long derivations + naive Python adjudicator overwriting valid consensus on script errors (union was `18/30 = 60%`!).
  2. **Terminal-Bench 2.1 (`n=20`, stock Gemma-4 26B):** Arm A/C = `7/20` (35.0%) beat Arm D Counterfactual = `6/20` (30.0%) (`FAIL_KILL_GATE`) due to sequential branch doubling (+133% wall) and naive `tie_prefer_b2` discarding winning `branch1`.
  3. **Chronological LIFO Lock-In:** Cannot excise an interior bad span, rebase positions, or merge/join independent parallel branches without re-prefill.
  4. **Single-Stream Linear Execution:** No true parallel Society-of-Mind agency execution inside one shared-KV forward pass, no microsecond hidden-state Censors/Suppressors/B-Brain, and no distributed Merkle-DAG KV/continuation fabric across processes/nodes.

## Experiment & Branch Registry

| ID | Wave | Branch | Category | Hypothesis | Preregistered Kill Gate | Measured Receipt | Astra Verdict | Disposition |
|---|---|---|---|---|---|---|---|---|
| *(pending Wave 1)* | | | | | | | | |
