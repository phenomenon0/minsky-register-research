# W2-2 Unbiased `H-Q8_0+1b QJL` & Block-Structured `TurboQuant-3.5` — Live RTX 3090 `sm_86` Receipt

- **Branch / Commit:** `exp/omega-w2-turboquant-qjl` @ `27f44f70`
- **Receipt JSON:** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-turboquant-qjl/w2_qjl_rtx3090_receipt.json` (`sha256: d4d2249a7a9a`, binary `sha256: 266c7953...`)
- **Dual House Locks:** `/tmp/bend-bench.lock` + `/tmp/llb-gpu-bench.lock`

## Live RTX 3090 `sm_86` Verification Results

- **`NVCC 13.1 sm_86` Zero-Spill:** `3/3` kernels = `0 B` stack, `0` spill stores, `0` spill loads
- **`compute-sanitizer --tool memcheck`:** **`ERROR SUMMARY: 0 errors`** (`rc = 0`)
- **SWA `H-Q8_0+1b QJL` (`W = 1024`) GPU vs CPU max diff:** **`1.257e-08`** (`PASS`)
- **Global Folded `TurboQuant-3.5` (`ctx = 4096`) GPU vs CPU max diff:** **`1.025e-05`** (`PASS`)
- **Global Folded `TurboQuant-3.5` (`ctx = 4096`) layer decode latency:** **`341.67 us`** (`rc = 0`)

## SUMMARY

Live RTX 3090 `sm_86` verification of `W2-2` (`27f44f70`) passed `compute-sanitizer --tool memcheck` (`0` errors) and native `--gpu-bench` (`SWA diff = 1.257e-08`, `Global TQ-3.5 ctx=4096 diff = 1.025e-05`, `341.67 us/layer`).
