# Wave 3 Ceiling 5.0 Primitive II — Inverse Query Rotation, `408 B` `LlbExecPlan` & `LlbKvView` Hardening

- **Branch / Commit:** `exp/omega-w3-inv-q-rot` @ `6880044` (parent `a66b2c0`) in `/home/omen/worktrees/eureka-minsky-omega-join`
- **Receipt JSON:** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-join-hogwild/w3_inv_qrot_cpu_receipt.json` (`sha256: 0c17853cb32f28f7582dc6fa4a4a5eaed2d7e1bdf55bd82f7a8edfac11d8071f`)
- **GPU Execution:** `false` (strict CPU + static/compiler + `NVCC sm_86` cubin/binary verification; RTX 3090 binary armed)

## Key Verification Results

| Check | Result | Metric / Invariant |
|---|---|---|
| Unified Descriptor Sizes | **PASS** | `sizeof(LlbKvView) == 320 B`, `sizeof(LlbFrontier) == 88 B`, `sizeof(LlbExecPlan) == 408 B` (`_Static_assert` + `static_assert`) |
| Astra §12.2 Hardening | **PASS** | Fail-closed `Portal` (`kpos >= 256` -> invisible, `0.0` poison leakage); fail-closed `PAGED` w/ `NULL` table (`-1` / invisible); explicit `14`-seg peer cap; `published_epoch` vs `ready_epoch` GPU fence |
| Inverse Query Rotation (`JOIN` + APE) | **PASS** | **`0 B` SWA key writes** (`memcmp == 0`), `0` rebase launches, max abs err `3.350e-05` (beats destructive physical FP16 key rebase `3.560e-05`!) |
| Concurrent Multi-View Reading | **PASS** | Agency A (`Δ_1 = +24`: `1.296e-05`) & Agency B (`Δ_2 = +96`: `7.972e-06`) simultaneously read the **same immutable SWA page** (`0 B` written) |
| Immutable 4-Worker `Hogwild!` | **PASS** | `12` blocks, `0` rebases, `0 B` SWA writes, max abs err `1.824e-05` vs fresh linear oracle |
| `NVCC sm_86` Zero-Spill Gate | **PASS** | **`9/9` kernels = `0 B` stack, `0 B` spill stores, `0 B` spill loads** (`g4j_flash_decode_256_inv_qrot_b`: `64` regs, `5,136 B` smem incl. `3 KiB` cos/sin table) |
| Compilers & Sanitizers | **PASS** | `52/52` checks across Clang-21 (`-Wshorten-64-to-32 -Werror`), GCC-15 (`-Werror`), Clang-21 `ASan+UBSan+LSan`, Valgrind (`0` errors / `0` leaks), Clang-SA (`0` warns), Cppcheck (`0` errors), full CUDA+NVRTC builds (`0` warns) |

## SUMMARY

Ceiling 5.0 Primitive II (`g4j_flash_decode_256_inv_qrot_b` + `408 B` `LlbExecPlan` + all 3 Astra §12.2 `LlbKvView` fixes) passes `52/52` CPU oracle checks, `9/9` zero-spill `sm_86` kernels, and all strict compiler/sanitizer/Valgrind/static-analysis gates on `exp/omega-w3-inv-q-rot` (`6880044`) with zero GPU calls executed.

## Live RTX 3090 `sm_86` Silicon Verification on `15.91 GiB` Gemma-4 26B-A4B-It (`ef188c83`, Dual House Locks)

- **Receipt:** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-join-hogwild/w3_inv_qrot_rtx3090_receipt.json` (`sha256: 5a815894ec33`, binary `sha256: bcfe9442...`)
- **`compute-sanitizer --tool memcheck`:** **`ERROR SUMMARY: 0 errors`** (`rc = 0`)
- **Live 30-Layer (`25` SWA) `Gemma-4-26B-A4B-It` Q4_K_XL Results (`extra_kv_bytes = 0`, `scratch_bytes = 2,952 B`):**
  - `[1]` Exact flat `LlbKvView` parity vs `g4_forward_chunk`: `ref = 100`, `view = 100` (**PASS**)
  - `[1b]` Inverse-Q-Rot parity + `0 B` SWA key write: `ref = 100`, `iq = 100` (**PASS**)
  - `[1c]` `B = 2` Concurrent MultiView non-zero `Q` parity (`Δ_1 = +24`, `Δ_2 = +96` on SAME immutable SWA keys): **`max_err = 2.421e-08`**, **`keys_imm = 1` (`0 B` written)**, unrotated control diff `(7.331e-02, 5.123e-02)` (**PASS**)
  - `[2]` Hogwild! 16-tok SWA rebase: median **`9.22 us`**
  - `[3]` JOIN `3×64` (192-tok) rebase: median **`55.30 us`**
  - `[4]` Worst-case 1024-tok rebase: median **`273.41 us`**
  - `[5]` **Inv-Q-Rot `B = 2` Concurrent MultiView (`0 B` SWA key writes): median `10.24 us/layer`** (`rc = 0`)!
