# `HOLD_FIX_FIRST`

Verified engine commits `1a8a2ae` and `21d9b51` against the updated arena working tree and Amendment A2 SHA-256 `bec487ca2713…`. Both engine branches now point to `21d9b51`.

## Closure matrix

| Finding | Status | Verification |
|---|---|---|
| P0-01 — Kernel certification | **OPEN** | All four sanitizers clean, 48/48 oracle cases. Promotion fixture cannot distinguish winners. |
| P0-02 — V2.1 bridge pinning | **OPEN** | Actual bridge hash matches A2 and exports 16,384/65,536. Pinning remains unenforced. |
| P0-03 — Transaction root binding | **CLOSED** | All four position/tape predicates enforced. R3 smoke records nine negative rejections. |
| P0-04 — False serial `KILL_POLICY` | **CLOSED** | Judge self-test passed **17/17**, including the D=3,072 ceiling regression. |
| P0-05 — Verdict alignment | **OPEN** | Efficiency and power thresholds corrected. Silicon-only and cost-kill predicates still diverge from §7. |
| P0-06 — Campaign W deadline | **OPEN** | Pre-generation and pre-verification guards work. Late durable publication remains possible. |
| P0-07 — Experimental integrity | **OPEN** | Public objects stripped, but hidden payloads remain loaded. Receipt validation still accepts invalid evidence. |
| P1-01 — Stack frame | **CLOSED** | Clang 21.1.8 and GCC 15.2.1 both passed the requested strict compilation gate. |
| P1-02 — Certification predicates | **OPEN** | Exact horizons strengthened. Synthetic witnesses and incomplete aggregate certification remain. |
| P1-03 — Capacity and rebinding | **CLOSED** | Separate admission and history checks. Full and incremental root rebinding confirmed. |
| Fairness — BoN starter caching | **CLOSED** | One starter verification across multiple rounds. |
| Fairness — EOG delimiter | **CLOSED** | Both feedback paths explicitly pass `False`. |
| Fairness — Post-prefill geometry | **CLOSED** | Context headroom enforced before generation. |
| Fairness — Dynamic summary budgets | **CLOSED** | Verified rendered 24,576 rows and 150.0 seconds. |
| Fairness — Attempt replay | **OPEN** | Full text, horizon and base digest retained. Token IDs still omitted. |
| Fairness — Assertion-only repulsion | **OPEN** | Missing driver summary still triggered repulsion in a CPU probe. |
| Fairness — A2 ablations | **CLOSED** | Both D=3,072 variants registered with correct policy settings. |

## Remaining P0 blockers

**P0-01 — Promotion oracle aliases every winner.**  
`tests/test_v21_unb_kernels.cu:343–345,374–377`

The initialization masks values with `0x3fff`. Each lane stride is 2,097,152 elements, an exact multiple of 16,384. I independently reproduced **one distinct payload across eight winners**. An implementation always copying lane zero would pass this test.

The [sanitizer receipt](omega/receipts/v21-unbounded-swa/v21_kernel_sanitizer_cert.json) otherwise checks out, including production inclusion, both dispatch widths, all six steps, qNaN poisoning, retirement, `7.450581e-09` maximum error and zero errors/hazards. Explicit host allocations peak at approximately 96.4 MiB. Peak process RSS is unrecorded.

**P0-02 — Certified bridge selection remains conditional.**  
`c7_tx_bridge.py:19–34` · `run_code_arena.py:473–477,1018–1023` · `judge_code.py:225–233,316`

The current bridge and session match the frozen hashes. Environment overrides and header discovery still determine selection, and the runner does not enforce those frozen hashes before launch.

**P0-05 — Executable classifications still contradict §7.**  
`judge_code.py:687–692,808–811` · `2026-12-27-c7-code-arena.md:116–117`

Two reproduced counterexamples:

- `PASS_SILICON_ONLY` despite Omega achieving an effort ratio of **0.50 [0.50, 0.50]** against BoN.
- `PASS_POWER` despite W effort-ratio CI90 lower bound **1.398**, exceeding the frozen 1.15 blowup threshold.

**P0-06 — Late publication is credited and its timestamp clamped.**  
`run_code_arena.py:743,776–784,806–823` · `c7_tx_exports.c:293–300`

A simulated slow transaction reproduced the defect.

| Event | Time |
|---|---:|
| Transaction begins | 149.99 s |
| Simulated publication completes | 150.01 s |
| Recorded first public pass | 150.00 s |
| Credited commits / improvements | 1 / 1 |
| Discarded rounds | 0 |

The C publication path receives no deadline.

**P0-07 — Hidden isolation and evidence validation remain incomplete.**  
`tasks_all.py:12–22,66–69` · `judge_code.py:316–327,458–473,529–533,764–780`

`build_public_tasks()` constructs all private tasks before stripping them. Imported modules retain the reference and hidden-test strings.

The synthetic dual judge returned **`PASS_EFFICIENCY`** with all optional digest pins enabled despite inconsistent campaign seeds, missing budget fields, missing STATS useful/padding fields and a reused unrelated 1,360-byte genesis commit.

## SUMMARY

**`HOLD_FIX_FIRST` — P0-01, P0-02, P0-05, P0-06 and P0-07 remain open.**

The [R3 smoke receipt](omega/receipts/v21-unbounded-swa/v21_r3_smoke_cert.json#L22) confirms nine transactional rejections. Fresh CPU self-test execution required writable scratch access, which automatic approval review rejected with `approval request failed`. GPU results were verified against receipts without rerunning silicon.

No source changes, merge or scored trial were performed by this review.