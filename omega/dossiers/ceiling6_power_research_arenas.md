# Ceiling 6.0 Power Research Arenas and Local Asset Audit

| Provenance Field | Verified Value |
|---|---|
| Author | `scout-frontier` |
| Date | 2026-12-26 |
| Campaign | Minsky-Omega Autoresearch (Ceiling 6.0 Stage 0 Dossier) |
| Baseline Commit | `feat/minsky-omega-autoresearch` at `f09de049806fe33ef6a44b8074166ecb14efde71` |
| Phase Gate | Read-only local asset audit (`CUDA_VISIBLE_DEVICES=""`, zero GPU execution, zero engine edits) |

---

## Abstract

Integer-answer math competitions such as AIME under-exercise Minsky-Omega. Contest trajectories emit one integer in 0 to 999 with no intermediate executable oracle, no filesystem mutation, and no compositional lemma reuse. Ceiling 6.0 requires research arenas where deterministic machine oracles (typecheckers, compilers, sanitizers, cycle counters, and counterexample fuzzers) drive every runtime primitive. Those primitives include 3.54x `G4SuffixBatch` eight-lane decode, 8 of 8 `G4AgencyBank` greedy branch divergence, 0.341 ms `LlbWorldStm` transactional sandboxes, Belnap 4-state `LlbEvidenceStore` refutation tracking, 232 B `OECP-2` proof witnesses, and `LlbOmegaTx` atomic commits. This dossier reports a read-only audit of all local verification toolchains, disk budgets, container caches, GGUF models, and Verdict Gates v2 harnesses on the RTX 3090 workstation. It then evaluates late-2025 through December 2026 primary literature across four candidate power arenas. Local storage has 30 GB free on `/home`, zero cached `Mathlib` packages, zero cached `TB20` Podman images, and 211.3 ms pure `lean-4.37.1` kernel checks. Grounded in those measurements, we specify a two-suite benchmark pairing `LlbWorldStm` C11 algorithmic optimization and sanitizer repair with pure Lean 4.37.1 counterexample-pruned vericoding.

---

## 1. Read-Only Local Asset and Constraint Inventory

Every path, byte count, version string, and CPU latency below was verified directly on local storage on 2026-12-26 with GPU execution disabled.

### 1.1 Storage Topology and Disk Capacity Guardrail

Filesystem capacity determines which benchmarks can run safely without exhausting root storage:

| Mount Point | Device | Total | Used | Free | Utilization | Operational Rule for Ceiling 6.0 |
|---|---|---|---|---|---|---|
| `/` and `/home` | `/dev/nvme0n1p3` | 929 GB | 899 GB | 30 GB | 97% | Do not pull multi-gigabyte Podman images or an 8 to 12 GB `Mathlib` `.olean` cache onto `/home` |
| `/mnt/storage` | Secondary storage volume | 3.7 TB | 3.5 TB | 156 GB | 96% | Resident home for all GGUF weights; target for any relocated container or dataset store |
| `/tmp` | Scratch / `tmpfs` | Host RAM backed | Ephemeral | Ample for sub-1 GiB sandboxes | Low | Mandatory scratch build target and 0.341 ms `LlbWorldStm` transactional sandbox root |

### 1.2 Lean 4 Toolchains, `Mathlib` Status, and Kernel Check Latency

Two Lean 4 toolchains are installed locally under `/home/omen/.elan/toolchains/`:

1. `leanprover/lean4:v4.16.0` at `/home/omen/.elan/bin/lean` (default binary, commit `128a1e6b0a82`, paired with `Lake 5.0.0`).
2. `leanprover/lean4:v4.37.1` at `/home/omen/.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean` (pinned by `/home/omen/effortless-eureka/lean/lean-toolchain`).

Zero `Mathlib` packages or `.olean` caches exist anywhere on `/home` or `/mnt/storage`. Inspection of `/home/omen/effortless-eureka/lean/lake-manifest.json` confirms `"packages": []`. All 19 Lean modules and 47 verified theorems (0 holes, 0 axioms) inside `/home/omen/effortless-eureka/lean/EffortlessEureka/` and `EEProofChecks/` compile strictly against pure Lean 4 core (`Init` and `Std`) using built-in `omega`, `decide`, `simp`, and structural induction.

Single-file kernel verification latency was measured across 7 CPU-only trials (exit code 0) on `/home/omen/effortless-eureka/lean/EffortlessEureka/SpecVerify.lean` (203 lines, 4 inductive theorems):

1. `lean-4.16.0`: median 367.8 ms (min 359.0 ms, max 479.3 ms).
2. `lean-4.37.1`: median 211.3 ms (min 199.9 ms, cold-cache max 1,181.4 ms), a 1.74x speedup over `v4.16.0`.
3. Minimal 15-line single-lemma scratch file under `lean-4.37.1`: 81.4 to 95.2 ms end-to-end.

Pure Lean 4.37.1 (`Init`/`Std` plus `omega`, `decide`, and `bv_decide`) provides a deterministic 85 to 211 ms formal proof oracle. It requires 0 B of downloads and avoids pulling an 8 to 12 GB `Mathlib` cache onto `/home`.

### 1.3 Host Native Compilers, Sanitizers, and `LlbWorldStm` Compatibility

For native systems, algorithmic optimization, and bug-repair arenas inside 0.341 ms `tmpfs` or 1.522 ms Btrfs `FICLONE` `LlbWorldStm` sandboxes (`w2_world_stm_receipt.json`), the workstation ships production toolchains:

1. Optimizing C/C++ compiler: `gcc (GCC) 15.2.1 20260123 (Red Hat 15.2.1-7)` with AVX2/FMA and `-O3`.
2. Sanitizer compiler: `clang version 21.1.8 (Fedora 21.1.8-6.fc43)` with `-fsanitize=address,undefined` and `-fno-sanitize-recover=all` runtime libraries.
3. Scripting, numerical, and database runtimes: `Python 3.14.2` (with `numpy`), `SQLite 3.50.2`, `git`, `7z`, and `binutils` (`readelf`, `objdump`, `nm`).

Compiling a 150-line C11 candidate with `gcc -O3` or `clang-21 -fsanitize=address,undefined` and running its test binary inside `/tmp` takes 35 to 140 ms on one core. Eight parallel `LlbWorldStm` branch verifications complete in under 150 ms wall-clock across 8 CPU cores.

### 1.4 `TB20` (`harborframework/terminal-bench-2.1`) Cache, Podman Storage Trap, and 13-Task Forensics

All 20 `TB20` task directories (`instruction.md`, `task.toml`, `tests/test.sh`, and `tests/test_outputs.py`) are cached locally under `/home/omen/minsky-register-research/experiments/gemma4_rollback_20task/tasks_cache/`. They are indexed with image digests and baseline verify timings in `/home/omen/worktrees/minsky-omega-lab/experiments/gemma4_rollback_20task/tasks_20_manifest.json` (`sha256: 301b551a...`).

Running `podman images` confirms that 0 of 20 `docker.io/alexgshaw/*` `TB20` container images are cached locally (only `searxng/searxng:latest` at 271 MB is resident). Furthermore, `podman info` places `GraphRoot` at `/home/omen/.local/share/containers/storage` on `/home` (30 GB free). Pulling the full 20-task suite consumes roughly 11.27 GB of image layers (`custom-memory-heap-crash` alone is 4,152.8 MB, `prove-plus-comm` is 1,238.6 MB, `extract-elf` is 985.9 MB, and `crack-7z-hash` is 723.6 MB). Any containerized `TB20` evaluation must relocate Podman storage to `/mnt/storage` (156 GB free) or restrict pulls to the 8 lightweight failed tasks below 500 MB (totaling 1.79 GB).

Local `TB20` receipts (`arch_matrix_20task_receipt.json` and `REPORT.md`) also reveal direct cross-family complementarity. Both `Gemma-4 26B-A4B` (`gemma4_armA_decjz`, `gemma4_armC_selective_rb`) and `Qwen3.5-9B` (`qwen35_arm0_vanilla`, `qwen35_armA_decjz`, `qwen35_armC_selective_rb`) scored 7 of 20, sharing 6 solved tasks (`fix-git`, `prove-plus-comm`, `openssl-selfsigned-cert`, `nginx-request-logging`, `git-leak-recovery`, `multi-source-data-merger`) while splitting cleanly on two tasks:

1. `Gemma-4 26B-A4B` solved `vulnerable-secret` (extracting an XOR-obfuscated ELF secret via `readelf`/`objdump`), whereas `Qwen3.5-9B` failed it.
2. `Qwen3.5-9B` solved `constraints-scheduling` (multi-calendar ICS constraint satisfaction) across all three Qwen arms, whereas `Gemma-4 26B-A4B` hit `kv_exhausted` at turn 9 (`ab_20task_run2_receipt.json`) or `stalled_4_consec_failures` (`offline_forensic_replay.json`).

This non-overlapping solve pair on identical prompts provides local empirical support for heterogeneous `Gemma-4` and `Qwen3.5` collaboration via 232 B `OECP-2` witnesses.

| Task ID | Image (MB) | Verify (s) | `ab_20task_run2` Stop (Turns) | `forensic_replay` Stop | Single-Track Failure Mode (`B=1`) | Native `LlbWorldStm` Executable Without Docker |
|---|---|---|---|---|---|---|
| `largest-eigenval` | 210.6 | 2.58 | `kv_exhausted` (14) | `max_turns` | Commits to a slow or real-only solver for non-normal complex matrices (`N<=10`) instead of racing analytical/LAPACK/shifted-QR kernels | Yes (`python3` + `numpy` / C11 LAPACK) |
| `raman-fitting` | 119.3 | 8.58 | `max_turns` (16) | `max_turns` | Locks onto wrong baseline subtraction and initial peak coordinates on noisy G+2D graphene spectrum | Yes (`python3` + `numpy`/least-squares) |
| `polyglot-c-py` | 329.7 | 10.04 | `max_turns` (16) | `max_turns` | Mutates a single fragile C/Python comment-masking trick that breaks either `gcc` or `python3` syntax | Yes (`gcc 15.2` + `python3 3.14` in `<80 ms`) |
| `regex-log` | 76.9 | 11.56 | `max_turns` (16) | `max_turns` | Greedy regex lookahead fails edge cases where multiple dates and forged IPv4 strings co-occur on one line | Yes (`python3` `re` + adversarial fuzzer) |
| `sanitize-git-repo` | 351.1 | 11.69 | `kv_exhausted` (15) | `max_turns` | Corrupts working tree or leaves reachable blob history while rewriting fake AWS/HF/GitHub tokens | Yes (`git` repo inside `/tmp` sandbox) |
| `constraints-scheduling` | 137.2 | 15.54 | `kv_exhausted` (9) | `stalled_4_consec` | Manual text scan drops one ICS/preference constraint; solved cleanly by `Qwen3.5-9B` | Yes (`python3` CSP solver) |
| `db-wal-recovery` | 485.5 | 24.53 | `max_turns` (16) | `max_turns` | Corrupts byte offsets when patching byte-shifted/XORed SQLite `-wal` frame headers from a single hypothesis | Yes (`sqlite3 3.50.2` + `python3` binary parser) |
| `merge-diff-arc-agi-task` | 76.9 | 29.52 | `max_turns` (16) | `max_turns` | Mis-merges two git bundles before inferring the underlying ARC grid rule on hidden `test.json` | Yes (`git` + `python3`) |
| `extract-elf` | 985.9 | 16.46 | `kv_exhausted` (13) | `kv_exhausted` | Floods context window dumping raw hex sections while reconstructing `extract.js` | Partial (requires Node/ELF fixture) |
| `overfull-hbox` | 539.7 | 11.66 | `max_turns` (16) | `max_turns` | Local greedy word replacements oscillate line breaks across paragraphs under strict `synonyms.txt` rules | Requires TeXLive (`pdflatex`) |
| `crack-7z-hash` | 723.6 | 19.30 | `max_turns` (16) | `max_turns` | Wastes turns on wrong hash extraction/dictionary flags | Partial (`7z` / hash cracking tools) |
| `cobol-modernization` | 557.9 | 18.88 | `max_turns` (16) | `max_turns` | Mis-translates fixed-width COBOL `PIC` record arithmetic and file overwrite semantics into Python | Yes once fixture extracted (`python3`) |
| `custom-memory-heap-crash` | 4,152.8 | 24.16 | `max_turns` (16) | `max_turns` | Chases debug symptoms without isolating release-only (`-O2`/`-O3`) custom allocator UB in `user.cpp` | Image is 4.15 GB; native C/C++ UB tasks avoid pull |

### 1.5 Local GGUF Weights, MTP Assistant, and Co-Residency VRAM Arithmetic

All production weights required for single-model and heterogeneous multi-family experiments reside on `/mnt/storage/models/` and `/var/tmp/`:

| Model Family | Exact Local Path | Exact Size | Role & Engine Readiness |
|---|---|---|---|
| `Gemma-4 26B-A4B` (Instruct) | `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` | 17,090,276,672 B (15.917 GiB) | Primary `G4SuffixBatch` (490.22 tok/s at `B=8`), `G4AgencyBank`, `Inv-Q-Rot` |
| `Gemma-4 4L MTP` Assistant | `/var/tmp/gemma4-assistant/model.safetensors` | 839,427,840 B (800.5 MiB) | 425.3 MiB VRAM in `q8_all`; 254.14 tok/s overall and 326.86 tok/s Math serial decode |
| `Gemma-4 E4B` (Dense/Small) | `/mnt/storage/models/gemma-4-e4b-it-obliterated-q4_k_m.gguf` | 5,302,255,840 B (4.938 GiB) | Secondary small Gemma-4 checkpoint |
| `Qwen3.5-9B` (Instruct `Q8_0`) | `/mnt/storage/models/qwen3.5-9b/Qwen3.5-9B-Q8_0.gguf` | 9,527,502,048 B (8.873 GiB) | Primary Qwen3.5 checkpoint wired to `test_qwen_gdn_unroll.c` and `qwen35_engine.cu` |
| `Qwen3.5-9B-Base` (`Q8_0`) | `/mnt/storage/models/qwen35-9b-base/Qwen3.5-9B-Base-Q8_0.gguf` | 9,786,060,352 B (9.114 GiB) | Base pretrained Qwen3.5-9B checkpoint |
| `Qwen3.5-9B` (`Q3_K_M`) | `/mnt/storage/models/qwen3.5-9b/Qwen3.5-9B-Q3_K_M.gguf` | 4,673,643,744 B (4.353 GiB) | Compact 9B checkpoint capable of co-residing in 24 GiB VRAM alongside `Gemma-4 26B-A4B` |
| `Qwen3.5-4B` (Instruct `Q8_0`) | `/mnt/storage/models/qwen35-4b/Qwen3.5-4B-Q8_0.gguf` | 4,482,403,488 B (4.175 GiB) | High-precision 4B Qwen3.5 GDN checkpoint (4.18 GiB), co-resident capable |
| `Qwen3.6-35B-A3B` (`IQ4_XS`) | `/mnt/storage/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` | 17,730,509,792 B (16.513 GiB) | Frontier 35B-A3B MoE+GDN model (`host/llb_qwen4.{h,cuh}`) |

Two operational constraints govern Qwen3.5 experiments. First, `/mnt/storage/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf` is a broken 76-byte symlink pointing to a deleted file; scripts must bind `Qwen3.5-9B-Q8_0.gguf`, `Qwen3.5-9B-Q3_K_M.gguf`, or `Qwen3.5-4B-Q8_0.gguf`. Second, native Eureka Qwen3.5 CUDA session code already exists in `/home/omen/worktrees/eureka-minsky-omega-join/tools/qwen35_engine.cu` and `tests/qwen35_minsky_session.c`, and Wave 3 `W3-PI` landed `O(1)` deferred GDN recurrent state commit (2.27x speedup vs `S_ring` at commit `2a7bbdf4`). However, `Gemma-4 26B-A4B Q4_K_XL` (15.92 GiB) plus `Qwen3.5-9B-Q8_0` (8.87 GiB) totals 24.79 GiB before KV caches, exceeding the 24.0 GiB RTX 3090 physical ceiling. Single-GPU co-resident runs must pair `Gemma-4 26B-A4B` with `Qwen3.5-4B-Q8_0` (20.10 GiB combined weights) or `Qwen3.5-9B-Q3_K_M` (20.27 GiB combined weights). Full `Qwen3.5-9B-Q8_0` witness exchange requires phase-multiplexed GPU turns or dual-node TCP `OECP-2` workers.

### 1.6 Verdict Gates v2 (`v2core.py`), `ELPIS-MARGINS.md`, and the 2,304-Position Quality Battery

The machine-wide quality-gate stack is verified at `/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/`:

1. Canonical evaluator: `/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/tools/v2core.py` (pure NumPy, deterministic block bootstrap `B=4000`, `seed=20261016`, percentile 90% confidence intervals).
2. Specifications and probe tools: `VERDICT-RULES-V2.md`, `ELPIS-MARGINS.md`, and the `llama.cpp` teacher-forced probe logit dumper at `/home/omen/lab/fabric/runs/wave-best/P2PRIME/tools/lcdump.c`.
3. Paired pass gates (reference `R`, industry-class floor `F`, candidate `C` on identical teacher-forced positions): `V-KL` (`CI90_hi <= 1.25`), `V-T1` (`CI90_lo >= -2.0 pt` for `PASS`, `>= -0.5 pt` for `EQUIV`), `V-NLL` (`<= 0.05 nat`), and `V-FLIP` (model-specific margin `m = 2 * rms(marg_Fa - marg_F)`, exact one-sided McNemar `p >= 0.0125`).

Section 2 of `VERDICT-RULES-V2.md` establishes that 2,304 matched positions (36 prompts x 64 positions, or 72 prompts x 32 positions, resampled in contiguous blocks) give at least 88% power at a 10% floor. That sample size holds false-FAIL rates at or below 5%, curing the 1.8 pt CI half-width seen at 757 positions in `P2PRIME`. Two local pitfalls must be prevented in Ceiling 6.0's `W1-A` 2,304-position signoff. First, `RULES-BETTER-REPORT.md` records empty lines 19 and 39 in `/home/omen/scratch/best-prefill-9b/sets/s2kb`; every prompt in the 36-prompt multi-domain battery must assert non-empty text before preregistration hashing. Second, `P2PRIME-REPORT.md` shows that an internal decode micro-knob with `KL = 9.6e-9` creates a degenerate near-zero floor. Per `VERDICT-RULES-V2.md` Rule F1/F2, comparator `F` must exhibit at least 1% top-1 disagreement with `R` (or `mean KL > 0` with at least 5 flips), using `llama.cpp` CUDA (`lcdump.c`) or a shipped `--fast` / `Q8_0` class comparator on the same 2,304 positions.

---

## 2. 2025 to December 2026 Frontier Arena Scan (Beyond AIME)

We evaluated late-2025 through December 2026 primary literature across four candidate power arenas to identify where Minsky-Omega's parallel KV sharing, transactional world rollback, and Belnap witness lattice outperform flat `B=1` decoding and uncoordinated `B=8` sampling.

### 2.1 Arena A: Formal Theorem Discovery, Subgoal Proof Synthesis, and Vericoding in Lean 4

Recent formal-reasoning benchmarks show a steep gap between single-shot whole-proof generation and compositional subgoal decomposition under live kernel feedback:

1. `VERINA` (*Verifiable Code Generation Arena*, 2025-2026, ~189 Lean 4 tasks) and `CLEVER` (2025-2026, ~161 Lean 4 tasks): Unlike `Mathlib`-heavy contest suites such as `miniF2F-Lean4` or `PutnamBench`, `VERINA` and `CLEVER` test *vericoding* in pure Lean 4. Models synthesize an executable function, a non-computable `Prop` specification, and a formal equivalence proof; single-shot pass rates drop sharply whenever one helper invariant fails.
2. `ReuF2F` (*Benchmarking Coding Agents on Formalized Undergraduate Research Problems*, `arXiv:2610.27046`, October 2026): Evaluates multi-lemma research formalizations requiring helper-lemma decomposition and iterative file state management.
3. `Seed-Prover 1.5` (`arXiv:2512.17260`, December 2025): Shows that sharing verified intermediate lemmas across parallel trajectories cuts redundant tactic search on formal benchmarks.

Pure `lean-4.37.1` (`Init`/`Std`) checks vericoding and inductive mathematical specs in 211.3 ms locally with 0 B of `Mathlib` downloads. Decomposing a theorem into an `LlbProofDag` lets 8 `G4SuffixBatch` agencies attack distinct subgoals or induction schemas (`omega`, structural recursion, bitwise `decide`) in parallel. Proven subgoals broadcast immediately via 232 B `OECP-2` witnesses (11.62 us RTT) so siblings import verified helpers without re-deriving them.

### 2.2 Arena B: Verified C/SIMD/Algorithmic Discovery and Optimization

Evolutionary coding studies in 2025 and 2026 establish verified performance optimization as a strong discriminator for parallel agent runtimes while exposing two failure modes:

1. `AlphaEvolve` (DeepMind, 2025) and `OpenEvolve` (MAP-Elites open implementation, 2025-2026): Combine LLM mutations with automated correctness and cycle evaluators to discover faster matrix kernels and scheduling algorithms.
2. `AlgoTune` (`arXiv:2507.15887v4`, Press et al., NeurIPS 2025/2026): Scores agents across 154 numerical optimization tasks by verified speedup over reference implementations on held-out test inputs.
3. `KernelBench-Verified` (`arXiv:2607.16241`, June 2026) and `Efficiency Hallucination` (`arXiv:2609.14839`, September 2026): Show that optimization agents claim false speedups by dropping edge cases or triggering undefined behavior unless gated by adversarial tests and sanitizers.
4. `HPCAgent-Bench` (`arXiv:2610.20673v2`, October 2026) and `Pattern-Driven Evaluation of LLM Code Optimization` (`arXiv:2610.24835`, October 2026): Demonstrate that durable speedups require compiler-transcendent semantic transforms (memory transposition, cache blocking, branchless SWAR/SIMD, asymptotic reduction) beyond `gcc -O3`.
5. `Feedback Is Not a Free Lunch: The Exploration Cost of Auxiliary Information in Agentic Algorithm Discovery` (`arXiv:2612.36306`, December 22, 2026, Zhang et al.): Proves empirically that feeding execution traces and profiler logs into a sequential `B=1` agent causes premature exploitation and trajectory anchoring. Sequential agents hill-climb local constants of their initial algorithm and miss faster algorithmic basins unless paired with isolated exploratory branches.

`arXiv:2612.36306` directly motivates Minsky-Omega's parallel cognitive stack. `G4AgencyBank` (`alpha=0.35`, 8 of 8 distinct greedy continuations) launches 8 structural algorithmic families concurrently inside 0.341 ms `LlbWorldStm` sandboxes. `POP` repulsive de-anchoring breaks local-optimum trapping, while `LlbOmegaTx` commits a candidate only when it passes functional plus `clang-21 -fsanitize=address,undefined` checks and beats the incumbent median nanosecond receipt.

### 2.3 Arena C: Multi-File Systems, Security, and Sanitizer Bug-Repair Engineering

Recent systems-agent benchmarks explain why linear `B=1` agents fail on stateful debugging and vulnerability repair:

1. `Terminal-Bench` (*Benchmarks as Software*, `arXiv:2611.08417`, November 2026, Buchanan, Zhou, Linderman, and Re): Formalizes stateful CLI tasks (`TB20`) where destructive file edits, binary forensics, and finite KV budgets interact. As shown in Section 1.4, flat `Gemma-4 26B-A4B` fails 13 of 20 `TB20` tasks after early hypotheses pollute workspace state or exhaust KV.
2. `SWE-Bench Pro V2` (`arXiv:2610.24206v2`, October 2026) and `The Spec-Test Coverage Gap` (`arXiv:2611.31839`, November 2026): Show that testing competing root-cause patches against behavioral invariants overcomes underspecified bug descriptions.
3. `Vul4Py` (`arXiv:2608.00692`, August 2026): Enforces a dual security oracle where a Proof-of-Vulnerability (PoV) exploit test must flip from FAIL to PASS while full functional regression tests stay PASS.

Native multi-file C11, Python, SQLite, and Git repair tasks exercise 0.341 ms `LlbWorldStm` rollback directly without 4.15 GB Docker pulls. That set covers `Vul4Py` sanitizer repair (`custom-memory-heap-crash` archetype in native C11) alongside lightweight native `TB20` failures (`polyglot-c-py`, `db-wal-recovery`, `regex-log`, `largest-eigenval`, and `constraints-scheduling`). Eight agencies patch binary WAL headers, git histories, or C11 allocators in parallel `tmpfs` clones, rolling back failed mutations in 0.341 ms.

### 2.4 Arena D: Conjecture, Proof, and Counterexample Dual-Oracle Discovery

Four November and December 2026 papers identify bidirectional conjecture-and-refutation as a primary bottleneck in automated discovery:

1. `OpenProblemBench: Counterexample Benchmarking LLMs on Constructing Refutations for Frontier Mathematical Conjectures` (`arXiv:2612.38824`, December 23, 2026, Xiao et al.): Shows that constructing finite counterexamples to plausible false conjectures is distinct from proof search. Standard prover loops waste their entire token budget attempting to prove false statements.
2. `Counterexample-Aware Influence Routing for Budgeted LLM Reasoning` (`arXiv:2612.05356`, December 3, 2026, Zhang et al.): Shows that routing test-time compute toward counterexample checks on high-influence intermediate claims raises solve rate per token.
3. `Thinking Like a Mathematician: Counterexample-Guided Bidirectional Reasoning for Mathematical Discovery` (`arXiv:2611.37608`, November 27, 2026, Huang et al.): Runs forward proof search concurrently with backward counterexample search so refuted subclaims narrow the hypothesis space early.
4. `Action Verification through Conjecture and Refutation for Language Model Agents` (`arXiv:2611.02950`, November 2, 2026, Oh et al.): Verifies candidate agent actions via active refutation prior to irreversible state commits.

Minsky-Omega already implements the exact runtime structures required for Arena D (`W3-PIII` at commit `d38dadd1`). `LlbEvidenceStore` tracks a Belnap 4-state lattice (`UNKNOWN`, `SUPPORTED`, `REFUTED`, `CONFLICTED`) paired with `LlbOutcomeKind`. It strictly separates `EXEC_ERROR` (a compiler or syntax error, which never refutes a mathematical claim) from `MATH_REFUTATION` (a compiled counterexample witness `x*` returning `spec(x*) != cand(x*)` or `conjecture(x*) == false`). Whenever a refuter lane finds `x*`, `DDB` dependency-directed backtracking (95.38% work reduction in `w3_proof_witness_receipt.json`) prunes dependent sibling branches and appends `x*` to the verification suite for the subsequent rollout wave.

---

## 3. Head-to-Head Arena Comparison and Ceiling 6.0 Benchmark Blueprint

### 3.1 Minsky-Omega Primitive Activation Matrix Across Arenas

A Ceiling 6.0 arena should exercise every verified Ceiling 5.0 primitive simultaneously, use deterministic local machine oracles, and require zero multi-gigabyte downloads onto `/home`.

| Minsky-Omega Primitive / Asset | Baseline AIME Contest Math | Arena A: Pure Lean 4.37.1 Vericoding | Arena B: Verified C11/SIMD Optimization | Arena C: Native Multi-File Systems & Bug Repair | Arena D: Conjecture & Counterexample Search |
|---|---|---|---|---|---|
| `G4SuffixBatch` (3.54x `B=8` shared-prefix MoE decode) | High | High (8 tactic / lemma lanes) | High (8 algorithmic basin lanes) | High (8 root-cause patch lanes) | High (6 prover + 2 refuter lanes) |
| `G4AgencyBank` (8/8 greedy diversity + `POP` de-anchoring) | Moderate | High (distinct induction/tactic priors) | Very High (defeats `arXiv:2612.36306` trace anchoring) | High (distinct fault hypotheses) | Very High (prover vs adversarial fuzzer priors) |
| 0.341 ms `LlbWorldStm` CoW filesystem sandboxes | Unused (0%) | Moderate (scratch `.lean` files) | Very High (multi-file C11 builds + cycle runs) | Very High (destructive WAL/Git/C11 edits) | High (compiled C/Lean counterexample harnesses) |
| Belnap `LlbEvidenceStore` (`MATH_REFUTATION` vs `EXEC_ERROR`) | Weak (no mid-step oracle) | High (false helper lemma vs Lean syntax error) | High (wrong output on `x*` vs compiler typo) | High (ASan/PoV crash witness vs build error) | Defining mechanism (`arXiv:2612.38824`, `2611.37608`) |
| `LlbProofDag` + 232 B `OECP-2` + `DDB` nogood pruning | Weak (monolithic trace) | Defining mechanism (compositional sublemmas) | Moderate-High (shared verified helper kernels/tests) | Moderate (shared diagnostic facts + PoV inputs) | Defining mechanism (kill dependent claims on refutation) |
| `LlbOmegaTx` atomic cross-resource commit | Unused | High (commit verified lemma + KV continuation) | Defining mechanism (strict correctness + speedup ratchet) | Defining mechanism (dual PoV + regression commit) | High (atomic lattice + DAG state transition) |
| Heterogeneous `Gemma-4` + `Qwen3.5` (`W3-PI` GDN + `OECP-2`) | Redundant | High (tactic diversity across model families) | High (symbolic C11 vs mathematical transform priors) | Proven on disk (`vulnerable-secret` vs `constraints-scheduling`) | High (cross-family conjecture vs refutation) |
| Local Oracle Determinism & Latency | String match only | `lean-4.37.1` (211.3 ms, 0 B download) | `gcc -O3` + `clang-21` ASan/UBSan (`<140 ms`) | Native `gcc`/`clang-21`/`python3`/`sqlite3`/`git` (`<250 ms`) | Compiled C11 / Lean `#eval` check (`<100 ms`) |
| `/home` Disk Footprint (30 GB free limit) | `<1 MB` | `<5 MB` (zero `Mathlib`) | `<20 MB` in `/tmp` | `<50 MB` in `/tmp` (0 Docker pulls if native) | `<10 MB` in `/tmp` |

### 3.2 Key Architectural Synthesis: Arena D as the Cross-Cutting Protocol

Arena D acts directly as the epistemic execution protocol that upgrades both Systems/Algorithmic Synthesis (Arenas B and C) and Formal Lean 4 Vericoding (Arena A). Whenever `B=8` agencies launch from a shared prefix in `G4SuffixBatch`, the batch splits cleanly by role:

1. Lanes 0 through 5 (6 Builder or Prover Agencies): Steered by distinct `G4AgencyBank` router bias cartridges (`b_f`), these lanes synthesize competing implementations, patches, or Lean 4 lemma proofs inside isolated 0.341 ms `LlbWorldStm` sandboxes.
2. Lanes 6 and 7 (2 Adversarial Refuter or Fuzzer Agencies): Steered by adversarial refutation cartridges, these lanes synthesize boundary inputs, aliasing/overflow edge cases, or finite counterexamples `x*` checked against the executable reference specification.
3. Belnap and `LlbOmegaTx` Coupling: Valid counterexamples `x*` enter `LlbEvidenceStore` as permanent `MATH_REFUTATION` witnesses, blocking reward-hacked kernels (`KernelBench-Verified`) and false helper lemmas (`OpenProblemBench`), while compiler typos stay isolated as `EXEC_ERROR`. `LlbOmegaTx` commits a candidate only when it passes the base suite, all accumulated refuter witnesses, and the strict target metric (`lean-4.37.1` exit code 0, zero sanitizer errors, or median nanosecond speedup).

### 3.3 Recommended Ceiling 6.0 Two-Suite Power Research Benchmark

To keep total RTX 3090 benchmark runtime compact, reproducible, and free of Docker or `Mathlib` disk bloat, we recommend locking a Two-Suite Ceiling 6.0 Power Arena (24 to 30 deterministic tasks total, zero network dependencies).

#### Suite 1 (Primary Systems and Algorithmic Arena: Fused Arenas B, C, and D)

Suite 1 comprises 12 to 16 native tasks in `LlbWorldStm` split across two balanced tracks:

1. Track 1A (Compiler-Transcendent C11 Algorithmic Optimization, 6 to 8 tasks): Each task provides a clean reference C11 baseline (`ref.c`) compiled at `gcc -O3 -march=native` that is algorithmically or layout-suboptimal. Representative families include pointer-chasing DP, unblocked stencil recurrences, bitboard/GF(2) convolutions, modular transforms, bounded CSP solvers, and branch-heavy automata. Candidate `cand.c` submissions must pass `gcc 15.2.1 -O3` and `clang-21 -fsanitize=address,undefined -fno-sanitize-recover=all`. They must match `ref.c` across public vectors, live Refuter-lane witnesses, and a locked holdout oracle, ratcheting `LlbOmegaTx` strictly on pinned-core median `CLOCK_MONOTONIC_RAW` speedup (`>= 2.0x` to `10.0x+` across 15 repeats).
2. Track 1B (Stateful Multi-File Systems and Sanitizer Bug Repair, 6 to 8 tasks): Runs natively inside 0.341 ms `LlbWorldStm` without Podman pulls. It pairs native `TB20` flat-Gemma-4 failure archetypes (`polyglot-c-py`, `db-wal-recovery`, `largest-eigenval`, `regex-log`, and `constraints-scheduling`) with multi-file C11 sanitizer repair tasks (`custom-memory-heap-crash` release-only allocator UB, ring-buffer integer overflow, and parser state-machine corruption). Every task enforces a `Vul4Py` dual oracle where the PoV crash/exploit flips to PASS while all functional and Refuter-lane tests remain PASS.

#### Suite 2 (Co-Primary Formal Discovery Arena: Fused Arenas A and D)

Suite 2 comprises 10 to 12 tasks checked in 211.3 ms by pure `lean-4.37.1` with 0 B of `Mathlib` dependencies:

1. Track 2A (Compositional Vericoding and Helper-Lemma DAGs, 6 to 8 tasks): Modeled on `VERINA`, `CLEVER`, and `EffortlessEureka` (`SpecVerify.lean`). Each task supplies a pure Lean 4 `Prop` specification covering ring-buffer CoW slot invariants, permutation involutions, DP optimality recurrences, interval disjointness, or lattice fixed points. Agencies synthesize an executable Lean 4 function and prove a multi-lemma `LlbProofDag` (0 `sorry`, 0 custom `axiom` via `#print axioms`), sharing proven helpers via 232 B `OECP-2` packets.
2. Track 2B (Open-Truth Conjecture Triage, 4 tasks): Modeled on `OpenProblemBench` (`arXiv:2612.38824`) and `arXiv:2611.37608`. Half of the statements are true theorems requiring a `lean-4.37.1` kernel proof (`SUPPORTED`), and half are subtly false boundary conjectures requiring an `#eval`-verified counterexample witness (`REFUTED` via `MATH_REFUTATION`). Prover-only loops stall on the false half, whereas the 6-Prover plus 2-Refuter `G4SuffixBatch` split resolves both outcomes cleanly.

### 3.4 Mandatory Matched-Budget Experimental Controls (Preventing Compute Confounds)

Ceiling 6.0 arena evaluations must never compare `B=8` parallel compute against one-eighth as much `B=1` serial compute. Every suite run must preregister three arms evaluated under both matched wall-clock seconds and matched `LlbWorkMeter` token budgets:

1. Arm 1 (Flat Serial Agent, `B=1`): Single-lane `Gemma-4 26B-A4B` (with `4L MTP` draft acceleration where applicable) running sequential execute-observe-retry turns for the exact same total wall-clock budget and a matched total token slice. This arm directly quantifies sequential trace anchoring (`arXiv:2612.36306`) and workspace/context pollution.
2. Arm 2 (Uncoordinated Parallel Best-of-N Sampling, `B=8` `G4SuffixBatch`): Uses the identical `B=8` `G4SuffixBatch` CUDA kernel (3.54x decode throughput) with stochastic sampling (`T=0.7`) across 8 isolated sandboxes. It disables `G4AgencyBank` steering (`alpha=0`), Refuter-lane Belnap counterexample sharing, `POP` repulsive de-anchoring, and `LlbProofDag`/`OECP-2` witness broadcast, isolating silicon batching from cognitive coordination.
3. Arm 3 (Full Minsky-Omega Society-of-Mind, `B=8` `G4SuffixBatch` + Transactional Stack): Enables `G4AgencyBank` (`alpha=0.35`, 6 Builder/Prover + 2 Refuter lanes) and 0.341 ms `LlbWorldStm` CoW sandboxes. It couples Belnap `LlbEvidenceStore` (`MATH_REFUTATION` vs `EXEC_ERROR`), `DDB` nogoods, `LlbProofDag` / 232 B `OECP-2` witness broadcast, and `LlbOmegaTx` atomic ratcheting. An optional Arm 3H heterogeneous ablation pairs `Gemma-4 26B-A4B` with co-resident `Qwen3.5-4B-Q8_0` / `Qwen3.5-9B-Q3_K_M` (or phase-multiplexed `Qwen3.5-9B-Q8_0`) on cross-family tasks such as `constraints-scheduling` and `vulnerable-secret`.

---

## SUMMARY

1. Local Verification Assets Ready (0 B Downloads Needed): Pure `lean-4.37.1` verifies 203-line inductive proofs in 211.3 ms median (1.74x faster than `lean-4.16.0` at 367.8 ms) with zero `Mathlib` packages cached. Native `gcc 15.2.1`, `clang-21` (`-fsanitize=address,undefined`), `Python 3.14.2`, `numpy`, and `SQLite 3.50.2` run inside 0.341 ms `LlbWorldStm` `/tmp` sandboxes.
2. Storage and Container Traps Identified Before Execution: `/home` sits at 97% capacity (30 GB free) while `podman images` holds 0 of 20 `TB20` images (11.27 GB full suite; 4.15 GB for `custom-memory-heap-crash`) with `GraphRoot` on `/home`. Running native C11/Python/SQLite/Git tasks in `LlbWorldStm` and pure `lean-4.37.1` core avoids `Mathlib` and Docker disk exhaustion while cutting sandbox reset latency by over 2,900x.
3. Model and `v2core.py` Readiness Confirmed: `Gemma-4 26B-A4B` (15.92 GiB), `4L MTP` assistant (800.5 MiB), `Qwen3.5-9B-Q8_0` (8.87 GiB; `Qwen3.5-9B-Q4_K_M.gguf` is a broken symlink), `Qwen3.5-9B-Q3_K_M` (4.35 GiB), `Qwen3.5-4B-Q8_0` (4.18 GiB), and `Qwen3.6-35B-A3B` (16.51 GiB) reside on `/mnt/storage/models`. Single-GPU 24 GiB co-residency with `Gemma-4 26B-A4B` fits `Qwen3.5-4B-Q8_0` or `Qwen3.5-9B-Q3_K_M`, whereas `Qwen3.5-9B-Q8_0` (24.79 GiB combined weights) requires phase-multiplexed or dual-node `OECP-2` execution. `v2core.py` (`n=2304` non-empty positions, `B=4000`, `seed=20261016`, non-degenerate floor per Rule F1/F2) is ready for `W1-A` signoff.
4. Recommended Ceiling 6.0 Power Arenas: Replace integer contest math with a Two-Suite Deterministic Oracle Benchmark under matched wall-clock and `LlbWorkMeter` 3-arm controls (Flat `B=1` vs Uncoordinated `B=8` Best-of-N vs Full Minsky-Omega 6+2 Builder/Refuter Society-of-Mind). Suite 1 pairs compiler-transcendent C11 speedup (`AlgoTune` / `AlphaEvolve` / `arXiv:2612.36306` de-anchoring) with multi-file `clang-21` ASan/UBSan and native `TB20`-archetype repair in `LlbWorldStm`. Suite 2 pairs pure `lean-4.37.1` compositional vericoding (`VERINA` / `CLEVER`) with open-truth conjecture/counterexample triage (`OpenProblemBench` `arXiv:2612.38824`, `arXiv:2611.37608`, `arXiv:2612.05356`) over `LlbProofDag`, Belnap `LlbEvidenceStore`, `DDB` nogoods, and 232 B `OECP-2` witnesses.
