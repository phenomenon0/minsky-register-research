# Release Pre-Flight QA & Red-Team Closure Receipt — OMEN Minsky Register Runtime v1

- **Date (UTC):** 2026-12-20 *(initial preflight 2026-12-19; red-team & clean-room stage closure 2026-12-20)*
- **Source Repository (untouched):** `/home/omen/minsky-register-research` (`feat/layer12-dense-rlvr` == `main` @ `a857504`; spotless 59-file v1 base @ `70355d300a71c36403e050cfa7f9c54764095540`)
- **Clean-Room Dry-Run Release Stage:** `/var/tmp/minsky-v1-release-stage` *(isolated detached `git worktree` at `70355d3` + 10-file staged release patch; `0` untracked files; `git diff --check` clean)*
- **Staged Patch Artifact:** `/var/tmp/minsky-v1-release-stage.patch` (SHA-256 `72cedeee415d6afbbd9891cad53a4cf1a12cf50dfce500486f9c382a083346fc`)
- **Staged arXiv Bundle:** `/tmp/minsky-register-runtime-arxiv.tar.gz` (`41,203` bytes, SHA-256 `ffc2f055ad27a715f78558016ca57021a65d29b8c32cf35ff7a7f41d3cd433a6`)
- **Mode:** Strictly **DRAFT-FIRST** (`0` commits, `0` pushes, `0` `gh repo create`, `0` `huggingface-cli upload`; `/home/omen/minsky-register-research` tracked history & `experiments/` untouched)
- **Overall Verdict:** **ALL TECHNICAL & RED-TEAM GATES PASS IN `/var/tmp/minsky-v1-release-stage` — READY FOR 60-SECOND OWNER SIGN-OFF SHIP**

---

## 1. Red-Team Defect-Closure Ledger (`#80` + `#78` #4)

Every finding filed by `@red-team` against the v1 release package has been closed and re-verified inside the isolated clean-room stage `/var/tmp/minsky-v1-release-stage`:

| ID | Severity | Finding (`#80` / `#78`) | Status in Clean-Room Stage (`/var/tmp/minsky-v1-release-stage`) | Exact Verification Evidence |
|---|---|---|---|---|
| **RT-1** | **HIGH** | `Makefile:28-31` silent sanitizer failure masking (`;` without `set -e`) & `/tmp` tmpfs quota failure (`12,471M/12,474M`) | **CLOSED** | Added `set -e;` inside `sanitize:` and `TMP_ROOT` fallback (`$TMPDIR` -> `/var/tmp` -> `/tmp`) + `TMPDIR="$(BUILD_DIR)"` for compiler temp files. Bare `make clean && make test && make sanitize` (zero env overrides) now passes `4,403/4,403` cleanly and respects explicit `TMPDIR` overrides. |
| **RT-2** | **HIGH** | `include/llb_minsky_sys1.h` heap buffer overflow on `realloc()` NULL (`:2076-2083`) + 4 runtime defects (`q4_msys_op_reset` KV wipe, `q4_msys_op_spill_load` `push_frame=false` OOM cleanup, fail-closed `temperature>0` without logits, `stop_strings` mid-token sync + `NaN`-safe sampling / `memmem`) | **CLOSED** | Synced verified patched `host/llb_minsky_sys1.h` from `@gemma-cuda-fixer` (`#85`, SHA-256 `e2fde89a20f72b2919f5114edd23e46e05c22cc01543c580009bd8f14e5c74fc`). Passes standalone Clang-21 (`-std=c11 -Wall -Wextra -Wshadow -Wshorten-64-to-32 -Werror`) & GCC-15 (`-std=c11 -Wall -Wextra -Werror`) syntax checks with `0` warnings. |
| **RT-3** | **HIGH** | `receipts/PREREG.sha256` column-2 path `receipts/minsky-register/PREREG.md` broke `(cd receipts && sha256sum -c PREREG.sha256)` | **CLOSED** | Updated path column to `PREREG.md` (same frozen digest `1e62ad0c890acb9ffc5dc7ef1d17cfc7b92b18cbe6ef24bf57f19a96eb9532aa`). Both `(cd receipts && sha256sum -c PREREG.sha256)` (`PREREG.md: OK`) and `make verify-dataset` PASS. |
| **RT-4** | **HIGH** | HuggingFace namespace mismatch (`phenomenon0/minsky-register-trajectories` vs authenticated `jethrovic` / org `OmenWorks`) | **CLOSED** | Aligned `README.md:69`, `hf_dataset/README.md:48,52,56`, and `PUBLISH_CHECKLIST.md:71-85` (`--organization OmenWorks`) to `OmenWorks/minsky-register-trajectories`. Regenerated `hf_dataset/SHA256SUMS.txt` (`README.md` -> `41514f05fa6ffd07...`; all 3 JSONLs byte-identical under `make export-dataset`). `make verify-dataset` and `(cd hf_dataset && sha256sum -c SHA256SUMS.txt)` `4/4` OK. |
| **RT-5** | **MEDIUM** | Leftover workstation paths (`/home/omen/...`, `/mnt/storage/...`), personal email, and dangerous `git add -A` in `PUBLISH_CHECKLIST.md` + benchmark/test scripts; branch/untracked contamination (`feat/layer12-dense-rlvr` + 282 untracked files + `a857504` local paths) | **CLOSED** | Stage built cleanly from spotless 59-file `70355d3` (`0` untracked files, excluding `a857504` and all `experiments/`/`docs/references/`). Scrubbed `/home/omen`, personal email, and `git add -A` from `PUBLISH_CHECKLIST.md`; converted hardcoded paths in `benchmarks/probe_qwen35_9b.py`, `benchmarks/eval_code_recall.py`, and `tests/test_minsky_http.py` to env-configurable defaults (`py_compile` PASS). Full non-receipt grep for `/home/omen`, `/mnt/storage/`, personal email, private IPs, and old `phenomenon0/minsky-register-trajectories` returns **0 hits** (only `.git` worktree pointer). |

---

## 2. Gate-by-Gate Verification Matrix (Verified Inside `/var/tmp/minsky-v1-release-stage`)

| Gate | Command / Method | Result | Evidence / Receipt Details |
|---|---|---|---|
| **1A. C11 Unit Tests (`make test`)** | Bare `make clean && make test` (GCC `15.2.1`) + `make CC=clang test` (Clang `21.1.8`) | **PASS** | `test_minsky_reg`: `3,203` checks, `0` failures; `test_minsky_jump`: `1,200` checks, `0` failures (**`4,403/4,403` PASS**, `0` warnings, zero env overrides needed). |
| **1B. Sanitizers (`make sanitize`)** | Bare `make sanitize` (Clang `21.1.8`, `-fsanitize=address,undefined -fno-sanitize-recover=all`, `ASAN_OPTIONS=detect_leaks=1`, fail-closed `set -e`) | **PASS** | `4,403/4,403` PASS, `0` ASan/UBSan/LSan errors, `0` leaks. Also verified explicit `TMPDIR` override works cleanly. |
| **1C. Strict Clang + IntSan + Valgrind + `llb_minsky_sys1.h`** | Clang `21.1.8` `-Wshadow -Wshorten-64-to-32 -Werror` (`-fsanitize=undefined,integer`), Valgrind `3.27.1`, standalone Clang/GCC syntax check on `include/llb_minsky_sys1.h` | **PASS** | `4,403/4,403` IntSan PASS; Valgrind `206/206` & `28/28` allocs/frees (`0` leaks, `0` errors); patched `include/llb_minsky_sys1.h` (`e2fde89a...`) compiles with `0` warnings under Clang & GCC. |
| **2A. Dataset & Exporter Determinism** | `make export-dataset && make verify-dataset` | **PASS** | `0` diff on `hf_dataset/data/*.jsonl`; `194` AIME (`A1=10/30, B1=15/30, A2=15/30, B=16/30`, trunc `18/53/0`, `push+pop=25.03 ms`), `24` Code Recall (`12/12` both arms, `111->75` calls, `369` resting KV), `46` HW rows (`34` measured / `12` analytical, `0` drift), valid YAML frontmatter, PREREG SHA `1e62ad0c...` OK. |
| **2B. Checksums (`SHA256SUMS.txt` & `PREREG.sha256`)** | `(cd hf_dataset && sha256sum -c SHA256SUMS.txt)` + `(cd receipts && sha256sum -c PREREG.sha256)` | **PASS** | `hf_dataset`: `4/4` OK (`README.md` `41514f05...`, 3 JSONLs unchanged). `receipts/PREREG.sha256`: `PREREG.md: OK`. |
| **3A. Secret Scan** | Strict credential/key/token regex across entire stage (excl. `.git`) | **PASS** | **0 secrets / 0 API keys / 0 private keys.** |
| **3B. Path, Email, Link & Hygiene Scan** | Grep non-receipt tree for `/home/omen`, `/mnt/storage/`, `jethro.adeniran@`, Tailscale IPs, old HF ns; Markdown relative link check; `py_compile`; `git diff --check`; untracked count | **PASS** | **0 workstation path hits** (only worktree `.git` pointer), **0 broken Markdown links** across all 9 `.md` files, `py_compile` PASS (5/5 scripts), `git diff --check` CLEAN, **`0` untracked files** in stage. |
| **4. arXiv Source Tarball & Clean-Room Compile** | Clean-room `pdflatex -interaction=nonstopmode -halt-on-error` x2 from staged `paper/minsky_register_runtime.tex` (`/tmp/minsky-register-runtime-arxiv.tar.gz`) | **PASS** | Single clean `./minsky_register_runtime.tex` (`114,596 B`, embedded `thebibliography`); `18` pages, `333,779 B` (exact byte-size parity with committed PDF), **0 errors, 0 undefined refs/citations, 0 overfull `\hbox`**. |
| **5A. GitHub Auth & Target Repo (Read-Only)** | `gh auth status`, `git config user.name/email`, `gh repo view phenomenon0/minsky-register-research` | **PASS** | Authenticated as **`phenomenon0`** (`repo`, `read:org`, `gist`, `workflow`). Git identity: `phenomenon0 <jethro.adeniran@gmail.com>`. Target repo does not yet exist (`404`, ready to create). |
| **5B. HuggingFace Auth & Target Dataset (Read-Only)** | `huggingface-cli whoami`, `HfApi().whoami()`, `HfApi().dataset_info(...)` | **PASS** *(aligned)* | Authenticated as **`jethrovic`** (`write` token, orgs: **`OmenWorks`**, `baldiola`). Target `OmenWorks/minsky-register-trajectories` does not yet exist (`404`, ready to create & upload). |

---

## 3. Staged Diff Summary (`/var/tmp/minsky-v1-release-stage` vs `70355d3`)

Full unified diff archived at `/var/tmp/minsky-v1-release-stage.patch` (`sha256: 72cedeee415d6afbbd9891cad53a4cf1a12cf50dfce500486f9c382a083346fc`):

```text
 Makefile                       |  14 +--
 PUBLISH_CHECKLIST.md           |  51 ++++++-----
 README.md                      |   4 +-
 benchmarks/eval_code_recall.py |   2 +-
 benchmarks/probe_qwen35_9b.py  |  36 +++++---
 hf_dataset/README.md           |   6 +-
 hf_dataset/SHA256SUMS.txt      |   2 +-
 include/llb_minsky_sys1.h      | 198 +++++++++++++++++++++++++++++------------
 receipts/PREREG.sha256         |   2 +-
 tests/test_minsky_http.py      |   2 +-
 10 files changed, 209 insertions(+), 108 deletions(-)
```

**Source Repo (`/home/omen/minsky-register-research`) Hygiene Reminder:**
- Untracked working-tree items in `/home/omen/minsky-register-research` (`282` pre-existing post-v1 files = `41.61 MiB`, plus active `experiments/gemma4_rollback_20task/` and this `RELEASE_PREFLIGHT_RECEIPT.md`, incl. `17.84 MiB` third-party MIT AI Memo PDFs under `docs/references/`) remain completely untouched and **MUST NEVER** be staged with `git add -A`.
- Commit `a857504` (`docs/VIDEO_SERIES_GUIDE.md` + `video_series/`, containing local `/home/omen/` and `/var/tmp/fish-s2-cuda-build` paths) is intentionally excluded from the clean v1 stage based on `70355d3`.

---

## 4. 60-Second Ship Commands After Owner Sign-Off *(DO NOT RUN UNTIL APPROVED)*

### Step 1 — Commit & Push Public GitHub Repository Directly from Verified Clean Stage
```bash
cd /var/tmp/minsky-v1-release-stage

# 1. Final local sanity check (should be 0 untracked, 10 modified, all gates green)
git status --short
make test && make sanitize && make verify-dataset
(cd hf_dataset && sha256sum -c SHA256SUMS.txt)
(cd receipts && sha256sum -c PREREG.sha256)

# 2. Create clean release branch `v1-release` -> push as remote `main`
git checkout -B v1-release
git add -u
git commit -s -m "release(v1): align OmenWorks HF namespace, harden sys1/Makefile, and scrub checklist paths"

# 3. Create public repo & push ONLY this clean history to remote `main`
gh auth status
gh repo create phenomenon0/minsky-register-research \
  --public \
  --description "Minsky Register Runtime: Call-Stack Rollback, Compressed Recurrent Snapshots, and Deterministic Counter-Guarded Decoding for Hybrid Transformer-SSM Inference"
git remote add origin https://github.com/phenomenon0/minsky-register-research.git
git push -u origin v1-release:main
gh repo view phenomenon0/minsky-register-research --json name,url,defaultBranchRef,visibility
```

### Step 2 — Create & Upload Verified HuggingFace Dataset (`OmenWorks`)
```bash
cd /var/tmp/minsky-v1-release-stage
huggingface-cli whoami   # verified: jethrovic (orgs: baldiola, OmenWorks)

huggingface-cli repo create minsky-register-trajectories --type dataset --organization OmenWorks -y
huggingface-cli upload OmenWorks/minsky-register-trajectories \
  ./hf_dataset . \
  --repo-type dataset \
  --commit-message "Initial verified release: 194 AIME 2025 + 24 Code Recall trajectories + 46-row hardware matrix"

python3 - <<'EOF'
from datasets import load_dataset
for cfg, expected in [("aime2025", 194), ("code_recall", 24), ("hardware_matrix", 46)]:
    ds = load_dataset("OmenWorks/minsky-register-trajectories", cfg, split="test")
    assert len(ds) == expected, f"{cfg}: expected {expected}, got {len(ds)}"
    print(f"HF Hub verified {cfg}: {len(ds)} rows")
EOF
```

### Step 3 — Upload Verified arXiv Source Tarball
- **Tarball:** `/tmp/minsky-register-runtime-arxiv.tar.gz` (`41,203 B`, SHA-256 `ffc2f055ad27a715f78558016ca57021a65d29b8c32cf35ff7a7f41d3cd433a6`)
- Upload via `https://arxiv.org/submit`:
  - **Primary Category:** `cs.DC` (or `cs.LG`) · **Cross-List:** `cs.LG`, `cs.CL`, `cs.AR`
  - **Comments:** `18 pages. Code & receipts: https://github.com/phenomenon0/minsky-register-research · Dataset: https://huggingface.co/datasets/OmenWorks/minsky-register-trajectories`

### Step 4 — Optional Cleanup After Ship
```bash
git -C /home/omen/minsky-register-research worktree remove /var/tmp/minsky-v1-release-stage
```

---

## SUMMARY

- **All 5 Red-Team Findings (`#80` / `#78` #4) Closed & Re-Verified in `/var/tmp/minsky-v1-release-stage`:**
  1. `Makefile` fixed (`set -e` fail-closed `sanitize:` + `TMP_ROOT` `$TMPDIR` -> `/var/tmp` -> `/tmp` quota-safe default + `TMPDIR="$(BUILD_DIR)"`) — bare `make clean && make test && make sanitize` PASS (`4,403/4,403`, `0` warnings/errors/leaks, Valgrind `206/206` & `28/28` frees).
  2. `include/llb_minsky_sys1.h` synced to `@gemma-cuda-fixer`'s patched revision (`e2fde89a20f72b2919f5114edd23e46e05c22cc01543c580009bd8f14e5c74fc`), closing the OOM `realloc` heap overflow + 4 runtime defects (`0` Clang/GCC `-Werror` warnings).
  3. `receipts/PREREG.sha256` column-2 path fixed (`PREREG.md: OK` under `sha256sum -c` and `make verify-dataset`).
  4. HF namespace aligned across `README.md`, `hf_dataset/README.md`, and `PUBLISH_CHECKLIST.md` to `OmenWorks/minsky-register-trajectories` + refreshed `hf_dataset/SHA256SUMS.txt` (`4/4` OK; `make export-dataset` produces `0` diff on `hf_dataset/data/`).
  5. Clean-room stage built at spotless 59-file `70355d3` (`0` untracked files, excluding `a857504` and all post-v1 `experiments/`/`docs/`), workstation paths & `git add -A` scrubbed (`0` non-receipt `/home/omen`/`/mnt/storage`/personal-email hits, `0` secrets, `0` broken Markdown links, clean `pdflatex` x2 `18`-page compile of `/tmp/minsky-register-runtime-arxiv.tar.gz`).
- **Draft-First Guardrail Honored:** Zero commits, zero pushes, zero remote creations/uploads; `/home/omen/minsky-register-research` tracked history and `experiments/` untouched. Full patch saved at `/var/tmp/minsky-v1-release-stage.patch`.
