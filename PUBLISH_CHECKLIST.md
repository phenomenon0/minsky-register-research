# Release & Publish Checklist — Minsky Register Runtime

> **DRAFT-FIRST GUARDRAIL:** Do **NOT** execute any remote creation, `git push`, HuggingFace upload, or arXiv submission command in this file until **explicit final owner sign-off**. All commands below are staged for copy-paste execution after local QA completes.

---

## 0. Local Pre-Flight Gates (Run Before Any Network Action)

```bash
cd /home/omen/minsky-register-research

# 1. Verify standalone C11 runtime tests (3,203 + 1,200 = 4,403 checks, 0 warnings)
make test

# 2. Verify Clang ASan + UBSan + LeakSanitizer (0 errors, 0 leaks)
make sanitize

# 3. Verify HF JSONL dataset schemas, exact scores, YAML card & SHA-256 checksums
make verify-dataset
(cd hf_dataset && sha256sum -c SHA256SUMS.txt)

# 4. Verify synced publication artifacts exist in blog/ and paper/
ls -la blog/ paper/

# 5. Verify zero secrets, stray binaries, or unintended ignored files
git status --short
grep -rnE '(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9]{20,}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)' . \
  --exclude-dir=.git || echo "Secret scan CLEAN"

# 6. Verify git author identity & create clean signed initial commit (after QA sign-off)
git config user.name  "phenomenon0"
git config user.email "jethro.adeniran@gmail.com"
git add -A
git status --short
git commit -s -m "Initial release: Minsky Register Runtime, receipts, formal paper, blog & HF dataset"
```

---

## 1. Create & Push Public GitHub Repository *(Run Only After Final Owner Sign-Off)*

```bash
cd /home/omen/minsky-register-research

# Verify GitHub CLI authentication maps cleanly to @phenomenon0
gh auth status

# Create public repository and push main branch
gh repo create phenomenon0/minsky-register-research \
  --public \
  --description "Minsky Register Runtime: Call-Stack Rollback, Compressed Recurrent Snapshots, and Deterministic Counter-Guarded Decoding for Hybrid Transformer-SSM Inference" \
  --source=. \
  --remote=origin \
  --push

# Verify remote state
gh repo view phenomenon0/minsky-register-research --web
```

---

## 2. Create & Upload HuggingFace Dataset *(Run Only After Final Owner Sign-Off)*

```bash
cd /home/omen/minsky-register-research

# Verify HuggingFace CLI authentication (or login interactively)
huggingface-cli whoami

# Create dataset repository (Apache-2.0)
huggingface-cli repo create minsky-register-trajectories --type dataset

# Upload ONLY the verified hf_dataset/ directory (README.md, SHA256SUMS.txt, data/*.jsonl)
huggingface-cli upload phenomenon0/minsky-register-trajectories \
  ./hf_dataset . \
  --repo-type dataset \
  --commit-message "Initial verified release: 194 AIME 2025 + 24 Code Recall trajectories + 46-row hardware matrix"

# Post-upload smoke check from a clean Python environment
python3 - <<'EOF'
from datasets import load_dataset
for cfg, expected in [("aime2025", 194), ("code_recall", 24), ("hardware_matrix", 46)]:
    ds = load_dataset("phenomenon0/minsky-register-trajectories", cfg, split="test")
    assert len(ds) == expected, f"{cfg}: expected {expected}, got {len(ds)}"
    print(f"HF Hub verified {cfg}: {len(ds)} rows")
EOF
```

---

## 3. Prepare & Submit arXiv LaTeX Bundle *(Run Only After Final Owner Sign-Off)*

arXiv requires clean LaTeX sources (no pre-compiled `.pdf`, `.aux`, `.log`, `.out`, or `.fls` files). Stage and test-compile the tarball in `/tmp` before uploading:

```bash
# 1. Stage clean LaTeX source bundle in /tmp (do not pollute repo)
rm -rf /tmp/minsky-arxiv-stage /tmp/minsky-arxiv-test
mkdir -p /tmp/minsky-arxiv-stage /tmp/minsky-arxiv-test

cp /home/omen/minsky-register-research/paper/minsky_register_runtime.tex /tmp/minsky-arxiv-stage/
# Copy any supporting .bib, .sty, or figure assets if present in paper/
(
  cd /home/omen/minsky-register-research/paper
  find . -maxdepth 2 \
    \( -name '*.bib' -o -name '*.bbl' -o -name '*.sty' -o -name '*.cls' -o -name '*.png' -o -name '*.jpg' \) \
    -exec cp --parents -t /tmp/minsky-arxiv-stage/ {} + 2>/dev/null || true
)

# 2. Package arXiv tarball
tar -czf /tmp/minsky-register-runtime-arxiv.tar.gz -C /tmp/minsky-arxiv-stage .
tar -tzvf /tmp/minsky-register-runtime-arxiv.tar.gz

# 3. Clean-room compile check (must produce 0 errors and 0 undefined references/citations)
tar -xzf /tmp/minsky-register-runtime-arxiv.tar.gz -C /tmp/minsky-arxiv-test
(
  cd /tmp/minsky-arxiv-test
  pdflatex -interaction=nonstopmode -halt-on-error minsky_register_runtime.tex
  pdflatex -interaction=nonstopmode -halt-on-error minsky_register_runtime.tex
  grep -iE 'undefined|error|overfull \\hbox' minsky_register_runtime.log || echo "LaTeX log CLEAN"
)

# 4. Upload /tmp/minsky-register-runtime-arxiv.tar.gz via https://arxiv.org/submit
#    - Suggested Primary Category:   cs.DC (Distributed, Parallel, and Cluster Computing) or cs.LG
#    - Suggested Cross-List:         cs.LG, cs.CL, cs.AR
#    - License:                      arXiv.org perpetual, non-exclusive license (or CC BY 4.0)
#    - Code & Dataset URL in Comments: https://github.com/phenomenon0/minsky-register-research
```
