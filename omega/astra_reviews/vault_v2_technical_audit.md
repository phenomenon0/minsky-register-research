# V2 Technical & Receipt-Parity Audit (`omega/vault/` Principal-Engineer Monograph Edition)

- **Date:** 2026-12-26
- **Auditor:** Isolated read-only `research` subagent (`25f5a579-3453-4800-ad8a-9f6d9d7c047e`, zero conversation history)
- **Initial Verdict:** `NEEDS-FIXES` (`25,974` words across 25 notes; `0` baby talk/fluff; `0` C11/CUDA ABI size errors across all 26 checked structs; `0` LaTeX/fence/link errors; `9` targeted math/receipt precision mismatches + `1` minor rounding note)
- **Post-Remediation Verdict:** `PASS` (all 10 items closed; `vault_atlas.html` rebuilt; `25/25` `audit_publication.py --register paper` PASS; `0` graph/link/XML/whitespace errors; `0` headless CDP SVG/DOM failures across Desktop `1440×900` Paper & Dark and Mobile `390×844` Paper)

## Remediations Applied & Verified

1. `01-Pillars/Reversible Recurrent State and Deferred Commit.md:51`: removed erroneous `"and MoE"` reference on dense 32-layer `Qwen3.5-9B` (`24` GDN + `8` Attention + dense SwiGLU FFN).
2. `01-Pillars/Orthogonal MoE Steering and Budgeted Search.md:51`: corrected stability-certificate repulsive bias parameter from `alpha = 0.02` to actual `eta = 1e-4`, `max_abs = 1e-4` ($2\|b\|_\infty \le 2\times 10^{-4}$).
3. `01-Pillars/Shared-Prefix Batched MoE Decoding.md:24`: aligned caption ratio to `3.43x` (`27.43 / 8.0` unique experts).
4. `02-Mechanisms/Register-Only Deferred GDN Commit.md:34`: separated allocated VRAM footprint (`60.208 MiB` vs `336.000 MiB`) from per-burst full-accept HBM read/write traffic (`171.747 MiB` vs `384.000 MiB`, `-55.27%`).
5. `02-Mechanisms/Zero-VRAM SWA Ring-Buffer Packing.md:16`: corrected `7 × 520.0 MiB` binary arithmetic from `3.63 GiB` to `3.555 GiB` (76% of `4.685 GiB` free headroom).
6. `02-Mechanisms/Inverse-Query RoPE Rotation.md:40`: corrected 128-pair planar RoPE rotation cost from `4 d_h = 1,024` to `3 d_h = 768` FP32 FLOPs (`2 d_h = 512` SASS FMA/MUL instructions).
7. `02-Mechanisms/Dual-Budget Metering and Knuth 0-1 Arena.md:42,50`: corrected `arm1_bon` per-task speedup range to `1.83–2.40×` (`2.05×` aggregate) and removed raw `ARMED-GPU` tag from body prose.
8. `03-Sources/SO(2) RoPE Group Homomorphism vs Causal Entanglement.md:37,54`: clarified `1,572,864 B` (`1.50 MiB`) as the 384-slot Layer-0 test slice (not full SWA layer) and separated `100.0 MiB` K-only buffer from `200.0 MiB` in-place read+write traffic (`767 GB/s` / `714 GiB/s`).
9. `03-Sources/Reversible Computing, Pebbling and Landauer Conditioning.md:43`: corrected `1,140 × 14.25 MiB` linear checkpointing comparison from `14.59 GiB` (`60.2×`) to exact `15.86 GiB` (`67.1×` above `242.25 MiB`).
10. Closed all 5 right-edge SVG label clips caught by Desktop `1440×900` CDP `svg_dom_audit.js` across 4 SVGs (`SO(2) RoPE...`, `Reversible Computing...`, `Falsification — Active-SWA...`, `Falsification — Tool-Free Rewind...`) and removed `"unlocked"` from SVG text.
