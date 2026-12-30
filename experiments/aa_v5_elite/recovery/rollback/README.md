# Qwen hybrid state restoration

This is an isolated engineering test of llama.cpp on the same Q8_0 weights as the local AA replay. The [protocol](PREREG.md) fixes the inputs, paired order, elapsed-time boundaries and numerical budget. A successful run would establish only that this backend reproduced the checked decisions after removing an appended scratch branch. It does not measure AA quality, general agent speed, or native Eureka performance.

## Check the implementation without GPU access

Use Python 3.11 or later and the local `~/llama-d1-src` headers and libraries. From this directory run

```sh
sha256sum --check PREREG.sha256 CODE.sha256
python3 -B run.py --cpu-test
```

The runner compiles under `/tmp`. The CPU check links the production target without invoking it. A separate executable links [stand-ins](mock.cpp) for the C API. [CPU receipts](cpu_checks.txt) cover the stock and adapter paths, a close flip, numerical drift, a broken control, a short restore, a skipped attention trim, altered recurrent bytes and failed adapter attachment. These controls exercise the harness and use no model weights.

## Run the separate GPU test

On the local RTX 3090, after other queue work, choose a fresh output path and run

```sh
python3 -B run.py --run --output "$HOME/.cache/omm-aa-dec18/rollback-01"
```

The default runs stock and v3 in separate processes. `--arms stock` or `--arms v3` runs one. The script checks the frozen protocol and source hashes, verifies local GGUF digests, acquires the two house locks with 30-second waits, and starts one probe at a time. It never downloads weights or reads AA inputs or responses. Preserve old output directories. Exit 0 from the GPU command means all requested arms passed. Inspect any nonzero exit for an inconclusive result, failed check or launch issue.

The output directory contains `environment.json` with hashes, one JSON per arm with every paired observation, and separate stderr logs. For each arm, inspect `summary.decision`, `matches`, `comparisons`, `flips`, `max_abs`, `fresh_max_abs` and the per-depth medians. Check `rows` for serialized bytes, zero-based positions and per-step comparisons. Keep a record of blocked and failed runs alongside any successful results. A failed validation can terminate a run before all rows are written.

## Mechanism

The [probe](probe.cpp) uses a host buffer and `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`. In the [hybrid memory implementation](file:///home/omen/llama-d1-src/src/llama-memory-hybrid.cpp) this serializes the recurrent component. After scratch decoding, load that state first. Then `llama_memory_seq_rm` can remove attention records from the parent boundary to the end without attempting to rewind the recurrent branch itself. The [server](file:///home/omen/llama-d1-src/tools/server/server-context.cpp) uses the same ordering for its speculative checkpoint restore. A second serialization checks that the recurrent bytes round-trip, and full-state size plus positions check that the attention suffix was removed. No prefix is replayed on this branch.

The saved data omits logits and sampler state. A mandatory fixed commit produces the next logits after restore, and the comparator uses raw argmax without a sampler. After the first decision, later positions use the reference greedy path so a flip cannot silently change the context. This tests one frame and one fixed adapter at a time. It does not exercise nesting, compressed snapshots, sampling continuation, external side effects or a change of adapter between save and restore.

## SUMMARY

CPU checks verify the probe logic. Only a GPU receipt can establish the observed physical restoration result and its timings.
