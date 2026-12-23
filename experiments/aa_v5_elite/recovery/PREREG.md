# Qwen AA recovery protocol

Frozen 2026-12-18 before new model inference. This extends the [execution plan](../../../docs/AA_V5_ELITE_MINSKY_PLAN.md). The original 48 tasks have been seen in previous analyses. Results on them are regression measurements only. No training, checkpoint choice or prompt tuning on these tasks. Preserve v1 and v3, even on regressions.

## Arms and outcomes

Use the recovered v3 expert, stock Qwen3.5-9B and the previous v1 expert on identical prompts. Run BF16 on prepaid Colab if available and use Q8_0 locally as a separately reported replication. Never pair scores across precision or backend. Local weights are the Q8_0 GGUF with SHA-256 809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4, LoRAs at unit external scale. Use the original PEFT adapters with a fresh base merge per BF16 arm. Evaluate the fixed stock and v3 arms first. Run v1 as the historical control. Preserve cached generations only for identical prompts, model, seed, temperature, reserve and cap.

1. Re-run [Blind48](file:///mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/blind_panel.json) with one common greedy first attempt per model. Primary v3 versus stock is flat retry versus flat retry. Also report compact reprompt and live Python policies within and across arms. Use the original limit of 6144 tokens per attempt including a 256-token final reserve, seed 2026. Retry at temperature 0.35, top_p 0.95, seed 2027 for flat and compact. Live recovery uses seed 2026 + 31 × turn. Maximum attempts are two for flat and compact, four for live CLI, three for live numerics and two for live terminal. All retries see only public diagnostics and visible answers. Compact retries are fresh prompts. No physical rollback claim.
2. Score the committed answer by withheld tests in a disposable offline sandbox, an actual assertion plus a finite numeric final for science, and the requested action with the right job ID or file, units and value for terminal. Follow the original relative 0.1% tolerance with absolute floor 1e-6, subject to the [task-specific margin practice](file:///home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md). Record historical terminal grades separately. Do not treat a sandbox setup failure as a model miss.
3. Compute the weighted fraction (10 CLI + 15 terminal + 10 offline) / 35. Report paired wins, losses and within-domain resampling with 2000 replicates, seed 2026, central 90% interval. The inherited screening hurdle is at least +4 pp and lower bound above zero. No promotion on this test alone. Repeat retention for stock and v3 on the original 60 STEM and 40 coding items, visible finals only. Report paired deltas. No retroactive margin where the plan left one unspecified.
4. Use the separate [paired terminal control](state_pairs/PREREG.md). Send each original and flipped prompt as a fresh conversation, one greedy decode with the same 6144/256 budget per state. Reuse the identical first generation if present. Count both deliverables correct, irrespective of whether an individual action is easy. No selection from this control.

## Scope

Only prepaid Colab compute or the local locked GPU. No new bills, API purchases or external submissions. A genuine document evaluation must provide the source documents. A Briefcase result needs real files. Neither synthetic Blind48 nor rubric proxies are official index points.

## SUMMARY

Recover missing v3 evaluation and keep comparisons paired. Report the earlier training cutoff, job-state shortcut, retention and all unfinished panels explicitly.
