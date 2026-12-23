# How much of the AA headline gap could better execution close?

**The first target remains terminal execution.** The [December 17 analysis](file:///home/omen/reports/Minsky%209B%20for%20Artificial%20Analysis.md) estimated that the two terminal benchmarks plus CritPt Hard accounted for 12.665 points of the v5.0.2 difference between Qwen4 35B and Kimi. [AA changed the suite](https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5-1). On v5.1 the two terminal tests alone still explain 9.065 points of the reconstructed 19.0275-point difference. FrontierPhysics adds only 0.300. The estimate for those three areas falls from 58.3% to 49.2%. This comparison is between published peers. We have no complete Minsky 9B index or measured distance to the leader.

## Published targets

The [open-weight comparison](https://artificialanalysis.ai/models/open-source) and profile FAQs were checked December 18, 2026. The [profile snapshot](../experiments/aa_v5_elite/recovery/peer_profiles.json) records values and links. The [calculation](../experiments/aa_v5_elite/recovery/headline_gap.py) and [result](../experiments/aa_v5_elite/recovery/results/headline_gap.json) keep missing entries empty.

| Published configuration | Displayed AA v5.1 | Reconstructed from rounded components |
|---|---:|---:|
| [Kimi K3.1 Pro](https://artificialanalysis.ai/models/kimi-k3-1-pro) | 43 | 42.9585 |
| [DeepSeek V4.1 Flash 1214 Max](https://artificialanalysis.ai/models/deepseek-v4-1-flash) | 38 | 37.6580 |
| [Qwen4 35B A3B xhigh](https://artificialanalysis.ai/models/qwen4-35b-a3b) | 24 | 23.9310 |
| [Qwen3.8 27B xhigh](https://artificialanalysis.ai/models/qwen3-8-27b) | Unverified | Missing three current components |
| [Qwen3.5 9B reasoning](https://artificialanalysis.ai/models/qwen3-5-9b) | Unverified | Missing seven current components |
| Omen Minsky 9B | No official result | No imputation |

Do not carry the old 20, 25, 41 and 47 headlines forward. The current 9B base profile reports Terminal-Bench 4.1 at 0.5% versus 5.6% on 27B, 21.2% on 35B and 68.2% on Kimi. That sets a real comparison target. It is a different model and protocol from our local execution adapter tests.

## Kimi minus Qwen4 35B

For a percentage, multiply its difference on a 0–1 scale by its index weight. [AA's methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking) normalizes Briefcase with a clipped (Elo − 500) / 2,000, using frozen values on addition. Public numbers are rounded, so this estimates each contribution.

| Component | Weight | Qwen4 35B | Kimi | Modeled difference in points |
|---|---:|---:|---:|---:|
| Terminal-Bench 4.1 | 10 | 21.2% | 68.2% | +4.700 |
| Terminal-Bench-Science | 15 | 5.2% | 34.3% | +4.365 |
| Omniscience accuracy | 10 | 18.93% | 48.93% | +3.000 |
| HLE-Diamond | 10 | 11.1% | 37.3% | +2.620 |
| FrontierCode-AA | 15 | 16.1% | 25.5% | +1.410 |
| Briefcase | 15 | 1,488 Elo | 1,663 Elo | +1.3125 |
| AutomationBench-AA | 5 | 49.1% | 73.2% | +1.205 |
| GDP.pdf | 5 | 31.4% | 50.6% | +0.960 |
| FrontierPhysics | 10 | 2.0% | 5.0% | +0.300 |
| Omniscience non-hallucination | 5 | 79.56% | 62.66% | −0.845 |

## What we have to prove

1. **Check the interrupted experiment.** The [December 19 results](../experiments/aa_v5_elite/recovery/REPORT.md) show a tie on the public Omniscience sample and no clear gain on standard retry on either backend. There is no conversion from Blind48 or public answers to the complete index.
2. **Prove the 9B result against larger peers.** Use previously unseen workflows, real file and job state, separate verifier environments and identical tools, time and tokens for all peers. Freeze the comparison and retention margins before collecting scores. The older [peer receipts](../experiments/aa_v5_elite/recovery/audit/README.md) have different budgets, missing pairs or unresolved parsing. Use a development environment with independently authored tasks to validate the solver first. Do not train on benchmark trajectories.
3. **Protect general ability and broaden coverage.** Matching the leader on the two terminals and FrontierPhysics while leaving every other 35B component fixed would leave about 9.66 modeled points. Factual accuracy, non-hallucination and HLE contribute a net 4.775 of those points. Preserve the no-tools path and vision. Validate repository and office deliverables in parallel with the access plan in [the nine-test inventory](AA_V51_READINESS.md).
4. **Consider a larger backbone only after a credible gain.** The original paired execution hurdle, confidence interval and retention requirements remain in the [frozen plan](AA_V5_ELITE_MINSKY_PLAN.md). Use a new discovery cohort for training-method decisions. Require a separate locked confirmation run before claiming a lead. Check classification and full-run access with AA before scheduling or publication.

## SUMMARY

Keep the 9B peer objective and the longer-term open-weight goal. Measure progress on real terminal workflows and preserve direct answering. The current public gap analysis prioritizes these skills. It cannot tell us how many official points v3 earned.
