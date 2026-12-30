# AA public sample scope, 2026-12-18

This decision predates all new inference on the public Omniscience sample. It follows the request for a genuine AA result with protected evaluation data and checking the [v1.1 dataset instructions](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1). Run the [published answer prompt](omniscience_public/PREREG.md) once on the fixed stock and v3 configurations. Use all 300 public questions, in separate fresh conversations per question and model. Hold model identity back during review. Keep question text, gold answers, per-item predictions, judge packets and raw logs in private storage. No external teacher or judge API, fine-tuning, prompt optimization or selection from the results.

The previously prepared [confidence prompt](factual/PREREG.md) asks the model to add confidence metadata. It belongs to the earlier local calibration study. Leave that variant unrun so each frozen model sees the public questions only once in this recovery. Preserve both protocols. Keep the historical threshold comparison in [the audit](audit/README.md) separate. The primary execution thresholds and paired retention controls are unchanged. A local score on this sample cannot certify the private questions or a full Intelligence Index result.

## SUMMARY

Use the answer prompt published with the sample and seal predictions before grading. Keep the earlier confidence prompt out of this new public evaluation.
