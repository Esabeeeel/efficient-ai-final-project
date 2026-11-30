# Project tracker

Update the status and link a PR, run log, or draft as work progresses. Leads follow the proposal. The Dec 4 VLM target comes from the team chat. The Dec 3 pilot is a suggested checkpoint.

| Target (ET) | Workstream | Lead | Deliverable | Status / link |
| --- | --- | --- | --- | --- |
| Dec 3 | Raspberry Pi pilot | Yifei Ma + Esabel Zhang | First Pi timing and memory log. Set trial count, pointing tolerance, timeout, and latency target. | To confirm |
| Dec 3–9 | ASR quantization | You Lyu | Reference and quantized runs with WER, latency, peak memory, and build details. | To confirm |
| By Dec 4 | VLM baseline | Aashish Sharma | First Moondream baseline runs. Record pointing accuracy, latency, hardware, and model build. | Planned |
| Dec 3–9 | CPU allocation and integration | Yifei Ma | Connect ASR, VLM, and pointer. Compare fixed and stage-based allocation with models held constant. | To confirm |
| Dec 3–9 | Evaluation and test set | Esabel Zhang | Scene IDs, commands, target regions, and separate calibration, development, and test splits. | To confirm |
| Dec 10–15 | Full pipeline and demo | All | Pi benchmark results, failure examples, and demo. | To confirm |
| Dec 16–20 | Final presentation and report | All | Slides, report, and reproducibility details. | To confirm |

The full pipeline run depends on working ASR and VLM baselines, a functioning pointer, and a frozen test manifest.
