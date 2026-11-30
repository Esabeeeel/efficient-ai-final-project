# Raspberry Pi 5 benchmark protocol

1. Record Pi RAM, OS, runtime versions, model revisions and precisions, CPU settings, commit, and warm-up policy.
2. Freeze scene IDs and recordings. Include simple and relational commands in sparse and cluttered scenes. Keep calibration separate and split development and test by scene layout.
3. Compare reference and quantized ASR on identical audio. Report WER and compare custom PTQ with a same-precision baseline.
4. Freeze images and prompts for VLM pointing accuracy. Count a predicted point inside the annotated target region as correct. Log model size, precision, resolution, and hardware.
5. Hold models fixed when changing allocation and hold allocation fixed when testing compression. Use the same Pi, inputs, and four-core budget. Compare isolated and co-running stages.
6. Log end-of-speech to stable pointing latency, per-stage timing, peak memory, and task success. Report median and P95 for complete trials and count success, timeouts, and errors over all trials.

Copy [run-log.csv](run-log.csv) for each experiment. Use milliseconds and MiB. Leave unavailable values blank and explain skips or failures in notes.
