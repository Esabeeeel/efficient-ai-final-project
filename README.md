# Real-Time Speech and Vision on a Single Raspberry Pi

NYU Efficient AI final project. A Raspberry Pi 5 transcribes spoken tabletop commands, passes the transcript and camera frame to Moondream 2, and uses the predicted point to drive a servo pointer.

Team: You Lyu, Aashish Sharma, Yifei Ma, and Esabel Zhang.

## Team workspace

- [Project tracker](docs/PROJECT_TRACKER.md) — owners, target dates, dependencies, and status.
- [Benchmark protocol](benchmarks/README.md) — configurations, metrics, and run procedure.
- [Run log template](benchmarks/run-log.csv) — one row per trial, including failed trials.

## Experiment priorities

1. Establish timing and memory baselines on the actual Pi 5. Record which model and runtime configurations fit and run.
2. Compare ASR post-training quantization against a reference and a same-precision PTQ baseline. Evaluate speech-frame weighting for weight and activation calibration where supported.
3. Benchmark Moondream 2's 0.5B deployment candidate and use 2B as an accuracy reference. Compare supported precision variants with identical tabletop scenes and commands.
4. Compare a tuned fixed CPU split with stage-based allocation using the same model builds and four-core budget. Measure the full audio-to-pointer pipeline.

VLM distillation and dynamic CPU allocation are stretch goals. The team will set a real-time latency target during the pilot and report measured performance against it.
