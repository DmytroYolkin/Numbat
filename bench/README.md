# bench/

Benchmark harness `numbat_bench`: **one measurement protocol for every model and component**, so all numbers are comparable (context/03 §1, §6, §8; G-04, G-05, G-07, G-11).

## Protocol

| Rule | Implementation |
|---|---|
| Warm-up, then ≥ 100 timed runs | `--warmup` (default 10, untimed), `--runs` (default 100; < 100 refused unless `--allow-short`, then `protocol.ok = false`) |
| Batch 1 | Fixed; the robot runs each model once per control step |
| End-to-end and per step | preprocess · infer · postprocess · total, timed with `perf_counter_ns`; `synchronize()` after every step (GPU) |
| p50 / p95 / p99 / max, achieved Hz | `latency` in `result.json`; achieved Hz = timed runs / wall time of the timed loop |
| Power, energy | tegrastats in the background during the timed window; **energy per inference = average `VDD_IN` power × mean latency**. On a laptop: `n/a`, never estimated |
| Setup stored with every result | model, input size, precision, hardware, power mode, JetPack/L4T, runtime, batch, OS, Python, git commit, time |
| Success rates | `wilson_ci(successes, n)` (95 %), `success_table`, markdown table, bar plot with CI error bars |

## Use

```bash
pip install -e bench
# Dummy model on the laptop CPU → bench/results/<time>-dummy-mlp/{result.json, latencies.csv, latency.png}
python -m numbat_bench run --plugin numbat_bench.dummy:DummyModel --power-mode "n/a (laptop)"
# On the Jetson: tegrastats is picked up automatically; state what cannot be detected
python -m numbat_bench run --plugin perception.bench_yolo:YoloSeg --option weights=yolo11n-seg.engine \
    --precision fp16 --runtime "TensorRT 10.3" --notes "nav stack running"
python -m numbat_bench tegrastats saved.log     # summarise a saved tegrastats log
python -m numbat_bench wilson 16 20             # 16/20 = 80.0% | Wilson 95 % CI [58.4%, 91.9%]
```

## Add a model

Subclass `numbat_bench.ModelPlugin` and implement `load`, `sample_input`, `preprocess`, `infer`, `postprocess` (and `synchronize` for GPU work, `setup` for input size / precision / runtime). Pass it as `--plugin package.module:ClassName`; plug-in options with `--option key=value`. See [`numbat_bench/dummy.py`](numbat_bench/dummy.py).

Results go to `bench/results/` (git-ignored). Copy the plot and key numbers into `reports/assets/<N>/` and the issue report.
