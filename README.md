# datavalue: estimating the value of coding-agent training data

How much would a batch of agent trajectories (SWE-bench / Terminal-Bench style)
improve a coding-agent model, and can that be estimated without training on it?
This repository holds the experiments for two stages:
- **SFT:** ground truth from controlled fine-tunes, and estimators (free
  signals, the student's own loss, gradient similarity, pass-rate
  learnability) tested against it.
- **RL:** is pass-rate learnability enough to value RL tasks, and can it be
  estimated without the target model's rollouts?

**Start with [`docs/sft_results.md`](docs/sft_results.md) and
[`docs/rl_results.md`](docs/rl_results.md)**, which cover scope, methodology,
results, and guidance for each stage.

## Documents

| File | Contents |
|---|---|
| `docs/sft_results.md` | Write-up of the SFT results so far (E0–E3b) |
| `docs/rl_results.md` | Write-up of the RL results so far (R0–R6) |
| `docs/rl/` | RL stage: plan, per-experiment results, next steps (see `docs/rl/README.md`) |
| `docs/sft_reference.md` | Detailed record: how agents are trained on trajectories, data statistics, experiment designs, every result and caveat (§5.6–5.10) |
| `docs/literature_review.md` | Survey of data-valuation methods for SFT and RL |
| `docs/plan.md` | Project plan and risks |
| `docs/compute.md` | Free GPU options and E0 calibration numbers |

## Layout

```
dv/            library: data windows (windows.py), student training/eval/gradients (train.py),
               Hub row reader (hfdata.py); scorers.py etc. are from the early CPU prototype
scripts/       one script per experiment step (below)
kaggle/        build a script into a single-file Kaggle kernel; API helpers
data/          small derived data: manifests (e2/, e3b/), trajectory metadata and stats, tool schemas
results/       Kaggle logs (results/kaggle/*/log.txt) and reports (e2/, e3a/, e3b/)
```

Not in git (regenerable): raw trajectory slices, `data/e3a/e3_sketches.npz`
(the E3a job's output, 255 MB), and local test outputs (`out_*`).

## Pipeline

| Step | Script | Output |
|---|---|---|
| Data stats | `scripts/trajectory_stats.py` | `data/traj_stats.parquet` (token and window counts per trajectory) |
| Splits and E2 arms | `scripts/build_e2_manifest.py` | `data/e2/manifest.json` (test, probe, warm-up, 11 arms × 3 draws) |
| E0 calibration | `scripts/e0_calibrate.py` | step time, memory, seed noise per window length |
| E1 warm-up | `scripts/e1_warmup.py` | `warm_adapter/`, `selected.parquet` (every row later steps need) |
| E2 / E3b fine-tunes | `scripts/e2_contested.py --manifest ...` | one `RESULT` line per run (also `e2_results.jsonl`) |
| E2 report | `scripts/e2_analyze.py` | `results/e2/report.md` |
| E3a scoring | `scripts/e3_score.py` | per-trajectory and per-batch scores; `e3_sketches.npz` |
| E3a report | `scripts/e3a_analyze.py` | `results/e3a/report.md` |
| E3b arms | `scripts/build_e3b_manifest.py` | `data/e3b/manifest.json` |
| E3b report | `scripts/e3b_analyze.py` | `results/e3b/report.md` |

Every GPU script prints `RESULT {json}` lines to stdout. Save stdout to a
`log.txt`, because the analysis scripts read those lines.

## Running on a GPU server

Needs Python 3.10+, CUDA, and internet access to the Hugging Face Hub, which
serves the model and the dataset.

```bash
git clone <this repo> && cd datavalue
```
```bash
pip install -r requirements.txt
```

The GPU scripts use one worker thread per visible GPU, and each worker takes the
next run from a shared queue. On Ampere or newer (A100, H100) they use native
bf16 and fast attention automatically. The T4 workarounds (fp16 with a gradient
scaler, expanded key/value heads) switch on only for older cards. The `--hours`
guard exists for Kaggle's 12 h sessions; set it high on a server.

**1. Warm-up student (E1).** Writes `warm_adapter/` and `selected.parquet`.

```bash
python scripts/e1_warmup.py --out-dir runs/e1 2>&1 | tee runs/e1.log
```

**2. Measure batch values (E2 arms, or any manifest of batches).** `--input`
points at the E1 output.

```bash
python scripts/e2_contested.py --input runs/e1 --out-dir runs/e2 --hours 1000 2>&1 | tee runs/e2/log.txt
```
```bash
python scripts/e2_analyze.py runs/e2/log.txt
```

**3. Score batches without training (E3a).**

```bash
python scripts/e3_score.py --input runs/e1 --out-dir runs/e3a --hours 1000 2>&1 | tee runs/e3a/log.txt
```
```bash
python scripts/e3a_analyze.py runs/e3a/log.txt --e2-logs runs/e2/log.txt --out runs/e3a/report.md
```

**4. Selection test (E3b).** Build arms from the E3a scores, then measure them
with the same fine-tuning script.

```bash
python scripts/build_e3b_manifest.py --e3a-log runs/e3a/log.txt --sketches runs/e3a/e3_sketches.npz --out runs/e3b/manifest.json
```
```bash
python scripts/e2_contested.py --manifest runs/e3b/manifest.json --comparisons less_probe less_test tracin_probe warm_loss coherence random --input runs/e1 --out-dir runs/e3b --hours 1000 2>&1 | tee runs/e3b/log.txt
```
```bash
python scripts/e3b_analyze.py runs/e3b/log.txt --out runs/e3b/report.md
```

Create each `runs/<step>` directory before piping into `tee`
(`mkdir -p runs/e2 runs/e3a runs/e3b`).

**Scaling up.**
- `--model` takes any Hugging Face causal LM with Qwen- or Llama-style module
  names, for example `Qwen/Qwen2.5-Coder-7B-Instruct`. Change it in every step,
  because the warm-up adapter belongs to one model.
- `--budget` sets the window length, for example 32768. Rebuild the E2 manifest
  with the same `--budget`, because the prefix filter depends on it.
- More draws per arm: `build_e2_manifest.py --draws N`.
- Throughput on A100s has not been measured yet. Run `scripts/e0_calibrate.py`
  first to size the experiments.

## Running on Kaggle (how the results here were produced)

The token is read from `KAGGLE_API_TOKEN`. `kaggle/kg.py` wraps the stock CLI
for a proxied environment; on a normal machine, use `kaggle` itself.

```bash
python kaggle/build_kernel.py scripts/e2_contested.py --user <kaggle-user> --name e2-ab --embed data/e2/manifest.json --kernel-sources <kaggle-user>/datavalue-e1-warmup --args "--comparisons a_outcome b_rollouts"
```
```bash
kaggle kernels push -p kaggle/build/e2-ab
```

The builder inlines the `dv` modules and the manifest into one script.
`--kernel-sources` mounts an earlier job's output, for example the E1 adapter,
under `/kaggle/input`. `kaggle/stream_log.py` reads a running job's log, and
`kaggle/fetch_log.py` reads a finished one. Details are in `docs/compute.md`.

## Early CPU prototype

`scripts/fetch_data.py`, `prepare_data.py`, `run_scores.py`,
`run_groundtruth.py`, `run_eval.py`, and `dv/scorers.py`, `model.py`, `data.py`
are the first toy-scale harness: SmolLM2-135M, 256-token windows, synthetic
corruptions. Its results are in `results/report.md`. They are superseded by
E0–E3b but kept for reference.
