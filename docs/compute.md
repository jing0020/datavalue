# Free compute options (surveyed November 2026)

Need: a GPU to fine-tune a 0.5B–1.5B student on 16k-token windows, a few hundred
short runs in total (experiments E0–E3 in `sft_reference.md`).

Most figures below come from third-party guides, not vendor pages, and several
conflict; the Hugging Face Jobs prices were read from the official pricing page.
Check the vendor page before relying on a number.

| Option | What you get free | Scriptable without a browser | Fit |
|---|---|---|---|
| **Kaggle Notebooks** | ~30 GPU-hours per week; 2×T4 (16 GB each) or P100; sessions up to 12 h; needs phone verification for GPU and internet | Yes: `kaggle kernels push`, `status`, `output` with an API token | **Best fit.** Recurring quota, two GPUs, can be driven from this session |
| **Google Colab (free)** | One T4, up to 12 h, idle disconnect ~90 min, no published quota | No: browser session; background execution is paid-tier | Fallback for one-off interactive runs |
| **Modal** | $30 of credit per month on the Starter plan (a card may be needed to get the full amount); T4 quoted at ~$0.59/h, so roughly 50 T4-hours | Yes: CLI with a token | Good second source; bigger GPUs available for the same credit |
| **Lightning AI** | Monthly free credits; sources disagree (about 15–80 GPU-hours) | Yes: SDK | Possible third source; terms unclear |
| **Hugging Face** | ZeroGPU: about 5 GPU-minutes per day on a free account. Jobs: paid only (T4 $0.40/h, L4 $0.80/h, A10G $1.00/h), needs a credit balance | Jobs yes, but not free | Not usable for training for free. Jobs is the cheapest paid step-up: ~$10 buys 25 T4-hours |
| **NVIDIA build.nvidia.com** | ~1,000–5,000 inference API credits | Yes | Inference only; no training. Could serve a teacher model, not our fine-tunes |
| **Google Cloud free trial** | $300 credit for new accounts | Yes | GPU quota on trial accounts usually has to be requested; not verified |
| **SageMaker Studio Lab** | 4 h GPU sessions | — | One source says new sign-ups closed in July 2026 |
| **Research grants** (Nebius, Lambda up to $5k, Google TPU Research Cloud, NSF ACCESS for US researchers) | Larger GPU allocations | — | Application-based; the route to E5 (resolve-rate confirmation with a ≥4B student) |

## Recommendation

1. **Kaggle as the main workhorse.** 30 h/week on 2×T4 is up to 60 T4-hours a week if both GPUs are used.
2. **Modal credit as overflow** or when a run needs more than 16 GB.
3. **A research grant application** in parallel, since E5 is beyond any free tier.

## E0 results (Kaggle, Tesla T4, one GPU of two)

`scripts/e0_calibrate.py`; logs in `results/kaggle/e0-qwen05b/` and `e0-qwen15b/`.
LoRA r=16 on all projections, fp32 weights with fp16 autocast, gradient
checkpointing, logits only at loss positions in checkpointed chunks.

| Student | Window | Step | Peak memory |
|---|---|---|---|
| Qwen2.5-Coder-0.5B | 12k | 5.5 s | 4.1 GB |
| | 16k | 8.5 s | 7.1 GB |
| | 24k | 17.1 s | 10.5 GB |
| | 32k | out of memory | |
| Qwen2.5-Coder-1.5B | 12k | 13.2 s | 10.1 GB |
| | 16k | 21.6 s | 11.4 GB |

Seed noise: the same 64-window fine-tune from the untouched student, 5 seeds
(only the order changes), evaluated on 32 windows from unseen repositories.

| Student | Loss before → after | Seed sd | Time per run |
|---|---|---|---|
| 0.5B | 1.532 → 0.983 | 0.0044 | 11 min |
| 1.5B | 1.217 → 0.806 | 0.0037 | 27 min |

Consequences: E2 (about 10,700 training windows over 33 runs) costs about 25
GPU-hours of training on the 0.5B student and would cost about 63 on the 1.5B,
so E2 uses the 0.5B and the 1.5B enters at E4. Order-only seed noise is a lower
bound: E2 draws different trajectories per seed, which adds sampling noise.

## Running E0 on Kaggle

One-time setup (needs a person): create a Kaggle account, verify a phone number
(required for GPU and internet access), and create an API token under Settings.

```bash
pip install kaggle
```
```bash
python kaggle/build_kernel.py scripts/e0_calibrate.py --user <kaggle-username>
```
```bash
kaggle kernels push -p kaggle/build/e0-calibrate
```
```bash
kaggle kernels status <kaggle-username>/datavalue-e0-calibrate
```
```bash
kaggle kernels output <kaggle-username>/datavalue-e0-calibrate -p results/
```

The `machine_shape` setting for 2×T4 is taken from GitHub issue reports and has not
been tested from this project; the first line of the kernel log prints the device actually assigned.

## Token budget facts that constrain the design

Measured with the Qwen chat template on the Nebius data:

| Part of every training sequence | Tokens |
|---|---|
| OpenHands system prompt | 2,338 |
| Five tool schemas | 3,369 |
| Issue text (this example) | ~1,000 |
| **Fixed prefix before any agent step** | **~6,700** |

So an 8k window leaves almost nothing for the trajectory; **16k is the practical
minimum** (about 4.6k of history and 4.6k of loss-bearing steps per window), and a
median trajectory becomes roughly 10 windows.
