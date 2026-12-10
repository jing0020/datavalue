# R1c results: warm-up 2 removes the generic gain

10 December 2026. 6.3 h on Kaggle 2×T4. Script `scripts/rl/r1c_warmup2.py`; log
`results/rl/r1c/log.txt`. The fully merged warm-2 weights (`warm2_s0/`, `warm2_s1/`)
are in the job's Kaggle output (`datavalue-r1c-warmup2`) for later jobs.

## Warm-up 2

GRPO from the R1 warm checkpoint on 512 new KodCode tasks (not in R0's 768, not
among R1's warm-up candidates), lr 2e-5, vLLM rollouts, 4 epochs = 256 steps.
Held-out pass rate after each epoch (256 tasks × 16 samples):

| | Start (R1 warm) | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Completion tokens, start → epochs 1–4 |
|---|---|---|---|---|---|---|
| Seed 0 | 0.330 | 0.383 | 0.455 | 0.493 | 0.504 | 261 → 137, 118, 91, 93 |
| Seed 1 | 0.330 | 0.365 | 0.417 | 0.467 | 0.476 | 261 → 206, 217, 204, 148 |

The plateau rule (gain < 0.01 and length change < 10%) did not fire: seed 0's
last epoch gained 0.011 with stable length, so the curve is close to flat.
Across the whole RL track, held-out pass rate went 0.20 (untrained) → 0.33
(R1) → 0.50 (warm-2), on about 770 training tasks in total.

**Warm-2 checkpoint (seed 0).**
- Baseline: 0.504 and 0.505 in two evaluations (greedy 0.535); 92 completion
  tokens on average, none truncated.
- Pool of 512 tasks: 187 always solved, 152 never solved, 173 mixed; mean p 0.54.

## Check: control vs random from warm-2 (128 tasks, 2 epochs = 32 steps)

| Batch | Seed 0 | Seed 1 | Mean gain | Greedy gain | Groups with no signal |
|---|---|---|---|---|---|
| Control (half always-, half never-solved) | 0.506 (+0.002) | 0.504 (+0.000) | **+0.001** | −0.016 | 83–86% |
| Random | 0.505 (+0.001) | 0.521 (+0.017) | **+0.009** | +0.014 | 68% |
| random − control (paired) | −0.002 | +0.017 | +0.008 | | |

## Readings

1. **Pass criterion met: the control batch now gains nothing** (+0.002, +0.000).
   The generic gain that remained in R1b (+0.015 for the control) is gone.
   From warm-2 on, a batch's gain reflects what its tasks teach.
2. **But the remaining gains are small.** A random 128-task batch gains
   +0.001 and +0.017 (mean +0.009), against +0.029 from the R1 checkpoint.
   The student is at 0.50 and most of the easy improvement is used up. Only
   about a third of the random batch's rollout groups carry any signal.
3. **For R2 this means small effects and real noise.** Differences between arms
   will be around 0.01, with run-to-run spread of the same order (random:
   0.001 vs 0.017). R2 needs one or more of:
   - more draws per arm (8 or more);
   - more signal per run (larger batches or more epochs);
   - a larger profiled pool, so that p-band arms can be drawn without heavy
     overlap. The current pool has only 173 mixed tasks.
