# R1 results: warm-up and validation of the RL value measurement

2 December 2026. 4.1 h on Kaggle 2×T4. Script `scripts/rl/r1_warmup.py`; log
`results/rl/r1/log.txt`; design in `next_steps.md` (R1 section). Same 256
held-out tasks, 4 samples each, as R0.

## Warm-up (GRPO on 256 new tasks, lr 2e-5, 2 epochs = 64 steps)

| | Held-out pass rate | Greedy | Completion tokens | Reference loss |
|---|---|---|---|---|
| Untrained (R0, two evaluations) | 0.196 / 0.213 | 0.289 | 323 | 0.378 |
| Seed 0, epoch 1 / epoch 2 | 0.278 / 0.344 | 0.383 / 0.387 | 297 / 263 | 0.380 / 0.398 |
| Seed 1, epoch 1 / epoch 2 | 0.274 / 0.330 | 0.379 / 0.410 | 260 / 246 | 0.372 / 0.384 |
| Warm checkpoint (seed 0, merged), two evaluations | 0.326 / 0.326 | 0.391 | 261 | 0.398 |

The two seeds agree closely. Pass rate was still rising between epochs 1 and 2
(+0.06), so the warm-up had not fully plateaued. The two final evaluations
differ on 101 of 256 tasks but have identical means: a coincidence (334 of
1,024 samples passed in each), not a bug. Evaluation noise from R0 is about
±0.012 per evaluation.

## Pool at the warm checkpoint (512 tasks × 8 samples)

Mean p 0.38 (0.25 untrained). 279 tasks mixed, 165 never solved, 68 always
solved.

## Validation (from the warm checkpoint, 32 tasks, 4 epochs = 16 steps)

The time guard skipped the second seed of both batches, so there is one seed
each.

| Batch | Groups with no learning signal | Held-out pass rate | Gain over warm (0.326) | Greedy |
|---|---|---|---|---|
| Mixed (0 < p < 1 under the warm policy) | 0–38% of groups per step | 0.339 | +0.013 | 0.398 |
| Control (never or always solved) | 62–88% | 0.330 | +0.004 | 0.398 |

## Readings

1. **The warm-up removed the generic effect.** From the untrained student, the
   control batch gained +0.055 (R0, lr 2e-5). From the warm checkpoint it gains
   +0.004, which is within noise. This half of the pass criterion is met.
2. **But a 32-task batch now teaches too little to measure.** The mixed batch
   gains +0.013, about one evaluation-noise unit; with one seed it cannot be
   told apart from the control. The second half of the criterion (mixed
   clearly above the control) is not met. The measurement as configured lacks
   power once the format is learned.
3. **What remains to learn is task content, and it scales with tasks seen.**
   The warm-up gained +0.06 in its second epoch over 256 tasks; one 32-task
   batch gains about +0.01. Batch value appears to grow with the number of
   distinct tasks, as in SFT.

## Consequences

- **Bigger batches and lower evaluation noise.** For example, 128 tasks per
  batch and 16 samples per held-out task: evaluation noise drops from about
  ±0.012 to about ±0.006, and the effect should grow about 4×. Several seeds or
  draws per arm.
- **This makes generation speed the blocker.** At Hugging Face speed on a T4,
  one such run plus evaluation would take about 3 GPU-hours. vLLM is now a
  prerequisite for R2/R3, not an optimisation.
- See `next_steps.md`.
