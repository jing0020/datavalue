# R3: does anything beyond learnability matter once it is matched? (Q1, part 2)

14 December 2026. Kaggle 2×T4, 5.3 h + 5.0 h; 56 runs, none failed. Logs:
`results/rl/r3/log_a.txt`, `log_b.txt`; table `results/rl/r3/report.md`.

## Setup

- **Start:** the warm-2 0.5B; baseline 0.504 (256 held-out tasks × 16 samples).
- **Runs:** 128-task batches, 32 GRPO steps, 8 draws per arm, paired by draw.
- **Candidates:** the pool's mixed tasks (0 < p < 1 under the target, 8
  rollouts), excluding a 300-task gradient probe set.
- **Matched learnability:** every batch takes the same number of tasks from
  each pass-rate stratum (p = 1/8 … 7/8). All arms have mean p 0.506 and mean
  p(1−p) 0.171, so only the tested signal differs.

| Arm | Selection within each stratum | Contrast between hi and lo |
|---|---|---|
| matched | random (reference) | — |
| align hi / lo | top / bottom third by cosine of the task's policy gradient with the mean probe gradient (GradAlign / LearnAlign style) | cosine +0.051 vs −0.045 |
| tests hi / lo | top / bottom third by number of unit tests | 7.8 vs 3.7 tests |
| div hi / lo | greedy: each next task least / most similar to those chosen | within-batch similarity 0.17 vs 0.48 |

**About the gradients.** For each task, the gradient was taken from its 8
saved rollouts, using TRL's group-normalised advantages and token-normalised
loss, with respect to a fresh LoRA adapter at the warm-2 weights. That is a
random projection of the full gradient, count-sketched to 8,192 numbers. The
probe direction is the mean over the 90 probe tasks that had a learning signal.

## Results

| Arm | Gain over baseline [95% CI] | vs matched random, paired [95% CI] |
|---|---|---|
| matched | +0.017 [+0.014, +0.021] | — |
| **tests hi** | **+0.021** [+0.015, +0.026] | +0.003 [−0.004, +0.011] |
| tests lo | +0.013 [+0.009, +0.018] | −0.004 [−0.009, +0.001] |
| div lo | +0.018 [+0.011, +0.024] | +0.000 [−0.006, +0.007] |
| div hi | +0.011 [+0.007, +0.016] | −0.006 [−0.012, +0.000] |
| align lo | +0.010 [+0.001, +0.019] | −0.007 [−0.018, +0.003] |
| **align hi** | **+0.004** [−0.004, +0.011] | **−0.014** [−0.020, −0.008] (all 8 draws negative) |

Within-signal contrasts, paired by draw:

| Contrast | Mean [95% CI] | Draws positive |
|---|---|---|
| tests hi − lo | +0.007 [−0.000, +0.015] | 6 of 8 |
| div hi − lo | −0.007 [−0.014, +0.002] | 2 of 8 |
| align hi − lo | −0.006 [−0.015, +0.003] | 3 of 8 |

## Readings

1. **At matched learnability, no tested signal beat random selection.**
   Learnability is the signal that matters. Picking among equally learnable
   tasks by gradient alignment, diversity or test count did not raise value
   above a random pick (the largest gain was +0.003, not significant).
2. **Gradient alignment with a target set hurt.** The best-aligned third of
   tasks gave the smallest gain of any arm: −0.014 vs matched random, worse in
   all 8 draws. Their training also pushed answers longer (109 tokens vs 95).
   *Correction (16 Dec):* the explanation first given here (a dominant shared
   gradient direction such as answer length) is not supported. Later checks on
   the saved gradients (`diagnostics.md`) found no dominant direction, and the
   alignment score itself was unreliable: split-half agreement 0.31 with only
   90 informative probe tasks. So R3 is not a fair test of gradient alignment.
   Why its top third trained worse is unexplained. Phase 6 re-tests alignment
   with a reliable score.
3. **Stronger tests point the right way.** Tasks with many tests gained more
   than tasks with few (+0.007, 6 of 8 draws; the interval just touches 0).
   That fits the verifier-quality hypothesis: weak tests reward wrong code. It
   is suggestive at 8 draws and partly confounded, since the many-tests
   batches were also less topically diverse.
4. **More topical diversity did not help.** Maximally spread batches were
   slightly worse (−0.006 vs matched; 2 of 8 draws better than the clustered
   batches). This differs from the SFT result, where duplicate tasks lost
   value. Here every batch already has 128 distinct tasks, and the arms differ
   only in topical spread.

## Caveats

- One target (0.5B warm-2), short runs (32 steps), effects of about 1 point.
- The gradient signal is a crude stand-in for GradAlign/LearnAlign:
  - one checkpoint;
  - projected gradients from a fresh LoRA;
  - 90 informative probe tasks.

  A better-built version might behave differently.
- The test-count and diversity arms are correlated with each other.
