# R1b results: validation with 128-task batches

9 December 2026. Kaggle 2×T4: part 1 took 3.1 h; part 2 took 1.5 h and re-ran the 4 runs part 1 lost to a port collision. Script
`scripts/rl/r1b_validate.py`; logs `results/rl/r1b/log_part1.txt`, `log_part2.txt`.

## Setup

- **Start:** the R1 warm checkpoint (seed 0).
- **Batches:** 128 tasks from R0's pool, of three kinds, with 3 draws (seeds) each:
  - **mixed:** 0 < p < 1 under the warm policy;
  - **control:** half always-solved, half never-solved;
  - **random.**
- **Training:** GRPO for 2 epochs (32 steps), lr 2e-5, vLLM rollouts.
- **Evaluation:** the 256 held-out tasks, 16 samples each (vLLM).
- **Baseline:** the warm student evaluated twice gave 0.331 and 0.330 (greedy
  0.395), so evaluation noise is about ±0.002.

## Results

| Batch | Draw 0 | Draw 1 | Draw 2 | Mean gain [95% interval] | Greedy gain (mean) | Groups with no signal | Completion tokens (warm: 261) |
|---|---|---|---|---|---|---|---|
| Mixed | 0.365 | 0.348 | 0.375 | **+0.032** [−0.001, +0.066] | +0.063 | 15–25% | 170–232 |
| Random | 0.365 | 0.354 | 0.360 | **+0.029** [+0.015, +0.044] | +0.061 | 41–52% | 164–203 |
| Control | 0.346 | 0.348 | 0.342 | **+0.015** [+0.007, +0.023] | +0.040 | 69–74% | 201–254 |

Paired by draw (same seed):

| Contrast | Per draw | Mean [95% interval] |
|---|---|---|
| mixed − control | +0.019, 0.000, +0.033 | +0.017 [−0.024, +0.058] |
| mixed − random | −0.001, −0.005, +0.015 | +0.003 [−0.023, +0.029] |
| random − control | +0.019, +0.005, +0.018 | +0.014 [−0.005, +0.033] |

Pooled over the three draws, per held-out task: mixed beats control by 0.017
(task-level SE 0.004; 107 tasks better, 70 worse) and random by 0.003 (SE 0.004;
90 better, 88 worse). The task-level SE ignores run-to-run variation, so the
draw-level intervals above are the honest ones.

## Readings

1. **Value is now measurable: 128-task batches gain 1.5–4.5 points.** That is
   far above evaluation noise (±0.002). The dominant noise is now run to run
   (different draws and seeds): about ±0.012 for the same kind of batch. Three
   draws resolve differences of about 0.03, not 0.01.
2. **The pass criterion is only half met.** The control still gains +0.015
   (interval excludes 0), so a generic component remains even from the warm
   checkpoint. The warm-up had not plateaued (R1: +0.06 in its second epoch),
   and gains go with shorter answers: across the 9 runs, shorter final
   completions come with larger gains. Mixed beats control in 2 of 3 draws and
   ties in the third: +0.017 on average, not significant with n = 3.
3. **First evidence on the main question: a fully learnable batch is no better
   than a random one.** Random batches (about 55% mixed tasks under the warm
   policy) gained as much as all-mixed batches (+0.029 vs +0.032; paired
   +0.003). Filtering a batch down to 0 < p < 1 tasks doubled the share of
   groups with a learning signal but did not add value over random. Only a
   batch with mostly no signal (the control) was clearly worse. With n = 3 this
   is suggestive, not conclusive. It points to p(1−p) mattering as "has enough
   signal" rather than as a value to maximise.

## Consequences for R2/R3

- **Finish the warm-up.** Continue from the R1 checkpoint on new tasks until
  held-out pass rate and completion length stop moving, so that the generic
  component is gone.
- **Random is the reference arm.** Report every arm's value as its paired
  difference from a random batch of the same size and draw. Random already
  carries any generic gain, so the difference isolates what selection adds.
- **About 6 draws per arm.** Run-to-run sd is about 0.012, so detecting a
  difference of about 0.015 needs 6 paired draws. At about 45 min per run on
  each GPU, that is roughly 7 runs per 2.5 h, so 5 arms × 6 draws (30 runs) is
  about 11 GPU-hours.
