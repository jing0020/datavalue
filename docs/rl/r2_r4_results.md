# R2 and R4: learnability shape (Q1) and downstream value of cheap signals (Q2)

13–14 December 2026. Kaggle 2×T4: R2 took 3.8 h + 3.5 h and R4 5.7 h; 72 runs,
none failed. Logs: `results/rl/r2/log_a.txt`, `log_b.txt`, `results/rl/r4/log.txt`.
Reports: `results/rl/r2/report.md`, `results/rl/r4/report.md` (from
`scripts/rl/analyze_arms.py`). Manifests: `data/rl/r2_manifest.json`, `r4_manifest.json`.

## Setup

- **Start:** the warm-2 0.5B. Baseline 0.504 in two evaluations (256 held-out
  tasks × 16 samples).
- **Runs:** 128-task batches, 32 GRPO steps, 8 draws per arm. Paired against
  random with the same draw and training seed.
- **Pool:** the 3,000-task pool. p is the target's pass rate over 8 rollouts.

## Results

| Arm | Selection | True batch p(1−p) | Gain over baseline [95% CI] | vs random, paired [95% CI] |
|---|---|---|---|---|
| random | any task | 0.058 | +0.010 [+0.007, +0.013] | — |
| **middle** | 0.25 < p < 0.75 | 0.239 | **+0.021** [+0.017, +0.025] | **+0.011** [+0.005, +0.016] |
| easy | 0.75 ≤ p < 1 | 0.136 | +0.017 [+0.014, +0.021] | **+0.007** [+0.002, +0.012] |
| mixed | any 0 < p < 1 (true learnability filter) | 0.171 | +0.017 [+0.008, +0.025] | +0.007 [−0.002, +0.015] |
| hard | 0 < p ≤ 0.25 | 0.139 | +0.014 [+0.010, +0.017] | +0.004 [−0.001, +0.008] |
| **hybrid** (R4) | probe pre-filter keeps 50%, then 2 rollouts; ≈ 1 rollout/task | 0.189 | **+0.017** [+0.011, +0.023] | **+0.007** [+0.001, +0.012] |
| k2 (R4) | 2 target rollouts, 1 of 2 passes | 0.190* | +0.013 [+0.006, +0.021] | +0.003 [−0.005, +0.011] |
| probe (R4) | hidden-state probe only, no rollouts | 0.076 | +0.008 [+0.003, +0.013] | −0.002 [−0.005, +0.001] |
| old_ckpt_cal (R4) | older checkpoint's rollouts, calibrated on 100 tasks | 0.072 | +0.007 [+0.003, +0.011] | −0.003 [−0.006, +0.001] |

\* Measured with the same rollouts used to select, so overstated.

Earlier: a control batch of never- or always-solved tasks gained +0.001 (R1c).

## Q1: is learnability enough?

1. **Learnability is the dominant factor.** Across the 9 arms, a batch's true
   p(1−p) explains 76% of the variance in its gain (Pearson 0.87; gain ≈
   0.0045 + 0.065 × p(1−p)). The middle band, which has the highest
   learnability, is best: about 2× the gain of a random batch. Batches with
   no learning signal gain nothing.
2. **But its symmetric shape is not quite right.**
   - Nearly-solved tasks (p ≥ 0.75) beat random significantly (+0.007).
   - Hard-but-solvable tasks (p ≤ 0.25), at about the same p(1−p), do not
     (+0.004, n.s.).
   - Paired by draw, easy beats hard in 7 of 8 draws (mean +0.004).

   Hard tasks give a GRPO group one rare success. Easy tasks correct an
   occasional failure on something the model mostly does. At this scale the
   second transfers better to held-out tasks. A curator's window should sit at
   or above the middle, not below it.
3. **Filtering to all mixed tasks is noisy.** It gains as much as easy, with a
   wide interval. Picking the middle band is the robust choice.
4. **Whether anything other than learnability matters once it is matched** is
   answered by Phase 3: see `r3_results.md`.

## Q2: do cheap signals keep the training value?

1. **Rollout-based cheap selection works.** The hybrid uses about 1 target
   rollout per task (vs 8) and keeps all of the value of true-learnability
   selection: +0.007 over random, the same as the 8-rollout mixed arm. Plain 2
   rollouts were noisier (+0.003, n.s.).
2. **Selections without target rollouts lose the value.** The probe alone and
   the calibrated older checkpoint trained no better than random (−0.002,
   −0.003, within noise). Their batches were only slightly enriched in
   learnability (0.072–0.076 vs 0.058), which is consistent with Phase 1.
3. **Not a diversity effect.** Within-batch similarity of problems is about the
   same in every arm (mean pairwise embedding similarity 0.25–0.28). The best
   arms are slightly less diverse, not more.

## Practical reading

- To curate RL tasks for a target model, spend a few target rollouts per task.
  Use a cheap probe on the model's state first, to skip tasks it is confident
  are trivially solved or hopeless.
- Keep the tasks the model solves about half the time, and lean toward
  nearly-solved rather than hardly-solved.
- Signals without target rollouts (text features, likelihood, hidden-state
  probes alone, older checkpoints, teacher pass rates) do not substitute.

## Caveats

- One target (0.5B, warm-2) and short runs (32 steps per batch).
- Effects are about 1 point of held-out pass rate on a 0.50 baseline.
- Paired intervals use 8 draws. Draws from the narrow bands overlap: each task
  appears in about 3 draws (about 5 for hybrid), so draws are not independent.
