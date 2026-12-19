# R6 (Phase 6): gradient methods re-tested properly at 0.5B

16–19 December 2026, Kaggle 2×T4.
- **Gradient job:** `datavalue-r6-grads`, 1.7 h (log `results/rl/r6/grads_log.txt`).
- **Training jobs:** `datavalue-r6-arms-a` and `-b`, 40 runs, none failed (logs
  `results/rl/r6/log_a.txt`, `log_b.txt`; table `results/rl/r6/report.md`).
- **Plan:** `next_steps.md`, Phase 6. **Why this phase:** `diagnostics.md`.

## Question

R3's gradient-alignment arm trained worse than random, but its score turned
out to be unreliable. With properly built gradients, does gradient alignment
(LESS-style) or gradient size pick more valuable RL tasks once learnability is
matched?

## Part 1: gradients and the reliability gate

- **Gradients:**
  - From a LoRA warmed up for 24 Adam steps on saved rollouts, at 3
    checkpoints (as in LESS).
  - Full LoRA gradients, sketched to 16,384 numbers.
  - Directions taken raw, Adam-preconditioned, and LESS with momentum.
- **Tasks:** 740 candidates (mixed pool tasks), 300 probe tasks (mixed, held
  out from selection), and 96 held-out evaluation tasks that are mixed at
  warm-2.
- **Gate:** an alignment score is trained on only if two random halves of
  its target tasks rank the candidates alike (Spearman ≥ 0.7, mean of 20
  splits).

| Split-half agreement | LESS (with momentum) | Preconditioned | Raw |
|---|---|---|---|
| Production probe (300 tasks) | 0.31 | 0.27 | 0.32 |
| Oracle: held-out evaluation tasks (96) | 0.03 | −0.01 | 0.02 |

**No alignment score passed, so no alignment arms were trained.**
- **Each task's own gradient is stable:** cosine 0.97 between warm-up steps
  8 and 24.
- **Different tasks' gradients are nearly orthogonal:** mean absolute cosine
  0.026.
- **So any average over target tasks is mostly noise.** Even aligning to the
  evaluation tasks themselves ranks candidates no better than chance. At this
  scale, with 8 rollouts per task, gradient alignment cannot rank RL tasks.

**Gradient size is largely answer length.**
- The loss is divided by the number of completion tokens, so tasks with short
  answers get large gradients (Spearman −0.67).
- So two kinds of gradient-size arm were trained: raw size, and size adjusted
  for length (the residual of log size after a fit on log completion tokens).

## Part 2: training value at matched learnability

- **Setup:** from warm-2 (held-out pass rate 0.504), 128-task batches, 32 GRPO
  steps, 8 draws per arm, paired with matched random by draw.
- **Matched learnability:** every arm has mean p 0.50 and p(1−p) 0.170, as in
  R3.
- **Tokens column:** the selected tasks' mean completion length per rollout
  at warm-2.

| Arm | Selected by | Tokens | Gain [95% CI] | vs matched, paired [95% CI] |
|---|---|---|---|---|
| matched | random within p strata | 89 | +0.016 [+0.011, +0.022] | — |
| gnorm_hi | largest gradient | 58 | +0.014 [+0.011, +0.017] | −0.003 [−0.009, +0.004] |
| **gnorm_lo** | smallest gradient | 126 | **+0.024** [+0.022, +0.027] | **+0.008** [+0.000, +0.016], 7 of 8 draws |
| gnormres_hi | largest gradient for its length | 90 | +0.018 [+0.013, +0.023] | +0.002 [−0.006, +0.010] |
| gnormres_lo | smallest gradient for its length | 89 | +0.014 [+0.008, +0.020] | −0.003 [−0.011, +0.006] |

| Paired contrast | Difference [95% CI] | Draws favouring the first |
|---|---|---|
| gnorm_hi − gnorm_lo | **−0.011** [−0.015, −0.006] | 0 of 8 |
| gnormres_hi − gnormres_lo | +0.004 [−0.002, +0.011] | 4 of 8 (2 ties) |

## Readings

1. **Gradient alignment is not a usable signal for RL task value here.**
   - Its scores are unreliable even with a warmed LoRA, LESS
     preconditioning, 300 probe tasks, and the evaluation set itself as
     target.
   - Together with R3, gradient alignment adds nothing to learnability in this
     setting.
2. **Gradient size has no value of its own.** With length held level
   (gnormres), larger or smaller gradients make no difference.
3. **The raw gradient-size contrast is an answer-length effect, in the
   opposite direction to the hypothesis.**
   - At equal learnability, tasks whose answers are long (126 tokens per
     rollout) trained better than tasks with short answers (58 tokens), by
     about 1 point, in all 8 draws.
   - Long-answer tasks also beat matched random (+0.008, interval just above
     0).
   - Likely reading: short-answer tasks are near-trivial function stubs, and
     getting them right sometimes but not always teaches little that
     transfers. Longer solutions carry more substance to reinforce.
4. **This may also explain R3's high-alignment arm.**
   - That arm had the shortest tasks among R3's arms (81 vs 90 tokens per
     rollout) and trained worst (−0.014).
   - But other R3 arms do not line up cleanly with length (the high-diversity
     arm was longest at 98 tokens and slightly negative), so this is
     suggestive only.
5. **Easy vs hard, revisited.** In `diagnostics.md`, easy tasks had larger
   gradients than hard ones. Here a larger gradient at fixed learnability is
   not a sign of value. So gradient size is not what made easy batches better
   in R2.

## Carry to 7B

- **Gradient signals:** none passes the rule (hi beats matched and hi − lo >
  0, both with intervals above 0). Gradient alignment and gradient size are
  dropped from Phase 7.
- **Answer length:** worth carrying as a free, non-gradient signal.
  - Its direction was not predicted beforehand, so it is exploratory and needs
    confirming.
  - It costs nothing extra: completion lengths come with the rollouts already
    used to measure learnability.
  - Phase 7 should include a pre-registered arm with long answers and matched
    learnability (and a short-answer counterpart).

## Caveats

- One target (0.5B, warm-2) and short runs (32 steps). Effects are about 1
  point on a 0.50 baseline.
- Arms drawn from thirds of 740 candidates: each draw of 128 overlaps the
  others (244 distinct tasks per arm), so draws are not independent.
- **Length is a stand-in for something else.** It correlates with task type
  and source (for example, short KodCode "Prefill" stubs). Which property
  matters is not separated here.
