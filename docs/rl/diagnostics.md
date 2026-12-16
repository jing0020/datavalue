# Offline diagnostics: gradient alignment, easy vs hard, cheaper-model screening

16 December 2026. No GPU needed: everything below is computed from saved data.
- **Script:** `scripts/rl/diagnostics.py`.
- **Tables:** `results/rl/diagnostics/report.md`.

## 1. The R3 gradient-alignment score was mostly noise

R3 scored each candidate task by the cosine between its policy gradient and the
mean gradient of a probe set. The probe set was 300 random pool tasks, of which
only 90 have a gradient (mixed tasks). The gradients came from a fresh LoRA and
were compressed to 8,192 numbers. Checks on those saved gradients:

| Check | Value |
|---|---|
| Split-half agreement: Spearman between the scores from two random halves of the 90 probe tasks | **0.31** |
| Mean absolute cosine between two task gradients | 0.025 (random vectors: 0.009) |
| Share of variance on the largest shared direction / top 10 | 2% / 9% |
| Spearman of the score with completion tokens / gradient size | −0.10 / +0.08 |

- **The score is unreliable.** Half of the probe set ranks the candidates only
  weakly like the other half. Task gradients point in almost unrelated
  directions, so the mean of 90 of them is a noisy target.
- **No dominant shared direction.** This contradicts the explanation first
  given in `r3_results.md` (that alignment picked up a generic behaviour such
  as answer length). That explanation is withdrawn.
- **What R3 did not show.** R3 did not test gradient alignment fairly. Its
  high-alignment batches still trained worse than matched random in all 8
  draws. That remains unexplained.
- **Next.** Phase 6 rebuilds the score properly and requires it to be reliable
  before training on it (`next_steps.md`).

## 2. Easy tasks give somewhat larger gradients than hard ones

Gradient size of the token-normalised GRPO loss per task at warm-2, by the
target's pass rate p (out of 8):

| p | 1/8 | 2/8 | 3/8 | 4/8 | 5/8 | 6/8 | 7/8 |
|---|---|---|---|---|---|---|---|
| Median gradient size | 1.08 | 1.15 | 1.32 | 1.22 | 1.49 | 1.30 | 1.22 |
| Median completion tokens (8 rollouts) | 659 | 690 | 682 | 709 | 601 | 617 | 578 |

- At equal learnability p(1−p), easy tasks give 10–15% larger gradients than
  hard ones: 7/8 vs 1/8, and 6/8 vs 2/8.
- This may be part of why easy batches beat hard ones in R2 (+0.004, 7 of 8
  draws).
- It is partly a length effect: the loss is divided by the number of
  completion tokens, and easy tasks have shorter completions.

## 3. A cheaper model screening for a bigger target

Untrained 0.5B as the proxy, untrained 1.5B as the target. Same 3,000 tasks,
8 rollouts each. Rows: band by the 0.5B's pass rate. Columns: share of those
tasks in each band of the 1.5B's pass rate.

| 0.5B band | Share of pool | 1.5B never | 1.5B hard | 1.5B middle | 1.5B easy | 1.5B always | 1.5B mean p(1−p) |
|---|---|---|---|---|---|---|---|
| never | 43% | 34% | 31% | 27% | 8% | 1% | 0.120 |
| hard | 22% | 7% | 19% | 39% | 26% | 10% | **0.159** |
| middle | 22% | 0% | 5% | 23% | 44% | 27% | 0.128 |
| easy | 10% | 0% | 1% | 10% | 40% | 49% | 0.076 |
| always | 3% | 0% | 1% | 1% | 29% | 69% | 0.039 |
| all | 100% | | | | | | 0.123 |

- **The difficulty ranking transfers** (Spearman 0.72 between the two pass
  rates), **but the learnable band shifts.**
  - The proxy's middle band is no better than random for the target (0.128 vs
    0.123).
  - The proxy's hard band is the best pick (0.159).
- **The proxy is blind where it never succeeds.** On the 43% of tasks the
  proxy never solves, it cannot tell which are learnable for the target, and
  two-thirds of them are.
- **What the proxy is good for:** dropping tasks it solves often, which the
  bigger model mostly solves too. Calibrating its pass rate on about 100
  target-labelled tasks shifts the band correctly (`q2_prediction.md`: 1.31×
  vs 1.25× for the target's own 2–4 rollouts).
- **Gradient methods inherit this blindness.** A task's RL gradient under the
  proxy is zero when the proxy never or always solves it: 46% of this pool,
  including most of the tasks the bigger model can learn from. The proxy's
  gradients also live in a different parameter space. Proxy gradients are
  therefore expected to extend worse than proxy pass rates.
- **Untested:** whether proxy-based selection keeps its training value for a
  bigger target. The one training test we have (an older, weaker checkpoint
  screening for warm-2, R4) did not. The 7B phase tests this directly.
