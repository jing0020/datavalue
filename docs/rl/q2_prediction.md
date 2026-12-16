# Q2 (Phase 1): cheaper ways to estimate a task's learnability

13 December 2026.
- **GPU job:** `scripts/rl/q2_features.py`, 1.6 h; log `results/rl/q2/log.txt`;
  outputs in `data/rl/q2/`.
- **Analysis:** `scripts/rl/q2_analysis.py`; full table in `q2_prediction_table.md`.

## Question

Learnability p(1−p) needs the target model's own rollouts: k generations and k
test runs per task. These are expensive for large models and agentic tasks. Can
a cheaper estimate pick the learnable tasks about as well?

## Setup

- **Main target:** the warm-2 0.5B, on the 3,000-task pool.
- **Truth:** its pass rate over 8 rollouts (35% of tasks mixed; mean p(1−p) 0.059).
- **Second target:** the untrained 1.5B with the untrained 0.5B as the cheaper
  proxy (the realistic "small model screens for a big model" case; 68% mixed,
  mean p(1−p) 0.123).
- **How signals are judged:**
  - **Enrichment:** mean true learnability of the 128 tasks a signal ranks
    highest, against the pool mean.
  - **AUC:** for finding mixed tasks.
  - **Pass-rate prediction:** rank correlation with the true pass rate.
  - **Labels:** learned signals are fitted on 100, 300 or 1,000 tasks with
    known target pass rates and scored on the rest, over 5 repeats.

## Results (target: warm-2 0.5B; pool mean p(1−p) = 0.059)

| Signal | Cost per task | Labels | Predicts p (ρ) | AUC mixed | Top-128 learnability | Enrichment |
|---|---|---|---|---|---|---|
| Target rollouts, k = 2 | 2 generations + tests | – | 0.88 | 0.64 | 0.145 | **2.5×** |
| Target rollouts, k = 4 | 4 generations + tests | – | 0.90 | 0.75 | 0.159 | **2.7×** |
| **Hybrid:** hidden-state probe keeps 50% of tasks, then k = 2 rollouts | 1 forward pass + 1 rollout on average | 300 | – | – | 0.147 | **2.5×** |
| Untrained 1.5B rollouts (similar difficulty level), raw | 8 rollouts of another model | – | 0.69 | 0.66 | 0.089 | 1.5× |
| Untrained 0.5B rollouts (older checkpoint of the target), raw | 8 rollouts | – | 0.71 | 0.49 | 0.038 | 0.6× (worse than random) |
| Same, calibrated to the target | 8 rollouts | 300 | 0.70 | 0.62 | 0.089 | 1.5× |
| Target hidden-state probe | 1 forward pass | 1,000 | 0.54 | 0.60 | 0.080 | 1.4× |
| Target reference-solution likelihood + answer-start entropy + task features | 1 forward pass | 1,000 | 0.54 | 0.61 | 0.074 | 1.3× |
| Same, without labels (likelihood alone) | 1 forward pass | – | – | 0.51–0.55 | 0.056–0.070 | about 1× |
| Task text features / embedding nearest neighbours | none / tiny encoder | 1,000 | 0.44 / 0.39 | 0.56 / 0.53 | 0.069 / 0.067 | about 1.1× |
| Teacher-model learnability (from the dataset) | free | – | – | – | – | none (correlation 0.03 with the student's) |

**Cheaper model for a bigger target** (target untrained 1.5B; pool mean 0.123):

| Signal | Labels | Top-128 learnability | Enrichment |
|---|---|---|---|
| Target's own rollouts, k = 2 / k = 4 | – | 0.154 / 0.153 | 1.25× |
| 0.5B proxy rollouts, raw | – | 0.116 | 0.94× (worse than random) |
| **0.5B proxy rollouts, calibrated** | 100 | **0.161** | **1.31×** |
| 0.5B forward-pass features (no rollouts) | 1,000 | 0.138 | 1.12× |
| 1.5B forward-pass features (no rollouts) | 1,000 | 0.138 | 1.12× |

## Readings

1. **Two rollouts of the target already give most of the value.** k = 2
   concentrates learnability 2.5× and k = 4 2.7×. Eight rollouts are not
   needed for selection.
2. **No-rollout signals predict difficulty but not learnability.** Likelihood,
   answer-start entropy and hidden-state probes predict the pass rate
   moderately (ρ about 0.5 with 1,000 labels), but pick learnable tasks only
   1.3–1.4× better than random. Learnability peaks at p ≈ 0.5. A predictor
   that is only roughly right about p places many always- and never-solved
   tasks near the middle, so it cannot separate truly mixed tasks from them.
   Unsupervised likelihood alone carries no signal.
3. **No-rollout signals are useful as a pre-filter.** A probe trained on 300
   labelled tasks that drops the half of the pool it is most confident is
   always or never solved, followed by 2 rollouts on the rest, matches 2
   rollouts on everything, with about 1 rollout per task instead of 2 (and 8
   for the full measurement).
4. **A cheaper model's rollouts work only after calibration.** Raw, they can be
   worse than random:
   - a smaller model finds the target's easy tasks hard;
   - an older checkpoint finds them hard because the target has since improved.

   With a mapping from proxy pass rate to target learnability, fitted on just
   100 tasks with target rollouts, the 0.5B proxy matched the 1.5B target's own
   2–4 rollouts (1.31× vs 1.25×). For the RL-trained warm-2 target, which has
   moved further from both proxies, calibrated proxies reach 1.5×.
5. **Teacher signals and task text carry no learnability information** for a
   given student.

## Caveats

- Truth comes from 8 rollouts, so tasks near p = 0 or 1 are partly
  misclassified. All signals are judged against this same noisy truth.
- Enrichment is measured on a 128-of-3,000 selection. Larger selections
  (keeping most of a pool) would show smaller differences.
- One target size (0.5B) for the RL-trained case.
- These are prediction-level results. `r2_r4_results.md` (R4) checks whether
  they carry through to training value.
