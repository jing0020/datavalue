# Valuing RL tasks for coding models: results so far

December 2026. Covers experiments R0–R6, all run on Kaggle's free 2×T4 GPUs.
Per-experiment write-ups are in `docs/rl/` (index: `docs/rl/README.md`); the
plan and remaining phases are in `docs/rl/next_steps.md`. Raw logs are in
`results/rl/`, batch manifests in `data/rl/`. The SFT stage is written up
separately in `docs/sft_results.md`.

## Scope

**The problem.** In the RL stage a model learns from its own attempts: it
generates several solutions to a task, a verifier (here, unit tests) scores
each one, and the model is pushed towards the attempts that passed. Each
training task therefore costs rollouts and test runs, and for large models and
agentic tasks these are expensive. We want to know which tasks are worth
training on, and how cheaply that can be estimated.

**Questions studied.**
1. **Q1: is learnability enough?** Learnability is p(1−p), where p is the
   target model's own pass rate on a task. It is the standard signal for RL
   data selection, because GRPO-style training gets no gradient from a task
   whose attempts all pass or all fail. Once learnability is held level, does
   anything else (gradient alignment with a target set, gradient size, number
   of unit tests, topical diversity) make tasks more valuable?
2. **Q2: can the rollout cost be cut?** Learnability needs the target's own
   rollouts. Can a few rollouts, a cheaper model's rollouts, or signals with
   no rollouts at all (likelihood, hidden-state probes, task text, teacher
   pass rates) pick the same tasks?

**Constraints.**
- Value is estimated per batch of tasks, then compared between selection
  rules.
- Training is used only to build ground truth, not per measurement.
- Open models and open data; free GPUs (Kaggle's 30 h a week of 2×T4).

**Out of scope so far.**
- Targets larger than 0.5B trained with RL (planned: Phase 7, 7B).
- Agentic, multi-turn tasks (SWE-style). This stage uses single-function
  Python tasks so that the reward is a cheap unit-test run.
- Verifier noise, reward hacking, and multi-epoch curricula.

## Methodology

1. **Define value as measured improvement.** The value of a batch B is how
   much a short GRPO run on B raises a fixed model's pass rate on held-out
   tasks: V(B) = pass rate(model trained on B) − pass rate(model). Unlike SFT,
   loss is not used: in R0 the reference solutions' loss went up while pass
   rate rose, because RL moves the model away from the reference style.
2. **Warm the model up first.** From the untrained model, any batch,
   including one with no learning signal, teaches the answer format (code
   only, short, finished) and gains several points. Two GRPO warm-ups (R1,
   R1c) were run until a never/always-solved control batch gained nothing.
   From then on, a batch's gain reflects what its tasks teach.
3. **Make the measurement precise enough.** Batches of 128 tasks, held-out
   evaluation at 16 samples per task (evaluation noise about ±0.002), and 8
   draws per arm. Every arm is compared with a reference arm draw by draw
   (same seed), which cancels shared noise.
4. **Q1 in two steps.** R2 varies the pass-rate band (how learnability is
   distributed). R3 and R6 then hold learnability level: every batch takes the
   same number of tasks from each pass-rate stratum, and the arms differ only
   in the signal tested (high vs low third within each stratum).
5. **Q2 in two steps.** Phase 1 measures how well each cheap signal finds
   learnable tasks (prediction only). R4 trains on the batches those signals
   select, to see whether the selection keeps its training value.
6. **Gate gradient methods on reliability.** A gradient-alignment score is
   only trained on if two random halves of its target set rank the candidates
   alike (Spearman ≥ 0.7). This was added in Phase 6 after R3's score turned
   out to be unreliable.

## Summary

- **Learnability is the main driver of an RL task's value.**
  - Across 9 arms, a batch's true p(1−p) explains 76% of the variance in its
    gain.
  - The middle band (0.25 < p < 0.75) gains about twice as much as a random
    batch (+0.021 vs +0.010).
  - Batches of never- or always-solved tasks gain nothing.
- **Its symmetric shape is only roughly right.** At similar p(1−p),
  nearly-solved tasks (p ≥ 0.75) beat random significantly and hardly-solved
  ones (p ≤ 0.25) do not. Paired directly, easy beat hard by +0.004 in 7 of 8
  draws, with an interval just above 0. This is one comparison, so it is
  suggestive rather than firm.
- **With learnability matched, almost nothing else helps.**
  - Gradient alignment with a target set cannot rank tasks at all here. Its
    scores are unreliable even when the target is the evaluation set itself
    (split-half agreement 0.03), because different tasks' gradients are
    nearly orthogonal.
  - Gradient size adds nothing once answer length is held level.
  - Topical diversity does not help; maximally spread batches were slightly
    worse.
  - Two weak, exploratory leads: tasks with more unit tests (+0.007 high vs
    low, interval touches 0), and tasks with longer answers (+0.011 long vs
    short, 8 of 8 draws; direction not predicted in advance).
- **About one target rollout per task is enough to select.** A hidden-state
  probe that drops the half of the pool it is surest is trivial or hopeless,
  followed by 2 rollouts on the rest, keeps all of the value of 8-rollout
  selection.
- **Signals without target rollouts lose the value.** Likelihood, probes
  alone, task text, teacher pass rates and an older checkpoint's rollouts
  predict difficulty somewhat but enrich learnability at most 1.5×, and the
  two that were trained on gave no gain over random.
- **A cheaper model screens only after calibration.** Its raw pass rates can
  be worse than random for a bigger target, because the learnable band shifts.
  Calibrated on about 100 target-labelled tasks, a 0.5B proxy matched the 1.5B
  target's own 2–4 rollouts at prediction level. Whether that keeps its
  training value for a bigger target is untested (Phase 7).

## Setup

| Item | Choice |
|---|---|
| Data | `KodCode/KodCode-Light-RL-10K`: Python problems with pytest tests and a reference solution, plus GPT-4o and DeepSeek-R1 pass rates |
| Reward | 1 if the extracted code passes all the task's unit tests (sandboxed subprocess with a timeout), else 0 |
| Target model | Qwen2.5-Coder-0.5B-Instruct, after two GRPO warm-ups (warm-2) |
| Training | TRL `GRPOTrainer`: DAPO loss, group-scaled advantages, no KL term; LoRA r = 16, α = 32 on all projections; lr 2e-5; 8 rollouts per task, 8 tasks per step, up to 512 new tokens; vLLM rollouts |
| One run | 128 tasks, 32 steps (2 epochs), from the warm-2 checkpoint |
| Value of a batch B | held-out pass rate after the run − 0.504 (warm-2, measured twice: 0.504 and 0.505) |
| Held-out set | 256 KodCode tasks never used in training, 16 samples each |
| Pool | 3,000 KodCode tasks, each profiled with 8 warm-2 rollouts: 35% mixed (0 < p < 1), mean p(1−p) 0.059 |
| Noise control | 8 draws per arm, each paired with the reference arm's draw of the same seed; 95% intervals use t with 7 degrees of freedom |

## Experiments

### R0–R1c: calibration and warm-up

| Step | What it showed |
|---|---|
| R0: calibrate from the untrained 0.5B (32-task batches) | Gains of +0.03 to +0.14, but a no-signal control gained almost as much as a mixed batch: early RL gain is mostly format learning. Pass rate, not loss, is the outcome. lr 2e-5 is stable; 1e-4 drifts. |
| R1: warm-up 1 (256 tasks, 64 steps) | Held-out pass rate 0.20 → 0.33; control gain fell to +0.004. But a 32-task batch then gained only +0.013, about one noise unit. |
| R1b: 128-task batches, 16 samples per held-out task | Gains of 1.5–4.5 points, now measurable. Random gained as much as all-mixed (+0.029 vs +0.032), but the control still gained +0.015. |
| R1c: warm-up 2 (512 tasks, 256 steps) | 0.33 → 0.50, with answers shortened from 261 to 92 tokens. The control now gains +0.001: criterion met. A random batch gains about +0.01. |

Every later experiment starts from the warm-2 checkpoint.

### R2: which pass-rate band trains best (40 runs)

| Arm | Selection | Batch p(1−p) | Gain [95% CI] | vs random, paired [95% CI] |
|---|---|---|---|---|
| random | any task | 0.058 | +0.010 [+0.007, +0.013] | — |
| **middle** | 0.25 < p < 0.75 | 0.239 | **+0.021** [+0.017, +0.025] | **+0.011** [+0.005, +0.016] |
| easy | 0.75 ≤ p < 1 | 0.136 | +0.017 [+0.014, +0.021] | +0.007 [+0.002, +0.012] |
| mixed | any 0 < p < 1 | 0.171 | +0.017 [+0.008, +0.025] | +0.007 [−0.002, +0.015] |
| hard | 0 < p ≤ 0.25 | 0.139 | +0.014 [+0.010, +0.017] | +0.004 [−0.001, +0.008] |

Easy − hard, paired: +0.004 [+0.001, +0.007], 7 of 8 draws. The gain rises
with batch p(1−p) across all 9 R2 and R4 arms (Pearson 0.87; gain ≈ 0.0045 +
0.065 × p(1−p)). Details: `docs/rl/r2_r4_results.md`.

Why easy might beat hard: a hard task gives a group one rare success to
reinforce, while an easy task corrects an occasional failure on something the
model mostly does. Easy tasks also give 10–15% larger gradients at the same
p(1−p) (`docs/rl/diagnostics.md`), but R6 found gradient size itself carries
no value, so that is not the explanation.

### Phase 1: how well cheap signals find learnable tasks (prediction only)

Enrichment is the mean true learnability of the 128 tasks a signal ranks
highest, divided by the pool mean.

| Signal | Cost per task | Labelled tasks needed | Enrichment |
|---|---|---|---|
| Target rollouts, k = 4 | 4 rollouts | – | 2.7× |
| Target rollouts, k = 2 | 2 rollouts | – | 2.5× |
| **Hybrid:** probe drops 50%, then k = 2 | 1 forward pass + about 1 rollout | 300 | **2.5×** |
| Older checkpoint (untrained 0.5B), calibrated | 8 rollouts of another model | 300 | 1.5× |
| Untrained 1.5B, raw | 8 rollouts of another model | – | 1.5× |
| Target hidden-state probe | 1 forward pass | 1,000 | 1.4× |
| Likelihood, entropy and task features | 1 forward pass | 1,000 | 1.3× |
| Task text features | none | 1,000 | 1.1× |
| Older checkpoint, raw | 8 rollouts of another model | – | 0.6× |
| Teacher-model pass rates (from the dataset) | free | – | none (correlation 0.03 with the target's) |

No-rollout signals predict difficulty moderately (ρ about 0.5) but not
learnability: learnability peaks at p ≈ 0.5, and a roughly right estimate of p
mixes always- and never-solved tasks into the middle. Details:
`docs/rl/q2_prediction.md`.

**Cheaper model for a bigger target** (untrained 0.5B proxy, untrained 1.5B
target; pool mean p(1−p) 0.123):

| Signal | Enrichment |
|---|---|
| Target's own rollouts, k = 2 or 4 | 1.25× |
| 0.5B proxy, raw | 0.94× |
| 0.5B proxy, calibrated on 100 target-labelled tasks | 1.31× |
| Forward-pass features, 0.5B or 1.5B | 1.12× |

The two models rank difficulty alike (Spearman 0.72), but the learnable band
shifts: the proxy's middle band is no better than random for the target, its
hard band is the best pick, and it is blind on the 43% of tasks it never
solves, two-thirds of which the target can learn from.

### R4: do cheap selections keep their training value? (32 runs)

| Arm | Selection | Batch p(1−p) | Gain [95% CI] | vs random, paired [95% CI] |
|---|---|---|---|---|
| **hybrid** | probe pre-filter, then 2 rollouts | 0.189 | **+0.017** [+0.011, +0.023] | **+0.007** [+0.001, +0.012] |
| k2 | 2 target rollouts, 1 of 2 passes | 0.190* | +0.013 [+0.006, +0.021] | +0.003 [−0.005, +0.011] |
| probe | hidden-state probe only | 0.076 | +0.008 [+0.003, +0.013] | −0.002 [−0.005, +0.001] |
| old_ckpt_cal | older checkpoint's rollouts, calibrated | 0.072 | +0.007 [+0.003, +0.011] | −0.003 [−0.006, +0.001] |

\* Measured with the same rollouts used to select, so overstated.

The hybrid matches 8-rollout learnability selection (+0.007 over random, the
same as the mixed arm). The two selections without target rollouts barely
enriched learnability and gained nothing over random.

### R3 and R6: does anything matter once learnability is matched? (56 + 40 runs)

All arms have mean p 0.50 and p(1−p) 0.17. "Matched" is a random pick within
each pass-rate stratum.

| Signal | High third vs matched, paired [95% CI] | High − low, paired [95% CI] | Draws favouring high |
|---|---|---|---|
| Unit-test count (7.8 vs 3.7 tests) | +0.003 [−0.004, +0.011] | +0.007 [−0.000, +0.015] | 6 of 8 |
| Topical diversity | −0.006 [−0.012, +0.000] | −0.007 [−0.014, +0.002] | 2 of 8 |
| Gradient alignment, R3 (unreliable score) | **−0.014** [−0.020, −0.008] | −0.006 [−0.015, +0.003] | 3 of 8 |
| Gradient size, raw (R6) | −0.003 [−0.009, +0.004] | **−0.011** [−0.015, −0.006] | 0 of 8 |
| Gradient size adjusted for length (R6) | +0.002 [−0.006, +0.010] | +0.004 [−0.002, +0.011] | 4 of 8 (2 ties) |

- **Gradient alignment, R3.** Each task's policy gradient (from its saved
  rollouts, at a fresh LoRA, sketched to 8,192 numbers) was compared with the
  mean gradient of a probe set. The best-aligned third trained worst of any
  arm, in all 8 draws. Later checks found the score was mostly noise
  (split-half agreement 0.31 from 90 informative probe tasks), so R3 was not
  a fair test.
- **Gradient alignment, R6, rebuilt properly.**
  - Gradients from a LoRA warmed for 24 Adam steps, at 3 checkpoints, full
    LoRA gradients sketched to 16,384 numbers.
  - Raw, Adam-preconditioned and LESS-style directions.
  - 300 probe tasks, and, as an oracle, the 96 held-out tasks that are mixed
    at warm-2.

  | Split-half agreement | LESS | Preconditioned | Raw |
  |---|---|---|---|
  | Probe (300 tasks) | 0.31 | 0.27 | 0.32 |
  | Held-out evaluation tasks (96) | 0.03 | −0.01 | 0.02 |

  None passed the 0.7 gate, so no alignment arms were trained. A task's own
  gradient is stable (cosine 0.97 between checkpoints), but different tasks'
  gradients are nearly orthogonal (mean |cos| 0.026), so any average over a
  target set is mostly noise.
- **Gradient size is answer length.** The loss is divided by completion
  tokens, so short answers give large gradients (Spearman −0.67). Raw
  small-gradient tasks (126 tokens per rollout) beat large-gradient ones (58
  tokens) by 1.1 points in all 8 draws, and beat matched random by +0.008
  [+0.000, +0.016]. With length held level, gradient size made no difference.
  So the effect is answer length, and it runs in the direction opposite to
  the gradient-size hypothesis.
- **R3's alignment arm may be the same effect.** It had the shortest tasks of
  R3's arms (81 vs 90 tokens), but the other R3 arms do not line up cleanly
  with length.

Details: `docs/rl/r3_results.md`, `docs/rl/diagnostics.md`,
`docs/rl/r6_results.md`.

## Answers to the project's questions

**How should RL task value be measured?** As the held-out pass-rate gain from
a short GRPO run, from a warmed-up checkpoint at which a no-signal control
gains nothing. Before the warm-up, every batch teaches the same format and
differences in content are swamped. Loss does not work: it can rise while
pass rate improves. At 0.5B this needs 128-task batches, 16 samples per
held-out task and 8 paired draws to resolve differences of about 0.005–0.01.

**Q1: is learnability enough?** For selection, nearly. It explains most of the
differences between batches, and none of gradient alignment, gradient size or
diversity added value at matched learnability. Two refinements:
- the window should sit at or slightly above the middle (nearly-solved over
  hardly-solved);
- two task properties may matter at the margin, more unit tests and longer
  answers. Both are cheap to read off a task and its rollouts, but both are
  exploratory.

**Q2: can rollout cost be cut?** Down to about one target rollout per task,
yes. Below that, no: every signal that skips the target's own rollouts lost
the training value. A cheaper model is useful only after calibration on about
100 tasks with target rollouts, and mainly for discarding tasks it solves
often, which the bigger model mostly solves too.

**Are gradient methods worth their cost for RL?** Not in this setting. A
gradient costs a rollout plus a backward pass, and the score it gives cannot
be told apart from noise. The cheaper per-task rollout signal is both
necessary and sufficient. For a bigger target screened by a cheaper model,
gradients are expected to transfer worse than pass rates: a task's gradient
under the proxy is zero whenever the proxy never or always solves it (46% of
the pool, including most of what the bigger model can learn from).

## SFT and RL compared

| | SFT (`docs/sft_results.md`) | RL (this report) |
|---|---|---|
| Value measured as | held-out loss reduction | held-out pass-rate gain |
| Warm-up needed first | yes | yes, two rounds |
| Pass-rate learnability p(1−p) | no effect (ρ = +0.04) | the main driver (76% of variance) |
| Task diversity | largest effect (32 distinct tasks ≈ 4× the value of 4 rollouts × 8 tasks) | no effect of topical spread when every task is distinct |
| Teacher difficulty | no effect | no information about the student's learnability |
| Gradient alignment (LESS) | sees content quality if the target set is representative | unreliable even against the evaluation set |
| Best cheap signal | distinct-task count; the student's own loss | 1–2 target rollouts per task |

Learnability matters in RL and not in SFT for a mechanical reason: GRPO learns
only from tasks whose attempts disagree, while SFT imitates every token
whatever the task's difficulty. Gradient alignment likely fails in RL because
each task's gradient comes from 8 short attempts with ±1 advantages, which
point in task-specific directions, whereas an SFT trajectory's gradient comes
from thousands of teacher tokens with shared structure. That explanation is
not tested here.

## Practical guidance for curating RL tasks (current evidence)

1. **Measure learnability with the target model's own rollouts.** Two
   rollouts per task are enough. With a probe pre-filter trained on about 300
   labelled tasks, about one per task on average.
2. **Drop tasks the target always or never solves.** They teach nothing.
3. **Favour the middle band (0.25 < p < 0.75), then nearly-solved tasks.**
   If the budget forces a cut, drop hardly-solved tasks (p ≤ 0.25) first.
4. **Do not substitute signals without target rollouts:** teacher pass rates,
   difficulty labels, task text, likelihood, hidden-state probes alone, or an
   older checkpoint's rollouts.
5. **If a cheaper model must screen,** calibrate its pass rate against about
   100 tasks with target rollouts, use it mainly to drop tasks it solves
   often, and expect the target's learnable band to sit in the proxy's hard
   band. Do not trust its never-solved tasks either way.
6. **Skip gradient-based ranking** and diversity-based selection.
7. **Possibly** prefer tasks with more unit tests and longer solutions. Both
   are cheap to check, but confirm them before relying on them.

## Limitations

- One target (Qwen2.5-Coder-0.5B, warm-2), one learning rate, and short runs
  (32 steps per batch). Values are for continued RL training of an already
  warmed-up model.
- Effects are about 1 point of held-out pass rate on a 0.50 baseline, close
  to the resolution of 8 draws.
- Draws from narrow bands overlap (each task appears in about 3 draws, about
  5 for hybrid, and 244 distinct tasks per R6 arm), so draws are not fully
  independent and intervals are somewhat optimistic.
- Single-function Python tasks from one dataset; the held-out set comes from
  the same distribution. Agentic tasks and external benchmarks are untested.
- "True" learnability is from 8 rollouts, so tasks near p = 0 or 1 are partly
  misclassified.
- The answer-length and test-count findings were not pre-registered, and
  length correlates with task type and source (for example, short KodCode
  stub-completion tasks).
- The cheaper-model screening result is at prediction level only. The one
  training test of a weaker model's rollouts (an older checkpoint of the
  target, R4) did not keep the value.

## Next steps

1. **Phase 7: a 7B target** (`docs/rl/next_steps.md`). Qwen2.5-Coder-7B on the
   same setup, with 0.5B, 1.5B and 3B proxies. Repeat the pass-rate bands and
   the cheap-signal arms, and add a pre-registered long- vs short-answer test
   at matched learnability. About 45–65 A100-hours on 2× A100 80GB. This
   settles whether the findings hold at a realistic size and whether a
   cheaper model's selection keeps its training value.
2. **Confirm the exploratory leads** (answer length, test count), separating
   length from task type.
3. **Agentic tasks** (SWE-style, with Docker sandboxes), only if the 7B
   results hold. This needs an 8-GPU node and likely hundreds of GPU-hours.

## Cost

| Experiment | Kaggle session time |
|---|---|
| R0 calibration | 6.2 h |
| R1 warm-up and validation | 4.1 h |
| R1b 128-task validation | 4.6 h |
| R1c warm-up 2 | 6.3 h |
| Pool profiling (3,000 tasks × 8 rollouts) | 0.8 h |
| Phase 1 cheap-signal features | 1.6 h |
| R2 (40 runs) | 7.3 h |
| R4 (32 runs) | 5.7 h |
| R3 (56 runs) | 10.3 h |
| R6 gradients and 40 runs | 9.2 h |
| **Total** | **about 56 h**, over three weeks of the free 30 h/week |
