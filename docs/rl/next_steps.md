# RL next steps

R0 (`r0_results.md`) showed that the measurement is sensitive but that, from
the untouched student, most of RL's early gain is generic: learning the answer
format (code only, short, finished). Any batch with a few mixed rollout groups
teaches that, so differences in task content would be swamped. The plan
therefore warms the student up first, as the SFT study did, and validates the
measurement from that checkpoint before the experiments that answer the
question.

## Option A (12–15 Dec 2026): status

The questions, as reframed on 12 Dec:
- **Q1:** is the target model's own learnability p(1−p) enough to value RL
  tasks, or does something else matter once learnability is matched?
- **Q2:** can rollout cost be cut with a cheaper model's rollouts or with
  signals that need no rollouts?

The target is the warm-2 Qwen2.5-Coder-0.5B on KodCode. The cheaper-model
question is also studied at prediction level with the untrained 1.5B as target
and the untrained 0.5B as proxy. Option B (a 1.5B target trained with RL;
agentic SWE tasks) waits for an A100.

| Phase | Work | Status | Results |
|---|---|---|---|
| 0 | Faster test runner (fork server, 2× faster, same rewards); general arm-manifest RL runner (`scripts/rl/run_arms.py`) and analysis (`scripts/rl/analyze_arms.py`); 3,000-task pool profiled at warm-2 (8 rollouts each, `scripts/rl/r2_pool.py`) | done 13 Dec | `data/rl/r2_pool.json` |
| 1 | Q2 at prediction level: cost vs accuracy of cheap learnability signals (`scripts/rl/q2_features.py`, `q2_analysis.py`) | done 13 Dec | `q2_prediction.md` |
| 2 | R2, Q1 shape: random, mixed, hard, middle, easy; 8 draws each | done 13 Dec | `r2_r4_results.md` |
| 3 | R3, Q1 matched: learnability held level, vary gradient alignment, test count, diversity | done 14 Dec | `r3_results.md` |
| 4 | R4, Q2 downstream: train on batches picked by cheap signals (k2, hybrid, probe, calibrated older checkpoint) | done 14 Dec | `r2_r4_results.md` |
| 5 | RL write-up parallel to `docs/sft_results.md` | to do | |

**Answers so far:**
- **Q1:**
  - Learnability is the dominant factor: across 9 arms it explains 76% of the
    gain.
  - Nearly-solved tasks beat hardly-solved ones at the same p(1−p).
  - With learnability matched, gradient alignment with the held-out set
    *hurts*. Test count may help (weak). Diversity does not help.
- **Q2:**
  - About 1 target rollout per task (a hidden-state probe pre-filter, then 2
    rollouts) keeps all of the value.
  - Signals without target rollouts do not.
  - A cheaper model's rollouts help only after calibration on about 100
    target-labelled tasks, and did not carry through to training value for
    the RL-trained target.

## R1: warm-up and validation (done; results in `r1_results.md`)

1. **Warm-up.** GRPO on 256 warm-up tasks (KodCode tasks outside R0's 768),
   lr 2e-5, 2 epochs (64 steps). Evaluate held-out pass rate and completion
   length after each epoch, to check the plateau. Two seeds in parallel, one per
   GPU, show how reproducible the warm checkpoint is. Seed 0's adapter becomes
   the starting point.
2. **Re-profile at the warm checkpoint.** 8 samples for each of R0's 512 pool
   tasks give the warm policy's p, which R2/R3 select on. The warm student is
   also evaluated twice on held-out, to give its baseline and evaluation noise.
3. **Validation.** From the warm checkpoint, GRPO (4 epochs) on two batches
   from the pool, 2 seeds each:
   - **mixed:** 32 tasks with 0 < p < 1 under the warm policy;
   - **control:** 32 tasks the warm policy never or always solves.

   **Pass criterion:** the control gains about 0 (within noise) and the mixed
   batch gains clearly more. If so, the measurement reflects task content
   and R2/R3 can proceed. If the control still gains as much, the generic
   effect is not exhausted: warm up longer, or use a larger student.

Same held-out set (256 tasks × 4 samples) and settings as R0, so the numbers are
comparable. Estimated 4–4.5 h on Kaggle.

## Status after R1 (2 Dec 2026)

- **Warm-up works.** It removes the generic format effect: the control batch
  now gains about 0.
- **The measurement now lacks power.** A 32-task batch gains about +0.01,
  roughly one noise unit.
- **Next:**
  - make generation fast (vLLM; done, see below);
  - re-run the validation with larger batches (about 128 tasks) and a
    lower-noise evaluation (16 samples per held-out task), several seeds;
  - only then start R2/R3.

## R1b: validation with power (done 9 Dec; results in `r1b_results.md`)

From the R1 warm checkpoint (its adapter is in the R1 job's Kaggle output, which
later jobs mount), run mixed, control and random batches of about 128 tasks,
2–3 seeds each. Evaluate on the 256 held-out tasks with 16 samples each, using
vLLM (tested; see below). Same pass criterion as R1.

## Speed: vLLM works on the T4 (tested 3 Dec 2026)

`scripts/rl/vllm_test.py`; log `results/rl/vllm_test/log.txt`; 0.4 h.
- **Setup.** vLLM 0.34, the version TRL 1.19 needs, runs on the T4 with its
  Triton attention backend. Two setup fixes were needed: remove Kaggle's
  preinstalled torchao 0.10, and run vLLM's engine in-process
  (`VLLM_ENABLE_V1_MULTIPROCESSING=0`).
- **Accuracy.** vLLM agrees with the Hugging Face evaluator on the same models
  (256 held-out tasks; vLLM with 16 samples each):

| Model | HF pass rate (4 samples, two runs) | vLLM pass rate (16 samples) | HF greedy | vLLM greedy | Tokens HF / vLLM |
|---|---|---|---|---|---|
| Untrained 0.5B | 0.196 / 0.213 | 0.212 | 0.289 | 0.285 | 323 / 328 |
| R1 warm checkpoint | 0.326 / 0.326 | 0.330 | 0.391 | 0.395 | 261 / 261 |

- **Evaluation speed.** 4,096 sampled completions plus their unit tests took
  18 min, against 16 min for 1,280 with Hugging Face. That is 4× the samples in
  about the same time. Generation alone is roughly 4–5× faster.
- **The unit tests are now the bottleneck.** Both GPU workers share Kaggle's 4
  CPUs, and running tests takes about 40% of evaluation time. Running several
  tests per process, or a pre-forked runner, would cut this.
- **Training speed.** A TRL GRPO step with vLLM rollouts (colocate mode) takes
  31 s, against about 80 s with Hugging Face generation: 2.6× faster.

Consequence: R1b, R2 and R3 use vLLM for rollouts and evaluation, with 16
evaluation samples per held-out task.

**R1b sizing.** 128 tasks × 2 epochs = 32 steps (about 17 min) plus one 18-min
evaluation is about 35 min per run per GPU. Mixed, control and random batches ×
3 seeds is 9 runs: about 3 h of session time on two GPUs.

## After R1c (10 Dec 2026; results in `r1c_results.md`)

Warm-up 2 worked: from the warm-2 checkpoint (held-out 0.50) the no-signal
control gains 0. But a random 128-task batch now gains only about +0.01, so R2
needs more statistical power than planned:
- **Larger profiled pool.** Profile about 2,000–3,000 new KodCode tasks at
  warm-2 (8 samples each, vLLM: about 1.5–2 h on two GPUs), so that p-band and
  diversity arms can each be drawn many times without overlap.
- **More signal per run.** 256-task batches, or 4 epochs, to roughly double
  the effect; to be decided from one quick pilot.
- **Draws.** 8 or more paired draws per arm, with random as the reference arm.

## After R1b (9 Dec 2026)

1. **Warm-up 2.** Continue GRPO from the R1 warm checkpoint on new KodCode
   tasks (not in R0's 768 or R1's warm-up set) and evaluate after each epoch.
   Stop when held-out pass rate and completion length level off. Then check
   that a control batch now gains about 0.
2. **R2 design.** Random batches are the reference arm. Each arm's value is
   its paired difference from a random batch of the same size and draw,
   about 6 draws per arm, 128-task batches, 2 epochs.

## R2 and R3 (unchanged in purpose)

- **R2 controlled contrasts** from the warm checkpoint: p bands, distinct vs
  repeated tasks, full vs weakened tests, GRPO vs Dr. GRPO.
- **R3a head-to-head:** best 32 by learnability p(1−p), by gradient alignment
  (GradAlign, LearnAlign), by teacher p (no rollouts), against random 32.
- **R3b matched:** with p(1−p) held level, does gradient alignment, diversity or
  verifier quality still separate good from bad tasks?

Outcome throughout: held-out pass rate, 3 draws per arm, paired by draw.
