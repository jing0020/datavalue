# RL next steps

R0 (`r0_results.md`) showed that the measurement is sensitive but that, from
the untouched student, most of RL's early gain is generic: learning the answer
format (code only, short, finished). Any batch with a few mixed rollout groups
teaches that, so differences in task content would be swamped. The plan
therefore warms the student up first, as the SFT study did, and validates the
measurement from that checkpoint before the experiments that answer the
question.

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
  - make generation fast (vLLM);
  - re-run the validation with larger batches (about 128 tasks) and a
    lower-noise evaluation (16 samples per held-out task), several seeds;
  - only then start R2/R3.

## R1b: validation with power (next week's quota)

From the R1 warm checkpoint (its adapter is in the R1 job's Kaggle output, which
later jobs mount), run mixed, control and random batches of about 128 tasks,
2–3 seeds each. Evaluate on the 256 held-out tasks with 16 samples each, using
vLLM. Same pass criterion as R1.

## Speed

Generation dominates the cost: about 47 s per 64 completions with Hugging Face
generation on a T4, and 16 min per held-out evaluation. After R1 this is
a prerequisite, not an optimisation. A separate small job will test vLLM on
Kaggle's T4. vLLM pins its own torch version, so it is tested in isolation
first. The job checks two things:
- throughput;
- that vLLM's sampled pass rates match the Hugging Face evaluator's on the
  same model.

If both hold, vLLM is used for evaluation and for TRL's rollouts
(`use_vllm`, colocate mode).

## R2 and R3 (unchanged in purpose, sized after R1)

- **R2 controlled contrasts** from the warm checkpoint: p bands, distinct vs
  repeated tasks, full vs weakened tests, GRPO vs Dr. GRPO.
- **R3a head-to-head:** best 32 by learnability p(1−p), by gradient alignment
  (GradAlign, LearnAlign), by teacher p (no rollouts), against random 32.
- **R3b matched:** with p(1−p) held level, does gradient alignment, diversity or
  verifier quality still separate good from bad tasks?

Outcome throughout: held-out pass rate, 3 draws per arm, paired by draw.
