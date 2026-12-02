# R0 results: calibrating the RL value measurement

1 December 2026. 6.2 h on Kaggle 2×T4. Script `scripts/rl/r0_calibrate.py`;
log `results/rl/r0/log.txt`; design in `plan.md`.

## What R0 did

- **Profiling:** Qwen2.5-Coder 0.5B and 1.5B were each profiled on the same 768
  KodCode tasks, 8 samples per task.
- **Student choice:** the job picked the 0.5B.
- **Training runs:** from the untouched 0.5B student, GRPO ran on 32-task
  batches (TRL; LoRA r = 16; 8 tasks × 8 samples per step; 4 epochs = 16 steps):
  - mixed-outcome tasks at two learning rates × two seeds;
  - a control of never/always-solved tasks at each learning rate.
- **Measurement:** held-out pass rate on 256 other tasks, 4 samples each, plus
  greedy pass rate and the loss of reference solutions.

## Results

### Student profiles

(768 KodCode tasks × 8 samples, max 512 new tokens):

| | 0.5B | 1.5B |
|---|---|---|
| Mean pass rate | 0.25 | 0.52 |
| Mixed tasks (0 < p < 1) | 54% | 68% |
| Never / always solved | 43% / 3.6% | 17% / 16% |
| Completion tokens (mean); truncated at 512 | 323; 11% | 196; 2% |
| Seconds per 64 completions (HF generate, T4) | 47 | 83 |

The 0.5B was chosen (more than 25% of tasks mixed).

### Training runs

Held-out pass rate (256 tasks × 4 samples; greedy in brackets). Untrained
student: 0.196 and 0.213 with two sampling seeds (greedy 0.289).

| Batch (32 tasks), lr | Seed | After 2 epochs (8 steps) | After 4 epochs (16 steps) | Reference loss after 4 epochs (base 0.378) |
|---|---|---|---|---|
| Mixed, 2e-5 | 0 | 0.241 (0.340) | 0.275 (0.383) | 0.370 |
| Mixed, 2e-5 | 1 | 0.239 (0.348) | 0.262 (0.375) | 0.372 |
| Mixed, 1e-4 | 0 | 0.281 (0.410) | 0.330 (0.375) | 0.418 |
| Mixed, 1e-4 | 1 | 0.279 (0.379) | 0.345 (0.395) | 0.406 |
| Never/always (control), 2e-5 | 0 | 0.220 (0.305) | 0.260 (0.363) | 0.380 |
| Never/always (control), 1e-4 | 0 | 0.294 (0.402) | 0.328 (0.398) | 0.398 |

## Readings

1. **The measurement works.** GRPO on 32 tasks moves held-out pass rate by
   +0.03 to +0.14, and training seeds agree within about 0.015. Evaluation
   noise is about ±0.01 (two base evaluations differ by 0.017).
2. **But the gain is mostly generic, not task-specific.** The control batch
   (tasks the student never or always solved in profiling) gained almost as
   much as the mixed batch. It still had 12–38% mixed groups per step, because
   8 profiling samples misclassify some tasks. Completions got much shorter
   (about 320 → 140–300 tokens, fewer truncations at 512). The first thing RL
   teaches this student is the answer format: code only, short, terminated. Any
   batch with a few mixed groups teaches that, so batch differences in content
   would be swamped.
3. **Loss and pass rate disagree in RL.** At lr 1e-4, pass rate rises while
   the loss of the reference solutions rises too (0.378 → 0.41): the policy
   moves away from the reference style. This confirms pass rate, not loss, as
   the outcome for the RL stage.
4. **Learning rate.** 1e-4 learns faster but drifts (length collapse, rising
   reference loss); 2e-5 is stable.
5. **Cost.** A TRL step (8 tasks × 8 completions) takes 70–90 s. One held-out
   evaluation (1,280 completions) takes about 16 min. A run of 16 steps plus
   one final evaluation is about 50 min per GPU.

## Consequences

See `next_steps.md` for the resulting plan.

- **Warm start, as in SFT.** Run GRPO first on a separate warm-up set until
  held-out pass rate and completion length plateau. Then measure batch values
  from that checkpoint, so they reflect what a batch teaches beyond the format.
  Check: from the warm checkpoint, the never/always control should gain about 0.
- lr 2e-5, 4 epochs per 32-task batch; held-out 256 tasks × 4 samples; 3 draws
  per arm.
- Generation is the bottleneck; vLLM (supported on T4) for both TRL rollouts
  and evaluation would cut run time several-fold, and should be tried in the
  warm-up job.
