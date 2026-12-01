# RL stage: is pass-rate learnability p(1−p) enough to value training tasks?

Plan, December 2026. Builds on the SFT results (`docs/sft_results.md`) and the
literature review (`docs/literature_review.md` §3).

## Question

In RL with verifiable rewards, the unit of data is a **task** (prompt + verifier).
The model learns from its own rollouts. Current practice values tasks by the
policy's pass rate p: keep tasks with 0 < p < 1, or weight them by p(1−p). This
is the core of LearnAlign, DAPO dynamic sampling, online difficulty filtering
and SWE-Master.

We want to know:
1. Is p(1−p) a good measure of a task's value for RL, and is its shape right?
2. Does anything else predict value once p(1−p) is held level? Candidates:
   diversity, relevance to the target, verifier quality, gradient alignment.
3. Can a zero-rollout estimate of p (a teacher's or a smaller model's pass rate,
   or a difficulty label) replace the policy's own rollouts? This matters for
   agentic tasks, where each rollout is expensive.

## Why p(1−p) works, and where it might not

Under GRPO, a task's rewards are compared within its group of k rollouts. If all
rollouts succeed or all fail, every advantage is zero and the task contributes
no gradient. The reward variance of a task is exactly p(1−p). So p(1−p) captures
whether a task can teach anything now. That is a mechanical link SFT does not
have, which is why the SFT result (p(1−p) useless) need not carry over.

Where it can fall short:

| Hypothesis | Why p(1−p) would miss it | Test |
|---|---|---|
| H1 Shape | With std-normalised advantages (standard GRPO), every mixed-outcome task gets equal weight, whatever p is. What p(1−p) tracks then is mostly the chance of a mixed group. Hard-but-solvable tasks (low p) may teach more transferable skills than nearly-solved ones (high p), and p(1−p) is symmetric. | Arms by p band |
| H2 Diversity | In SFT, distinct tasks were worth about 4× repeated ones; p(1−p) is per task and blind to redundancy | Distinct vs repeated or near-duplicate tasks |
| H3 Relevance | In SFT, gradient alignment with the target separated good data from bad, and the target set mattered | Gradient alignment with probe (GradAlign / LearnAlign / CROPI style), with p(1−p) matched |
| H4 Verifier quality | Weak tests reward wrong code; p(1−p) looks healthy on a hackable task | Same tasks with full vs weakened tests (a controlled corruption); test-strength scores |
| H5 Cheaper p | The policy's own p needs k rollouts per task | Select by teacher p, R1 p, difficulty label, or a smaller model's p, vs the student's own p |
| H6 Moving target | p changes during training; never-solved tasks may become learnable | p = 0 arm over a longer horizon |

## Environment: single-turn code tasks now, agentic tasks later

Agentic SWE / terminal RL needs a Docker sandbox per rollout, which Kaggle does
not provide. The questions above are about the RL signal, not about the agent
scaffold. So the first study uses short-horizon code tasks whose reward is a
Python unit-test run (a subprocess with a timeout). The same code is then moved
to agentic tasks on a GPU server with Docker (SWE-rebench V2, R2E-Gym).

**Data: `KodCode/KodCode-Light-RL-10K`.** 10,000 Python problems built for RL,
each with:
- pytest tests and a reference solution;
- free difficulty signals: GPT-4o pass rate, DeepSeek-R1 pass rate (3 trials
  each) and a difficulty label.

Held-out evaluation also uses MBPP+ / HumanEval+ (EvalPlus) as an external check.

**Student: Qwen2.5-Coder-0.5B-Instruct** (1.5B if 0.5B solves too little),
trained with LoRA. GRPO with group size 8, no KL term (as in DAPO), std-normalised
advantages, and a Dr. GRPO variant (no std normalisation) as one arm.

## Value of a task batch

V(B) = held-out pass rate after a short GRPO run on B − held-out pass rate before,
from a fixed starting checkpoint. The held-out pass rate is the mean pass@1 over
held-out tasks, from n samples each.

The held-out set has two parts:
- KodCode tasks the student solves sometimes (base p between 0.1 and 0.9),
  where change is visible;
- MBPP+ / HumanEval+ as an external check.

**Not loss.** In SFT, loss stood in for improvement because the 0.5B student
solves almost no SWE tasks. Here the reward is cheap to check and the student
solves a useful share of tasks, so value is measured on the real outcome:
tasks solved. Held-out loss on reference solutions is logged as a secondary
metric, to see whether the two agree. Pass rate from a few samples per task is
noisier than loss, so R0 measures evaluation noise and sizes the held-out set
and the number of samples to match.

As in SFT, every comparison uses 3 independent draws, compared draw by draw.

## Experiments

| Step | What | Output |
|---|---|---|
| **R0 calibration** | Throughput (rollouts/s, GRPO step time) on a T4. Evaluation noise: the same model evaluated twice. Training noise: the same batch trained with different seeds. Learning rate and steps per batch. | Cost per run; the smallest detectable difference |
| **R1 pool profiling** | 8 rollouts per task from the starting student for about 3,000 KodCode tasks: the student's own p. Per-task policy-gradient sketches from the same rollouts (no extra cost). Splits by task family: pool, probe, held-out test. | p for every task; gradient features; zero-rollout signals joined |
| **R2 controlled contrasts** | Batches of 32 tasks, equal size, one property varied: p bands (0, (0, 0.25], (0.25, 0.75], (0.75, 1), 1); 32 distinct vs 8 × 4 repeated; full vs weakened tests; GRPO vs Dr. GRPO on the middle band | Ground truth: does value follow p(1−p), and how? |
| **R3a head-to-head selection** | Realistic selection, nothing matched: the best 32 tasks by learnability p(1−p) (student's own p), by gradient alignment to probe (GradAlign), by LearnAlign (p(1−p) × pool alignment), and by a zero-rollout p estimate (teacher p), against random 32 tasks, from the same pool. | Which selection rule gives the most valuable batch: learnability vs gradients vs random |
| **R3b matched selection** | Like SFT's E3b: with p(1−p) and the other free signals held level, best vs worst vs random batches by each other estimator. Candidates: gradient alignment to probe (GradAlign), pool alignment (LearnAlign), advantage-weighted gradient norm, test strength, novelty or diversity, SFT value of the reference solution. | Does anything add to p(1−p)? |

## Estimators

| Estimator | Cost |
|---|---|
| Student p, p(1−p), asymmetric shapes such as p(1−p)², chance of a mixed group of 8 | k rollouts per task |
| Teacher p (GPT-4o, R1), difficulty label | free, from the dataset |
| Smaller or larger model's p | rollouts from another model |
| Policy-gradient alignment to probe / pool (GradAlign, LearnAlign), I-PPO-style episode influence | rollouts + one backward pass |
| Gradient magnitude of the GRPO loss | same |
| Test strength: number of tests; does a trivial or wrong solution pass | test runs, no model |
| Diversity: embedding or gradient novelty against the rest of the batch | cheap |
| Cross-stage: SFT value (LESS / warm loss) of the reference solution | one forward/backward pass |

## Cost (estimates; R0 replaces them)

A GRPO step on 8 tasks × 8 rollouts of about 400 tokens with a 0.5B model on a T4
is roughly 20–30 s with batched Hugging Face generation. One run is 32 tasks for
2–4 epochs (8–16 steps), plus held-out evaluation, about 20–30 min per GPU. That
is 4–5 runs an hour on Kaggle's two T4s: R2 (about 30 runs) and R3 (about 40 runs)
each fit in a week's 30 h. RL runs are far cheaper than the SFT runs, because
rollouts are short.

## Risks

- **Too weak a signal.** A few GRPO steps on 32 tasks may move held-out pass rate
  by less than evaluation noise. Mitigation: R0 sizes the held-out set and the
  steps per run; use the mid-p held-out tasks; fall back to more tasks per batch.
- **Proxy domain.** Single-turn code is not agentic SWE. The signal questions
  transfer; the costs and verifier problems differ. The code is built so the
  environment can be swapped.
- **Executing generated code.** Runs in a subprocess with time and memory limits,
  inside a disposable Kaggle or server container.
- **The student is too weak.** If 0.5B solves under about 15% of tasks, the pool
  has few mixed tasks; use the 1.5B.

## What would answer the user's question

- **p(1−p) is enough** if in R2 value follows the p bands as predicted (middle >
  edges, 0 and 1 ≈ zero) and in R3 nothing separates best from worst once
  p(1−p) is matched.
- **Something else helps** if any R3 estimator beats random at matched p(1−p).
  The two prime candidates, from the SFT results, are diversity and alignment to
  a good target; verifier quality is a third.

## Implementation (R0, December 2026)

- `dv/codeenv.py`: KodCode loading, prompt format, code extraction and the test
  runner. Each completion runs in its own Python process with time, CPU and
  memory limits. Tests either import from `solution` or call its functions
  directly; both work, and tests that need pytest fixtures are run by pytest.
  On 300 random tasks, reference solutions pass 94.7% (failing tasks are
  dropped) and an empty stub passes 0%.
- `dv/rl.py`: training is **TRL's `GRPOTrainer` (trl 1.19)**, not our own loop,
  so the measurement does not depend on a home-made GRPO. Settings: LoRA r = 16,
  DAPO token-level loss, group-normalised advantages (`scale_rewards="none"`
  for Dr. GRPO), no KL term, one update per batch of rollouts, temperature 1
  with no top-p / top-k / repetition penalty. Our own code covers only
  sampling for evaluation, the held-out pass rate, and reference-solution loss.
  Later gradient estimators need per-task policy gradients, which TRL does not
  expose; they will be computed by our code and checked against TRL's loss on
  the same rollouts.
- `scripts/r0_calibrate.py`: a coordinator that starts one worker process per
  GPU, because TRL assumes one process per GPU. On Kaggle it is shipped with
  `kaggle/build_kernel.py --bundle`, which writes the code as files and runs the
  script as a normal process.

## R0 results (1 Dec 2026; 6.2 h on Kaggle 2×T4; `results/kaggle/r0/log.txt`)

**Student profiles** (768 KodCode tasks × 8 samples, max 512 new tokens):

| | 0.5B | 1.5B |
|---|---|---|
| Mean pass rate | 0.25 | 0.52 |
| Mixed tasks (0 < p < 1) | 54% | 68% |
| Never / always solved | 43% / 3.6% | 17% / 16% |
| Completion tokens (mean); truncated at 512 | 323; 11% | 196; 2% |
| Seconds per 64 completions (HF generate, T4) | 47 | 83 |

The 0.5B was chosen (more than 25% of tasks mixed).

**Held-out pass rate** (256 tasks × 4 samples; greedy in brackets). Untrained
student: 0.196 and 0.213 with two sampling seeds (greedy 0.289).

| Batch (32 tasks), lr | Seed | After 2 epochs (8 steps) | After 4 epochs (16 steps) | Reference loss after 4 epochs (base 0.378) |
|---|---|---|---|---|
| Mixed, 2e-5 | 0 | 0.241 (0.340) | 0.275 (0.383) | 0.370 |
| Mixed, 2e-5 | 1 | 0.239 (0.348) | 0.262 (0.375) | 0.372 |
| Mixed, 1e-4 | 0 | 0.281 (0.410) | 0.330 (0.375) | 0.418 |
| Mixed, 1e-4 | 1 | 0.279 (0.379) | 0.345 (0.395) | 0.406 |
| Never/always (control), 2e-5 | 0 | 0.220 (0.305) | 0.260 (0.363) | 0.380 |
| Never/always (control), 1e-4 | 0 | 0.294 (0.402) | 0.328 (0.398) | 0.398 |

Readings.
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

Consequences for R2/R3:
- **Warm start, as in SFT.** Run GRPO first on a separate warm-up set until
  held-out pass rate and completion length plateau. Then measure batch values
  from that checkpoint, so they reflect what a batch teaches beyond the format.
  Check: from the warm checkpoint, the never/always control should gain about 0.
- lr 2e-5, 4 epochs per 32-task batch; held-out 256 tasks × 4 samples; 3 draws
  per arm.
- Generation is the bottleneck; vLLM (supported on T4) for both TRL rollouts
  and evaluation would cut run time several-fold, and should be tried in the
  warm-up job.
