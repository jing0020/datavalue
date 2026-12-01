# Valuing SFT data for coding agents: results so far

December 2026. Covers experiments E0–E3b, all run on Kaggle's free 2×T4 GPUs.
Design details and the full record are in `docs/sft_reference.md` (§5.6–5.10);
raw logs in `results/kaggle/`, reports in `results/e2/`, `results/e3a/`,
`results/e3b/`.

## Scope

**The problem.** Coding agents (SWE-bench, Terminal-Bench style) are trained on
trajectories: an issue, then a long sequence of the agent's reasoning, tool
calls (shell commands, file edits), and the environment's responses. Generating
and reviewing such data is expensive. We want a method that estimates
approximately how much a batch of trajectories would improve a model, cheaply
enough to use routinely. The estimates have three uses:
- filtering data;
- steering how new data is generated;
- choosing what humans should review.

**This report covers the SFT stage only.** The model learns by imitating
teacher trajectories token by token. The RL stage, where the model learns from
its own rollouts and a pass/fail reward, is studied separately: the literature
review found that its value signals differ.

**Questions studied.**
1. How should "value" be defined and measured for a batch of SFT trajectories?
2. Which properties of a batch make it more or less valuable (outcome, task
   diversity, difficulty, tool errors, repository spread)?
3. Can value be predicted without training on the batch? We compare signals
   that cost nothing, the student's own loss, gradient-similarity methods (LESS,
   TracIn, batch coherence), and pass-rate learnability from RL data selection
   (LearnAlign).

**Constraints.**
- Value is estimated per batch, not per trajectory.
- No training per measurement in production. Fine-tuning is used only to build
  ground truth for validating the estimators.
- Open models and open benchmark data.
- Compute must be a laptop or free GPUs (here, Kaggle's 30 h a week of 2×T4).

**Out of scope so far.**
- Resolve rate (tasks actually solved) as the outcome.
- Students larger than 0.5B.
- Datasets other than OpenHands trajectories on SWE-rebench.
- The RL stage.

## Methodology

1. **Define value as measured improvement.** The value of batch B is how much
   one pass of training on B lowers a fixed student's loss on a held-out test
   set, from repositories that never appear in training:
   V(B) = L(student) − L(student fine-tuned on B). Loss is measured on all
   assistant tokens and on action tokens (tool calls). Agreement of the
   student's next action with the reference is a behavioural check.
2. **Make the measurement precise enough to compare batches.** A warmed-up
   student (E1) means values reflect what a batch teaches beyond the output
   format. Every comparison is repeated on 3 independent draws of data and
   compared draw by draw, which cancels shared noise and gives confidence
   intervals. E0 measured cost and noise first.
3. **Build ground truth with controlled contrasts (E2).** Batches are equal in
   size and differ in one property at a time, such as resolved vs near-miss, or
   32 distinct tasks vs 4 rollouts × 8 tasks. Fine-tuning on each and measuring
   V shows which properties matter.
4. **Test estimators against that ground truth (E3a).** Score E2's batches
   without training (free signals, warm loss, gradient methods) and check
   whether each reproduces the measured values.
5. **Test selection with composition held level (E3b).** For each estimator,
   select its best and worst batches from the same pool, matched on all free
   signals (length, outcome, pass rate, task count). Measure their value by
   fine-tuning and compare with random batches. This isolates whether an
   estimator sees content quality beyond composition. That is the question that
   decides whether paying for gradient computation is worthwhile.

## Summary

- **What makes a batch of agent trajectories valuable for SFT, measured.**
  - Task diversity is the largest effect: 32 distinct tasks are worth about 4×
    as much as 4 rollouts of each of 8 tasks.
  - Near-miss failures teach as much as successes.
  - Trajectories that hit the turn limit teach less per window.
  - Tool-error rate, repository spread, and whether the teacher finds the task
    easy or hard show no effect.
- **Pass-rate learnability p(1−p) does not predict SFT value.** It is the key
  signal for RL data selection (LearnAlign), but in SFT the student imitates
  every token whatever the task's difficulty. It had no effect when varied
  directly (E2) and no correlation across matched batches (E3b, ρ = +0.04).
- **Gradient similarity (LESS) does see content quality, with a catch.** With
  the free signals held level, the top 32 trajectories by LESS beat the bottom
  32 by half a batch's whole value when the gradient target is the test
  distribution. Most of that comes from spotting bad data. When the target is a
  probe set from other repositories, only a quarter of that separation
  survives. How representative the target set is matters more than which
  gradient formula is used.
- **The cheap signals hold up.**
  - Distinct-task count, training-step count, and the student's own loss on a
    trajectory (forward pass only) are competitive with gradient methods.
  - Batch-level gradient coherence adds nothing once tasks are distinct.
- **Loss improvement is not the same as better actions.** Every batch lowered
  test loss, but next-tool agreement fell because training shifted the
  student's tool preference. Nothing here is yet validated against tasks
  actually solved.

## Setup

| Item | Choice |
|---|---|
| Data | `nebius/SWE-rebench-openhands-trajectories`: OpenHands trajectories on SWE-rebench tasks, about 10 teacher rollouts per task (6,306 tasks) |
| Training format | Qwen chat template with the 5 OpenHands tool schemas; loss on assistant tokens only; trajectories cut into 16k-token windows (system prompt + issue prefix, earlier turns as context, later turns as targets); median trajectory 52k tokens, about 10 windows |
| Student | Qwen2.5-Coder-0.5B-Instruct, LoRA r = 16 on all projections, AdamW lr 1e-4, one pass, one window per step |
| Starting point | One warmed-up checkpoint (E1, 800 windows), so batch values are measured on a student that already knows the format |
| Value of a batch B | test loss(warm student) − test loss(warm student fine-tuned on B) |
| Test set | 96 windows from 40 repositories that never appear in training; also loss on action tokens only (tool calls except `think`) and agreement of the student's next tool call with the reference at 48 decision points |
| Probe set | 48 trajectories from another 48 held-out repositories, as the target for gradient estimators |
| Noise control | every comparison has 3 independent draws of data, compared draw by draw; 95% intervals use t with 2 degrees of freedom |

## Experiments

### E0: calibration (T4)

| Student | 16k window step | Peak memory | Seed sd of test loss |
|---|---|---|---|
| 0.5B | 8.5 s | 7.1 GB | 0.0044 |
| 1.5B | 21.6 s | 11.4 GB | 0.0037 |

16k windows are the practical minimum: the fixed prefix (system prompt, tool
schemas, issue) is about 6.7k tokens. The 0.5B student is used throughout,
because the 1.5B would cost 2.5× per run.

### E1: warm-up

| Test set | Untouched | Warmed up |
|---|---|---|
| Loss, all assistant tokens | 1.165 | 0.673 |
| Loss, action tokens | 0.898 | 0.500 |
| Next tool matches reference | 6% | 69% |
| Next tool and target match | 2% | 40% |

### E2: what makes a batch valuable (33 fine-tunes, 11 arms × 3 draws)

Each arm is 32 full trajectories (about 300 windows). Loss value of a typical
batch: about +0.009.

| Question | Result (paired loss-value difference, 95% interval) |
|---|---|
| 4 rollouts × 8 tasks vs 32 distinct tasks | −0.0064 [−0.0086, −0.0042]: distinct tasks worth about 4× as much |
| Resolved vs near-miss (submitted, failed the tests) | −0.0011 [−0.0031, +0.0009]: no detectable difference |
| Resolved vs hit the turn limit | +0.0024 [+0.0013, +0.0035]: turn-limit worse, despite 46% more windows |
| Always-solved vs mixed-outcome tasks | +0.0003 [−0.0008, +0.0015]: no difference |
| Low vs high tool-error rate | −0.0010 [−0.0040, +0.0020]: no difference |
| 4 vs 32 repositories | −0.0004 [−0.0053, +0.0044]: no difference |

Draw-to-draw sd of a batch's value is 0.0002–0.002, so differences of about
0.002–0.003 are resolvable with 3 draws.

### E3a: do training-free estimators reproduce E2's values?

The 33 E2 batches were scored at the warm checkpoint without training. Per
window, one forward pass gives two LoRA gradients: one for all assistant tokens
and one for action tokens only. Each is count-sketched to 8,192 dimensions, plainly and
Adam-preconditioned (LESS). Up to 4 windows per trajectory were scored.

| Estimator | Rank correlation with value (33 batches) |
|---|---|
| Distinct tasks, training windows, p(1−p) (all free) | +0.48 to +0.53; distinct tasks alone explain 63% of variance |
| LearnAlign (p(1−p) × gradient alignment) | about +0.5, from its p(1−p) term |
| Batch gradient coherence | −0.55 (flags the duplicated-task batches in all 3 draws, only with 4 windows per trajectory) |
| First-order loss drop, test-set target | +0.51 |
| LESS cosine to probe | +0.16 |
| Warm loss | about 0 |

No gradient estimator added more than about 0.1 R² on top of the free signals.
But E2's batches differ mainly in composition, so this tests composition, not
content.

### E3b: does selecting by an estimator give better data, with composition held level?

For each estimator, the best 32 and worst 32 trajectories (one per task) were
drawn from each of 3 disjoint task sub-pools, plus random batches from the same
sub-pools. Scores were residualised on length, outcome, pass rate, p(1−p),
turns, and tool errors. Every batch fills the same quotas by length and outcome:
307–313 windows and 84.4% resolved in every arm. Loss value of a random batch:
+0.0089.

| Estimator | Best − worst | Best − random | Worst − random |
|---|---|---|---|
| LESS, test-set target (oracle) | **+0.0053 [+0.0012, +0.0093]** | +0.0026 [−0.0018, +0.0069] | **−0.0027 [−0.0053, −0.0002]** |
| LESS, probe target (production) | **+0.0012 [+0.0009, +0.0015]** | +0.0015 [−0.0008, +0.0038] | +0.0003 [−0.0018, +0.0024] |
| TracIn, probe target | +0.0009 [−0.0017, +0.0034] | +0.0006 [−0.0028, +0.0039] | −0.0003 [−0.0015, +0.0009] |
| Warm loss, high − low (no gradient) | +0.0018 [−0.0018, +0.0054] | +0.0019 [−0.0045, +0.0083] | +0.0001 [−0.0036, +0.0039] |
| Coherence, diverse − coherent | −0.0005 [−0.0039, +0.0029] | +0.0007 [−0.0026, +0.0040] | — |

Across all 33 E3b batches, rank correlation with value is:

| Signal | ρ | Variance explained |
|---|---|---|
| LESS, test target | +0.69 | 56% |
| LESS, probe target | +0.56 | 21% |
| TracIn | +0.51 | — |
| Warm loss | +0.45 | 13% |
| p(1−p) | +0.04 | 1% |

Adding p(1−p) to any gradient estimator changes nothing.

## Answers to the project's questions

**Which metric defines improvement?** Held-out loss is precise and cheap; action-token
loss moves with it. Next-action agreement on 48 points is too noisy (±7
points), and it is confounded by shifts in tool preference. In E3b the student
chose the shell tool more after training (25 → 29 of 48) and the editor less
(21 → 15), against a reference of 27 / 21. Resolve rate, the real target, needs a
student that solves tasks (≥ 7B) and a sandbox: not yet measured.

**Can batch value be predicted without training on the batch?**
- Composition: yes, from free signals.
- Content: partly, from gradient alignment, if the target set represents what
  the model should get better at.
- Scoring a window costs about as much as training on it. So gradient scoring
  pays off only when it is reused (one scoring pass ranks many candidate
  batches) or sampled (4 windows per trajectory sufficed in E3a).

**Is LearnAlign the answer for SFT?** No. Its gains come from p(1−p), which is
mechanically tied to the RL signal: GRPO gets no gradient from a task whose
rollouts all succeed or all fail. SFT has no such link. Keep it for the RL stage,
ideally with the student's own pass rate.

## Practical guidance for using SFT trajectory data (current evidence)

1. Prefer one trajectory per task over several rollouts of the same task.
2. Keep near-miss failures; do not filter to resolved only.
3. Down-weight or truncate trajectories that end at the turn limit.
4. Do not filter by teacher pass rate or p(1−p). Resolved trajectories of
   always-solved tasks are 66% of the resolved data and are as valuable as the rest.
5. To rank content, use LESS-style gradient alignment against a target set
   drawn from the distribution you care about. Its most reliable use is
   flagging the worst data for removal or human review. Warm loss is the cheap
   fallback.

## Limitations

- One student (0.5B), one checkpoint, one learning rate, one pass. Values are
  for continued fine-tuning of an already format-trained student.
- Loss-based value only; not validated against resolve rate.
- Three draws per arm. Production-relevant differences (about 0.001–0.002) are
  near the resolution limit.
- One dataset and one teacher scaffold (OpenHands on SWE-rebench).
  Terminal-Bench-style data is untested.
- Teacher pass rate stands in for difficulty; the student's own pass rate is
  unavailable at 0.5B.
- A model quirk: the 0.5B student cannot learn to emit `<tool_call>`. Its
  embedding is tied, barely trained, and LoRA does not train embeddings.
  Calls are parsed from the JSON, so metrics are unaffected.

## Next steps

1. **How representative must the target set be?** Compare probes from other
   tasks of the test repositories, from held-out repositories (current), and
   from a handful of test-like issues. This decides how much target data a
   production user must collect.
2. **More draws for the production candidates** (LESS-probe, warm loss,
   random), from a larger scored pool.
3. **Larger GPUs** (e.g. 2×A100): a 1.5B–7B student, 32k windows, hundreds of
   measured batches, and, with a sandbox, resolve rate as the outcome. That
   settles whether loss-based value tracks solved tasks.
4. **RL stage**: LearnAlign-style learnability with the student's own pass rate.

## Cost

| Experiment | Kaggle session time |
|---|---|
| E0 calibration (0.5B and 1.5B) | about 4 h |
| E1 warm-up | 2.8 h |
| E2 (33 fine-tunes) | 18.8 h |
| E3a (4,211 windows scored) | 9.9 h |
| E3b (33 fine-tunes) | 18.4 h |
| **Total** | **about 54 h**, within the free 30 h/week |
