# How coding agents are trained on trajectories (SFT): reference recipes, example data, experiment design

Purpose: pin down what "training on a task + trajectory" concretely means in
published practice, so the value-measurement experiment matches it.

**Sources and how they were read.** Unlike the literature review, everything in
sections 1–3 was read first-hand in this session: the Nebius blog post and model
card, the CoderForge blog post, the SWE-smith paper, training guide, conversion
code and training config, and the SWE-Gym, SWE-Prime, SWE-Lego, Nemotron-Terminal
and Open-SWE-Traces papers (arXiv HTML). Statistics in section 2 were computed here
from the Nebius dataset. Closed-lab practice is not public and is not covered.
"Not stated" means I looked and the source does not say.

---

## 1. Reference recipes

### 1.1 The common pattern

1. **Task** = issue text + repository snapshot in a Docker image + hidden tests.
2. **Rollouts**: a strong teacher model, inside an agent scaffold, attempts each
   task several times at non-zero temperature.
3. **Verification**: the hidden tests label each rollout resolved / not resolved.
4. **Selection**: choose which rollouts to keep (this is where recipes disagree).
5. **Formatting**: one whole trajectory becomes **one** training sequence in the
   student's chat/tool-call template. Cross-entropy loss on assistant tokens
   only; system prompt, issue, and tool outputs are context.
6. **Training**: full-parameter fine-tuning, long context (32k–131k tokens), 2–5 epochs.

Nebius calls this rejection-sampling fine-tuning (RFT): "training on successful
trajectories filtered from multiple solution attempts".

### 1.2 Recipe comparison

| | Teacher / scaffold | Rollouts per task | Selection rule | Format, loss | Training |
|---|---|---|---|---|---|
| **Nebius RFT** ([blog](https://nebius.com/blog/posts/openhands-trajectories-with-qwen3-coder-480b)) | Qwen3-Coder-480B / OpenHands 0.54, temp 0.7, ≤100 turns | ~10 (measured, §2) | "exclusively successful trajectories (resolved=true)"; no cap | Student's own chat template (tool-call arguments must be deserialised first); loss mask not stated | Qwen3-30B / 235B, all params except MoE router and embeddings; lr 4e-6 cosine; batch 32; 5 / 3 epochs; seq len 131,072; 16×B200 for 65 h |
| **CoderForge** ([blog](https://www.together.ai/blog/coderforge-preview)) | Qwen3-Coder-480B / OpenHands 0.52, temp 0.7, ≤100 steps | 8 (R2E-Gym, SWE-rebench), 4 (SWE-smith) | Keep all whose patch passes all tests: 155k of 258k | Qwen-Coder XML tool template; tokenised data with loss masks is published | Qwen3-32B and 4B; lr 1e-5 cosine; 128k context; multi-packing; 64×H100 |
| **SWE-smith** ([paper](https://arxiv.org/abs/2504.21798), [code](https://github.com/SWE-bench/SWE-smith)) | Claude 3.7 Sonnet / SWE-agent, ≤75 steps, $2 cap | up to 3 runs in ablations | Resolved only, then **at most 3 trajectories per task** → 5,016 | Converted to plain-text XML function calls; system prompt replaced by the inference prompt; `train_on_input: False` | Qwen2.5-Coder-32B, full FT, torchtune on Modal; lr 1e-4 (config name); 3 epochs; max_seq_len 32,768 |
| **SWE-Gym** ([paper](https://arxiv.org/abs/2412.21139)) | GPT-4o, Claude 3.5 / OpenHands; also self-rollouts, 30 per task at temp 1.0 | varies | Resolved only; **per-instance cap of 2**, "prefer fewer" response rounds | — | Qwen2.5-Coder-32B; trajectories ≤32k tokens |
| **SWE-Lego** ([paper](https://arxiv.org/abs/2601.01426)) | Qwen3-Coder-480B / OpenHands 0.53, ≤100 turns, git history sanitised | not extracted | Resolved minus cheaters (e.g. edits tests) **plus semi-resolved** (found the right file, wrong fix): 14.1k + 4.0k | Full trajectory as context; **loss masked on assistant turns that caused a tool error** | Qwen3-8B / 32B, full FT, LLaMA-Factory; lr 1e-4 / 5e-5; 4 epochs; batch 64; 128k context; easy→hard curriculum by trajectory length |
| **SWE-Prime** ([paper](https://arxiv.org/abs/2608.27449)) | uses Nebius data | — | Top 10% of resolved by process + result score, spread over issue clusters | Whole trajectory as context; **loss only on assistant tokens in LLM-selected segments** (score ≥7/10) | Nebius recipe unchanged |
| **Nemotron-Terminal** ([paper](https://arxiv.org/abs/2602.21193)) | DeepSeek-V3.2 / Terminus 2 (JSON: analysis, plan, commands) | not extracted | **No filtering** adopted | Terminus 2 JSON responses | Qwen3-8B/14B/32B; lr 2e-5; 2 epochs; max seq 32,768; batch 128 |
| **Open-SWE-Traces** ([paper](https://arxiv.org/abs/2606.16038)) | MiniMax-M2.5 (thinking), Qwen3.5-122B / OpenHands + SWE-agent | — | Compares resolved-only vs all; git-hacking trajectories removed by AST scan | Thinking and non-thinking variants | Qwen3-30B-A3B series |

### 1.3 Where the recipes disagree

These are the open questions; each is a candidate thing for a value measure to settle.

| Question | Evidence for | Evidence against |
|---|---|---|
| Train only on resolved rollouts? | Nebius, CoderForge, SWE-smith, SWE-Gym do. CoderForge: failed runs take 18–28% more steps | Nemotron-Terminal, synthetic terminal tasks, Qwen3-8B on Terminal-Bench 2.0: **no filter 12.4% vs complete-only 6.74% vs success-only 5.06%**. SWE-Lego: adding semi-resolved +1.2 points. Open-SWE-Traces: all > resolved-only |
| Cap rollouts per task? | SWE-Gym: cap of 2 "slightly outperforming the full dataset"; SWE-smith: repeatedly-solved tasks "degrade model performance", cap 3 | Nebius and CoderForge use no cap and report the strongest results |
| Does task difficulty predict training value? | SWE-Lego trains easy→hard | SWE-smith: sets built at difficulty 2/4/6/8 scored 12.4 / 10.8 / 13.6 / 12.2% — "no strong correlation". Nemotron: two-stage curriculum no better than mixing |
| Whole trajectory or selected parts? | SWE-Prime: segment threshold lifts 46.8% → 53.2%; SWE-Lego: error masking +2 points | Nebius, CoderForge train on everything |
| More repos or more trajectories? | SWE-smith: at 700 trajectories, performance grows roughly with log(number of repos) | — |

Caveat on SWE-Prime: its retention ratio and segment threshold were chosen by
resolve rate on SWE-bench Verified, the same benchmark it then reports on.

---

## 2. What the data looks like (Nebius set, measured here)

Reproduce with `python scripts/analyze_rollouts.py`.

### 2.1 Tasks and rollouts

| | |
|---|---|
| Trajectories | 67,074 |
| Tasks (issues) | 6,306 across 1,823 repositories |
| Rollouts per task | median 10, mean 10.6, max 34 |
| Resolved trajectories | 32,161 (48%) |
| Tasks never solved | 2,514 (40%) |
| Tasks always solved | 2,051 (33%) |
| Tasks with mixed outcomes | 1,741 (28%) |
| Share of resolved trajectories that come from always-solved tasks | **66%** |

| Exit status | Not resolved | Resolved |
|---|---|---|
| Submitted | 29,719 | 31,020 |
| Hit 100-turn limit | 4,910 | 1,093 |
| Stuck in loop | 232 | 20 |
| Other error | 52 | 28 |

Two things follow. A resolved-only recipe **never sees 40% of the tasks**. And
with no per-task cap, **two thirds of the training set is repeated solutions of
tasks the teacher always solves**.

### 2.2 How selection rules change the training set

| Rule | Trajectories kept | Tasks represented |
|---|---|---|
| All resolved (Nebius, CoderForge) | 32,161 | 3,792 |
| Cap 3 per task (SWE-smith) | 10,660 | 3,792 |
| Cap 2 per task (SWE-Gym) | 7,307 | 3,792 |
| Resolved, mixed-outcome tasks only | 10,801 | 1,741 |
| Complete only (submitted) | 60,739 | 6,251 |
| No filter (Nemotron-Terminal, Open-SWE-Traces) | 67,074 | 6,306 |

Rules are implemented in `dv/selection.py`.

### 2.3 One trajectory as a training sample

Measured on 250 trajectories, rendered with the Qwen chat template and the
dataset's five tool schemas (`execute_bash`, `str_replace_editor`, `think`,
`task_tracker`, `finish`):

| | Median | 90th pct | Max |
|---|---|---|---|
| Total tokens | 51,584 | 78,728 | 111,809 |
| Assistant turns | 60 | 100 | 100 |
| Assistant tokens (carry loss) | 13,572 | 22,402 | 31,347 |
| Tool-output tokens (context only) | 30,264 | 47,668 | 80,911 |
| System prompt + issue | 3,462 | 4,050 | 6,486 |

- **26% of tokens carry loss.** CoderForge's published masks show the same picture (19% on a 20-trajectory sample).
- **97% of trajectories exceed 32k tokens**, 24% exceed 65k, none exceed 131k.
- Resolved runs are shorter than failed ones: 59 vs 72 turns, 51k vs 61k tokens.

Layout of the sequence (full excerpt in `examples/rendered_training_sample_excerpt.txt`):

```
<|im_start|>system                       no loss   agent instructions + 5 tool schemas
<|im_start|>user                         no loss   THE TASK: repo path + <issue_description>
<|im_start|>assistant                    LOSS      reasoning text + <tool_call>{"name": ..., "arguments": ...}
<|im_start|>user <tool_response>         no loss   command output / file contents
<|im_start|>assistant                    LOSS      next action
   ... repeated ~60 times ...
<|im_start|>assistant                    LOSS      finish(summary of the fix)
```

**How the task is included.** Only the issue text (inside the scaffold's prompt
template) and what the agent itself reads from the repository appear in the
sequence. The Docker image, the hidden tests and the reference patch are never in
the training sample; they only produce the observations and the resolved label.

### 2.4 Multiple rollouts of one task: a worked example

Task `ResearchObject__ro-crate-py-95` ("Duplicate preview entry in output
crate"), 10 rollouts (`examples/task_rollouts_ro-crate-py-95.json`):

| Rollout | Resolved | Turns | ~Tokens | Tool errors | Files changed | Lines changed |
|---|---|---|---|---|---|---|
| 33b14 | yes | 61 | 64k | 0 | 3 | 53 |
| d6146 | yes | 64 | 48k | 1 | 2 | 36 |
| ff804 | yes | 75 | 72k | 3 | 2 | 37 |
| c98d7 | yes | 93 | 68k | 3 | 2 | 41 |
| 54821 | no | 66 | 55k | 5 | 2 | 34 |
| 12b9e | no | 67 | 71k | 0 | 2 | 34 |
| 1499a | no | 75 | 72k | 3 | 2 | 34 |
| 481a2 | no | 77 | 60k | 3 | 2 | 34 |
| 23a6d | no | 54 | 59k | 1 | 10 | 906 |
| 2fc45 | no | 78 | 70k | 2 | 14 | 541 |

What each recipe would train on:

| Recipe | Rollouts kept |
|---|---|
| Nebius, CoderForge | all 4 resolved |
| SWE-smith (cap 3) | 3 of the 4 resolved |
| SWE-Gym (cap 2, fewest rounds) | 33b14, d6146 |
| SWE-Prime | probably d6146 (few errors, small patch), if the task's cluster makes the 10% cut; then only its high-scoring segments carry loss |
| SWE-Lego | the 4 resolved, with loss masked on their 7 error-causing turns; plus any of the four 2-file failures that edited the correct file (cannot be checked without the reference patch) |
| Nemotron-Terminal style | all 10 |

Four of the failures are near misses (same 2 files, 34 lines, clean process) and
look almost identical to the successes on every surface metric. Whether they
help or hurt is exactly what a value measure should answer and what the outcome label cannot.

---

## 3. What the first experiment got wrong

| | Published practice | Our first run |
|---|---|---|
| Training unit | Whole trajectory, ~51k tokens | 256-token window around one step |
| Format | Student's chat template + tool schemas | Ad-hoc `[role]` text |
| System prompt and tools | Included | Dropped |
| Student | 8B–235B, already able to call tools | 135M, learning the format from scratch |
| Batches | — | Synthetic corruption |
| Metric | Resolve rate | Loss on 48 samples |

The student row matters most. Batches of mismatched actions measured as
*helpful* because a model that cannot yet produce the action format gains from
anything format-shaped. That says nothing about what helps a model that already has the format.

---

## 4. Does the student model's strength change the answer?

Yes, and the published numbers show it:

- Nebius, same data and recipe: Qwen3-30B gains **+24.6** points on SWE-bench Verified (25.7 → 50.3); Qwen3-235B gains **+15.5** (46.2 → 61.7).
- CoderForge: Qwen3-4B reaches 43.0% and Qwen3-32B 59.4% on the same data.
- SWE-Gym: fine-tuning the 32B student on its own successful rollouts *dropped* SWE-bench Lite from 15.3% to 8.7%; teacher data helped.
- Our 135M run: value was dominated by format learning.

So a data value is always "value to this student, at this stage". Design consequences:

1. **Measure marginal value on a warmed-up student**, not on a raw one: first
   fine-tune on a base set until format learning has saturated, then ask what an extra batch adds.
2. **Run a student ladder** (0.5B → 1.5B → 7B, larger if compute appears) and
   report how well batch rankings agree across rungs. If rankings change with
   student size, small-model scoring cannot be used for large-model decisions.
3. **Never quote a value without naming the student.**

---

## 5. Experiment design (v2)

### 5.1 Reference setup

- **Data:** Nebius set; tasks split by repository into pool / probe / test.
- **Format:** student's own chat template with the five tool schemas, tool-call
  arguments deserialised, loss on assistant tokens only (as in §2.3).
- **Students:** Qwen2.5-Coder 0.5B and 1.5B to start (same template family as the published recipes).
- **Context:** published recipes use 32k–131k; free GPUs cannot. Use a window:
  system prompt + issue + the most recent history up to a budget (4k / 8k / 16k),
  loss on assistant turns inside the window, several windows per trajectory.
  This is a known deviation, so window size is itself a tested variable (E4).
- **Unit of value:** a batch of ~32 trajectories.
- **Outcome metrics, cheapest first:**
  1. held-out assistant-token loss on resolved trajectories from unseen repos;
  2. next-action agreement with held-out resolved trajectories (same tool, same target file);
  3. resolve rate on a SWE-bench Verified subset — only for the final confirmation with a ≥4B student.

### 5.2 Experiments

| | Question | Design | Output |
|---|---|---|---|
| **E0** Calibration | How fast is a step, how big is seed noise? | Timing at each window size; 5 seeds on one fixed training set | Batch size and number of seeds needed so that batch effects exceed 2× seed noise. Nothing else starts until this is known |
| **E1** Warm-up | When does format learning saturate? | Learning curve on random resolved trajectories (250 → 4k) | The warmed-up checkpoint used from here on |
| **E2** Contested rules | Which of the §1.3 disagreements matter? | Paired A/B from the warmed-up student, same seeds and budget: (a) resolved vs near-miss failures vs turn-limit failures; (b) 4 rollouts of one task vs 1 rollout of 4 tasks; (c) always-solved vs mixed-outcome tasks; (d) low vs high tool-error rate; (e) few vs many repos | Measured value per data type. Direct check that we are "doing the right thing" before any estimator is involved |
| **E3** Estimator validation | Which cheap score predicts measured value? | 60 batches built from the E2 axes; 80–100 random-subset fine-tunes × 3 seeds; LDS with confidence intervals | Ranking of estimators: gradient similarity (per window, aggregated), plus the published signals as scores — resolved flag, task solve rate, turns, tool-error rate, patch scope |
| **E4** Stability | Do rankings survive a bigger window and a bigger student? | Repeat a reduced E3 at 4k / 8k / 16k, and on the 1.5B and 7B students | Rank correlation across settings. This decides whether small-scale scoring is usable |
| **E5** Confirmation | Does loss-based value predict solved tasks? | Train a ≥4B student on top-valued vs random vs bottom-valued halves; run SWE-bench Verified subset | Go / no-go on the metric itself. Needs real GPU budget |

### 5.3 What counts as success

- E2 shows at least one data type with an effect clearly above seed noise.
- E3: best estimator's LDS interval excludes zero **after** the easiest contrast is removed (the test the first run failed).
- E4: rank correlation across window sizes and students high enough to act on (target ≥0.7; to be revisited after E0).

If E2 finds nothing above noise at this scale, that is itself the answer: value
differences between realistic data types are too small to measure with small
students, and the project needs GPU budget or a different metric.

### 5.4 Compute

Not runnable on the 4-core CPU used so far: one 8k-token training step on a 0.5B
model would take on the order of a minute. E0–E3 need a GPU session (free Colab or
Kaggle T4 is the target; whether a 1.5B student at 8k tokens fits is an E0
question, not a known fact). E5 is beyond free compute.

### 5.5 Reference code to build on

| Need | Use |
|---|---|
| Trajectory → SFT conversion | SWE-smith `swesmith/train/traj_mgr/` (`collect_trajs.py`, `utils.py`): resolved filter, three output styles |
| Training config | SWE-smith `configs/train/full_ft_qwen_32b.yml` (torchtune); Nebius hyperparameter table |
| Ready-made tokenised samples with loss masks | `togethercomputer/CoderForge-Preview`, subset `trajectories-tokenized_qwencoder` (`input_ids`, `labels`, `reward`; failed runs included) |
| Selection rules | `dv/selection.py` in this repo |
| Rollout statistics | `scripts/analyze_rollouts.py` in this repo |
| Evaluation harness | OpenHands (Nebius publishes its exact config and a reproducibility checklist) |

### 5.6 E1 and E2 as built (November 2026)

Student Qwen2.5-Coder-0.5B, LoRA r=16 on all projections, 16k-token windows,
one window per optimizer step, AdamW lr 1e-4 with 5% warm-up and linear decay.
Calibration that fixed these choices is in `docs/compute.md`.

**Splits** (`scripts/build_e2_manifest.py` → `data/e2/manifest.json`), all by repository:
test = 40 resolved trajectories from 40 repos; probe = 48 from 48 other repos
(reserved for E3); everything else is the pool. Trajectories whose fixed prefix
exceeds 9.2k tokens are excluded (their windows would be mostly prefix).

**E1** (`scripts/e1_warmup.py`): one random window from each of 800 resolved
trajectories (next part of the dataset, pool repos, tasks no E2 arm uses);
learning curve every 100 steps; saves the adapter that every E2 run starts from.

**E2** (`scripts/e2_contested.py`): 11 arms × 3 draws = 33 runs. Each draw is a
fresh, disjoint sample of 32 full trajectories (no trajectory or task repeats
across draws), so the spread across draws includes data sampling, not only
order. Second arms are matched to the first on token length where the contrast
allows.

| Comparison | Arm | Windows per draw | Turns | Tool-error rate |
|---|---|---|---|---|
| a outcome (same tasks for the first two) | resolved | 355 | 64.5 | 0.086 |
| | near miss: submitted a patch that fails the tests, not known to fail the generated tests | 351 | 63.3 | 0.083 |
| | turn-limit failures (unresolved) | 507 | 99.9 | 0.104 |
| b rollouts | 8 tasks × 4 resolved rollouts | 272 | 55.0 | 0.085 |
| | 32 tasks × 1 | 275 | 52.7 | 0.083 |
| c task mix | resolved, always-solved tasks | 296 | 56.7 | 0.082 |
| | resolved, mixed-outcome tasks | 294 | 60.2 | 0.081 |
| d tool errors | resolved, lowest third | 294 | 52.8 | 0.039 |
| | resolved, highest third | 293 | 57.9 | 0.131 |
| e repos | 4 repos × 8 | 310 | 60.1 | 0.079 |
| | 32 repos × 1 | 308 | 54.9 | 0.084 |

Turn-limit failures cannot be length-matched (they all run 100 turns), so they
train on about 45% more windows; the report also gives value per 100 windows.

**Outcome metrics**, every run, on the same 96 test windows and 48 decision
points: loss on all assistant tokens; loss on environment tool-call tokens
(`think` calls excluded, since they carry narration); next-tool and
next-action agreement under greedy decoding (action = editor command and path,
or the program a shell command runs). `scripts/e2_analyze.py` turns the logs
into `results/e2/report.md` with paired differences and 95% intervals over draws.

**Cost**: about 25 GPU-hours of training plus evaluation; both T4s of a Kaggle
session run in parallel (one worker thread per GPU), so about 15 session-hours
in two sessions.

**E1 result** (Kaggle T4, 2.8 h; `results/kaggle/e1-warmup/log.txt`). 799 warm-up
windows at 9.9 s each (including the learning-curve evaluations).

| Test set (40 unseen repos) | Untouched student | Warm student |
|---|---|---|
| Loss, all assistant tokens (96 windows) | 1.165 | 0.673 |
| Loss, action tokens | 0.898 | 0.500 |
| Next tool matches reference (48 points) | 6% | 69% |
| Next action matches (tool + target) | 2% | 40% |
| Parseable tool call generated | 15% | 96% |

Learning curve on 24 test windows (loss): 0.864 at step 100, 0.807 at 200, 0.780
at 300, 0.766 at 400, 0.756 at 500, 0.749 at 600, 0.743 at 700. Most of the format
learning is done by step 300; the curve is still falling about 0.006 per 100
steps at the end, so E2 values are measured on a student that is near, not at,
saturation, and part of every arm's value is continued generic learning. The
paired comparisons between arms remove that common part.

**Measurement note.** E1 and E2 decode next actions with the model's default
generation config, which applies repetition_penalty = 1.05 even under greedy
decoding. That penalises tokens already in the context (file paths, commands,
the `<tool_call>` tag). It is the same for every run and the warm baseline, so
arm comparisons are consistent, but the absolute agreement values are not
pure-greedy. Fixed in `dv/train.py` for later runs (repetition_penalty = 1.0).

Separately, no generated call carried the `<tool_call>` tags (tag rate 0, both
before and after warm-up); calls were parsed from bare JSON. The untouched
student omits the tags even with no penalty, and the tag tokens are inside the
training loss mask, so the cause after warm-up is not yet known. Later runs log
the first characters of a few generations to diagnose it.

**E2 results** (all 33 runs; `results/e2/report.md`, logs in
`results/kaggle/e2-ab/` and `e2-cde/`). Value = drop in test loss from the warm
student (0.673) after one pass over 32 trajectories, mean ± sd over 3 draws;
paired difference with 95% interval (t, n = 3).

| Comparison | Arms (loss value) | Paired difference | Reading |
|---|---|---|---|
| b rollouts | 4×8 tasks +0.0021 ± 0.0015; 1×32 tasks +0.0085 ± 0.0018 | −0.0064 [−0.0086, −0.0042] | Distinct tasks are worth ~4× repeated rollouts of the same task |
| a outcome | resolved +0.0106; near-miss +0.0117; turn-limit +0.0082 (496 windows vs 340) | resolved − near-miss −0.0011 [−0.0031, +0.0009]; resolved − turn-limit +0.0024 [+0.0013, +0.0035] | Near-misses as useful as successes; turn-limit runs worth about half per window |
| c task mix | always-solved +0.0094; mixed-outcome +0.0090 | +0.0003 [−0.0008, +0.0015] | No loss difference; mixed-outcome +4.9 points next-action agreement [+1.9, +7.9], tentative (48 points, penalty 1.05) |
| d tool errors | low +0.0082; high +0.0092 | −0.0010 [−0.0040, +0.0020] | No difference detected |
| e repos | 4 repos +0.0087; 32 repos +0.0092 | −0.0004 [−0.0053, +0.0044] | No difference detected |

Draw-to-draw sd of loss value is 0.0002–0.002 per arm, so differences of about
0.002 are resolvable with 3 draws. Next-tool agreement fell 4–12 points in every
arm while loss improved; next-action agreement stayed within noise of zero.
Loss and agreement therefore disagree at this scale, and the cause (tool-prior
shift, the 1.05 penalty, or 48-point noise) is undiagnosed because only 3
generations per run were saved. Cost: 9.6 h + 9.2 h of session time.

### 5.7 E3 estimator set: difficulty signals next to gradient similarity

Prompted by LearnAlign (RL data selection, arXiv 2506.11480), where a success-rate
"learnability" term did most of the work and gradient alignment added a few
points. E3 scores the same batches with all of these and compares each against
measured value, then asks whether gradient similarity adds anything once
difficulty is known (incremental R² over the difficulty signals).

| Estimator | Source | Cost |
|---|---|---|
| Teacher pass rate of the task (resolved rollouts / rollouts, leave-one-out) | dataset metadata, about 10 rollouts per task | free |
| Learnability p(1−p) on teacher pass rate | same | free |
| Student warm loss on the trajectory | one forward pass | low |
| Gradient cosine to the probe set (LESS style) | one forward and backward pass per window | medium |
| LearnAlign style: unit gradient × learnability, aligned to the probe set; and to the pool mean as in the paper | same gradients | medium |
| Heuristics: resolved, turns, tool-error rate, patch size | metadata | free |

Caveats. The student's own success rate is not available: it needs sandboxed
rollouts, and a 0.5B student solves almost nothing, so student-side p would be
near zero for every task. Teacher pass rate is a task-difficulty proxy, not the
student's learning frontier. Weighting by p(1−p) gives zero weight to resolved
trajectories of always-solved tasks, which are 66% of all resolved trajectories
in this dataset; E2 comparison c (always-solved vs mixed-outcome tasks) tests
directly whether that is right for SFT.

### 5.8 Gradient methods for E3, with sources

All use per-window gradients of the assistant-token loss with respect to the LoRA
parameters at the E1 warm checkpoint, averaged over a trajectory's windows,
projected to d = 8192 with a count sketch (`dv/scorers.py`; LESS uses TRAK's
Rademacher projector instead). The probe gradient is the mean over the probe set.

| Name in E3 | Score | Source |
|---|---|---|
| `grad_dot` | ⟨g_train, ḡ_probe⟩: first-order loss reduction from one SGD step, single checkpoint | TracIn, Pruthi et al., NeurIPS 2020, arXiv 2002.08484 |
| `grad_cos` | cosine(g_train, ḡ_probe); cosine removes the bias of short sequences having larger gradient norms | LESS, Xia et al., ICML 2024, arXiv 2402.04333 |
| `less_adam` | as `grad_cos`, but the train gradient is the Adam update direction m/(√v+ε). E1 does not save optimizer state, so v is re-estimated from squared gradients on warm-up windows (an approximation) | LESS (Adam-preconditioned variant) |
| `batch_grad_cos` | cosine of the batch-mean gradient with ḡ_probe: one step on the whole batch, so within-batch noise cancels | this project; same first-order argument as TracIn |
| `learnalign_probe` / `learnalign_pool` | unit gradient × p(1−p), p = teacher pass rate; aligned to ḡ_probe, or averaged against the pool as in the paper | LearnAlign, Li et al., ACL Findings 2026, arXiv 2506.11480 |
| `action_*` variants | the above with the loss restricted to environment tool-call tokens | this project |

Candidates if first-order methods fall short: DataInf (Kwon et al., ICLR 2024,
arXiv 2310.00902), a closed-form inverse-Hessian approximation for LoRA; LoGra /
LogIX (Choe et al., arXiv 2405.13954) for throughput at larger scale. Not
planned: exact influence functions (Koh & Liang 2017) and full TRAK (Park et al.,
ICML 2023, arXiv 2303.14186), which needs an ensemble of trained models.

### 5.9 E3a: scoring the E2 batches without training (November 2026)

`scripts/e3_score.py` (Kaggle job `datavalue-e3a-score`), analysis
`scripts/e3a_analyze.py` → `results/e3a/report.md`. The 33 E2 batches already
have measured values, so E3a needs no training: it scores them at the warm
checkpoint and asks which estimators reproduce the measured values.

- **Gradients.** One forward pass per window, then two backward passes
  through the retained graph: the mean loss over all assistant tokens and over
  action tokens (`Student.window_grads`, checked equal to separate passes).
  Each is count-sketched to d = 8192 on the GPU, plainly and Adam-preconditioned
  (u = g / (√v + 1e-8), v = mean g² over 64 windows of the E1 warm-up data).
  Train-mode forward, so the backbone's layer checkpointing is active (the
  student has no dropout); memory equals a training step.
- **Windows.** Scoring costs about as much per window as a training step, so
  scoring every window would cost as much as running E2 again. E3a samples up
  to 4 windows per trajectory in a fixed random order and scores them
  rank-major, so K = 1, 2, 4 are each complete when reached; the report shows
  how ranking quality depends on K. Batch-level sums weight each trajectory by
  its total window count (one training step per window).
- **Targets.** The 96 E2 test windows (what value is measured on: an upper
  bound) and up to 4 windows of each of the 48 probe trajectories (held-out
  repositories: what a production user would have). Token-weighted means, as
  the test loss is.
- **Checks.** Spearman ρ over 33 batches; whether each estimator orders the two
  contrasts E2 resolved (32 distinct tasks > 4 rollouts × 8 tasks; resolved >
  turn-limit) correctly in each draw; leave-one-out R² alone and on top of
  training steps + teacher pass rate p + p(1−p).
- **Limits.** 33 batches drawn from 11 deliberately contrasting arms, so most
  of the spread is between arms; it validates estimators on known effects
  rather than on random batches. E3b (new batches with mixed compositions)
  is the real ranking test.

**E3a results** (26 Nov; 4,211 windows, 9.9 h; `results/e3a/report.md`,
`batches_K*.csv`). Spearman ρ over 33 batches; contrast columns give the sign
of (better arm − worse arm) per draw for the two effects E2 resolved.

| Estimator | ρ, 33 batches | b: 32 tasks > 4×8 | a: resolved > turn-limit | ρ, 30 batches without 4×8 |
|---|---|---|---|---|
| distinct tasks (free) | +0.50 (LOO R² 0.63) | +++ | (equal) | — |
| training windows (free) | +0.53 | ++− | −−− | +0.46 |
| p(1−p), teacher pass rate (free) | +0.48 | −++ | +++ | +0.42 |
| LearnAlign (p(1−p) × pool alignment), K=4 | +0.48 to +0.53 | −++ | +++ | +0.31 |
| batch gradient coherence \|Σg\|/Σ\|g\|, K=4 (low = diverse) | −0.55 | −−− (correct sign) | +−− | −0.44 |
| batch first-order drop ⟨Σg, g_test⟩, Adam, K=4 (test = oracle target) | +0.51 | −++ | +−− | +0.39 |
| same, probe target | +0.53 | −+− | +−− | +0.32 |
| mean cosine to probe (LESS), K=4 | +0.16 | −++ | +++ | +0.19 |
| warm loss | ≈0 | −+− | +−+ | +0.10 |

Readings. (1) Free signals (distinct tasks, training steps, p(1−p)) explain
the measured values as well as or better than any gradient estimator; no
gradient estimator adds more than about 0.1 LOO R² on top of steps + p + p(1−p).
(2) LearnAlign's ranking comes from its p(1−p) term, as in its own ablation.
(3) The one gradient signal with something new is batch coherence at K=4: it
flags the redundant 4×8 batches in all three draws, a batch-level property
that per-example scores cannot express; it fails at K=1, where one window per
trajectory is too noisy. (4) First-order sums over training steps over-credit
long trajectories (they rank turn-limit batches above resolved ones); measured
value shows diminishing returns per step. (5) The 30-batch spread (0.008–0.012)
is close to the draw noise (sd 0.0002–0.002), which caps any ρ there.
Consequence for E3b: hold the free signals fixed across batches (same number
of distinct tasks, similar window count and pass-rate mix) so that only
content varies, and score with more windows per trajectory.

### 5.10 E3b: selection test with matched free signals (launched 28 Nov 2026)

Question: if data is selected by an estimator, is the selected batch actually
worth more, once the free signals are held level? `scripts/build_e3b_manifest.py`
→ `data/e3b/manifest.json`; values measured with `scripts/e2_contested.py`
(Kaggle jobs `datavalue-e3b-1`, `-2`); analysis `scripts/e3b_analyze.py`.

- Pool: the 981 E2 trajectories (pool repositories only), with E3a's K = 4
  scores. Window count 6–15, one trajectory per task.
- Matching: per-trajectory scores residualised on log windows, resolved,
  turn limit, p, p(1−p), turns and tool-error rate; every arm (random included)
  fills the same quotas per stratum (window bin × resolved). Result: every arm
  has 307–313 windows and 84.4% resolved.
- Arms, 3 draws each from disjoint task sub-pools, 32 trajectories per batch:
  LESS to probe (top/bottom), LESS to test (oracle), TracIn to probe, warm loss
  (no gradient), batch coherence (greedy diverse / coherent), random matched.
  33 runs, about 19 GPU-hours.
- Contrasts: top − bottom (does it separate good from bad?) and top − random
  (does selecting beat not selecting?), paired by draw.
- Changes since E2: greedy next-action decoding without the repetition penalty
  (the warm baseline is re-measured in each job), and all 48 predicted actions
  are logged, to diagnose the next-tool drop.
- Remaining imbalances, reported as covariates: turn-limit share 4–14% across
  arms (coherent 13.5%, diverse 8.3%), mean p 0.75–0.83.

**Tag omission explained (28 Nov).** With every generation logged, the student
writes `<|im_start|>` where `<tool_call>` belongs. The training data is right
(the tag is the special token 151657, inside the loss mask). The cause is the
model: Qwen2.5-Coder-0.5B ties input and output embeddings, the `<tool_call>`
row is barely trained (norm 0.32 against 0.52 for a typical token) and has
cosine 0.93 with `<|im_start|>`, and LoRA does not train embeddings, so the
student cannot learn to tell them apart. Metrics are unaffected (calls are parsed
from the JSON, and the tag's loss is the same fixed cost in every run). For later
students, PEFT's `trainable_token_indices` can train just these rows.
Removing the repetition penalty changed the warm baseline's agreement only
slightly (next tool 0.688 → 0.667, next action 0.396 → 0.375).

**E3b results** (29 Nov; 33 runs, 8.3 h + 10.1 h; `results/e3b/report.md`).
Loss value of a random matched batch: +0.0089. Paired differences in loss
value, mean and 95% interval over 3 draws:

| Estimator | top − bottom | top − random | bottom − random |
|---|---|---|---|
| LESS, test-set target (oracle) | **+0.0053 [+0.0012, +0.0093]** | +0.0026 [−0.0018, +0.0069] | **−0.0027 [−0.0053, −0.0002]** |
| LESS, probe target (production) | **+0.0012 [+0.0009, +0.0015]** | +0.0015 [−0.0008, +0.0038] | +0.0003 [−0.0018, +0.0024] |
| TracIn, probe target | +0.0009 [−0.0017, +0.0034] | +0.0006 [−0.0028, +0.0039] | −0.0003 [−0.0015, +0.0009] |
| Warm loss (high − low; no gradient) | +0.0018 [−0.0018, +0.0054] | +0.0019 [−0.0045, +0.0083] | +0.0001 [−0.0036, +0.0039] |
| Coherence (diverse − coherent) | −0.0005 [−0.0039, +0.0029] | +0.0007 [−0.0026, +0.0040] | (coherent) +0.0012 |

Readings. (1) Gradient alignment carries real content signal once free
signals are level, but how much depends on the target: aligned to the test
distribution, top and bottom differ by about half a batch's whole value, mostly
because the bottom set is worse than random (useful for filtering out bad
data); aligned to held-out probe repositories, the separation is about a
quarter of that. (2) Warm loss, which needs only a forward pass, has a point
estimate as large as LESS-probe's but a wide interval. (3) Batch coherence adds
nothing among distinct tasks: E3a's coherence signal was the task duplication
that a task count already gives. (4) Three draws resolve differences of about
0.003; the production-relevant contrasts (≈0.001–0.002) need more draws.
(5) Next-tool drop diagnosed: after training the student predicts
`execute_bash` more (25.0 → 29.3 of 48) and `str_replace_editor` less
(21.0 → 14.8; reference 27 / 21), and unparseable calls rise (2.0 → 3.8). It is
a shift in tool preference, not lost knowledge; next-action agreement (tool +
target) does not fall.
