# Project plan

## Goal

A cheap, validated number per **batch of coding-agent training data** that
predicts how much training on that batch improves a coding-agent model, usable to
(a) filter data, (b) steer data generation, (c) prioritise human review.

## Definitions

- **Unit**: a batch = a group of trajectories (e.g. one generator config, one
  repo, one vendor delivery, one day of synthesis). Per-task values are computed
  internally but only batch aggregates are trusted.
- **Target set**: held-out, high-quality trajectories from repos/tasks the pool
  never sees. Split into a *probe* half (scorers may look at it) and a *test*
  half (only ground truth looks at it).
- **Value of a batch**: reduction in test-set action loss caused by adding the
  batch to training. At full scale: change in SWE-bench / Terminal-Bench resolve rate.
- **Estimator**: anything that predicts value without training on the batch.

## Constraints → design decisions

| Constraint | Decision |
|---|---|
| Per-task value infeasible | Batch-level scores; evaluation by LDS over batch subsets |
| No training per measurement | Estimators are forward/backward passes on a fixed model; at most one short warm-up fine-tune, reused for all future batches |
| Open baselines (Muse Spark Open, gpt-oss) | These are *targets*. Scoring runs on a small open proxy (SmolLM2 → Qwen2.5-Coder 0.5–7B); proxy→target transfer is an explicit experiment |
| Open SWE data | Nebius SWE-rebench OpenHands trajectories now; SWE-smith and terminal corpora next |
| Mac or free compute | Everything in Phase 1–2 runs on CPU/MPS; Phase 3 fits free Colab/Kaggle T4 sessions |

## Phases

### Phase 0 — Survey (done)
`docs/literature_review.md`.

### Phase 1 — Harness + estimators at toy scale (done in this repo)
- Data pipeline: trajectories → (context → action) step samples → batches of
  known and varied quality (resolved, unresolved, failed/looping, and two
  synthetic corruptions as known-bad controls).
- Estimators: gradient cosine/dot (base and after warm-up), batch-mean gradient
  cosine, representation similarity, in-context gain, loss, metadata heuristics,
  rank ensemble.
- Ground truth: 40 LoRA fine-tunes on random half-subsets + seed repeats + top/bottom selection runs.
- Metrics: LDS with bootstrap CI, datamodel correlation, corruption AUROC, selection utility.
- Exit criterion: at least one training-free estimator has LDS clearly above the
  heuristics and separates known-bad batches. Results: `results/report.md`.

### Phase 2 — Make it trustworthy (next; free GPU)
**Superseded in detail by the experiment design in `docs/sft_reference.md` §5**
(reference format, warmed-up student, contested-rule A/B tests, student ladder).
The list below is the original outline.
1. **Proxy transfer**: score with model A (SmolLM2-135M, Qwen2.5-Coder-0.5B),
   measure ground truth on model B (Qwen2.5-Coder-1.5B/7B LoRA). This is the
   experiment that decides whether laptop scoring is legitimate.
2. **Realistic batches**: drop synthetic corruptions; batch by repo, by task
   source (SWE-rebench vs SWE-smith vs terminal corpora), by generator model, by
   trajectory length. The hard question is ranking *plausible* data.
3. **Scale and noise**: 100+ batches, 100+ subsets, 3 seeds; full-length
   contexts (4–16k tokens) instead of 256-token windows.
4. **Estimator upgrades**, in order of expected payoff: Adam-preconditioned
   gradients (LESS), multiple checkpoints (TracIn-CP), redundancy-aware group
   value (penalise batches whose gradient the pool already covers), LogIX for
   throughput, AirRep's pretrained encoder as a representation scorer.
5. **Target-set sensitivity**: how many probe trajectories are needed, and does
   a SWE target set value terminal data sensibly (and vice versa)?

### Phase 2b — RL track (added after literature review v2)
Tasks are used for RL as well as SFT, and value means something different there:
it attaches to the task + verifier and depends on the current policy.
- Task-level estimators: pass-rate learnability from k rollouts, policy-gradient
  alignment with a trusted validation set (GradAlign / CROPI style), verifier
  checks (oracle passes, no-op fails, known-wrong patch fails; EQS style).
- Ground truth: short RL runs (GRPO) on random task subsets, same LDS protocol.
- Needs executable environments (SWE-rebench V2, R2E-Gym, LiteCoder RL set) and
  a GPU; not feasible on CPU. Start with short-horizon code problems, then
  terminal tasks.
- Cross-stage question: does a task's SFT value predict its RL value? Expected
  answer is no for hard tasks; worth measuring.

### Phase 3 — Tie to the real metric (free GPU / small budget)
- Fine-tune Qwen2.5-Coder-7B (or gpt-oss-20b, 4-bit QLoRA) on top-valued vs
  random vs bottom-valued halves at 1–2k trajectories; evaluate on a
  SWE-bench Verified subset and Terminal-Bench with an open scaffold.
- Report whether loss-based value predicts resolve-rate ordering. If it does
  not, the target metric needs to change (e.g. step-level success probes)
  before anything ships.

### Phase 4 — Production shape
- `dv score --pool new_batch.jsonl --target target.jsonl` → batch value,
  bootstrap interval, per-trajectory breakdown, nearest already-owned batches.
- Gradient/representation datastore so new batches are scored incrementally.
- Scheduled re-validation: a small LDS run whenever the base model, scaffold or
  target set changes; scores are not trusted across such changes without it.
- Review queue: lowest-valued and highest-disagreement (scorers disagree) batches go to humans first.

## Risks

- **Loss is not resolve rate.** Mitigated only by Phase 3.
- **Small-proxy transfer may fail** for agentic data; then scoring needs a ≥7B model and a GPU.
- **First-order estimators ignore redundancy**: ten copies of a good batch all
  score high. Needs the group-aware correction in Phase 2.
- **Target-set leakage/bias**: value is only as good as the target set; a
  narrow target penalises useful diversity.
- **Synthetic corruptions flatter every method.** Phase 1 numbers are an upper
  bound on real-world separation.
