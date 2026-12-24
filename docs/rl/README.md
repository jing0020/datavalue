# RL stage: valuing RL training tasks

Question: is pass-rate learnability p(1−p) enough to value tasks for RL, or
does something else (diversity, relevance via gradient alignment, verifier
quality) predict which tasks make the model learn more?

Start with the consolidated write-up, `../rl_results.md`.

| File | Contents |
|---|---|
| `plan.md` | Question, hypotheses, environment (KodCode, unit-test rewards), value definition (held-out pass rate), experiments R0–R3, estimators, implementation |
| `r0_results.md` | R0 calibration: 0.5B vs 1.5B profiles, effect sizes, noise, cost; finding that early RL gains are mostly generic format learning |
| `r1_results.md` | R1: warm-up removes the generic effect (control gains ~0), but a 32-task batch then gains too little to measure; bigger batches, lower-noise evaluation and vLLM needed |
| `r1b_results.md` | R1b: 128-task batches gain 1.5–4.5 points (measurable); all-mixed batches no better than random (+0.003); mostly no-signal control gains half as much; a generic component remains |
| `r1c_results.md` | R1c (warm-up 2): held-out pass rate 0.33 → 0.50; from there the no-signal control gains 0 (criterion met), but random batches gain only ~+0.01, so R2 needs more power |
| `q2_prediction.md` | Phase 1 (Q2): how well cheap signals (few rollouts, cheaper-model rollouts, likelihood, hidden-state probes, task features) pick learnable tasks |
| `r2_r4_results.md` | R2 (Q1: which pass-rate band trains best) and R4 (Q2: training on batches picked by cheap signals) |
| `r3_results.md` | R3 (Q1: with learnability matched, do gradient alignment, test count or diversity matter?) |
| `diagnostics.md` | Offline checks: the R3 alignment score was unreliable; easy tasks give larger gradients; how a cheaper model's pass-rate bands map onto a bigger target's |
| `r6_results.md` | Phase 6: gradient alignment re-tested properly (unreliable even against the evaluation set); gradient size has no value of its own; long-answer tasks beat short ones at matched learnability |
| `next_steps.md` | Option A plan and status; Phase 6 (gradient methods re-tested) and Phase 7 (7B scale-up) plans; earlier R1 steps |

Code: `dv/codeenv.py` (tasks, sandboxed test runner), `dv/rl.py` (GRPO via TRL,
evaluation), `scripts/rl/` (one script per experiment). Logs: `results/rl/`.

Status (24 Dec 2026): option A phases 0–6 done and written up in `../rl_results.md`. Learnability is the main driver of RL task value (76% of the variance across arms); about 1 target rollout per task is enough to select for it, while signals without target rollouts are not. Gradient alignment cannot rank tasks reliably even against the evaluation set, and gradient size adds nothing once answer length is held level; at matched learnability, long-answer tasks trained better than short ones (exploratory). Next: Phase 7 (7B target), which needs A100s.
