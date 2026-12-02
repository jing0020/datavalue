# RL stage: valuing RL training tasks

Question: is pass-rate learnability p(1−p) enough to value tasks for RL, or
does something else (diversity, relevance via gradient alignment, verifier
quality) predict which tasks make the model learn more?

| File | Contents |
|---|---|
| `plan.md` | Question, hypotheses, environment (KodCode, unit-test rewards), value definition (held-out pass rate), experiments R0–R3, estimators, implementation |
| `r0_results.md` | R0 calibration: 0.5B vs 1.5B profiles, effect sizes, noise, cost; finding that early RL gains are mostly generic format learning |
| `next_steps.md` | R1 (warm-up + validation of the measurement), speed-up, then R2/R3 |

Code: `dv/codeenv.py` (tasks, sandboxed test runner), `dv/rl.py` (GRPO via TRL,
evaluation), `scripts/rl/` (one script per experiment). Logs: `results/rl/`.

Status (2 Dec 2026): R0 done; R1 (warm-up + validation) running on Kaggle.
