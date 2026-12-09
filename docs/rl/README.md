# RL stage: valuing RL training tasks

Question: is pass-rate learnability p(1−p) enough to value tasks for RL, or
does something else (diversity, relevance via gradient alignment, verifier
quality) predict which tasks make the model learn more?

| File | Contents |
|---|---|
| `plan.md` | Question, hypotheses, environment (KodCode, unit-test rewards), value definition (held-out pass rate), experiments R0–R3, estimators, implementation |
| `r0_results.md` | R0 calibration: 0.5B vs 1.5B profiles, effect sizes, noise, cost; finding that early RL gains are mostly generic format learning |
| `r1_results.md` | R1: warm-up removes the generic effect (control gains ~0), but a 32-task batch then gains too little to measure; bigger batches, lower-noise evaluation and vLLM needed |
| `r1b_results.md` | R1b: 128-task batches gain 1.5–4.5 points (measurable); all-mixed batches no better than random (+0.003); mostly no-signal control gains half as much; a generic component remains |
| `next_steps.md` | R1 (warm-up + validation of the measurement), speed-up, then R2/R3 |

Code: `dv/codeenv.py` (tasks, sandboxed test runner), `dv/rl.py` (GRPO via TRL,
evaluation), `scripts/rl/` (one script per experiment). Logs: `results/rl/`.

Status (9 Dec 2026): R0, R1, the vLLM test and R1b done. Next: finish the warm-up so the generic gain is gone, then R2 with random as the reference arm and about 6 draws per arm.
