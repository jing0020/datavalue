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
| `r1c_results.md` | R1c (warm-up 2): held-out pass rate 0.33 → 0.50; from there the no-signal control gains 0 (criterion met), but random batches gain only ~+0.01, so R2 needs more power |
| `next_steps.md` | R1 (warm-up + validation of the measurement), speed-up, then R2/R3 |

Code: `dv/codeenv.py` (tasks, sandboxed test runner), `dv/rl.py` (GRPO via TRL,
evaluation), `scripts/rl/` (one script per experiment). Logs: `results/rl/`.

Status (10 Dec 2026): R0, R1, the vLLM test, R1b and R1c (warm-up 2) done. The measurement is now clean (control gains 0) but effects are small. Next: profile a larger pool at warm-2, then R2 with random as the reference and 8+ draws per arm.
