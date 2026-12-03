# RL stage: valuing RL training tasks

Question: is pass-rate learnability p(1−p) enough to value tasks for RL, or
does something else (diversity, relevance via gradient alignment, verifier
quality) predict which tasks make the model learn more?

| File | Contents |
|---|---|
| `plan.md` | Question, hypotheses, environment (KodCode, unit-test rewards), value definition (held-out pass rate), experiments R0–R3, estimators, implementation |
| `r0_results.md` | R0 calibration: 0.5B vs 1.5B profiles, effect sizes, noise, cost; finding that early RL gains are mostly generic format learning |
| `r1_results.md` | R1: warm-up removes the generic effect (control gains ~0), but a 32-task batch then gains too little to measure; bigger batches, lower-noise evaluation and vLLM needed |
| `next_steps.md` | R1 (warm-up + validation of the measurement), speed-up, then R2/R3 |

Code: `dv/codeenv.py` (tasks, sandboxed test runner), `dv/rl.py` (GRPO via TRL,
evaluation), `scripts/rl/` (one script per experiment). Logs: `results/rl/`.

Status (3 Dec 2026): R0, R1 and the vLLM test done. vLLM agrees with the Hugging Face evaluator, makes 16-sample evaluation as cheap as 4-sample was, and makes GRPO steps 2.6× faster. Next (week of 5 Dec): R1b (validation with 128-task batches), then R2/R3.
