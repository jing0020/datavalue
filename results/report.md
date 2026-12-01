# Results (HuggingFaceTB/SmolLM2-135M-Instruct)

- base test loss **2.900**; after training on a random half of the pool: **1.938 ± 0.033** (sd across 40 subsets)
- seed-to-seed noise on the same subset: sd 0.014
- LDS-hard: garbled batches' effect regressed out; remaining outcome sd 0.014

| scorer | LDS (95% CI) | LDS-hard (95% CI) | datamodel ρ | corrupt AUROC | loss: top half | loss: bottom half |
|---|---|---|---|---|---|---|
| `grad_cos_warm` | 0.91 (0.81, 0.96) | 0.10 (-0.21, 0.40) | 0.87 | 0.76 | — | — |
| `grad_cos_base` | 0.90 (0.79, 0.94) | 0.09 (-0.23, 0.37) | 0.81 | 0.73 | — | — |
| `batch_grad_cos_warm` | 0.89 (0.79, 0.94) | 0.04 (-0.25, 0.35) | 0.75 | 0.92 | 1.870 | 2.036 |
| `batch_grad_cos_base` | 0.89 (0.79, 0.94) | 0.06 (-0.24, 0.34) | 0.67 | 0.91 | — | — |
| `grad_dot_warm` | 0.79 (0.63, 0.89) | 0.08 (-0.23, 0.37) | 0.75 | 0.61 | — | — |
| `ensemble` | 0.79 (0.62, 0.88) | 0.05 (-0.26, 0.34) | 0.54 | 0.72 | 1.867 | 2.031 |
| `neg_loss` | 0.78 (0.56, 0.90) | -0.00 (-0.30, 0.31) | 0.34 | 0.99 | — | — |
| `icl_gain` | 0.77 (0.58, 0.88) | -0.00 (-0.31, 0.31) | 0.54 | 0.64 | — | — |
| `grad_dot_base` | 0.67 (0.45, 0.82) | 0.08 (-0.23, 0.37) | 0.72 | 0.62 | — | — |
| `random` | 0.12 (-0.23, 0.43) | 0.30 (-0.02, 0.57) | 0.32 | 0.59 | — | — |
| `repr_sim` | 0.10 (-0.24, 0.44) | -0.01 (-0.31, 0.29) | -0.07 | 0.45 | — | — |
| `neg_target_len` | -0.20 (-0.52, 0.14) | 0.01 (-0.31, 0.34) | -0.09 | 0.43 | — | — |
| `meta_resolved` | -0.28 (-0.52, -0.01) | 0.34 (0.09, 0.56) | 0.08 | 0.25 | 2.019 | 1.899 |

Ground-truth batch value by type (datamodel coefficient = test-loss reduction from including one batch):

| type | mean value |
|---|---|
| resolved | +0.0060 |
| unresolved | +0.0003 |
| failed | +0.0044 |
| mismatch | +0.0049 |
| garbled | -0.0216 |

Scorer cost (seconds, whole pool): loss 121.4, repr 83.1, grad_base 252.5, icl 629.5, warmup_train 37.4, grad_warm 256.4
Ground-truth cost: 107s per training run.
