# Offline diagnostics

## 1. R3 gradient-alignment score

| quantity | value |
|---|---|
| probe tasks / with a gradient (mixed) | 300 / 90 |
| candidate tasks | 950 |
| alignment score (cosine to mean probe gradient): mean, sd | +0.003, 0.045 |
| split-half agreement of the score (Spearman, 20 random halves) | 0.31 |
| mean abs. cosine between two task gradients | 0.025 |
| same for random vectors of this dimension (8192) | 0.009 |
| share of variance on the largest direction / top 10 | 0.022 / 0.093 |
| Spearman of score with completion tokens / gradient size | -0.10 / +0.08 |

## 2. Gradient size by the target's pass rate (8 rollouts)

| p | tasks | median gradient size | median completion tokens (8 rollouts) |
|---|---|---|---|
| 1/8 | 213 | 1.08 | 659 |
| 2/8 | 132 | 1.15 | 690 |
| 3/8 | 119 | 1.32 | 682 |
| 4/8 | 110 | 1.22 | 709 |
| 5/8 | 117 | 1.49 | 601 |
| 6/8 | 121 | 1.30 | 617 |
| 7/8 | 228 | 1.22 | 578 |

## 3. Cheaper model (untrained 0.5B) screening for a bigger target (untrained 1.5B)

3000 pool tasks, 8 rollouts each. Rows: band by the 0.5B's pass rate. Columns: share of the row in each band of the 1.5B's pass rate. Spearman of the two pass rates: 0.72.

| 0.5B band | share of pool | 1.5B never | 1.5B hard | 1.5B middle | 1.5B easy | 1.5B always | 1.5B mean p(1-p) |
|---|---|---|---|---|---|---|---|
| never | 43% | 34% | 31% | 27% | 8% | 1% | 0.120 |
| hard | 22% | 7% | 19% | 39% | 26% | 10% | 0.159 |
| middle | 22% | 0% | 5% | 23% | 44% | 27% | 0.128 |
| easy | 10% | 0% | 1% | 10% | 40% | 49% | 0.076 |
| always | 3% | 0% | 1% | 1% | 29% | 69% | 0.039 |
| all | 100% |  |  |  |  |  | 0.123 |
