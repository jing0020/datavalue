Truth: warm-2 0.5B pass rate over 8 rollouts on 3000 pool tasks (mixed 35%; mean p(1-p) 0.059). Learned signals: held-out tasks, 5 repeats.

| signal | cost per task | labelled tasks | Spearman, predicted p vs true p | Spearman vs p(1-p) | AUC mixed | p(1-p) of top 10% | p(1-p) of top 128 | p(1-p) of all |
|---|---|---|---|---|---|---|---|---|
| target rollouts, k=1 | 1 generations + tests | – | +0.82 | +nan | nan | 0.069 | 0.063 | 0.058 |
| target rollouts, k=2 | 2 generations + tests | – | +0.88 | +0.39 | 0.64 | 0.146 | 0.145 | 0.057 |
| target rollouts, k=4 | 4 generations + tests | – | +0.90 | +0.50 | 0.75 | 0.147 | 0.159 | 0.051 |
| task features | none | 100 | +0.29 | +0.02 | 0.52 | 0.061 | 0.062 | 0.060 |
| task features | none | 300 | +0.38 | +0.06 | 0.54 | 0.061 | 0.058 | 0.059 |
| task features | none | 1000 | +0.44 | +0.09 | 0.56 | 0.067 | 0.069 | 0.058 |
| embedding kNN (MiniLM, 22M params) | small encoder | 100 | +0.22 | +0.02 | 0.52 | 0.064 | 0.065 | 0.060 |
| embedding kNN (MiniLM, 22M params) | small encoder | 300 | +0.28 | +0.04 | 0.53 | 0.065 | 0.065 | 0.060 |
| embedding kNN (MiniLM, 22M params) | small encoder | 1000 | +0.39 | +0.05 | 0.53 | 0.065 | 0.067 | 0.059 |
| embedding + task features | small encoder | 100 | +0.27 | +0.03 | 0.52 | 0.064 | 0.065 | 0.059 |
| embedding + task features | small encoder | 300 | +0.40 | +0.08 | 0.55 | 0.070 | 0.074 | 0.060 |
| embedding + task features | small encoder | 1000 | +0.49 | +0.11 | 0.57 | 0.071 | 0.070 | 0.060 |
| proxy untrained 0.5B (older checkpoint of the target), raw p(1-p) | 8 proxy generations + tests | – | +0.71 | -0.03 | 0.49 | 0.051 | 0.038 | 0.059 |
| proxy untrained 0.5B (older checkpoint of the target), calibrated | 8 proxy generations + tests | 100 | +0.71 | +0.17 | 0.60 | 0.084 | 0.088 | 0.059 |
| proxy untrained 0.5B (older checkpoint of the target), calibrated | 8 proxy generations + tests | 300 | +0.70 | +0.21 | 0.62 | 0.086 | 0.089 | 0.060 |
| proxy untrained 1.5B (larger model), raw p(1-p) | 8 proxy generations + tests | – | +0.69 | +0.28 | 0.66 | 0.090 | 0.089 | 0.059 |
| proxy untrained 1.5B (larger model), calibrated | 8 proxy generations + tests | 100 | +0.69 | +0.20 | 0.61 | 0.079 | 0.076 | 0.060 |
| proxy untrained 1.5B (larger model), calibrated | 8 proxy generations + tests | 300 | +0.69 | +0.25 | 0.64 | 0.095 | 0.095 | 0.060 |
| target likelihood: lp_mean (unsupervised, middle = learnable) | 1 forward pass | – | +nan | +0.03 | 0.52 | 0.060 | 0.062 | 0.059 |
| target likelihood: lp_sum (unsupervised, middle = learnable) | 1 forward pass | – | +nan | +0.07 | 0.55 | 0.070 | 0.070 | 0.059 |
| target likelihood: lp_min (unsupervised, middle = learnable) | 1 forward pass | – | +nan | +0.03 | 0.52 | 0.061 | 0.056 | 0.059 |
| target likelihood: lp_p10 (unsupervised, middle = learnable) | 1 forward pass | – | +nan | +0.02 | 0.51 | 0.065 | 0.065 | 0.059 |
| target likelihood: lp_low_share (unsupervised, middle = learnable) | 1 forward pass | – | +nan | +0.01 | 0.51 | 0.062 | 0.056 | 0.059 |
| target likelihood: lp_first16 (unsupervised, middle = learnable) | 1 forward pass | – | +nan | +0.04 | 0.52 | 0.067 | 0.068 | 0.059 |
| target likelihood + entropy features | 1 forward pass | 100 | +0.36 | +0.06 | 0.54 | 0.070 | 0.070 | 0.060 |
| target likelihood + entropy features | 1 forward pass | 300 | +0.45 | +0.10 | 0.57 | 0.069 | 0.069 | 0.059 |
| target likelihood + entropy features | 1 forward pass | 1000 | +0.50 | +0.13 | 0.58 | 0.072 | 0.073 | 0.060 |
| target likelihood + entropy + task features | 1 forward pass | 100 | +0.42 | +0.10 | 0.56 | 0.068 | 0.068 | 0.060 |
| target likelihood + entropy + task features | 1 forward pass | 300 | +0.48 | +0.15 | 0.59 | 0.076 | 0.077 | 0.059 |
| target likelihood + entropy + task features | 1 forward pass | 1000 | +0.54 | +0.17 | 0.61 | 0.075 | 0.074 | 0.060 |
| base05 likelihood + entropy features (cheaper model, no rollouts) | 1 forward pass of the cheap model | 100 | +0.38 | +0.05 | 0.53 | 0.065 | 0.064 | 0.060 |
| base05 likelihood + entropy features (cheaper model, no rollouts) | 1 forward pass of the cheap model | 300 | +0.44 | +0.10 | 0.56 | 0.069 | 0.074 | 0.059 |
| base05 likelihood + entropy features (cheaper model, no rollouts) | 1 forward pass of the cheap model | 1000 | +0.49 | +0.12 | 0.58 | 0.067 | 0.066 | 0.060 |
| base15 likelihood + entropy features (cheaper model, no rollouts) | 1 forward pass of the cheap model | 100 | +0.36 | +0.06 | 0.54 | 0.069 | 0.072 | 0.059 |
| base15 likelihood + entropy features (cheaper model, no rollouts) | 1 forward pass of the cheap model | 300 | +0.41 | +0.08 | 0.55 | 0.066 | 0.065 | 0.060 |
| base15 likelihood + entropy features (cheaper model, no rollouts) | 1 forward pass of the cheap model | 1000 | +0.45 | +0.11 | 0.57 | 0.065 | 0.065 | 0.059 |
| target hidden-state probe (last prompt token) | 1 forward pass | 100 | +0.45 | +0.11 | 0.57 | 0.070 | 0.070 | 0.059 |
| target hidden-state probe (last prompt token) | 1 forward pass | 300 | +0.51 | +0.15 | 0.60 | 0.076 | 0.076 | 0.059 |
| target hidden-state probe (last prompt token) | 1 forward pass | 1000 | +0.54 | +0.15 | 0.59 | 0.075 | 0.077 | 0.060 |
| target hidden-state probe (prompt mean) | 1 forward pass | 100 | +0.40 | +0.08 | 0.55 | 0.067 | 0.066 | 0.059 |
| target hidden-state probe (prompt mean) | 1 forward pass | 300 | +0.48 | +0.11 | 0.57 | 0.066 | 0.065 | 0.059 |
| target hidden-state probe (prompt mean) | 1 forward pass | 1000 | +0.54 | +0.16 | 0.60 | 0.082 | 0.080 | 0.061 |

## Cheaper model: target = untrained 1.5B, proxy = untrained 0.5B (3000 tasks; target mixed 68%, mean p(1-p) 0.123)

| signal | cost per task | labelled tasks | Spearman, predicted p vs true p | Spearman vs p(1-p) | AUC mixed | p(1-p) of top 10% | p(1-p) of top 128 | p(1-p) of all |
|---|---|---|---|---|---|---|---|---|
| target (1.5B) rollouts, k=2 | 2 target generations | – | +0.70 | +0.22 | 0.60 | 0.152 | 0.154 | 0.117 |
| target (1.5B) rollouts, k=4 | 4 target generations | – | +0.76 | +0.34 | 0.67 | 0.158 | 0.153 | 0.105 |
| proxy 0.5B rollouts (k=8), raw p(1-p) | 8 proxy generations | – | +0.72 | +0.05 | 0.55 | 0.117 | 0.116 | 0.123 |
| proxy 0.5B rollouts, calibrated to the target | 8 proxy generations | 100 | +0.71 | +0.24 | 0.62 | 0.158 | 0.161 | 0.123 |
| proxy 0.5B rollouts, calibrated to the target | 8 proxy generations | 300 | +0.72 | +0.27 | 0.64 | 0.159 | 0.158 | 0.123 |
| proxy 0.5B forward-pass features | 1 proxy forward pass | 100 | +0.39 | +0.07 | 0.54 | 0.133 | 0.136 | 0.124 |
| proxy 0.5B forward-pass features | 1 proxy forward pass | 300 | +0.44 | +0.09 | 0.56 | 0.131 | 0.130 | 0.123 |
| proxy 0.5B forward-pass features | 1 proxy forward pass | 1000 | +0.49 | +0.13 | 0.59 | 0.138 | 0.138 | 0.123 |
| target 1.5B forward-pass features | 1 target forward pass | 100 | +0.37 | +0.07 | 0.54 | 0.129 | 0.134 | 0.123 |
| target 1.5B forward-pass features | 1 target forward pass | 300 | +0.43 | +0.11 | 0.57 | 0.134 | 0.135 | 0.123 |
| target 1.5B forward-pass features | 1 target forward pass | 1000 | +0.49 | +0.14 | 0.58 | 0.135 | 0.138 | 0.124 |
