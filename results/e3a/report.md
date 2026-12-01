# E3a: estimators against the measured value of the 33 E2 batches

Target windows: {'test': 96, 'probe': 191}.

## K = 1 sampled windows per trajectory (33 batches)

Spearman ρ with measured value; contrast agreement per draw on the two contrasts E2 resolved (b: 1x32 > 4x8; a: resolved > turn-limit); leave-one-out R² alone, and on top of windows + p + p(1−p) (those alone: +0.21).

| estimator | ρ (loss value) | ρ (action value) | contrasts | LOO R² alone | LOO R² with free |
|---|---|---|---|---|---|
| tokens | +0.54 | +0.39 | 1/6 | -0.10 | +0.23 |
| windows | +0.53 | +0.39 | 2/6 | -0.10 | +nan |
| ua.learnalign | +0.53 | +0.47 | 6/6 | +0.19 | +0.18 |
| ga.learnalign | +0.52 | +0.44 | 6/6 | +0.18 | +0.18 |
| tasks | +0.50 | +0.49 | 3/6 | +0.63 | +0.76 |
| ga.learnalign_test | +0.49 | +0.40 | 6/6 | +0.18 | +0.18 |
| u.learnalign | +0.49 | +0.43 | 6/6 | +0.18 | +0.18 |
| p(1-p) | +0.48 | +0.41 | 5/6 | +0.19 | +nan |
| g.learnalign | +0.48 | +0.42 | 6/6 | +0.15 | +0.22 |
| g.learnalign_test | +0.47 | +0.40 | 6/6 | +0.20 | +0.18 |
| ua.learnalign_test | +0.46 | +0.38 | 6/6 | +0.18 | +0.18 |
| ua.learnalign_probe | +0.45 | +0.37 | 6/6 | +0.16 | +0.19 |
| ga.learnalign_probe | +0.45 | +0.37 | 6/6 | +0.17 | +0.19 |
| ua.unit_dot_test | +0.45 | +0.33 | 2/6 | -0.03 | +0.16 |
| u.learnalign_test | +0.44 | +0.37 | 6/6 | +0.18 | +0.17 |
| g.learnalign_probe | +0.42 | +0.38 | 5/6 | +0.13 | +0.21 |
| ua.mean_cos_test | +0.42 | +0.27 | 4/6 | -0.01 | +0.15 |
| turns | +0.40 | +0.30 | 0/6 | -0.09 | +0.25 |
| p | -0.39 | -0.29 | 3/6 | -0.01 | +nan |
| u.learnalign_probe | +0.38 | +0.31 | 6/6 | +0.12 | +0.22 |
| repos | +0.36 | +0.41 | 6/6 | +0.10 | +0.39 |
| ua.unit_dot_probe | +0.36 | +0.25 | 1/6 | -0.09 | +0.13 |
| g.unit_dot_test | +0.35 | +0.35 | 1/6 | -0.04 | +0.18 |
| warm_loss_steps | +0.35 | +0.32 | 2/6 | -0.11 | +0.13 |
| ua.batch_dot_test | +0.35 | +0.26 | 4/6 | -0.01 | +0.19 |
| ga.unit_dot_probe | +0.34 | +0.21 | 1/6 | -0.08 | +0.16 |
| ga.unit_dot_test | +0.34 | +0.19 | 1/6 | -0.07 | +0.16 |
| ua.mean_dot_test | +0.32 | +0.23 | 4/6 | -0.04 | +0.19 |
| u.unit_dot_probe | +0.32 | +0.33 | 4/6 | -0.02 | +0.20 |
| ga.mean_cos_test | +0.31 | +0.16 | 4/6 | -0.07 | +0.16 |
| u.unit_dot_test | +0.31 | +0.30 | 2/6 | -0.10 | +0.17 |
| ga.mean_cos_probe | +0.30 | +0.17 | 2/6 | -0.07 | +0.16 |
| ua.mean_cos_probe | +0.28 | +0.19 | 3/6 | -0.06 | +0.13 |
| ua.batch_dot_probe | +0.26 | +0.21 | 2/6 | -0.05 | +0.16 |
| g.batch_dot_test | +0.26 | +0.29 | 3/6 | -0.04 | +0.16 |
| u.batch_dot_test | +0.25 | +0.26 | 2/6 | -0.09 | +0.15 |
| g.unit_dot_probe | +0.24 | +0.29 | 3/6 | -0.05 | +0.21 |
| ga.mean_dot_probe | +0.24 | +0.15 | 3/6 | -0.07 | +0.18 |
| ga.batch_dot_probe | +0.23 | +0.14 | 1/6 | -0.04 | +0.18 |
| u.batch_dot_probe | +0.22 | +0.27 | 3/6 | -0.07 | +0.18 |
| g.batch_dot_probe | +0.22 | +0.24 | 4/6 | -0.04 | +0.19 |
| ga.batch_dot_test | +0.22 | +0.09 | 3/6 | -0.04 | +0.18 |
| g.mean_cos_test | +0.21 | +0.29 | 3/6 | -0.03 | +0.21 |
| u.mean_dot_probe | +0.20 | +0.24 | 4/6 | -0.11 | +0.17 |
| ga.mean_dot_test | +0.20 | +0.07 | 3/6 | -0.08 | +0.18 |
| g.mean_dot_test | +0.19 | +0.28 | 4/6 | -0.04 | +0.20 |
| resolved | -0.19 | -0.21 | 3/6 | -0.04 | +0.14 |
| u.mean_dot_test | +0.18 | +0.22 | 3/6 | -0.06 | +0.17 |
| u.mean_cos_test | +0.17 | +0.19 | 2/6 | -0.04 | +0.16 |
| ua.mean_dot_probe | +0.17 | +0.15 | 2/6 | -0.10 | +0.15 |
| g.mean_dot_probe | +0.16 | +0.20 | 5/6 | -0.08 | +0.20 |
| ua.batch_cos_test | +0.16 | +0.18 | 2/6 | -0.12 | +0.14 |
| u.mean_cos_probe | +0.15 | +0.20 | 5/6 | -0.08 | +0.22 |
| ga.batch_cos_probe | +0.15 | +0.16 | 2/6 | -0.12 | +0.15 |
| u.batch_cos_test | +0.14 | +0.21 | 1/6 | -0.12 | +0.15 |
| ga.batch_cos_test | +0.13 | +0.11 | 2/6 | -0.13 | +0.16 |
| g.batch_cos_test | +0.13 | +0.19 | 1/6 | -0.06 | +0.18 |
| ua.coherence | +0.12 | +0.01 | 4/6 | -0.08 | +0.20 |
| tool_err_rate | +0.11 | +0.04 | 1/6 | -0.09 | +0.20 |
| ua.batch_cos_probe | +0.11 | +0.11 | 2/6 | -0.14 | +0.14 |
| warm_loss | -0.11 | -0.02 | 4/6 | -0.14 | +0.15 |
| u.coherence | +0.07 | +0.05 | 5/6 | -0.10 | +0.21 |
| g.coherence | +0.06 | +0.06 | 5/6 | -0.10 | +0.19 |
| g.mean_cos_probe | +0.04 | +0.15 | 4/6 | -0.10 | +0.20 |
| u.batch_cos_probe | +0.03 | +0.11 | 2/6 | -0.08 | +0.18 |
| ga.coherence | +0.02 | -0.14 | 4/6 | -0.11 | +0.17 |
| warm_action_loss | -0.02 | +0.03 | 5/6 | -0.11 | +0.19 |
| g.batch_cos_probe | +0.02 | +0.12 | 3/6 | -0.07 | +0.19 |

## K = 2 sampled windows per trajectory (33 batches)

Spearman ρ with measured value; contrast agreement per draw on the two contrasts E2 resolved (b: 1x32 > 4x8; a: resolved > turn-limit); leave-one-out R² alone, and on top of windows + p + p(1−p) (those alone: +0.21).

| estimator | ρ (loss value) | ρ (action value) | contrasts | LOO R² alone | LOO R² with free |
|---|---|---|---|---|---|
| tokens | +0.54 | +0.39 | 1/6 | -0.10 | +0.23 |
| windows | +0.53 | +0.39 | 2/6 | -0.10 | +nan |
| ga.learnalign_test | +0.52 | +0.42 | 6/6 | +0.21 | +0.21 |
| ga.learnalign_probe | +0.51 | +0.42 | 6/6 | +0.20 | +0.19 |
| tasks | +0.50 | +0.49 | 3/6 | +0.63 | +0.76 |
| ga.learnalign | +0.50 | +0.40 | 6/6 | +0.20 | +0.20 |
| g.learnalign_test | +0.49 | +0.41 | 6/6 | +0.20 | +0.16 |
| ua.learnalign_test | +0.49 | +0.38 | 6/6 | +0.19 | +0.20 |
| g.learnalign_probe | +0.49 | +0.41 | 6/6 | +0.19 | +0.17 |
| ua.mean_dot_test | +0.49 | +0.36 | 4/6 | +0.04 | +0.21 |
| ua.learnalign | +0.49 | +0.40 | 5/6 | +0.19 | +0.18 |
| p(1-p) | +0.48 | +0.41 | 5/6 | +0.19 | +nan |
| ua.learnalign_probe | +0.47 | +0.37 | 6/6 | +0.18 | +0.17 |
| ua.batch_dot_test | +0.46 | +0.34 | 2/6 | +0.07 | +0.22 |
| u.learnalign | +0.46 | +0.38 | 6/6 | +0.16 | +0.20 |
| ua.unit_dot_test | +0.45 | +0.32 | 0/6 | +0.02 | +0.17 |
| ua.mean_cos_test | +0.45 | +0.31 | 3/6 | -0.01 | +0.17 |
| u.learnalign_test | +0.45 | +0.34 | 6/6 | +0.17 | +0.16 |
| u.learnalign_probe | +0.44 | +0.36 | 6/6 | +0.15 | +0.20 |
| g.learnalign | +0.42 | +0.35 | 6/6 | +0.15 | +0.27 |
| ga.batch_dot_test | +0.41 | +0.29 | 1/6 | +0.02 | +0.21 |
| ga.unit_dot_probe | +0.41 | +0.28 | 1/6 | -0.05 | +0.17 |
| turns | +0.40 | +0.30 | 0/6 | -0.09 | +0.25 |
| ua.unit_dot_probe | +0.40 | +0.31 | 1/6 | -0.03 | +0.16 |
| ua.batch_dot_probe | +0.40 | +0.39 | 2/6 | +0.02 | +0.19 |
| ga.mean_dot_probe | +0.40 | +0.35 | 2/6 | -0.02 | +0.20 |
| p | -0.39 | -0.29 | 3/6 | -0.01 | +nan |
| ga.unit_dot_test | +0.39 | +0.26 | 0/6 | -0.03 | +0.17 |
| ga.batch_dot_probe | +0.39 | +0.32 | 2/6 | +0.01 | +0.22 |
| warm_loss_steps | +0.38 | +0.30 | 2/6 | -0.10 | +0.11 |
| g.batch_dot_test | +0.37 | +0.31 | 3/6 | -0.04 | +0.18 |
| repos | +0.36 | +0.41 | 6/6 | +0.10 | +0.39 |
| g.unit_dot_test | +0.36 | +0.34 | 2/6 | -0.06 | +0.18 |
| g.mean_dot_test | +0.36 | +0.35 | 5/6 | -0.02 | +0.19 |
| ua.batch_cos_test | +0.35 | +0.38 | 2/6 | -0.07 | +0.15 |
| ga.mean_dot_test | +0.35 | +0.26 | 3/6 | -0.00 | +0.20 |
| g.unit_dot_probe | +0.34 | +0.27 | 3/6 | +0.03 | +0.18 |
| u.unit_dot_probe | +0.33 | +0.30 | 4/6 | -0.03 | +0.16 |
| ua.mean_dot_probe | +0.33 | +0.39 | 2/6 | -0.05 | +0.18 |
| ga.batch_cos_test | +0.31 | +0.38 | 3/6 | -0.10 | +0.15 |
| u.batch_dot_probe | +0.30 | +0.29 | 3/6 | -0.06 | +0.17 |
| g.batch_dot_probe | +0.30 | +0.24 | 3/6 | +0.01 | +0.17 |
| u.mean_dot_test | +0.30 | +0.25 | 3/6 | -0.09 | +0.16 |
| u.batch_dot_test | +0.30 | +0.23 | 3/6 | -0.09 | +0.16 |
| ga.batch_cos_probe | +0.29 | +0.41 | 3/6 | -0.11 | +0.15 |
| ga.mean_cos_test | +0.29 | +0.18 | 2/6 | -0.04 | +0.16 |
| ua.mean_cos_probe | +0.29 | +0.24 | 3/6 | -0.08 | +0.16 |
| ua.batch_cos_probe | +0.28 | +0.38 | 3/6 | -0.14 | +0.13 |
| g.mean_cos_test | +0.26 | +0.28 | 4/6 | -0.02 | +0.18 |
| g.batch_cos_test | +0.26 | +0.31 | 3/6 | -0.04 | +0.19 |
| ga.coherence | +0.25 | +0.09 | 4/6 | -0.06 | +0.18 |
| ga.mean_cos_probe | +0.24 | +0.14 | 2/6 | -0.06 | +0.17 |
| u.unit_dot_test | +0.23 | +0.18 | 2/6 | -0.10 | +0.16 |
| g.mean_cos_probe | +0.22 | +0.21 | 5/6 | -0.07 | +0.20 |
| g.coherence | -0.21 | -0.35 | 3/6 | -0.25 | +0.07 |
| u.coherence | -0.19 | -0.33 | 3/6 | -0.31 | +0.04 |
| resolved | -0.19 | -0.21 | 3/6 | -0.04 | +0.14 |
| g.mean_dot_probe | +0.17 | +0.15 | 5/6 | -0.06 | +0.17 |
| u.mean_cos_probe | +0.16 | +0.21 | 5/6 | -0.07 | +0.17 |
| u.mean_dot_probe | +0.15 | +0.21 | 5/6 | -0.09 | +0.16 |
| g.batch_cos_probe | +0.14 | +0.23 | 5/6 | -0.07 | +0.18 |
| u.batch_cos_test | +0.13 | +0.16 | 3/6 | -0.08 | +0.17 |
| ua.coherence | +0.13 | -0.01 | 4/6 | -0.09 | +0.16 |
| u.batch_cos_probe | +0.12 | +0.23 | 4/6 | -0.08 | +0.18 |
| tool_err_rate | +0.11 | +0.04 | 1/6 | -0.09 | +0.20 |
| warm_action_loss | +0.11 | +0.15 | 5/6 | -0.13 | +0.17 |
| warm_loss | -0.10 | -0.06 | 3/6 | -0.18 | +0.12 |
| u.mean_cos_test | +0.08 | +0.04 | 3/6 | -0.12 | +0.14 |

## K = 4 sampled windows per trajectory (33 batches)

Spearman ρ with measured value; contrast agreement per draw on the two contrasts E2 resolved (b: 1x32 > 4x8; a: resolved > turn-limit); leave-one-out R² alone, and on top of windows + p + p(1−p) (those alone: +0.21).

| estimator | ρ (loss value) | ρ (action value) | contrasts | LOO R² alone | LOO R² with free |
|---|---|---|---|---|---|
| g.coherence | -0.55 | -0.63 | 1/6 | +0.01 | +0.08 |
| tokens | +0.54 | +0.39 | 1/6 | -0.10 | +0.23 |
| windows | +0.53 | +0.39 | 2/6 | -0.10 | +nan |
| ga.learnalign_test | +0.53 | +0.43 | 6/6 | +0.19 | +0.20 |
| ga.unit_dot_probe | +0.53 | +0.48 | 2/6 | -0.07 | +0.21 |
| ga.unit_dot_test | +0.53 | +0.46 | 1/6 | -0.04 | +0.24 |
| ua.learnalign | +0.53 | +0.45 | 6/6 | +0.19 | +0.21 |
| ua.batch_dot_probe | +0.53 | +0.48 | 2/6 | +0.06 | +0.27 |
| ga.learnalign | +0.52 | +0.43 | 6/6 | +0.19 | +0.22 |
| ga.learnalign_probe | +0.52 | +0.44 | 6/6 | +0.19 | +0.20 |
| ua.batch_dot_test | +0.51 | +0.47 | 2/6 | +0.10 | +0.30 |
| ua.learnalign_test | +0.50 | +0.39 | 5/6 | +0.18 | +0.19 |
| ga.batch_dot_probe | +0.50 | +0.44 | 3/6 | +0.04 | +0.29 |
| tasks | +0.50 | +0.49 | 3/6 | +0.63 | +0.76 |
| ua.learnalign_probe | +0.49 | +0.42 | 6/6 | +0.17 | +0.18 |
| ga.mean_dot_test | +0.49 | +0.47 | 4/6 | +0.04 | +0.28 |
| ua.unit_dot_probe | +0.49 | +0.46 | 1/6 | -0.05 | +0.19 |
| ua.mean_dot_test | +0.49 | +0.46 | 4/6 | +0.05 | +0.29 |
| p(1-p) | +0.48 | +0.41 | 5/6 | +0.19 | +nan |
| ua.unit_dot_test | +0.48 | +0.44 | 1/6 | -0.00 | +0.23 |
| u.batch_dot_test | +0.48 | +0.42 | 3/6 | -0.01 | +0.23 |
| ga.batch_dot_test | +0.48 | +0.42 | 2/6 | +0.08 | +0.30 |
| warm_loss_steps | +0.46 | +0.34 | 1/6 | -0.10 | +0.00 |
| ga.mean_dot_probe | +0.46 | +0.47 | 4/6 | +0.03 | +0.28 |
| u.learnalign_probe | +0.45 | +0.40 | 5/6 | +0.14 | +0.21 |
| g.batch_dot_test | +0.44 | +0.38 | 3/6 | +0.01 | +0.21 |
| u.unit_dot_test | +0.44 | +0.37 | 2/6 | -0.05 | +0.23 |
| g.unit_dot_test | +0.42 | +0.33 | 2/6 | -0.06 | +0.20 |
| u.mean_dot_test | +0.42 | +0.35 | 3/6 | +0.06 | +0.29 |
| ua.mean_cos_test | +0.42 | +0.41 | 3/6 | -0.00 | +0.21 |
| u.learnalign | +0.41 | +0.34 | 5/6 | +0.15 | +0.22 |
| g.learnalign_probe | +0.40 | +0.35 | 5/6 | +0.16 | +0.20 |
| turns | +0.40 | +0.30 | 0/6 | -0.09 | +0.25 |
| g.mean_dot_test | +0.40 | +0.34 | 4/6 | +0.07 | +0.26 |
| u.coherence | -0.40 | -0.53 | 1/6 | -0.07 | +0.03 |
| u.learnalign_test | +0.39 | +0.32 | 5/6 | +0.17 | +0.16 |
| p | -0.39 | -0.29 | 3/6 | -0.01 | +nan |
| g.learnalign | +0.39 | +0.32 | 5/6 | +0.14 | +0.24 |
| g.learnalign_test | +0.39 | +0.31 | 5/6 | +0.15 | +0.19 |
| u.unit_dot_probe | +0.38 | +0.38 | 2/6 | -0.03 | +0.17 |
| ua.mean_dot_probe | +0.37 | +0.43 | 4/6 | -0.01 | +0.24 |
| repos | +0.36 | +0.41 | 6/6 | +0.10 | +0.39 |
| u.batch_dot_probe | +0.34 | +0.34 | 2/6 | -0.02 | +0.13 |
| u.mean_cos_test | +0.33 | +0.24 | 3/6 | +0.05 | +0.27 |
| ga.mean_cos_test | +0.33 | +0.35 | 2/6 | -0.04 | +0.20 |
| u.batch_cos_test | +0.33 | +0.34 | 2/6 | +0.02 | +0.22 |
| g.unit_dot_probe | +0.30 | +0.25 | 1/6 | -0.05 | +0.23 |
| g.mean_cos_test | +0.29 | +0.21 | 4/6 | +0.04 | +0.24 |
| ua.batch_cos_test | +0.29 | +0.43 | 2/6 | -0.01 | +0.20 |
| g.batch_cos_test | +0.28 | +0.29 | 3/6 | +0.05 | +0.19 |
| ga.batch_cos_test | +0.27 | +0.42 | 3/6 | -0.04 | +0.18 |
| ga.batch_cos_probe | +0.27 | +0.46 | 3/6 | -0.06 | +0.18 |
| g.batch_dot_probe | +0.24 | +0.18 | 2/6 | -0.04 | +0.18 |
| u.mean_dot_probe | +0.21 | +0.25 | 5/6 | -0.10 | +0.12 |
| ga.mean_cos_probe | +0.19 | +0.25 | 2/6 | -0.09 | +0.17 |
| resolved | -0.19 | -0.21 | 3/6 | -0.04 | +0.14 |
| ua.mean_cos_probe | +0.17 | +0.26 | 2/6 | -0.12 | +0.15 |
| ua.batch_cos_probe | +0.16 | +0.34 | 3/6 | -0.09 | +0.16 |
| u.mean_cos_probe | +0.16 | +0.24 | 5/6 | -0.08 | +0.14 |
| u.batch_cos_probe | +0.14 | +0.30 | 3/6 | -0.08 | +0.15 |
| tool_err_rate | +0.11 | +0.04 | 1/6 | -0.09 | +0.20 |
| g.batch_cos_probe | +0.10 | +0.17 | 4/6 | -0.09 | +0.17 |
| g.mean_dot_probe | +0.09 | +0.07 | 4/6 | -0.09 | +0.17 |
| ua.coherence | -0.08 | -0.18 | 3/6 | -0.13 | +0.15 |
| warm_loss | +0.07 | +0.09 | 3/6 | -0.21 | +0.01 |
| warm_action_loss | +0.07 | +0.09 | 5/6 | -0.12 | +0.22 |
| ga.coherence | -0.06 | -0.07 | 1/6 | -0.15 | +0.15 |
| g.mean_cos_probe | +0.05 | +0.08 | 4/6 | -0.09 | +0.20 |
