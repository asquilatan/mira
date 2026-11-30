# MIRA Benchmark Scorecard (validation)

> Reference control scorecard on frozen split decisions. Final test labels remain sealed until phase 6 (`TASK-108`).

## Overall Model Summary

| Model | Decisions | Games | Movers | Top-1 | Top-3 | Mean NLL | Zero-Prob | ECE | Timing N | Timing MAE (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_legal` | 3 | 3 | 3 | 0.00% | 0.00% | 3.0845 | 0 | 0.0467 | 0 | unavailable |
| `train_opening_freq_timing(alpha=0.5)` | 3 | 3 | 3 | 33.33% | 33.33% | 2.7405 | 0 | 0.2659 | 1 | 1.00 |

## Speed and Rating Band Breakdown

| Model | Speed | Band | Decisions | Games | Movers | Sparse | Top-1 | Top-3 | Mean NLL | Timing N | Timing MAE (s) |
|---|---|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| `uniform_legal` | blitz | 2000-2199 | 1 | 1 | 1 | YES | 0.00% | 0.00% | 2.8904 | 0 | unavailable |
| `uniform_legal` | blitz | 2200-2399 | 1 | 1 | 1 | YES | 0.00% | 0.00% | 3.3673 | 0 | unavailable |
| `uniform_legal` | classical | 2000-2199 | 1 | 1 | 1 | YES | 0.00% | 0.00% | 2.9957 | 0 | unavailable |
| `train_opening_freq_timing(alpha=0.5)` | blitz | 2000-2199 | 1 | 1 | 1 | YES | 0.00% | 0.00% | 2.8904 | 1 | 1.00 |
| `train_opening_freq_timing(alpha=0.5)` | blitz | 2200-2399 | 1 | 1 | 1 | YES | 100.00% | 100.00% | 2.3354 | 0 | no_usable_labels |
| `train_opening_freq_timing(alpha=0.5)` | classical | 2000-2199 | 1 | 1 | 1 | YES | 0.00% | 0.00% | 2.9957 | 0 | no_usable_labels |

## Paired Comparisons (95% Clustered Bootstrap)

| Comparison (A - B) | Cluster | Decisions | Clusters | Top-1 Delta (95% CI) | NLL Delta (95% CI) |
|---|---|---:|---:|---:|---:|
| `train_opening_freq_timing` vs `uniform_legal` | `game_id` | 3 | 3 | +33.33 pp [+33.33, +33.33] | -0.3440 [-0.3440, -0.3440] |
| `train_opening_freq_timing` vs `uniform_legal` | `mover` | 3 | 3 | +33.33 pp [+33.33, +33.33] | -0.3440 [-0.3440, -0.3440] |

## Confidence Calibration (Overall Deciles)

| Model | Decile | Count | Mean Confidence | Empirical Top-1 |
|---|---|---:|---:|---:|
| `uniform_legal` | [0.0, 0.1] | 3 | 4.67% | 0.00% |
| `train_opening_freq_timing(alpha=0.5)` | [0.0, 0.1] | 3 | 6.74% | 33.33% |
