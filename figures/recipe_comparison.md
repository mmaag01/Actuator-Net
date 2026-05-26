## Training-Recipe Comparison: All-four vs No-PLC vs PMS-only

Scalers: per-architecture best-model scalers (fitted on all-four data).
Criterion: worst-profile RMSE across the four held-out profile test sets.

### Training-set sizes

| Recipe | Windows |
|--------|---------|
| All-four | 398,801 |
| No-PLC | 361,236 |

### Per-profile RMSE [Nm]

| Recipe | Arch | TLS | TMS | PMS | PLC | All |
|--------|------|-----|-----|-----|-----|-----|
| All-four | MLP | 0.885 | 3.287 | 1.933 | 2.971 | n/a |
| All-four | GRU | 0.298 | 3.160 | 2.196 | 2.654 | n/a |
| All-four | WH | 0.620 | 3.337 | 1.870 | 2.764 | n/a |
| All-four | ENSEMBLE | 0.510 | 3.046 | 1.781 | 2.440 | n/a |
| No-PLC | MLP | 0.551 | 3.389 | 1.933 | 2.823 | n/a |
| No-PLC | GRU | 0.285 | 3.121 | 2.507 | 3.382 | n/a |
| No-PLC | WH | 0.453 | 3.390 | 1.972 | 2.709 | n/a |
| No-PLC | ENSEMBLE | 0.349 | 3.089 | 1.857 | 2.491 | n/a |

### Worst-profile RMSE per recipe (decision criterion)

| Recipe | MLP worst | GRU worst | WH worst |
|--------|-----------|-----------|----------|
| All-four | 3.287 (TMS) | 3.160 (TMS) | 3.337 (TMS) |
| No-PLC | 3.389 (TMS) | 3.382 (PLC) | 3.390 (TMS) |

### Architecture-best recipe

| Arch | Best recipe |
|------|-------------|
| MLP | All-four |
| GRU | All-four |
| WH | All-four |

### Verdict

**All-four wins worst-profile RMSE for all 3 architectures.**