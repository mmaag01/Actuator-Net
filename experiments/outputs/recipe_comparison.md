## Training-Recipe Comparison: All-four vs No-PLC vs PMS-only

Scalers: per-architecture best-model scalers (fitted on all-four data).
Criterion: worst-profile RMSE across the four held-out profile test sets.

### Training-set sizes

| Recipe | Windows |
|--------|---------|
| All-four | 173,044 |
| No-PLC | 134,969 |
| PMS-only | 38,075 |

### Per-profile RMSE [Nm]

| Recipe | Arch | PLC | PMS | TMS | tStep | Combined |
|--------|------|-----|-----|-----|-------|----------|
| All-four | MLP | 4.886 | 3.121 | 4.780 | 0.510 | 3.536 |
| All-four | GRU | 4.503 | 2.952 | 4.638 | 0.388 | 3.340 |
| All-four | WH | 3.974 | 3.022 | 5.241 | 1.666 | 3.530 |
| No-PLC | MLP | 4.396 | 3.443 | 5.136 | 1.507 | 3.664 |
| No-PLC | GRU | 4.664 | 2.834 | 4.550 | 0.298 | 3.336 |
| No-PLC | WH | 4.014 | 3.046 | 5.424 | 1.553 | 3.587 |
| PMS-only | MLP | 4.136 | 3.324 | 11.742 | 2.804 | 6.259 |
| PMS-only | GRU | 4.856 | 2.810 | 6.253 | 1.896 | 4.091 |
| PMS-only | WH | 3.982 | 3.036 | 14.830 | 2.235 | 7.453 |

### Worst-profile RMSE per recipe (decision criterion)

| Recipe | MLP worst | GRU worst | WH worst |
|--------|-----------|-----------|----------|
| All-four | 4.886 (PLC) | 4.638 (TMS) | 5.241 (TMS) |
| No-PLC | 5.136 (TMS) | 4.664 (PLC) | 5.424 (TMS) |
| PMS-only | 11.742 (TMS) | 6.253 (TMS) | 14.830 (TMS) |

### Architecture-best recipe

| Arch | Best recipe |
|------|-------------|
| MLP | All-four |
| GRU | All-four |
| WH | All-four |

### Verdict

**All-four wins worst-profile RMSE for all 3 architectures.**