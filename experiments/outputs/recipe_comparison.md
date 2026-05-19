## Training-Recipe Comparison: All-four vs No-PLC vs PMS-only

Scalers: per-architecture best-model scalers (fitted on all-four data).
Criterion: worst-profile RMSE across the four held-out profile test sets.

### Training-set sizes

| Recipe | Windows |
|--------|---------|
| All-four | 173,044 |
| No-PLC | 134,969 |

### Per-profile RMSE [Nm]

| Recipe | Arch | PLC | PMS | TMS | tStep | Combined |
|--------|------|-----|-----|-----|-------|----------|
| All-four | MLP | 4.886 | 3.121 | 4.780 | 0.510 | 3.536 |
| All-four | GRU | 4.553 | 2.968 | 4.571 | 0.380 | 3.337 |
| All-four | WH | 4.212 | 2.974 | 4.765 | 0.618 | 3.311 |
| No-PLC | MLP | 4.396 | 3.443 | 5.136 | 1.507 | 3.664 |
| No-PLC | GRU | 4.664 | 2.834 | 4.550 | 0.298 | 3.336 |
| No-PLC | WH | 4.304 | 2.995 | 4.742 | 0.520 | 3.328 |

### Worst-profile RMSE per recipe (decision criterion)

| Recipe | MLP worst | GRU worst | WH worst |
|--------|-----------|-----------|----------|
| All-four | 4.886 (PLC) | 4.571 (TMS) | 4.765 (TMS) |
| No-PLC | 5.136 (TMS) | 4.664 (PLC) | 4.742 (TMS) |

### Architecture-best recipe

| Arch | Best recipe |
|------|-------------|
| MLP | All-four |
| GRU | All-four |
| WH | No-PLC |

### Verdict

**Keep all-four: wins worst-profile RMSE on 2/3 architectures.**

### Checkpoint replacement

No-PLC checkpoints copied to `checkpoints/best_models/` for: WH.

New headline combined RMSE:

| Arch | Combined RMSE [Nm] |
|------|--------------------|
| WH | 3.328 |