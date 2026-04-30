## Per-profile Model Training

> Scalers and model configs loaded from `checkpoints/best_models/`.
> SEQ_LEN=30  SMOOTH_ACCEL=True

### Best-model reference

| Arch | Ep. | Best val MSE | Scaler type |
|------|-----|--------------|-------------|
| MLP  | 119 | 0.006843     | minmax      |
| GRU  | 45  | 0.006074     | minmax      |
| WH   | 16  | 0.008646     | standard    |
 
## Primary: own-profile test RMSE [Nm]

| Profile | MLP    | GRU    | WH    |
|---------|--------|--------|-------|
| PLC     | 51.334 | 10.484 | 8.822 |
| PMS     | 3.324  | 2.810  | 3.036 |
| TMS     | 5.166  | 4.280  | 4.854 |
| tStep   | 0.333  | 0.242  | 0.565 |

## Cross-profile generalization — RMSE [Nm]

### MLP

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Train↓/Test→ | PLC    | PMS    | TMS    | tStep  |
|--------------|--------|--------|--------|--------|
| **PLC**      | 51.334 | 29.732 | 37.120 | 12.889 |
| **PMS**      | 4.136  | 3.324  | 11.742 | 2.804  |
| **TMS**      | 28.579 | 21.080 | 5.166  | 1.866  |
| **tStep**    | 40.688 | 29.117 | 11.763 | 0.333  |

### GRU

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Train↓/Test→ | PLC    | PMS    | TMS    | tStep  |
|--------------|--------|--------|--------|--------|
| **PLC**      | 10.484 | 6.802  | 8.444  | 2.829  |
| **PMS**      | 4.856  | 2.810  | 6.253  | 1.896  |
| **TMS**      | 17.448 | 12.527 | 4.280  | 1.153  |
| **tStep**    | 33.931 | 19.488 | 10.108 | 0.242  |

### WH

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Train↓/Test→ | PLC    | PMS    | TMS    | tStep  |
|--------------|--------|--------|--------|--------|
| **PLC**      | 8.822  | 6.304  | 13.583 | 6.905  |
| **PMS**      | 3.982  | 3.036  | 14.830 | 2.235  |
| **TMS**      | 12.210 | 8.102  | 4.854  | 1.975  |
| **tStep**    | 31.484 | 21.046 | 10.004 | 0.565  |

## Training dynamics

### MLP

| Profile | Train windows | Ep. | Best val MSE | val/train |
|---------|---------------|-----|--------------|-----------|
| PLC     | 38075         | 35  | 0.160        | 79.188    |
| PMS     | 38075         | 23  | 0.010        | 0.330     |
| TMS     | 38075         | 25  | 0.017        | 0.818     |
| tStep   | 58819         | 95  | 0.001        | 0.379     |

### GRU

| Profile | Train windows | Ep. | Best val MSE | val/train |
|---------|---------------|-----|--------------|-----------|
| PLC     | 38075         | 32  | 0.012        | 16.130    |
| PMS     | 38075         | 80  | 0.007        | 1.899     |
| TMS     | 38075         | 41  | 0.014        | 1.945     |
| tStep   | 58819         | 65  | 0.000        | 0.554     |

### WH

| Profile | Train windows | Ep. | Best val MSE | val/train |
|---------|---------------|-----|--------------|-----------|
| PLC     | 38075         | 116 | 0.014        | 25.063    |
| PMS     | 38075         | 116 | 0.009        | 1.142     |
| TMS     | 38075         | 58  | 0.016        | 1.331     |
| tStep   | 58819         | 34  | 0.001        | 0.420     |
