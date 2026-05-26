## Per-profile Model Training

> Scalers and model configs loaded from `checkpoints/best_models/`.
> SMOOTH_ACCEL=True
> SEQ_LEN per arch — MLP:20  GRU:15  WH:25

### Best-model reference

| Arch | Best epoch | Best val MSE | Scaler type |
|------|------------|--------------|-------------|
| MLP | 51 | 0.006343 | standard |
| GRU | 54 | 0.007449 | quantile |
| WH | 297 | 0.006700 | standard |

## Primary: own-profile test RMSE [Nm]

| Profile | MLP | GRU | WH | ENSEMBLE |
|---------|-----|-----|-----|-----|
| PLC | 30.111 | 22.458 | 13.282 | 19.400 |
| PMS | 2.747 | 3.117 | 2.692 | 2.513 |
| TMS | 3.578 | 3.581 | 3.617 | 3.337 |
| tStep | 1.354 | 0.228 | 0.658 | 0.657 |
| all | 2.865 | 2.766 | 2.825 | 2.579 |

## Cross-profile generalization — RMSE [Nm]

### MLP

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Trained↓ / Test→ | PLC | PMS | TMS | tStep | all |
|---|---|---|---|---|---|
| **PLC** | **30.111** | 18.079 | 16.446 | 4.182 | 15.342 |
| **PMS** | 4.443 | **2.747** | 6.980 | 1.427 | 4.620 |
| **TMS** | 77.742 | 48.883 | **3.578** | 0.973 | 30.045 |
| **tStep** | 78.210 | 54.646 | 9.604 | **1.354** | 31.916 |
| **all** | 4.401 | 2.561 | 3.778 | 0.885 | **2.865** |

### GRU

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Trained↓ / Test→ | PLC | PMS | TMS | tStep | all |
|---|---|---|---|---|---|
| **PLC** | **22.458** | 13.561 | 6.535 | 0.510 | 9.400 |
| **PMS** | 4.820 | **3.117** | 5.276 | 0.306 | 3.691 |
| **TMS** | 49.913 | 38.060 | **3.581** | 0.666 | 20.898 |
| **tStep** | 53.678 | 44.017 | 6.767 | **0.228** | 23.477 |
| **all** | 4.012 | 3.039 | 3.659 | 0.298 | **2.766** |

### WH

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Trained↓ / Test→ | PLC | PMS | TMS | tStep | all |
|---|---|---|---|---|---|
| **PLC** | **13.282** | 7.967 | 7.197 | 1.446 | 6.705 |
| **PMS** | 3.970 | **2.692** | 5.406 | 1.135 | 3.684 |
| **TMS** | 72.780 | 44.986 | **3.617** | 1.033 | 27.979 |
| **tStep** | 122.116 | 83.818 | 6.804 | **0.658** | 48.828 |
| **all** | 4.121 | 2.518 | 3.847 | 0.620 | **2.825** |

### ENSEMBLE

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Trained↓ / Test→ | PLC | PMS | TMS | tStep | all |
|---|---|---|---|---|---|
| **PLC** | **19.400** | 10.135 | 8.618 | 1.643 | 8.816 |
| **PMS** | 3.789 | **2.513** | 5.283 | 0.839 | 3.549 |
| **TMS** | 55.770 | 29.741 | **3.337** | 0.809 | 20.500 |
| **tStep** | 55.665 | 35.838 | 6.403 | **0.657** | 21.986 |
| **all** | 3.656 | 2.429 | 3.518 | 0.510 | **2.579** |

## Training dynamics

### MLP

| Profile | Train windows | Best epoch | Best val MSE | val/train |
|---------|---------------|------------|--------------|-----------|
| PLC | 38125 | 42 | 0.042 | n/a |
| PMS | 53375 | 35 | 0.006 | n/a |
| TMS | 144339 | 76 | 0.009 | n/a |
| tStep | 163522 | 62 | 0.000 | n/a |
| all | 399361 | 51 | 0.006 | n/a |

### GRU

| Profile | Train windows | Best epoch | Best val MSE | val/train |
|---------|---------------|------------|--------------|-----------|
| PLC | 38150 | 74 | 0.030 | n/a |
| PMS | 53410 | 110 | 0.006 | n/a |
| TMS | 144439 | 55 | 0.010 | n/a |
| tStep | 163642 | 49 | 0.000 | n/a |
| all | 399641 | 54 | 0.007 | n/a |

### WH

| Profile | Train windows | Best epoch | Best val MSE | val/train |
|---------|---------------|------------|--------------|-----------|
| PLC | 38100 | 55 | 0.016 | n/a |
| PMS | 53340 | 373 | 0.006 | n/a |
| TMS | 144239 | 372 | 0.009 | n/a |
| tStep | 163402 | 79 | 0.001 | n/a |
| all | 399081 | 297 | 0.007 | n/a |
