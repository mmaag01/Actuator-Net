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
| TMS | 3.742 | 3.810 | 3.860 | 3.560 |
| tStep | 1.391 | 0.221 | 0.664 | 0.672 |
| all | 2.887 | 2.743 | 2.823 | 2.570 |

## Cross-profile generalization — RMSE [Nm]

### MLP

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Trained↓ / Test→ | PLC | PMS | TMS | tStep | all |
|---|---|---|---|---|---|
| **PLC** | **30.111** | 18.079 | 16.294 | 4.290 | 15.325 |
| **PMS** | 4.443 | **2.747** | 7.026 | 1.428 | 4.215 |
| **TMS** | 77.742 | 48.883 | **3.742** | 0.979 | 32.658 |
| **tStep** | 78.210 | 54.646 | 7.968 | **1.391** | 34.398 |
| **all** | 4.401 | 2.561 | 4.173 | 0.903 | **2.887** |

### GRU

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Trained↓ / Test→ | PLC | PMS | TMS | tStep | all |
|---|---|---|---|---|---|
| **PLC** | **22.458** | 13.561 | 6.803 | 0.514 | 9.943 |
| **PMS** | 4.820 | **3.117** | 5.707 | 0.306 | 3.613 |
| **TMS** | 49.913 | 38.060 | **3.810** | 0.649 | 22.701 |
| **tStep** | 53.678 | 44.017 | 6.582 | **0.221** | 25.387 |
| **all** | 4.012 | 3.039 | 3.934 | 0.294 | **2.743** |

### WH

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Trained↓ / Test→ | PLC | PMS | TMS | tStep | all |
|---|---|---|---|---|---|
| **PLC** | **13.282** | 7.967 | 7.461 | 1.443 | 6.789 |
| **PMS** | 3.970 | **2.692** | 6.154 | 1.108 | 3.712 |
| **TMS** | 72.780 | 44.986 | **3.860** | 1.016 | 30.408 |
| **tStep** | 122.116 | 83.818 | 7.270 | **0.664** | 53.060 |
| **all** | 4.121 | 2.518 | 4.233 | 0.621 | **2.823** |

### ENSEMBLE

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Trained↓ / Test→ | PLC | PMS | TMS | tStep | all |
|---|---|---|---|---|---|
| **PLC** | **19.400** | 10.135 | 8.896 | 1.677 | 9.036 |
| **PMS** | 3.789 | **2.513** | 5.893 | 0.831 | 3.518 |
| **TMS** | 55.770 | 29.741 | **3.560** | 0.800 | 22.268 |
| **tStep** | 55.665 | 35.838 | 6.473 | **0.672** | 23.786 |
| **all** | 3.656 | 2.429 | 3.854 | 0.517 | **2.570** |

## Training dynamics

### MLP

| Profile | Train windows | Best epoch | Best val MSE | val/train |
|---------|---------------|------------|--------------|-----------|
| PLC | 38125 | 42 | 0.042 | n/a |
| PMS | 53375 | 35 | 0.006 | n/a |
| TMS | 91500 | 76 | 0.009 | n/a |
| tStep | 154277 | 62 | 0.000 | n/a |
| all | 337277 | 51 | 0.006 | n/a |

### GRU

| Profile | Train windows | Best epoch | Best val MSE | val/train |
|---------|---------------|------------|--------------|-----------|
| PLC | 38150 | 74 | 0.030 | n/a |
| PMS | 53410 | 110 | 0.006 | n/a |
| TMS | 91560 | 55 | 0.010 | n/a |
| tStep | 154387 | 49 | 0.000 | n/a |
| all | 337507 | 54 | 0.007 | n/a |

### WH

| Profile | Train windows | Best epoch | Best val MSE | val/train |
|---------|---------------|------------|--------------|-----------|
| PLC | 38100 | 55 | 0.016 | n/a |
| PMS | 53340 | 373 | 0.006 | n/a |
| TMS | 91440 | 372 | 0.009 | n/a |
| tStep | 154167 | 79 | 0.001 | n/a |
| all | 337047 | 297 | 0.007 | n/a |
