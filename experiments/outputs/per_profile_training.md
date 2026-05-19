## Per-profile Model Training

> Scalers and model configs loaded from `checkpoints/best_models/`.
> SEQ_LEN=30  SMOOTH_ACCEL=True

### Best-model reference

| Arch | Best epoch | Best val MSE | Scaler type |
|------|------------|--------------|-------------|
| MLP | 119 | 0.006843 | minmax |
| GRU | 50 | 0.006417 | minmax |
| WH | 100 | 0.006896 | standard |

## Primary: own-profile test RMSE [Nm]

| Profile | MLP | GRU | WH |
|---------|-----|-----|-----|
| PLC | 51.334 | 10.484 | 22.924 |
| PMS | 3.324 | 2.810 | 3.061 |
| TMS | 5.166 | 4.280 | 4.904 |
| tStep | 0.333 | 0.242 | 0.516 |

## Cross-profile generalization — RMSE [Nm]

### MLP

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Trained↓ / Test→ | PLC | PMS | TMS | tStep |
|---|---|---|---|---|
| **PLC** | **51.334** | 29.732 | 37.120 | 12.889 |
| **PMS** | 4.136 | **3.324** | 11.742 | 2.804 |
| **TMS** | 28.579 | 21.080 | **5.166** | 1.866 |
| **tStep** | 40.688 | 29.117 | 11.763 | **0.333** |

### GRU

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Trained↓ / Test→ | PLC | PMS | TMS | tStep |
|---|---|---|---|---|
| **PLC** | **10.484** | 6.802 | 8.444 | 2.829 |
| **PMS** | 4.856 | **2.810** | 6.253 | 1.896 |
| **TMS** | 17.448 | 12.527 | **4.280** | 1.153 |
| **tStep** | 33.931 | 19.488 | 10.108 | **0.242** |

### WH

Rows = trained on, columns = tested on. Diagonal = own-profile.

| Trained↓ / Test→ | PLC | PMS | TMS | tStep |
|---|---|---|---|---|
| **PLC** | **22.924** | 12.826 | 7.272 | 4.091 |
| **PMS** | 3.983 | **3.061** | 11.418 | 2.019 |
| **TMS** | 83.449 | 51.803 | **4.904** | 1.904 |
| **tStep** | 69.112 | 46.122 | 10.508 | **0.516** |

## Training dynamics

### MLP

| Profile | Train windows | Best epoch | Best val MSE | val/train |
|---------|--------------|------------|--------------|-----------|
| PLC | 38075 | 35 | 0.160 | n/a |
| PMS | 38075 | 23 | 0.010 | n/a |
| TMS | 38075 | 25 | 0.017 | n/a |
| tStep | 58819 | 95 | 0.001 | n/a |

### GRU

| Profile | Train windows | Best epoch | Best val MSE | val/train |
|---------|--------------|------------|--------------|-----------|
| PLC | 38075 | 32 | 0.012 | n/a |
| PMS | 38075 | 80 | 0.007 | n/a |
| TMS | 38075 | 41 | 0.014 | n/a |
| tStep | 58819 | 65 | 0.000 | n/a |

### WH

| Profile | Train windows | Best epoch | Best val MSE | val/train |
|---------|--------------|------------|--------------|-----------|
| PLC | 38075 | 59 | 0.062 | 114.697 |
| PMS | 38075 | 95 | 0.010 | 1.025 |
| TMS | 38075 | 30 | 0.017 | 1.423 |
| tStep | 58819 | 51 | 0.001 | 0.377 |
