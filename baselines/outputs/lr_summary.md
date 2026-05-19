# Prompt 6 — Linear Regression Baseline

## Comparison Table

| Model | Features | Overall RMSE | Hold RMSE | Osc RMSE | Trans RMSE | Rest RMSE |
|-------|----------|-------------|-----------|---------|------------|-----------|
| LR-physics (scaled) | torDes, i | 17.04 Nm | 8.09 | 23.97 | 10.93 | 1.80 |
| LR-minimal (scaled) | 4 feats | 16.78 Nm | 4.23 | 23.73 | 10.32 | 0.86 |
| LR-full (unscaled) | 10 feats | 15.08 Nm | 5.24 | 21.64 | 6.73 | 1.65 |
| LR-windowed (scaled) | 10×30=300, ridge | 3.55 Nm | 4.76 | 4.06 | 4.55 | 1.81 |
| MLP | 10 × 30 | 3.34 Nm | 6.57 | 3.96 | 4.44 | 0.78 |
| GRU | 10 × 30 | 3.56 Nm | 5.62 | 4.37 | 4.47 | 0.61 |
| WH | 10 × 30 | 3.68 Nm | 3.81 | 4.12 | 5.19 | 1.56 |

## LR-windowed Top-10 Features (scaled, |coef| summed over 30 time steps)

| Rank | Feature | Summed |coef| |
|------|---------|-----------------|
| 1 | posAct | 4359.3758 |
| 2 | posErr | 4283.0758 |
| 3 | posDes | 254.1054 |
| 4 | torEst | 35.3119 |
| 5 | torDes | 27.2833 |
| 6 | velAct | 19.5288 |
| 7 | velErr | 18.0565 |
| 8 | i | 10.9445 |
| 9 | velDes | 7.6964 |
| 10 | accelAct | 2.1220 |

## Verdict

**NNs barely beat linear (NN/LR = 94.10%) — thesis-reframing finding**