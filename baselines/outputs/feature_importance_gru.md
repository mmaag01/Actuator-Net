# Permutation Feature Importance — GRU

## Method

For each feature, shuffle its values across all test samples and timesteps,
recompute model RMSE (in Nm), and record the increase vs. baseline.
Average over 5 random shuffles.

**Config:** GRU seq_len=15, scaler=quantile

## Results (Top-15 Features)

| Rank | Feature | RMSE Increase (Nm) |
|------|---------|-------------------|
| 1 | torEst | 35.2696 |
| 2 | i | 22.5482 |
| 3 | velAct | 1.3339 |
| 4 | posAct | 0.6202 |
| 5 | velErr | 0.3054 |
| 6 | posErr | 0.2437 |
| 7 | accelAct | 0.1441 |
| 8 | posDes | 0.0986 |
| 9 | torDes | 0.0560 |
| 10 | velDes | 0.0237 |

## Verdict

**10 features analyzed.** Top 3 drivers: torEst, i, velAct. Range: 35.2696 to 0.0237 Nm.