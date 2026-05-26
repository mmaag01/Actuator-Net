# Permutation Feature Importance — ALL

## Method

For each feature, shuffle its values across all test samples and timesteps,
recompute model RMSE (in Nm), and record the increase vs. baseline.
Average over 20 random shuffles.

**Config:** MLP seq=20 scaler=standard, GRU seq=15 scaler=quantile, WH seq=25 scaler=standard

## Results (Top-15 Features)

| Rank | Feature | RMSE Increase (Nm) |
|------|---------|-------------------|
| 1 | torEst | 32.1974 |
| 2 | i | 21.4548 |
| 3 | velAct | 0.9250 |
| 4 | velErr | 0.8521 |
| 5 | velDes | 0.5042 |
| 6 | posErr | 0.3312 |
| 7 | posAct | 0.3287 |
| 8 | accelAct | 0.2290 |
| 9 | posDes | 0.1384 |
| 10 | torDes | 0.0304 |

## Verdict

**10 features analyzed.** Top 3 drivers: torEst, i, velAct. Range: 32.1974 to 0.0304 Nm.