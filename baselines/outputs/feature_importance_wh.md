# Permutation Feature Importance — WH

## Method

For each feature, shuffle its values across all test samples and timesteps,
recompute model RMSE (in Nm), and record the increase vs. baseline.
Average over 5 random shuffles.

## Results (Top-15 Features)

| Rank | Feature | RMSE Increase (Nm) |
|------|---------|-------------------|
| 1 | torEst | 57.0791 |
| 2 | i | 24.4056 |
| 3 | velDes | 12.1597 |
| 4 | velAct | 0.9717 |
| 5 | velErr | 0.9630 |
| 6 | accelAct | 0.3029 |
| 7 | torDes | 0.0724 |
| 8 | posErr | 0.0339 |
| 9 | posAct | 0.0291 |
| 10 | posDes | 0.0040 |

## Verdict

**10 features analyzed.** Top 3 drivers: torEst, i, velDes. Range: 57.0791 to 0.0040 Nm.