# Permutation Feature Importance — MLP

## Method

For each feature, shuffle its values across all test samples and timesteps,
recompute model RMSE (in Nm), and record the increase vs. baseline.
Average over 5 random shuffles.

## Results (Top-15 Features)

| Rank | Feature | RMSE Increase (Nm) |
|------|---------|-------------------|
| 1 | torEst | 47.6845 |
| 2 | i | 22.6824 |
| 3 | posAct | 12.5086 |
| 4 | posErr | 9.6075 |
| 5 | velErr | 8.8634 |
| 6 | velAct | 8.4001 |
| 7 | velDes | 2.7058 |
| 8 | posDes | 0.4366 |
| 9 | torDes | 0.0361 |
| 10 | accelAct | 0.0291 |

## Verdict

**10 features analyzed.** Top 3 drivers: torEst, i, posAct. Range: 47.6845 to 0.0291 Nm.