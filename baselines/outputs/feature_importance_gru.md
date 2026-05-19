# Permutation Feature Importance — GRU

## Method

For each feature, shuffle its values across all test samples and timesteps,
recompute model RMSE (in Nm), and record the increase vs. baseline.
Average over 5 random shuffles.

## Results (Top-15 Features)

| Rank | Feature | RMSE Increase (Nm) |
|------|---------|-------------------|
| 1 | torEst | 44.7077 |
| 2 | i | 21.0835 |
| 3 | velAct | 8.5427 |
| 4 | posAct | 5.0292 |
| 5 | posErr | 4.0336 |
| 6 | velErr | 3.8756 |
| 7 | posDes | 2.3529 |
| 8 | velDes | 1.5981 |
| 9 | accelAct | -0.0897 |
| 10 | torDes | 0.0037 |

## Verdict

**10 features analyzed.** Top 3 drivers: torEst, i, velAct. Range: 44.7077 to 0.0037 Nm.