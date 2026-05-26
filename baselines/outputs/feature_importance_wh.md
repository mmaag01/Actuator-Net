# Permutation Feature Importance — WH

## Method

For each feature, shuffle its values across all test samples and timesteps,
recompute model RMSE (in Nm), and record the increase vs. baseline.
Average over 5 random shuffles.

**Config:** WH seq_len=25, scaler=standard

## Results (Top-15 Features)

| Rank | Feature | RMSE Increase (Nm) |
|------|---------|-------------------|
| 1 | torEst | 38.3465 |
| 2 | i | 22.5259 |
| 3 | velErr | 2.4850 |
| 4 | velDes | 1.9631 |
| 5 | velAct | 1.7352 |
| 6 | accelAct | 0.7666 |
| 7 | posErr | 0.1912 |
| 8 | posAct | 0.1737 |
| 9 | torDes | 0.0881 |
| 10 | posDes | 0.0298 |

## Verdict

**10 features analyzed.** Top 3 drivers: torEst, i, velErr. Range: 38.3465 to 0.0298 Nm.