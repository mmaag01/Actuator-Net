# Permutation Feature Importance — MLP

## Method

For each feature, shuffle its values across all test samples and timesteps,
recompute model RMSE (in Nm), and record the increase vs. baseline.
Average over 5 random shuffles.

**Config:** MLP seq_len=20, scaler=standard

## Results (Top-15 Features)

| Rank | Feature | RMSE Increase (Nm) |
|------|---------|-------------------|
| 1 | torEst | 33.7691 |
| 2 | i | 23.8606 |
| 3 | velErr | 2.2152 |
| 4 | velAct | 1.9410 |
| 5 | posAct | 1.5600 |
| 6 | posErr | 1.4064 |
| 7 | velDes | 1.2566 |
| 8 | posDes | 0.7806 |
| 9 | accelAct | 0.4991 |
| 10 | torDes | 0.0797 |

## Verdict

**10 features analyzed.** Top 3 drivers: torEst, i, velErr. Range: 33.7691 to 0.0797 Nm.