# Literature Comparison — hwangbo

- Peak torque (Nm): **40.0**
- Loaded profiles:  PMS, PLC
- Filter:           PMS+PLC files, target regime == oscillation

RMSE values in Nm. `% peak` = 100 × RMSE / peak_torque.

## Mode: evaluate (existing best models on filtered subset)

- N target samples passing filter: **18,927** of 19,092

| Model | Filtered RMSE [Nm] | Filtered RMSE [% peak] | MAE [Nm] |
|---|---|---|---|
| MLP | 3.4681 | 8.670 | 2.3875 |
| GRU | 3.4893 | 8.723 | 2.5136 |
| ENSEMBLE | 3.0142 | 7.535 | 2.1307 |

## Mode: retrain (fresh MLP+GRU trained on filtered data)

- N target samples passing filter: **18,927** of 19,092

| Model | Filtered RMSE [Nm] | Filtered RMSE [% peak] | MAE [Nm] |
|---|---|---|---|
| MLP | 3.7716 | 9.429 | 2.5661 |
| GRU | 3.3080 | 8.270 | 2.3743 |
| ENSEMBLE | 3.2225 | 8.056 | 2.2346 |
