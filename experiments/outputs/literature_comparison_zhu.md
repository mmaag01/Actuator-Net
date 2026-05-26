# Literature Comparison — zhu

- Peak torque (Nm): **89.9**
- Loaded profiles:  tStep, PMS, PLC, TMS
- Filter:           |posDes| ≤ 1000000 rad AND |accelAct| ≤ 1400000000.0 rad/s²

RMSE values in Nm. `% peak` = 100 × RMSE / peak_torque.

## Mode: evaluate (existing best models on filtered subset)

- N target samples passing filter: **72,879** of 72,879

| Model | Filtered RMSE [Nm] | Filtered RMSE [% peak] | MAE [Nm] |
|---|---|---|---|
| MLP | 3.3357 | 3.710 | 2.2089 |
| GRU | 3.7384 | 4.158 | 2.5041 |
| WH | 3.2442 | 3.609 | 2.1642 |
| ENSEMBLE | 3.0958 | 3.444 | 2.0701 |
