## Evaluation Results

## v1 = [torDes, posDes, velDes, posAct, posErr, velErr, velAct, accelAct, i, torEst]

## Evaluation Results
                                                                                                                    | PLC  | Accel  |
| Date       | Model      | RMSE    | MAE    | Max Err. | Ep. | Val MSE  | Main/Crashes/Other | tStep/TMS/PMS/PLC   | vMax | Smooth | Scaler   | Excluded Features    | Hyperparameters                      |
|------------|------------|---------|--------|----------|-----|----------|--------------------|---------------------|------|--------|----------|----------------------|--------------------------------------|
| 4-27 16:54 | WH         | 13.7197 | 4.3576 | 221.5468 | 24  | 0.009226 | True/False/False   | True/True/True/True | 124  | True   | power    | i2t, torKdEst, kd, t | 8,32,3,True                          |
| 4-28 10:44 | MLP        | 13.9573 | 4.5603 | 229.0313 | 14  | 0.008893 | True/False/False   | True/True/True/True | 124  | True   | power    | i2t, torKdEst, kd, t | 64,4                                 |
| 4-28 11:41 | MLP        | 13.8131 | 4.5519 | 223.1466 | 28  | 0.008542 | True/False/False   | True/True/True/True | 124  | True   | power    | i2t, torKdEst, kd, t | 32,3                                 |
| 4-28 13:13 | MLP        | 13.8416 | 4.5922 | 223.4447 | 28  | 0.009205 | True/False/False   | True/True/True/True | 124  | True   | power    | i2t, torKdEst, kd, t | 32,3                                 |
## Removed trailing time steps
| 4-28 13:26 | MLP        | 13.7795 | 4.2720 | 220.6429 | 73  | 0.007720 | True/False/False   | True/True/True/True | 60   | True   | power    | i2t, torKdEst, kd, t | 32,3                                 | 
| 4-28 15:06 | WH         | 3.5302  | 2.3999 | 32.5896  | 16  | 0.008646 | True/False/False   | True/True/True/True | 60   | True   | standard | i2t, torKdEst, kd, t | 8,32,3,True                          |
| 4-28 15:10 | GRU        | 3.6046  | 2.2216 | 31.7335  | 28  | 0.006306 | True/False/False   | True/True/True/True | 60   | True   | standard | i2t, torKdEst, kd, t | 32,3                                 | 
| 4-28 15:16 | MLP        | 3.8701  | 2.4674 | 32.6455  | 26  | 0.007882 | True/False/False   | True/True/True/True | 60   | True   | standard | i2t, torKdEst, kd, t | 32,3                                 | 
| 4-28 15:20 | MLP/GRU/WH | 3.3580  | 2.1339 |  31.4067 | --  | -------- | True/False/False   | True/True/True/True | 60   | True   | standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32, 3)/WH(8,32,3,True) |
| 4-28 15:20 | WH/GRU     | 3.3247  | 2.1376 |  30.9494 | --  | -------- | True/False/False   | True/True/True/True | 60   | True   | standard | i2t, torKdEst, kd, t | WH(8,32,3,True)/GRU(32, 3)           |
| 4-28 15:21 | WH/MLP     | 3.4519  | 2.2616 |  32.4528 | --  | -------- | True/False/False   | True/True/True/True | 60   | True   | standard | i2t, torKdEst, kd, t | WH(8,32,3,True)/MLP(32,3)            |
| 4-28 15:21 | MLP/GRU    | 3.5371  | 2.1788 |  31.1154 | --  | -------- | True/False/False   | True/True/True/True | 60   | True   | standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32, 3)                 |
| 4-28 15:32 | MLP        | 3.8701  | 2.4674 |  32.6455 | 26  | 0.007882 | True/False/False   | True/True/True/True | True   | standard | i2t, torKdEst, kd, t | 32,3 |
