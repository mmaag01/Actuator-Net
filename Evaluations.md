## Evaluation Results

## v1 = [torDes, posDes, velDes, posAct, posErr, velErr, velAct, accelAct, i, torEst]

## Best Singular 
| Date       | Model      | RMSE    | MAE    | Max Err. | Ep. | Val MSE  | Main/Crashes/Other | tStep/TMS/PMS/PLC   | Smooth | Scaler     | Excluded Features    | Hyperparameters |
|------------|------------|---------|--------|----------|-----|----------|--------------------|---------------------|--------|------------|----------------------|-----------------|
| 29/4 16:34 | GRU        | 3.3396  | 2.0270 | 33.6138  | 45  | 0.006074 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 32,3            |
| 28/4 15:06 | WH         | 3.5302  | 2.3999 | 32.5896  | 16  | 0.008646 | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | 8,32,3,True     |
| 29/4 12:55 | MLP        | 3.5355  | 2.1459 | 36.8322  | 119 | 0.006843 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 32,3            |
| 29/4 17:27 | MLP/GRU/WH | 3.1441  | 1.9785 | 27.8601  | --- | -------- | True/False/False   | True/True/True/True | True   | minmax/minmax/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,3)/WH(8,32,3,True) |
| 29/4 17:14 | MLP/GRU    | 3.2960  | 1.9835 | 32.5603  | --- | -------- | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,3)                 |
| 29/4 17:26 | GRU/WH     | 3.1593  | 2.0499 | 25.8488  | --- | -------- | True/False/False   | True/True/True/True | True   | minmax/standard | i2t, torKdEst, kd, t | GRU(32,3)/WH(8,32,3,True)           |

## Best Ensembles
| 29/4 17:27 | MLP/GRU/WH | 3.1441  | 1.9785 | 27.8601  | --- | -------- | True/False/False   | ------------------- | ------ | ---------- | -------------------- | --------------- |
                      MLP | 3.5355  | 2.1459 | 36.8322  | 119 | 0.006843 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 32,3            |
                      GRU | 3.3396  | 2.0270 | 33.6138  | 45  | 0.006074 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 32,3            |
                       WH | 3.5302  | 2.3999 | 32.5896  | 16  | 0.008646 | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | 8,32,3,True     |
| 29/4 17:26 | GRU/WH     | 3.1593  | 2.0499 | 25.8488  | --- | -------- | True/False/False   | ------------------- | ------ | ---------- | -------------------- | --------------- |
                      GRU | 3.3396  | 2.0270 | 33.6138  | 45  | 0.006074 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 32,3            |
                       WH | 3.5302  | 2.3999 | 32.5896  | 16  | 0.008646 | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | 8,32,3,True     |
| 29/4 17:48 | MLP/WH     | 3.2291  | 2.0823 | 28.6700  | --  | -------- | True/False/False   | ------------------- | ------ | ---------- | -------------------- | --------------- |
                      MLP | 3.5355  | 2.1459 | 36.8322  | 119 | 0.006843 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 32,3            |
                       WH | 3.5302  | 2.3999 | 32.5896  | 16  | 0.008646 | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | 8,32,3,True     |
| 29/4 17:14 | MLP/GRU    | 3.2960  | 1.9835 | 32.5603  | --- | -------- | True/False/False   | ------------------- | ------ | ---------- | -------------------- | --------------- |
                      MLP | 3.5355  | 2.1459 | 36.8322  | 119 | 0.006843 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 32,3            |
                      GRU | 3.3396  | 2.0270 | 33.6138  | 45  | 0.006074 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 32,3            |


## Evaluation Results
                                                                                                                    | Accel  |
| Date       | Model      | RMSE    | MAE    | Max Err. | Ep. | Val MSE  | Main/Crashes/Other | tStep/TMS/PMS/PLC   | Smooth | Scaler     | Excluded Features    | Hyperparameters                     |
|------------|------------|---------|--------|----------|-----|----------|--------------------|---------------------|--------|------------|----------------------|-------------------------------------|
| 27/4 16:54 | WH         | 13.7197 | 4.3576 | 221.5468 | 24  | 0.009226 | True/False/False   | True/True/True/True | True   | power      | i2t, torKdEst, kd, t | 8,32,3,True                         |
| 28/4 10:44 | MLP        | 13.9573 | 4.5603 | 229.0313 | 14  | 0.008893 | True/False/False   | True/True/True/True | True   | power      | i2t, torKdEst, kd, t | 64,4                                |
| 28/4 11:41 | MLP        | 13.8131 | 4.5519 | 223.1466 | 28  | 0.008542 | True/False/False   | True/True/True/True | True   | power      | i2t, torKdEst, kd, t | 32,3                                |
| 28/4 13:13 | MLP        | 13.8416 | 4.5922 | 223.4447 | 28  | 0.009205 | True/False/False   | True/True/True/True | True   | power      | i2t, torKdEst, kd, t | 32,3                                |
| 28/4 16:33 | MLP        | 13.9229 | 4.4022 | 225.6873 | 31  | 0.008353 | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | 32,3                                |
| 28/4 16:46 | MLP        | 13.7795 | 4.2720 | 220.6429 | 73  | 0.007720 | True/False/False   | True/True/True/True | True   | power      | i2t, torKdEst, kd, t | 32,3                                |
## Removed trailing 
| 28/4 15:06 | WH         | 3.5302  | 2.3999 | 32.5896  | 16  | 0.008646 | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | 8,32,3,True                         |
| 28/4 15:10 | GRU        | 3.6046  | 2.2216 | 31.7335  | 28  | 0.006306 | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | 32,3                                | 
| 28/4 15:16 | MLP        | 3.8701  | 2.4674 | 32.6455  | 26  | 0.007882 | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | 32,3                                | 
| 28/4 15:20 | MLP/GRU/WH | 3.3580  | 2.1339 | 31.4067  | --- | -------- | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,3)/WH(8,32,3,True) |
| 28/4 15:20 | WH/GRU     | 3.3247  | 2.1376 | 30.9494  | --- | -------- | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | WH(8,32,3,True)/GRU(32,3)           |
| 28/4 15:21 | WH/MLP     | 3.4519  | 2.2616 | 32.4528  | --- | -------- | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | WH(8,32,3,True)/MLP(32,3)           |
| 28/4 15:21 | MLP/GRU    | 3.5371  | 2.1788 | 31.1154  | --- | -------- | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,3)                 |
| 28/4 15:32 | MLP        | 3.8701  | 2.4674 | 32.6455  | 26  | 0.007882 | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | 32,3                                |
| 29/4 11:52 | MLP        | 4.1269  | 2.5837 | 35.0428  | 48  | 0.007608 | True/False/False   | True/True/True/True | True   | power      | i2t, torKdEst, kd, t | 32,3                                |
| 29/4 12:55 | MLP        | 3.5355  | 2.1459 | 36.8322  | 119 | 0.006843 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 32,3                                |
| 29/4 12:58 | MLP        | 10.1853 | 6.8640 | 78.8270  | 21  | 0.061165 | True/False/False   | True/True/True/True | True   | robust     | i2t, torKdEst, kd, t | 32,3                                |
| 29/4 13:02 | MLP        | 6.0543  | 3.4126 | 43.0099  | 29  | 0.016407 | True/False/False   | True/True/True/True | True   | quantile   | i2t, torKdEst, kd, t | 32,3                                |
| 29/4 13:05 | MLP        | 6.0160  | 4.1845 | 41.7010  | 16  | 0.024919 | True/False/False   | True/True/True/True | True   | polynomial | i2t, torKdEst, kd, t | 32,3                                |
| 29/4 14:34 | WH         | 3.6652  | 2.5454 | 20.8883  | 30  | 0.009300 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 8,32,3,True                         |
| 29/4 14:59 | WH         | 3.5302  | 2.3999 | 32.5896  | 16  | 0.008646 | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | 8,32,3,True                         |
| 29/4 15:54 | MLP        | 3.5355  | 2.1459 | 36.8322  | 119 | 0.006843 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 32,3                                |
| 29/4 16:04 | MLP/WH     | 3.2291  | 2.0823 | 28.6700  | --- | -------- | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | MLP(32,3)/WH(8,32,3,True)           |
| 29/4 16:34 | GRU        | 3.3396  | 2.0270 | 33.6138  | 45  | 0.006074 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 32,3                                |
| 29/4 16:37 | GRU        | 3.8081  | 2.3917 | 42.9521  | 24  | 0.008202 | True/False/False   | True/True/True/True | True   | robust     | i2t, torKdEst, kd, t | 32,3                                |
| 29/4 16:45 | GRU        | 3.5056  | 2.1097 | 41.9127  | 64  | 0.007191 | True/False/False   | True/True/True/True | True   | quantile   | i2t, torKdEst, kd, t | 32,3                                |
| 29/4 16:49 | GRU        | 3.4300  | 2.1072 | 35.0712  | 31  | 0.006224 | True/False/False   | True/True/True/True | True   | power      | i2t, torKdEst, kd, t | 32,3                                |
| 29/4 16:52 | GRU        | 4.9534  | 3.0100 | 57.5526  | 12  | 0.010545 | True/False/False   | True/True/True/True | True   | polynomial | i2t, torKdEst, kd, t | 32,3                                |
| 29/4 17:14 | MLP/GRU    | 3.2960  | 1.9835 | 32.5603  | --- | -------- | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,3)                 |
| 29/4 17:20 | WH         | 3.6652  | 2.5454 | 20.8883  | 30  | 0.009300 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 8,32,3,True                         |
| 29/4 17:24 | MLP/WH     | 3.2649  | 2.1437 | 27.6555  | --- | -------- | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | MLP(32,3)/WH(8,32,3,True)           |
| 29/4 17:26 | GRU/WH     | 3.1968  | 2.1062 | 26.2956  | --- | -------- | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | GRU(32,3)/WH(8,32,3,True)           |
| 29/4 17:26 | GRU/WH     | 3.1593  | 2.0499 | 25.8488  | --- | -------- | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | GRU(32,3)/WH(8,32,3,True)           |
| 29/4 17:27 | MLP/GRU/WH | 3.1441  | 1.9785 | 27.8601  | --- | -------- | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,3)/WH(8,32,3,True) |
| 29/4 17:41 | GRU        | 3.5553  | 2.0991 | 44.3019  | 45  | 0.006569 | True/False/False   | True/True/True/True | True   | minmax     | i2t, torKdEst, kd, t | 64,4                                |
| 29/4 17:48 | MLP/WH     | 3.2291  | 2.0823 | 28.6700  | --- | -------- | True/False/False   | True/True/True/True | True   | minmax/std | i2t, torKdEst, kd, t | MLP(32,3)/WH(8,32,2,True)           |
| 29/4 18:00 | WH         | 3.5943  | 2.4393 | 32.4846  | 15  | 0.008725 | True/False/False   | True/True/True/True | True   | standard   | i2t, torKdEst, kd, t | 8,20,2,True                         |
| 30/4 09:25 | WH         | 3.8181  | 2.5144 | 41.0165  | 24  | 0.009027 | True/False/False   | True/True/True/True | True   | robust     | i2t, torKdEst, kd, t | 8,20,2,True                         |
