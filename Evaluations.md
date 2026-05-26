## Evaluation Results

## v1 = [torDes, posDes, velDes, posAct, posErr, velErr, velAct, accelAct, i, torEst]
## scalers: rob = robust, mm = minmax, std = standard, pow = power, quant = quantile, pol = polynomial
## Hyperparameters: GRU = Hidden Size, Layers   MLP = Hidden Size, Layers   WH = Channels, Nom. and Den. Order, Hidden Layers, Stable Poles

## Best Singular 
| Date       | Model      | RMSE    | MAE    | Max Err. | Ep. | Val MSE  | Dur.  | Main/Crashes/Other | tStep/TMS/PMS/PLC   | Smooth | Scaler | Excluded Features    | Hyperparams |
|------------|------------|---------|--------|----------|-----|----------|-------|--------------------|---------------------|--------|------- |----------------------|-------------|
**| 30/4 10:29 | WH         | 3.3112  | 2.1106 | 34.2077  | 100 | 0.006896 | N/A   | True/False/False   | True/True/True/True | True   | rob    | i2t, torKdEst, kd, t | 8,32,3,True |**
**| 30/4 11:43 | GRU        | 3.3370  | 1.9895 | 44.1253  | 50  | 0.006417 | N/A   | True/False/False   | True/True/True/True | True   | mm     | i2t, torKdEst, kd, t | 32,4        |**
**| 29/4 12:55 | MLP        | 3.5355  | 2.1459 | 36.8322  | 119 | 0.006843 | N/A   | True/False/False   | True/True/True/True | True   | mm     | i2t, torKdEst, kd, t | 32,3        |**

*| 10/5 18:24 | GRU        | 3.0979  | 1.8112 | 78.4778  | 42  | 0.006711 | 716.3 | True/True/True     | True/True/True/True | True   | mm     | i2t, torKdEst, kd, t | 32,4        |*
*| 10/5 18:12 | MLP        | 3.3791  | 1.9468 | 83.1306  | 46  | 0.008513 | 614.7 | True/True/True     | True/True/True/True | True   | mm     | i2t, torKdEst, kd, t | 32,3        |*
*| 10/5 20:28 | WH         | 3.3051  | 2.1137 | 89.3649  | 51  | 0.009566 | 4555  | True/True/True     | True/True/True/True | True   | rob    | i2t, torKdEst, kd, t | 8,32,True   |* patience 30
*| 11/5 00:06 | WH         | 3.1543  | 1.9317 | 102.3656 | 191 | 0.008696 | 12388 | True/True/True     | True/True/True/True | True   | std    | i2t, torKdEst, kd, t | 8,32,True   |*

| 10/5 19:42 | **WH**         | 3.0301  | 1.8680 | 76.0849  | 100 | 0.006896 | N/A   | True/True/True   | True/True/True/False | True   | robust | i2t, torKdEst, kd, t | 8,32,2,True |
| 10/5 20:32 | *WH*         | 3.1793  | 1.9903 | 89.3649  | 51  | 0.009566 | N/A   | True/True/True   | True/True/True/False | True   | robust | i2t, torKdEst, kd, t | 8,32,2,True   | patience 30
| 11/5 11:26 | *WH*         | 3.0104  | 1.7894 | 102.3656  | 191 | 0.008696 | N/A   | True/True/True   | True/True/True/False | True   | standard | i2t, torKdEst, kd, t | 8,32,2,True  |

| 10/5 19:31 | *GRU*        | 2.8374  | 1.6138 | 78.4778  | 42  | 0.006711 | N/A   | True/True/True   | True/True/True/False | True   | minmax | i2t, torKdEst, kd, t | 32,4          |
| 10/5 19:31 | *MLP*        | 3.1365  | 1.7395 | 83.1306  | 46  | 0.008513 | N/A   | True/True/True   | True/True/True/False | True   | minmax | i2t, torKdEst, kd, t | 32,3          |

## Best Ensembles
| 29/4 17:27 | **MLP/GRU**/WH   | 3.1441  | 1.9785 | 27.8601  |
|            |             WH   | 3.5302  | 2.3999 | 32.5896  | 16  | 0.008646 | N/A   | True/False/False   | True/True/True/True | True   | std    | i2t, torKdEst, kd, t | 8,32,3,True |
| 30/4 11:24 | **GRU/WH**       | 3.1467  | 1.9425 | 31.0042  |
| 30/4 11:27 | **MLP/WH**       | 3.2189  | 1.9867 | 32.7972  |
| 29/4 17:14 | **MLP/GRU**      | 3.2960  | 1.9835 | 32.5603  |
| 10/5 19:10 | *MLP/GRU/WH*     | 3.0136  | 1.7939 | 83.4575  |
| 10/5 19:10 | *MLP/WH*         | 3.1789  | 1.9299 | 85.9474  |
| 10/5 19:11 | *GRU*/*WH*       | 3.0076  | 1.8629 | 85.0509  |
| 10/5 20:33 | *GRU/WH*         | 2.9751  | 1.8210 | 83.9213  | wh patience 30
| 10/5 20:34 | *GRU/WH/MLP*     | 2.9976  | 1.7691 | 82.7045  | wh patience 30
| 10/5 19:16 | *GRU*/**WH**     | 2.9566  | 1.7713 | 77.2757  |
| 10/5 19:16 | *MLP/GRU*/**WH** | 2.9809  | 1.7385 | 78.2741  |



## Evaluation Results

**MLP**
| Date       | Model      | RMSE    | MAE    | Max Err. | Ep. | Val MSE  | Dur.  | Main/Crashes/Other | tStep/TMS/PMS/PLC   | Smooth | Scaler | Excluded Features    | Hyperparams |
|------------|------------|---------|--------|----------|-----|----------|-------|--------------------|---------------------|--------|------- |----------------------|-------------|
| 28/4 10:44 | MLP        | 13.9573 | 4.5603 | 229.0313 | 14  | 0.008893 | N/A   | True/False/False   | True/True/True/True | True   | pow    | i2t, torKdEst, kd, t | 64,4        |
| 28/4 16:33 | MLP        | 13.9229 | 4.4022 | 225.6873 | 31  | 0.008353 | N/A   | True/False/False   | True/True/True/True | True   | std    | i2t, torKdEst, kd, t | 32,3        |
| 28/4 16:46 | MLP        | 13.7795 | 4.2720 | 220.6429 | 73  | 0.007720 | N/A   | True/False/False   | True/True/True/True | True   | pow    | i2t, torKdEst, kd, t | 32,3        |

| 28/4 15:16 | MLP        | 3.8701  | 2.4674 | 32.6455  | 26  | 0.007882 | N/A   | True/False/False   | True/True/True/True | True   | std    | i2t, torKdEst, kd, t | 32,3        | 
| 29/4 11:52 | MLP        | 4.1269  | 2.5837 | 35.0428  | 48  | 0.007608 | N/A   | True/False/False   | True/True/True/True | True   | pow    | i2t, torKdEst, kd, t | 32,3        |
| 29/4 12:58 | MLP        | 10.1853 | 6.8640 | 78.8270  | 21  | 0.061165 | N/A   | True/False/False   | True/True/True/True | True   | rob    | i2t, torKdEst, kd, t | 32,3        |
| 29/4 13:02 | MLP        | 6.0543  | 3.4126 | 43.0099  | 29  | 0.016407 | N/A   | True/False/False   | True/True/True/True | True   | quant  | i2t, torKdEst, kd, t | 32,3        |
| 29/4 13:05 | MLP        | 6.0160  | 4.1845 | 41.7010  | 16  | 0.024919 | N/A   | True/False/False   | True/True/True/True | True   | pol    | i2t, torKdEst, kd, t | 32,3        |
| 29/4 12:55 | MLP        | 3.5355  | 2.1459 | 36.8322  | 119 | 0.006843 | N/A   | True/False/False   | True/True/True/True | True   | mm     | i2t, torKdEst, kd, t | 32,3        |

| 30/4 11:45 | MLP        | 3.7117  | 2.2628 | 24.8592  | 75  | 0.007104 | N/A   | True/False/False   | True/True/True/True | True   | mm     | i2t, torKdEst, kd, t | 32,4        |
| 30/4 12:05 | MLP        | 3.5938  | 2.2681 | 29.5240  | 40  | 0.007245 | N/A   | True/False/False   | True/True/True/True | True   | mm     | i2t, torKdEst, kd, t | 64,3        |
| 30/4 13:53 | MLP        | 3.6577  | 2.4950 | 26.5630  | 12  | 0.009647 | N/A   | True/False/False   | True/True/True/True | True   | mm     | i2t, torKdEst, kd, t | 32,3        |
| 10/5 18:12 | MLP        | 3.3791  | 1.9468 | 83.1306  | 46  | 0.008513 | 614.7 | True/True/True     | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,3        |
| 10/5 19:22 | *MLP*      | 3.7366  | 2.2371 | 30.9853  | 46  | 0.008513 | N/A   | True/False/False   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,3        |
| 10/5 19:31 | *MLP*      | 3.1365  | 1.7395 | 83.1306  | 46  | 0.008513 | N/A   | True/True/True     | True/True/True/False | True  | minmax | i2t, torKdEst, kd, t | 32,3        |

**GRU**
| Date       | Model      | RMSE    | MAE    | Max Err. | Ep. | Val MSE  | Dur.  | Main/Crashes/Other | tStep/TMS/PMS/PLC   | Smooth | Scaler | Excluded Features    | Hyperparams |
|------------|------------|---------|--------|----------|-----|----------|-------|--------------------|---------------------|--------|------- |----------------------|-------------|
| 28/4 15:10 | GRU        | 3.6046  | 2.2216 | 31.7335  | 28  | 0.006306 | N/A   | True/False/False   | True/True/True/True | True   | std    | i2t, torKdEst, kd, t | 32,3        | 
| 29/4 16:37 | GRU        | 3.8081  | 2.3917 | 42.9521  | 24  | 0.008202 | N/A   | True/False/False   | True/True/True/True | True   | rob    | i2t, torKdEst, kd, t | 32,3        |
| 29/4 16:45 | GRU        | 3.5056  | 2.1097 | 41.9127  | 64  | 0.007191 | N/A   | True/False/False   | True/True/True/True | True   | quant  | i2t, torKdEst, kd, t | 32,3        |
| 29/4 16:49 | GRU        | 3.4300  | 2.1072 | 35.0712  | 31  | 0.006224 | N/A   | True/False/False   | True/True/True/True | True   | pow    | i2t, torKdEst, kd, t | 32,3        |
| 29/4 16:52 | GRU        | 4.9534  | 3.0100 | 57.5526  | 12  | 0.010545 | N/A   | True/False/False   | True/True/True/True | True   | pol    | i2t, torKdEst, kd, t | 32,3        |
| 29/4 16:34 | GRU        | 3.3396  | 2.0270 | 33.6138  | 45  | 0.006074 | N/A   | True/False/False   | True/True/True/True | True   | mm     | i2t, torKdEst, kd, t | 32,3        |

| 29/4 17:41 | GRU        | 3.5553  | 2.0991 | 44.3019  | 45  | 0.006569 | N/A   | True/False/False   | True/True/True/True | True   | mm     | i2t, torKdEst, kd, t | 64,4        |
| 30/4 11:43 | GRU        | 3.3370  | 1.9895 | 44.1253  | 50  | 0.006417 | N/A   | True/False/False   | True/True/True/True | True   | mm     | i2t, torKdEst, kd, t | 32,4        |
| 30/4 13:50 | GRU        | 3.4015  | 1.9287 | 38.6470  | 47  | 0.006576 | N/A   | True/False/False   | True/True/True/True | True   | mm     | i2t, torKdEst, kd, t | 32,4        |
| 10/5 17:11 | GRU        | 3.4364  | 2.0339 | 38.6989  | 50  | 0.006253 | 424.3 | True/False/False   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,4        | ## GRAD_CLIP_NORM = 0.5
| 10/5 17:28 | GRU        | 3.3420  | 2.0261 | 39.4179  | 51  | 0.006143 | 424.4 | True/False/False   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,4        | ## GRAD_CLIP_NORM = 1.5

**dynoNet (WH)**
| Date       | Model      | RMSE    | MAE    | Max Err. | Ep. | Val MSE  | Dur.  | Main/Crashes/Other | tStep/TMS/PMS/PLC    | Smooth | Scaler | Excluded Features    | Hyperparams |
|------------|------------|---------|--------|----------|-----|----------|-------|--------------------|----------------------|--------|------- |----------------------|-------------|
| 29/4 18:00 | WH         | 3.5943  | 2.4393 | 32.4846  | 15  | 0.008725 | N/A   | True/False/False   | True/True/True/True  | True   | std    | i2t, torKdEst, kd, t | 8,20,True  |
| 28/4 15:06 | WH         | 3.5302  | 2.3999 | 32.5896  | 16  | 0.008646 | N/A   | True/False/False   | True/True/True/True  | True   | std    | i2t, torKdEst, kd, t | 8,32,True  |
| 29/4 14:34 | WH         | 3.6652  | 2.5454 | 20.8883  | 30  | 0.009300 | N/A   | True/False/False   | True/True/True/True  | True   | mm     | i2t, torKdEst, kd, t | 8,32,True  |
| 30/4 10:43 | WH         | 28.1285 | 19.1397| 108.7989 | 12  | 0.314678 | N/A   | True/False/False   | True/True/True/True  | True   | quant  | i2t, torKdEst, kd, t | 8,32,True  |
| 30/4 10:59 | WH         | 3.5549  | 2.4128 | 33.0939  | 16  | 0.008639 | N/A   | True/False/False   | True/True/True/True  | True   | pow    | i2t, torKdEst, kd, t | 8,32,True  |
| 30/4 12:42 | WH         | 4.1540  | 2.6117 | 48.1904  | 27  | 0.008777 | N/A   | True/False/False   | True/True/True/True  | True   | poly   | i2t, torKdEst, kd, t | 8,32,True  |
| 30/4 10:29 | WH         | 3.3112  | 2.1106 | 34.2077  | 100 | 0.006896 | N/A   | True/False/False   | True/True/True/True  | True   | rob    | i2t, torKdEst, kd, t | 8,32,True  |
| 30/4 11:42 | WH         | 3.4567  | 2.2631 | 30.2748  | 63  | 0.007693 | N/A   | True/False/False   | True/True/True/True  | True   | rob    | i2t, torKdEst, kd, t | 10,32,True |
| 04/5 12:02 | WH         | 3.6838  | 2.4203 | 37.2915  | 47  | 0.008779 | N/A   | True/False/False   | True/True/True/True  | True   | rob    | i2t, torKdEst, kd, t | 6,32,True  |
| 08/5 15:36 | WH         | 28.1285 | 19.1397| 108.7989 | 12  | 0.314678 | N/A   | True/False/False   | True/True/True/True  | True   | quant  | i2t, torKdEst, kd, t | 8,32,True  |
| 08/5 18:19 | WH         | 3.3112  | 2.1106 | 34.2077  | 100 | 0.006896 | N/A   | True/False/False   | True/True/True/True  | True   | rob    | i2t, torKdEst, kd, t | 8,32,True  |
| 10/5 19:25 | WH         | 3.1805  | 2.0001 | 76.0849  | 100 | 0.006896 | N/A   | True/True/True     | True/True/True/True  | True   | rob    | i2t, torKdEst, kd, t | 8,32,True  |
| 10/5 19:42 | WH         | 3.0301  | 1.8680 | 76.0849  | 100 | 0.006896 | N/A   | True/True/True     | True/True/True/False | True   | rob    | i2t, torKdEst, kd, t | 8,32,True  |
| 10/5 20:28 | WH         | 3.3051  | 2.1137 | 89.3649  | 51  | 0.009566 | N/A   | True/True/True     | True/True/True/True  | True   | rob    | i2t, torKdEst, kd, t | 8,32,True  |
| 10/5 20:32 | WH         | 3.1793  | 1.9903 | 89.3649  | 51  | 0.009566 | N/A   | True/True/True     | True/True/True/False | True   | rob    | i2t, torKdEst, kd, t | 8,32,True  |

**Ensembles**
| Date       | Model      | RMSE    | MAE    | Max Err. | Ep. | Val MSE  | Main/Crashes/Other | tStep/TMS/PMS/PLC   | Smooth | Scaler      | Excluded Features    | Hyperparameters                     |
|------------|------------|---------|--------|----------|-----|----------|--------------------|---------------------|--------|-------------|----------------------|-------------------------------------|
| 28/4 15:20 | MLP/GRU/WH | 3.3580  | 2.1339 | 31.4067  | --- | -------- | True/False/False   | True/True/True/True | True   | std         | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,3)/WH(8,32,3,True) |
| 28/4 15:20 | WH/GRU     | 3.3247  | 2.1376 | 30.9494  | --- | -------- | True/False/False   | True/True/True/True | True   | std         | i2t, torKdEst, kd, t | WH(8,32,3,True)/GRU(32,3)           |
| 28/4 15:21 | WH/MLP     | 3.4519  | 2.2616 | 32.4528  | --- | -------- | True/False/False   | True/True/True/True | True   | std         | i2t, torKdEst, kd, t | WH(8,32,3,True)/MLP(32,3)           |
| 28/4 15:21 | MLP/GRU    | 3.5371  | 2.1788 | 31.1154  | --- | -------- | True/False/False   | True/True/True/True | True   | std         | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,3)                 |
| 29/4 16:04 | MLP/WH     | 3.2291  | 2.0823 | 28.6700  | --- | -------- | True/False/False   | True/True/True/True | True   | mm          | i2t, torKdEst, kd, t | MLP(32,3)/WH(8,32,3,True)           |
| 29/4 17:14 | MLP/GRU    | 3.2960  | 1.9835 | 32.5603  | --- | -------- | True/False/False   | True/True/True/True | True   | mm          | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,3)                 |
| 29/4 17:24 | MLP/WH     | 3.2649  | 2.1437 | 27.6555  | --- | -------- | True/False/False   | True/True/True/True | True   | mm          | i2t, torKdEst, kd, t | MLP(32,3)/WH(8,32,3,True)           |
| 29/4 17:26 | GRU/WH     | 3.1968  | 2.1062 | 26.2956  | --- | -------- | True/False/False   | True/True/True/True | True   | mm          | i2t, torKdEst, kd, t | GRU(32,3)/WH(8,32,3,True)           |
| 29/4 17:26 | GRU/WH     | 3.1593  | 2.0499 | 25.8488  | --- | -------- | True/False/False   | True/True/True/True | True   | mm          | i2t, torKdEst, kd, t | GRU(32,3)/WH(8,32,3,True)           |
| 29/4 17:27 | MLP/GRU/WH | 3.1441  | 1.9785 | 27.8601  | --- | -------- | True/False/False   | True/True/True/True | True   | mm/mm/std   | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,3)/WH(8,32,3,True) |
| 29/4 17:48 | MLP/WH     | 3.2291  | 2.0823 | 28.6700  | --- | -------- | True/False/False   | True/True/True/True | True   | mm/std      | i2t, torKdEst, kd, t | MLP(32,3)/WH(8,32,2,True)           |
| 30/4 11:24 | GRU/WH     | 3.1467  | 1.9425 | 31.0042  | --- | -------- | True/False/False   | True/True/True/True | True   | mm/rob      | i2t, torKdEst, kd, t | GRU(32,3,0.0)/WH(8,32,3,True)       |
| 30/4 11:27 | MLP/WH     | 3.2189  | 1.9867 | 32.7972  | --- | -------- | True/False/False   | True/True/True/True | True   | mm/rob      | i2t, torKdEst, kd, t | MLP(32,3)/WH(8,32,3,True)           |
| 30/4 11:28 | MLP/GRU/WH | 3.1604  | 1.9277 | 31.1317  | --- | -------- | True/False/False   | True/True/True/True | True   | mm/mm/rob   | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,3)/WH(8,32,3,True) |
| 10/5 19:09 | MLP/GRU    | 3.0687  | 1.7442 | 79.3743  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | mm/mm | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,4)                 |


| 10/5 19:27 | *GRU*        | 3.2984  | 1.9754 | 37.5169  | 42  | 0.006711 | N/A   | True/False/False   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,4                           |
| 10/5 19:31 | *GRU*        | 2.8374  | 1.6138 | 78.4778  | 42  | 0.006711 | N/A   | True/True/True   | True/True/True/False | True   | minmax | i2t, torKdEst, kd, t | 32,4                            |
| 11/5 14:02 | MLP        | 3.4896  | 2.2736 | 77.3258  | 44  | 0.010741 | N/A   | True/True/True   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,3                               |
| 11/5 14:55 | WH         | 3.1412  | 1.9345 | 101.6348  | 216 | 0.008644 | 14582 | True/True/True   | True/True/True/True | True   | standard | i2t, torKdEst, kd, t | 8,32,2,True                     |
| 11/5 14:59 | WH         | 3.3132  | 2.0714 | 30.4920  | 216 | 0.008644 | N/A   | True/False/False   | True/True/True/True | True   | standard | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 11/5 15:08 | MLP        | 2.9494  | 1.6212 | 80.4829  | 149 | 0.006533 | N/A   | True/True/True   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,3                                | #cmdErrs
| 11/5 15:08 | MLP        | 3.4248  | 2.0387 | 32.9640  | 149 | 0.006533 | N/A   | True/False/False   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,3                                |
| 11/5 15:10 | MLP        | 4.6106  | 3.3637 | 32.9640  | 149 | 0.006533 | N/A   | True/True/True   | False/False/False/True | True   | minmax | i2t, torKdEst, kd, t | 32,3                                |
| 11/5 15:10 | MLP        | 2.6879  | 1.9242 | 16.4784  | 149 | 0.006533 | N/A   | True/True/True   | False/False/True/False | True   | minmax | i2t, torKdEst, kd, t | 32,3                                |
| 11/5 15:10 | MLP        | 3.9478  | 2.5805 | 80.4829  | 149 | 0.006533 | N/A   | True/True/True   | False/True/False/False | True   | minmax | i2t, torKdEst, kd, t | 32,3                                |
| 11/5 15:11 | MLP        | 0.3916  | 0.2704 | 3.5812  | 149 | 0.006533 | N/A   | True/True/True   | True/False/False/False | True   | minmax | i2t, torKdEst, kd, t | 32,3                                |
| 11/5 15:11 | MLP        | 0.3864  | 0.2651 | 3.5812  | 149 | 0.006533 | N/A   | True/True/True   | True/False/False/False | True   | minmax | i2t, torKdEst, kd, t | 32,3                                | #cmdErrs
| 11/5 15:42 | GRU        | 2.9685  | 1.6402 | 86.8660  | 63  | 0.006713 | N/A   | True/True/True   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,4                                |
| 11/5 15:44 | MLP        | 3.0460  | 1.6758 | 77.5856  | 101 | 0.006996 | N/A   | True/True/True   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,3                                |
| 11/5 15:49 | WH         | 3.5790  | 2.4036 | 34.5885  | 27  | 0.008615 | N/A   | True/False/False   | True/True/True/True | True   | standard | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 11/5 18:03 | GRU        | 2.9835  | 1.6343 | 90.3525  | 40  | 0.006853 | N/A   | True/True/True   | True/True/True/True | True   | std | i2t, torKdEst, kd, t | 32,4                                |
| 11/5 18:03 | MLP        | 2.9353  | 1.7335 | 59.3820  | 58  | 0.007098 | N/A   | True/True/True   | True/True/True/True | True   | std | i2t, torKdEst, kd, t | 32,3                                |
| 11/5 18:11 | MLP        | 3.4343  | 2.2914 | 76.1522  | 13  | 0.011462 | N/A   | True/True/True   | True/True/True/True | True   | mm | i2t, torKdEst, kd, t | 32,3                                |
| 11/5 18:25 | GRU        | 2.8953  | 1.6491 | 82.7325  | 55  | 0.006195 | N/A   | True/True/True   | True/True/True/True | True   | mm | i2t, torKdEst, kd, t | 32,4                                |
| 11/5 18:28 | MLP        | 5.1104  | 2.9093 | 81.6128  | 52  | 0.020680 | N/A   | True/True/True   | True/True/True/True | True   | rob | i2t, torKdEst, kd, t | 32,3                                |
| 11/5 18:44 | GRU        | 3.1547  | 1.7896 | 84.4233  | 40  | 0.008240 | N/A   | True/True/True   | True/True/True/True | True   | rob | i2t, torKdEst, kd, t | 32,4                                |
| 11/5 18:59 | MLP        | 4.2185  | 2.1683 | 63.5379  | 116 | 0.013401 | N/A   | True/True/True   | True/True/True/True | True   | quant | i2t, torKdEst, kd, t | 32,3                                |
| 11/5 19:09 | GRU        | 2.9673  | 1.5975 | 60.1415  | 63  | 0.007586 | N/A   | True/True/True   | True/True/True/True | True   | quant | i2t, torKdEst, kd, t | 32,4                                |
| 11/5 19:17 | MLP        | 3.3092  | 1.9228 | 61.8777  | 53  | 0.007786 | N/A   | True/True/True   | True/True/True/True | True   | pow | i2t, torKdEst, kd, t | 32,3                                |
| 11/5 19:24 | MLP        | 4.5572  | 2.8258 | 74.1518  | 8   | 0.017002 | N/A   | True/True/True   | True/True/True/True | True   | poly | i2t, torKdEst, kd, t | 32,3                                |
| 11/5 19:28 | GRU        | 3.0697  | 1.7517 | 84.6287  | 45  | 0.006973 | N/A   | True/True/True   | True/True/True/True | True   | pow | i2t, torKdEst, kd, t | 32,4                                |
| 11/5 19:41 | GRU        | 3.7050  | 2.1166 | 87.4083  | 25  | 0.009383 | N/A   | True/True/True   | True/True/True/True | True   | poly | i2t, torKdEst, kd, t | 32,4                                |
std, mm, rob, quant, pow, poly
| 12/5 12:20 | GRU        | 2.9384  | 1.6974 | 87.1031  | 49  | 0.006496 | N/A   | True/True/True   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,4                                |
| 12/5 13:19 | GRU        | 2.9384  | 1.6974 | 87.1031  | 49  | 0.006496 | N/A   | True/True/True   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,4                                |
| 12/5 14:27 | GRU        | 2.8953  | 1.6491 | 82.7325  | 55  | 0.006195 | N/A   | True/True/True   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,4                                |
| 12/5 15:25 | MLP        | 3.4343  | 2.2914 | 76.1522  | 13  | 0.011462 | N/A   | True/True/True   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,3                                |
| 12/5 21:40 | WH         | 2.9561  | 1.7255 | 100.6802  | 138 | 0.007876 | N/A   | True/True/True   | True/True/True/True | True   | standard | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 13/5 01:31 | WH         | 3.1803  | 2.0017 | 95.4551  | 152 | 0.009388 | N/A   | True/True/True   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 13/5 03:07 | WH         | 3.0061  | 1.8400 | 90.4941  | 51  | 0.008313 | N/A   | True/True/True   | True/True/True/True | True   | robust | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 14/5 17:07 | WH         | 7.4762  | 3.2860 | 82.6441  | 191 | 0.021090 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 14/5 21:34 | WH         | 2.8867  | 1.7196 | 77.7513  | 186 | 0.007781 | N/A   | True/True/True   | True/True/True/True | True   | power | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 15/5 00:57 | WH         | 3.3987  | 2.1001 | 99.3623  | 11  | 0.010753 | N/A   | True/True/True   | True/True/True/True | True   | polynomial | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 15/5 16:11 | WH         | 2.9206  | 1.7618 | 93.2765  | 297 | 0.007766 | N/A   | True/True/True   | True/True/True/True | True   | power | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 15/5 21:01 | WH         | 3.1638  | 1.9694 | 76.2917  | 200 | 0.009138 | N/A   | True/True/True   | True/True/True/True | True   | power | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 18/5 10:54 | MLP        | 2.8652  | 1.7488 | 76.5668  | 51  | 0.006343 | N/A   | True/True/True   | True/True/True/True | True   | standard | i2t, torKdEst, kd, t | 32,3                                |
| 18/5 11:06 | GRU        | 2.8213  | 1.5332 | 84.4151  | 76  | 0.006417 | N/A   | True/True/True   | True/True/True/True | True   | minmax | i2t, torKdEst, kd, t | 32,4                                |
| 18/5 11:59 | MLP/GRU    | 2.6858  | 1.5367 | 80.4909  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/minmax | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,4)                 |
| 18/5 16:37 | GRU        | 6.1717  | 2.8281 | 77.8009  | 1   | 0.025751 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 32,4                                |
| 18/5 16:39 | GRU        | 3.6181  | 2.0567 | 56.2010  | 68  | 0.007682 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 32,4                                |
| 18/5 16:57 | WH         | 2.8867  | 1.7196 | 77.7513  | 186 | 0.007781 | N/A   | True/True/True   | True/True/True/True | True   | power | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 18/5 16:57 | WH         | 2.8867  | 1.7196 | 77.7513  | 186 | 0.007781 | N/A   | True/True/True   | True/True/True/True | True   | power | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 18/5 16:57 | GRU        | 3.6181  | 2.0567 | 56.2010  | 68  | 0.007682 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 32,4                                |
| 18/5 16:58 | GRU        | 2.8173  | 1.6737 | 55.5784  | 68  | 0.007682 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 32,4                                |
| 18/5 16:59 | MLP/GRU/WH | 2.6189  | 1.5384 | 69.1177  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/power | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,4)/WH(8,32,2,True) |
| 18/5 16:59 | MLP/GRU    | 2.6475  | 1.5684 | 64.8007  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,4)                 |
| 18/5 17:00 | MLP/WH     | 2.7151  | 1.6056 | 75.8873  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/power | i2t, torKdEst, kd, t | MLP(32,3)/WH(8,32,2,True)           |
| 18/5 17:00 | GRU/WH     | 2.6772  | 1.5946 | 66.6650  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | quantile/power | i2t, torKdEst, kd, t | GRU(32,4)/WH(8,32,2,True)           |
| 19/5 09:53 | WH         | 2.9561  | 1.7255 | 100.6802  | 138 | 0.007876 | N/A   | True/True/True   | True/True/True/True | True   | standard | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 19/5 10:04 | WH         | 2.8254  | 1.6825 | 79.2667  | 297 | 0.006700 | N/A   | True/True/True   | True/True/True/True | True   | standard | i2t, torKdEst, kd, t | 8,32,2,True                         |
| 19/5 10:05 | MLP/WH     | 2.7196  | 1.6123 | 77.9168  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/standard | i2t, torKdEst, kd, t | MLP(32,3)/WH(8,32,2,True)           |
| 19/5 10:05 | GRU/WH     | 2.6503  | 1.5373 | 63.4492  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | quantile/standard | i2t, torKdEst, kd, t | GRU(32,4)/WH(8,32,2,True)           |
| 19/5 10:05 | MLP/GRU/WH | 2.6160  | 1.5271 | 67.6027  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(32,4)/WH(8,32,2,True) |
| 19/5 10:12 | MLP/WH     | 2.7196  | 1.6123 | 77.9168  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/standard | i2t, torKdEst, kd, t | MLP(32,3)/WH(8,32,2,True)           |
| 19/5 13:18 | GRU        | 2.8173  | 1.6737 | 55.5784  | 68  | 0.007682 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 32,4                                |
| 19/5 13:20 | GRU        | 2.7659  | 1.5743 | 64.3811  | 54  | 0.007449 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 19/5 13:43 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 19/5 13:43 | MLP/GRU    | 2.5931  | 1.5341 | 68.3634  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)                 |
| 19/5 13:44 | GRU/WH     | 2.6071  | 1.5236 | 67.0120  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | quantile/standard | i2t, torKdEst, kd, t | GRU(64,4)/WH(8,32,2,True)           |
| 19/5 15:16 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 19/5 15:25 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 19/5 15:27 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 19/5 15:49 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 19/5 15:52 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 19/5 16:03 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 19/5 17:39 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 19/5 17:42 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 19/5 17:50 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 19/5 17:51 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 19/5 18:04 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 19/5 18:06 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 21/5 21:41 | MLP        | 4.1581  | 2.7532 | 38.1498  | 49  | 0.002862 | N/A   | True/True/True   | False/False/True/True | True   | standard | i2t, torKdEst, kd, t | 32,3                                |
| 21/5 21:48 | MLP        | 3.4487  | 2.3679 | 31.0448  | 51  | 0.006343 | N/A   | True/True/True   | False/False/True/True | True   | standard | i2t, torKdEst, kd, t | 32,3                                |
| 22/5 09:38 | MLP        | 29.9279  | 16.5682 | 250.1076  | 32  | 0.617269 | N/A   | True/True/True   | True/True/True/True | True   | standard | i2t, i, torKdEst, torEst, kd, t | 32,3                                |
| 22/5 10:40 | MLP        | 2865.1704  | 1748.7697 | 76566.7812  | 51  | 0.006343 | N/A   | True/True/True   | True/True/True/True | True   | standard | i2t, torKdEst, kd, t | 32,3                                |
| 22/5 14:28 | GRU        | 3.6405  | 2.4470 | 64.5613  | 54  | 0.007449 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 14:28 | GRU        | 3.6379  | 2.4315 | 61.3979  | 54  | 0.007449 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 14:29 | GRU        | 2.7659  | 1.5743 | 64.3811  | 54  | 0.007449 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 14:30 | GRU        | 3.2974  | 2.1426 | 63.4922  | 54  | 0.007449 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 14:51 | GRU        | 2.7659  | 1.5743 | 64.3811  | 54  | 0.007449 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 15:41 | GRU        | 2.7659  | 1.5743 | 64.3811  | 54  | 0.007449 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 15:48 | GRU        | 2.7659  | 1.5743 | 64.3811  | 54  | 0.007449 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 15:48 | GRU        | 2.7659  | 1.5743 | 64.3811  | 54  | 0.007449 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 16:08 | GRU        | 4.0118  | 3.0869 | 24.7863  | 54  | 0.007449 | N/A   | True/True/True   | False/False/False/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 16:10 | GRU        | 2.7659  | 1.5743 | 64.3811  | 54  | 0.007449 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 16:11 | GRU        | 4.0118  | 3.0869 | 24.7863  | 54  | 0.007449 | N/A   | True/True/True   | False/False/False/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 16:20 | GRU        | 4.0118  | 3.0869 | 24.7863  | 54  | 0.007449 | N/A   | True/True/True   | False/False/False/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 16:20 | GRU        | 2.7659  | 1.5743 | 64.3811  | 54  | 0.007449 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 16:37 | GRU        | 2.7659  | 1.5743 | 64.3811  | 54  | 0.007449 | N/A   | True/True/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 16:37 | GRU        | 4.0118  | 3.0869 | 24.7863  | 54  | 0.007449 | N/A   | True/True/True   | False/False/False/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 22/5 17:47 | MLP/GRU/WH | 2.4372  | 1.3886 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/False | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 22/5 17:47 | MLP/GRU/WH | 1.2851  | 0.7076 | 17.3695  | --- | -------- | N/A   | True/True/True   | True/False/True/False | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 22/5 17:49 | MLP/GRU/WH | 2.4291  | 1.7017 | 17.3695  | --- | -------- | N/A   | True/True/True   | False/False/True/False | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 22/5 17:59 | MLP/GRU/WH | 3.0021  | 2.1181 | 25.3960  | --- | -------- | N/A   | True/True/True   | False/False/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 22/5 18:06 | MLP/GRU/WH | 2.4372  | 1.3886 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/False | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 22/5 18:09 | MLP/GRU/WH | 2.3958  | 1.3591 | 23.4852  | --- | -------- | N/A   | True/False/True   | True/True/True/False | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 22/5 18:09 | MLP/GRU/WH | 2.6778  | 1.5576 | 23.4852  | --- | -------- | N/A   | True/False/False   | True/True/True/False | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 22/5 18:11 | MLP/GRU/WH | 1.3401  | 0.6549 | 17.3695  | --- | -------- | N/A   | True/False/True   | True/True/True/False | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 22/5 18:12 | MLP/GRU/WH | 3.4758  | 2.4485 | 17.3695  | --- | -------- | N/A   | True/False/True   | False/True/True/False | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 22/5 18:14 | MLP/GRU/WH | 3.3989  | 2.3903 | 23.4852  | --- | -------- | N/A   | True/False/True   | False/True/True/False | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 22/5 18:15 | MLP/GRU/WH | 3.3989  | 2.3903 | 23.4852  | --- | -------- | N/A   | True/False/True   | False/True/True/False | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 24/5 15:15 | GRU        | 3.6303  | 2.5688 | 25.6276  | 54  | 0.007449 | N/A   | True/False/True   | False/True/True/False | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 24/5 15:16 | GRU        | 2.7431  | 1.5533 | 25.6276  | 54  | 0.007449 | N/A   | True/False/True   | True/True/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 24/5 15:21 | MLP/GRU/WH | 2.5697  | 1.5110 | 25.3960  | --- | -------- | N/A   | True/False/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 24/5 15:25 | MLP/GRU/WH | 2.5697  | 1.5110 | 25.3960  | --- | -------- | N/A   | True/False/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 24/5 16:40 | MLP/GRU/WH | 0.5167  | 0.3882 | 2.2681  | --- | -------- | N/A   | True/False/True   | True/False/False/False | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 24/5 16:44 | MLP/GRU/WH | 2.5697  | 1.5110 | 25.3960  | --- | -------- | N/A   | True/False/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 24/5 17:14 | MLP/GRU/WH | 3644.3599  | 1952.6115 | 20219.0371  | --- | -------- | N/A   | True/True/True   | True/True/True/True | False   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 24/5 17:27 | MLP        | 15.9309  | 12.1425 | 66.1349  | 51  | 0.006343 | N/A   | True/True/True   | False/False/True/True | True   | standard | i2t, torKdEst, kd, t | 32,3                                |
| 24/5 17:32 | GRU        | 2.8493  | 1.5853 | 61.2786  | 52  | 0.007372 | N/A   | True/True/True   | True/True/True/True | False   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 25/5 09:21 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 25/5 09:29 | MLP        | 15.9309  | 12.1425 | 66.1349  | 51  | 0.006343 | N/A   | True/True/True   | False/False/True/True | True   | standard | i2t, torKdEst, kd, t | 32,3                                |
| 25/5 09:32 | GRU        | 24.0164  | 18.9903 | 102.9879  | 54  | 0.007449 | N/A   | True/True/True   | False/False/True/True | True   | quantile | i2t, torKdEst, kd, t | 64,4                                |
| 25/5 09:37 | MLP/GRU/WH | 2.5789  | 1.5142 | 69.3490  | --- | -------- | N/A   | True/True/True   | True/True/True/True | True   | standard/quantile/standard | i2t, torKdEst, kd, t | MLP(32,3)/GRU(64,4)/WH(8,32,2,True) |
| 25/5 09:45 | WH         | 11.3317  | 8.1541 | 79.7533  | 297 | 0.006700 | N/A   | True/True/True   | False/False/True/True | True   | standard | i2t, torKdEst, kd, t | 8,32,2,True                         |
