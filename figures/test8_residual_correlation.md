# Test 8 — Residual Correlation

Test samples: 83,165

Overall RMSE [Nm]:
  MLP: 2.8669
  GRU: 2.7646
  WH: 2.8254

Pairwise Pearson correlation of signed residuals:
  corr(MLP, GRU) = 0.7000
  corr(MLP, WH) = 0.8277
  corr(GRU, WH) = 0.7384

Interpretation:
  r → 1.0  : models make identical mistakes → ensemble gain is small.
  r → 0.0  : residuals are independent → ensemble can average out errors.
  r → -1.0 : models are anti-correlated → ensemble would be near-perfect.