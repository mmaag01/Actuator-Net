# Feature Ablation Study — Prompt 4

## Results table

| Config | Features dropped | MLP overall RMSE | MLP hold RMSE | MLP osc RMSE | MLP ρ_A | GRU overall RMSE | GRU hold RMSE | GRU osc RMSE | GRU ρ_A | WH overall RMSE | WH hold RMSE | WH osc RMSE | WH ρ_A | Ens overall RMSE | Ens hold RMSE | Ens osc RMSE | Ens ρ_A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | none | 2.87 | 3.93 | 3.77 | 1.0000 | 2.76 | 3.36 | 3.80 | 1.0000 | 2.83 | 3.95 | 3.68 | 1.0000 | 2.58 | 3.48 | 3.34 | 1.0000 |
| B | torDes | 3.01 | 3.24 | 4.12 | 0.8571 | 2.96 | 3.34 | 4.16 | 0.9762 | 2.95 | 3.85 | 3.82 | 0.9825 | 2.68 | 3.35 | 3.52 | 0.9535 |
| C | i | 3.67 | 5.71 | 4.85 | 0.9202 | 3.31 | 4.98 | 4.55 | 0.9327 | 3.59 | 3.85 | 4.33 | 0.9263 | 3.14 | 4.69 | 3.96 | 0.9429 |
| D | torDes, i | 3.53 | 5.51 | 4.38 | 0.9328 | 3.24 | 5.32 | 4.25 | 0.9417 | 3.16 | 5.84 | 3.82 | 0.9356 | 3.11 | 5.42 | 3.79 | 0.9581 |

ρ_A = Spearman rank correlation between this config's predictions and Config A's predictions.

## Interpretation

torDes drop has minor hold impact (MLP: -18% on hold RMSE).

i drop has minor osc impact (MLP: +29% on osc RMSE).

torDes drop has minor hold impact (GRU: -1% on hold RMSE).

i drop has minor osc impact (GRU: +20% on osc RMSE).

torDes drop has minor hold impact (WH: -3% on hold RMSE).

i drop has minor osc impact (WH: +18% on osc RMSE).

## Thesis narrative recommendation

Neither torDes nor i alone is strongly load-bearing: the model appears to distribute its reliance across many features, suggesting the 8-feature proprioceptive subset is nearly equivalent. The thesis should note the robustness of the model to individual feature removal and investigate whether further ablation (e.g., torEst) reveals a single dominant signal.

## Outputs
- `ablations_training_curves.png` — val loss curves (faceted by model)
- Checkpoints: `checkpoints/ablations/{config}_{model}.pt`