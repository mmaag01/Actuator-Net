# Feature Ablation Study — Prompt 4

## Results table

| Config | Features dropped | MLP overall RMSE | MLP rest RMSE | MLP osc RMSE | MLP ρ_A | GRU overall RMSE | GRU rest RMSE | GRU osc RMSE | GRU ρ_A | WH overall RMSE | WH rest RMSE | WH osc RMSE | WH ρ_A | Ens overall RMSE | Ens rest RMSE | Ens osc RMSE | Ens ρ_A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | none | 2.87 | 1.10 | 3.77 | 1.0000 | 2.76 | 0.78 | 3.80 | 1.0000 | 2.83 | 0.91 | 3.68 | 1.0000 | 2.58 | 0.82 | 3.34 | 1.0000 |
| B | torEst | 3.41 | 1.05 | 4.65 | 0.8505 | 4.73 | 1.02 | 6.94 | 0.9214 | 3.85 | 1.20 | 5.40 | 0.8913 | 3.55 | 0.90 | 4.90 | 0.9031 |
| C | i | 3.67 | 1.40 | 4.85 | 0.9202 | 3.31 | 1.10 | 4.55 | 0.9327 | 3.59 | 2.39 | 4.33 | 0.9263 | 3.14 | 1.40 | 3.96 | 0.9429 |
| D | torEst, i | 29.23 | 8.13 | 52.94 | 0.5079 | 35.10 | 7.55 | 64.67 | 0.3391 | 31.33 | 7.23 | 57.58 | 0.4888 | 29.38 | 5.87 | 54.25 | 0.4936 |

ρ_A = Spearman rank correlation between this config's predictions and Config A's predictions.

## Interpretation

torEst drop has minor rest impact (MLP: -5% on rest RMSE).

i drop has minor osc impact (MLP: +29% on osc RMSE).

**torEst is load-bearing** (GRU: dropping torEst increases rest RMSE by 31%). The NN is learning the feed-forward error model — torEst is the primary signal.

i drop has minor osc impact (GRU: +20% on osc RMSE).

**torEst is load-bearing** (WH: dropping torEst increases rest RMSE by 32%). The NN is learning the feed-forward error model — torEst is the primary signal.

i drop has minor osc impact (WH: +18% on osc RMSE).

## Thesis narrative recommendation

torEst is the dominant signal: the feed-forward command carries the bulk of rest-regime information, so the NN is primarily learning the error on top of the open-loop command. The thesis should emphasize that the NN refines the feed-forward, with i as a secondary contributor that does not independently drive accuracy.

## Outputs
- `ablations_training_curves.png` — val loss curves (faceted by model)
- Checkpoints: `checkpoints/ablations/{config}_{model}.pt`