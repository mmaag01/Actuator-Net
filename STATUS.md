# Actuator Net — Status & Analysis Inventory

---

## Current Best Models

All four profiles (TLS / TMS / PMS / PLC), Savitzky-Golay smoothing on `accelAct`.
Scaler applies to `scaler_X` only; `scaler_y` is always StandardScaler.

| Model | RMSE (Nm) | MAE (Nm) | Scaler   | Hyperparams                      |
|-------|-----------|----------|----------|----------------------------------|
| MLP   | 2.8652    | 1.7488   | standard | hidden=32, layers=3              |
| GRU   | 2.7659    | 1.5743   | quantile | hidden=64, layers=4              |
| WH    | 2.8254    | 1.6825   | standard | ch=8, mlp=32, ord=2, stable=True |

---

## Current Best Ensembles

Equal-weight average of inverse-transformed predictions.

| Combination    | RMSE (Nm)  | MAE (Nm) | Scalers                        |
|----------------|------------|----------|--------------------------------|
| MLP + GRU + WH | **2.5789** | 1.5142   | standard + quantile + standard |
| MLP + GRU      | 2.5931     | 1.5341   | standard + quantile            |
| GRU + WH       | 2.6071     | 1.5236   | quantile + standard            |
| MLP + WH       | 2.7196     | 1.6123   | standard + standard            |

---

Pairwise Pearson correlation of signed residuals:
  corr(MLP, GRU) = 0.7000
  corr(MLP, WH) = 0.8277
  corr(GRU, WH) = 0.7384

---

## Analysis Scripts

### `plots_generator.py`
**What it does:** Reads grid-sweep CSV results and produces a 3-panel RMSE heatmap
(MLP / GRU / WH) over the (scaler × SEQ_LEN) hyperparameter space.

**Plots produced:**
- `experiments/outputs/heatmap_seqlen_scaler_grid.png` — colour-coded RMSE grid
  per architecture; best cell bolded.

**Needs re-training:** No — purely analytical.

---

### `diagnostics/run_all.py`
**What it does:** Master runner that executes all diagnostic tests sequentially and
writes a consolidated summary to `diagnostics/outputs/SUMMARY.txt`.

**Plots produced:** Aggregates all plots from Tests 2, 3, 6, 7 (see below).

**Needs re-training:** No — purely analytical.

---

### `diagnostics/test2_regime_residuals.py`
**What it does:** Classifies every test sample into one of four motion regimes
(rest / hold / transition / oscillation) using a rolling-std of `torAct` with w = 200 samples, then
computes per-regime RMSE and MAE for MLP and GRU.
- rest: Rolling torque standard deviation $<5$ Nm. The actuator is stationary and unloaded; the signal is nearly flat and
    easy to predict.
- hold: $|\tau| > 10$ Nm with low rolling standard
    deviation. The actuator sustains a load without much change, e.g.\
    holding a position against gravity. This is the regime where context
    window length matters most, as the model must remember the load history.
- transition: Rolling standard deviation between 5 Nm and
    20 Nm. The actuator is moving between states during
    acceleration and deceleration events; moderately difficult.
- oscillation: Rolling standard deviation $>20$ Nm.
    The actuator experiences rapid, high-amplitude torque changes.

**Plots produced:**
- `diagnostics/outputs/test2_regime_rmse_bars.png` — grouped bar chart of RMSE
  per regime per model.
- `diagnostics/outputs/test2_error_by_regime_mlp.png` — residual scatter by
  regime for MLP.
- `diagnostics/outputs/test2_error_by_regime_gru.png` — residual scatter by
  regime for GRU.

**Needs re-training:** No — purely analytical.


---

### `diagnostics/test3_accel_quality.py`
**What it does:** Analyses the high-frequency noise content of `accelAct`
(fraction of power above 250 Hz vs `velAct`) and evaluates the effect of
Savitzky-Golay smoothing on signal quality.

**Plots produced:** Signal spectrum / comparison plots saved to
`diagnostics/outputs/`.

**Needs re-training:** No — purely analytical, model-independent.

---

### `diagnostics/test6_train_regime_distribution.py`
**What it does:** Measures how much of the training set falls into each motion
regime, checking whether certain regimes (e.g. sustained holds) are
under-represented.

**Plots produced:** Regime-coverage bar chart saved to `diagnostics/outputs/`.

**Needs re-training:** No — purely analytical, model-independent.

---

### `diagnostics/test7_profile_regime_crosstab.py`
**What it does:** Produces a (profile × regime) failure cross-tabulation for MLP
and GRU, identifying which profile-regime combinations drive the worst errors.

**Plots produced:** Heatmap of per-cell RMSE saved to `diagnostics/outputs/`.

**Needs re-training:** No — purely analytical.

---

### `experiments/feature_importance.py`
**What it does:** Three complementary importance views for each architecture:
1. **Global permutation importance** — shuffle each feature over the full test
   set, measure RMSE increase.
2. **Per-profile permutation importance** — same shuffle restricted to each
   profile's test split.
3. **Gradient × Input saliency** — backpropagate ∂output/∂input, multiply
   element-wise by the input, average absolute value over the test set. Gives
   both a per-feature score and a temporal curve showing which positions in the
   look-back window the model relies on most.

**Plots produced:**
- `experiments/outputs/feature_importance_global.png` — global permutation
  importance bar chart per architecture.
- `experiments/outputs/feature_importance_per_profile.png` — per-profile
  importance grid.
- `experiments/outputs/feature_importance_saliency.png` — saliency: per-feature
  and temporal look-back curve.
- `experiments/outputs/feature_importance.md` — numerical summary table.

**Needs re-training:** No — purely analytical. Note: verify that `BEST_CKPT_DIR`
in the script points to the correct checkpoint folder.

---

### `experiments/ablations.py`
**What it does:** Feature ablation study across four configs for MLP and GRU:
- **A** — all 10 features (loaded from existing checkpoint, not retrained)
- **B** — drop `torDes`
- **C** — drop `i`
- **D** — drop `torDes` + `i`

Saves per-config checkpoints to `checkpoints/ablations/` and writes results to
`experiments/outputs/ablations_summary.md`.

**Plots produced:** Summary table in `ablations_summary.md`; no standalone PNG.

**Needs re-training:** Yes — trains configs B, C, D from scratch.

---

### `experiments/recipe_comparison.py`
**What it does:** Trains and compares three data-inclusion recipes across
architectures: all-four profiles vs. no-PLC vs. per-profile-only. Reports RMSE
per recipe per model.

**Plots produced:** Comparison bar chart / table saved to `experiments/outputs/`.

**Needs re-training:** Yes — trains models for each recipe from scratch.

---

### `experiments/per_profile_training_v2.py`
**What it does:** Trains a separate model for each excitation profile
(PLC / PMS / TMS / tStep) to establish a per-profile performance ceiling and
check whether the generalized model is bottlenecked by any single profile.

**Plots produced:** Per-profile RMSE comparison saved to `experiments/outputs/`;
per-profile checkpoints saved to `checkpoints/per_profile/`.

**Needs re-training:** Yes — trains one model per profile from scratch.
