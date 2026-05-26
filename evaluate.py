"""Evaluation script — loads the best checkpoint(s) and reports test-set metrics.

Usage
-----
    python evaluate.py --model gru
    python evaluate.py --model mlp
    python evaluate.py --model wh
    python evaluate.py --ensemble           # MLP + GRU + WH averaged
    python evaluate.py --ensemble "mlp gru"   # any two-model combination
"""

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import torch # type: ignore

import config
from preprocessing import get_dataloaders, _get_scaler, _get_seq_len, _get_feature_cols
from models import ActuatorGRU, WindowedMLP, WienerHammersteinNet


def _scaler_for(model_type: str) -> str:
    """Return the scaler type configured for this architecture."""
    return getattr(config, f"SCALER_{model_type.upper()}", "standard")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate actuator torque model")
    parser.add_argument("--model", choices=["mlp", "gru", "wh"], default=None,
                        help="Model type to evaluate (required unless --ensemble)")
    parser.add_argument("--ensemble",
                        choices=["all", "mlp-gru", "gru-mlp",
                                 "mlp-wh", "wh-mlp",
                                 "gru-wh", "wh-gru"],
                        default=None,
                        help="Ensemble two or all three models (average predictions)")
    args = parser.parse_args()
    if args.ensemble is None and args.model is None:
        parser.error("Specify --model mlp|gru|wh or --ensemble <combo>.")
    return args


# ── Device ────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Checkpoint loading ────────────────────────────────────────────────────────

def _model_base_dir(model_type: str):
    """Return the directory to load checkpoint and scalers from.

    Uses checkpoints/best_models/ when the corresponding USE_BEST_<MODEL>
    flag is True in config, otherwise checkpoints/.
    """
    flag = getattr(config, f"USE_BEST_{model_type.upper()}", False)
    return config.CHECKPOINT_DIR / "best_models" if flag else config.CHECKPOINT_DIR


def load_checkpoint(model_type: str, device: torch.device):
    """Load a named checkpoint and reconstruct the model from its saved config."""
    base      = _model_base_dir(model_type)
    scaler    = _scaler_for(model_type)
    ckpt_path = base / f"best_model_{model_type}_{scaler}.pt"
    assert ckpt_path.exists(), (
        f"No checkpoint found at {ckpt_path}. Run: python train.py --model {model_type}"
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg  = ckpt["config"]

    if model_type == "mlp":
        model = WindowedMLP(
            seq_len=cfg["seq_len"],
            n_features=cfg["n_features"],
            hidden_size=cfg.get("hidden_size", config.MLP_HIDDEN_SIZE),
            n_layers=cfg.get("n_layers",    config.MLP_N_LAYERS),
        )
    elif model_type == "wh":
        model = WienerHammersteinNet(
            n_features=cfg["n_features"],
            n_channels=cfg.get("n_channels", config.WH_CHANNELS),
            mlp_hidden=cfg.get("mlp_hidden", config.WH_MLP_HIDDEN),
            stable=cfg.get("stable",     config.WH_STABLE),
        )
    else:
        model = ActuatorGRU(
            n_features=cfg["n_features"],
            hidden_size=cfg.get("hidden_size", config.GRU_HIDDEN_SIZE),
            n_layers=cfg.get("n_layers",    config.GRU_N_LAYERS),
        )

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt["epoch"], ckpt["val_loss"], cfg


def _load_model_scalers(model_type: str):
    """Load per-model scalers.

    Priority:
    1. Model-specific files (scaler_X_{model_type}.pkl) — always correct.
    2. Refit from the scaler_type stored in the checkpoint — correct but slow;
       result is cached to disk so it only runs once.
    3. Generic fallback (scaler_X.pkl) with a warning — unreliable when models
       were trained with different scaler types.
    """
    base    = _model_base_dir(model_type)
    scaler  = _scaler_for(model_type)
    sx_path = base / f"scaler_X_{model_type}_{scaler}.pkl"
    sy_path = base / f"scaler_y_{model_type}_{scaler}.pkl"
    if sx_path.exists() and sy_path.exists():
        return joblib.load(sx_path), joblib.load(sy_path)

    ckpt_path = base / f"best_model_{model_type}_{scaler}.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        scaler_type = ckpt["config"].get("scaler_type", scaler)
        print(f"  No cached scalers for {model_type} — refitting '{scaler_type}' scaler from data …")
        _, _, _, scaler_X, scaler_y, _ = get_dataloaders(
            save_scalers=False, scaler_type=scaler_type
        )
        joblib.dump(scaler_X, sx_path)
        joblib.dump(scaler_y, sy_path)
        print(f"  Cached to {sx_path.name} / {sy_path.name}")
        return scaler_X, scaler_y

    assert False, (
        f"No checkpoint or scalers found for {model_type} (scaler={scaler}). "
        f"Run: python train.py --model {model_type}"
    )


def _build_test_loader(scaler_X, scaler_y, seq_len: int | None = None):
    _, _, test_loader, _, _, _ = get_dataloaders(
        save_scalers=False, scaler_X=scaler_X, scaler_y=scaler_y, seq_len=seq_len
    )
    return test_loader


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(model, loader, device, model_seq_len: int | None = None):
    preds, targets = [], []
    with torch.no_grad():
        for X, y in loader:
            if model_seq_len is not None:
                X = X[:, -model_seq_len:, :]  # trim to model's expected window
            preds.append(model(X.to(device)).cpu().numpy())
            targets.append(y.numpy())
    return np.concatenate(preds).ravel(), np.concatenate(targets).ravel()


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    return {
        "RMSE [Nm]":          float(np.sqrt(np.mean(err ** 2))),
        "MAE [Nm]":           float(np.mean(np.abs(err))),
        "Max Abs Error [Nm]": float(np.max(np.abs(err))),
    }


def _print_metrics_table(rows: dict[str, dict]):
    """Print a side-by-side metrics table.
    rows: {label: {metric_name: value}}
    """
    labels  = list(rows.keys())
    metrics = list(next(iter(rows.values())).keys())
    col_w   = 16

    header = f"{'Metric':<25s}" + "".join(f"{l:>{col_w}s}" for l in labels)
    print("\n" + "─" * len(header))
    print(header)
    print("─" * len(header))
    for m in metrics:
        line = f"  {m:<23s}" + "".join(f"{rows[l][m]:>{col_w}.4f}" for l in labels)
        print(line)
    print("─" * len(header))


# ── Single-model plots ────────────────────────────────────────────────────────

def _worst_window(errors_abs, n_samples):
    """Return (start, end) of the 5 s window with highest mean |error|."""
    conv  = np.convolve(errors_abs, np.ones(n_samples) / n_samples, mode="valid")
    start = int(np.argmax(conv))
    return start, start + n_samples


def plot_timeseries(y_true, y_pred, hz=1000, window_s=5.0, save_path=None):
    n = int(window_s * hz)
    start, end = _worst_window(np.abs(y_pred - y_true), n)
    t = np.arange(n) / hz

    fig, axes = plt.subplots(2, 1, figsize=(12, 6),
                             gridspec_kw={"height_ratios": [3, 1]})
    axes[0].plot(t, y_true[start:end], label="Measured $\\tau_{act}$",
                 linewidth=1.0, color="steelblue")
    axes[0].plot(t, y_pred[start:end], label="Predicted $\\tau_{act}$",
                 linewidth=1.0, linestyle="--", color="tomato")
    axes[0].set_ylabel("Joint Torque [Nm]")
    axes[0].set_title("Predicted vs. Measured Joint Torque (highest-error 5 s window)")
    axes[0].legend()
    axes[1].plot(t, y_pred[start:end] - y_true[start:end],
                 linewidth=0.8, color="grey")
    axes[1].axhline(0, color="black", linewidth=0.6, linestyle="--")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Error [Nm]")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Time-series plot saved to {save_path}")
    plt.close(fig)


def plot_error_hist(y_true, y_pred, save_path=None):
    errors = y_pred - y_true
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(errors, bins=120, edgecolor="none", color="steelblue", alpha=0.8)
    ax.axvline(0, color="red", linewidth=1.2, linestyle="--", label="zero error")
    ax.axvline(errors.mean(), color="orange", linewidth=1.2,
               label=f"mean = {errors.mean():.4f} Nm")
    ax.set_xlabel("Prediction Error [Nm]")
    ax.set_ylabel("Count")
    ax.set_title("Error Distribution on Test Set")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Error histogram saved to {save_path}")
    plt.close(fig)


# ── Ensemble plots ────────────────────────────────────────────────────────────

_MODEL_STYLE = {
    "mlp":      ("tomato",       "-"),
    "gru":      ("seagreen",     "-"),
    "wh":       ("mediumpurple", "-"),
    "ensemble": ("darkorange",   "-"),
}


def plot_timeseries_ensemble(y_true, preds: dict[str, np.ndarray], y_ens,
                             hz=1000, window_s=5.0, save_path=None):
    """preds: {model_name: y_pred_nm} for each individual model.

    Stacked layout: one block per entry (tall torque panel + short error panel).
    """
    entries = list(preds.items()) + [("ensemble", y_ens)]
    n_plots = len(entries)
    n = int(window_s * hz)
    start, end = _worst_window(np.abs(y_ens - y_true), n)
    t = np.arange(n) / hz

    height_ratios = [3, 1] * n_plots
    
    residuals_only = True
    if residuals_only: fig, all_axes = plt.subplots(n_plots, 1, figsize=(14, 2 * n_plots))
    else: fig, all_axes = plt.subplots(n_plots * 2, 1, figsize=(14, 4.5 * n_plots), gridspec_kw={"height_ratios": height_ratios})


    for i, (name, yp) in enumerate(entries):
        color, ls = _MODEL_STYLE[name]
        label = "Ensemble" if name == "ensemble" else name.upper()
        rmse  = float(np.sqrt(np.mean((yp - y_true) ** 2)))

        win_rmse = float(np.sqrt(np.mean((yp[start:end] - y_true[start:end]) ** 2)))
        win_peak = float(np.max(np.abs(yp[start:end] - y_true[start:end])))

        if residuals_only is True:
            ax = all_axes[i]
            ax.plot(t, yp[start:end] - y_true[start:end], linewidth=0.8, color=color)
            ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
            ax.set_title(
                f"{label} — highest-error 5s window"
                f"  |  5s RMSE: {win_rmse:.3f} Nm"
                f"  |  5s Peak Max. Error: {win_peak:.3f} Nm"
            )
            ax.set_ylabel("Error [Nm]")
            ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
            ax.set_xlim(0, window_s)
            ax.set_xticks(np.arange(0, window_s + 0.1, 0.5))
            if i == len(entries) - 1:  # Only show x-axis labels on the bottom block.
                ax.tick_params(labelbottom=False)
                ax.set_xlabel("Time [s]")
            else:
                ax.set_xticklabels([])
            continue

        ax_ts  = all_axes[i * 2]
        ax_err = all_axes[i * 2 + 1]

        ax_ts.plot(t, y_true[start:end], linewidth=1.2, color="black",
                   label="Measured $\\tau_{act}$")
        ax_ts.plot(t, yp[start:end], linewidth=1.0, linestyle=ls,
                   color=color, label=f"{label} (RMSE {rmse:.3f} Nm)")
        ax_ts.set_xlim(0, window_s)
        ax_ts.set_xticks(np.arange(0, window_s + 0.1, 0.5))
        ax_ts.set_ylabel("Joint Torque [Nm]")
        ax_ts.set_title(
            f"{label} — highest-error 5s window"
            f"  |  5s RMSE: {win_rmse:.3f} Nm"
            f"  |  5s Peak Max. Error: {win_peak:.3f} Nm"
        )
        ax_ts.legend(fontsize=10)
        ax_err.sharex(ax_ts)
        if i == len(entries) - 1:  # Only show x-axis labels on the bottom block.
            ax_ts.tick_params(labelbottom=False)
            ax_err.set_xlabel("Time [s]")
        else:
            ax_ts.set_xticklabels([])

        ax_err.axhline(0, color="black", linewidth=0.6, linestyle="--")
        ax_err.plot(t, yp[start:end] - y_true[start:end], linewidth=0.8, color=color)
        ax_err.yaxis.set_major_locator(ticker.MultipleLocator(10))
        ax_err.set_ylabel("Error [Nm]")

    fig.tight_layout()

    shift = 0.006
    if not residuals_only:
        for i in range(n_plots):
            ax_ts  = all_axes[i * 2]
            ax_err = all_axes[i * 2 + 1]
            p_ts  = ax_ts.get_position()
            p_err = ax_err.get_position()
            up = 2 * i * shift
            ax_ts.set_position( [p_ts.x0,  p_ts.y0  + up - shift, p_ts.width,  p_ts.height])
            ax_err.set_position([p_err.x0, p_err.y0 + up + shift, p_err.width, p_err.height])

    plt.show()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Ensemble time-series plot saved to {save_path}")
    plt.close(fig)


def plot_error_hist_ensemble(y_true, preds: dict[str, np.ndarray], y_ens,
                             save_path=None):
    """preds: {model_name: y_pred_nm} for each individual model."""
    entries = list(preds.items()) + [("ensemble", y_ens)]
    n_plots = len(entries)
    fig, axes = plt.subplots(n_plots, 1, figsize=(9, 3 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    for ax, (name, yp) in zip(axes, entries):
        color, _ = _MODEL_STYLE[name]
        label = "Ensemble" if name == "ensemble" else name.upper()
        errors = yp - y_true
        ax.hist(errors, bins=120, edgecolor="none", color=color, alpha=0.8)
        ax.axvline(0, color="black", linewidth=1.0, linestyle="--")
        ax.axvline(errors.mean(), color="navy", linewidth=1.0,
                   label=f"mean = {errors.mean():.4f} Nm")
        ax.set_ylabel("Count")
        ax.set_title(f"{label} Error Distribution")
        ax.legend(fontsize=9)
    axes[-1].set_xlabel("Prediction Error [Nm]")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Ensemble error histogram saved to {save_path}")
    plt.close(fig)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _inverse(scaler_y, arr):
    return scaler_y.inverse_transform(arr.reshape(-1, 1)).ravel()


def _regime_rmse(y_true: np.ndarray, y_pred: np.ndarray,
                 loader, scaler_X,
                 regime: tuple[str, str, str, float]) -> tuple[float, int]:
    """RMSE restricted to test windows matching one regime condition.

    regime: (label, feature_col, mode, threshold_df_units)
      mode 'below': all trailing REGIME_WINDOW_LEN timesteps have |feat| < threshold
      mode 'above': all trailing REGIME_WINDOW_LEN timesteps have |feat| >= threshold
    Comparison in scaled space — monotone scalers preserve ordering.
    Returns (rmse_nm, n_samples); (nan, 0) if feature excluded or no match.
    """
    _, feat_col, mode, thresh = regime
    feat_cols = _get_feature_cols()
    if feat_col not in feat_cols:
        return float("nan"), 0

    feat_idx = feat_cols.index(feat_col)
    n_feat   = len(feat_cols)
    window   = getattr(config, "REGIME_WINDOW_LEN", 1)

    dummy = np.zeros((1, n_feat), dtype=np.float32)
    dummy[0, feat_idx] = thresh
    scaled_thresh = float(scaler_X.transform(dummy)[0, feat_idx])

    # (N, window) — last `window` timesteps of each test window
    feat_sc = np.concatenate([X[:, -window:, feat_idx].numpy() for X, _ in loader])
    abs_feat = np.abs(feat_sc)
    if mode == "below":
        mask = (abs_feat < scaled_thresh).all(axis=1)
    else:
        mask = (abs_feat >= scaled_thresh).all(axis=1)

    n = int(mask.sum())
    if n == 0:
        return float("nan"), 0
    return float(np.sqrt(np.mean((y_pred[mask] - y_true[mask]) ** 2))), n


def _compute_torque_stds(seq_len: int) -> np.ndarray:
    """Rolling std of torAct at each test window's prediction step, in Nm.

    Computed per file on the full signal (not just the test split) so that the
    centered window has proper context at split boundaries.  Files are processed
    separately to avoid cross-recording contamination.
    """
    import pandas as pd
    from preprocessing import _load_dataframes

    half   = getattr(config, "TORQUE_STD_HALF_WINDOW", 100)
    window = 2 * half + 1

    stds = []
    for df in _load_dataframes():
        n       = len(df)
        n_train = int(n * config.TRAIN_RATIO)
        n_val   = int(n * config.VAL_RATIO)

        rolling_std = (
            pd.Series(df[config.TARGET_COL].values)
            .rolling(window, center=True, min_periods=1)
            .std()
            .fillna(0.0)
            .values
        )

        # Prediction step of window i: original df index n_train+n_val+2*(seq_len-1)+i
        start     = n_train + n_val + 2 * (seq_len - 1)
        n_windows = n - start
        if n_windows > 0:
            stds.append(rolling_std[start:])

    return np.concatenate(stds) if stds else np.array([], dtype=np.float32)


def _save_metrics_csv(path, rows: dict[str, dict]):
    labels  = list(rows.keys())
    metrics = list(next(iter(rows.values())).keys())
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric"] + labels)
        for m in metrics:
            writer.writerow([m] + [f"{rows[l][m]:.6f}" for l in labels])
    print(f"Metrics saved to {path}")


def _ensemble_model_names(ensemble_str: str) -> list[str]:
    """Parse '--ensemble' value into an ordered, deduplicated list of model names."""
    if ensemble_str == "all":
        return ["mlp", "gru", "wh"]

    # e.g. "gru mlp" → ["gru", "mlp"]; keep the user's order but deduplicate
    seen, names = set(), []
    for n in ensemble_str.split("-"):
        if n not in seen:
            seen.add(n)
            names.append(n)
    return names


# ── Evaluations.md logging ────────────────────────────────────────────────────

_MD_PATH = config.PROJECT_ROOT / "Evaluations.md"

_TABLE_HEADER = (
    "| Date       | Model      | RMSE    | MAE    | Max Err. "
    "| Ep. | Val MSE  | Dur.  "
    "| Main/Crashes/Other | tStep/TMS/PMS/PLC   "
    "| Smooth | Scaler | Excluded Features    | Hyperparams |\n"
    "|------------|------------|---------|--------|----------"
    "|-----|----------|-------"
    "|--------------------|---------------------"
    "|--------|--------|----------------------|-------------|\n"
)

# Map INCLUDE_* config flags → the feature name they gate
_INCLUDE_MAP = [
    ("INCLUDE_I2T",      "i2t"),
    ("INCLUDE_curr",     "i"),
    ("INCLUDE_torKdEst", "torKdEst"),
    ("INCLUDE_torEst",   "torEst"),
    ("INCLUDE_kd",       "kd"),
    ("INCLUDE_posDes",   "posDes"),
    ("INCLUDE_accelAct", "accelAct"),
    ("INCLUDE_t",        "t"),
]


def _get_excluded_features() -> str:
    excluded = [feat for attr, feat in _INCLUDE_MAP if not getattr(config, attr)]
    return ", ".join(excluded) if excluded else "none"


def _format_hyperparams(model_type: str, cfg: dict) -> str:
    if model_type == "mlp":
        return f"{cfg.get('hidden_size')},{cfg.get('n_layers')}"
    if model_type == "wh":
        return f"{cfg.get('n_channels')},{cfg.get('mlp_hidden')},{config.WH_NA},{cfg.get('stable')}"
    return (f"{cfg.get('hidden_size')},{cfg.get('n_layers')}")


def _append_evaluations_md(model: str, hyperparams: str, epoch_str: str, val_mse_str: str, metrics: dict, scaler_type: str = "standard", dur: str = "N/A") -> None:
    month_str = datetime.now().strftime("%m")[1:]
    day_str = datetime.now().strftime("%d")
    time_str = datetime.now().strftime("%H:%M")
    rmse   = f"{metrics['RMSE [Nm]']:.4f}"
    mae    = f"{metrics['MAE [Nm]']:.4f}"
    maxerr = f"{metrics['Max Abs Error [Nm]']:.4f}"
    scaler_abbr = {'standard' : 'std',
                   'robust' : 'rob',
                   'minmax:' : 'mm',
                   'polynomial' : 'poly',
                   'power' : 'pow',
                   'quantile' : 'quant'}
    #scaler = scaler_abbr[scaler_type]

    model_fill = (10-len(model))*" "
    #scaler_type_fill = (5-len(scaler))*" "
    hyperparams_fill = (35-len(hyperparams))*" "
    epoch_fill = (3-len(epoch_str))*" "
    dur_fill = (6-len(dur))*" "
    
    row = (
        f"| {day_str}/{month_str} {time_str} | {model}{model_fill} | {rmse}  | {mae} | {maxerr}  "
        f"| {epoch_str}{epoch_fill} | {val_mse_str} | {dur}{dur_fill}"
        f"| {config.USE_MAIN}/{config.USE_CRASHES}/{config.USE_OTHER}   "
        f"| {config.USE_tStep}/{config.USE_TMS}/{config.USE_PMS}/{config.USE_PLC} "
        f"| {config.SMOOTH_ACCEL}   | {scaler_type} "
        f"| {_get_excluded_features()} | {hyperparams}{hyperparams_fill} |\n"
    )

    if _MD_PATH.exists():
        content = _MD_PATH.read_text(encoding="utf-8")
    else:
        content = ""

    if "| Date       |" in content:
        content = content.rstrip("\n") + "\n" + row
    else:
        content = content.rstrip("\n")
        if content:
            content += "\n\n"
        content += "## Evaluation Results\n\n" + _TABLE_HEADER + row

    _MD_PATH.write_text(content, encoding="utf-8")
    print(f"Results appended to {_MD_PATH}")


# ── CSV logging ───────────────────────────────────────────────────────────────

_CSV_PATH           = config.PROJECT_ROOT / "Evaluations.csv"
_ENSEMBLES_CSV_PATH = config.PROJECT_ROOT / "Evaluations_ensembles.csv"

_CSV_FIELDNAMES = [
    "Date", "Model", "RMSE", "MAE", "Max_Err", "Ep", "Val_MSE", "Dur",
    "Train_Main", "Train_Crashes", "Train_Other",
    "Eval_Main",  "Eval_Crashes",  "Eval_Other",
    "Train_tStep", "Train_TMS", "Train_PMS", "Train_PLC",
    "Eval_tStep",  "Eval_TMS",  "Eval_PMS",  "Eval_PLC",
    "Smooth", "Scaler", "Excluded_Features", "Window_Length",
    "Hyperparams", "Notes", "Section", "Use_Best",
]

_ENSEMBLES_CSV_FIELDNAMES = [
    "Date", "Models", "RMSE", "MAE", "Max_Err",
    "Train_Main", "Train_Crashes", "Train_Other",
    "Eval_Main",  "Eval_Crashes",  "Eval_Other",
    "Train_tStep", "Train_TMS", "Train_PMS", "Train_PLC",
    "Eval_tStep",  "Eval_TMS",  "Eval_PMS",  "Eval_PLC",
    "Smooth", "Scaler", "Excluded_Features", "Window_Length",
    "Hyperparams", "Notes", "Section", "Use_Best",
]


def _csv_date() -> str:
    now = datetime.now()
    return f"{now.strftime('%d')}/{now.strftime('%m')[1:]} {now.strftime('%H:%M')}"


def _data_flags() -> dict:
    return {
        "Train_Main": config.USE_MAIN,    "Train_Crashes": config.USE_CRASHES,
        "Train_Other": config.USE_OTHER,
        "Eval_Main":  config.USE_MAIN,    "Eval_Crashes":  config.USE_CRASHES,
        "Eval_Other": config.USE_OTHER,
        "Train_tStep": config.USE_tStep,  "Train_TMS": config.USE_TMS,
        "Train_PMS":   config.USE_PMS,    "Train_PLC": config.USE_PLC,
        "Eval_tStep":  config.USE_tStep,  "Eval_TMS":  config.USE_TMS,
        "Eval_PMS":    config.USE_PMS,    "Eval_PLC":  config.USE_PLC,
    }


def _append_evaluations_csv(model_type: str, hyperparams: str, epoch, val_mse,
                             metrics: dict, scaler_type: str, dur: str = "N/A") -> None:
    use_best = getattr(config, f"USE_BEST_{model_type.upper()}", False)
    row = {
        "Date":    _csv_date(),
        "Model":   model_type.upper(),
        "RMSE":    f"{metrics['RMSE [Nm]']:.4f}",
        "MAE":     f"{metrics['MAE [Nm]']:.4f}",
        "Max_Err": f"{metrics['Max Abs Error [Nm]']:.4f}",
        "Ep":      epoch,
        "Val_MSE": f"{val_mse:.6f}",
        "Dur":     dur,
        **_data_flags(),
        "Smooth":             config.SMOOTH_ACCEL,
        "Scaler":             scaler_type,
        "Excluded_Features":  _get_excluded_features(),
        "Window_Length":      _get_seq_len(model_type),
        "Hyperparams":        hyperparams,
        "Notes":              "",
        "Section":            model_type.upper(),
        "Use_Best":           use_best,
    }
    write_header = not _CSV_PATH.exists()
    with open(_CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"Results appended to {_CSV_PATH.name}")


def _append_evaluations_ensembles_csv(model_names: list[str], hyperparams: str,
                                      metrics: dict, scaler_label: str) -> None:
    row = {
        "Date":   _csv_date(),
        "Models": "/".join(n.upper() for n in model_names),
        "RMSE":    f"{metrics['RMSE [Nm]']:.4f}",
        "MAE":     f"{metrics['MAE [Nm]']:.4f}",
        "Max_Err": f"{metrics['Max Abs Error [Nm]']:.4f}",
        **_data_flags(),
        "Smooth":             config.SMOOTH_ACCEL,
        "Scaler":             scaler_label,
        "Excluded_Features":  _get_excluded_features(),
        "Window_Length":      "/".join(str(_get_seq_len(n)) for n in model_names),
        "Hyperparams":        hyperparams,
        "Notes":    "",
        "Section":  "Ensembles",
        "Use_Best": "/".join(
            str(getattr(config, f"USE_BEST_{n.upper()}", False)) for n in model_names
        ),
    }
    write_header = not _ENSEMBLES_CSV_PATH.exists()
    with open(_ENSEMBLES_CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_ENSEMBLES_CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"Results appended to {_ENSEMBLES_CSV_PATH.name}")


# ── Best-model persistence ────────────────────────────────────────────────────

_BEST_CKPT_DIR      = config.CHECKPOINT_DIR / "best_models"
_BEST_RESULTS_DIR   = config.RESULTS_DIR    / "best_models"
_BEST_ENSEMBLE_DIR  = config.RESULTS_DIR    / "best_ensembles"
_BEST_RMSE_MODELS   = _BEST_CKPT_DIR     / "best_rmse.json"
_BEST_RMSE_ENSEMBLES = _BEST_ENSEMBLE_DIR / "best_rmse.json"


def _all_types_used() -> bool:
    return all([config.USE_tStep, config.USE_PLC, config.USE_PMS, config.USE_TMS])


def _load_best_rmse(path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _maybe_save_best_single(model_type: str, rmse: float) -> None:
    if not _all_types_used():
        return
    _BEST_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    _BEST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    scaler = _scaler_for(model_type)
    key    = f"{model_type}_{scaler}"

    best = _load_best_rmse(_BEST_RMSE_MODELS)
    prev = best.get(key, float("inf"))
    if rmse >= prev:
        print(f"  {model_type.upper()} RMSE {rmse:.4f} Nm did not beat best {prev:.4f} Nm — not saved.")
        return

    best[key] = rmse
    _BEST_RMSE_MODELS.write_text(json.dumps(best, indent=2))

    for dst_name in [f"best_model_{model_type}_{scaler}.pt",
                     f"scaler_X_{model_type}_{scaler}.pkl",
                     f"scaler_y_{model_type}_{scaler}.pkl",
                     f"feature_names_{model_type}_{scaler}.npy"]:
        src = config.CHECKPOINT_DIR / dst_name
        if src.exists():
            shutil.copy2(src, _BEST_CKPT_DIR / dst_name)
        else:
            print(f"  Warning: {dst_name} not found in checkpoints/ — skipping.")
    for stem in [f"metrics_{model_type}_{scaler}.csv",
                 f"timeseries_{model_type}_{scaler}.png",
                 f"error_hist_{model_type}_{scaler}.png",
                 f"loss_history_{model_type}_{scaler}.csv"]:
        src = config.RESULTS_DIR / stem
        if src.exists():
            shutil.copy2(src, _BEST_RESULTS_DIR / stem)
    print(f"  New best {model_type.upper()} ({scaler}): {rmse:.4f} Nm (prev {prev:.4f}) — copied to best_models/")


def _maybe_save_best_ensemble(model_names: list[str], rmse: float, suffix: str) -> None:
    if not _all_types_used():
        return
    _BEST_ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)

    key  = "_".join(model_names)
    best = _load_best_rmse(_BEST_RMSE_ENSEMBLES)
    prev = best.get(key, float("inf"))
    if rmse >= prev:
        label = "/".join(m.upper() for m in model_names)
        print(f"  Ensemble {label} RMSE {rmse:.4f} Nm did not beat best {prev:.4f} Nm — not saved.")
        return

    best[key] = rmse
    _BEST_RMSE_ENSEMBLES.write_text(json.dumps(best, indent=2))

    for subdir, stem in [
        ("metrics/ensembles",       f"metrics_ensemble_{suffix}.csv"),
        ("timeseries_plots/ensembles", f"timeseries_ensemble_{suffix}.png"),
        ("error_hist_plots/ensembles", f"error_hist_ensemble_{suffix}.png"),
    ]:
        src = config.RESULTS_DIR / subdir / stem
        if src.exists():
            shutil.copy2(src, _BEST_ENSEMBLE_DIR / stem)
    label = "/".join(m.upper() for m in model_names)
    print(f"  New best ensemble {label}: {rmse:.4f} Nm (prev {prev:.4f}) — copied to best_ensembles/")


# ── Public evaluation functions ───────────────────────────────────────────────

def evaluate_single(model_type: str, device: torch.device,
                    test_loader=None, scaler_y=None, scaler_X=None, dur: str = "N/A") -> None:
    config.RESULTS_DIR.mkdir(exist_ok=True)
    model, best_epoch, best_val, ckpt_cfg = load_checkpoint(model_type, device)
    print(f"Loaded {model_type.upper()} checkpoint (epoch {best_epoch}, val MSE {best_val:.6f})")

    if test_loader is None or scaler_y is None:
        scaler_X, scaler_y = _load_model_scalers(model_type)
        test_loader = _build_test_loader(scaler_X, scaler_y, seq_len=ckpt_cfg.get("seq_len"))
    elif scaler_X is None:
        scaler_X, _ = _load_model_scalers(model_type)

    print("Running inference …")
    y_pred_sc, y_true_sc = run_inference(model, test_loader, device)
    y_pred = _inverse(scaler_y, y_pred_sc)
    y_true = _inverse(scaler_y, y_true_sc)

    scaler  = _scaler_for(model_type)
    metrics = compute_metrics(y_true, y_pred)
    _print_metrics_table({model_type.upper(): metrics})

    for regime in getattr(config, "EVAL_REGIMES", []):
        if not getattr(config, f"USE_{regime[0].upper()}", True):
            continue
        rmse_val, n = _regime_rmse(y_true, y_pred, test_loader, scaler_X, regime)
        if not np.isnan(rmse_val):
            pct = 100.0 * n / len(y_true)
            print(f"  Regime '{regime[0]}'  N={n} ({pct:.1f}%)  RMSE = {rmse_val:.4f} Nm")

    seq_len     = ckpt_cfg.get("seq_len") or config.SEQ_LEN
    torque_stds = _compute_torque_stds(seq_len)
    if len(torque_stds) == len(y_true):
        for name, lo, hi in getattr(config, "TORQUE_STD_REGIMES", []):
            if not getattr(config, f"USE_{name.upper()}", True):
                continue
            mask = np.ones(len(y_true), dtype=bool)
            if lo is not None:
                mask &= torque_stds >= lo
            if hi is not None:
                mask &= torque_stds < hi
            n = int(mask.sum())
            if n > 0:
                rmse_val = float(np.sqrt(np.mean((y_pred[mask] - y_true[mask]) ** 2)))
                pct = 100.0 * n / len(y_true)
                print(f"  Regime '{name}'  N={n} ({pct:.1f}%)  RMSE = {rmse_val:.4f} Nm")

    _save_metrics_csv(
        config.RESULTS_DIR / "metrics" / "singular" / f"metrics_{model_type}_{scaler}.csv",
        {model_type.upper(): metrics},
    )
    #plot_timeseries(y_true, y_pred,
    #                save_path=config.RESULTS_DIR / "timeseries_plots" / "singular" / f"timeseries_{model_type}_{scaler}.png")
    #plot_error_hist(y_true, y_pred,
    #                save_path=config.RESULTS_DIR / "error_hist_plots" / "singular" / f"error_hist_{model_type}_{scaler}.png")
    hp = _format_hyperparams(model_type, ckpt_cfg)
    _append_evaluations_md(
        model=model_type.upper(),
        hyperparams=hp,
        epoch_str=str(best_epoch),
        val_mse_str=f"{best_val:.6f}",
        metrics=metrics,
        scaler_type=scaler,
        dur=dur,
    )
    _append_evaluations_csv(
        model_type=model_type,
        hyperparams=hp,
        epoch=best_epoch,
        val_mse=best_val,
        metrics=metrics,
        scaler_type=scaler,
        dur=dur,
    )
    if config.SAVE_BEST == True:
        _maybe_save_best_single(model_type, metrics["RMSE [Nm]"])


def evaluate_ensemble(model_names: list[str], device: torch.device) -> None:
    config.RESULTS_DIR.mkdir(exist_ok=True)
    models: dict[str, torch.nn.Module] = {}
    ckpt_cfgs: dict[str, dict] = {}
    for name in model_names:
        m, epoch, val, cfg = load_checkpoint(name, device)
        models[name] = m
        ckpt_cfgs[name] = {**cfg, "_epoch": epoch, "_val_mse": val}
        print(f"Loaded {name.upper()} checkpoint (epoch {epoch}, val MSE {val:.6f})")

    print("Running inference …")
    max_seq_len = max(_get_seq_len(n) for n in model_names)
    nm_preds: dict[str, np.ndarray] = {}
    y_true = None
    for name, m in models.items():
        scaler_X, scaler_y = _load_model_scalers(name)
        test_loader = _build_test_loader(scaler_X, scaler_y, seq_len=max_seq_len)
        p_sc, y_true_sc = run_inference(m, test_loader, device, model_seq_len=_get_seq_len(name))
        nm_preds[name] = _inverse(scaler_y, p_sc)
        if y_true is None:
            y_true = _inverse(scaler_y, y_true_sc)

    assert y_true is not None, "No models loaded — model_names list was empty."
    preds = nm_preds
    y_ens = np.mean(list(preds.values()), axis=0)

    rows = {name.upper(): compute_metrics(y_true, p) for name, p in preds.items()}
    rows["Ensemble"] = compute_metrics(y_true, y_ens)
    _print_metrics_table(rows)

    suffix       = "_".join(model_names)
    scaler_label = "/".join(_scaler_for(n) for n in model_names)
    hp = "/".join(f"{n.upper()}({_format_hyperparams(n, ckpt_cfgs[n])})" for n in model_names)
    _save_metrics_csv(config.RESULTS_DIR / "metrics" / "ensembles" / f"metrics_ensemble_{suffix}.csv", rows)
    #plot_timeseries_ensemble(y_true, preds, y_ens,
    #                         save_path=config.RESULTS_DIR / "timeseries_plots" / "ensembles" / f"timeseries_ensemble_{suffix}.png")
    #plot_error_hist_ensemble(y_true, preds, y_ens,
    #                         save_path=config.RESULTS_DIR / "error_hist_plots" / "ensembles" / f"error_hist_ensemble_{suffix}.png")
    _append_evaluations_md(
        model="/".join(n.upper() for n in model_names),
        hyperparams=hp,
        epoch_str="---",
        val_mse_str=8 * "-",
        metrics=rows["Ensemble"],
        scaler_type=scaler_label,
    )
    _append_evaluations_ensembles_csv(
        model_names=model_names,
        hyperparams=hp,
        metrics=rows["Ensemble"],
        scaler_label=scaler_label,
    )
    if config.SAVE_BEST == True:
        _maybe_save_best_ensemble(model_names, rows["Ensemble"]["RMSE [Nm]"], suffix)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = get_device()

    if args.ensemble is not None:
        evaluate_ensemble(_ensemble_model_names(args.ensemble), device)
    else:
        evaluate_single(args.model, device)


if __name__ == "__main__":
    main()
