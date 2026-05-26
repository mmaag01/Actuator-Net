"""Shared utilities for the diagnostic scripts.

This module intentionally reuses the splitter, scaler, and window logic from
`dataset.py` rather than re-implementing any of it. Its job is to produce
test-split arrays that are *aligned with the per-window prediction targets*
so downstream scripts can compare predictions against raw channels
(torAct, torEst, t, file_name, …) sample by sample.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch  # type: ignore

# On Windows the default console/pipe encoding is cp1252, which cannot encode
# the ≥ / ≈ / × / — characters used in the printed summary blocks. Reconfigure
# stdout/stderr to UTF-8 so every diagnostic script can safely print Unicode,
# regardless of whether it's run interactively or via run_all.py's subprocess.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# Make the parent project importable regardless of CWD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from preprocessing import (  # noqa: E402
    _get_feature_cols,
    _load_dataframes,
    _make_windows,
    _split_df,
)
from models import ActuatorGRU, WindowedMLP, WienerHammersteinNet  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIGSIZE = (10, 6)
SAMPLE_HZ = 1000.0

# Consistent, thesis-ready plot style applied once at import time.
plt.rcParams.update({
    "figure.figsize": FIGSIZE,
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
})


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_scalers():
    sx = config.CHECKPOINT_DIR / "scaler_X.pkl"
    sy = config.CHECKPOINT_DIR / "scaler_y.pkl"
    assert sx.exists() and sy.exists(), (
        f"Scalers not found in {config.CHECKPOINT_DIR}. Run train.py first."
    )
    return joblib.load(sx), joblib.load(sy)


def load_models(device: torch.device):
    """Load the best MLP and GRU checkpoints."""
    mlp_path = config.CHECKPOINT_DIR / "best_model_mlp.pt"
    gru_path = config.CHECKPOINT_DIR / "best_model_gru.pt"
    assert mlp_path.exists(), f"Missing MLP checkpoint at {mlp_path}"
    assert gru_path.exists(), f"Missing GRU checkpoint at {gru_path}"

    mlp_ckpt = torch.load(mlp_path, map_location=device, weights_only=False)
    gru_ckpt = torch.load(gru_path, map_location=device, weights_only=False)

    mcfg = mlp_ckpt["config"]
    gcfg = gru_ckpt["config"]

    mlp = WindowedMLP(
        seq_len=mcfg["seq_len"],
        n_features=mcfg["n_features"],
        hidden_size=mcfg.get("hidden_size", config.MLP_HIDDEN_SIZE),
        n_layers=mcfg.get("n_layers", config.MLP_N_LAYERS),
    )
    mlp.load_state_dict(mlp_ckpt["model_state_dict"])
    mlp.to(device).eval()

    gru = ActuatorGRU(
        n_features=gcfg["n_features"],
        hidden_size=gcfg.get("hidden_size", config.GRU_HIDDEN_SIZE),
        n_layers=gcfg.get("n_layers", config.GRU_N_LAYERS),
    )
    gru.load_state_dict(gru_ckpt["model_state_dict"])
    gru.to(device).eval()

    return mlp, gru


def _find_best_scaler(model_type: str) -> str:
    """Return the scaler name with the lowest RMSE for model_type from best_rmse.json."""
    with open(config.BEST_CHECKPOINT_DIR / "best_rmse.json") as f:
        d = json.load(f)
    prefix = model_type + "_"
    candidates = {k[len(prefix):]: v for k, v in d.items() if k.startswith(prefix)}
    return min(candidates, key=lambda k: candidates[k])


def load_best_model_full(model_type: str, device: torch.device):
    """Load the best checkpoint for model_type from best_models/.

    Returns (model, scaler_X, scaler_y, seq_len).
    """
    scaler = _find_best_scaler(model_type)
    bdir = config.BEST_CHECKPOINT_DIR
    ckpt = torch.load(bdir / f"best_model_{model_type}_{scaler}.pt",
                      map_location=device, weights_only=False)
    cfg = ckpt["config"]
    seq_len = cfg["seq_len"]

    sx = joblib.load(bdir / f"scaler_X_{model_type}_{scaler}.pkl")
    sy = joblib.load(bdir / f"scaler_y_{model_type}_{scaler}.pkl")

    if model_type == "mlp":
        m = WindowedMLP(seq_len=seq_len, n_features=cfg["n_features"],
                        hidden_size=cfg.get("hidden_size", config.MLP_HIDDEN_SIZE),
                        n_layers=cfg.get("n_layers", config.MLP_N_LAYERS))
    elif model_type == "gru":
        m = ActuatorGRU(n_features=cfg["n_features"],
                        hidden_size=cfg.get("hidden_size", config.GRU_HIDDEN_SIZE),
                        n_layers=cfg.get("n_layers", config.GRU_N_LAYERS))
    else:
        m = WienerHammersteinNet(
            n_features=cfg["n_features"],
            n_channels=cfg.get("n_channels", config.WH_CHANNELS),
            mlp_hidden=cfg.get("mlp_hidden", config.WH_MLP_HIDDEN),
            stable=cfg.get("stable", config.WH_STABLE),
        )
    m.load_state_dict(ckpt["model_state_dict"])
    m.to(device).eval()
    print(f"  Loaded {model_type.upper()} (scaler={scaler}, seq_len={seq_len})")
    return m, sx, sy, seq_len


def build_test_arrays_best(device: torch.device | None = None) -> dict:
    """Like build_test_arrays but loads the best MLP/GRU/WH from best_models/.

    Each model uses its own scaler; alignment is done via max_seq_len so all
    three prediction arrays share the same y_true.
    """
    if device is None:
        device = get_device()
    cpu = torch.device("cpu")

    feature_cols = _get_feature_cols()
    dfs = _load_dataframes()

    mlp, sx_mlp, sy_mlp, sl_mlp = load_best_model_full("mlp", device)
    gru, sx_gru, sy_gru, sl_gru = load_best_model_full("gru", device)
    wh,  sx_wh,  sy_wh,  sl_wh  = load_best_model_full("wh",  cpu)

    max_sl = max(sl_mlp, sl_gru, sl_wh)

    y_true_parts, torEst_parts, t_parts, file_parts, raw_feat_parts = [], [], [], [], []
    Xw_mlp_parts, Xw_gru_parts, Xw_wh_parts = [], [], []

    for df in dfs:
        _, _, test_df = _split_df(df, config.TRAIN_RATIO, config.VAL_RATIO, max_sl)
        if len(test_df) < max_sl:
            continue

        X_raw = test_df[feature_cols].values.astype(np.float32)
        y_raw = test_df[config.TARGET_COL].values.astype(np.float32)
        tgt = slice(max_sl - 1, len(test_df))

        y_true_parts.append(y_raw[tgt])
        torEst_parts.append(test_df["torEst"].values.astype(np.float32)[tgt])
        t_parts.append(test_df["t"].values.astype(np.float32)[tgt])
        if "file_name" in test_df.columns:
            file_parts.append(test_df["file_name"].values[tgt].astype(str))
        else:
            file_parts.append(np.full(len(y_raw[tgt]), "unknown", dtype=object))
        raw_feat_parts.append(X_raw[tgt])

        for sx, sl, parts in [(sx_mlp, sl_mlp, Xw_mlp_parts),
                               (sx_gru, sl_gru, Xw_gru_parts),
                               (sx_wh,  sl_wh,  Xw_wh_parts)]:
            Xs = sx.transform(X_raw).astype(np.float32)
            Xw, _ = _make_windows(Xs, np.zeros(len(Xs), np.float32), max_sl)
            parts.append(Xw[:, -sl:, :])

    y_true       = np.concatenate(y_true_parts)
    torEst       = np.concatenate(torEst_parts)
    t            = np.concatenate(t_parts)
    file_name    = np.concatenate(file_parts)
    raw_features = np.concatenate(raw_feat_parts)
    X_mlp = np.concatenate(Xw_mlp_parts)
    X_gru = np.concatenate(Xw_gru_parts)
    X_wh  = np.concatenate(Xw_wh_parts)
    t_global = np.arange(len(y_true), dtype=np.float64) / SAMPLE_HZ

    pred_mlp = sy_mlp.inverse_transform(
        _batched_inference(mlp, X_mlp, device).reshape(-1, 1)).ravel()
    pred_gru = sy_gru.inverse_transform(
        _batched_inference(gru, X_gru, device).reshape(-1, 1)).ravel()
    pred_wh  = sy_wh.inverse_transform(
        _batched_inference(wh,  X_wh,  cpu).reshape(-1, 1)).ravel()

    return {
        "y_true":       y_true,
        "pred_mlp":     pred_mlp,
        "pred_gru":     pred_gru,
        "pred_wh":      pred_wh,
        "torEst":       torEst,
        "t":            t,
        "file_name":    file_name,
        "t_global":     t_global,
        "raw_features": raw_features,
        "feature_cols": feature_cols,
    }


def _batched_inference(model, X: np.ndarray, device, batch_size: int = 1024) -> np.ndarray:
    """Run the model over pre-windowed X without building a DataLoader."""
    out = np.empty((len(X),), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            end = min(start + batch_size, len(X))
            xb = torch.from_numpy(X[start:end]).float().to(device)
            yp = model(xb).cpu().numpy().ravel()
            out[start:end] = yp
    return out


def build_test_arrays(device: torch.device | None = None, run_models: bool = True) -> dict:
    """Rebuild the test split, align raw channels to prediction targets, run
    inference for MLP and GRU, and return a dict of equal-length arrays.

    Keys
    ----
    y_true         : np.ndarray  — measured torAct [Nm]
    pred_mlp       : np.ndarray  — MLP prediction [Nm]           (if run_models)
    pred_gru       : np.ndarray  — GRU prediction [Nm]           (if run_models)
    torEst         : np.ndarray  — torEst at the target sample [Nm]
    t              : np.ndarray  — per-file timestamp [s] at the target sample
    file_name      : np.ndarray  — string array of file_name per target sample
    t_global       : np.ndarray  — a monotonic, concatenated time axis [s]
                                   assuming 1 kHz (just cumulative index / SAMPLE_HZ,
                                   with small gaps between files for plotting)
    raw_features   : np.ndarray  — (N, n_features) unscaled feature row at the
                                   target sample. Column order matches
                                   `_get_feature_cols()`.
    feature_cols   : list[str]
    """
    if device is None:
        device = get_device()

    scaler_X, scaler_y = load_scalers()
    feature_cols = _get_feature_cols()
    seq_len = config.SEQ_LEN

    dfs = _load_dataframes()

    y_true_parts: list[np.ndarray] = []
    torEst_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    file_parts: list[np.ndarray] = []
    raw_feat_parts: list[np.ndarray] = []
    Xw_parts: list[np.ndarray] = []

    for df in dfs:
        _, _, test_df = _split_df(
            df, config.TRAIN_RATIO, config.VAL_RATIO, seq_len
        )
        if len(test_df) < seq_len:
            continue

        X_raw = test_df[feature_cols].values.astype(np.float32)
        y_raw = test_df[config.TARGET_COL].values.astype(np.float32)

        Xs = scaler_X.transform(X_raw).astype(np.float32)
        Xw, yw_scaled = _make_windows(Xs, np.zeros(len(Xs), dtype=np.float32), seq_len)

        # Raw (non-scaled) arrays aligned to the prediction targets.
        target_slice = slice(seq_len - 1, len(test_df))
        y_true_parts.append(y_raw[target_slice])
        torEst_parts.append(test_df["torEst"].values.astype(np.float32)[target_slice])
        t_parts.append(test_df["t"].values.astype(np.float32)[target_slice])
        if "file_name" in test_df.columns:
            file_parts.append(test_df["file_name"].values[target_slice].astype(str))
        else:
            file_parts.append(np.full(yw_scaled.shape[0], "unknown", dtype=object))
        raw_feat_parts.append(X_raw[target_slice])
        Xw_parts.append(Xw)

    assert Xw_parts, "No test windows produced — check the data split."

    y_true = np.concatenate(y_true_parts)
    torEst = np.concatenate(torEst_parts)
    t = np.concatenate(t_parts)
    file_name = np.concatenate(file_parts)
    raw_features = np.concatenate(raw_feat_parts, axis=0)
    X_windows = np.concatenate(Xw_parts, axis=0)

    # Monotonic global time (1 kHz), useful for plotting across all test samples.
    t_global = np.arange(len(y_true), dtype=np.float64) / SAMPLE_HZ

    out = {
        "y_true": y_true,
        "torEst": torEst,
        "t": t,
        "file_name": file_name,
        "t_global": t_global,
        "raw_features": raw_features,
        "feature_cols": feature_cols,
    }

    if run_models:
        mlp, gru = load_models(device)
        pred_mlp_sc = _batched_inference(mlp, X_windows, device)
        pred_gru_sc = _batched_inference(gru, X_windows, device)
        out["pred_mlp"] = scaler_y.inverse_transform(
            pred_mlp_sc.reshape(-1, 1)
        ).ravel()
        out["pred_gru"] = scaler_y.inverse_transform(
            pred_gru_sc.reshape(-1, 1)
        ).ravel()

    return out


def get_stored_rmse(model_type: str) -> float:
    """Return the best stored RMSE for model_type from best_rmse.json."""
    with open(config.BEST_CHECKPOINT_DIR / "best_rmse.json") as f:
        d = json.load(f)
    prefix = model_type + "_"
    candidates = {k: v for k, v in d.items() if k.startswith(prefix)}
    return float(min(candidates.values()))


def worst_error_window(err_abs: np.ndarray, n_samples: int) -> tuple[int, int]:
    """Same convolution-based worst-window helper that evaluate.py uses."""
    conv = np.convolve(err_abs, np.ones(n_samples) / n_samples, mode="valid")
    start = int(np.argmax(conv))
    return start, start + n_samples


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.sqrt((a0 ** 2).sum() * (b0 ** 2).sum()))
    if denom == 0.0:
        return 0.0
    return float((a0 * b0).sum() / denom)


def save_summary(name: str, lines: list[str]) -> str:
    """Render a boxed summary block. Returns the rendered string.

    Each test calls this at the end and also prints the block.
    `run_all.py` concatenates all blocks into SUMMARY.txt.
    """
    bar = "=" * 72
    header = f"[{name}]"
    body = "\n".join(lines)
    block = f"{bar}\n{header}\n{bar}\n{body}\n"
    return block
