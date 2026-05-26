"""Shared helpers for literature-comparison scripts (hwangbo / zhu).

Filter pipeline
---------------
Each literature comparison restricts the data to a subset matching the
reference paper's actuator and excitation profile:

    profile filter      — DataFrames whose `type` column ∈ allowed set
    regime filter       — target sample's motion regime (rolling-std of torAct)
    constraint filter   — additional per-sample bounds on raw features
                          (e.g. |posDes| ≤ 1.5, |accelAct| ≤ 140 for Zhu)

The filter mask is applied at the *target-sample* level: windows still draw
their context from the contiguous time series (which matches realistic
deployment), but only windows whose target sample passes the filter are
used for training loss and evaluation RMSE.

Modes
-----
    evaluate  — load existing best MLP/GRU checkpoints, mask predictions,
                compute filtered RMSE.
    retrain   — train fresh MLP & GRU on filtered training windows (using the
                same train/val/test chronological split as the main pipeline,
                restricted to allowed profiles), then evaluate on filtered
                test windows.

Ensemble alignment
------------------
MLP and GRU use different SEQ_LEN values (20 / 15). To ensemble cleanly the
test windows are built once with `max(seq_len_mlp, seq_len_gru)`, and each
model trims to its own seq_len at inference. Both models then predict on
the same set of target sample positions, so a simple mean ensemble is valid.
"""

from __future__ import annotations

import csv
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader as TDL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from preprocessing import (
    ActuatorDataset,
    _get_feature_cols,
    _get_scaler,
    _get_seq_len,
    _load_dataframes,
    _make_windows,
    _split_df,
    create_scaler,
)
from sklearn.preprocessing import StandardScaler
from models import ActuatorGRU, WindowedMLP, WienerHammersteinNet


MODEL_TYPES = ("mlp", "gru", "wh")


# ── Regime classification (mirrors diagnostics/test2_regime_residuals) ──────────

ROLLING_WINDOW_SAMPLES = 200
OSCILLATION_STD_NM = 20.0
REST_STD_NM = 5.0


def classify_regimes_within_df(tor_act: np.ndarray) -> np.ndarray:
    """Per-sample regime label using rolling std of `torAct` within a single df."""
    s = pd.Series(tor_act)
    rstd = s.rolling(ROLLING_WINDOW_SAMPLES, center=True, min_periods=1).std().values
    regimes = np.full(len(tor_act), "transition", dtype=object)
    oscill = rstd > OSCILLATION_STD_NM
    quiet  = rstd < REST_STD_NM
    regimes[quiet]  = "rest"
    regimes[oscill] = "oscillation"
    return regimes


# ── Filter spec ────────────────────────────────────────────────────────────────

@dataclass
class LiteratureFilter:
    """Defines which samples count toward the filtered RMSE.

    Attributes
    ----------
    name           : short identifier used in output paths.
    peak_torque_nm : actuator peak torque from the reference paper (Nm).
    load_profiles  : profile types loaded into the working set. Files of types
                     outside this tuple are skipped entirely.
    mask_fn        : callable(df) -> bool ndarray of length len(df).
                     Returns True for every row that should count toward the
                     filtered RMSE. Receives the full df (including 'type'
                     column) so it can implement per-profile logic.
    description    : human-readable summary for the report.
    """
    name: str
    peak_torque_nm: float
    load_profiles: tuple[str, ...]
    mask_fn: Callable[[pd.DataFrame], np.ndarray]
    description: str = ""


# ── Internal: build aligned filtered test arrays ───────────────────────────────

def _row_mask_for_df(filt: LiteratureFilter, df: pd.DataFrame) -> np.ndarray:
    m = filt.mask_fn(df)
    assert len(m) == len(df), (
        f"mask_fn returned length {len(m)} but df has {len(df)} rows."
    )
    return m.astype(bool)


def _profile_match(filt: LiteratureFilter, df: pd.DataFrame) -> bool:
    return "type" not in df.columns or df["type"].iloc[0] in filt.load_profiles


def build_aligned_test_arrays(filt: LiteratureFilter, window_seq_len: int,
                               feat_cols: list[str]):
    """Build test windows with `window_seq_len` (target positions shared across
    callers) along with raw y_true and the filter mask at those targets.

    Returns
    -------
    X_raw_concat : (N_rows_total, n_features)  unscaled  (per-df concatenated)
    target_idx_in_X  : (N_targets,) int  — indices into X_raw_concat for each
                                            target sample (one per window)
    y_true_target    : (N_targets,) float — target torAct values
    mask             : (N_targets,) bool  — filter mask
    """
    X_parts, target_local_lists, y_target_lists, mask_lists = [], [], [], []
    offset = 0
    for df in _load_dataframes():
        if not _profile_match(filt, df):
            continue
        _, _, test_df = _split_df(
            df, config.TRAIN_RATIO, config.VAL_RATIO, window_seq_len)
        if len(test_df) < window_seq_len:
            continue
        X_raw = test_df[feat_cols].values.astype(np.float32)
        y_raw = test_df[config.TARGET_COL].values.astype(np.float32)

        n_train_full = int(len(df) * config.TRAIN_RATIO)
        n_val_full   = int(len(df) * config.VAL_RATIO)
        # test_df starts at df index (n_train_full + n_val_full + window_seq_len - 1)
        # and runs to the end. row_mask aligned to test_df:
        full_mask = _row_mask_for_df(filt, df)
        test_row_slice = slice(
            n_train_full + n_val_full + window_seq_len - 1, len(df))
        row_mask = full_mask[test_row_slice]
        assert len(row_mask) == len(test_df)

        n_windows = len(test_df) - window_seq_len + 1
        target_in_test = np.arange(window_seq_len - 1,
                                    window_seq_len - 1 + n_windows)
        # target indices in the global concatenated X_raw_concat
        target_global = target_in_test + offset
        m = row_mask[target_in_test].astype(bool)

        X_parts.append(X_raw)
        target_local_lists.append(target_global)
        y_target_lists.append(y_raw[target_in_test])
        mask_lists.append(m)
        offset += len(X_raw)

    assert X_parts, (
        f"No test samples matched filter '{filt.name}' "
        f"(load_profiles={filt.load_profiles})."
    )
    X_raw_concat = np.concatenate(X_parts, axis=0)
    target_idx_in_X = np.concatenate(target_local_lists, axis=0)
    y_true_target   = np.concatenate(y_target_lists, axis=0)
    mask            = np.concatenate(mask_lists, axis=0)
    return X_raw_concat, target_idx_in_X, y_true_target, mask


def _windows_at_targets(X_scaled: np.ndarray, target_idx_in_X: np.ndarray,
                         window_seq_len: int) -> np.ndarray:
    """Vectorised gather of windows ending at each target index."""
    starts = target_idx_in_X - (window_seq_len - 1)
    offsets = np.arange(window_seq_len)
    idx = starts[:, None] + offsets[None, :]      # (N_targets, window_seq_len)
    return X_scaled[idx]                          # (N_targets, window_seq_len, n_features)


# ── Internal: build filtered training set ──────────────────────────────────────

def build_filtered_train_val(filt: LiteratureFilter, seq_len: int,
                              feat_cols: list[str], scaler_type: str):
    """Train + val datasets, filtered to `filt`, plus fitted scalers."""
    train_parts_X, train_parts_y, train_masks = [], [], []
    val_parts_X,   val_parts_y,   val_masks   = [], [], []
    all_train_X, all_train_y = [], []

    for df in _load_dataframes():
        if not _profile_match(filt, df):
            continue
        train_df, val_df, _ = _split_df(
            df, config.TRAIN_RATIO, config.VAL_RATIO, seq_len)
        full_mask = _row_mask_for_df(filt, df)
        n_train_full = int(len(df) * config.TRAIN_RATIO)
        n_val_full   = int(len(df) * config.VAL_RATIO)

        # Train split: df rows [0, n_train_full)
        if len(train_df) >= seq_len:
            X_raw = train_df[feat_cols].values.astype(np.float32)
            y_raw = train_df[config.TARGET_COL].values.astype(np.float32)
            row_mask = full_mask[0: n_train_full]
            assert len(row_mask) == len(train_df)
            n_windows = len(train_df) - seq_len + 1
            m = row_mask[seq_len - 1 : seq_len - 1 + n_windows].astype(bool)
            if m.any():
                train_parts_X.append(X_raw)
                train_parts_y.append(y_raw)
                train_masks.append(m)
            all_train_X.append(X_raw)
            all_train_y.append(y_raw)

        # Val split: df rows [n_train_full + seq_len - 1, n_train_full + n_val_full)
        if len(val_df) >= seq_len:
            X_raw = val_df[feat_cols].values.astype(np.float32)
            y_raw = val_df[config.TARGET_COL].values.astype(np.float32)
            row_mask = full_mask[
                n_train_full + seq_len - 1 : n_train_full + n_val_full]
            assert len(row_mask) == len(val_df)
            n_windows = len(val_df) - seq_len + 1
            m = row_mask[seq_len - 1 : seq_len - 1 + n_windows].astype(bool)
            if m.any():
                val_parts_X.append(X_raw)
                val_parts_y.append(y_raw)
                val_masks.append(m)

    assert train_parts_X, (
        f"No training windows passed filter '{filt.name}' "
        f"(load_profiles={filt.load_profiles})."
    )

    tr_X_cat = np.concatenate(all_train_X, axis=0)
    tr_y_cat = np.concatenate(all_train_y, axis=0)
    scaler_X = create_scaler(scaler_type).fit(tr_X_cat)
    scaler_y = StandardScaler().fit(tr_y_cat.reshape(-1, 1))

    def _windows_from(parts_X, parts_y, masks):
        Xw_list, yw_list = [], []
        for X_raw, y_raw, m in zip(parts_X, parts_y, masks):
            Xs = scaler_X.transform(X_raw).astype(np.float32)
            ys = scaler_y.transform(y_raw.reshape(-1, 1)).ravel().astype(np.float32)
            Xw, yw = _make_windows(Xs, ys, seq_len)
            if m.any():
                Xw_list.append(Xw[m])
                yw_list.append(yw[m])
        if not Xw_list:
            return ActuatorDataset(
                np.empty((0, seq_len, parts_X[0].shape[1]), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
        return ActuatorDataset(np.concatenate(Xw_list), np.concatenate(yw_list))

    train_ds = _windows_from(train_parts_X, train_parts_y, train_masks)
    val_ds   = (_windows_from(val_parts_X, val_parts_y, val_masks)
                if val_parts_X else ActuatorDataset(
                    np.empty((0, seq_len, tr_X_cat.shape[1]), dtype=np.float32),
                    np.empty((0,), dtype=np.float32)))
    return train_ds, val_ds, scaler_X, scaler_y


# ── Model factory ─────────────────────────────────────────────────────────────

def build_model(model_type: str, n_features: int, seq_len: int) -> nn.Module:
    if model_type == "mlp":
        return WindowedMLP(seq_len=seq_len, n_features=n_features,
                            hidden_size=config.MLP_HIDDEN_SIZE,
                            n_layers=config.MLP_N_LAYERS)
    if model_type == "wh":
        return WienerHammersteinNet(
            n_features=n_features,
            n_channels=config.WH_CHANNELS,
            na=config.WH_NA,
            nb=config.WH_NB,
            mlp_hidden=config.WH_MLP_HIDDEN,
            stable=config.WH_STABLE,
        )
    return ActuatorGRU(n_features=n_features,
                        hidden_size=config.GRU_HIDDEN_SIZE,
                        n_layers=config.GRU_N_LAYERS,
                        dropout=config.GRU_DROPOUT)


def build_model_from_ckpt(model_type: str, cfg: dict) -> nn.Module:
    """Rebuild a model from the `config` dict saved alongside a checkpoint."""
    if model_type == "mlp":
        return WindowedMLP(
            seq_len=cfg["seq_len"], n_features=cfg["n_features"],
            hidden_size=cfg.get("hidden_size", config.MLP_HIDDEN_SIZE),
            n_layers=cfg.get("n_layers", config.MLP_N_LAYERS),
        )
    if model_type == "wh":
        return WienerHammersteinNet(
            n_features=cfg["n_features"],
            n_channels=cfg.get("n_channels", config.WH_CHANNELS),
            mlp_hidden=cfg.get("mlp_hidden", config.WH_MLP_HIDDEN),
            stable=cfg.get("stable", config.WH_STABLE),
        )
    return ActuatorGRU(
        n_features=cfg["n_features"],
        hidden_size=cfg.get("hidden_size", config.GRU_HIDDEN_SIZE),
        n_layers=cfg.get("n_layers", config.GRU_N_LAYERS),
    )


def _batched_inference(model, X: np.ndarray, device, batch: int = 2048) -> np.ndarray:
    out = np.empty((len(X),), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(X), batch):
            e = min(s + batch, len(X))
            xb = torch.from_numpy(X[s:e]).float().to(device)
            out[s:e] = model(xb).cpu().numpy().ravel()
    return out


# ── Mode: evaluate ─────────────────────────────────────────────────────────────

def _ckpt_dir_for(mt: str) -> Path:
    """Mirror evaluate.py: respect USE_BEST_<MODEL> flags."""
    use_best = getattr(config, f"USE_BEST_{mt.upper()}", False)
    return config.BEST_CHECKPOINT_DIR if use_best else config.CHECKPOINT_DIR


def evaluate_existing(filt: LiteratureFilter, device: torch.device) -> dict:
    """Load best MLP/GRU/WH checkpoints, build aligned filtered test set,
    return per-model + ensemble predictions/RMSE."""
    feat_cols = _get_feature_cols()
    seq_lens = {mt: _get_seq_len(mt) for mt in MODEL_TYPES}
    max_seq_len = max(seq_lens.values())

    X_raw_concat, target_idx, y_true_target, mask = build_aligned_test_arrays(
        filt, max_seq_len, feat_cols)

    rows = {"_peak": filt.peak_torque_nm,
            "_seq_lens": seq_lens,
            "_n_targets_total": int(len(mask)),
            "_n_targets_filt":  int(mask.sum())}

    pred_per_model = {}
    for mt in MODEL_TYPES:
        bdir = _ckpt_dir_for(mt)
        scaler = _get_scaler(mt)
        ckpt_path = bdir / f"best_model_{mt}_{scaler}.pt"
        assert ckpt_path.exists(), f"Missing best checkpoint: {ckpt_path}"
        # WH is CPU-only (dynoNet uses scipy.signal under the hood).
        model_device = torch.device("cpu") if mt == "wh" else device
        ckpt = torch.load(ckpt_path, map_location=model_device, weights_only=False)
        cfg = ckpt["config"]
        scaler_X = joblib.load(bdir / f"scaler_X_{mt}_{scaler}.pkl")
        scaler_y = joblib.load(bdir / f"scaler_y_{mt}_{scaler}.pkl")

        model = build_model_from_ckpt(mt, cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        if mt != "wh":
            model.to(model_device)
        model.eval()

        Xs = scaler_X.transform(X_raw_concat).astype(np.float32)
        Xw = _windows_at_targets(Xs, target_idx, max_seq_len)
        # Trim to this model's own seq_len at the END of the window.
        Xw_trim = Xw[:, -cfg["seq_len"]:, :]
        pred_sc = _batched_inference(model, Xw_trim, model_device)
        y_pred = scaler_y.inverse_transform(pred_sc.reshape(-1, 1)).ravel()
        pred_per_model[mt] = y_pred

        rmse = _filtered_rmse(y_pred, y_true_target, mask)
        mae  = _filtered_mae(y_pred, y_true_target, mask)
        rows[mt] = {
            "model": mt,
            "rmse_filtered_nm":       rmse,
            "rmse_filtered_pct_peak": 100.0 * rmse / filt.peak_torque_nm,
            "mae_filtered_nm":        mae,
            "n_filtered":             int(mask.sum()),
        }

    # Ensemble — predictions are aligned to the same target positions.
    y_ens = np.mean([pred_per_model[mt] for mt in MODEL_TYPES], axis=0)
    rmse_e = _filtered_rmse(y_ens, y_true_target, mask)
    mae_e  = _filtered_mae(y_ens, y_true_target, mask)
    rows["ensemble"] = {
        "model": "ensemble",
        "rmse_filtered_nm":       rmse_e,
        "rmse_filtered_pct_peak": 100.0 * rmse_e / filt.peak_torque_nm,
        "mae_filtered_nm":        mae_e,
        "n_filtered":             int(mask.sum()),
    }
    return rows


# ── Mode: retrain ──────────────────────────────────────────────────────────────

def train_filtered(filt: LiteratureFilter, model_type: str, device: torch.device,
                    ckpt_dir: Path, force: bool = False) -> tuple[nn.Module, object, object]:
    """Train MLP or GRU from scratch on filtered windows.

    Returns (model, scaler_X, scaler_y).  Inference + RMSE is done separately
    in `retrain_and_evaluate` so all models share the same aligned test set.
    """
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    feat_cols = _get_feature_cols()
    seq_len = _get_seq_len(model_type)
    scaler_type = _get_scaler(model_type)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{filt.name}_{model_type}.pt"
    sx_path   = ckpt_dir / f"{filt.name}_{model_type}_scaler_X.pkl"
    sy_path   = ckpt_dir / f"{filt.name}_{model_type}_scaler_y.pkl"

    n_features = len(feat_cols)
    model_device = torch.device("cpu") if model_type == "wh" else device
    model = build_model(model_type, n_features, seq_len)
    if model_type != "wh":
        model.to(model_device)

    if ckpt_path.exists() and sx_path.exists() and sy_path.exists() and not force:
        print(f"  [resume] loading {ckpt_path.name}")
        ckpt = torch.load(ckpt_path, map_location=model_device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        scaler_X = joblib.load(sx_path)
        scaler_y = joblib.load(sy_path)
        return model, scaler_X, scaler_y

    print(f"\n── Retraining {model_type.upper()}  (filter={filt.name},"
          f" seq_len={seq_len}, scaler={scaler_type}) ──")
    train_ds, val_ds, scaler_X, scaler_y = build_filtered_train_val(
        filt, seq_len, feat_cols, scaler_type)
    print(f"  windows — train: {len(train_ds):,}  val: {len(val_ds):,}")
    assert len(train_ds) > 0, "Empty filtered training set."

    train_loader = TDL(train_ds, batch_size=config.BATCH_SIZE,
                        shuffle=True, drop_last=True)
    val_loader = (TDL(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)
                   if len(val_ds) else None)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR,
                                  weight_decay=config.WEIGHT_DECAY)
    if model_type == "wh":
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=config.ONE_CYCLE_MAX_LR,
            total_steps=max(1, len(train_loader)) * config.MAX_EPOCHS)

    best_val, patience_ctr = float("inf"), 0
    t0 = time.perf_counter()
    for epoch in range(1, config.MAX_EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(model_device), y.to(model_device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
            optimizer.step()
            scheduler.step()
            tr_loss += loss.item() * len(X)
        tr_loss /= max(1, len(train_ds))

        if val_loader is not None and len(val_ds):
            model.eval()
            va_loss = 0.0
            with torch.no_grad():
                for X, y in val_loader:
                    X, y = X.to(model_device), y.to(model_device)
                    va_loss += criterion(model(X), y).item() * len(X)
            va_loss /= len(val_ds)
        else:
            va_loss = tr_loss

        improved = va_loss < best_val
        tag = " [saved]" if improved else f" (pat {patience_ctr+1}/{config.PATIENCE})"
        print(f"  Epoch {epoch:3d} | train {tr_loss:.6f} | val {va_loss:.6f}{tag}")

        if improved:
            best_val, patience_ctr = va_loss, 0
            ckpt_cfg = {
                "seq_len":     seq_len,
                "n_features":  n_features,
                "hidden_size": (config.MLP_HIDDEN_SIZE if model_type == "mlp"
                                else config.GRU_HIDDEN_SIZE),
                "n_layers":    (config.MLP_N_LAYERS if model_type == "mlp"
                                else config.GRU_N_LAYERS),
                "scaler_type": scaler_type,
                "filter":      filt.name,
            }
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": va_loss,
                "model_type": model_type,
                "config": ckpt_cfg,
            }, ckpt_path)
            joblib.dump(scaler_X, sx_path)
            joblib.dump(scaler_y, sy_path)
        else:
            patience_ctr += 1
            if patience_ctr >= config.PATIENCE:
                print(f"  Early stop at epoch {epoch}.")
                break

    print(f"  trained in {time.perf_counter() - t0:.1f}s, best val={best_val:.6f}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, scaler_X, scaler_y


def retrain_and_evaluate(filt: LiteratureFilter, device: torch.device,
                          ckpt_dir: Path, force: bool) -> dict:
    """Train fresh MLP & GRU on filtered data and evaluate on the same
    aligned filtered test set (so ensembling is consistent)."""
    feat_cols = _get_feature_cols()
    seq_lens = {mt: _get_seq_len(mt) for mt in MODEL_TYPES}
    max_seq_len = max(seq_lens.values())

    X_raw_concat, target_idx, y_true_target, mask = build_aligned_test_arrays(
        filt, max_seq_len, feat_cols)

    rows = {"_peak": filt.peak_torque_nm,
            "_seq_lens": seq_lens,
            "_n_targets_total": int(len(mask)),
            "_n_targets_filt":  int(mask.sum())}

    pred_per_model = {}
    for mt in MODEL_TYPES:
        model, scaler_X, scaler_y = train_filtered(
            filt, mt, device, ckpt_dir, force=force)

        Xs = scaler_X.transform(X_raw_concat).astype(np.float32)
        Xw = _windows_at_targets(Xs, target_idx, max_seq_len)
        Xw_trim = Xw[:, -seq_lens[mt]:, :]
        pred_sc = _batched_inference(model, Xw_trim, device)
        y_pred = scaler_y.inverse_transform(pred_sc.reshape(-1, 1)).ravel()
        pred_per_model[mt] = y_pred

        rmse = _filtered_rmse(y_pred, y_true_target, mask)
        mae  = _filtered_mae(y_pred, y_true_target, mask)
        rows[mt] = {
            "model": mt,
            "rmse_filtered_nm":       rmse,
            "rmse_filtered_pct_peak": 100.0 * rmse / filt.peak_torque_nm,
            "mae_filtered_nm":        mae,
            "n_filtered":             int(mask.sum()),
        }

    y_ens = np.mean([pred_per_model[mt] for mt in MODEL_TYPES], axis=0)
    rmse_e = _filtered_rmse(y_ens, y_true_target, mask)
    mae_e  = _filtered_mae(y_ens, y_true_target, mask)
    rows["ensemble"] = {
        "model": "ensemble",
        "rmse_filtered_nm":       rmse_e,
        "rmse_filtered_pct_peak": 100.0 * rmse_e / filt.peak_torque_nm,
        "mae_filtered_nm":        mae_e,
        "n_filtered":             int(mask.sum()),
    }
    return rows


# ── Metrics ────────────────────────────────────────────────────────────────────

def _filtered_rmse(y_pred, y_true, mask) -> float:
    e = y_pred[mask] - y_true[mask]
    return float(np.sqrt(np.mean(e ** 2)))


def _filtered_mae(y_pred, y_true, mask) -> float:
    return float(np.mean(np.abs(y_pred[mask] - y_true[mask])))


# ── Reporting ──────────────────────────────────────────────────────────────────

def _print_rows(label: str, rows: dict):
    print(f"\n{label}:")
    print(f"  N target samples in filter: {rows['_n_targets_filt']:,} "
          f"/ {rows['_n_targets_total']:,} ({100.0 * rows['_n_targets_filt'] / max(1, rows['_n_targets_total']):.1f}%)")
    print(f"  {'Model':<10s}{'RMSE [Nm]':>14s}{'RMSE [% peak]':>16s}{'MAE [Nm]':>12s}")
    for key in ("mlp", "gru", "wh", "ensemble"):
        r = rows.get(key)
        if r is None:
            continue
        print(f"  {key.upper():<10s}"
              f"{r['rmse_filtered_nm']:>14.4f}"
              f"{r['rmse_filtered_pct_peak']:>16.3f}"
              f"{r['mae_filtered_nm']:>12.4f}")


def write_report(filt: LiteratureFilter, out_dir: Path,
                  eval_rows: dict | None, retrain_rows: dict | None):
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / f"literature_comparison_{filt.name}.md"
    csv_path = out_dir / f"literature_comparison_{filt.name}.csv"

    lines = [
        f"# Literature Comparison — {filt.name}",
        "",
        f"- Peak torque (Nm): **{filt.peak_torque_nm}**",
        f"- Loaded profiles:  {', '.join(filt.load_profiles)}",
    ]
    if filt.description:
        lines.append(f"- Filter:           {filt.description}")
    lines += [
        "",
        "RMSE values in Nm. `% peak` = 100 × RMSE / peak_torque.",
        "",
    ]

    def _section(title: str, rows: dict | None):
        if rows is None:
            return []
        out = [
            f"## {title}",
            "",
            f"- N target samples passing filter: **{rows['_n_targets_filt']:,}** "
            f"of {rows['_n_targets_total']:,}",
            "",
            "| Model | Filtered RMSE [Nm] | Filtered RMSE [% peak] | MAE [Nm] |",
            "|---|---|---|---|",
        ]
        for key in ("mlp", "gru", "wh", "ensemble"):
            r = rows.get(key)
            if r is None:
                continue
            out.append(
                f"| {key.upper()} "
                f"| {r['rmse_filtered_nm']:.4f} "
                f"| {r['rmse_filtered_pct_peak']:.3f} "
                f"| {r['mae_filtered_nm']:.4f} |"
            )
        out.append("")
        return out

    lines += _section("Mode: evaluate (existing best models on filtered subset)",
                       eval_rows)
    lines += _section("Mode: retrain (fresh MLP+GRU+WH trained on filtered data)",
                       retrain_rows)
    md.write_text("\n".join(lines), encoding="utf-8")

    csv_rows = [("mode", "model", "rmse_nm", "rmse_pct_peak",
                 "mae_nm", "n_filtered_samples")]
    for mode_name, rows in (("evaluate", eval_rows), ("retrain", retrain_rows)):
        if rows is None:
            continue
        for key in ("mlp", "gru", "wh", "ensemble"):
            r = rows.get(key)
            if r is None:
                continue
            csv_rows.append((mode_name, key,
                              f"{r['rmse_filtered_nm']:.6f}",
                              f"{r['rmse_filtered_pct_peak']:.6f}",
                              f"{r['mae_filtered_nm']:.6f}",
                              str(r["n_filtered"])))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)
    print(f"\nWrote {md}")
    print(f"Wrote {csv_path}")


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_modes(filt: LiteratureFilter, modes: tuple[str, ...],
               ckpt_dir: Path, out_dir: Path, force: bool):
    device = get_device()
    print(f"Device: {device}")
    print(f"\nFilter: {filt.name}  peak={filt.peak_torque_nm} Nm  "
          f"load_profiles={filt.load_profiles}")
    if filt.description:
        print(f"  {filt.description}")

    eval_rows = None
    retrain_rows = None

    if "evaluate" in modes:
        print("\n══ Mode: evaluate (existing best models on filtered subset) ══")
        eval_rows = evaluate_existing(filt, device)
        _print_rows("Evaluate results", eval_rows)

    if "retrain" in modes:
        print("\n══ Mode: retrain (train MLP & GRU from scratch on filtered data) ══")
        retrain_rows = retrain_and_evaluate(filt, device, ckpt_dir, force=force)
        _print_rows("Retrain results", retrain_rows)

    write_report(filt, out_dir, eval_rows, retrain_rows)
