"""Filter-threshold comparison — train or evaluate with custom data filters.

Modes
-----
    python experiments/_comparison.py            # train MLP/GRU/WH, eval on own test split
    python experiments/_comparison.py --force    # retrain even if checkpoints exist
    python experiments/_comparison.py --eval     # eval best models (checkpoints/best_models/)
                                                 # on the filtered data defined below

Edit the Configuration block at the top to set your filters and profiles.
Checkpoints saved to: checkpoints/filter_comparison/<NAME>/
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader as TDL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from data_utils import ImportData
from preprocessing import (
    ActuatorDataset, _get_feature_cols, _get_scaler, _get_seq_len,
    _make_windows, _split_df, create_scaler,
)
from experiments._literature_common import build_model, get_device

MODEL_TYPES = ("mlp", "gru", "wh")


# ══════════════════════════════════════════════════════════════════════════════
# Configuration — edit these
# ══════════════════════════════════════════════════════════════════════════════

NAME = "per_profile"        # checkpoint subdir under checkpoints/filter_comparison/

# Which profile types to load from each data directory.
# Set a list to [] to skip that directory entirely.
LOAD_MAIN    = ["PLC", "PMS", "TMS", "tStep"]
LOAD_CRASHES = ["TMS", "tStep"]
LOAD_OTHER   = ["PMS", "TMS", "tStep", "tStep CmdErrs"]

# accelAct threshold (rad/s²), applied with a ±100-sample sliding window.
# Set to None to disable. Per-profile dict overrides the global value for that type.
MAX_ACCEL             = 300.0
MAX_ACCEL_PER_PROFILE = {"PLC": 100.0, "PMS": 500.0, "TMS": 300.0, "tStep": 300.0}

# velDes threshold (rad/s), applied as a row-level magnitude filter.
# Set to None to disable.
MAX_VEL_DES             = None
MAX_VEL_DES_PER_PROFILE: dict = {}

# ══════════════════════════════════════════════════════════════════════════════


CKPT_DIR = config.CHECKPOINT_DIR / "filter_comparison" / NAME


# ── Data loading ───────────────────────────────────────────────────────────────

def _window_filter(df: pd.DataFrame, col: str, threshold: float) -> pd.DataFrame:
    """Drop rows where any sample in a ±100-sample window exceeds threshold."""
    exceeds = df[col].abs() > threshold
    contaminated = exceeds.rolling(window=201, center=True, min_periods=1).max().astype(bool)
    return df[~contaminated].reset_index(drop=True)


def _apply_filters(dfs: list) -> list:
    out = []
    for df in dfs:
        profile = df["type"].iloc[0] if "type" in df.columns else None
        ma = MAX_ACCEL_PER_PROFILE.get(profile, MAX_ACCEL) if profile else MAX_ACCEL
        mv = MAX_VEL_DES_PER_PROFILE.get(profile, MAX_VEL_DES) if profile else MAX_VEL_DES
        if ma is not None:
            df = _window_filter(df, "accelAct", ma)
        if mv is not None:
            df = df[df["velDes"].abs() <= mv].reset_index(drop=True)
        out.append(df)
    return out


def _load_dfs() -> list:
    orig = config.maxAccel
    config.maxAccel = None      # suppress global filter; we apply ours below
    try:
        loader = ImportData(
            zero_offset=config.ZERO_OFFSET,
            units=config.UNITS,
            path=str(config.DATA_PATH),
        )
        dfs = []
        if LOAD_MAIN:
            dfs.extend(loader.importMain(LOAD_MAIN))
        if LOAD_CRASHES:
            dfs.extend(loader.importFails(LOAD_CRASHES))
        if LOAD_OTHER:
            dfs.extend(loader.importOther(LOAD_OTHER))
    finally:
        config.maxAccel = orig

    assert dfs, "No data loaded — check LOAD_MAIN / LOAD_CRASHES / LOAD_OTHER."

    if config.SMOOTH_ACCEL and "accelAct" in config.FEATURE_COLS:
        from scipy.signal import savgol_filter
        for df in dfs:
            df.loc[:, "accelAct"] = savgol_filter(
                df["accelAct"].values,
                window_length=config.SG_WINDOW,
                polyorder=config.SG_POLYORDER,
                mode="interp",
            )

    return _apply_filters(dfs)


# ── Dataset construction ───────────────────────────────────────────────────────

def _build_all(dfs: list, model_type: str,
               scaler_X=None, scaler_y=None, seq_len: Optional[int] = None):
    """Split, scale, and window dfs. Fits new scalers when not provided.

    Returns (train_ds, val_ds, test_ds, scaler_X, scaler_y, n_features).
    """
    feat_cols  = _get_feature_cols()
    n_features = len(feat_cols)
    if seq_len is None:
        seq_len = _get_seq_len(model_type)
    scaler_type = _get_scaler(model_type)

    tr_X, tr_y, va_X, va_y, te_X, te_y = [], [], [], [], [], []
    for df in dfs:
        td, vd, ed = _split_df(df, config.TRAIN_RATIO, config.VAL_RATIO, seq_len)
        for Xbuf, ybuf, split in [(tr_X, tr_y, td), (va_X, va_y, vd), (te_X, te_y, ed)]:
            Xbuf.append(split[feat_cols].values.astype(np.float32))
            ybuf.append(split[config.TARGET_COL].values.astype(np.float32))

    if scaler_X is None:
        X_all = np.concatenate(tr_X) if tr_X else np.empty((0, n_features), np.float32)
        y_all = np.concatenate(tr_y) if tr_y else np.empty((0,), np.float32)
        scaler_X = create_scaler(scaler_type).fit(X_all)
        scaler_y = StandardScaler().fit(y_all.reshape(-1, 1))

    assert scaler_X is not None and scaler_y is not None
    sx, sy = scaler_X, scaler_y

    def _ds(Xp, yp):
        xws, yws = [], []
        for X, y in zip(Xp, yp):
            if not len(X):
                continue
            xw, yw = _make_windows(
                sx.transform(X).astype(np.float32),
                sy.transform(y.reshape(-1, 1)).ravel().astype(np.float32),
                seq_len,
            )
            if len(xw):
                xws.append(xw); yws.append(yw)
        if not xws:
            return ActuatorDataset(
                np.empty((0, seq_len, n_features), np.float32),
                np.empty((0,), np.float32),
            )
        return ActuatorDataset(np.concatenate(xws), np.concatenate(yws))

    return _ds(tr_X, tr_y), _ds(va_X, va_y), _ds(te_X, te_y), scaler_X, scaler_y, n_features


# ── Metrics ────────────────────────────────────────────────────────────────────

def _rmse(model: nn.Module, ds: ActuatorDataset,
          scaler_y, device: torch.device) -> tuple[float, int]:
    if not len(ds):
        return float("nan"), 0
    preds, targets = [], []
    model.eval()
    with torch.no_grad():
        for X, y in TDL(ds, batch_size=2048, shuffle=False):
            preds.append(model(X.to(device)).cpu().numpy())
            targets.append(y.numpy())
    p = scaler_y.inverse_transform(np.concatenate(preds).reshape(-1, 1)).ravel()
    t = scaler_y.inverse_transform(np.concatenate(targets).reshape(-1, 1)).ravel()
    return float(np.sqrt(np.mean((p - t) ** 2))), len(p)


# ── Train mode ─────────────────────────────────────────────────────────────────

def _train_model(mt: str, dfs: list, device: torch.device, force: bool) -> dict:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{mt}.pt"
    sx_path   = CKPT_DIR / f"{mt}_scaler_X.pkl"
    sy_path   = CKPT_DIR / f"{mt}_scaler_y.pkl"

    seq_len    = _get_seq_len(mt)
    n_features = len(_get_feature_cols())
    model_dev  = torch.device("cpu") if mt == "wh" else device

    train_ds, val_ds, test_ds, scaler_X, scaler_y, _ = _build_all(dfs, mt)
    print(f"  {mt.upper()}: train={len(train_ds):,}  val={len(val_ds):,}  test={len(test_ds):,}")

    model = build_model(mt, n_features, seq_len)
    if mt != "wh":
        model.to(model_dev)

    best_epoch, best_val = 1, float("inf")

    if ckpt_path.exists() and sx_path.exists() and not force:
        print(f"    [resume] loading {ckpt_path.name}")
        ckpt = torch.load(ckpt_path, map_location=model_dev, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        best_epoch = ckpt["epoch"]
        best_val   = ckpt["val_loss"]
        scaler_X   = joblib.load(sx_path)
        scaler_y   = joblib.load(sy_path)
        _, _, test_ds, _, _, _ = _build_all(dfs, mt, scaler_X, scaler_y)
    else:
        assert len(train_ds), f"Empty training set (NAME='{NAME}')."

        tr_ld = TDL(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, drop_last=True)
        va_ld = TDL(val_ds, batch_size=config.BATCH_SIZE, shuffle=False) if len(val_ds) else None

        crit  = nn.MSELoss()
        optim = torch.optim.Adam(model.parameters(), lr=config.LR,
                                  weight_decay=config.WEIGHT_DECAY)
        if mt == "wh":
            sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lambda _: 1.0)
        else:
            sched = torch.optim.lr_scheduler.OneCycleLR(
                optim, max_lr=config.ONE_CYCLE_MAX_LR,
                total_steps=max(1, len(tr_ld)) * config.MAX_EPOCHS,
            )

        pat = 0
        t0  = time.perf_counter()
        for epoch in range(1, config.MAX_EPOCHS + 1):
            model.train()
            tr_loss = 0.0
            for X, y in tr_ld:
                X, y = X.to(model_dev), y.to(model_dev)
                optim.zero_grad()
                loss = crit(model(X), y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
                optim.step(); sched.step()
                tr_loss += loss.item() * len(X)
            tr_loss /= max(1, len(train_ds))

            if va_ld:
                model.eval()
                va_loss = 0.0
                with torch.no_grad():
                    for X, y in va_ld:
                        va_loss += crit(model(X.to(model_dev)), y.to(model_dev)).item() * len(X)
                va_loss /= max(1, len(val_ds))
            else:
                va_loss = tr_loss

            improved = va_loss < best_val
            tag = " [saved]" if improved else f" (pat {pat+1}/{config.PATIENCE})"
            print(f"    Epoch {epoch:3d} | tr {tr_loss:.6f} | va {va_loss:.6f}{tag}")

            if improved:
                best_val, best_epoch, pat = va_loss, epoch, 0
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                            "val_loss": va_loss,
                            "config": {"seq_len": seq_len, "n_features": n_features,
                                       "scaler_type": _get_scaler(mt)}},
                           ckpt_path)
                joblib.dump(scaler_X, sx_path)
                joblib.dump(scaler_y, sy_path)
            else:
                pat += 1
                if pat >= config.PATIENCE:
                    print(f"    Early stop at epoch {epoch}.")
                    break

        print(f"    done in {time.perf_counter()-t0:.1f}s  best_val={best_val:.6f}")
        model.load_state_dict(
            torch.load(ckpt_path, map_location=model_dev, weights_only=False)["model_state_dict"]
        )

    rmse, n = _rmse(model, test_ds, scaler_y, model_dev)
    print(f"    RMSE = {rmse:.4f} Nm  (n={n:,})")
    return {"rmse": rmse, "n_test": n, "epoch": best_epoch, "val_loss": best_val}


# ── Eval mode (best_models/) ───────────────────────────────────────────────────

def _eval_best(dfs: list, device: torch.device) -> dict:
    """Load each best-model checkpoint, evaluate on the filtered test split."""
    results = {}
    preds_nm: dict[str, np.ndarray] = {}
    y_true_ref: np.ndarray | None = None

    for mt in MODEL_TYPES:
        scaler_str = _get_scaler(mt)
        bdir = config.BEST_CHECKPOINT_DIR
        ckpt_path = bdir / f"best_model_{mt}_{scaler_str}.pt"
        sx_path   = bdir / f"scaler_X_{mt}_{scaler_str}.pkl"
        sy_path   = bdir / f"scaler_y_{mt}_{scaler_str}.pkl"

        assert ckpt_path.exists(), f"Missing: {ckpt_path}"
        assert sx_path.exists(),   f"Missing: {sx_path}"

        model_dev = torch.device("cpu") if mt == "wh" else device
        ckpt      = torch.load(ckpt_path, map_location=model_dev, weights_only=False)
        cfg       = ckpt["config"]
        seq_len   = cfg["seq_len"]      # use the seq_len the model was actually trained with
        n_feat    = cfg["n_features"]

        scaler_X = joblib.load(sx_path)
        scaler_y = joblib.load(sy_path)

        # Build test split using the checkpoint's own scaler and seq_len.
        _, _, test_ds, _, _, _ = _build_all(dfs, mt, scaler_X, scaler_y, seq_len=seq_len)

        model = build_model(mt, n_feat, seq_len)
        if mt != "wh":
            model.to(model_dev)
        model.load_state_dict(ckpt["model_state_dict"])

        rmse, n = _rmse(model, test_ds, scaler_y, model_dev)
        print(f"  {mt.upper()}: RMSE = {rmse:.4f} Nm  (n={n:,}  epoch={ckpt['epoch']})")
        results[mt] = {"rmse": rmse, "n_test": n, "epoch": ckpt["epoch"]}

        # Collect aligned predictions for ensemble (common seq_len = max).
        # We'll recompute ensemble below using individual model predictions.
        preds_nm[mt] = _collect_preds(model, test_ds, scaler_y, model_dev)
        if y_true_ref is None:
            y_true_ref = _collect_true(test_ds, scaler_y)

    # Ensemble: only if all predictions align in length.
    lens = {mt: len(v) for mt, v in preds_nm.items()}
    if len(set(lens.values())) == 1 and y_true_ref is not None:
        y_ens = np.mean(list(preds_nm.values()), axis=0)
        ens_rmse = float(np.sqrt(np.mean((y_ens - y_true_ref) ** 2)))
        print(f"  ENSEMBLE: RMSE = {ens_rmse:.4f} Nm")
        results["ensemble"] = {"rmse": ens_rmse, "n_test": len(y_true_ref)}
    else:
        print("  (Ensemble skipped — test sets differ in length across models.)")

    return results


def _collect_preds(model: nn.Module, ds: ActuatorDataset,
                   scaler_y, device: torch.device) -> np.ndarray:
    if not len(ds):
        return np.array([])
    out = []
    model.eval()
    with torch.no_grad():
        for X, _ in TDL(ds, batch_size=2048, shuffle=False):
            out.append(model(X.to(device)).cpu().numpy())
    return scaler_y.inverse_transform(np.concatenate(out).reshape(-1, 1)).ravel()


def _collect_true(ds: ActuatorDataset, scaler_y) -> np.ndarray:
    if not len(ds):
        return np.array([])
    ys = []
    for _, y in TDL(ds, batch_size=2048, shuffle=False):
        ys.append(y.numpy())
    return scaler_y.inverse_transform(np.concatenate(ys).reshape(-1, 1)).ravel()


# ── Reporting ──────────────────────────────────────────────────────────────────

def _print_results(results: dict, header: str) -> None:
    print(f"\n{'─'*50}\n{header}\n{'─'*50}")
    print(f"  {'Model':<12s}{'RMSE [Nm]':>12s}{'N test':>12s}")
    for mt, r in results.items():
        print(f"  {mt.upper():<12s}{r['rmse']:>12.4f}{r.get('n_test',0):>12,}")
    print("─" * 50)


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval",  action="store_true",
                   help="Evaluate best models (checkpoints/best_models/) on filtered data. "
                        "Does not train.")
    p.add_argument("--force", action="store_true",
                   help="Force retraining even if checkpoints exist (train mode only).")
    return p.parse_args()


def main() -> None:
    args   = parse_args()
    device = get_device()
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    print(f"Device : {device}")
    print(f"\nFilter config:")
    print(f"  MAX_ACCEL             = {MAX_ACCEL}")
    print(f"  MAX_ACCEL_PER_PROFILE = {MAX_ACCEL_PER_PROFILE}")
    print(f"  MAX_VEL_DES           = {MAX_VEL_DES}")
    print(f"  MAX_VEL_DES_PER_PROFILE = {MAX_VEL_DES_PER_PROFILE}")
    print(f"  LOAD_MAIN    = {LOAD_MAIN}")
    print(f"  LOAD_CRASHES = {LOAD_CRASHES}")
    print(f"  LOAD_OTHER   = {LOAD_OTHER}")

    print("\nLoading and filtering data …")
    dfs    = _load_dfs()
    n_rows = sum(len(df) for df in dfs)
    print(f"  {len(dfs)} files | {n_rows:,} rows after filtering")

    if args.eval:
        print(f"\n{'═'*50}")
        print(f"  Eval: checkpoints/best_models/ on filtered data")
        print(f"{'═'*50}")
        results = _eval_best(dfs, device)
        _print_results(results, f"best_models → filtered data  (NAME='{NAME}')")
    else:
        print(f"\n{'═'*50}")
        print(f"  Training  (NAME='{NAME}')  →  {CKPT_DIR}")
        print(f"{'═'*50}")
        results = {}
        for mt in MODEL_TYPES:
            print(f"\n── {mt.upper()} ──")
            results[mt] = _train_model(mt, dfs, device, force=args.force)
        _print_results(results, f"Train results  (NAME='{NAME}')")


if __name__ == "__main__":
    main()
