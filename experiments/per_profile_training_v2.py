"""Per-profile model training using best-model configurations and scalers.

Trains one model per profile type (PLC, PMS, TMS, tStep) and architecture
(MLP, GRU, WH) using the pre-fitted scalers from checkpoints/best_models/.
Reports cross-profile generalization and produces heatmaps and a PLC
comparison plot for all three architectures.

Outputs
-------
experiments/outputs/per_profile_training.md
experiments/outputs/per_profile_training_curves.png
experiments/outputs/per_profile_cross_heatmap.png  (all 3 arches)
experiments/outputs/per_profile_plc_comparison.png (all 3 arches)

Checkpoints: checkpoints/per_profile/{profile}_{arch}.pt

Usage
-----
    python experiments/per_profile_training_v2.py [--force]
    --force  Retrain from scratch even if checkpoints exist.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader as TDL, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from preprocessing import _get_feature_cols, _load_dataframes, _make_windows, _split_df, _get_scaler
from models import ActuatorGRU, WindowedMLP, WienerHammersteinNet
from train import build_model, train_epoch, eval_epoch, count_parameters

OUTPUTS_DIR  = Path(__file__).resolve().parent / "outputs"
PER_PROF_DIR = config.PROJECT_ROOT / "checkpoints" / "per_profile"
BEST_CKPT_DIR = config.CHECKPOINT_DIR / "best_models"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
PER_PROF_DIR.mkdir(parents=True, exist_ok=True)

PROFILES = ["PLC", "PMS", "TMS", "tStep"]
ARCHS    = ["mlp", "gru", "wh"]

PROFILE_COLORS = {"PLC": "steelblue", "PMS": "seagreen",
                  "TMS": "darkorange", "tStep": "tomato"}
ARCH_LS  = {"mlp": "--", "gru": "-", "wh": "-."}
ARCH_COL = {"mlp": "tomato", "gru": "seagreen", "wh": "mediumpurple"}

SAMPLE_HZ = 1000.0

# Per-profile config flag overrides
PROFILE_FLAGS = {
    "PLC":   {"USE_PLC": True,  "USE_PMS": False, "USE_TMS": False, "USE_tStep": False},
    "PMS":   {"USE_PLC": False, "USE_PMS": True,  "USE_TMS": False, "USE_tStep": False},
    "TMS":   {"USE_PLC": False, "USE_PMS": False, "USE_TMS": True,  "USE_tStep": False},
    "tStep": {"USE_PLC": False, "USE_PMS": False, "USE_TMS": False, "USE_tStep": True},
}


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", nargs="?", const="all", default=None,
                   metavar="MODELS",
                   help="Retrain: bare --force retrains all; "
                        "--force mlp-wh retrains only those archs.")
    return p.parse_args()


def _parse_force(arg) -> set:
    """Return the set of arch names to retrain, or empty set if none."""
    if arg is None:
        return set()
    if arg == "all":
        return set(ARCHS)
    return set(arg.split("-"))


# ── Device ────────────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Best-model loaders ────────────────────────────────────────────────────────

def load_best_scalers(arch: str):
    scaler = _get_scaler(arch)
    sx = BEST_CKPT_DIR / f"scaler_X_{arch}_{scaler}.pkl"
    sy = BEST_CKPT_DIR / f"scaler_y_{arch}_{scaler}.pkl"
    assert sx.exists() and sy.exists(), (
        f"Scalers not found for {arch} ({scaler}) in {BEST_CKPT_DIR}. "
        f"Run: python main.py --train {arch}"
    )
    return joblib.load(sx), joblib.load(sy)


def load_best_model_cfg(arch: str) -> dict:
    scaler    = _get_scaler(arch)
    ckpt_path = BEST_CKPT_DIR / f"best_model_{arch}_{scaler}.pt"
    assert ckpt_path.exists(), (
        f"Checkpoint not found: {ckpt_path}. Run: python main.py --train {arch}"
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return {"epoch": ckpt["epoch"], "val_loss": ckpt["val_loss"], **ckpt["config"]}


# ── Profile-specific data loading ─────────────────────────────────────────────

def load_profile_dfs(profile: str) -> list:
    flags = PROFILE_FLAGS[profile]
    saved = {k: getattr(config, k) for k in flags}
    for k, v in flags.items():
        setattr(config, k, v)
    try:
        dfs = _load_dataframes()
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
    return dfs


# ── Split, window, and scaler application ─────────────────────────────────────

def build_split_arrays(dfs, feat_cols):
    seq_len = config.SEQ_LEN
    tr_X, tr_y, va_X, va_y, te_X, te_y = [], [], [], [], [], []
    for df in dfs:
        train_df, val_df, test_df = _split_df(df, config.TRAIN_RATIO, config.VAL_RATIO, seq_len)
        tr_X.append(train_df[feat_cols].values.astype(np.float32))
        tr_y.append(train_df[config.TARGET_COL].values.astype(np.float32))
        va_X.append(val_df[feat_cols].values.astype(np.float32))
        va_y.append(val_df[config.TARGET_COL].values.astype(np.float32))
        te_X.append(test_df[feat_cols].values.astype(np.float32))
        te_y.append(test_df[config.TARGET_COL].values.astype(np.float32))
    return tr_X, tr_y, va_X, va_y, te_X, te_y


def build_windows(X_parts, y_parts, sx, sy):
    seq_len = config.SEQ_LEN
    Xw_list, yw_list = [], []
    for X, y in zip(X_parts, y_parts):
        if len(X) < seq_len:
            continue
        Xs = sx.transform(X).astype(np.float32)
        ys = sy.transform(y.reshape(-1, 1)).ravel().astype(np.float32)
        Xw, yw = _make_windows(Xs, ys, seq_len)
        if len(Xw):
            Xw_list.append(Xw)
            yw_list.append(yw)
    return np.concatenate(Xw_list), np.concatenate(yw_list)


def build_test_raw(dfs, feat_cols, sx, sy):
    """Returns (y_true_nm, X_windows_scaled, file_names)."""
    seq_len = config.SEQ_LEN
    y_parts, Xw_parts, fn_parts = [], [], []
    for df in dfs:
        _, _, test_df = _split_df(df, config.TRAIN_RATIO, config.VAL_RATIO, seq_len)
        if len(test_df) < seq_len:
            continue
        X_raw = test_df[feat_cols].values.astype(np.float32)
        y_raw = test_df[config.TARGET_COL].values.astype(np.float32)
        Xs    = sx.transform(X_raw).astype(np.float32)
        Xw, _ = _make_windows(Xs, np.zeros(len(Xs), np.float32), seq_len)
        tgt   = slice(seq_len - 1, len(test_df))
        y_parts.append(y_raw[tgt])
        Xw_parts.append(Xw)
        fn = (test_df["file_name"].values[tgt].astype(str)
              if "file_name" in test_df else np.full(len(Xw), "unknown", object))
        fn_parts.append(fn)
    return (np.concatenate(y_parts), np.concatenate(Xw_parts),
            np.concatenate(fn_parts))


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def save_ckpt(model, arch, n_features, epoch, val_loss, path: Path):
    if arch == "wh":
        model_cfg = {"seq_len": config.SEQ_LEN, "n_features": n_features,
                     "n_channels": config.WH_CHANNELS, "mlp_hidden": config.WH_MLP_HIDDEN,
                     "stable": config.WH_STABLE}
    else:
        hidden = config.MLP_HIDDEN_SIZE if arch == "mlp" else config.GRU_HIDDEN_SIZE
        n_lay  = config.MLP_N_LAYERS    if arch == "mlp" else config.GRU_N_LAYERS
        model_cfg = {"seq_len": config.SEQ_LEN, "n_features": n_features,
                     "hidden_size": hidden, "n_layers": n_lay}
    torch.save({
        "epoch": epoch, "model_state_dict": model.state_dict(),
        "val_loss": val_loss, "model_type": arch, "config": model_cfg,
    }, path)


def load_ckpt(path: Path, arch: str, device) -> tuple:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg  = ckpt["config"]
    if arch == "mlp":
        m = WindowedMLP(seq_len=cfg["seq_len"], n_features=cfg["n_features"],
                        hidden_size=cfg["hidden_size"], n_layers=cfg["n_layers"])
    elif arch == "wh":
        m = WienerHammersteinNet(n_features=cfg["n_features"],
                                  n_channels=cfg.get("n_channels", config.WH_CHANNELS),
                                  mlp_hidden=cfg.get("mlp_hidden", config.WH_MLP_HIDDEN),
                                  stable=cfg.get("stable", config.WH_STABLE))
    else:
        m = ActuatorGRU(n_features=cfg["n_features"],
                         hidden_size=cfg["hidden_size"], n_layers=cfg["n_layers"])
    m.load_state_dict(ckpt["model_state_dict"])
    return m.to(device).eval(), ckpt["epoch"], ckpt["val_loss"]


# ── Training loop ─────────────────────────────────────────────────────────────

def train_one(arch: str, train_ld, val_ld, n_features: int, device,
              ckpt_path: Path, force: bool, label: str) -> tuple:
    """Train one per-profile model. Returns (model, history, best_epoch, best_val)."""
    if ckpt_path.exists() and not force:
        print(f"    [{arch.upper()}] checkpoint found — skipping.")
        model, best_ep, best_val = load_ckpt(ckpt_path, arch, device)
        return model, [], best_ep, best_val

    model = build_model(arch, n_features).to(device)
    print(f"    [{arch.upper()}] {label}: {count_parameters(model):,} params")

    crit = nn.MSELoss()
    opt  = torch.optim.Adam(model.parameters(), lr=config.LR,
                             weight_decay=config.WEIGHT_DECAY)
    if arch == "wh":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _: 1.0)
    else:
        total_steps = len(train_ld) * config.MAX_EPOCHS
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=config.ONE_CYCLE_MAX_LR, total_steps=total_steps
        )

    best_val, pat_ctr, best_ep = float("inf"), 0, 1
    history = []

    for epoch in range(1, config.MAX_EPOCHS + 1):
        tr_loss = train_epoch(model, train_ld, opt, crit, sched, device)
        vl_loss = eval_epoch(model, val_ld, crit, device)
        history.append((epoch, tr_loss, vl_loss))

        improved = vl_loss < best_val
        tag = " [saved]" if improved else f" (pat {pat_ctr+1}/{config.PATIENCE})"
        print(f"      Ep {epoch:4d} | tr {tr_loss:.5f} | val {vl_loss:.5f}{tag}")

        if improved:
            best_val, pat_ctr, best_ep = vl_loss, 0, epoch
            save_ckpt(model, arch, n_features, epoch, vl_loss, ckpt_path)
        else:
            pat_ctr += 1
            if pat_ctr >= config.PATIENCE:
                print(f"      Early stop at epoch {epoch}.")
                break

    model, best_ep, best_val = load_ckpt(ckpt_path, arch, device)
    return model, history, best_ep, best_val


# ── Inference ─────────────────────────────────────────────────────────────────

def batched_predict(model, X: np.ndarray, sy, device, batch: int = 2048) -> np.ndarray:
    """Run model on raw windowed array and inverse-transform to Nm."""
    out = np.empty(len(X), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(X), batch):
            e = min(s + batch, len(X))
            xb = torch.from_numpy(X[s:e]).float().to(device)
            out[s:e] = model(xb).cpu().numpy().ravel()
    return sy.inverse_transform(out.reshape(-1, 1)).ravel()


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_training_curves(all_history: dict, path: Path):
    """all_history[profile][arch] = list of (epoch, train_mse, val_mse)."""
    fig, axes = plt.subplots(1, len(ARCHS), figsize=(6 * len(ARCHS), 5), sharey=False)
    for ax, arch in zip(axes, ARCHS):
        for prof in PROFILES:
            hist = all_history.get(prof, {}).get(arch, [])
            if not hist:
                continue
            epochs  = [h[0] for h in hist]
            val_mse = [h[2] for h in hist]
            ax.plot(epochs, val_mse, color=PROFILE_COLORS[prof],
                    linestyle=ARCH_LS[arch], label=prof, linewidth=1.2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Val MSE (scaled)")
        ax.set_title(f"{arch.upper()} — per-profile training curves")
        ax.legend()
    fig.suptitle("Per-profile Training Curves", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def plot_cross_heatmap(cross_rmse: dict, path: Path):
    """cross_rmse[arch][train_profile][test_profile] — one subplot per arch."""
    n = len(PROFILES)
    fig, axes = plt.subplots(1, len(ARCHS), figsize=(6 * len(ARCHS), 5))
    for ax, arch in zip(axes, ARCHS):
        mat = np.full((n, n), np.nan)
        for i, tp in enumerate(PROFILES):
            for j, ep in enumerate(PROFILES):
                v = cross_rmse.get(arch, {}).get(tp, {}).get(ep, np.nan)
                mat[i, j] = v

        im = ax.imshow(np.log1p(mat), cmap="RdYlGn_r", aspect="auto")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(PROFILES, rotation=30, ha="right")
        ax.set_yticklabels(PROFILES)
        ax.set_xlabel("Test profile")
        ax.set_ylabel("Trained on profile")
        ax.set_title(f"{arch.upper()} cross-profile RMSE [Nm]")
        for i in range(n):
            for j in range(n):
                v = mat[i, j]
                if not np.isnan(v):
                    mean_log = np.log1p(mat[~np.isnan(mat)].mean())
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                            fontsize=9,
                            color="white" if np.log1p(v) > mean_log else "black")
        plt.colorbar(im, ax=ax, label="log(1+RMSE)")

    fig.suptitle("Cross-profile Generalization — RMSE [Nm] (log scale)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def plot_plc_comparison(y_true: np.ndarray, preds: dict, path: Path):
    """preds = {arch: y_pred_nm}. Shows worst-100-sample window."""
    all_preds = np.stack(list(preds.values()))
    ensemble_err = np.abs(all_preds.mean(axis=0) - y_true)
    conv  = np.convolve(ensemble_err, np.ones(100) / 100, mode="valid")
    start = int(np.argmax(conv))
    end   = start + 100
    t     = np.arange(100) / SAMPLE_HZ * 1000  # ms

    fig, axes = plt.subplots(2, 1, figsize=(13, 6),
                              gridspec_kw={"height_ratios": [3, 1]})
    axes[0].plot(t, y_true[start:end], label="torAct (truth)",
                  color="steelblue", lw=1.4)
    for arch, yp in preds.items():
        axes[0].plot(t, yp[start:end], label=f"{arch.upper()} per-profile",
                      color=ARCH_COL[arch], lw=1.1, linestyle=ARCH_LS[arch])
    axes[0].set_ylabel("Torque [Nm]")
    axes[0].set_title("PLC test: per-profile models — worst 100-sample window")
    axes[0].legend()

    for arch, yp in preds.items():
        axes[1].plot(t, yp[start:end] - y_true[start:end],
                      color=ARCH_COL[arch], lw=0.9, linestyle=ARCH_LS[arch],
                      label=f"{arch.upper()} error")
    axes[1].axhline(0, color="black", lw=0.6, linestyle="--")
    axes[1].set_xlabel("Time within window [ms]")
    axes[1].set_ylabel("Error [Nm]")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


# ── Markdown report ───────────────────────────────────────────────────────────

def write_report(best_cfgs: dict, pp_rmse: dict, cross_rmse: dict,
                 dynamics: dict, path: Path):
    """
    best_cfgs[arch]           = {epoch, val_loss, ...}
    pp_rmse[arch][profile]    = RMSE float
    cross_rmse[arch][tr][te]  = RMSE float
    dynamics[arch][profile]   = {train_samples, best_ep, best_val, last_tr}
    """
    def f(v):  return f"{v:.3f}" if not np.isnan(v) else "n/a"
    def fi(v): return str(v) if v != "?" else "?"

    lines = [
        "## Per-profile Model Training",
        "",
        f"> Scalers and model configs loaded from `checkpoints/best_models/`.",
        f"> SEQ_LEN={config.SEQ_LEN}  SMOOTH_ACCEL={config.SMOOTH_ACCEL}",
        "",
        "### Best-model reference",
        "",
        "| Arch | Best epoch | Best val MSE | Scaler type |",
        "|------|------------|--------------|-------------|",
    ]
    for arch in ARCHS:
        c = best_cfgs[arch]
        st = c.get("scaler_type", "unknown")
        lines.append(f"| {arch.upper()} | {c['epoch']} | {c['val_loss']:.6f} | {st} |")

    lines += [
        "",
        "## Primary: own-profile test RMSE [Nm]",
        "",
        "| Profile | " + " | ".join(a.upper() for a in ARCHS) + " |",
        "|---------|" + "|".join(["-----"] * len(ARCHS)) + "|",
    ]
    for prof in PROFILES:
        row = [f"| {prof}"]
        for arch in ARCHS:
            row.append(f(pp_rmse.get(arch, {}).get(prof, float("nan"))))
        lines.append(" | ".join(row) + " |")

    lines += ["", "## Cross-profile generalization — RMSE [Nm]", ""]
    for arch in ARCHS:
        lines += [
            f"### {arch.upper()}",
            "",
            "Rows = trained on, columns = tested on. Diagonal = own-profile.",
            "",
            "| Trained↓ / Test→ | " + " | ".join(PROFILES) + " |",
            "|---|" + "|".join(["---"] * len(PROFILES)) + "|",
        ]
        for tp in PROFILES:
            row = [f"**{tp}**"]
            for ep in PROFILES:
                v    = cross_rmse.get(arch, {}).get(tp, {}).get(ep, float("nan"))
                cell = f(v)
                if tp == ep:
                    cell = f"**{cell}**"
                row.append(cell)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    lines += ["## Training dynamics", ""]
    for arch in ARCHS:
        lines += [
            f"### {arch.upper()}",
            "",
            "| Profile | Train windows | Best epoch | Best val MSE | val/train |",
            "|---------|---------------|------------|--------------|-----------|",
        ]
        for prof in PROFILES:
            d   = dynamics.get(arch, {}).get(prof, {})
            n   = d.get("train_samples", "?")
            ep  = d.get("best_ep", "?")
            bv  = d.get("best_val", float("nan"))
            lt  = d.get("last_tr", float("nan"))
            rat = bv / lt if (not np.isnan(bv) and not np.isnan(lt) and lt > 0) else float("nan")
            lines.append(f"| {prof} | {n} | {fi(ep)} | "
                         f"{f(bv)} | {f(rat)} |")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args      = parse_args()
    force_set = _parse_force(args.force)
    device    = get_device()
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    if force_set:
        print(f"Force-retraining: {', '.join(sorted(force_set)).upper()}")

    feat_cols  = _get_feature_cols()
    n_features = len(feat_cols)
    print(f"Device    : {device}")
    print(f"Features  : {n_features} — {feat_cols}")
    print(f"SEQ_LEN   : {config.SEQ_LEN}   SMOOTH_ACCEL: {config.SMOOTH_ACCEL}")

    # ── 1. Load best-model scalers and configs ────────────────────────────────
    print("\n[1] Loading best-model scalers and configs …")
    best_scalers = {}  # arch → (scaler_X, scaler_y)
    best_cfgs    = {}  # arch → {epoch, val_loss, scaler_type, ...}
    for arch in ARCHS:
        best_scalers[arch] = load_best_scalers(arch)
        best_cfgs[arch]    = load_best_model_cfg(arch)
        print(f"  {arch.upper()} : epoch {best_cfgs[arch]['epoch']}, "
              f"val MSE {best_cfgs[arch]['val_loss']:.6f}, "
              f"scaler={best_cfgs[arch].get('scaler_type', 'unknown')}")

    # ── 2. Per-profile training ───────────────────────────────────────────────
    pp_models   = {}  # [profile][arch] = model
    pp_rmse     = {arch: {} for arch in ARCHS}
    cross_dfs   = {}  # [profile] = dfs
    dynamics    = {arch: {} for arch in ARCHS}
    all_history = {}  # [profile][arch] = history

    for profile in PROFILES:
        print(f"\n{'='*54}")
        print(f"[{profile}] Loading profile data …")
        dfs = load_profile_dfs(profile)
        cross_dfs[profile] = dfs

        tr_X, tr_y, va_X, va_y, _, _ = build_split_arrays(dfs, feat_cols)

        pp_models[profile]   = {}
        all_history[profile] = {}

        for arch in ARCHS:
            sx, sy = best_scalers[arch]
            Xw_tr, yw_tr = build_windows(tr_X, tr_y, sx, sy)
            Xw_va, yw_va = build_windows(va_X, va_y, sx, sy)
            y_te, Xw_te, _ = build_test_raw(dfs, feat_cols, sx, sy)

            n_tr = len(Xw_tr)
            print(f"\n  [{arch.upper()}] {profile}: "
                  f"train={n_tr:,}  val={len(Xw_va):,}  test={len(Xw_te):,}")

            train_ds = TensorDataset(
                torch.from_numpy(Xw_tr), torch.from_numpy(yw_tr).unsqueeze(1)
            )
            val_ds = TensorDataset(
                torch.from_numpy(Xw_va), torch.from_numpy(yw_va).unsqueeze(1)
            )
            train_ld = TDL(train_ds, batch_size=config.BATCH_SIZE,
                           shuffle=True, drop_last=True)
            val_ld   = TDL(val_ds,   batch_size=config.BATCH_SIZE, shuffle=False)

            ckpt_path = PER_PROF_DIR / f"{profile}_{arch}.pt"
            model, hist, best_ep, best_val = train_one(
                arch, train_ld, val_ld, n_features, device,
                ckpt_path, arch in force_set, f"{profile}/{arch}"
            )
            pp_models[profile][arch]   = model
            all_history[profile][arch] = hist

            pred     = batched_predict(model, Xw_te, sy, device)
            own_rmse = float(np.sqrt(np.mean((pred - y_te) ** 2)))
            pp_rmse[arch][profile] = own_rmse
            print(f"  [{arch.upper()}] {profile} own-profile RMSE: {own_rmse:.4f} Nm")

            last_tr = hist[-1][1] if hist else float("nan")
            dynamics[arch][profile] = {
                "train_samples": n_tr,
                "best_ep":  best_ep,
                "best_val": best_val,
                "last_tr":  last_tr,
            }

    # ── 3. Cross-profile evaluation (all 3 arches) ───────────────────────────
    print("\n[3] Cross-profile evaluation (all arches) …")
    cross_rmse = {arch: {} for arch in ARCHS}
    for arch in ARCHS:
        sx, sy = best_scalers[arch]
        for train_prof in PROFILES:
            model = pp_models[train_prof][arch]
            cross_rmse[arch][train_prof] = {}
            for test_prof in PROFILES:
                y_te, Xw_te, _ = build_test_raw(cross_dfs[test_prof], feat_cols, sx, sy)
                if len(y_te) == 0:
                    cross_rmse[arch][train_prof][test_prof] = float("nan")
                    continue
                pred = batched_predict(model, Xw_te, sy, device)
                cross_rmse[arch][train_prof][test_prof] = float(
                    np.sqrt(np.mean((pred - y_te) ** 2))
                )
        row_lines = [
            f"  {arch.upper()} trained {tp:6s}: " +
            "  ".join(f"{ep}={cross_rmse[arch][tp].get(ep, float('nan')):.2f}"
                      for ep in PROFILES)
            for tp in PROFILES
        ]
        for line in row_lines:
            print(line)

    # ── 4. PLC comparison plot (all 3 arches) ────────────────────────────────
    print("\n[4] PLC comparison plot …")
    plc_dfs  = load_profile_dfs("PLC")
    plc_y    = None
    plc_preds = {}
    for arch in ARCHS:
        sx, sy = best_scalers[arch]
        y_te, Xw_te, _ = build_test_raw(plc_dfs, feat_cols, sx, sy)
        pred = batched_predict(pp_models["PLC"][arch], Xw_te, sy, device)
        plc_preds[arch] = pred
        if plc_y is None:
            plc_y = y_te
    plot_plc_comparison(plc_y, plc_preds,
                        OUTPUTS_DIR / "per_profile_plc_comparison.png")

    # ── 5. Training curves ────────────────────────────────────────────────────
    print("\n[5] Plotting training curves …")
    plot_training_curves(all_history, OUTPUTS_DIR / "per_profile_training_curves.png")

    # ── 6. Cross-profile heatmaps (all 3 arches) ─────────────────────────────
    print("[6] Plotting cross-profile heatmaps …")
    plot_cross_heatmap(cross_rmse, OUTPUTS_DIR / "per_profile_cross_heatmap.png")

    # ── 7. Summary table ──────────────────────────────────────────────────────
    print("\nOwn-profile RMSE summary:")
    header = f"{'Profile':<10}" + "".join(f"{a.upper():>10}" for a in ARCHS)
    print(header)
    print("-" * len(header))
    for prof in PROFILES:
        row = f"{prof:<10}" + "".join(
            f"{pp_rmse[a].get(prof, float('nan')):>10.3f}" for a in ARCHS
        )
        print(row)

    # ── 8. Write markdown report ──────────────────────────────────────────────
    print("\n[8] Writing report …")
    write_report(
        best_cfgs, pp_rmse, cross_rmse, dynamics,
        OUTPUTS_DIR / "per_profile_training.md",
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
