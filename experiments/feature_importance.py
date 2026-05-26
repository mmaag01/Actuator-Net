"""Feature importance analysis for the best actuator torque models.

Three complementary views per architecture (MLP, GRU, WH):

1. Global permutation importance  — shuffle each feature across the full test
   set and measure RMSE increase [Nm]. Uses the existing permutation_importance
   helper from preprocessing.py.

2. Per-profile permutation importance — same shuffle, but restricted to each
   profile's test split.  Reveals whether feature importance varies across
   operating regimes (PLC vs tStep, etc.).

3. Gradient × Input saliency — backpropagate ∂output/∂input through the
   trained model, multiply by the actual input (element-wise), and average the
   absolute value over the test set.  Produces two views:
     a. Per-feature importance (summed over the SEQ_LEN time axis).
     b. Temporal importance curve (summed over features): shows which
        positions in the look-back window the model relies on most.

Outputs
-------
experiments/outputs/feature_importance.md
experiments/outputs/feature_importance_global.png
experiments/outputs/feature_importance_per_profile.png
experiments/outputs/feature_importance_saliency.png

Usage
-----
    python experiments/feature_importance.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from preprocessing import (
    _get_feature_cols, _load_dataframes, _split_df, _make_windows,
    permutation_importance, _get_scaler, _get_seq_len
)
from models import ActuatorGRU, WindowedMLP, WienerHammersteinNet

OUTPUTS_DIR   = Path(__file__).resolve().parent / "outputs"
BEST_CKPT_DIR = config.CHECKPOINT_DIR / "best_models"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

ARCHS    = ["mlp", "gru", "wh"]
PROFILES = ["PLC", "PMS", "TMS", "TLS"]

PROFILE_FLAGS = {
    "PLC":   {"USE_PLC": True,  "USE_PMS": False, "USE_TMS": False, "USE_tStep": False},
    "PMS":   {"USE_PLC": False, "USE_PMS": True,  "USE_TMS": False, "USE_tStep": False},
    "TMS":   {"USE_PLC": False, "USE_PMS": False, "USE_TMS": True,  "USE_tStep": False},
    "TLS": {"USE_PLC": False, "USE_PMS": False, "USE_TMS": False, "USE_tStep": True},
}

ARCH_COLORS = {"mlp": "tomato", "gru": "seagreen", "wh": "mediumpurple"}
PROFILE_COLORS = {"PLC": "steelblue", "PMS": "seagreen", "TMS": "darkorange", "tStep": "tomato"}
N_REPEATS = 5   # permutation repeats per feature


# ── Device ────────────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Model + scaler loading ────────────────────────────────────────────────────

def load_best_model_and_scalers(arch: str, device):
    scaler = _get_scaler(arch)
    sx = joblib.load(BEST_CKPT_DIR / f"scaler_X_{arch}_{scaler}.pkl")
    sy = joblib.load(BEST_CKPT_DIR / f"scaler_y_{arch}_{scaler}.pkl")
    ckpt = torch.load(BEST_CKPT_DIR / f"best_model_{arch}_{scaler}.pt",
                      map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if arch == "mlp":
        model = WindowedMLP(seq_len=cfg["seq_len"], n_features=cfg["n_features"],
                            hidden_size=cfg["hidden_size"], n_layers=cfg["n_layers"])
    elif arch == "wh":
        model = WienerHammersteinNet(
            n_features=cfg["n_features"],
            n_channels=cfg.get("n_channels", config.WH_CHANNELS),
            mlp_hidden=cfg.get("mlp_hidden", config.WH_MLP_HIDDEN),
            stable=cfg.get("stable", config.WH_STABLE),
        )
    else:
        model = ActuatorGRU(n_features=cfg["n_features"],
                             hidden_size=cfg["hidden_size"], n_layers=cfg["n_layers"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, sx, sy, cfg["seq_len"]


# ── DataLoader builders ───────────────────────────────────────────────────────

def _make_loader_from_dfs(dfs, feat_cols, sx, sy, batch_size=512, seq_len=None):
    """Build a scaled test DataLoader from a list of DataFrames."""
    if seq_len is None:
        seq_len = config.SEQ_LEN
    Xw_list, yw_list = [], []
    for df in dfs:
        _, _, test_df = _split_df(df, config.TRAIN_RATIO, config.VAL_RATIO, seq_len)
        if len(test_df) < seq_len:
            continue
        X_raw = test_df[feat_cols].values.astype(np.float32)
        y_raw = test_df[config.TARGET_COL].values.astype(np.float32)
        Xs = sx.transform(X_raw).astype(np.float32)
        ys = sy.transform(y_raw.reshape(-1, 1)).ravel().astype(np.float32)
        Xw, yw = _make_windows(Xs, ys, seq_len)
        if len(Xw):
            Xw_list.append(Xw)
            yw_list.append(yw)
    if not Xw_list:
        return None
    Xw = np.concatenate(Xw_list)
    yw = np.concatenate(yw_list)
    ds = TensorDataset(torch.from_numpy(Xw), torch.from_numpy(yw).unsqueeze(1))
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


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


def build_combined_loader(feat_cols, sx, sy, batch_size=512, seq_len=None):
    dfs = _load_dataframes()
    return _make_loader_from_dfs(dfs, feat_cols, sx, sy, batch_size, seq_len=seq_len)


# ── Gradient × Input saliency ─────────────────────────────────────────────────

def compute_saliency(model, loader, device, max_batches: int = 100):
    """Gradient × Input saliency averaged over test samples.

    Returns
    -------
    sal_feature : np.ndarray (n_features,)  — importance per feature
    sal_temporal: np.ndarray (seq_len,)     — importance per timestep
    sal_map     : np.ndarray (seq_len, n_features) — full 2-D map
    Returns (None, None, None) if backprop fails (e.g. non-differentiable ops).
    """
    # cudnn RNN backward requires training mode; safe when dropout=0
    was_training = model.training
    model.train()
    sal_sum = None
    n_total = 0

    try:
        for i, (X, _) in enumerate(loader):
            if i >= max_batches:
                break
            X = X.float().to(device)
            X.requires_grad_(True)
            out = model(X)
            out.sum().backward()
            if X.grad is None:
                model.train(was_training)
                return None, None, None
            sal = (X.grad * X).abs().detach().cpu().numpy()  # (B, seq_len, n_features)
            sal_sum = sal.sum(axis=0) if sal_sum is None else sal_sum + sal.sum(axis=0)
            n_total += len(X)
            X.grad = None
    except Exception as e:
        print(f"    Saliency failed: {e}")
        model.train(was_training)
        return None, None, None
    finally:
        model.train(was_training)

    if sal_sum is None or n_total == 0:
        return None, None, None

    sal_map     = sal_sum / n_total                   # (seq_len, n_features)
    sal_feature = sal_map.sum(axis=0)                 # (n_features,)
    sal_temporal = sal_map.sum(axis=1)                # (seq_len,)
    return sal_feature, sal_temporal, sal_map


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_global_importance(global_imp: dict, feature_names: list, path: Path):
    """global_imp[arch] = {feature: delta_rmse}."""
    fig, axes = plt.subplots(1, len(ARCHS), figsize=(5 * len(ARCHS), 6), sharey=False)
    for ax, arch in zip(axes, ARCHS):
        imp = global_imp[arch]
        vals  = np.array([imp.get(f, 0.0) for f in feature_names])
        order = np.argsort(vals)[::-1]
        feats_sorted = [feature_names[i] for i in order]
        vals_sorted  = vals[order]
        colors = [ARCH_COLORS[arch] if v > 0 else "lightgrey" for v in vals_sorted]
        ax.barh(range(len(feats_sorted)), vals_sorted, color=colors, edgecolor="white")
        ax.set_yticks(range(len(feats_sorted)))
        ax.set_yticklabels(feats_sorted)
        ax.invert_yaxis()
        ax.set_xlabel("RMSE increase [Nm]", fontsize=14)
        ax.set_title(f"{arch.upper()}", fontsize=14)
        #ax.axvline(0, color="black", lw=0.7, linestyle="--")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("RMSE increase when features shuffled [Nm]", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def plot_per_profile_importance(per_prof_imp: dict, feature_names: list, path: Path):
    """per_prof_imp[arch][profile] = {feature: delta_rmse}."""
    fig, axes = plt.subplots(len(ARCHS), 1,
                              figsize=(max(8, len(feature_names) * 1.1), 4 * len(ARCHS)))
    for ax, arch in zip(axes, ARCHS):
        mat = np.array([
            [per_prof_imp[arch].get(prof, {}).get(f, np.nan) for prof in PROFILES]
            for f in feature_names
        ])
        im = ax.imshow(mat, cmap="RdYlGn_r", aspect="auto")
        ax.set_xticks(range(len(PROFILES)))
        ax.set_xticklabels(PROFILES, fontsize=12)
        ax.set_yticks(range(len(feature_names)))
        ax.set_yticklabels(feature_names, fontsize=12)
        ax.set_title(f"{arch.upper()} — per-profile permutation importance [Nm]")
        for i in range(len(feature_names)):
            for j in range(len(PROFILES)):
                v = mat[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if abs(v) > mat[~np.isnan(mat)].mean() else "black")
        plt.colorbar(im, ax=ax, label="RMSE increase [Nm]", shrink=0.8)
    fig.suptitle("Per-profile Permutation Importance", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def plot_saliency(saliency: dict, feature_names: list, path: Path):
    """saliency[arch] = (sal_feature, sal_temporal, sal_map) or (None, None, None)."""
    n_valid = sum(1 for a in ARCHS if saliency[a][0] is not None)
    if n_valid == 0:
        print("  No saliency data available — skipping plot.")
        return

    #fig, axes = plt.subplots(2, len(ARCHS), figsize=(5 * len(ARCHS), 9))
    fig, axes = plt.subplots(1, len(ARCHS), figsize=(5 * len(ARCHS), 4))
    for col, arch in enumerate(ARCHS):
        sal_feature, sal_temporal, sal_map = saliency[arch]
        if False:
            ax_feat = axes[0][col]
            ax_temp = axes[1][col]

            if sal_feature is None:
                ax_feat.text(0.5, 0.5, "N/A", ha="center", va="center",
                            transform=ax_feat.transAxes)
                ax_temp.text(0.5, 0.5, "N/A", ha="center", va="center",
                            transform=ax_temp.transAxes)
                continue

            # Feature importance (sum over timesteps)
            order = np.argsort(sal_feature)[::-1]
            feats_sorted = [feature_names[i] for i in order]
            vals_sorted  = sal_feature[order]
            ax_feat.barh(range(len(feats_sorted)), vals_sorted,
                        color=ARCH_COLORS[arch], edgecolor="white", alpha=0.85)
            ax_feat.set_yticks(range(len(feats_sorted)))
            ax_feat.set_yticklabels(feats_sorted)
            ax_feat.invert_yaxis()
            ax_feat.set_xlabel("|grad × input| (summed over timesteps)")
            ax_feat.set_title(f"{arch.upper()} — saliency per feature")
            ax_feat.grid(axis="x", alpha=0.3)

        else:
            ax_temp = axes[col]

            if sal_feature is None:
                ax_temp.text(0.5, 0.5, "N/A", ha="center", va="center",
                            transform=ax_temp.transAxes)
                continue

        # Temporal curve (sum over features)
        t = np.arange(len(sal_temporal))
        ax_temp.plot(t, sal_temporal, color=ARCH_COLORS[arch], lw=1.5)
        ax_temp.fill_between(t, 0, sal_temporal, alpha=0.25, color=ARCH_COLORS[arch])
        ax_temp.set_xlabel("Timestep in look-back window (0 = oldest)")
        ax_temp.set_ylabel("|grad × input| (summed over features)")
        ax_temp.set_title(f"{arch.upper()} — temporal saliency")
        ax_temp.grid(alpha=0.3)

    fig.suptitle("Gradient × Input Saliency", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


# ── Markdown report ───────────────────────────────────────────────────────────

def write_report(feature_names, global_imp, per_prof_imp, saliency, path: Path):
    def f(v): return f"{v:+.4f}" if not np.isnan(v) else "n/a"

    lines = [
        "## Feature Importance Analysis",
        "",
        f"> SEQ_LEN={config.SEQ_LEN}  n_repeats={N_REPEATS}  "
        f"SMOOTH_ACCEL={config.SMOOTH_ACCEL}",
        "",
        "### Global permutation importance — RMSE increase [Nm]",
        "",
        "Positive = feature matters; near-zero = model ignores it.",
        "",
        "| Feature | " + " | ".join(a.upper() for a in ARCHS) + " |",
        "|---------|" + "|".join(["------"] * len(ARCHS)) + "|",
    ]
    for feat in feature_names:
        row = f"| `{feat}` "
        for arch in ARCHS:
            row += f"| {f(global_imp[arch].get(feat, float('nan')))} "
        row += "|"
        lines.append(row)

    lines += ["", "### Per-profile permutation importance — RMSE increase [Nm]", ""]
    for arch in ARCHS:
        lines += [
            f"#### {arch.upper()}",
            "",
            "| Feature | " + " | ".join(PROFILES) + " |",
            "|---------|" + "|".join(["------"] * len(PROFILES)) + "|",
        ]
        for feat in feature_names:
            row = f"| `{feat}` "
            for prof in PROFILES:
                v = per_prof_imp[arch].get(prof, {}).get(feat, float("nan"))
                row += f"| {f(v)} "
            row += "|"
            lines.append(row)
        lines.append("")

    lines += ["### Gradient × Input saliency — top features per arch", ""]
    for arch in ARCHS:
        sal_feature, _, _ = saliency[arch]
        if sal_feature is None:
            lines.append(f"**{arch.upper()}**: saliency not available.")
            continue
        order = np.argsort(sal_feature)[::-1]
        top = [(feature_names[i], sal_feature[i]) for i in order[:5]]
        lines.append(f"**{arch.upper()}** top-5: " +
                     ", ".join(f"`{n}` ({v:.4f})" for n, v in top))
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device     = get_device()
    feat_cols  = _get_feature_cols()
    n_features = len(feat_cols)
    print(f"Device   : {device}")
    print(f"Features : {feat_cols}")
    print(f"SEQ_LEN  : {config.SEQ_LEN}  n_repeats={N_REPEATS}")

    global_imp    = {}   # [arch] = {feature: delta_rmse}
    per_prof_imp  = {}   # [arch][profile] = {feature: delta_rmse}
    saliency      = {}   # [arch] = (sal_feature, sal_temporal, sal_map)

    for arch in ARCHS:
        print(f"\n{'='*54}")
        print(f"  {arch.upper()}")
        print(f"{'='*54}")
        model, sx, sy, seq_len = load_best_model_and_scalers(arch, device)

        # ── Global importance ─────────────────────────────────────────────────
        print(f"  [1] Global permutation importance …")
        combined_loader = build_combined_loader(feat_cols, sx, sy, seq_len=seq_len)
        global_imp[arch] = permutation_importance(
            model, combined_loader, sy, feat_cols, device, n_repeats=N_REPEATS
        )
        top = sorted(global_imp[arch].items(), key=lambda kv: kv[1], reverse=True)
        for name, delta in top:
            print(f"      {name:<15s}  {delta:+.4f} Nm")

        # ── Per-profile importance ────────────────────────────────────────────
        print(f"  [2] Per-profile permutation importance …")
        per_prof_imp[arch] = {}
        for prof in PROFILES:
            print(f"    [{prof}] …", end="  ", flush=True)
            dfs    = load_profile_dfs(prof)
            loader = _make_loader_from_dfs(dfs, feat_cols, sx, sy, seq_len=seq_len)
            if loader is None:
                print("no test data — skipped.")
                per_prof_imp[arch][prof] = {}
                continue
            per_prof_imp[arch][prof] = permutation_importance(
                model, loader, sy, feat_cols, device, n_repeats=N_REPEATS
            )
            best_feat = max(per_prof_imp[arch][prof], key=per_prof_imp[arch][prof].get)
            best_val  = per_prof_imp[arch][prof][best_feat]
            print(f"top: {best_feat} ({best_val:+.4f} Nm)")

        # ── Gradient saliency ─────────────────────────────────────────────────
        print(f"  [3] Gradient × Input saliency …")
        saliency[arch] = compute_saliency(model, combined_loader, device)
        sf, st, _ = saliency[arch]
        if sf is not None:
            top_sal = feat_cols[int(np.argmax(sf))]
            peak_t  = int(np.argmax(st))
            print(f"      Top feature: {top_sal}  |  Peak timestep: {peak_t}/{config.SEQ_LEN-1}")
        else:
            print("      Saliency unavailable.")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\n[Plots]")
    plot_global_importance(global_imp, feat_cols,
                           OUTPUTS_DIR / "feature_importance_global.png")
    plot_per_profile_importance(per_prof_imp, feat_cols,
                                OUTPUTS_DIR / "feature_importance_per_profile.png")
    plot_saliency(saliency, feat_cols,
                  OUTPUTS_DIR / "feature_importance_saliency.png")

    # ── Report ────────────────────────────────────────────────────────────────
    print("\n[Report]")
    write_report(feat_cols, global_imp, per_prof_imp, saliency,
                 OUTPUTS_DIR / "feature_importance.md")

    print("\nDone.")


if __name__ == "__main__":
    main()
