"""Permutation feature importance for MLP, GRU, WH, and their mean ensemble.

Loads best checkpoints from best_models/ and computes per-feature RMSE
increase (Nm) when that feature is shuffled across the test set.  Each model
uses its own scaler and seq_len as stored in its checkpoint.  For --model all,
the same feature index is permuted simultaneously in all three windowed arrays
so the ensemble sees a coherent (but feature-broken) input.

Usage
-----
    python baselines/feature_importance.py --model gru
    python baselines/feature_importance.py --model mlp
    python baselines/feature_importance.py --model wh
    python baselines/feature_importance.py --model all
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import joblib

import config
from preprocessing import (
    _get_feature_cols, _load_dataframes, _make_windows, _split_df,
    get_dataloaders, permutation_importance,
)
from models import ActuatorGRU, WindowedMLP, WienerHammersteinNet

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_TXT      = PROJECT_ROOT / "diagnostics" / "outputs" / "SUMMARY.txt"
SUMMARY_CONC_TXT = PROJECT_ROOT / "prompts" / "SUMMARY+CONCLUSION.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute permutation feature importance for trained models"
    )
    parser.add_argument("--model", choices=["mlp", "gru", "wh", "all"], required=True,
                        help="Model architecture; 'all' evaluates the mean ensemble")
    parser.add_argument("--n-repeats", type=int, default=20,
                        help="Number of shuffle repeats per feature")
    return parser.parse_args()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Best-checkpoint loading ───────────────────────────────────────────────────

def _find_best_scaler(model_type: str) -> str:
    """Return the scaler name with the lowest RMSE for model_type."""
    with open(config.BEST_CHECKPOINT_DIR / "best_rmse.json") as f:
        d = json.load(f)
    prefix = model_type + "_"
    candidates = {k[len(prefix):]: v for k, v in d.items() if k.startswith(prefix)}
    return min(candidates, key=lambda k: candidates[k])


def load_best_checkpoint(model_type: str, device: torch.device):
    """Load best model + scalers from BEST_CHECKPOINT_DIR.

    Returns (model, scaler_X, scaler_y, seq_len, scaler_name).
    """
    scaler_name = _find_best_scaler(model_type)
    bdir = config.BEST_CHECKPOINT_DIR
    ckpt = torch.load(bdir / f"best_model_{model_type}_{scaler_name}.pt",
                      map_location=device, weights_only=False)
    cfg = ckpt["config"]
    seq_len = cfg["seq_len"]

    sx = joblib.load(bdir / f"scaler_X_{model_type}_{scaler_name}.pkl")
    sy = joblib.load(bdir / f"scaler_y_{model_type}_{scaler_name}.pkl")

    if model_type == "mlp":
        model = WindowedMLP(
            seq_len=seq_len, n_features=cfg["n_features"],
            hidden_size=cfg.get("hidden_size", config.MLP_HIDDEN_SIZE),
            n_layers=cfg.get("n_layers", config.MLP_N_LAYERS),
        )
    elif model_type == "gru":
        model = ActuatorGRU(
            n_features=cfg["n_features"],
            hidden_size=cfg.get("hidden_size", config.GRU_HIDDEN_SIZE),
            n_layers=cfg.get("n_layers", config.GRU_N_LAYERS),
        )
    else:
        model = WienerHammersteinNet(
            n_features=cfg["n_features"],
            n_channels=cfg.get("n_channels", config.WH_CHANNELS),
            mlp_hidden=cfg.get("mlp_hidden", config.WH_MLP_HIDDEN),
            stable=cfg.get("stable", config.WH_STABLE),
        )

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"  Loaded {model_type.upper()} (scaler={scaler_name}, seq_len={seq_len})")
    return model, sx, sy, seq_len, scaler_name


# ── Inference helper ──────────────────────────────────────────────────────────

def _batched_predict(model, X: np.ndarray, device, batch_size: int = 512) -> np.ndarray:
    """Run model over pre-windowed numpy array, return scaled predictions."""
    out = np.empty(len(X), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[s:s + batch_size]).float().to(device)
            out[s:s + batch_size] = model(xb).cpu().numpy().ravel()
    return out


# ── Single-model importance ───────────────────────────────────────────────────

def compute_importance(model_type: str, device: torch.device, n_repeats: int = 20):
    """Permutation importance for a single best model.

    Uses the model's own scaler and seq_len from its checkpoint so that the
    windowed, scaled test data matches training exactly.
    """
    inf_device = torch.device("cpu") if model_type == "wh" else device

    print(f"\n[1] Loading best checkpoint for {model_type.upper()} …")
    model, scaler_X, scaler_y, seq_len, scaler_name = load_best_checkpoint(
        model_type, inf_device
    )

    print(f"[2] Building test DataLoader (scaler={scaler_name}, seq_len={seq_len}) …")
    _, _, test_loader, _, _, feature_names = get_dataloaders(
        batch_size=256, save_scalers=False,
        scaler_X=scaler_X, scaler_y=scaler_y,
        seq_len=seq_len,
    )

    print(f"[3] Computing permutation importance ({n_repeats} repeats per feature) …")
    importances = permutation_importance(
        model, test_loader, scaler_y, feature_names, inf_device, n_repeats=n_repeats
    )

    ranked = sorted(importances.items(), key=lambda x: abs(x[1]), reverse=True)
    return ranked, feature_names, importances, seq_len, scaler_name


# ── Ensemble importance ───────────────────────────────────────────────────────

def _build_ensemble_arrays(info: dict) -> tuple[dict, np.ndarray]:
    """Build aligned windowed arrays for all three models + y_true.

    All arrays share the same sample count (aligned via max_sl, identical to
    how build_test_arrays_best works in _common.py).

    Returns
    -------
    Xw_all  : dict[model_type -> np.ndarray (N, sl, n_features)]
    y_true  : np.ndarray (N,)
    """
    max_sl = max(v["sl"] for v in info.values())
    feature_cols = _get_feature_cols()
    dfs = _load_dataframes()

    y_true_parts = []
    Xw_parts = {mt: [] for mt in info}

    for df in dfs:
        _, _, test_df = _split_df(df, config.TRAIN_RATIO, config.VAL_RATIO, max_sl)
        if len(test_df) < max_sl:
            continue

        X_raw = test_df[feature_cols].values.astype(np.float32)
        y_raw = test_df[config.TARGET_COL].values.astype(np.float32)
        tgt = slice(max_sl - 1, len(test_df))
        y_true_parts.append(y_raw[tgt])

        for mt, v in info.items():
            Xs = v["sx"].transform(X_raw).astype(np.float32)
            Xw, _ = _make_windows(Xs, np.zeros(len(Xs), np.float32), max_sl)
            # Trim to model's own seq_len by keeping the last sl timesteps.
            Xw_parts[mt].append(Xw[:, -v["sl"]:, :])

    y_true = np.concatenate(y_true_parts)
    Xw_all = {mt: np.concatenate(Xw_parts[mt]) for mt in info}
    return Xw_all, y_true


def _ensemble_rmse(info: dict, Xw: dict, y_true: np.ndarray) -> float:
    preds = []
    for mt, v in info.items():
        p_sc = _batched_predict(v["model"], Xw[mt], v["dev"])
        preds.append(v["sy"].inverse_transform(p_sc.reshape(-1, 1)).ravel())
    return float(np.sqrt(np.mean((np.mean(preds, axis=0) - y_true) ** 2)))


def compute_importance_ensemble(device: torch.device, n_repeats: int = 20):
    """Permutation importance for the mean ensemble (MLP + GRU + WH).

    The same feature column is shuffled simultaneously in all three windowed
    arrays (each shuffled independently with the same RNG state, since models
    have different seq_lens and thus different array shapes).  Because all
    supported scalers are monotone, shuffling in scaled space is equivalent to
    shuffling the raw feature.
    """
    cpu = torch.device("cpu")
    print("\n[1] Loading all best checkpoints …")
    info = {}
    for mt in ("mlp", "gru", "wh"):
        inf_dev = cpu if mt == "wh" else device
        m, sx, sy, sl, sn = load_best_checkpoint(mt, inf_dev)
        info[mt] = {"model": m, "sx": sx, "sy": sy, "sl": sl, "sn": sn, "dev": inf_dev}

    max_sl = max(v["sl"] for v in info.values())
    print(f"\n[2] Building test arrays (max_sl={max_sl}, models: "
          + ", ".join(f"{mt} sl={v['sl']} scaler={v['sn']}" for mt, v in info.items())
          + ") …")
    Xw_all, y_true = _build_ensemble_arrays(info)
    print(f"  Test windows: {len(y_true)}")

    baseline = _ensemble_rmse(info, Xw_all, y_true)
    print(f"  Ensemble baseline RMSE: {baseline:.4f} Nm")

    feature_cols = _get_feature_cols()
    print(f"\n[3] Computing permutation importance ({n_repeats} repeats per feature) …")

    rng = np.random.default_rng(config.SEED)
    importances = {}
    for fi, name in enumerate(feature_cols):
        deltas = []
        for _ in range(n_repeats):
            Xw_perm = {mt: Xw_all[mt].copy() for mt in info}
            for mt in info:
                arr = Xw_perm[mt][:, :, fi]
                flat = arr.ravel().copy()
                rng.shuffle(flat)
                Xw_perm[mt][:, :, fi] = flat.reshape(arr.shape)
            deltas.append(_ensemble_rmse(info, Xw_perm, y_true) - baseline)
        importances[name] = float(np.mean(deltas))

    ranked = sorted(importances.items(), key=lambda x: abs(x[1]), reverse=True)
    # Collect seq_len/scaler info for reporting
    cfg_str = ", ".join(
        f"{mt.upper()} seq={v['sl']} scaler={v['sn']}" for mt, v in info.items()
    )
    return ranked, feature_cols, importances, cfg_str


# ── Output helpers ────────────────────────────────────────────────────────────

def save_csv(ranked, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "feature", "rmse_increase_nm"])
        for rank, (feat, imp) in enumerate(ranked, 1):
            w.writerow([rank, feat, f"{imp:.4f}"])
    print(f"Wrote {path}")


def plot_importance(ranked, model_type: str, path):
    top_n = min(10, len(ranked))
    feats = [f for f, _ in ranked[:top_n]]
    imps  = [abs(v) for _, v in ranked[:top_n]]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(range(top_n)[::-1], imps, color="steelblue")
    ax.set_yticks(range(top_n)[::-1])
    ax.set_yticklabels(feats)
    ax.set_xlabel("RMSE increase (Nm) when feature shuffled")
    ax.set_title(f"Permutation Feature Importance — {model_type.upper()}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def write_md_summary(model_type: str, ranked, feature_names, path,
                     n_repeats: int = 20, extra_info: str = ""):
    lines = [
        f"# Permutation Feature Importance — {model_type.upper()}",
        "",
        "## Method",
        "",
        "For each feature, shuffle its values across all test samples and timesteps,",
        f"recompute model RMSE (in Nm), and record the increase vs. baseline.",
        f"Average over {n_repeats} random shuffles.",
    ]
    if extra_info:
        lines += ["", f"**Config:** {extra_info}"]
    lines += [
        "",
        "## Results (Top-15 Features)",
        "",
        "| Rank | Feature | RMSE Increase (Nm) |",
        "|------|---------|-------------------|",
    ]
    for rank, (feat, imp) in enumerate(ranked[:15], 1):
        lines.append(f"| {rank} | {feat} | {imp:.4f} |")

    lines += [
        "",
        "## Verdict",
        "",
        f"**{len(ranked)} features analyzed.** " +
        f"Top 3 drivers: {', '.join(f[0] for f in ranked[:3])}. " +
        f"Range: {abs(ranked[0][1]):.4f} to {abs(ranked[-1][1]):.4f} Nm.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}")


def append_summary_txt(model_type: str, ranked):
    lines = [
        "",
        "=" * 72,
        f"[Permutation Feature Importance — {model_type.upper()}]",
        "=" * 72,
        "",
        "Feature                          | RMSE Increase (Nm)",
        "-" * 50,
    ]
    for feat, imp in ranked[:10]:
        lines.append(f"{feat:<30} | {imp:>8.4f}")
    lines.append("")
    with open(SUMMARY_TXT, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Appended to {SUMMARY_TXT}")


def append_summary_conc(model_type: str, ranked):
    top_3 = ", ".join(f[0] for f in ranked[:3])
    block = (
        "\n"
        "=" * 72 + "\n"
        f"[Permutation Feature Importance — {model_type.upper()}]\n"
        "=" * 72 + "\n"
        "\n"
        "Shuffles each feature across test set, measures RMSE increase (Nm).\n"
        f"Top 3 drivers: {top_3}.\n"
        f"Importance range: {abs(ranked[0][1]):.4f} to {abs(ranked[-1][1]):.4f} Nm.\n"
        "\n"
    )
    with open(SUMMARY_CONC_TXT, "a", encoding="utf-8") as f:
        f.write(block)
    print(f"Appended to {SUMMARY_CONC_TXT}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = get_device()

    print("=" * 60)
    print(f"Permutation Feature Importance — {args.model.upper()}")
    print("=" * 60)

    if args.model == "all":
        ranked, feature_names, importances, cfg_str = compute_importance_ensemble(
            device, n_repeats=args.n_repeats
        )
        extra_info = cfg_str
        label = "all"
    else:
        ranked, feature_names, importances, seq_len, scaler_name = compute_importance(
            args.model, device, n_repeats=args.n_repeats
        )
        extra_info = f"{args.model.upper()} seq_len={seq_len}, scaler={scaler_name}"
        label = args.model

    print(f"\n[4] Top-10 features by |RMSE increase|:")
    for rank, (feat, imp) in enumerate(ranked[:10], 1):
        print(f"  {rank:2d}. {feat:<30} {imp:>+8.4f} Nm")

    csv_path  = OUTPUT_DIR / f"feature_importance_{label}.csv"
    plot_path = OUTPUT_DIR / f"feature_importance_{label}.png"
    md_path   = OUTPUT_DIR / f"feature_importance_{label}.md"

    save_csv(ranked, csv_path)
    plot_importance(ranked, label, plot_path)
    write_md_summary(label, ranked, feature_names, md_path,
                     n_repeats=args.n_repeats, extra_info=extra_info)
    append_summary_txt(label, ranked)
    append_summary_conc(label, ranked)

    print(f"\nDone. Outputs in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()