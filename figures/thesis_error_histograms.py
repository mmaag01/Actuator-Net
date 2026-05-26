"""Generate figures/all_error_histograms.png for the thesis.

Panel (a): signed-error histograms for MLP, GRU, WH individually.
Panel (b): signed-error histograms for the four equal-weight ensembles
           (MLP+GRU+WH, MLP+GRU, GRU+WH, MLP+WH).

Output: <project_root>/figures/all_error_histograms.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "diagnostics"))

from _common import build_test_arrays_best, get_device, get_stored_rmse  # noqa: E402

# _common.py applies custom rcParams at import time; reset to match evaluate.py.
plt.rcdefaults()

OUT_DIR = PROJECT_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SINGLE_MODELS = [
    ("mlp", "MLP", "tomato"),
    ("gru", "GRU", "seagreen"),
    ("wh",  "WH",  "steelblue"),
]

ENSEMBLES = [
    (["mlp", "gru", "wh"], "MLP + GRU + WH", "darkorange"),
    (["mlp", "gru"],        "MLP + GRU",      "mediumpurple"),
    (["gru", "wh"],         "GRU + WH",       "teal"),
    (["mlp", "wh"],         "MLP + WH",       "sienna"),
]


# ── Histogram panel helper ────────────────────────────────────────────────────

def _draw_panel(ax, errors: np.ndarray, color: str, title: str, rmse_override: float | None = None) -> None:
    mean = float(errors.mean())
    std  = float(errors.std())
    ax.hist(errors, bins=150, color=color, alpha=0.82, edgecolor="none")
    ax.axvline(0, color="black", linewidth=0.9, linestyle="--")
    mean_line = ax.axvline(mean, color="navy", linewidth=0.9)
    ax.axvline(mean - std, color="navy", linewidth=0.7, linestyle=":")
    ax.axvline(mean + std, color="navy", linewidth=0.7, linestyle=":")
    ax.text(mean, 0.97, r"$\mu$", transform=ax.get_xaxis_transform(),
            ha="center", va="top", color="navy", fontsize=10)
    for x in (mean - std, mean + std):
        ax.text(x, 0.97, r"$\sigma$", transform=ax.get_xaxis_transform(),
                ha="center", va="top", color="navy", fontsize=10)
    dummy = mlines.Line2D([], [], color="none")
    ax.legend(
        handles=[mean_line, dummy],
        labels=[rf"$\mu$ = {mean:+.3f} Nm", rf"$\sigma$ = {std:.4f} Nm"],
        loc="upper right",
    )
    ax.set_ylabel("Count")
    ax.set_title(title)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    device = get_device()
    print("Loading best models and building test arrays …")
    arr = build_test_arrays_best(device=device)

    y_true = arr["y_true"]
    preds  = {"mlp": arr["pred_mlp"], "gru": arr["pred_gru"], "wh": arr["pred_wh"]}

    # Build all error arrays up front so we can compute a shared x-range
    single_errors = [(key, label, color, preds[key] - y_true)
                     for key, label, color in SINGLE_MODELS]
    ens_errors    = [(keys, label, color,
                      np.mean([preds[k] for k in keys], axis=0) - y_true)
                     for keys, label, color in ENSEMBLES]

    all_err = np.concatenate([e for *_, e in single_errors + ens_errors])
    xlim = (float(np.percentile(all_err, 0.2)), float(np.percentile(all_err, 99.8)))

    # ── Figure: two sub-figures side by side ─────────────────────────────────
    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    sfig_a, sfig_b = fig.subfigures(1, 2)
    sfig_a.suptitle("(a)  Individual models", fontsize=12, fontweight="bold")
    sfig_b.suptitle("(b)  Ensembles",  fontsize=12, fontweight="bold")

    axes_a = sfig_a.subplots(3, 1, sharex=True)
    axes_b = sfig_b.subplots(4, 1, sharex=True)

    for ax, (key, label, color, err) in zip(axes_a, single_errors):
        _draw_panel(ax, err, color, label, rmse_override=get_stored_rmse(key))
    axes_a[-1].set_xlabel("Prediction Error [Nm]")

    for ax, (_, label, color, err) in zip(axes_b, ens_errors):
        _draw_panel(ax, err, color, label)
    axes_b[-1].set_xlabel("Prediction Error [Nm]")

    # Apply shared x-range across both sub-figures
    for ax in list(axes_a) + list(axes_b):
        ax.set_xlim(xlim)

    out_path = OUT_DIR / "all_error_histograms.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
