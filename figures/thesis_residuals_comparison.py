"""Generate figures/residuals_comparison.png for the thesis.

2 × 4 grid:
  Left column  — residuals of MLP / GRU / WH / Ensemble over the MLP's
                 worst-performing 5 s window.
  Right column — same four models over the Ensemble's worst 5 s window.

Output: <project_root>/figures/residuals_comparison.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "diagnostics"))

from _common import build_test_arrays_best, get_device  # noqa: E402

plt.rcdefaults()

OUT_DIR = PROJECT_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

_STYLE = {
    "mlp":      ("tomato",       "-"),
    "gru":      ("seagreen",     "-"),
    "wh":       ("mediumpurple", "-"),
    "ensemble": ("darkorange",   "-"),
}
_LABEL = {"mlp": "MLP", "gru": "GRU", "wh": "WH", "ensemble": "Ensemble"}
ENTRIES = ["mlp", "gru", "wh", "ensemble"]


def _worst_window(errors_abs: np.ndarray, n: int):
    conv  = np.convolve(errors_abs, np.ones(n) / n, mode="valid")
    start = int(np.argmax(conv))
    return start, start + n


def _draw_col(axes_col, preds, y_true, anchor_name, t, start, end, y_label=True):
    """Fill one column of axes with residual panels anchored to a given window."""
    for ax, name in zip(axes_col, ENTRIES):
        color, ls = _STYLE[name]
        yp  = preds[name]
        err = yp[start:end] - y_true[start:end]
        rmse_win  = float(np.sqrt(np.mean(err ** 2)))
        win_peak = float(np.max(np.abs(err)))

        ax.tick_params(axis='both', labelsize=12)
        ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
        ax.plot(t, err, linewidth=0.8, color=color, linestyle=ls)
        ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
        if y_label:
            ax.set_ylabel("Error [Nm]", fontsize=12)
        else:
            ax.tick_params(axis='y', labelleft=False)
        ax.set_title(
            f"{_LABEL[name]}"
            f"  |  Win. RMSE: {rmse_win:.3f} Nm"
            f"  |  5s Peak Max. Error: {win_peak:.3f} Nm",
            fontsize=15,
        )

    axes_col[-1].set_xlabel("Time [s]", fontsize=12)


def main() -> None:
    device = get_device()
    print("Loading best models and building test arrays …")
    arr = build_test_arrays_best(device=device)

    y_true = arr["y_true"]
    preds  = {
        "mlp":      arr["pred_mlp"],
        "gru":      arr["pred_gru"],
        "wh":       arr["pred_wh"],
        "ensemble": (arr["pred_mlp"] + arr["pred_gru"] + arr["pred_wh"]) / 3.0,
    }

    hz       = 1000.0
    window_s = 5.0
    n        = int(window_s * hz)
    t        = np.arange(n) / hz

    mlp_start, mlp_end = _worst_window(np.abs(preds["mlp"] - y_true), n)
    ens_start, ens_end = _worst_window(np.abs(preds["ensemble"] - y_true), n)

    n_rows = len(ENTRIES)
    fig, axes = plt.subplots(
        n_rows, 2,
        figsize=(18, 2.5 * n_rows),
        sharex="col",
    )

    _draw_col(axes[:, 1], preds, y_true, "mlp",      t, mlp_start, mlp_end, y_label=False)
    _draw_col(axes[:, 0], preds, y_true, "ensemble", t, ens_start, ens_end, y_label=True)

    for ax in axes[:, 0]:
        ax.set_xlim(0, window_s)
        ax.set_xticks(np.arange(0, window_s + 0.1, 0.5))
    for ax in axes[:, 1]:
        ax.set_xlim(0, window_s)
        ax.set_xticks(np.arange(0, window_s + 0.1, 0.5))

    fig.text(0.76, 1.01, "MLP/GRU highest-error 5s window",
             ha="center", fontsize=16, fontweight="bold", transform=fig.transFigure)
    fig.text(0.27, 1.01, "Ensemble/WH highest-error 5s window",
             ha="center", fontsize=16, fontweight="bold", transform=fig.transFigure)

    fig.tight_layout()

    out_path = OUT_DIR / "residuals_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
