"""Generate figures/all_error_vertical.png for the thesis.

Four stacked blocks — MLP, GRU, WH, Ensemble — each showing predicted vs.
measured torque on that model's own worst-performing 5-second window.
Style is identical to plot_timeseries_ensemble in evaluate.py; the only
difference is that each model selects its own highest-error window.

Output: <project_root>/figures/all_error_vertical.png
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

from _common import build_test_arrays_best, get_device, get_stored_rmse  # noqa: E402

# _common.py applies custom rcParams at import time; reset to match evaluate.py.
plt.rcdefaults()

OUT_DIR = PROJECT_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

_MODEL_STYLE = {
    "mlp": ("tomato",       ":"),
    "gru": ("seagreen",     "--"),
    "wh":  ("chocolate", "-."),
}

_MODEL_STYLE = {
    "mlp": ("tomato", "-"),
    "gru": ("seagreen", "-"),
    "wh":  ("mediumpurple", "-"),
    "ensemble": ("darkorange", "-"),
}


def _worst_window(errors_abs: np.ndarray, n: int):
    conv  = np.convolve(errors_abs, np.ones(n) / n, mode="valid")
    start = int(np.argmax(conv))
    return start, start + n


def main() -> None:
    device = get_device()
    print("Loading best models and building test arrays …")
    arr = build_test_arrays_best(device=device)

    y_true = arr["y_true"]
    y_ens  = (arr["pred_mlp"] + arr["pred_gru"] + arr["pred_wh"]) / 3.0

    entries = [
        ("mlp",      arr["pred_mlp"]),
        ("gru",      arr["pred_gru"]),
        ("wh",       arr["pred_wh"]),
        ("ensemble", y_ens),
    ]

    n_plots       = len(entries)
    hz            = 1000.0
    window_s      = 5.0
    n             = int(window_s * hz)
    height_ratios = [3, 1] * n_plots

    fig, all_axes = plt.subplots(
        n_plots * 2, 1,
        figsize=(14, 4.5 * n_plots),
        gridspec_kw={"height_ratios": height_ratios},
    )

    for i, (name, yp) in enumerate(entries):
        color, ls = _MODEL_STYLE[name]
        label = "Ensemble" if name == "ensemble" else name.upper()
        rmse  = float(np.sqrt(np.mean((yp - y_true) ** 2))) if name == "ensemble" else get_stored_rmse(name)

        start, end = _worst_window(np.abs(yp - y_true), n)
        t = np.arange(n) / hz

        ax_ts  = all_axes[i * 2]
        ax_err = all_axes[i * 2 + 1]

        win_rmse = float(np.sqrt(np.mean((yp[start:end] - y_true[start:end]) ** 2)))
        win_peak = float(np.max(np.abs(yp[start:end] - y_true[start:end])))

        ax_ts.plot(t, y_true[start:end], linewidth=1.2, color="black",
                   label="Measured $\\tau_{act}$")
        ax_ts.plot(t, yp[start:end], linewidth=1.0, linestyle=ls,
                   color=color, label=f"{label}")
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
        if i == 3:  # Only show x-axis labels on the bottom block.
            ax_ts.tick_params(labelbottom=False)
        else:
            ax_ts.set_xticklabels([])
            
        ax_err.axhline(0, color="black", linewidth=0.6, linestyle="--")
        ax_err.plot(t, yp[start:end] - y_true[start:end],
                    linewidth=0.8, color=color)
        
        ax_err.yaxis.set_major_locator(ticker.MultipleLocator(10))
        ax_err.set_ylabel("Error [Nm]")
        if i == n_plots - 1:
            ax_err.set_xlabel("Time [s]")

    fig.tight_layout()

    # Close the within-block (torque↔error) gap without touching between-block gaps.
    # Each block i is shifted up by 2*i*shift to compensate for ax_err[i] moving up,
    # so the gap from ax_err[i] to ax_ts[i+1] stays exactly as tight_layout set it.
    shift = 0.006
    for i in range(n_plots):
        ax_ts  = all_axes[i * 2]
        ax_err = all_axes[i * 2 + 1]
        p_ts  = ax_ts.get_position()
        p_err = ax_err.get_position()
        up = 2 * i * shift
        ax_ts.set_position( [p_ts.x0,  p_ts.y0  + up - shift, p_ts.width,  p_ts.height])
        ax_err.set_position([p_err.x0, p_err.y0 + up + shift, p_err.width, p_err.height])

    out_path = OUT_DIR / "all_error_vertical.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
