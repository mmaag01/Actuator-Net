"""Reusable plot generation utilities for the Actuator Net project."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import Normalize
import pandas as pd
from pathlib import Path


OUT_DIR = Path(__file__).resolve().parent / "experiments" / "outputs"


# ── Heatmap ───────────────────────────────────────────────────────────────────

def heatmap(
    title: str,
    cols_title: list[str],
    rows_title: list[str],
    vals: np.ndarray,
    fmt: str = ".3f",
    cmap: str = "RdYlGn_r",
    normalize_cols: bool = True,
    xlabel: str = "",
    ylabel: str = "",
    colorbar_label: str = "RMSE [Nm]",
    figsize: tuple = None,
    ax=None,
    save_path=None,
) -> plt.Figure:
    """Annotated heatmap with optional per-column normalisation.

    Parameters
    ----------
    title          : Plot title.
    cols_title     : Column labels shown on the x-axis.
    rows_title     : Row labels shown on the y-axis.
    vals           : 2-D array of shape (n_rows, n_cols).
    fmt            : Python format spec for cell annotations, e.g. ".3f".
    cmap           : Matplotlib colormap. Default 'RdYlGn_r': low value → green
                     (good for RMSE where lower is better).
    normalize_cols : If True (default), normalise each column independently to
                     [0, 1] before colouring so within-column differences are
                     visible even when column ranges differ greatly.
    xlabel         : Optional x-axis label.
    ylabel         : Optional y-axis label.
    figsize        : Figure size. Auto-computed from data shape if None.
    save_path      : If given, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    vals = np.asarray(vals, dtype=float)
    n_rows, n_cols = vals.shape

    if ax is None:
        if figsize is None:
            figsize = (max(5, n_cols * 1.5), max(2.5, n_rows * 0.9))
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Colour data: per-column or global normalisation (NaN stays NaN → renders white)
    if normalize_cols:
        col_min = np.nanmin(vals, axis=0, keepdims=True)
        col_max = np.nanmax(vals, axis=0, keepdims=True)
        denom   = np.where(col_max - col_min == 0, 1.0, col_max - col_min)
        color_data = (vals - col_min) / denom
    else:
        v_min, v_max = np.nanmin(vals), np.nanmax(vals)
        color_data = (vals - v_min) / max(v_max - v_min, 1e-9)

    im = ax.imshow(color_data, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    # Colorbar with actual value ticks
    finite = vals[np.isfinite(vals)]
    if finite.size > 0:
        sm = plt.cm.ScalarMappable(
            cmap=cmap,
            norm=Normalize(vmin=finite.min(), vmax=finite.max()),
        )
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(colorbar_label, fontsize=10)

    # Axes
    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))
    ax.set_xticklabels(cols_title, fontsize=11)
    ax.set_yticklabels(rows_title, fontsize=11)
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="left", rotation_mode="anchor")

    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11, labelpad=8)

    # Cell annotations — only label the best (lowest) value per column
    has_finite = np.any(np.isfinite(vals))
    best_global = np.unravel_index(np.nanargmin(vals), vals.shape) if has_finite else None
    for c in range(n_cols):
        col_vals = vals[:, c]
        if not np.any(np.isfinite(col_vals)):
            continue
        r = int(np.nanargmin(col_vals))
        bg_norm  = color_data[r, c]
        text_col = "white" if bg_norm < 0.25 or bg_norm > 0.80 else "black"
        ax.text(
            c, r, format(vals[r, c], fmt),
            ha="center", va="center",
            fontsize=10,
            fontweight="bold" if (r, c) == best_global else "normal",
            color=text_col,
        )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=0)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")

    return fig


# ── Grid-sweep heatmap loader ─────────────────────────────────────────────────

def load_grid_rmse(model: str, scalers: list[str], seq_lens: list[int]) -> np.ndarray:
    """Load RMSE values from lookback_{model}_{scaler}.csv files.

    Returns a 2-D array of shape (n_seq_lens, n_scalers); NaN where missing.
    """
    vals = np.full((len(seq_lens), len(scalers)), np.nan)
    for j, scaler in enumerate(scalers):
        path = OUT_DIR / f"lookback_{model.lower()}_{scaler}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for i, sl in enumerate(seq_lens):
            row = df[df["seq_len"] == sl]
            if not row.empty:
                vals[i, j] = row["rmse_nm"].values[0]
    return vals


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SCALERS  = ['standard', 'minmax', 'power', 'robust', 'quantile', 'polynomial']
    #SCALERS  = ['standard', 'minmax', 'power']
    SEQ_LENS = [1, 5, 10, 15, 20, 25, 30, 50, 75, 100]
    SEQ_LENS = [5, 10, 15, 20, 25, 30]  # Shorter for better heatmap visibility
    MODELS   = ["MLP", "GRU", "WH"]

    n_cols = len(MODELS)
    fig, axes = plt.subplots(1, n_cols, figsize=(n_cols * 4.5, 4))
    fig.suptitle("Window Length × Scaler Grid Sweep — Test RMSE [Nm]", fontsize=15, fontweight="bold", y=1.0)

    for ax, model in zip(axes, MODELS):
        rmse = load_grid_rmse(model, SCALERS, SEQ_LENS)
        heatmap(
            title=f"{model}",
            cols_title=SCALERS,
            rows_title=[str(s) for s in SEQ_LENS],
            vals=rmse,
            fmt=".3f",
            normalize_cols=False,
            #xlabel="Scaler",
            #ylabel="SEQ_LEN",
            colorbar_label="RMSE [Nm]",
            ax=ax,
        )

    fig.tight_layout()
    save_path = OUT_DIR / "heatmap_seqlen_scaler_grid.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {save_path}")
    plt.show()
