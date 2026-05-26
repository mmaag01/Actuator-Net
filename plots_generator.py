"""Reusable plot generation utilities for the Actuator Net project."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle


class PiecewiseNorm(Normalize):
    """Piecewise-linear normalisation: maps vmid to mid_pos in [0, 1].

    mid_pos < 0.5 compresses the lower range and expands the upper range.
    mid_pos = 0.5 is equivalent to TwoSlopeNorm.
    """
    def __init__(self, vmin: float, vmid: float, vmax: float, mid_pos: float = 0.3):
        super().__init__(vmin=vmin, vmax=vmax)
        self.vmid    = vmid
        self.mid_pos = mid_pos

    def __call__(self, value, clip=None):  # type: ignore[override]
        vmin, vmax = float(self.vmin), float(self.vmax)  # type: ignore[arg-type]
        v      = np.ma.asarray(value, dtype=float)
        result = np.ma.empty_like(v)
        lo = v <= self.vmid
        result[lo]  = self.mid_pos * (v[lo]  - vmin) / (self.vmid - vmin)
        result[~lo] = self.mid_pos + (1 - self.mid_pos) * (v[~lo] - self.vmid) / (vmax - self.vmid)
        return np.ma.masked_where(np.isnan(v), np.clip(result, 0, 1))

    def inverse(self, value):  # type: ignore[override]
        vmin, vmax = float(self.vmin), float(self.vmax)  # type: ignore[arg-type]
        v      = np.asarray(value, dtype=float)
        result = np.empty_like(v)
        lo = v <= self.mid_pos
        result[lo]  = vmin + (v[lo]  / self.mid_pos) * (self.vmid - vmin)
        result[~lo] = self.vmid + ((v[~lo] - self.mid_pos) / (1 - self.mid_pos)) * (vmax - self.vmid)
        return result
import pandas as pd
from pathlib import Path


OUT_DIR = Path(__file__).resolve().parent / "experiments" / "outputs"
SAVE_DIR = Path(__file__).resolve().parent / "figures"
PRINT_ALL = True
BOLD_GLOBAL = True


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
    figsize: tuple = None,
    ax=None,
    save_path=None,
    vmin: float | None = None,
    vmax: float | None = None,
    vmid: float | None = None,
    vmid_pos: float = 0.5,
    show_yticklabels: bool = True,
    show_col_means: bool = False,
    box_global: bool = True,
    bold_row: bool = False,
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
    rows_title = list(rows_title)

    if show_col_means:
        col_means = np.nanmean(vals, axis=0, keepdims=True)
        vals      = np.vstack([vals, col_means])
        rows_title.append("Mean")

    n_rows, n_cols = vals.shape
    n_data_rows = n_rows - (1 if show_col_means else 0)

    if ax is None:
        if figsize is None:
            figsize = (max(5, n_cols * 1.5), max(2.5, n_rows * 0.9))
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Colour normalisation
    if vmid is not None and vmin is not None and vmax is not None:
        norm = PiecewiseNorm(vmin=vmin, vmid=vmid, vmax=vmax, mid_pos=vmid_pos)
        im   = ax.imshow(vals, cmap=cmap, norm=norm, aspect="auto")
    elif normalize_cols:
        col_min    = np.nanmin(vals, axis=0, keepdims=True)
        col_max    = np.nanmax(vals, axis=0, keepdims=True)
        denom      = np.where(col_max - col_min == 0, 1.0, col_max - col_min)
        color_data = (vals - col_min) / denom
        norm       = Normalize(vmin=0, vmax=1)
        im         = ax.imshow(color_data, cmap=cmap, norm=norm, aspect="auto")
    else:
        v_min, v_max = np.nanmin(vals), np.nanmax(vals)
        color_data   = (vals - v_min) / max(v_max - v_min, 1e-9)
        norm         = Normalize(vmin=0, vmax=1)
        im           = ax.imshow(color_data, cmap=cmap, norm=norm, aspect="auto")

    if show_col_means:
        ax.axhline(n_data_rows - 0.5, color="black", linewidth=1.5)

    # Axes
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(cols_title, fontsize=11)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(rows_title if show_yticklabels else [""] * n_rows, fontsize=11)
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
    ax.tick_params(axis='y', left=show_yticklabels, labelleft=show_yticklabels)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="left", rotation_mode="anchor")

    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11, labelpad=8)

    # Cell annotations — only label the best (lowest) value per column
    has_finite = np.any(np.isfinite(vals))
    best_global = np.unravel_index(np.nanargmin(vals), vals.shape) if has_finite else None
    best_rows = []
    for c in range(n_cols):
        col_vals = vals[:, c]
        if not np.any(np.isfinite(col_vals)):
            continue
        best_col = int(np.nanargmin(col_vals))
        c_min = np.nanmin(col_vals)
        c_max = np.nanmax(col_vals)
        c_range = c_max - c_min if c_max != c_min else 1.0

        for r in range(n_rows):
            row_vals = vals[r, :]
            best_row = int(np.nanargmin(row_vals))
            best_rows.append(best_row)
            if not np.isfinite(vals[r, c]):
                continue
            text_col  = "black" if vals[r,c] < 5 and vals[r,c] > 3.3 else "white"
            ax.text(
                c, r, format(vals[r, c], fmt),
                ha="center", va="center",
                fontsize=10,
                fontweight="bold" if (r == best_col and not bold_row) or (c == best_row and bold_row) else "normal",
                color=text_col,
            )

    if best_global is not None and box_global:
        best_b, c_b = best_global
        ax.add_patch(Rectangle(
            (c_b - 0.5, best_b - 0.5), 1, 1,
            fill=False, edgecolor="black", linewidth=2,
        ))
    if best_rows is not None and not box_global:
        for r, c in enumerate(best_rows):
            ax.add_patch(Rectangle(
                (c - 0.5, r - 0.5), 1, 1,
                fill=False, edgecolor="blue", linewidth=2,
            ))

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

    # Load all RMSE values first to compute shared colour scale stats
    all_rmse = {m: load_grid_rmse(m, SCALERS, SEQ_LENS) for m in MODELS}
    all_finite = np.concatenate([v.ravel() for v in all_rmse.values()])
    all_finite = all_finite[np.isfinite(all_finite)]
    VMIN = np.min(all_finite)
    VMAX = np.max(all_finite)
    VMID = 3.5
    print(VMID)
    print(f"Colour scale: min={VMIN:.3f}  mid(mean)={VMID:.3f}  max={VMAX:.3f}  "
          f"(n={len(all_finite)} values)")

    # Mean RMSE per model per scaler: shape (3, n_scalers)
    mean_vals = np.vstack([np.nanmean(all_rmse[m], axis=0, keepdims=True) for m in MODELS])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Window Length × Scaler Grid Sweep — Test RMSE [Nm]", fontsize=13, fontweight="bold")
    axes = axes.flatten()

    # Top-left, top-right, bottom-left: per-model grids
    for i, model in enumerate(MODELS):
        heatmap(
            title=model,
            cols_title=SCALERS,
            rows_title=[str(s) for s in SEQ_LENS],
            vals=all_rmse[model],
            fmt=".3f",
            normalize_cols=False,
            ax=axes[i],
            vmin=VMIN,
            vmax=VMAX,
            vmid=VMID,
            show_yticklabels=True,
        )

    # Bottom-right: mean RMSE per model
    heatmap(
        title="Mean across window lengths",
        cols_title=SCALERS,
        rows_title=MODELS,
        vals=mean_vals,
        fmt=".3f",
        normalize_cols=False,
        ax=axes[3],
        vmin=VMIN,
        vmax=VMAX,
        vmid=VMID,
        show_yticklabels=True,
        box_global = False,
        bold_row=True,
    )

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.1, hspace=0.35)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    save_path = SAVE_DIR / "heatmap_seqlen_scaler_grid.pdf"
    fig.savefig(save_path, bbox_inches="tight")
    print(f"Saved to {save_path}")
    plt.show()
