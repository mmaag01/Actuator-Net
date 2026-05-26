"""Test 2 — Regime-conditional residual analysis.

Hypothesis
----------
The models may perform well on average but catastrophically on specific
motion regimes (fast oscillations vs. rest vs. transition). Reporting
only a single RMSE hides this. This script bins each test sample into one
of three regimes using a rolling-std feature of `torAct`, then computes
per-regime metrics for MLP, GRU, WH, and their mean ensemble.

Outputs
-------
outputs/test2_regime_metrics_mlp.csv
outputs/test2_regime_metrics_gru.csv
outputs/test2_regime_metrics_wh.csv
outputs/test2_regime_metrics_ensemble.csv
outputs/test2_regime_rmse_bars.png
outputs/test2_error_by_regime_mlp.png
outputs/test2_error_by_regime_gru.png
outputs/test2_error_by_regime_wh.png
outputs/test2_error_by_regime_ensemble.png
"""

from __future__ import annotations

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import (
    FIGSIZE,
    OUTPUT_DIR,
    SAMPLE_HZ,
    build_test_arrays_best,
    get_device,
    save_summary,
)

import config
from preprocessing import _load_dataframes


PROFILE_ORDER = ["PLC", "PMS", "TMS", "tStep"]


def _infer_profile(fname: str) -> str:
    """Infer profile type from file stem. tStep files use numeric naming (e.g.
    '105Nm_...') so they don't contain a profile prefix — matched by fallback."""
    s = str(fname)
    for p in ("PLC", "PMS", "TMS"):
        if p in s:
            return p
    return "tStep"


def _regime_table(total_reg, total_fn, test_reg, test_fn) -> list[str]:
    """Build a per-profile regime count table. Returns list of printable lines."""
    regimes_display = {"rest": "hold", "transition": "transition",
                       "oscillation": "oscillation"}

    # Accumulate counts per profile
    tot = {p: {r: 0 for r in REGIMES} for p in PROFILE_ORDER + ["Combined"]}
    tst = {p: {r: 0 for r in REGIMES} for p in PROFILE_ORDER + ["Combined"]}
    for rl, fn in zip(total_reg, total_fn):
        p = _infer_profile(fn)
        tot[p][rl] += 1
        tot["Combined"][rl] += 1
    for rl, fn in zip(test_reg, test_fn):
        p = _infer_profile(fn)
        tst[p][rl] += 1
        tst["Combined"][rl] += 1

    # Header
    col_w = 12
    h1 = f"{'':10s}"
    h2 = f"{'Profile':<10s}"
    sep_parts = ["-" * 10]
    for r in REGIMES:
        label = regimes_display[r]
        h1 += f"  {label:^{2*col_w+3}s}"
        h2 += f"  {'total':>{col_w}s}  {'test':>{col_w}s}"
        sep_parts.append("-" * (2 * col_w + 4))
    sep = "  ".join(sep_parts)

    lines = [sep, h1, h2, sep]
    for p in PROFILE_ORDER + ["Combined"]:
        row = f"{p:<10s}"
        for r in REGIMES:
            row += f"  {tot[p][r]:>{col_w}d}  {tst[p][r]:>{col_w}d}"
        lines.append(row)
    lines.append(sep)
    return lines


# ── Tunable regime thresholds ────────────────────────────────────────────────
ROLLING_WINDOW_SAMPLES = 200   # 200 ms @ 1 kHz
# Thresholds are computed as percentiles of the test-split rolling-std
# distribution so they adapt to whatever torque range the test data spans.
# These fractions split the data roughly into thirds: bottom ~33% = rest,
# top ~33% = oscillation, middle = transition.
REST_PERCENTILE       = 33.0   # rolling-std percentile below which → "rest"
OSCILLATION_PERCENTILE = 67.0  # rolling-std percentile above which → "oscillation"

REGIMES = ["rest", "transition", "oscillation"]
REGIME_COLORS = {
    "rest":        "#999999",
    "transition":  "#ff7f0e",
    "oscillation": "#d62728",
}


def rolling_std_per_file(y: np.ndarray, file_name: np.ndarray,
                         window: int = ROLLING_WINDOW_SAMPLES) -> np.ndarray:
    """Centered rolling std computed *within each file* so window never
    straddles a file boundary in the concatenated test array."""
    df = pd.DataFrame({"y": y, "file": file_name})
    return (
        df.groupby("file", sort=False)["y"]
          .transform(lambda s: s.rolling(window, center=True, min_periods=1).std())
          .values
    )


def classify_regimes(y_true: np.ndarray,
                     file_name: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return (regimes, rest_threshold_nm, oscillation_threshold_nm).

    Thresholds are derived from percentiles of the rolling-std distribution
    so they scale with whatever torque range the test data spans.
    """
    rstd = rolling_std_per_file(y_true, file_name)
    rest_thr  = float(np.percentile(rstd, REST_PERCENTILE))
    oscill_thr = float(np.percentile(rstd, OSCILLATION_PERCENTILE))
    regimes = np.full(len(y_true), "transition", dtype=object)
    regimes[rstd < rest_thr]   = "rest"
    regimes[rstd > oscill_thr] = "oscillation"
    return regimes, rest_thr, oscill_thr


def per_regime_metrics(y_true, y_pred, regimes) -> list[dict]:
    rows = []
    for r in REGIMES:
        mask = regimes == r
        n = int(mask.sum())
        if n == 0:
            rows.append({"regime": r, "count": 0, "frac": 0.0,
                         "rmse_nm": np.nan, "mae_nm": np.nan,
                         "max_abs_err_nm": np.nan, "mean_err_nm": np.nan})
            continue
        err = y_pred[mask] - y_true[mask]
        rows.append({
            "regime": r,
            "count": n,
            "frac": n / len(y_true),
            "rmse_nm": float(np.sqrt(np.mean(err ** 2))),
            "mae_nm": float(np.mean(np.abs(err))),
            "max_abs_err_nm": float(np.max(np.abs(err))),
            "mean_err_nm": float(np.mean(err)),
        })
    return rows


def save_regime_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"Wrote {path}")


def plot_grouped_bars(rows_mlp, rows_gru, rows_wh, rows_ens, path):
    x = np.arange(len(REGIMES))
    width = 0.2
    rmse_mlp = [r["rmse_nm"] for r in rows_mlp]
    rmse_gru = [r["rmse_nm"] for r in rows_gru]
    rmse_wh  = [r["rmse_nm"] for r in rows_wh]
    rmse_ens = [r["rmse_nm"] for r in rows_ens]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.bar(x - 1.5 * width, rmse_mlp, width, label="MLP",      color="tomato")
    ax.bar(x - 0.5 * width, rmse_gru, width, label="GRU",      color="seagreen")
    ax.bar(x + 0.5 * width, rmse_wh,  width, label="WH",       color="steelblue")
    ax.bar(x + 1.5 * width, rmse_ens, width, label="Ensemble", color="mediumpurple")
    ax.set_xticks(x)
    ax.set_xticklabels(REGIMES)
    ax.set_ylabel("RMSE [Nm]")
    ax.set_title("Per-regime RMSE on test split (best models)")
    ax.legend()
    for i, (m, g, w, e) in enumerate(zip(rmse_mlp, rmse_gru, rmse_wh, rmse_ens)):
        if not np.isnan(m):
            ax.text(i - 1.5 * width, m, f"{m:.1f}", ha="center", va="bottom", fontsize=8)
        if not np.isnan(g):
            ax.text(i - 0.5 * width, g, f"{g:.1f}", ha="center", va="bottom", fontsize=8)
        if not np.isnan(w):
            ax.text(i + 0.5 * width, w, f"{w:.1f}", ha="center", va="bottom", fontsize=8)
        if not np.isnan(e):
            ax.text(i + 1.5 * width, e, f"{e:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def plot_error_by_regime(y_true, y_pred, regimes, t_global, path, title):
    err_abs = np.abs(y_pred - y_true)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for r in REGIMES:
        mask = regimes == r
        if not mask.any():
            continue
        ax.scatter(t_global[mask], err_abs[mask], s=2, alpha=0.35,
                   color=REGIME_COLORS[r], label=r)
    ax.set_xlabel("Concatenated test-split time [s] (1 kHz indexing)")
    ax.set_ylabel("Absolute error |pred − torAct| [Nm]")
    ax.set_title(title)
    leg = ax.legend(loc="upper right", markerscale=3)
    for lh in leg.legend_handles:
        lh.set_alpha(1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    device = get_device()
    print(f"Device: {device}")
    print("Building test arrays (best models) …")
    arr = build_test_arrays_best(device=device)

    y_true   = arr["y_true"]
    pred_mlp = arr["pred_mlp"]
    pred_gru = arr["pred_gru"]
    pred_wh  = arr["pred_wh"]
    file_name = arr["file_name"]
    t_global  = arr["t_global"]

    pred_ensemble = (pred_mlp + pred_gru + pred_wh) / 3.0

    overall_rmse = {
        "MLP":      float(np.sqrt(np.mean((pred_mlp      - y_true) ** 2))),
        "GRU":      float(np.sqrt(np.mean((pred_gru      - y_true) ** 2))),
        "WH":       float(np.sqrt(np.mean((pred_wh       - y_true) ** 2))),
        "Ensemble": float(np.sqrt(np.mean((pred_ensemble - y_true) ** 2))),
    }
    print("Overall RMSE [Nm]:")
    for name, val in overall_rmse.items():
        print(f"  {name}: {val:.4f}")

    print("Classifying regimes …")
    regimes, rest_thr, oscill_thr = classify_regimes(y_true, file_name)
    print(f"Regime thresholds: rest<{rest_thr:.2f} Nm, osc>{oscill_thr:.2f} Nm")

    # Full-dataset counts using the same fixed thresholds
    all_dfs = _load_dataframes()
    all_y = np.concatenate([df[config.TARGET_COL].values.astype(np.float32)
                            for df in all_dfs])
    all_fn = np.concatenate([
        df["file_name"].values.astype(str) if "file_name" in df.columns
        else np.full(len(df), "unknown", dtype=object)
        for df in all_dfs
    ])
    all_rstd = rolling_std_per_file(all_y, all_fn)
    all_reg = np.full(len(all_y), "transition", dtype=object)
    all_reg[all_rstd < rest_thr]   = "rest"
    all_reg[all_rstd > oscill_thr] = "oscillation"

    table_lines = _regime_table(all_reg, all_fn, regimes, file_name)
    print("\n".join(table_lines))

    rows_mlp = per_regime_metrics(y_true, pred_mlp,      regimes)
    rows_gru = per_regime_metrics(y_true, pred_gru,      regimes)
    rows_wh  = per_regime_metrics(y_true, pred_wh,       regimes)
    rows_ens = per_regime_metrics(y_true, pred_ensemble, regimes)
    save_regime_csv(OUTPUT_DIR / "test2_regime_metrics_mlp.csv",      rows_mlp)
    save_regime_csv(OUTPUT_DIR / "test2_regime_metrics_gru.csv",      rows_gru)
    save_regime_csv(OUTPUT_DIR / "test2_regime_metrics_wh.csv",       rows_wh)
    save_regime_csv(OUTPUT_DIR / "test2_regime_metrics_ensemble.csv", rows_ens)

    plot_grouped_bars(rows_mlp, rows_gru, rows_wh, rows_ens,
                      OUTPUT_DIR / "test2_regime_rmse_bars.png")
    plot_error_by_regime(
        y_true, pred_mlp, regimes, t_global,
        OUTPUT_DIR / "test2_error_by_regime_mlp.png",
        "MLP |error| over time, colored by regime",
    )
    plot_error_by_regime(
        y_true, pred_gru, regimes, t_global,
        OUTPUT_DIR / "test2_error_by_regime_gru.png",
        "GRU |error| over time, colored by regime",
    )
    plot_error_by_regime(
        y_true, pred_wh, regimes, t_global,
        OUTPUT_DIR / "test2_error_by_regime_wh.png",
        "WH |error| over time, colored by regime",
    )
    plot_error_by_regime(
        y_true, pred_ensemble, regimes, t_global,
        OUTPUT_DIR / "test2_error_by_regime_ensemble.png",
        "Ensemble |error| over time, colored by regime",
    )

    # ── Interpretation ────────────────────────────────────────────────────
    def row_map(rows):
        return {r["regime"]: r for r in rows}

    def _dominated(rm_):
        osc = rm_["oscillation"]["rmse_nm"]
        other = max(rm_["rest"]["rmse_nm"] or 0,
                    rm_["transition"]["rmse_nm"] or 0)
        return (not np.isnan(osc)) and (other > 0) and (osc >= 3 * other)

    rm, rg, rw, re = (row_map(rows_mlp), row_map(rows_gru),
                      row_map(rows_wh),  row_map(rows_ens))

    lines = [
        f"Thresholds (data-driven percentiles): rolling-window={ROLLING_WINDOW_SAMPLES} "
        f"samples ({ROLLING_WINDOW_SAMPLES / SAMPLE_HZ * 1000:.0f} ms), "
        f"rest<p{REST_PERCENTILE:.0f}={rest_thr:.2f} Nm, "
        f"osc>p{OSCILLATION_PERCENTILE:.0f}={oscill_thr:.2f} Nm.",
        *table_lines,
        "",
        "Per-regime RMSE [Nm]:",
        f"  {'regime':<12} {'MLP':>8} {'GRU':>8} {'WH':>8} {'Ensemble':>10}",
    ]
    for r in REGIMES:
        m = rm[r]["rmse_nm"]
        g = rg[r]["rmse_nm"]
        w = rw[r]["rmse_nm"]
        e = re[r]["rmse_nm"]
        lines.append(
            f"  {r:<12} "
            f"{m:>8.3f}" if not np.isnan(m) else f"  {r:<12} {'n/a':>8}"
        )
        lines[-1] += f" {g:>8.3f}" if not np.isnan(g) else f" {'n/a':>8}"
        lines[-1] += f" {w:>8.3f}" if not np.isnan(w) else f" {'n/a':>8}"
        lines[-1] += f" {e:>10.3f}" if not np.isnan(e) else f" {'n/a':>10}"
    dom = {name: _dominated(r) for name, r in
           [("MLP", rm), ("GRU", rg), ("WH", rw), ("Ensemble", re)]}
    lines += [
        "",
        "Oscillation-dominated? (verdict = oscillation RMSE ≥ 3× worst other regime)",
        "  " + "  ".join(f"{n}: {'YES' if v else 'no'}" for n, v in dom.items()),
        "Interpretation: if YES, the model is essentially solving easy regimes "
        "and failing on oscillations — exactly what a torEst-passthrough would do.",
    ]
    block = save_summary("Test 2 — Regime residuals", lines)
    print("\n" + block)
    return block


if __name__ == "__main__":
    main()
