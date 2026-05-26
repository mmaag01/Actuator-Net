"""Test 8 — Residual correlation analysis (MLP vs GRU vs WH).

Loads the best checkpoint for each architecture, runs inference on the
shared test split (max_seq_len aligned), and reports:

  1. Signed-residual scatter over time for MLP, GRU, WH.
  2. Pairwise residual scatter with Pearson r:
       corr(MLP, GRU),  corr(MLP, WH),  corr(GRU, WH)

High inter-model correlation means the models make the same mistakes →
less diversity → smaller ensemble gain.

Outputs
-------
outputs/test8_residual_scatter.png
outputs/test8_residual_pairwise.png
outputs/test8_residual_correlation.md
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from _common import (
    FIGSIZE,
    OUTPUT_DIR,
    SAMPLE_HZ,
    build_test_arrays_best,
    get_device,
    pearson,
    save_summary,
)


MODELS = ["MLP", "GRU", "WH"]
COLORS = {"MLP": "tomato", "GRU": "seagreen", "WH": "steelblue"}
PAIRS  = [("MLP", "GRU"), ("MLP", "WH"), ("GRU", "WH")]


# ── Residual scatter over time ────────────────────────────────────────────────

def plot_residual_scatter(resids: dict[str, np.ndarray], t_global: np.ndarray,
                          path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for ax, name in zip(axes, MODELS):
        r = resids[name]
        ax.scatter(t_global, r, s=1, alpha=0.25, color=COLORS[name], rasterized=True)
        ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
        rmse = float(np.sqrt(np.mean(r ** 2)))
        ax.set_ylabel("Residual [Nm]", fontsize=9)
        ax.set_title(f"{name}  (RMSE = {rmse:.4f} Nm)", fontsize=10)
        ax.set_ylim(np.percentile(r, 0.5), np.percentile(r, 99.5))
    axes[-1].set_xlabel("Concatenated test-split time [s]", fontsize=9)
    fig.suptitle("Signed residuals (pred − torAct) over test split", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


# ── Pairwise residual scatter ─────────────────────────────────────────────────

def plot_pairwise(resids: dict[str, np.ndarray], path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (a, b) in zip(axes, PAIRS):
        ra, rb = resids[a], resids[b]
        r = pearson(ra, rb)

        # Thin out points for legible scatter
        idx = np.random.default_rng(0).choice(len(ra),
                                               min(20_000, len(ra)),
                                               replace=False)
        ax.scatter(ra[idx], rb[idx], s=2, alpha=0.2,
                   color="slategray", rasterized=True)

        lim = max(np.percentile(np.abs(ra), 99.5),
                  np.percentile(np.abs(rb), 99.5))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.plot([-lim, lim], [-lim, lim], "k--", linewidth=0.7, alpha=0.5)

        ax.set_xlabel(f"{a} residual [Nm]", fontsize=9)
        ax.set_ylabel(f"{b} residual [Nm]", fontsize=9)
        ax.set_title(f"{a} vs {b}\nPearson r = {r:.4f}", fontsize=10)

    fig.suptitle("Pairwise residual correlation — test split", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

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
    t_global = arr["t_global"]

    resids = {
        "MLP": pred_mlp - y_true,
        "GRU": pred_gru - y_true,
        "WH":  pred_wh  - y_true,
    }

    # ── Console summary ───────────────────────────────────────────────────────
    print("\nOverall RMSE [Nm]:")
    for name, r in resids.items():
        print(f"  {name}: {float(np.sqrt(np.mean(r**2))):.4f}")

    corrs = {(a, b): pearson(resids[a], resids[b]) for a, b in PAIRS}
    print("\nPearson correlation of residuals:")
    for (a, b), r in corrs.items():
        print(f"  corr({a}, {b}) = {r:.4f}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_residual_scatter(resids, t_global,
                          OUTPUT_DIR / "test8_residual_scatter.png")
    plot_pairwise(resids, OUTPUT_DIR / "test8_residual_pairwise.png")

    # ── Report ────────────────────────────────────────────────────────────────
    lines = [
        f"Test samples: {len(y_true):,}",
        "",
        "Overall RMSE [Nm]:",
    ]
    for name, r in resids.items():
        lines.append(f"  {name}: {float(np.sqrt(np.mean(r**2))):.4f}")
    lines += ["", "Pairwise Pearson correlation of signed residuals:"]
    for (a, b), r in corrs.items():
        lines.append(f"  corr({a}, {b}) = {r:.4f}")
    lines += [
        "",
        "Interpretation:",
        "  r → 1.0  : models make identical mistakes → ensemble gain is small.",
        "  r → 0.0  : residuals are independent → ensemble can average out errors.",
        "  r → -1.0 : models are anti-correlated → ensemble would be near-perfect.",
    ]

    md_path = OUTPUT_DIR / "test8_residual_correlation.md"
    md_path.write_text(
        "# Test 8 — Residual Correlation\n\n" + "\n".join(lines),
        encoding="utf-8",
    )
    print(f"Wrote {md_path}")

    block = save_summary("Test 8 — Residual correlation", lines)
    print("\n" + block)
    return block


if __name__ == "__main__":
    main()
