"""4×2 profile overview plot.

TLS  / TMS  — left: torDes         right: torAct (left y) + velAct (right y)
PMS  / PLC  — left: velDes + posDes (dual y)   right: velAct (left y) + torAct (right y)

velAct is dotted for TLS and TMS rows.
torAct is dotted for PMS and PLC rows.
x-axis labels/ticks shown only on the bottom row (PLC).
"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from data_utils import ImportData

# ── Files ────────────────────────────────────────────────────────────────────

FILES = [
    ("TLS",  "torque", PROJECT_ROOT / r"Data\Main\tStep\Nm35,70,105,140_0.2x2,0.15,0.1_1.0,1.5x3_0.09x4.csv"),
    ("TMS",  "torque", PROJECT_ROOT / r"Data\Main\TMS\TMS42_0.5-5_70.csv"),
    ("PMS",  "vel",    PROJECT_ROOT / r"Data\Main\PMS\PMS42_0.25-25_1.4xlim.csv"),
    ("PLC",  "vel",    PROJECT_ROOT / r"Data\Main\PLC\PLC_0.25-25.csv"),
]

# ── Colours ──────────────────────────────────────────────────────────────────

C_POS = "#1f77b4"
C_VEL = "#2ca02c"
C_TOR = "#d62728"

LW = 1.1

# ── Load helper ──────────────────────────────────────────────────────────────

imp = ImportData(units=config.UNITS)

def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=imp.cols)
    df = imp.drop_tail(df)
    df = imp.convertUnits(df)
    return df

def dual_legend(ax1, ax2, **kwargs):
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, **kwargs)

def hide_xaxis(ax):
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelbottom=False)

# ── Plot ─────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(4, 2, figsize=(16, 18))

for row, (label, layout, path) in enumerate(FILES):
    df  = load(path)
    t   = df["t"].values
    axL = axes[row, 0]
    axR = axes[row, 1]

    show_xaxis = label in ("TLS", "PLC")

    # dotted style: velAct dotted for TLS/TMS, torAct dotted for PMS/PLC
    vel_ls = ":" if layout == "torque" else "-"
    tor_ls = "-" if layout == "torque" else ":"

    if layout == "torque":
        # ── Left: torDes only ────────────────────────────────────────────────
        axL.plot(t, df["torDes"], color=C_TOR, lw=LW, label="Commanded Torque")
        axL.set_ylabel("Torque (Nm)")
        axL.set_title(f"{label} — Commanded Torque")
        axL.legend(fontsize=11, loc="best", labelspacing=0.5)

        # ── Right: torAct (left y) + velAct (right y) ────────────────────────
        axR2 = axR.twinx()
        axR.plot( t, df["torAct"], color=C_TOR, lw=LW, ls=tor_ls, label="Actual Joint Torque")
        axR2.plot(t, df["velAct"], color=C_VEL, lw=LW, ls=vel_ls, label="Sensor Fusion Filtered Fused Velocity")
        axR.set_ylabel("Torque (Nm)")
        axR2.set_ylabel("Velocity (rad/s)")
        axR.set_title(f"{label} — Actual Torque & Velocity")
        dual_legend(axR, axR2, fontsize=11, loc="best", labelspacing=0.5)

    else:
        # ── Left: velDes (left y) + posDes (right y) ─────────────────────────
        axL2 = axL.twinx()
        axL.plot( t, df["velDes"], color=C_VEL, lw=LW, label="Commanded Velocity")
        axL2.plot(t, df["posDes"], color=C_POS, lw=LW, ls="--", label="Commanded Position")
        axL.set_ylabel("Velocity (rad/s)")
        axL2.set_ylabel("Position (rad)")
        axL.set_title(f"{label} — Commanded Signals")
        dual_legend(axL, axL2, fontsize=11, loc="best", labelspacing=0.5)

        # ── Right: velAct (left y) + torAct (right y) ────────────────────────
        axR2 = axR.twinx()
        axR.plot( t, df["velAct"], color=C_VEL, lw=LW, ls=vel_ls, label="Filtered Joint Velocity")
        axR2.plot(t, df["torAct"], color=C_TOR, lw=LW, ls=tor_ls, label="Actual Joint Torque")
        axR.set_ylabel("Velocity (rad/s)")
        axR2.set_ylabel("Torque (Nm)")
        axR.set_title(f"{label} — Actual Velocity & Torque")
        dual_legend(axR, axR2, fontsize=11, loc="best", labelspacing=0.5)

    if show_xaxis:
        axL.set_xlabel("Time (s)")
        axR.set_xlabel("Time (s)")
    else:
        hide_xaxis(axL)
        hide_xaxis(axR)

    axL.xaxis.set_major_locator(ticker.AutoLocator())
    axR.xaxis.set_major_locator(ticker.AutoLocator())

plt.tight_layout()
plt.subplots_adjust(hspace=0.1)
plt.savefig(PROJECT_ROOT / "profile_overview.pdf", bbox_inches="tight")
plt.savefig(PROJECT_ROOT / "profile_overview.png", dpi=150, bbox_inches="tight")
print("Saved profile_overview.pdf / .png")
plt.show()
