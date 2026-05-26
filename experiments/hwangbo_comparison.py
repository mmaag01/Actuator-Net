"""Hwangbo et al. literature comparison.

Reference actuator: ANYmal joint actuator, peak torque ≈ 40 Nm.
Excitation: sinusoidal foot trajectories (1–25 Hz) over four minutes plus
manual disturbances → fast, oscillatory loading.

Filter applied to this thesis' data
-----------------------------------
- Loaded profiles : PMS, PLC
- Per-sample mask : regime == oscillation + transition  (rolling-std of torAct > 20 Nm)
- Peak            : 40 Nm  (used for RMSE-as-%-peak)

Usage
-----
    python experiments/hwangbo_comparison.py                 # both modes
    python experiments/hwangbo_comparison.py --mode evaluate
    python experiments/hwangbo_comparison.py --mode retrain
    python experiments/hwangbo_comparison.py --mode retrain --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from experiments._literature_common import (  # noqa: E402
    LiteratureFilter, classify_regimes_within_df, run_modes,
)


def _hwangbo_mask(df: pd.DataFrame) -> np.ndarray:
    """Keep rows whose regime is oscillation."""
    regime = classify_regimes_within_df(df[config.TARGET_COL].values)
    return regime == "oscillation"


HWANGBO_FILTER = LiteratureFilter(
    name="hwangbo",
    peak_torque_nm=40.0,
    load_profiles=("PMS", "PLC"),
    mask_fn=_hwangbo_mask,
    description="PMS+PLC files, target regime == oscillation",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("evaluate", "retrain", "both"),
                    default="both",
                    help="Which RMSE to compute (default: both).")
    p.add_argument("--force", action="store_true",
                    help="Force retraining even if checkpoints exist.")
    return p.parse_args()


def main():
    args = parse_args()
    modes = ("evaluate", "retrain") if args.mode == "both" else (args.mode,)

    ckpt_dir = config.PROJECT_ROOT / "checkpoints" / "literature"
    out_dir  = Path(__file__).resolve().parent / "outputs"

    run_modes(HWANGBO_FILTER, modes, ckpt_dir=ckpt_dir, out_dir=out_dir,
              force=args.force)


if __name__ == "__main__":
    main()
