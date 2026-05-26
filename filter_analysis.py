"""Windowed filter analysis.

For each profile, reports what percentage of timestamps survive a
windowed maximum-absolute-value filter.

Filter rule: timestamp t is KEPT only if no timestamp in [t-HALF_WINDOW,
t+HALF_WINDOW] violates any signal threshold.

Edit the thresholds and HALF_WINDOW below, then run:
    python filter_analysis.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from preprocessing import _load_dataframes

# ── Tunable parameters ────────────────────────────────────────────────────────

HALF_WINDOW = 100   # samples in each direction (total window = 2*HALF_WINDOW+1)

THRESHOLDS = {          # maximum |value|; None = skip that signal
    'accelAct': 300.0 * (60/(2*np.pi))**2,  # rad/s²
    'velDes':    15.0,  # rad/s
    'velAct':    15.0,  # rad/s
    'posDes':     1.5,  # rad
}

# Per-profile overrides — only the signals you list here differ from THRESHOLDS.
# Keys must match keys in PROFILES above. Omit a profile to use THRESHOLDS for it.
PROFILE_THRESHOLDS: dict[str, dict[str, float | None]] = {
    'tStep': {'accelAct': 250.0},  # tStep has more aggressive accelAct values, so use a looser threshold for it
}

UNITS = {
    'accelAct': 'rad/s²',
    'velDes':   'rad/s',
    'velAct':   'rad/s',
    'posDes':   'rad',
    'posAct':   'rad',
}

# ── Profile definitions ───────────────────────────────────────────────────────

PROFILES = {
    'tStep': {'USE_PLC': False, 'USE_PMS': False, 'USE_TMS': False, 'USE_tStep': True,  'USE_tStep_CmdErrs': True},
    'TMS':   {'USE_PLC': False, 'USE_PMS': False, 'USE_TMS': True,  'USE_tStep': False, 'USE_tStep_CmdErrs': False},
    'PMS':   {'USE_PLC': False, 'USE_PMS': True,  'USE_TMS': False, 'USE_tStep': False, 'USE_tStep_CmdErrs': False},
    'PLC':   {'USE_PLC': True,  'USE_PMS': False, 'USE_TMS': False, 'USE_tStep': False, 'USE_tStep_CmdErrs': False},
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_profile_dfs(profile: str) -> list:
    flags = PROFILES[profile]
    saved = {k: getattr(config, k) for k in flags}
    for k, v in flags.items():
        setattr(config, k, v)
    try:
        dfs = _load_dataframes()
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
    return dfs


def effective_thresholds(profile: str) -> dict:
    """Merge THRESHOLDS with any per-profile overrides."""
    thr: dict = dict(THRESHOLDS)
    thr.update(PROFILE_THRESHOLDS.get(profile, {}))
    return thr


def dilated_bad_mask(series: np.ndarray, threshold: float, window: int) -> np.ndarray:
    """True where any sample within ±HALF_WINDOW violates the threshold."""
    bad = (np.abs(series) > threshold).astype(np.float32)
    return maximum_filter1d(bad, size=window, mode='constant', cval=0.0) > 0


def combined_keep_mask(df, window: int, thresholds: dict) -> np.ndarray:
    keep = np.ones(len(df), dtype=bool)
    for col, thr in thresholds.items():
        if thr is None or col not in df.columns:
            continue
        keep &= ~dilated_bad_mask(df[col].values, thr, window)
    return keep


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    window = 2 * HALF_WINDOW + 1

    print(f"Window: ±{HALF_WINDOW} samples ({window} total @ 1 kHz = {window/1000:.3f} s)\n")
    print("Default thresholds:")
    for col, thr in THRESHOLDS.items():
        status = f"|x| ≤ {thr} {UNITS[col]}" if thr is not None else "disabled"
        print(f"  {col:12s}: {status}")
    if PROFILE_THRESHOLDS:
        print("Per-profile overrides:")
        for prof, overrides in PROFILE_THRESHOLDS.items():
            for col, thr in overrides.items():
                status = f"|x| ≤ {thr} {UNITS[col]}" if thr is not None else "disabled"
                print(f"  {prof:<8} {col:12s}: {status}")
    print()

    sig_cols = [c for c, t in THRESHOLDS.items() if t is not None]

    header = (f"{'Profile':<8}  {'Total':>9}  {'Kept':>9}  {'% kept':>7}"
              + "".join(f"  {c:>12}" for c in sig_cols))
    print(header)
    print("-" * len(header))

    for profile in PROFILES:
        thr_profile = effective_thresholds(profile)
        dfs = load_profile_dfs(profile)
        total = sum(len(df) for df in dfs)
        if total == 0:
            print(f"{profile:<8}  (no data)")
            continue

        kept = sum(combined_keep_mask(df, window, thr_profile).sum() for df in dfs)
        pct  = 100.0 * kept / total

        per_sig = {}
        for col in sig_cols:
            thr = thr_profile.get(col)
            if thr is None:
                per_sig[col] = 100.0
                continue
            bad_n = sum(
                int(dilated_bad_mask(df[col].values, thr, window).sum())
                for df in dfs if col in df.columns
            )
            per_sig[col] = 100.0 * (total - bad_n) / total

        row = (f"{profile:<8}  {total:>9,}  {int(kept):>9,}  {pct:>6.1f}%"
               + "".join(f"  {per_sig[c]:>11.1f}%" for c in sig_cols))
        print(row)

    print()
    print("Per-signal columns show % of timestamps kept if only that signal's filter were applied (with dilation).")


if __name__ == "__main__":
    main()
