"""Copy best-per-scaler checkpoints from the grid sweep into best_models/.

For each (model, scaler) pair that has a lookback CSV, finds the seq_len
with the lowest RMSE and copies the checkpoint + scaler artefacts.
"""

import csv
import json
import shutil
from pathlib import Path

ROOT       = Path(__file__).resolve().parent
CKPT_DIR   = ROOT / "checkpoints"
LOOKBACK   = CKPT_DIR / "lookback"
BEST_DIR   = CKPT_DIR / "best_models"
OUT_DIR    = ROOT / "experiments" / "outputs"

MODELS  = ["mlp", "gru", "wh"]
SCALERS = ["standard", "minmax", "power", "robust", "quantile", "polynomial"]

BEST_DIR.mkdir(parents=True, exist_ok=True)

best_rmse: dict[str, float] = {}
try:
    with open(BEST_DIR / "best_rmse.json") as f:
        best_rmse = json.load(f)
except FileNotFoundError:
    pass

for model in MODELS:
    for scaler in SCALERS:
        csv_path = OUT_DIR / f"lookback_{model}_{scaler}.csv"
        if not csv_path.exists():
            print(f"  [skip] no CSV for {model}/{scaler}")
            continue

        # Find best seq_len (lowest RMSE)
        best_row = None
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                rmse = float(row["rmse_nm"])
                if best_row is None or rmse < float(best_row["rmse_nm"]):
                    best_row = row

        if best_row is None:
            print(f"  [skip] empty CSV for {model}/{scaler}")
            continue

        best_seq = int(best_row["seq_len"])
        best_val = float(best_row["rmse_nm"])
        src_dir  = LOOKBACK / f"{model}_seq{best_seq}"
        src_ckpt = src_dir / f"best_model_{model}_{scaler}.pt"

        if not src_ckpt.exists():
            print(f"  [miss] {src_ckpt.relative_to(ROOT)} not found")
            continue

        dst_ckpt = BEST_DIR / f"best_model_{model}_{scaler}.pt"
        shutil.copy2(src_ckpt, dst_ckpt)

        # Copy scaler artefacts if present
        for suffix in [f"scaler_X_{model}.pkl", f"scaler_y_{model}.pkl",
                       f"feature_names_{model}.npy"]:
            src_a = src_dir / suffix
            if src_a.exists():
                shutil.copy2(src_a, BEST_DIR / suffix)

        key = f"{model}_{scaler}"
        best_rmse[key] = best_val
        print(f"  [ok] {model}/{scaler}: seq_len={best_seq}  RMSE={best_val:.4f}  → {dst_ckpt.name}")

with open(BEST_DIR / "best_rmse.json", "w") as f:
    json.dump(best_rmse, f, indent=2)
print(f"\nWrote {BEST_DIR / 'best_rmse.json'}")
