"""SEQ_LEN × Scaler grid sweep.

Trains one model across all (scaler, window_length) combinations.
Checkpoints land in checkpoints/lookback/{model}_seq{L}/ and are
reused across runs (omit --force to resume).

A CSV is written after each scaler's full SEQ_LEN sweep:
    experiments/outputs/lookback_{model}_{scaler}.csv

Usage
-----
    python grid_sweep.py --train wh
    python grid_sweep.py --train mlp --seq-lens 10 20 30 50
    python grid_sweep.py --train wh --scalers standard power
    python grid_sweep.py --train gru --force
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

import config
from preprocessing import get_dataloaders, _get_scaler
from train import train_one, get_device
from models import ActuatorGRU, WindowedMLP, WienerHammersteinNet


# ── Defaults ──────────────────────────────────────────────────────────────────

SEQ_LENS = [1, 5, 10, 15, 20, 25, 30, 50, 75, 100]
SEQ_LENS = [5, 10, 15, 20, 25, 30, 35]
SCALERS  = ['standard', 'minmax', 'power', 'robust', 'quantile', 'polynomial']

_ORIG_CKPT_DIR    = config.CHECKPOINT_DIR
LOOKBACK_CKPT_DIR = _ORIG_CKPT_DIR / "lookback"
OUT_DIR           = Path(__file__).resolve().parent / "experiments" / "outputs"

_CSV_FIELDNAMES = ["seq_len", "scaler", "rmse_nm", "mae_nm", "train_s", "elapsed_s", "trained"]


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grid sweep: SEQ_LEN × Scaler for a single model architecture"
    )
    parser.add_argument("--train", required=True, choices=["mlp", "gru", "wh"],
                        help="Model architecture to sweep")
    parser.add_argument("--seq-lens", nargs="+", type=int, default=SEQ_LENS,
                        metavar="L", help="Window lengths to sweep (default: %(default)s)")
    parser.add_argument("--scalers", nargs="+", default=SCALERS,
                        metavar="S", help="Scalers to sweep (default: all)")
    parser.add_argument("--force", action="store_true",
                        help="Retrain even if a checkpoint already exists")
    return parser.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────mmm

def _load_model(model_type: str, ckpt: dict, device: torch.device) -> torch.nn.Module:
    cfg = ckpt["config"]
    if model_type == "mlp":
        m = WindowedMLP(seq_len=cfg["seq_len"], n_features=cfg["n_features"],
                        hidden_size=cfg["hidden_size"], n_layers=cfg["n_layers"])
    elif model_type == "gru":
        m = ActuatorGRU(n_features=cfg["n_features"], hidden_size=cfg["hidden_size"],
                        n_layers=cfg["n_layers"])
    else:
        m = WienerHammersteinNet(
            n_features=cfg["n_features"],
            n_channels=cfg.get("n_channels", config.WH_CHANNELS),
            mlp_hidden=cfg.get("mlp_hidden", config.WH_MLP_HIDDEN),
            stable=cfg.get("stable", config.WH_STABLE),
        )
    m.load_state_dict(ckpt["model_state_dict"])
    return m.to(device).eval()


def _evaluate(model, test_loader, scaler_y, device) -> tuple[float, float]:
    preds, targets = [], []
    with torch.no_grad():
        for X, y in test_loader:
            preds.append(model(X.to(device)).cpu().numpy())
            targets.append(y.numpy())
    p = scaler_y.inverse_transform(np.concatenate(preds).reshape(-1, 1)).ravel()
    t = scaler_y.inverse_transform(np.concatenate(targets).reshape(-1, 1)).ravel()
    return float(np.sqrt(np.mean((p - t) ** 2))), float(np.mean(np.abs(p - t)))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args       = parse_args()
    model_type = args.train
    device     = get_device()

    LOOKBACK_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"{'='*60}")
    print(f"  Grid sweep — {model_type.upper()}")
    print(f"  Scalers  : {args.scalers}")
    print(f"  Lengths  : {args.seq_lens}")
    print(f"  Device   : {device}")
    print(f"{'='*60}")

    for scaler_type in args.scalers:
        # Patch config so save_checkpoint picks up the right scaler name
        setattr(config, f"SCALER_{model_type.upper()}", scaler_type)

        results: list[dict] = []

        print(f"\n{'━'*60}")
        print(f"  Scaler : {scaler_type}")
        print(f"{'━'*60}")

        for seq_len in args.seq_lens:
            # Patch config for this (scaler, seq_len) cell
            config.SEQ_LEN     = seq_len
            config.SEQ_LEN_MLP = seq_len
            config.SEQ_LEN_GRU = seq_len
            config.SEQ_LEN_WH  = seq_len

            run_dir = LOOKBACK_CKPT_DIR / f"{model_type}_seq{seq_len}"
            run_dir.mkdir(parents=True, exist_ok=True)
            config.CHECKPOINT_DIR = run_dir
            config.RESULTS_DIR    = run_dir

            ckpt_path = run_dir / f"best_model_{model_type}_{scaler_type}.pt"

            print(f"\n{'─'*60}")
            print(f"  SEQ_LEN = {seq_len}  |  scaler = {scaler_type}")

            torch.manual_seed(config.SEED)
            np.random.seed(config.SEED)

            t0 = time.perf_counter()

            (train_loader, val_loader, test_loader,
             scaler_X, scaler_y, feature_names) = get_dataloaders(
                batch_size=config.BATCH_SIZE,
                save_scalers=False,
                scaler_type=scaler_type,
                seq_len=seq_len,
            )
            n_features = len(feature_names)
            print(f"  Data loaded in {time.perf_counter()-t0:.1f} s  "
                  f"| n_features={n_features}  "
                  f"train={len(train_loader.dataset):,}  "
                  f"test={len(test_loader.dataset):,}")

            if ckpt_path.exists() and not args.force:
                print(f"  [resume] checkpoint found — skipping training")
                train_s = 0.0
                trained = False
            else:
                t_train = time.perf_counter()
                train_one(model_type, n_features, config.MAX_EPOCHS,
                          train_loader, val_loader, device)
                train_s = time.perf_counter() - t_train
                trained = True

            ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
            model = _load_model(model_type, ckpt, device)

            rmse, mae = _evaluate(model, test_loader, scaler_y, device)
            elapsed   = time.perf_counter() - t0

            results.append({
                "seq_len":   seq_len,
                "scaler":    scaler_type,
                "rmse_nm":   rmse,
                "mae_nm":    mae,
                "train_s":   train_s,
                "elapsed_s": elapsed,
                "trained":   trained,
            })
            print(f"  → RMSE = {rmse:.4f} Nm  |  MAE = {mae:.4f} Nm  "
                  f"|  train={train_s:.0f} s"
                  + ("" if trained else "  [resumed]"))

        # ── Per-scaler summary ────────────────────────────────────────────────
        best_rmse = min(r["rmse_nm"] for r in results)
        print(f"\n{'═'*60}")
        print(f"  {model_type.upper()} — scaler: {scaler_type}")
        print(f"{'─'*60}")
        print(f"  {'SEQ_LEN':>8}  {'RMSE (Nm)':>10}  {'MAE (Nm)':>10}  {'Train (s)':>10}  {'Trained':>7}")
        print(f"{'─'*60}")
        for r in results:
            marker = " ◄ best" if r["rmse_nm"] == best_rmse else ""
            print(f"  {r['seq_len']:>8}  {r['rmse_nm']:>10.4f}  "
                  f"{r['mae_nm']:>10.4f}  {r['train_s']:>10.0f}  "
                  f"{'yes' if r['trained'] else 'resumed':>7}{marker}")
        print(f"{'═'*60}")

        # ── CSV — merge with existing rows, new results overwrite same seq_len ──
        csv_path = OUT_DIR / f"lookback_{model_type}_{scaler_type}.csv"
        if csv_path.exists():
            existing = {}
            with open(csv_path, newline="") as f:
                for row in csv.DictReader(f):
                    existing[int(row["seq_len"])] = row
            for r in results:
                existing[r["seq_len"]] = r
            merged = sorted(existing.values(), key=lambda r: int(r["seq_len"]))
        else:
            merged = sorted(results, key=lambda r: r["seq_len"])
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_CSV_FIELDNAMES)
            writer.writeheader()
            writer.writerows(merged)
        print(f"Wrote {csv_path}")

    # ── Restore config ────────────────────────────────────────────────────────
    config.CHECKPOINT_DIR = _ORIG_CKPT_DIR
    config.RESULTS_DIR    = _ORIG_CKPT_DIR.parent / "results"
    config.SEQ_LEN        = getattr(config, f"SEQ_LEN_{model_type.upper()}", 30)


if __name__ == "__main__":
    main()
