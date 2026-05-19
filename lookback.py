"""SEQ_LEN sweep — train one model across a range of window lengths.

Checkpoints are saved under checkpoints/lookback/{model}_seq{L}/ so runs
do not overwrite each other and can be resumed with --force omitted.

Usage
-----
    python lookback.py --train wh
    python lookback.py --train mlp --seq-lens 10 20 30 50 100 200
    python lookback.py --train gru --force   # retrain even if checkpoints exist
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

import config
from preprocessing import get_dataloaders
from train import train_one, get_device, _get_scaler
from models import ActuatorGRU, WindowedMLP, WienerHammersteinNet

# ── Defaults ──────────────────────────────────────────────────────────────────

SEQ_LENS = [1, 5, 10, 15, 20, 25, 30, 50, 75, 100]

_ORIG_CKPT_DIR = config.CHECKPOINT_DIR
LOOKBACK_CKPT_DIR = _ORIG_CKPT_DIR / "lookback"
OUT_DIR = Path(__file__).resolve().parent / "experiments" / "outputs"


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep SEQ_LEN for a single model architecture"
    )
    parser.add_argument("--train", required=True, choices=["mlp", "gru", "wh"],
                        help="Model architecture to train")
    parser.add_argument("--seq-lens", nargs="+", type=int, default=SEQ_LENS,
                        metavar="L", help="Window lengths to sweep (default: %(default)s)")
    parser.add_argument("--force", action="store_true",
                        help="Retrain even if a checkpoint already exists")
    return parser.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────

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
    m.to(device).eval()
    return m


def _evaluate(model, test_loader, scaler_y, device) -> tuple[float, float]:
    """Return (rmse_nm, mae_nm) on the test loader."""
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
    args        = parse_args()
    model_type  = args.train
    scaler_type = _get_scaler(model_type)
    device      = get_device()

    LOOKBACK_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"{'='*60}")
    print(f"  SEQ_LEN sweep — {model_type.upper()}  (scaler: {scaler_type})")
    print(f"  Lengths : {args.seq_lens}")
    print(f"  Device  : {device}")
    print(f"{'='*60}")

    results: list[dict] = []

    for seq_len in args.seq_lens:
        # ── Patch config for this run ─────────────────────────────────────────
        config.SEQ_LEN = seq_len
        config.SEQ_LEN_MLP = seq_len
        config.SEQ_LEN_GRU = seq_len
        config.SEQ_LEN_WH = seq_len
        run_dir = LOOKBACK_CKPT_DIR / f"{model_type}_seq{seq_len}"
        run_dir.mkdir(parents=True, exist_ok=True)
        config.CHECKPOINT_DIR = run_dir

        ckpt_path = run_dir / f"best_model_{model_type}_{scaler_type}.pt"

        print(f"\n{'─'*60}")
        print(f"  SEQ_LEN = {seq_len}")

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
            "rmse_nm":   rmse,
            "mae_nm":    mae,
            "train_s":   train_s,
            "elapsed_s": elapsed,
            "trained":   trained,
        })
        print(f"  → RMSE = {rmse:.3f} Nm  |  MAE = {mae:.3f} Nm  "
              f"|  train={train_s:.0f} s  |  total={elapsed:.0f} s"
              + ("" if trained else "  [resumed]"))

    # ── Restore config ────────────────────────────────────────────────────────
    config.CHECKPOINT_DIR = _ORIG_CKPT_DIR
    config.SEQ_LEN        = 30

    # ── Summary table ─────────────────────────────────────────────────────────
    best_rmse = min(r["rmse_nm"] for r in results)
    print(f"\n{'═'*52}")
    print(f"  SEQ_LEN sweep — {model_type.upper()}")
    print(f"{'─'*52}")
    print(f"  {'SEQ_LEN':>8}  {'RMSE (Nm)':>10}  {'MAE (Nm)':>10}  {'Train (s)':>10}  {'Trained':>7}")
    print(f"{'─'*60}")
    for r in results:
        marker = " ◄ best" if r["rmse_nm"] == best_rmse else ""
        print(f"  {r['seq_len']:>8}  {r['rmse_nm']:>10.3f}  "
              f"{r['mae_nm']:>10.3f}  {r['train_s']:>10.0f}  "
              f"{'yes' if r['trained'] else 'resumed':>7}{marker}")
    print(f"{'═'*52}")

    # ── CSV ───────────────────────────────────────────────────────────────────
    csv_path = OUT_DIR / f"lookback_{model_type}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["seq_len", "rmse_nm", "mae_nm", "train_s", "elapsed_s", "trained"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nWrote {csv_path}")


if __name__ == "__main__":
    main()
