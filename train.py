"""Training script for the actuator torque prediction model.

Usage
-----
    python train.py --model gru
    python train.py --model mlp --epochs 100 --batch_size 128
    python train.py --model mlp gru wh
"""

import argparse
import csv
import time

import joblib
import numpy as np
import torch # type: ignore
import torch.nn as nn # type: ignore

import config
from preprocessing import get_dataloaders, _get_scaler, _get_seq_len
from models import ActuatorGRU, WindowedMLP, WienerHammersteinNet


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train actuator torque model")
    parser.add_argument("--model", choices=["mlp", "gru", "wh"], nargs="+", required=True,
                        help="Model architecture(s) to train")
    return parser.parse_args()


# ── Device ────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Model factory ─────────────────────────────────────────────────────────────

def build_model(model_type: str, n_features: int) -> nn.Module:
    if model_type == "mlp":
        return WindowedMLP(
            seq_len=config.SEQ_LEN_MLP,
            n_features=n_features,
            hidden_size=config.MLP_HIDDEN_SIZE,
            n_layers=config.MLP_N_LAYERS,
        )
    if model_type == "wh":
        return WienerHammersteinNet(
            n_features=n_features,
            n_channels=config.WH_CHANNELS,
            na=config.WH_NA,
            nb=config.WH_NB,
            mlp_hidden=config.WH_MLP_HIDDEN,
            stable=config.WH_STABLE,
        )
    return ActuatorGRU(
        n_features=n_features,
        hidden_size=config.GRU_HIDDEN_SIZE,
        n_layers=config.GRU_N_LAYERS,
        dropout=config.GRU_DROPOUT,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Training / validation steps ───────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, scheduler, device) -> float:
    model.train()
    total_loss = 0.0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
        optimizer.step()
        scheduler.step()   # OneCycleLR steps per batch
        total_loss += loss.item() * len(X)
    return total_loss / len(loader.dataset)


def eval_epoch(model, loader, criterion, device) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            total_loss += criterion(model(X), y).item() * len(X)
    return total_loss / len(loader.dataset)


# ── Checkpoint ────────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch, val_loss, model_type, n_features):
    config.CHECKPOINT_DIR.mkdir(exist_ok=True)
    scaler = _get_scaler(model_type)
    seq_len = _get_seq_len(model_type)
    if model_type == "wh":
        model_config = {
            "seq_len":     seq_len,
            "n_features":  n_features,
            "n_channels":  config.WH_CHANNELS,
            "mlp_hidden":  config.WH_MLP_HIDDEN,
            "stable":      config.WH_STABLE,
            "scaler_type": scaler,
        }
    else:
        model_config = {
            "seq_len":     seq_len,
            "n_features":  n_features,
            "hidden_size": config.MLP_HIDDEN_SIZE if model_type == "mlp" else config.GRU_HIDDEN_SIZE,
            "n_layers":    config.MLP_N_LAYERS    if model_type == "mlp" else config.GRU_N_LAYERS,
            "scaler_type": scaler,
        }
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "model_type": model_type,
            "config": model_config,
        },
        config.CHECKPOINT_DIR / f"best_model_{model_type}_{scaler}.pt",
    )


# ── Single-model training ─────────────────────────────────────────────────────

def train_one(model_type: str, n_features: int, max_epochs: int, train_loader, val_loader, device):
    model = build_model(model_type, n_features).to(device)
    print(f"Model: {model_type.upper()} | Parameters: {count_parameters(model):,}")
    if model_type == "wh":
        print(f"Channels: {config.WH_CHANNELS} | MLP Hidden: {config.WH_MLP_HIDDEN} | Stable: {config.WH_STABLE}")
    elif model_type == "mlp":
        print(f"Hidden Layers: {config.MLP_N_LAYERS} | Hidden Layer Size: {config.MLP_HIDDEN_SIZE}")
    else:
        print(f"Hidden Layers: {config.GRU_N_LAYERS} | Hidden Layer Size: {config.GRU_HIDDEN_SIZE}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY
    )
    if model_type == "wh":
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    else:
        total_steps = len(train_loader) * max_epochs
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=config.ONE_CYCLE_MAX_LR, total_steps=total_steps,
        )

    best_val_loss    = float("inf")
    patience_counter = 0
    history          = []

    print(f"Training up to {max_epochs} epochs  (early-stop patience = {config.PATIENCE})\n")

    for epoch in range(1, max_epochs + 1):
        t_epoch_start = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, scheduler, device)
        val_loss   = eval_epoch(model, val_loader, criterion, device)
        history.append((epoch, train_loss, val_loss))

        improved = val_loss < best_val_loss
        marker   = " [saved]" if improved else f" (patience {patience_counter + 1}/{config.PATIENCE})"
        print(f"Epoch {epoch:4d} | train MSE {train_loss:.6f} | val MSE {val_loss:.6f}{marker} | duration {(time.perf_counter()-t_epoch_start):.3f} s")

        if improved:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(model, optimizer, epoch, val_loss, model_type, n_features)
        else:
            patience_counter += 1
            if patience_counter >= config.PATIENCE:
                print(f"\nEarly stopping triggered at epoch {epoch}.")
                break

    scaler = _get_scaler(model_type)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    history_path = config.RESULTS_DIR / f"loss_history_{model_type}_{scaler}.csv"
    with open(history_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_mse", "val_mse"])
        writer.writerows(history)

    print(f"\nBest val MSE {best_val_loss:.6f}")
    print(f"\nLoss history {history_path}")
    print(f"Checkpoint   {config.CHECKPOINT_DIR / f'best_model_{model_type}_{scaler}.pt'}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    device = get_device()
    print(f"Device : {device}")

    from evaluate import evaluate_single
    for model_type in args.model:
        scaler = _get_scaler(model_type)
        seq_len = _get_seq_len(model_type)
        print(f"\n{'='*60}")
        print(f"  Training: {model_type.upper()} Scaler: {scaler} Window: {seq_len}")
        print(f"{'='*60}\n")

        print("Loading and preprocessing data …")
        t0 = time.perf_counter()
        train_loader, val_loader, test_loader, scaler_X, scaler_y, feature_names = get_dataloaders(
            batch_size=config.BATCH_SIZE, save_scalers=False, scaler_type=scaler, seq_len=seq_len,
        )
        n_features = len(feature_names)
        t_data = time.perf_counter()-t0
        print(f"Data loaded in {t_data:.2f} s  |  "
              f"Features ({n_features}): {feature_names}\n")

        t_train_start = time.perf_counter()
        train_one(model_type, n_features, config.MAX_EPOCHS, train_loader, val_loader, device)

        joblib.dump(scaler_X, config.CHECKPOINT_DIR / f"scaler_X_{model_type}_{scaler}.pkl")
        joblib.dump(scaler_y, config.CHECKPOINT_DIR / f"scaler_y_{model_type}_{scaler}.pkl")
        np.save(config.CHECKPOINT_DIR / f"feature_names_{model_type}_{scaler}.npy",
                np.array(feature_names))
        dur = time.perf_counter() - t_train_start
        print(f"Model trained in {dur:.2f} s")

        print(f"\n--- Auto-evaluating {model_type.upper()} ---")
        evaluate_single(model_type, device, test_loader, scaler_y, scaler_X=scaler_X, dur=dur)


if __name__ == "__main__":
    main()

