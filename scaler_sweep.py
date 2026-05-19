"""Unified entry point — train and/or evaluate actuator torque models.

Usage
-----
    python main.py --train all
    python main.py --train mlp-gru
    python main.py --eval all
    python main.py --eval mlp-gru
    python main.py --train mlp-gru --eval mlp-gru

Training automatically evaluates each model after it finishes.
Use --eval alone for ensemble-only evaluation (no retraining).
"""

import argparse
import time

import joblib
import numpy as np
import torch

import config
from preprocessing import get_dataloaders
from train import train_one, get_device
from evaluate import evaluate_single, evaluate_ensemble

_ALL_MODELS = ["mlp", "gru", "wh"]
SCALERS = ['standard', 'minmax', 'robust', 'quantile', 'power', 'polynomial']
SCALERS = ['quantile', 'power', 'polynomial']
DATA_GROUPS = [['tStep', 'TMS', 'PMS', 'PLC'],
               ['tStep'], ['TMS'], ['PMS'], ['PLC'], 
               ['tStep', 'TMS', 'PMS'], ['tStep', 'TMS', 'PLC'], ['tStep', 'PMS', 'PLC'], ['TMS', 'PMS', 'PLC'], 
               ['tStep', 'TMS'], ['tStep', 'PMS'], ['tStep', 'PLC'], ['TMS', 'PLC'], ['PMS', 'PLC'], ['TMS', 'PMS']]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and/or evaluate actuator torque models")
    parser.add_argument(
        "--train", default=None,
        metavar="MODELS",
        help="Models to train: 'all' or hyphen-separated names, e.g. 'mlp-gru'",
    )
    parser.add_argument(
        "--eval", default=None,
        metavar="MODELS",
        help="Ensemble to evaluate: 'all' or hyphen-separated names, e.g. 'mlp-gru'",
    )
    args = parser.parse_args()
    if args.train is None and args.eval is None:
        parser.error("Specify at least one of --train or --eval.")
    return args


def _parse_models(arg: str) -> list[str]:
    return _ALL_MODELS if arg == "all" else arg.split("-")


def main():
    args   = parse_args()
    device = get_device()

    _orig_seq_len = config.SEQ_LEN

    for scaler_type in SCALERS:
        print(f"\nDevice : {device}")
        print(f"Scaler : {scaler_type}")

        torch.manual_seed(config.SEED)
        np.random.seed(config.SEED)

        if args.train:
            for model_type in _parse_models(args.train):
                # Patch config so checkpoint names, CSV logging, and model shape are all correct
                setattr(config, f"SCALER_{model_type.upper()}", scaler_type)
                config.SEQ_LEN = getattr(config, f"SEQ_LEN_{model_type.upper()}", _orig_seq_len)

                print(f"\n{'='*60}")
                print(f"  Training: {model_type.upper()}  (scaler: {scaler_type}, seq_len: {config.SEQ_LEN})")
                print(f"{'='*60}\n")

                print("Loading and preprocessing data …")
                t0 = time.perf_counter()
                train_loader, val_loader, test_loader, scaler_X, scaler_y, feature_names = get_dataloaders(
                    batch_size=config.BATCH_SIZE, save_scalers=False, scaler_type=scaler_type)
                n_features = len(feature_names)
                print(f"Data loaded in {time.perf_counter() - t0:.2f} s")
                print(f"Features ({n_features}): {feature_names}\n")

                train_one(model_type, n_features, config.MAX_EPOCHS, train_loader, val_loader, device)
                joblib.dump(scaler_X, config.CHECKPOINT_DIR / f"scaler_X_{model_type}_{scaler_type}.pkl")
                joblib.dump(scaler_y, config.CHECKPOINT_DIR / f"scaler_y_{model_type}_{scaler_type}.pkl")
                np.save(config.CHECKPOINT_DIR / f"feature_names_{model_type}_{scaler_type}.npy",
                        np.array(feature_names))
                print(f"\n--- Auto-evaluating {model_type.upper()} ---")
                evaluate_single(model_type, device, test_loader, scaler_y)

                # Restore
                config.SEQ_LEN = _orig_seq_len

        if args.eval:
            model_names = _parse_models(args.eval)
            if len(model_names) == 1:
                print(f"\n{'='*60}")
                print(f"  Evaluating: {model_names[0].upper()}")
                print(f"{'='*60}\n")
                evaluate_single(model_names[0], device)
            else:
                print(f"\n{'='*60}")
                print(f"  Ensemble: {' + '.join(m.upper() for m in model_names)}")
                print(f"{'='*60}\n")
                evaluate_ensemble(model_names, device)

if __name__ == "__main__":
    main()
