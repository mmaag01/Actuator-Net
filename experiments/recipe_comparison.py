"""Prompt 16 — Training-recipe comparison: All-four vs No-PLC vs PMS-only.

Three training recipes × three architectures evaluated per-profile and on the
combined test set.  Only the No-PLC recipe requires fresh training; the other
two reuse existing checkpoints.

Recipes
-------
all-four  : best-model checkpoints (checkpoints/best_models/)
no-plc    : PMS + TMS + tStep only  (checkpoints/no_plc/{arch}.pt)
pms-only  : per-profile PMS checkpoints (checkpoints/per_profile/PMS_{arch}.pt)

All recipes use the per-architecture best-model scalers (fitted on all-four
data) so that the comparison is fair across recipes.

Outputs
-------
experiments/outputs/recipe_comparison.md
experiments/outputs/recipe_bar_{mlp,gru,wh}.png
prompts/SUMMARY+CONCLUSION.txt  (appended)

Usage
-----
    python experiments/recipe_comparison.py [--force]
    --force   Retrain No-PLC models from scratch even if checkpoints exist.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader as TDL, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from preprocessing import _get_feature_cols, _load_dataframes, _split_df, _make_windows, get_dataloaders
from models import ActuatorGRU, WindowedMLP, WienerHammersteinNet
from train import build_model, train_epoch, eval_epoch, count_parameters

OUTPUTS_DIR   = Path(__file__).resolve().parent / "outputs"
BEST_CKPT_DIR = config.CHECKPOINT_DIR / "best_models"
PER_PROF_DIR  = config.CHECKPOINT_DIR / "per_profile"
NO_PLC_DIR    = config.CHECKPOINT_DIR / "no_plc"
SUMMARY_CONC  = config.PROJECT_ROOT / "prompts" / "SUMMARY+CONCLUSION.txt"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
NO_PLC_DIR.mkdir(parents=True, exist_ok=True)

PROFILES      = ["PLC", "PMS", "TMS", "tStep"]
ARCHS         = ["mlp", "gru", "wh"]
RECIPES       = ["all-four", "no-plc", "pms-only"]
RECIPE_LABELS = {"all-four": "All-four", "no-plc": "No-PLC", "pms-only": "PMS-only"}
RECIPE_COLORS = {"all-four": "steelblue", "no-plc": "seagreen", "pms-only": "tomato"}

PROFILE_FLAGS = {
    "PLC":   {"USE_PLC": True,  "USE_PMS": False, "USE_TMS": False, "USE_tStep": False},
    "PMS":   {"USE_PLC": False, "USE_PMS": True,  "USE_TMS": False, "USE_tStep": False},
    "TMS":   {"USE_PLC": False, "USE_PMS": False, "USE_TMS": True,  "USE_tStep": False},
    "tStep": {"USE_PLC": False, "USE_PMS": False, "USE_TMS": False, "USE_tStep": True},
}

SAMPLE_HZ = 1000.0


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", nargs="?", const="all", default=None,
                   metavar="MODELS",
                   help="Retrain No-PLC models: bare --force retrains all; "
                        "--force mlp-wh retrains only those archs.")
    return p.parse_args()


def _parse_force(arg) -> set:
    """Return the set of arch names to force-retrain, or empty set."""
    if arg is None:
        return set()
    if arg == "all":
        return set(ARCHS)
    return set(arg.split("-"))


# ── Device ────────────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Scaler and checkpoint loaders ─────────────────────────────────────────────

def load_best_scalers(arch: str):
    sx = BEST_CKPT_DIR / f"scaler_X_{arch}.pkl"
    sy = BEST_CKPT_DIR / f"scaler_y_{arch}.pkl"
    assert sx.exists() and sy.exists(), (
        f"Best-model scalers not found for {arch} in {BEST_CKPT_DIR}. "
        f"Run: python main.py --train {arch}"
    )
    return joblib.load(sx), joblib.load(sy)


def load_model_from_path(path: Path, arch: str, device) -> nn.Module:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg  = ckpt["config"]
    if arch == "mlp":
        m = WindowedMLP(seq_len=cfg["seq_len"], n_features=cfg["n_features"],
                        hidden_size=cfg["hidden_size"], n_layers=cfg["n_layers"])
    elif arch == "wh":
        m = WienerHammersteinNet(n_features=cfg["n_features"],
                                  n_channels=cfg.get("n_channels", config.WH_CHANNELS),
                                  mlp_hidden=cfg.get("mlp_hidden", config.WH_MLP_HIDDEN),
                                  stable=cfg.get("stable", config.WH_STABLE))
    else:
        m = ActuatorGRU(n_features=cfg["n_features"],
                         hidden_size=cfg["hidden_size"], n_layers=cfg["n_layers"])
    m.load_state_dict(ckpt["model_state_dict"])
    return m.to(device).eval()


# ── Profile-specific data helpers ─────────────────────────────────────────────

def load_profile_dfs(profile: str) -> list:
    flags = PROFILE_FLAGS[profile]
    saved = {k: getattr(config, k) for k in flags}
    for k, v in flags.items():
        setattr(config, k, v)
    try:
        dfs = _load_dataframes()
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
    return dfs


def build_test_raw(dfs, feat_cols, sx, sy):
    """Returns (y_true_nm, X_windows_scaled).  y_true is in physical units."""
    seq_len = config.SEQ_LEN
    y_parts, Xw_parts = [], []
    for df in dfs:
        _, _, test_df = _split_df(df, config.TRAIN_RATIO, config.VAL_RATIO, seq_len)
        if len(test_df) < seq_len:
            continue
        X_raw = test_df[feat_cols].values.astype(np.float32)
        y_raw = test_df[config.TARGET_COL].values.astype(np.float32)
        Xs    = sx.transform(X_raw).astype(np.float32)
        Xw, _ = _make_windows(Xs, np.zeros(len(Xs), np.float32), seq_len)
        tgt   = slice(seq_len - 1, len(test_df))
        y_parts.append(y_raw[tgt])
        Xw_parts.append(Xw)
    if not y_parts:
        return np.empty(0, np.float32), np.empty((0, seq_len, len(feat_cols)), np.float32)
    return np.concatenate(y_parts), np.concatenate(Xw_parts)


def batched_predict(model, X: np.ndarray, sy, device, batch: int = 2048) -> np.ndarray:
    out = np.empty(len(X), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(X), batch):
            e = min(s + batch, len(X))
            xb = torch.from_numpy(X[s:e]).float().to(device)
            out[s:e] = model(xb).cpu().numpy().ravel()
    return sy.inverse_transform(out.reshape(-1, 1)).ravel()


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ── Per-profile + combined evaluation ────────────────────────────────────────

def evaluate_model(model, feat_cols, sx, sy, device) -> dict:
    """Evaluate on each profile test set and the combined test set.

    Returns {profile: rmse_nm, ..., "combined": rmse_nm}.
    """
    result = {}
    all_y, all_pred = [], []
    for prof in PROFILES:
        dfs = load_profile_dfs(prof)
        y_te, Xw_te = build_test_raw(dfs, feat_cols, sx, sy)
        if len(y_te) == 0:
            result[prof] = float("nan")
            continue
        pred = batched_predict(model, Xw_te, sy, device)
        result[prof] = rmse(y_te, pred)
        all_y.append(y_te)
        all_pred.append(pred)
    if all_y:
        result["combined"] = rmse(np.concatenate(all_y), np.concatenate(all_pred))
    else:
        result["combined"] = float("nan")
    return result


# ── No-PLC training ───────────────────────────────────────────────────────────

def _save_no_plc_ckpt(model, arch, n_features, epoch, val_loss, path: Path):
    if arch == "wh":
        model_cfg = {"seq_len": config.SEQ_LEN, "n_features": n_features,
                     "n_channels": config.WH_CHANNELS, "mlp_hidden": config.WH_MLP_HIDDEN,
                     "stable": config.WH_STABLE, "scaler_type": config.SCALER_TYPE}
    else:
        hidden = config.MLP_HIDDEN_SIZE if arch == "mlp" else config.GRU_HIDDEN_SIZE
        n_lay  = config.MLP_N_LAYERS    if arch == "mlp" else config.GRU_N_LAYERS
        model_cfg = {"seq_len": config.SEQ_LEN, "n_features": n_features,
                     "hidden_size": hidden, "n_layers": n_lay,
                     "scaler_type": config.SCALER_TYPE}
    torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                "val_loss": val_loss, "model_type": arch, "config": model_cfg}, path)


def train_no_plc(arch: str, sx, sy, n_features: int, device,
                 ckpt_path: Path, force: bool) -> tuple:
    """Train arch on PMS+TMS+tStep data using the pre-fitted best-model scalers.

    Returns (model, n_train_windows, best_epoch, best_val_loss).
    """
    # Build dataloaders with PLC disabled, using the supplied scalers
    saved_plc = config.USE_PLC
    config.USE_PLC = False
    try:
        train_loader, val_loader, _, _, _, _ = get_dataloaders(
            save_scalers=False, scaler_X=sx, scaler_y=sy
        )
    finally:
        config.USE_PLC = saved_plc

    n_train = len(train_loader.dataset)

    if ckpt_path.exists() and not force:
        print(f"    [{arch.upper()}] No-PLC checkpoint found — skipping training.")
        model = load_model_from_path(ckpt_path, arch, device)
        ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        return model, n_train, ckpt["epoch"], ckpt["val_loss"]

    model = build_model(arch, n_features).to(device)
    print(f"    [{arch.upper()}] No-PLC: {count_parameters(model):,} params  "
          f"train windows={n_train:,}")

    crit = nn.MSELoss()
    opt  = torch.optim.Adam(model.parameters(), lr=config.LR,
                             weight_decay=config.WEIGHT_DECAY)
    if arch == "wh":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _: 1.0)
    else:
        total_steps = len(train_loader) * config.MAX_EPOCHS
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=config.ONE_CYCLE_MAX_LR, total_steps=total_steps
        )

    best_val, pat_ctr, best_ep = float("inf"), 0, 1

    for epoch in range(1, config.MAX_EPOCHS + 1):
        tr = train_epoch(model, train_loader, opt, crit, sched, device)
        vl = eval_epoch(model, val_loader, crit, device)
        improved = vl < best_val
        tag = " [saved]" if improved else f" (pat {pat_ctr+1}/{config.PATIENCE})"
        print(f"      Ep {epoch:4d} | tr {tr:.5f} | val {vl:.5f}{tag}")
        if improved:
            best_val, pat_ctr, best_ep = vl, 0, epoch
            _save_no_plc_ckpt(model, arch, n_features, epoch, vl, ckpt_path)
        else:
            pat_ctr += 1
            if pat_ctr >= config.PATIENCE:
                print(f"      Early stop at epoch {epoch}.")
                break

    model = load_model_from_path(ckpt_path, arch, device)
    return model, n_train, best_ep, best_val


# ── Training-set size helpers ─────────────────────────────────────────────────

def count_all_four_train_windows(feat_cols, sx, sy):
    train_loader, _, _, _, _, _ = get_dataloaders(
        save_scalers=False, scaler_X=sx, scaler_y=sy
    )
    return len(train_loader.dataset)


def count_pms_only_train_windows(feat_cols, sx, sy):
    saved = {k: getattr(config, k) for k in PROFILE_FLAGS["PMS"]}
    for k, v in PROFILE_FLAGS["PMS"].items():
        setattr(config, k, v)
    try:
        train_loader, _, _, _, _, _ = get_dataloaders(
            save_scalers=False, scaler_X=sx, scaler_y=sy
        )
        n = len(train_loader.dataset)
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
    return n


# ── Worst-profile analysis ────────────────────────────────────────────────────

def worst_profile(results_arch: dict) -> tuple:
    """Returns (worst_rmse, worst_profile_name) over the four per-profile entries."""
    per_prof = {p: results_arch[p] for p in PROFILES if not np.isnan(results_arch.get(p, float("nan")))}
    if not per_prof:
        return float("nan"), "n/a"
    worst = max(per_prof, key=per_prof.get)
    return per_prof[worst], worst


def compute_worst_table(results: dict) -> dict:
    """worst[recipe][arch] = (rmse, profile_name)."""
    return {
        recipe: {arch: worst_profile(results[recipe][arch]) for arch in ARCHS}
        for recipe in RECIPES
    }


# ── Verdict ───────────────────────────────────────────────────────────────────

def determine_verdict(worst: dict) -> tuple[str, dict]:
    """Returns (verdict_str, arch_best_recipe)."""
    arch_best = {}
    for arch in ARCHS:
        arch_best[arch] = min(RECIPES, key=lambda r: worst[r][arch][0])

    n_no_plc_wins = sum(1 for a in ARCHS if arch_best[a] == "no-plc")
    n_all_four_wins = sum(1 for a in ARCHS if arch_best[a] == "all-four")

    # PMS-only competitive: within 30% of No-PLC worst
    n_pms_competitive = sum(
        1 for a in ARCHS
        if worst["pms-only"][a][0] <= worst["no-plc"][a][0] * 1.30
    )

    unique = set(arch_best.values())
    if len(unique) == 1:
        winner = list(unique)[0]
        verdict = (f"{RECIPE_LABELS[winner]} wins worst-profile RMSE for all 3 architectures.")
    elif n_no_plc_wins >= 2:
        verdict = (f"Exclude PLC: No-PLC wins worst-profile RMSE on {n_no_plc_wins}/3 architectures "
                   f"({', '.join(a.upper() for a in ARCHS if arch_best[a] == 'no-plc')}).")
    elif n_all_four_wins >= 2:
        verdict = (f"Keep all-four: wins worst-profile RMSE on {n_all_four_wins}/3 architectures.")
    else:
        verdict = ("Architecture-dependent: " +
                   ", ".join(f"{a.upper()}→{RECIPE_LABELS[arch_best[a]]}" for a in ARCHS) + ".")

    if n_pms_competitive >= 2:
        verdict += (f"  PMS-only is within 30% of No-PLC on worst-profile RMSE for "
                    f"{n_pms_competitive}/3 architectures — achievable with ~22% of all-four training data.")

    return verdict, arch_best


# ── Checkpoint replacement ────────────────────────────────────────────────────

def replace_best_models_with_no_plc(arch_best: dict, results: dict) -> list[str]:
    """Copy no-plc checkpoints to best_models/ for archs where no-plc won."""
    replaced = []
    for arch in ARCHS:
        if arch_best[arch] != "no-plc":
            continue
        src = NO_PLC_DIR / f"{arch}.pt"
        dst = BEST_CKPT_DIR / f"best_model_{arch}.pt"
        shutil.copy2(src, dst)
        new_rmse = results["no-plc"][arch]["combined"]
        json_path = BEST_CKPT_DIR / "best_rmse.json"
        best = json.loads(json_path.read_text()) if json_path.exists() else {}
        best[arch] = new_rmse
        json_path.write_text(json.dumps(best, indent=2))
        print(f"  Replaced best_model_{arch}.pt with No-PLC checkpoint "
              f"(combined RMSE = {new_rmse:.4f} Nm)")
        replaced.append(arch)
    return replaced


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_recipe_bars(results: dict, arch: str, path: Path):
    """Grouped bar chart: x = eval set, bars = recipes, one figure per arch."""
    eval_keys  = PROFILES + ["combined"]
    x = np.arange(len(eval_keys))
    n = len(RECIPES)
    width = 0.22

    fig, ax = plt.subplots(figsize=(13, 5))
    for i, recipe in enumerate(RECIPES):
        vals = [results[recipe][arch].get(k, float("nan")) for k in eval_keys]
        offset = (i - (n - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=RECIPE_LABELS[recipe],
                      color=RECIPE_COLORS[recipe], alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(eval_keys)
    ax.set_xlabel("Evaluation set")
    ax.set_ylabel("RMSE [Nm]")
    ax.set_title(f"{arch.upper()} — Per-profile RMSE by training recipe")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


# ── Markdown report ───────────────────────────────────────────────────────────

def write_report(results: dict, train_sizes: dict, worst: dict,
                 verdict: str, arch_best: dict, replaced: list, path: Path):
    def f(v): return f"{v:.3f}" if not np.isnan(v) else "n/a"
    def fw(recipe, arch):
        r, p = worst[recipe][arch]
        return f"{f(r)} ({p})"

    lines = [
        "## Training-Recipe Comparison: All-four vs No-PLC vs PMS-only",
        "",
        "Scalers: per-architecture best-model scalers (fitted on all-four data).",
        "Criterion: worst-profile RMSE across the four held-out profile test sets.",
        "",
        "### Training-set sizes",
        "",
        "| Recipe | Windows |",
        "|--------|---------|",
    ]
    for recipe in RECIPES:
        lines.append(f"| {RECIPE_LABELS[recipe]} | {train_sizes.get(recipe, '?'):,} |")

    lines += [
        "",
        "### Per-profile RMSE [Nm]",
        "",
        "| Recipe | Arch | PLC | PMS | TMS | tStep | Combined |",
        "|--------|------|-----|-----|-----|-------|----------|",
    ]
    for recipe in RECIPES:
        for arch in ARCHS:
            r = results[recipe][arch]
            row = (f"| {RECIPE_LABELS[recipe]} | {arch.upper()} "
                   f"| {f(r.get('PLC', float('nan')))} "
                   f"| {f(r.get('PMS', float('nan')))} "
                   f"| {f(r.get('TMS', float('nan')))} "
                   f"| {f(r.get('tStep', float('nan')))} "
                   f"| {f(r.get('combined', float('nan')))} |")
            lines.append(row)

    lines += [
        "",
        "### Worst-profile RMSE per recipe (decision criterion)",
        "",
        "| Recipe | MLP worst | GRU worst | WH worst |",
        "|--------|-----------|-----------|----------|",
    ]
    for recipe in RECIPES:
        lines.append(f"| {RECIPE_LABELS[recipe]} "
                     f"| {fw(recipe, 'mlp')} "
                     f"| {fw(recipe, 'gru')} "
                     f"| {fw(recipe, 'wh')} |")

    lines += [
        "",
        "### Architecture-best recipe",
        "",
        "| Arch | Best recipe |",
        "|------|-------------|",
    ]
    for arch in ARCHS:
        lines.append(f"| {arch.upper()} | {RECIPE_LABELS[arch_best[arch]]} |")

    lines += ["", "### Verdict", "", f"**{verdict}**"]

    if replaced:
        lines += [
            "",
            "### Checkpoint replacement",
            "",
            f"No-PLC checkpoints copied to `checkpoints/best_models/` "
            f"for: {', '.join(a.upper() for a in replaced)}.",
            "",
            "New headline combined RMSE:",
            "",
            "| Arch | Combined RMSE [Nm] |",
            "|------|--------------------|",
        ]
        for arch in replaced:
            lines.append(f"| {arch.upper()} | {f(results['no-plc'][arch]['combined'])} |")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}")


# ── SUMMARY+CONCLUSION append ─────────────────────────────────────────────────

def append_summary(results: dict, worst: dict, verdict: str):
    def f(v): return f"{v:.3f}" if not np.isnan(v) else "n/a"

    lines = [
        "",
        "=" * 72,
        "[Prompt 16 — Training-recipe comparison: All-four vs No-PLC vs PMS-only]",
        "=" * 72,
        "Purpose: Determine whether excluding PLC from training data improves",
        "worst-profile RMSE, and whether PMS-only training is competitive.",
        "",
    ]
    for recipe in RECIPES:
        worst_str = "  ".join(
            f"{a.upper()}: {f(worst[recipe][a][0])} ({worst[recipe][a][1]})"
            for a in ARCHS
        )
        lines.append(f"{RECIPE_LABELS[recipe]:12s}  worst-profile: {worst_str}")

    lines += ["", f"Verdict: {verdict}", ""]

    SUMMARY_CONC.parent.mkdir(exist_ok=True)
    with open(SUMMARY_CONC, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Appended to {SUMMARY_CONC}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args      = parse_args()
    force_set = _parse_force(args.force)
    device    = get_device()
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    if force_set:
        print(f"Force-retraining No-PLC: {', '.join(sorted(force_set)).upper()}")

    feat_cols  = _get_feature_cols()
    n_features = len(feat_cols)
    print(f"Device   : {device}")
    print(f"Features : {n_features} — {feat_cols}")
    print(f"SEQ_LEN  : {config.SEQ_LEN}  SMOOTH_ACCEL: {config.SMOOTH_ACCEL}")

    # ── 1. Load best-model scalers ────────────────────────────────────────────
    print("\n[1] Loading best-model scalers …")
    best_scalers = {}
    for arch in ARCHS:
        best_scalers[arch] = load_best_scalers(arch)
        sx, _ = best_scalers[arch]
        st = getattr(type(sx), "__name__", "?")
        print(f"  {arch.upper()} scaler: {sx.__class__.__name__}")

    # ── 2. Load / train models ────────────────────────────────────────────────
    models     = {r: {} for r in RECIPES}
    train_sizes = {}

    # All-four — use existing best_models/ checkpoints
    print("\n[2a] Loading All-four models …")
    for arch in ARCHS:
        path = BEST_CKPT_DIR / f"best_model_{arch}.pt"
        models["all-four"][arch] = load_model_from_path(path, arch, device)
        print(f"  {arch.upper()} loaded from {path.name}")
    sx0, sy0 = best_scalers["mlp"]
    train_sizes["all-four"] = count_all_four_train_windows(feat_cols, sx0, sy0)
    print(f"  All-four train windows: {train_sizes['all-four']:,}")

    # PMS-only — use existing per-profile PMS checkpoints
    print("\n[2b] Loading PMS-only models …")
    for arch in ARCHS:
        path = PER_PROF_DIR / f"PMS_{arch}.pt"
        assert path.exists(), (
            f"PMS per-profile checkpoint not found: {path}. "
            f"Run: python experiments/per_profile_training_v2.py"
        )
        models["pms-only"][arch] = load_model_from_path(path, arch, device)
        print(f"  {arch.upper()} loaded from {path.name}")
    train_sizes["pms-only"] = count_pms_only_train_windows(feat_cols, sx0, sy0)
    print(f"  PMS-only train windows: {train_sizes['pms-only']:,}")

    # No-PLC — train if needed
    print("\n[2c] No-PLC training (PMS + TMS + tStep) …")
    no_plc_meta = {}
    for arch in ARCHS:
        print(f"\n  [{arch.upper()}]")
        sx, sy = best_scalers[arch]
        ckpt_path = NO_PLC_DIR / f"{arch}.pt"
        model, n_tr, best_ep, best_val = train_no_plc(
            arch, sx, sy, n_features, device, ckpt_path, arch in force_set
        )
        models["no-plc"][arch] = model
        no_plc_meta[arch] = {"n_train": n_tr, "best_ep": best_ep, "best_val": best_val}
    train_sizes["no-plc"] = no_plc_meta[ARCHS[0]]["n_train"]
    print(f"\n  No-PLC train windows: {train_sizes['no-plc']:,}")

    # ── 3. Evaluate all models on all profiles + combined ─────────────────────
    print("\n[3] Evaluating all (recipe × arch) combinations …")
    results = {r: {} for r in RECIPES}
    for recipe in RECIPES:
        for arch in ARCHS:
            sx, sy = best_scalers[arch]
            print(f"  {RECIPE_LABELS[recipe]:10s} {arch.upper()} …", end="  ", flush=True)
            results[recipe][arch] = evaluate_model(
                models[recipe][arch], feat_cols, sx, sy, device
            )
            comb = results[recipe][arch]["combined"]
            print(f"combined RMSE={comb:.4f} Nm")

    # ── 4. Worst-profile analysis and verdict ─────────────────────────────────
    worst  = compute_worst_table(results)
    verdict, arch_best = determine_verdict(worst)
    print(f"\nVerdict: {verdict}")

    # Print primary table
    print("\nPer-profile RMSE [Nm]:")
    header = f"{'Recipe':<12} {'Arch':<5}" + "".join(f"{p:>9}" for p in PROFILES) + f"{'Combined':>10}"
    print(header)
    print("-" * len(header))
    for recipe in RECIPES:
        for arch in ARCHS:
            r = results[recipe][arch]
            row = (f"{RECIPE_LABELS[recipe]:<12} {arch.upper():<5}" +
                   "".join(f"{r.get(p, float('nan')):>9.3f}" for p in PROFILES) +
                   f"{r.get('combined', float('nan')):>10.3f}")
            print(row)

    print("\nWorst-profile RMSE [Nm]:")
    for recipe in RECIPES:
        row = f"  {RECIPE_LABELS[recipe]:<10}  " + "  ".join(
            f"{arch.upper()}: {worst[recipe][arch][0]:.3f} ({worst[recipe][arch][1]})"
            for arch in ARCHS
        )
        print(row)

    # ── 5. If No-PLC wins: replace best_models/ checkpoints ──────────────────
    no_plc_wins = "no-plc" in verdict.lower() or any(v == "no-plc" for v in arch_best.values())
    replaced = []
    if no_plc_wins:
        print("\n[5] No-PLC wins — replacing best_models/ checkpoints …")
        replaced = replace_best_models_with_no_plc(arch_best, results)

    # ── 6. Plots ──────────────────────────────────────────────────────────────
    print("\n[6] Plotting …")
    for arch in ARCHS:
        plot_recipe_bars(results, arch,
                         OUTPUTS_DIR / f"recipe_bar_{arch}.png")

    # ── 7. Report + summary ───────────────────────────────────────────────────
    print("\n[7] Writing report …")
    write_report(results, train_sizes, worst, verdict, arch_best, replaced,
                 OUTPUTS_DIR / "recipe_comparison.md")
    append_summary(results, worst, verdict)

    print("\nDone.")


if __name__ == "__main__":
    main()
