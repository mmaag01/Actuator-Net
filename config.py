from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
DATA_PATH      = PROJECT_ROOT / "Data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
BEST_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "best_models"
RESULTS_DIR    = PROJECT_ROOT / "results"
BEST_RESULTS_DIR    = PROJECT_ROOT / "results" / "best_models"


# ── Data categories ───────────────────────────────────────────────────────────
# Toggle which recording categories are loaded. Crashes and Other add more
# diversity but also more noise; enabling them without re-tuning may hurt RMSE.
USE_MAIN    = True
USE_CRASHES = True
USE_OTHER   = True

USE_BEST_MLP = False
USE_BEST_GRU = False
USE_BEST_WH  = False

SAVE_BEST = False

# Toggle which profile types are included in the loaded data.
# Disabling a type reduces training diversity for that regime.
# All four enabled is required for best_models/ saving (see evaluate.py).
USE_PLC             = True
USE_PMS             = True
USE_TMS             = True
USE_tStep           = True
USE_tStep_CmdErrs   = USE_tStep
USE_Misc            = False #def

# If True, subtracts the mean of the first N samples from position/torque
# signals to remove sensor offset. Not needed for current data.
ZERO_OFFSET         = False
maxAccel            = None # rad/s²

# ── Evaluation regimes ───────────────────────────────────────────────────────
# Number of trailing timesteps in each window that must ALL satisfy the regime
# condition. 1 = prediction step only; higher = stricter.
REGIME_WINDOW_LEN = 1

# Unit conversion: accelAct physical (rad/s²) → df units after convertUnits.
# CSV stores mrpm; convertUnits applies *= (60/(2π)) * 0.001, and the gear
# ratio 1.5 appears cubed in the accel chain: df = physical * 1.5³ * 60².
_ACCEL_DF = lambda rad_s2: rad_s2 * (1.5**3) * (60**2)

# Each regime: (label, feature_col, mode, threshold_in_df_units)
#   mode 'below' : |feature| <  threshold at all trailing REGIME_WINDOW_LEN steps
#   mode 'above' : |feature| >= threshold at all trailing REGIME_WINDOW_LEN steps
# feature_col must be present in FEATURE_COLS and its INCLUDE_* flag must be True.
# Regime toggles — set to False to skip that regime in evaluate_single output.
USE_HOLD        = False
USE_DYNAMIC     = False
USE_REST        = False
USE_TRANSITION  = False
USE_OSCILLATION = False
# False True

EVAL_REGIMES: list[tuple[str, str, str, float]] = [
    ("hold",    "accelAct", "below", _ACCEL_DF(130)),   # |accelAct| <  130 rad/s²
    ("dynamic", "accelAct", "above", _ACCEL_DF(130)),   # |accelAct| >= 130 rad/s²
]

# Rolling torque-std regimes (rest / transition / oscillation).
# Window is centered: TORQUE_STD_HALF_WINDOW samples each side of the
# prediction step → total window = 2 * HALF + 1 = 201 samples at 1 kHz.
TORQUE_STD_HALF_WINDOW = 100

# Each entry: (label, lo_nm, hi_nm)
#   lo_nm = None → no lower bound   (matches std from 0)
#   hi_nm = None → no upper bound   (matches std to ∞)
TORQUE_STD_REGIMES: list[tuple[str, float | None, float | None]] = [
    ("rest",        None,  5.0),   # rolling std <  5 Nm
    ("transition",   5.0, 20.0),   # 5 ≤ rolling std < 20 Nm
    ("oscillation", 20.0, None),   # rolling std >= 20 Nm
]

UNITS = {'time': 's', 'torque': 'Nm', 'velocity': 'rad/s', 'position': 'rad', 'current': 'mA'}


# ── Features ──────────────────────────────────────────────────────────────────
# Full ordered list of available columns. INCLUDE_* flags below select the
# active subset; do not reorder this list.
FEATURE_COLS_V1 = ['torDes', 'posDes', 'velDes', 'posAct', 'posErr', 'velErr', 'velAct', 'accelAct', 'i', 'torEst']
FEATURE_COLS    = ['torDes', 'posDes', 'velDes', 'posAct',
                   'posErr', 'velErr', 'velAct', 'accelAct',
                   'i', 'torEst', 'torKdEst', 'kd', 'i2t', 't']

TARGET_COL = 'torAct'
# Each flag includes (+True) or drops (+False) the named feature.
# Ablation study (Test / Prompt 4) showed:
#   - i (current) is the most important single feature; removing it raises hold RMSE ~30%.
#   - torEst carries partial state history and meaningfully reduces overall RMSE.
#   - torKdEst, kd, i2t provided negligible lift and are off by default.
#   - t (timestamp) leaks absolute time and should stay off unless you have a specific reason.
INCLUDE_curr     = True    # motor current — single most important feature (Prompt 4)
INCLUDE_torEst   = True    # estimated torque — carries partial hold-state history (Prompt 4)
INCLUDE_posDes   = True    # desired position — removing this hurts transition RMSE (Prompt 4)
INCLUDE_accelAct = True    # actual acceleration — smoothed by SG filter below (Test 3)

INCLUDE_I2T      = False   # thermal accumulation proxy — negligible lift (Prompt 4)
INCLUDE_torKdEst = False   # Kd contribution to torEst — negligible lift (Prompt 4)
INCLUDE_kd       = False   # derivative gain value — negligible lift (Prompt 4)
INCLUDE_t        = False   # timestamp — introduces absolute-time leakage if enabled

N_FEATURES = (len(FEATURE_COLS)
              - int(not INCLUDE_I2T)
              - int(not INCLUDE_curr)
              - int(not INCLUDE_torKdEst)
              - int(not INCLUDE_torEst)
              - int(not INCLUDE_kd)
              - int(not INCLUDE_posDes)
              - int(not INCLUDE_accelAct)
              - int(not INCLUDE_t))


# ── Feature Scaling ───────────────────────────────────────────────────────────
# Controls how input features and the target are normalised before training.
# Changing this invalidates saved scalers — set FIT_NEW_SCALERS = True after any change.
# Options: 'standard' (zero-mean unit-variance), 'minmax' (0–1),
#          'robust' (IQR-based, outlier-resistant), 'quantile' (uniform output),
#          'power' (Yeo-Johnson, Gaussianises skewed features),
#          'polynomial' (expands features then applies StandardScaler).
# Not yet systematically swept; 'power' and 'minmax' performed similarly in spot checks.
SCALER_MLP     = 'standard'
SCALER_GRU     = 'quantile' # 'minmax'
SCALER_WH      = 'standard' # 'power'
FIT_NEW_SCALERS = True

# Polynomial expansion settings (only used when SCALER_<ARCH> = 'polynomial').
# Higher POLY_DEGREE increases feature count combinatorially — can cause memory issues.
POLY_DEGREE           = 2      # 2 = quadratic cross-terms; 3 adds cubics
POLY_INTERACTION_ONLY = False  # True = only cross-terms (no x², x³); reduces feature count
POLY_INCLUDE_BIAS     = False  # True = prepend a constant-1 column

# Per-scaler keyword arguments passed to sklearn constructors.
SCALER_PARAMS = {
    'standard': {},
    'minmax':   {'feature_range': (0, 1)},
    'robust':   {'quantile_range': (25.0, 75.0)},  # wider range = less aggressive
    'quantile': {'n_quantiles': 1000, 'output_distribution': 'uniform'},
    'power':    {'method': 'yeo-johnson', 'standardize': True},
}


# ── Sequence ──────────────────────────────────────────────────────────────────
# Number of consecutive timesteps fed as input to the model.
# Diagnostics (Tests 5b/5c) showed the loading transient before a hold is
# typically 150–400 samples back; SEQ_LEN=30 captures <10% of cases.
# SEQ_LEN sweep (Prompt 2.8b) found hold RMSE decreases monotonically up to
# ~325 with diminishing returns beyond that. Memory and training time scale
# linearly with SEQ_LEN for MLP; quadratically for GRU at long sequences.
SEQ_LEN = 30 # GRU: 75/20, MLP: 20
SEQ_LEN_MLP = 20
SEQ_LEN_GRU = 15 #25
SEQ_LEN_WH = 25 #20


# ── MLP hyperparameters ───────────────────────────────────────────────────────
# v1 best: hidden=32, layers=3
# Increasing hidden size or layers adds capacity but risks overfitting on
# small profile-specific datasets. Not formally swept beyond spot checks.
MLP_HIDDEN_SIZE = 32   # neurons per hidden layer; doubling adds ~2× parameters
MLP_N_LAYERS    = 3    # depth; more layers capture more abstract patterns


# ── GRU hyperparameters ───────────────────────────────────────────────────────
# v1 best: hidden=64, layers=4, dropout=0.0
# GRU hidden state implicitly carries sequence context, so it benefits more
# from longer SEQ_LEN than from a larger hidden size.
# Dropout helps when the model overfits (val loss >> train loss); currently 0.
GRU_HIDDEN_SIZE = 64    # hidden state size; larger = more memory capacity
GRU_N_LAYERS    = 4     # stacked GRU depth; >4 rarely helps and slows training
GRU_DROPOUT     = 0.0   # applied between GRU layers; increase if overfitting


# ── Wiener-Hammerstein (dynoNet) hyperparameters ──────────────────────────────
# v1: channels=8, na=2, nb=2, mlp_hidden=20, stable=True
# WH models physics-inspired structure: linear dynamics → nonlinearity → linear dynamics.
# WH_CHANNELS controls the width of the intermediate signal representation.
# WH_NA / WH_NB are the IIR filter orders (ignored when WH_STABLE=True, which
# forces a 2nd-order stable parametrisation via sigmoid — safer for training).
# Not formally swept; increasing WH_CHANNELS or WH_MLP_HIDDEN is the first
# lever to pull if the model underfits.
WH_CHANNELS   = 8    # parallel channels through both G-blocks; more = more expressive
WH_NA         = 2     # denominator (pole) order — ignored when WH_STABLE=True
WH_NB         = 2     # numerator (zero) order  — ignored when WH_STABLE=True
WH_MLP_HIDDEN = 32    # hidden neurons in the inter-block static nonlinearity
WH_STABLE     = True  # enforces stable poles via sigmoid reparametrisation; keep True


# ── Training ──────────────────────────────────────────────────────────────────
# Larger BATCH_SIZE = more stable gradient estimates but less frequent updates;
# smaller = noisier but can escape local minima. 64 is a standard default.
BATCH_SIZE = 64

# LR is the base learning rate for Adam (used as flat LR for WH).
# ONE_CYCLE_MAX_LR is the peak of the OneCycleLR cosine schedule for MLP/GRU.
# If training diverges, lower ONE_CYCLE_MAX_LR first. If it converges too
# slowly, raise it. Not formally swept.
LR               = 1e-4
ONE_CYCLE_MAX_LR = 1e-3   # peak LR for MLP/GRU OneCycleLR schedule

# MAX_EPOCHS is a ceiling; early stopping (PATIENCE) usually terminates before.
# Increasing MAX_EPOCHS is safe — it only matters if PATIENCE is also raised.
MAX_EPOCHS = 500 #500

# Number of epochs without val MSE improvement before training stops.
# Too low = stops before convergence; too high = wastes time after plateau.
# Current value of 20 has worked well across all architectures.
PATIENCE = 20 #20

# Clips the global gradient L2 norm to this value before each optimizer step.
# Prevents exploding gradients, especially important for GRU.
# Values between 0.5–5.0 are typical; 1.0 is a safe default.
GRAD_CLIP_NORM = 1.0 #1.0

# L2 weight penalty added to the loss (Adam weight_decay argument).
# 0.0 = disabled. Increase to e.g. 1e-5 if the model overfits.
WEIGHT_DECAY = 0.0 #1e-5

# If True, trains on (torAct - torEst) and adds torEst back at inference.
# Tested in Prompt 10 — converges faster but final RMSE is not meaningfully
# different from direct prediction. Off by default.
RESIDUAL_TARGET = False


# ── Data split ────────────────────────────────────────────────────────────────
# Chronological split — no shuffling across file boundaries to prevent leakage.
# Changing these shifts how much data each phase sees; test set is implied as
# 1 - TRAIN_RATIO - VAL_RATIO = 0.15. Not swept.
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO  = 0.15 (implied)


# ── Acceleration smoothing ────────────────────────────────────────────────────
# accelAct is numerically differentiated in firmware, which amplifies HF noise.
# Test 3 confirmed raw signal is noise-dominated above ~100 Hz.
# SG filter (window=21, order=3) removes HF noise without distorting motion content.
# Tested in Prompt 5 — smoothing reduces overall RMSE ~8–12% and hold RMSE ~15%.
SMOOTH_ACCEL = True    # apply Savitzky-Golay filter to accelAct before windowing
SG_WINDOW    = 21      # filter width in samples; tuned for 1000 Hz (= 21 ms); must be odd
SG_POLYORDER = 3       # polynomial degree fitted within the window; 3 = cubic


# ── Reproducibility ───────────────────────────────────────────────────────────
# Sets torch, numpy, and permutation-importance RNG seeds.
# Change to run with a different random initialisation.
SEED = 42 #