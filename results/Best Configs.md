# ── Data categories ──────────────────────────────────────────────────────────
USE_MAIN    = True
USE_CRASHES = False
USE_OTHER   = False

UNITS = {'time':'s', 'torque':'Nm', 'velocity':'rad/s','position':'rad', 'current':'mA'}

# ── Features ─────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    'torDes', 'posDes', 'velDes', 'posAct', 'posErr', 'velErr',
    'velAct',  'accelAct', 'i', 'torEst',
    'torKdEst', 'kd', 'i2t', 't',
]
TARGET_COL       = 'torAct'
INCLUDE_I2T      = False   # i2t (thermal accumulation proxy)
INCLUDE_curr     = True
INCLUDE_torKdEst = False   # Kd contribution to torEst decomposition
INCLUDE_torEst   = True
INCLUDE_kd       = False   # derivative gain value
INCLUDE_posDes   = True   # desired position (always on in v1)
INCLUDE_accelAct = True   # actual acceleration (always on in v1)
INCLUDE_t        = False   # timestamp — adds absolute-time signal


# ── Feature Scaling ───────────────────────────────────────────────────────────
SCALER_TYPE_MLP  = 'standard'  # Options: 'standard', 'minmax', 'robust', 'quantile', 'power', 'polynomial'
SCALER_TYPE_GRU  = 'standard'  # Options: 'standard', 'minmax', 'robust', 'quantile', 'power', 'polynomial'
SCALER_TYPE_WH   = 'standard'  # Options: 'standard', 'minmax', 'robust', 'quantile', 'power', 'polynomial'

# Polynomial feature expansion (used when SCALER_TYPE = 'polynomial')
POLY_DEGREE = 2                # Degree of polynomial features (2 = quadratic)
POLY_INTERACTION_ONLY = False  # If True, only interaction terms (no x^2, x^3, etc.)
POLY_INCLUDE_BIAS = False      # Include bias column (constant term)

# Scaler-specific parameters (advanced)
SCALER_PARAMS = {
    'standard': {},
    'minmax': {'feature_range': (0, 1)},
    'robust': {'quantile_range': (25.0, 75.0)},  # Less sensitive to outliers
    'quantile': {'n_quantiles': 1000, 'output_distribution': 'uniform'},
    'power': {'method': 'yeo-johnson', 'standardize': True},  # Gaussianize features
}

# ── Sequence ──────────────────────────────────────────────────────────────────
SEQ_LEN_MLP = 30          # window / history length (timesteps)
SEQ_LEN_GRU = 30          # window / history length (timesteps)
SEQ_LEN_WH = 30          # window / history length (timesteps)

# ── MLP hyperparameters ───────────────────────────────────────────────────────
MLP_HIDDEN_SIZE = 32
MLP_N_LAYERS    = 3 # try

# ── GRU hyperparameters ───────────────────────────────────────────────────────
GRU_HIDDEN_SIZE = 32
GRU_N_LAYERS    = 3
GRU_DROPOUT     = 0.0

# ── Wiener-Hammerstein (dynoNet) hyperparameters ─────────────────────────────
WH_CHANNELS   = 8     # intermediate channels for both G-blocks
WH_NA         = 3     # denominator order (ignored when WH_STABLE=True) Higher order = more expressive but slower.
WH_NB         = 3     # numerator order (ignored when WH_STABLE=True)   Higher order = more expressive but slower.
WH_MLP_HIDDEN = 32    # hidden neurons in the inter-block MLP
WH_STABLE     = True  # sigmoid-based 2nd-order stable pole reparametrisation

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE       = 64
LR               = 1e-4
ONE_CYCLE_MAX_LR = 1e-3   # peak LR for OneCycleLR
MAX_EPOCHS       = 200
PATIENCE         = 20     # early-stopping patience (epochs)
GRAD_CLIP_NORM   = 1.0
WEIGHT_DECAY     = 0.0
RESIDUAL_TARGET  = False  # predict torAct-torEst; reconstruct at inference with +torEst

# ── Data split ────────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO  = 1 - TRAIN_RATIO - VAL_RATIO = 0.15  (implied)

# ── Acceleration smoothing ────────────────────────────────────────────────────
SMOOTH_ACCEL = True   # apply Savitzky-Golay smoothing to accelAct before windowing
SG_WINDOW    = 21     # must be odd; matches Test 3 analysis
SG_POLYORDER = 3

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42


|---------------
# ───── Data ────── | ───────────────────────────────────────────────────────────────────
Main                |
Crashes             |
Other               |
# ─ Preprocessing ─ | ─────────────
Seed                |
Scaler              |
Scaler Params       |
Accel. Smoothing    |
Sample Coverage     |
Polyorder           |
# ── Hyperparams ── | ──────────────────────────────────
Channels            |
Hidden Size         |
Layers              |
Num Order           |
Den Order           |
Stable              |
# ─── Training ──── | ───────────────────────
Batch Size          |
Learning Rate       |
One Cycle LR        |
Max Epochs          |
Patience            |
Grad Clip Norm      |
Window              |
# ─── Features ──── | ───────────────
Excl. Features      |
Units               |