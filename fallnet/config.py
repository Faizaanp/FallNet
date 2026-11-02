"""Central configuration. Paths are overridable with environment variables so the
same code runs on Kaggle, locally and on the Pi."""
import os

# ---- data locations (Kaggle defaults with auto-discovery) -----------------
def _find_candidate_dir(candidates, default):
    for c in candidates:
        if os.path.exists(c):
            return c
    return default

SISFALL_ROOT = os.environ.get(
    "SISFALL_ROOT",
    _find_candidate_dir([
        "/kaggle/input/sisfall/SisFall_dataset/SisFall_dataset",
        "/kaggle/input/sisfall/SisFall_dataset",
        "/kaggle/input/sisfall",
        "/kaggle/working/data/sisfall/SisFall_dataset/SisFall_dataset",
        "/kaggle/working/data/sisfall/SisFall_dataset",
        "/kaggle/working/data/sisfall",
        "/kaggle/input/datasets/faizaanpochi/sisfall/SisFall_dataset/SisFall_dataset",
        "/kaggle/input/datasets/faizaanpochi/sisfall/SisFall_dataset",
        "/kaggle/input/datasets/faizaanpochi/sisfall",
        "/kaggle/input/datasets/nvnikhil0001/sis-fall-original-dataset/SisFall_dataset",
        "data/sisfall/SisFall_dataset",
        "data/sisfall",
    ], "/kaggle/input/sisfall")
)

UNIMIB_PATH = os.environ.get(
    "UNIMIB_PATH",
    _find_candidate_dir([
        "/kaggle/input/unimib-shar-dataset",
        "/kaggle/input/UniMiB SHAR Dataset",
        "/kaggle/working/data/unimib",
        "/kaggle/input/datasets/wangboluo/unimib-shar-dataset",
        "/kaggle/input/unimib-shar-dataset/UniMiB-SHAR/data",
        "/kaggle/input/unimib-shar/UniMiB-SHAR/data",
        "data/unimib",
    ], "/kaggle/input/unimib-shar-dataset")
)

# KFall mirror: https://www.kaggle.com/datasets/usmanabbasi2002/kfall-dataset
KFALL_ROOT = os.environ.get(
    "KFALL_ROOT",
    _find_candidate_dir([
        "/kaggle/input/kfall-dataset/KFall Dataset/KFall Dataset",
        "/kaggle/input/kfall-dataset/KFall Dataset",
        "/kaggle/input/kfall-dataset",
        "/kaggle/input/KFall Dataset/KFall Dataset",
        "/kaggle/input/KFall Dataset",
        "/kaggle/working/data/kfall/KFall Dataset/KFall Dataset",
        "/kaggle/working/data/kfall/KFall Dataset",
        "/kaggle/working/data/kfall",
        "/kaggle/input/datasets/usmanabbasi2002/kfall-dataset/KFall Dataset",
        "/kaggle/input/datasets/usmanabbasi2002/kfall-dataset",
        "data/kfall",
    ], "/kaggle/input/kfall-dataset")
)

OUT_DIR = os.environ.get("FALLNET_OUT", "/kaggle/working/fallnet_out")

# ---- signal processing (unchanged from the submitted paper) ---------------
TARGET_HZ = 20
SISFALL_HZ = 200
KFALL_HZ = 100
WINDOW_SIZE = 80        # 4 s at 20 Hz
STRIDE = 40             # 50 % overlap -> one window every 2 s
PEAK_RADIUS = 2         # windows within +-2 of the peak-magnitude window are 'fall'
ADXL_SCALE = (2 * 16) / (2 ** 13)   # SisFall ADXL345: +-16 g, 13 bit -> g

# ---- subject-disjoint split of the submitted paper (fixed, 38 subjects) ----
TRAIN_SUBJECTS = [f"SA{i:02d}" for i in range(1, 17)] + [f"SE{i:02d}" for i in range(1, 10)]
VAL_SUBJECTS = ["SA17", "SA18", "SA19", "SE10", "SE11", "SE12"]
TEST_SUBJECTS = ["SA20", "SA21", "SA22", "SA23", "SE13", "SE14", "SE15"]
ALL_SISFALL_SUBJECTS = ([f"SA{i:02d}" for i in range(1, 24)] + [f"SE{i:02d}" for i in range(1, 16)])

# ---- training defaults -----------------------------------------------------
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]   # >= 10 seeds (reviewer B1)
# FALLNET_EPOCH_SCALE < 1 shrinks every schedule (used only by the smoke test of the pipeline).
_ES = float(os.environ.get("FALLNET_EPOCH_SCALE", "1"))
def _ep(n): return max(1, int(round(n * _ES)))

PRETRAIN = dict(epochs=_ep(100), lr=1e-3, patience=_ep(25), batch_size=64, weight_decay=1e-4)
# Training recipe shared by *every* model (FallNet and all baselines) so that comparisons stay fair:
#   ema_decay  : exponential moving average of the weights (used for validation / checkpointing)
#   rot_deg    : max random 3-D rotation of the accelerometer axes (sensor-placement augmentation)
#   focal_alpha: positive-class weight of the focal loss
FINETUNE = dict(epochs=_ep(80), lr=5e-4, patience=_ep(25), batch_size=64, weight_decay=1e-4,
                ema_decay=float(os.environ.get("FALLNET_EMA", "0.0")),
                rot_deg=float(os.environ.get("FALLNET_ROT_DEG", "0.0")),
                focal_alpha=float(os.environ.get("FALLNET_FOCAL_ALPHA", "0.25")))
QAT_EPOCHS = _ep(30)
FOCAL_ALPHA, FOCAL_GAMMA = 0.25, 2.0

# Checkpoint rule (one rule, used everywhere): best validation AUPRC (threshold-free).
CHECKPOINT_RULE = "val_auprc"
# Operating-point rule: threshold chosen on validation to maximise F1. Reported alongside 0.5.
THRESHOLD_RULE = "val_f1_opt"

CONSECUTIVE = (1, 2, 3)   # trial-level aggregation sweep; 2 is the protocol of the submitted paper
EQUIVALENCE_MARGIN_F1 = 0.02   # TOST margin, pre-specified. Primary endpoint = trial-level F1 at n=2.

