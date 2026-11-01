"""Central configuration. Paths are overridable with environment variables so the
same code runs on Kaggle, locally and on the Pi."""
import os

# ---- data locations (Kaggle defaults) -------------------------------------
SISFALL_ROOT = os.environ.get(
    "SISFALL_ROOT", "/kaggle/input/datasets/nvnikhil0001/sis-fall-original-dataset/SisFall_dataset")
UNIMIB_PATH = os.environ.get(
    "UNIMIB_PATH", "/kaggle/input/datasets/wangboluo/unimib-shar-dataset")
# KFall mirror: https://www.kaggle.com/datasets/usmanabbasi2002/kfall-dataset
# Point this at the folder that contains SensorData/ and LabelData/ (run inspect_kfall()).
KFALL_ROOT = os.environ.get("KFALL_ROOT", "/kaggle/input/kfall-dataset/KFall Dataset")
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
PRETRAIN = dict(epochs=100, lr=1e-3, patience=25, batch_size=64, weight_decay=1e-4)
FINETUNE = dict(epochs=80, lr=5e-4, patience=25, batch_size=64, weight_decay=1e-4)
FOCAL_ALPHA, FOCAL_GAMMA = 0.25, 2.0

# Checkpoint rule (one rule, used everywhere): best validation AUPRC (threshold-free).
CHECKPOINT_RULE = "val_auprc"
# Operating-point rule: threshold chosen on validation to maximise F1. Reported alongside 0.5.
THRESHOLD_RULE = "val_f1_opt"

CONSECUTIVE = (1, 2, 3)   # trial-level aggregation sweep; 2 is the protocol of the submitted paper
EQUIVALENCE_MARGIN_F1 = 0.02   # TOST margin, pre-specified. Primary endpoint = trial-level F1 at n=2.

