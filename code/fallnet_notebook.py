#cell 1 — Imports + Configuration
# ═══════════════════════════════════════════════════════════════════════════════
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import decimate, resample
from collections import defaultdict
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    f1_score, accuracy_score, confusion_matrix, precision_score, recall_score,
    ConfusionMatrixDisplay, classification_report
)

# ── Paths ──
SISFALL_ROOT = '/kaggle/input/datasets/nvnikhil0001/sis-fall-original-dataset/SisFall_dataset'
UNIMIB_PATH  = '/kaggle/input/datasets/wangboluo/unimib-shar-dataset'

# ── Signal Processing ──
TARGET_HZ   = 20
DECIMATE_Q  = 10            # 200 / 20 = 10
WINDOW_SIZE = 80            # 4 seconds × 20 Hz (Duan's optimal)
STRIDE      = 40            # 50% overlap

ADXL_RANGE      = 16
ADXL_RESOLUTION = 13
ADXL_SCALE      = (2 * ADXL_RANGE) / (2 ** ADXL_RESOLUTION)  # 0.00390625

# ── Subject-Disjoint Splits ──
TRAIN_SUBJECTS = [
    'SA01','SA02','SA03','SA04','SA05','SA06','SA07','SA08',
    'SA09','SA10','SA11','SA12','SA13','SA14','SA15','SA16',
    'SE01','SE02','SE03','SE04','SE05','SE06','SE07','SE08','SE09'
]
VAL_SUBJECTS   = ['SA17','SA18','SA19','SE10','SE11','SE12']
TEST_SUBJECTS  = ['SA20','SA21','SA22','SA23','SE13','SE14','SE15']

# ── Device ──
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = (device.type == 'cuda')   # mixed-precision only on GPU
print(f"Device: {device} | Mixed-precision: {USE_AMP}")


#cell 2 — Model Architecture
# ═══════════════════════════════════════════════════════════════════════════════

class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D conv features."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y


class FallNet(nn.Module):
    """
    FallNet: Depthwise-Separable CNN + SE Attention + BiGRU
    ~19.6K parameters, ~19 KB INT8.
    """
    def __init__(self, num_classes=1, in_channels=4):
        super().__init__()
        # Stage 1: DW + PW + BN + SE + Pool
        self.dw1 = nn.Conv1d(in_channels, in_channels, 5, padding=2, groups=in_channels)
        self.pw1 = nn.Conv1d(in_channels, 36, 1)
        self.bn1 = nn.BatchNorm1d(36)
        self.se1 = SEBlock1D(36, reduction=4)
        self.pool1 = nn.MaxPool1d(2)
        # Stage 2
        self.dw2 = nn.Conv1d(36, 36, 3, padding=1, groups=36)
        self.pw2 = nn.Conv1d(36, 54, 1)
        self.bn2 = nn.BatchNorm1d(54)
        self.se2 = SEBlock1D(54, reduction=4)
        self.pool2 = nn.MaxPool1d(2)
        # Stage 3 (no pool)
        self.dw3 = nn.Conv1d(54, 54, 3, padding=1, groups=54)
        self.pw3 = nn.Conv1d(54, 72, 1)
        self.bn3 = nn.BatchNorm1d(72)
        # Temporal: BiGRU(18) → 36-dim
        self.gru = nn.GRU(72, 18, batch_first=True, bidirectional=True)
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(36, 18), nn.ReLU(), nn.Dropout(0.3), nn.Linear(18, num_classes)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)                      # (B, C, L)
        x = self.pool1(self.se1(torch.relu(self.bn1(self.pw1(self.dw1(x))))))
        x = self.pool2(self.se2(torch.relu(self.bn2(self.pw2(self.dw2(x))))))
        x = torch.relu(self.bn3(self.pw3(self.dw3(x))))
        x = x.permute(0, 2, 1)                      # (B, L/4, 72)
        x, _ = self.gru(x)                          # (B, L/4, 36)
        return self.classifier(x[:, -1, :])          # (B, num_classes)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total:,} | FP32: {total*4/1024:.1f} KB | INT8: {total/1024:.1f} KB")
    return total

# Sanity check
_m = FallNet(num_classes=17).to(device)
count_params(_m)
print(f"Output (80,4): {_m(torch.randn(2,80,4).to(device)).shape}")
print(f"Output (60,4): {_m(torch.randn(2,60,4).to(device)).shape}")
del _m


#cell 3 — Data Loading: SisFall
# ═══════════════════════════════════════════════════════════════════════════════

def load_single_file(filepath):
    """Load .txt → 4 channels: acc_x, acc_y, acc_z, RMS."""
    data = pd.read_csv(filepath, header=None, sep=',')
    acc_bits = data.iloc[:, 0:3].values.astype(float)
    acc_g = acc_bits * ADXL_SCALE
    rms = np.sqrt(np.sum(acc_g**2, axis=1, keepdims=True))
    return np.concatenate([acc_g, rms], axis=1)

def downsample(signal, q=DECIMATE_Q):
    dec_axes = [decimate(signal[:, i], q=q, ftype='fir', zero_phase=True)
                for i in range(signal.shape[1])]
    min_len = min(len(ax) for ax in dec_axes)
    return np.column_stack([ax[:min_len] for ax in dec_axes])

def sliding_window(signal, window=WINDOW_SIZE, stride=STRIDE):
    return [signal[start:start+window]
            for start in range(0, len(signal) - window + 1, stride)]

def load_sisfall(root_path, allowed_subjects, peak_radius=2):
    """Returns X (N,80,4), y (N,), file_ids (N,) for trial-level eval."""
    X, y, file_ids = [], [], []
    for subdir, _, files in os.walk(root_path):
        subject = os.path.basename(subdir)
        if subject not in allowed_subjects:
            continue
        for fname in sorted(files):
            if not fname.endswith('.txt') or (not fname.startswith('F') and not fname.startswith('D')):
                continue
            filepath = os.path.join(subdir, fname)
            signal = load_single_file(filepath)
            if signal is None or len(signal) < DECIMATE_Q * WINDOW_SIZE:
                continue
            signal_ds = downsample(signal)
            windows = sliding_window(signal_ds)
            if len(windows) == 0:
                continue
            is_fall = fname.startswith('F')
            if not is_fall:
                X.extend(windows)
                y.extend([0] * len(windows))
                file_ids.extend([fname] * len(windows))
            else:
                mags = [np.sqrt(np.sum(w**2, axis=1)).max() for w in windows]
                peak_idx = int(np.argmax(mags))
                for i, w in enumerate(windows):
                    label = 1 if abs(i - peak_idx) <= peak_radius else 0
                    X.append(w)
                    y.append(label)
                    file_ids.append(fname)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), file_ids

print("Loading SisFall...")
X_train, y_train, ids_train = load_sisfall(SISFALL_ROOT, TRAIN_SUBJECTS)
X_val, y_val, ids_val       = load_sisfall(SISFALL_ROOT, VAL_SUBJECTS)
X_test, y_test, ids_test    = load_sisfall(SISFALL_ROOT, TEST_SUBJECTS)

# Z-score normalization (train stats only)
mean = X_train.mean(axis=(0,1), keepdims=True)
std  = X_train.std(axis=(0,1), keepdims=True)
X_train = (X_train - mean) / (std + 1e-8)
X_val   = (X_val   - mean) / (std + 1e-8)
X_test  = (X_test  - mean) / (std + 1e-8)

# Save normalization stats for Pi deployment
np.savez('norm_stats.npz', mean=mean.squeeze(), std=std.squeeze())

print(f"Train: {X_train.shape}, Falls: {y_train.sum()}/{len(y_train)}")
print(f"Val:   {X_val.shape}, Falls: {y_val.sum()}/{len(y_val)}")
print(f"Test:  {X_test.shape}, Falls: {y_test.sum()}/{len(y_test)}")

# Class weight (softened sqrt)
n_adl, n_fall = np.sum(y_train == 0), np.sum(y_train == 1)
weight_fall = np.sqrt(n_adl / n_fall) if n_fall > 0 else 1.0
print(f"Class weight (fall): {weight_fall:.3f}")


#cell 4 — Data Loading: UniMiB SHAR
# ═══════════════════════════════════════════════════════════════════════════════

def load_unimib_aligned(csv_path):
    df = pd.read_csv(csv_path)
    X, y = [], []
    for seg_id, group in df.groupby('ID'):
        group = group.sort_values('t')
        features_50hz = group[['ax', 'ay', 'az']].values
        features_20hz = resample(features_50hz, 60, axis=0)
        rms = np.sqrt(np.sum(features_20hz**2, axis=1, keepdims=True))
        features_20hz = np.concatenate([features_20hz, rms], axis=1)
        X.append(features_20hz)
        y.append(group['label'].iloc[0])
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32) - 1
    print(f"  Loaded {X.shape[0]} samples, shape: {X.shape}")
    return X, y

print("Loading UniMiB SHAR...")
X_unimib_train, y_unimib_train = load_unimib_aligned(os.path.join(UNIMIB_PATH, 'unimib_train.csv'))
X_unimib_val,   y_unimib_val   = load_unimib_aligned(os.path.join(UNIMIB_PATH, 'unimib_val.csv'))
X_unimib_test,  y_unimib_test  = load_unimib_aligned(os.path.join(UNIMIB_PATH, 'unimib_test.csv'))
assert y_unimib_train.min() == 0 and y_unimib_train.max() == 16


#cell 5 — Datasets, Loss, Training Utilities
# ═══════════════════════════════════════════════════════════════════════════════

class IMUDataset(Dataset):
    """Multi-class dataset (for UniMiB pre-training)."""
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


class IMUDatasetBinary(Dataset):
    """Binary dataset with optional time-series augmentation."""
    def __init__(self, X, y, augment=False, jitter_std=0.02, scale_range=(0.9, 1.1)):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float().unsqueeze(1)
        self.augment = augment
        self.jitter_std = jitter_std
        self.scale_lo, self.scale_hi = scale_range
    def __len__(self): return len(self.y)
    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment:
            x = x.clone()
            x += torch.randn_like(x) * self.jitter_std        # sensor jitter
            x *= torch.empty(1).uniform_(self.scale_lo, self.scale_hi)  # amplitude scale
        return x, self.y[idx]


class FocalLoss(nn.Module):
    """Focal Loss for class-imbalanced binary classification."""
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1.0 - p_t) ** self.gamma * bce).mean()


def train_model(model, train_loader, val_loader, criterion,
                num_epochs=50, lr=1e-3, patience=15,
                freeze_backbone_epochs=0, task='binary',
                save_name='model_best.pth'):
    """
    Unified training loop.
    Optimizations: AdamW, mixed-precision (AMP), gradient clipping, early stopping.
    task: 'binary' or 'multiclass'
    """
    optimiser = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=num_epochs)
    scaler = torch.amp.GradScaler(enabled=USE_AMP)

    if freeze_backbone_epochs > 0:
        for name, param in model.named_parameters():
            if 'gru' not in name and 'classifier' not in name:
                param.requires_grad = False
        print(f"  🔒 Backbone frozen for {freeze_backbone_epochs} epochs")

    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': [],
               'val_sensitivity': [], 'val_specificity': [], 'lr': []}
    best_metric, best_epoch, patience_ctr = 0.0, 0, 0
    best_state = None

    hdr = f"{'Ep':>3} | {'TrLoss':>7} | {'VaLoss':>7} | {'Acc':>6} | {'F1':>5}"
    if task == 'binary':
        hdr += f" | {'Sens':>5} | {'Spec':>5}"
    print(f"  {hdr} | Status")
    print(f"  {'-'*len(hdr)}----------")

    for epoch in range(1, num_epochs + 1):
        # Unfreeze backbone
        if freeze_backbone_epochs > 0 and epoch == freeze_backbone_epochs + 1:
            for param in model.parameters():
                param.requires_grad = True
            optimiser = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=num_epochs - freeze_backbone_epochs)
            scaler = torch.amp.GradScaler(enabled=USE_AMP)
            print(f"  🔓 Backbone unfrozen at epoch {epoch}")

        # ── Train ──
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimiser.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=USE_AMP):
                loss = criterion(model(X_batch), y_batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimiser)
            scaler.update()
            train_loss += loss.item()

        # ── Validate ──
        model.eval()
        all_preds, all_labels = [], []
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                with torch.amp.autocast(device_type=device.type, enabled=USE_AMP):
                    logits = model(X_batch)
                    val_loss += criterion(logits, y_batch).item()
                if task == 'binary':
                    preds = (torch.sigmoid(logits).cpu().numpy() >= 0.5).astype(int).flatten()
                else:
                    preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y_batch.cpu().numpy().astype(int).flatten())

        val_acc = accuracy_score(all_labels, all_preds)
        if task == 'binary':
            val_f1 = f1_score(all_labels, all_preds, zero_division=0)
            val_sens = recall_score(all_labels, all_preds, zero_division=0)
            val_spec = recall_score(all_labels, all_preds, pos_label=0, zero_division=0)
            metric = val_f1
        else:
            val_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
            val_sens = val_spec = 0.0
            metric = val_acc

        tl = train_loss / len(train_loader)
        vl = val_loss / len(val_loader)
        history['train_loss'].append(tl)
        history['val_loss'].append(vl)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['val_sensitivity'].append(val_sens)
        history['val_specificity'].append(val_spec)
        history['lr'].append(optimiser.param_groups[0]['lr'])

        if metric > best_metric:
            best_metric, best_epoch, patience_ctr = metric, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, save_name)
            status = "✅ SAVED"
        else:
            patience_ctr += 1
            status = "⛔ STOP" if patience_ctr >= patience else f"   ({patience_ctr}/{patience})"

        row = f"  {epoch:3d} | {tl:7.4f} | {vl:7.4f} | {val_acc:5.2%} | {val_f1:5.3f}"
        if task == 'binary':
            row += f" | {val_sens:5.3f} | {val_spec:5.3f}"
        print(f"{row} | {status}")
        scheduler.step()

        if patience_ctr >= patience:
            print(f"  Early stop at epoch {epoch}. Best: {best_metric:.4f} (ep {best_epoch})")
            break

    if best_state:
        model.load_state_dict(best_state)
    return history, best_state, best_epoch, best_metric


#cell 6 — Phase 1: Pre-train on UniMiB SHAR (17-class HAR)
# ═══════════════════════════════════════════════════════════════════════════════

train_loader_u = DataLoader(IMUDataset(X_unimib_train, y_unimib_train), batch_size=64, shuffle=True,
                            num_workers=2, pin_memory=True)
val_loader_u   = DataLoader(IMUDataset(X_unimib_val, y_unimib_val), batch_size=128, shuffle=False,
                            num_workers=2, pin_memory=True)
test_loader_u  = DataLoader(IMUDataset(X_unimib_test, y_unimib_test), batch_size=128, shuffle=False,
                            num_workers=2, pin_memory=True)

model = FallNet(num_classes=17).to(device)
criterion_ce = nn.CrossEntropyLoss()

print(f"\n{'='*80}")
print("  Phase 1: Pre-training FallNet on UniMiB SHAR (17-class)")
print(f"{'='*80}")

history_p1, _, best_ep_p1, best_acc_p1 = train_model(
    model, train_loader_u, val_loader_u, criterion_ce,
    num_epochs=50, lr=1e-3, patience=15, task='multiclass',
    save_name='pretrain_best.pth'
)
print(f"  Best val accuracy: {best_acc_p1:.2%} at epoch {best_ep_p1}")


#cell 7 — Phase 1: Training Curves
# ═══════════════════════════════════════════════════════════════════════════════

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
epochs_r = range(1, len(history_p1['train_loss']) + 1)

ax1.plot(epochs_r, history_p1['train_loss'], label='Train', color='#2196F3', lw=2)
ax1.plot(epochs_r, history_p1['val_loss'], label='Val', color='#FF5722', lw=2)
ax1.axvline(x=best_ep_p1, color='green', ls='--', alpha=0.7, label=f'Best ({best_ep_p1})')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.set_title('Phase 1 Loss')
ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(epochs_r, [a*100 for a in history_p1['val_acc']], label='Val Acc', color='#4CAF50', lw=2)
ax2.axhline(y=80, color='red', ls='--', alpha=0.7, label='80% target')
ax2.axvline(x=best_ep_p1, color='green', ls='--', alpha=0.7)
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Phase 1 Accuracy'); ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout(); plt.savefig('figure_2_pretrain.png', dpi=150, bbox_inches='tight'); plt.show()


#cell 8 — Phase 1: Test + Confusion Matrix
# ═══════════════════════════════════════════════════════════════════════════════

UNIMIB_CLASSES = [
    'StandUpLay','StandUpSit','Walking','Running','GoUpStairs','Jumping',
    'GoDownStairs','LyingDown','SitDown','FallFwdHands','FallFwdKnees',
    'FallBack','FallSideward','FallSitChair','FallProtect','FallBackChair','Syncope'
]

model.eval()
test_preds, test_labels = [], []
with torch.no_grad():
    for X_batch, y_batch in test_loader_u:
        logits = model(X_batch.to(device))
        test_preds.extend(logits.argmax(dim=1).cpu().numpy())
        test_labels.extend(y_batch.numpy())

print(classification_report(test_labels, test_preds, target_names=UNIMIB_CLASSES, digits=3, zero_division=0))

cm = confusion_matrix(test_labels, test_preds)
fig, ax = plt.subplots(figsize=(14, 12))
disp = ConfusionMatrixDisplay(cm, display_labels=UNIMIB_CLASSES)
disp.plot(ax=ax, cmap='Blues', values_format='d', xticks_rotation=45)
plt.tight_layout(); plt.savefig('figure_pretrain_cm.png', dpi=150, bbox_inches='tight'); plt.show()


#cell 9 — Phase 2A: Fine-tune WITH Pre-trained Weights
# ═══════════════════════════════════════════════════════════════════════════════

sisfall_train_loader = DataLoader(
    IMUDatasetBinary(X_train, y_train, augment=True),   # ← augmentation ON
    batch_size=64, shuffle=True, num_workers=2, pin_memory=True
)
sisfall_val_loader = DataLoader(
    IMUDatasetBinary(X_val, y_val, augment=False),
    batch_size=128, shuffle=False, num_workers=2, pin_memory=True
)
sisfall_test_loader = DataLoader(
    IMUDatasetBinary(X_test, y_test, augment=False),
    batch_size=128, shuffle=False, num_workers=2, pin_memory=True
)

# Load pre-trained backbone + replace head
model_pretrained = FallNet(num_classes=17).to(device)
model_pretrained.load_state_dict(torch.load('pretrain_best.pth', map_location=device))
model_pretrained.classifier = nn.Sequential(
    nn.Linear(36, 18), nn.ReLU(), nn.Dropout(0.3), nn.Linear(18, 1)
).to(device)

print(f"\n{'='*80}")
print("  Phase 2A: Fine-tuning WITH pre-trained weights")
print(f"{'='*80}")

history_pt, state_pt, best_ep_pt, best_f1_pt = train_model(
    model_pretrained, sisfall_train_loader, sisfall_val_loader,
    FocalLoss(alpha=0.25, gamma=2.0).to(device),
    num_epochs=50, lr=5e-4, patience=15,
    freeze_backbone_epochs=10, task='binary',
    save_name='sisfall_pretrained_best.pth'
)


#cell 10 — Phase 2B: Train FROM SCRATCH (Ablation Baseline)
# ═══════════════════════════════════════════════════════════════════════════════

model_scratch = FallNet(num_classes=1).to(device)

print(f"\n{'='*80}")
print("  Phase 2B: Training FROM SCRATCH")
print(f"{'='*80}")
count_params(model_scratch)

history_sc, state_sc, best_ep_sc, best_f1_sc = train_model(
    model_scratch, sisfall_train_loader, sisfall_val_loader,
    FocalLoss(alpha=0.25, gamma=2.0).to(device),
    num_epochs=50, lr=5e-4, patience=15,
    freeze_backbone_epochs=0, task='binary',
    save_name='sisfall_scratch_best.pth'
)


#cell 11 — Phase 2: Comparison Plots
# ═══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
ep_pt = range(1, len(history_pt['train_loss']) + 1)
ep_sc = range(1, len(history_sc['train_loss']) + 1)

axes[0].plot(ep_pt, history_pt['val_loss'], label='Pretrained', color='#2196F3', lw=2)
axes[0].plot(ep_sc, history_sc['val_loss'], label='Scratch', color='#FF5722', lw=2, ls='--')
axes[0].set_title('Val Loss'); axes[0].set_xlabel('Epoch'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(ep_pt, history_pt['val_f1'], label='Pretrained', color='#4CAF50', lw=2)
axes[1].plot(ep_sc, history_sc['val_f1'], label='Scratch', color='#FF9800', lw=2, ls='--')
axes[1].set_title('Val F1'); axes[1].set_xlabel('Epoch'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

axes[2].plot(ep_pt, history_pt['val_sensitivity'], label='Pretrained', color='#E91E63', lw=2)
axes[2].plot(ep_sc, history_sc['val_sensitivity'], label='Scratch', color='#9C27B0', lw=2, ls='--')
axes[2].set_title('Sensitivity'); axes[2].set_xlabel('Epoch'); axes[2].legend(); axes[2].grid(True, alpha=0.3)

plt.tight_layout(); plt.savefig('figure_3_finetune.png', dpi=150, bbox_inches='tight'); plt.show()


#cell 12 — Evaluation Functions + TABLE 2 + Confusion Matrices
# ═══════════════════════════════════════════════════════════════════════════════

def find_optimal_threshold(model, val_loader):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            probs = torch.sigmoid(model(X_batch.to(device))).cpu().numpy().flatten()
            all_probs.extend(probs)
            all_labels.extend(y_batch.numpy().astype(int).flatten())
    all_probs, all_labels = np.array(all_probs), np.array(all_labels)
    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.10, 0.91, 0.01):
        f1 = f1_score(all_labels, (all_probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    print(f"  Optimal threshold: {best_t:.2f} (val F1 = {best_f1:.4f})")
    return best_t


def evaluate_window_level(model, test_loader, threshold=0.5, name="Model"):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            probs = torch.sigmoid(model(X_batch.to(device))).cpu().numpy().flatten()
            all_probs.extend(probs)
            all_labels.extend(y_batch.numpy().astype(int).flatten())
    probs = np.array(all_probs)
    labels = np.array(all_labels)
    preds = (probs >= threshold).astype(int)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, zero_division=0)
    sens = recall_score(labels, preds, zero_division=0)
    spec = recall_score(labels, preds, pos_label=0, zero_division=0)
    prec = precision_score(labels, preds, zero_division=0)
    print(f"  {name} — Window: Acc={acc:.2%} F1={f1:.4f} Sens={sens:.4f} Spec={spec:.4f}")
    return {'accuracy': acc, 'f1': f1, 'sensitivity': sens, 'specificity': spec,
            'precision': prec, 'probs': probs}


def evaluate_trial_level(y_true, y_pred, file_ids, consecutive_thresh=2, name="Model"):
    trials = defaultdict(lambda: {'true': [], 'pred': []})
    for fid, yt, yp in zip(file_ids, y_true, y_pred):
        trials[fid]['true'].append(yt)
        trials[fid]['pred'].append(yp)
    trial_true, trial_pred = [], []
    for fid, data in trials.items():
        preds = data['pred']
        is_fall_pred = (any(sum(preds[i:i+consecutive_thresh]) == consecutive_thresh
                           for i in range(len(preds) - consecutive_thresh + 1))
                        if len(preds) >= consecutive_thresh else any(preds))
        trial_true.append(max(data['true']) == 1)
        trial_pred.append(is_fall_pred)
    t, p = np.array(trial_true), np.array(trial_pred)
    acc = accuracy_score(t, p); f1 = f1_score(t, p, zero_division=0)
    sens = recall_score(t, p, zero_division=0); spec = recall_score(t, p, pos_label=0, zero_division=0)
    prec = precision_score(t, p, zero_division=0)
    print(f"  {name} — Trial ({len(t)}): Acc={acc:.2%} F1={f1:.4f} Sens={sens:.4f} Spec={spec:.4f}")
    return {'accuracy': acc, 'f1': f1, 'sensitivity': sens, 'specificity': spec, 'precision': prec}

# ── Run evaluation ──
model_pretrained.load_state_dict(state_pt)
model_scratch.load_state_dict(state_sc)

print("\n--- Finding optimal thresholds ---")
thresh_pt = find_optimal_threshold(model_pretrained, sisfall_val_loader)
thresh_sc = find_optimal_threshold(model_scratch, sisfall_val_loader)

print("\n--- Window-level ---")
metrics_pt = evaluate_window_level(model_pretrained, sisfall_test_loader, thresh_pt, "Pretrained")
metrics_sc = evaluate_window_level(model_scratch, sisfall_test_loader, thresh_sc, "Scratch")

print("\n--- Trial-level ---")
trial_pt = evaluate_trial_level(y_test, (metrics_pt['probs'] >= thresh_pt).astype(int), ids_test, 2, "Pretrained")
trial_sc = evaluate_trial_level(y_test, (metrics_sc['probs'] >= thresh_sc).astype(int), ids_test, 2, "Scratch")

# TABLE 2
print(f"\n{'='*90}")
print("  TABLE 2 — Transfer Learning Ablation (SisFall Test)")
print(f"{'='*90}")
print(f"{'Condition':<25} | {'Acc':>7} | {'F1':>6} | {'Sens':>6} | {'Spec':>6} | {'Prec':>6}")
print(f"{'-'*90}")
for label, m in [('No pre-train (window)', metrics_sc), ('With pre-train (window)', metrics_pt),
                 ('No pre-train (trial)', trial_sc), ('With pre-train (trial)', trial_pt)]:
    print(f"{label:<25} | {m['accuracy']:>6.2%} | {m['f1']:>5.4f} | {m['sensitivity']:>5.4f} | "
          f"{m['specificity']:>5.4f} | {m['precision']:>5.4f}")
print(f"{'='*90}")
print(f"  Δ F1 (window): {metrics_pt['f1'] - metrics_sc['f1']:+.4f}")
print(f"  Δ F1 (trial):  {trial_pt['f1'] - trial_sc['f1']:+.4f}")

# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, probs, thresh, cmap) in zip(axes, [
    ('Pretrained', metrics_pt['probs'], thresh_pt, 'Blues'),
    ('Scratch', metrics_sc['probs'], thresh_sc, 'Oranges')]):
    preds = (probs >= thresh).astype(int)
    cm = confusion_matrix(y_test, preds)
    ConfusionMatrixDisplay(cm, display_labels=['ADL', 'Fall']).plot(ax=ax, cmap=cmap, values_format='d')
    ax.set_title(f'{name}\nF1={f1_score(y_test, preds, zero_division=0):.4f}')
plt.tight_layout(); plt.savefig('figure_4_confusion.png', dpi=150, bbox_inches='tight'); plt.show()


#cell 13 — ONNX Export + Quantization (3 Variants)
# ═══════════════════════════════════════════════════════════════════════════════
import onnxruntime as ort

# ── Load best model to CPU ──
model_fp32_cpu = FallNet(num_classes=1).to('cpu')
model_fp32_cpu.load_state_dict(torch.load('sisfall_pretrained_best.pth', map_location='cpu'))
model_fp32_cpu.eval()

# ── Export wrapper (fixes BiGRU initial_h shape for ONNX) ──
class FallNetExportWrapper(nn.Module):
    """Wrapper that registers h0 as a static buffer for correct ONNX BiGRU export."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer('h0', torch.zeros(2, 1, 18))

    def forward(self, x):
        m = self.model
        x = x.permute(0, 2, 1)
        x = m.pool1(m.se1(torch.relu(m.bn1(m.pw1(m.dw1(x))))))
        x = m.pool2(m.se2(torch.relu(m.bn2(m.pw2(m.dw2(x))))))
        x = torch.relu(m.bn3(m.pw3(m.dw3(x))))
        x = x.permute(0, 2, 1)
        x, _ = m.gru(x, self.h0)
        return m.classifier(x[:, -1, :])

wrapper = FallNetExportWrapper(model_fp32_cpu)
wrapper.eval()

# Verify wrapper == original
with torch.no_grad():
    diff = (model_fp32_cpu(torch.from_numpy(X_val[0:1]).float()) -
            wrapper(torch.from_numpy(X_val[0:1]).float())).abs().max().item()
    assert diff < 1e-6, f"Wrapper mismatch: {diff}"
    print(f"✅ Wrapper verified (diff={diff:.2e})")

# Export to ONNX
dummy = torch.randn(1, 80, 4)
torch.onnx.export(
    wrapper, dummy, "fallnet_fixed.onnx",
    input_names=["input"], output_names=["output"],
    opset_version=13, do_constant_folding=True,
    dynamo=False
)
print(f"✅ Exported fallnet_fixed.onnx ({os.path.getsize('fallnet_fixed.onnx')/1024:.1f} KB)")

# Verify ONNX == PyTorch
sess = ort.InferenceSession("fallnet_fixed.onnx", providers=["CPUExecutionProvider"])
with torch.no_grad():
    for i in range(1000):
        s = X_val[i:i+1].astype(np.float32)
        pt = model_fp32_cpu(torch.from_numpy(s).float()).item()
        ox = sess.run(None, {"input": s})[0].flatten()[0]
        assert abs(pt - float(ox)) < 1e-5
print("✅ ONNX FP32 matches PyTorch (1000 samples)")

# ── Preprocess: fuse Conv+BN before quantization (critical for small models) ──
from onnxruntime.quantization import (
    quant_pre_process, quantize_static, quantize_dynamic,
    QuantType, QuantFormat, CalibrationDataReader
)

quant_pre_process(
    input_model_path="fallnet_fixed.onnx",
    output_model_path="fallnet_preprocessed.onnx"
)
fp32_path = "fallnet_preprocessed.onnx"
print(f"✅ Preprocessed: {fp32_path} ({os.path.getsize(fp32_path)/1024:.1f} KB)")

# ── INT8 Static (Full PTQ) ──
class CalibReader(CalibrationDataReader):
    def __init__(self, X, batch_size=1):
        self.X = X.astype(np.float32)
        self.idx = 0
        self.bs = batch_size
    def get_next(self):
        if self.idx >= len(self.X): return None
        batch = self.X[self.idx:self.idx+self.bs]
        self.idx += self.bs
        return {'input': batch}

np.random.seed(42)
adl_i = np.where(y_val == 0)[0]
fall_i = np.where(y_val == 1)[0]
calib_idx = np.concatenate([
    np.random.choice(adl_i, min(250, len(adl_i)), replace=False),
    np.random.choice(fall_i, min(250, len(fall_i)), replace=False)
])
np.random.shuffle(calib_idx)

int8_path = "fallnet_int8.onnx"
quantize_static(
    model_input=fp32_path,
    model_output=int8_path,
    calibration_data_reader=CalibReader(X_val[calib_idx], batch_size=1),
    quant_format=QuantFormat.QOperator,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    per_channel=False
)
print(f"✅ INT8 Static: {int8_path} ({os.path.getsize(int8_path)/1024:.1f} KB)")

# ── INT8-DR (Dynamic Range) ──
int8dr_path = "fallnet_int8dr.onnx"
quantize_dynamic(
    model_input=fp32_path,
    model_output=int8dr_path,
    weight_type=QuantType.QInt8,
    op_types_to_quantize=['MatMul', 'Gemm', 'Conv']
)
print(f"✅ INT8-DR: {int8dr_path} ({os.path.getsize(int8dr_path)/1024:.1f} KB)")


#cell 14 — TABLE 3: Quantization Benchmark + Trial-Level + Save
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_onnx(model_path, X_data, y_data, threshold=0.5, name="Model"):
    """Evaluate ONNX model (sample-by-sample — BiGRU h0 is static batch=1)."""
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    all_logits = []
    for i in range(len(X_data)):
        out = sess.run(None, {inp_name: X_data[i:i+1].astype(np.float32)})[0]
        all_logits.append(float(out.flatten()[0]))
    logits = np.array(all_logits, dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= threshold).astype(int)
    return {
        'name': name,
        'size_kb': os.path.getsize(model_path) / 1024,
        'accuracy': accuracy_score(y_data, preds),
        'f1': f1_score(y_data, preds, zero_division=0),
        'sensitivity': recall_score(y_data, preds, zero_division=0),
        'specificity': recall_score(y_data, preds, pos_label=0, zero_division=0),
        'precision': precision_score(y_data, preds, zero_division=0),
        'probs': probs
    }

# Compute weight-only sizes
import onnx

def get_weight_bytes(path):
    m = onnx.load(path)
    return sum(len(init.raw_data) for init in m.graph.initializer if init.raw_data)

# Evaluate all 3 variants
model_variants = [(fp32_path, "ONNX FP32"), (int8_path, "ONNX INT8 (PTQ)"), (int8dr_path, "ONNX INT8-DR")]
results = []
for path, name in model_variants:
    print(f"  Evaluating {name}...")
    r = evaluate_onnx(path, X_test, y_test, 0.5, name)
    r['weight_kb'] = get_weight_bytes(path) / 1024
    results.append(r)

# TABLE 3
print(f"\n{'='*120}")
print(f"  TABLE 3 — Quantization Benchmark [ONNX Runtime] (SisFall Test, threshold = 0.5)")
print(f"{'='*120}")
print(f"{'Variant':<25} | {'File(KB)':>8} | {'Wt(KB)':>7} | {'Accuracy':>9} | {'F1':>7} | {'Sens':>6} | {'Spec':>6} | {'Prec':>6}")
print(f"{'-'*120}")
for r in results:
    print(f"{r['name']:<25} | {r['size_kb']:>8.1f} | {r['weight_kb']:>7.1f} | {r['accuracy']:>8.2%} | "
          f"{r['f1']:>6.4f} | {r['sensitivity']:>5.4f} | {r['specificity']:>5.4f} | {r['precision']:>5.4f}")
print(f"{'='*120}")
print(f"  File(KB) = ONNX file with graph metadata | Wt(KB) = actual weight bytes (on-device RAM)")

# Quantization impact
if len(results) >= 2:
    fp32_f1 = results[0]['f1']
    print(f"\n  Quantization Impact (vs {results[0]['name']}):")
    for r in results[1:]:
        print(f"    {r['name']}: ΔF1 = {r['f1'] - fp32_f1:+.4f}")

# Trial-level for all variants
print(f"\n{'='*120}")
print(f"  TRIAL-LEVEL (Duan protocol: ≥2 consecutive fall windows)")
print(f"{'='*120}")
for r in results:
    evaluate_trial_level(y_test, (r['probs'] >= 0.5).astype(int), ids_test, 2, r['name'])

# ── Save artifacts for Pi 4 ──
np.save("X_test_sisfall.npy", X_test)
np.save("y_test_sisfall.npy", y_test)
print(f"\n📁 Saved test data: X={X_test.shape} ({X_test.nbytes//1024} KB)")

print(f"\n📁 Files for Pi 4 benchmarking:")
for path, name in model_variants:
    wb = get_weight_bytes(path)
    print(f"   {path}: {os.path.getsize(path)/1024:.1f} KB file / {wb/1024:.1f} KB weights — {name}")

print(f"   norm_stats.npz — normalization mean/std for live inference")
print(f"\n   pip install onnxruntime  # on Pi")
print(f"   Copy .onnx files + .npy files + norm_stats.npz to Pi")


#cell 15 — MCU C-Array Export
# ═══════════════════════════════════════════════════════════════════════════════

def export_to_c_array(model_path, array_name):
    with open(model_path, 'rb') as f:
        data = f.read()
    
    c_str = f"const unsigned char {array_name}[] = {{\n"
    for i, byte in enumerate(data):
        c_str += f"0x{byte:02x}, "
        if (i + 1) % 12 == 0:
            c_str += "\n"
    
    c_str += "\n};\n"
    c_str += f"const unsigned int {array_name}_len = {len(data)};\n"
    
    out_path = f"{array_name}.h"
    with open(out_path, 'w') as f:
        f.write(c_str)
    
    import os
    print(f"✅ Exported {model_path} to {out_path} ({os.path.getsize(out_path)/1024:.1f} KB text file)")

export_to_c_array(int8_path, 'fallnet_int8')

#cell 16 — MCU Projection (STM32 Latency)
# ═══════════════════════════════════════════════════════════════════════════════

def project_mcu_latency():
    """Project latency for FallNet on STM32 MCUs assuming CMSIS-NN at 2 cycles/MAC."""
    
    # Pre-calculated MACs for the FallNet architecture (1, 80, 4) input
    # (3x Conv1D blocks + SE blocks + BiGRU + FC)
    total_macs = 400449
    cycles_per_mac = 2
    total_cycles = total_macs * cycles_per_mac
    
    mcus = [
        {"name": "STM32F4", "core": "Cortex-M4", "clock_mhz": 80},
        {"name": "STM32F7", "core": "Cortex-M7", "clock_mhz": 216},
    ]
    
    print(f"\n{'='*70}")
    print(f"  TABLE V — Projected On-Device Latency (CMSIS-NN)")
    print(f"{'='*70}")
    print(f"  Assumptions: {total_macs:,} MACs, {cycles_per_mac} cycles/MAC")
    print(f"{'-'*70}")
    print(f"{'Platform':<10} | {'CPU':<10} | {'Clock':<8} | {'Projected Latency (ms)':>22}")
    print(f"{'-'*70}")
    
    for mcu in mcus:
        clock_hz = mcu["clock_mhz"] * 1_000_000
        latency_s = total_cycles / clock_hz
        latency_ms = latency_s * 1000
        print(f"{mcu['name']:<10} | {mcu['core']:<10} | {mcu['clock_mhz']:>3} MHz | {latency_ms:>22.2f}")
    
    print(f"{'='*70}")
    print("  Both platforms execute well within the 2000 ms real-time clinical window.\n")

project_mcu_latency()
