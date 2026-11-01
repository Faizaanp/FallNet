"""Data loading for SisFall (target), UniMiB SHAR (source) and KFall (control).

All loaders return a ``Windows`` container with per-window metadata (trial id,
subject, activity code) so that every downstream table can be generated from
saved per-window predictions: trial-level metrics, per-ADL error analysis,
age-group splits, false alarms per hour, and subject-level bootstrap.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import decimate, resample

from . import config as C


# ---------------------------------------------------------------------------
@dataclass
class Windows:
    X: np.ndarray                      # (N, L, 4) float32  [x, y, z, |a|]
    y: np.ndarray                      # (N,) int
    trial: np.ndarray                  # (N,) str  trial / file id
    subject: np.ndarray                # (N,) str
    activity: np.ndarray               # (N,) str  e.g. 'D05' / 'F02'
    widx: np.ndarray                   # (N,) int  window index inside the trial
    trial_seconds: dict = field(default_factory=dict)   # trial id -> duration (s)

    def __len__(self):
        return len(self.y)

    def subset(self, mask: np.ndarray) -> "Windows":
        mask = np.asarray(mask)
        trials = set(self.trial[mask].tolist())
        return Windows(self.X[mask], self.y[mask], self.trial[mask], self.subject[mask],
                       self.activity[mask], self.widx[mask],
                       {t: s for t, s in self.trial_seconds.items() if t in trials})

    def select_subjects(self, subjects) -> "Windows":
        return self.subset(np.isin(self.subject, list(subjects)))

    def fraction_of_subjects(self, frac: float, seed: int) -> "Windows":
        """Random subset of subjects (stratified young/elderly) for low-data regimes."""
        rng = np.random.RandomState(seed)
        subs = sorted(set(self.subject.tolist()))
        keep = []
        for prefix in sorted({s[:2] for s in subs}):
            grp = [s for s in subs if s.startswith(prefix)]
            n = max(1, int(round(frac * len(grp))))
            keep += list(rng.choice(grp, n, replace=False))
        return self.select_subjects(keep)

    def save(self, path):
        np.savez_compressed(path, X=self.X, y=self.y, trial=self.trial, subject=self.subject,
                            activity=self.activity, widx=self.widx,
                            ts_keys=np.array(list(self.trial_seconds.keys())),
                            ts_vals=np.array(list(self.trial_seconds.values()), dtype=np.float64))

    @staticmethod
    def load(path) -> "Windows":
        d = np.load(path, allow_pickle=False)
        return Windows(d["X"], d["y"], d["trial"], d["subject"], d["activity"], d["widx"],
                       dict(zip(d["ts_keys"].tolist(), d["ts_vals"].tolist())))


# ---------------------------------------------------------------------------
# Signal helpers
def magnitude_channel(acc_g: np.ndarray) -> np.ndarray:
    """4th channel = Euclidean norm sqrt(x^2+y^2+z^2) (same definition for every dataset)."""
    return np.concatenate([acc_g, np.sqrt(np.sum(acc_g ** 2, axis=1, keepdims=True))], axis=1)


def downsample(signal: np.ndarray, q: int) -> np.ndarray:
    axes = [decimate(signal[:, i], q=q, ftype="fir", zero_phase=True) for i in range(signal.shape[1])]
    n = min(len(a) for a in axes)
    return np.column_stack([a[:n] for a in axes])


def sliding_windows(signal, window=C.WINDOW_SIZE, stride=C.STRIDE):
    return [signal[s:s + window] for s in range(0, len(signal) - window + 1, stride)]


def label_fall_windows(windows, anchor_idx=None, peak_radius=C.PEAK_RADIUS):
    """Windows within +-peak_radius of the anchor window are 'fall' (1); others 0.

    anchor_idx=None -> window with the largest |a| peak (protocol of the submitted paper).
    """
    if anchor_idx is None:
        mags = [np.sqrt(np.sum(w ** 2, axis=1)).max() for w in windows]
        anchor_idx = int(np.argmax(mags))
    return np.array([1 if abs(i - anchor_idx) <= peak_radius else 0 for i in range(len(windows))])


# ---------------------------------------------------------------------------
# SisFall
_SF_NAME = re.compile(r"^([DF]\d{2})_(S[AE]\d{2})_R(\d{2})\.txt$")


def sisfall_file_meta(fname: str):
    m = _SF_NAME.match(fname)
    return (m.group(1), m.group(2)) if m else (fname[:3], "UNK")


def load_sisfall(root=None, subjects=None, peak_radius=C.PEAK_RADIUS, cache=None, verbose=True) -> Windows:
    """Load SisFall (ADXL345 channels) -> 20 Hz, 80-sample windows, stride 40.

    ``subjects=None`` loads all 38 subjects (needed for subject-wise k-fold).
    ``cache`` = path of an .npz to read/write.
    """
    if cache and os.path.exists(cache):
        w = Windows.load(cache)
        return w if subjects is None else w.select_subjects(subjects)
    root = root or C.SISFALL_ROOT
    allowed = set(subjects) if subjects is not None else set(C.ALL_SISFALL_SUBJECTS)
    X, y, trial, subj, act, widx = [], [], [], [], [], []
    secs = {}
    for subdir, _, files in sorted(os.walk(root)):
        subject = os.path.basename(subdir)
        if subject not in allowed:
            continue
        for fname in sorted(files):
            if not fname.endswith(".txt") or fname[0] not in "DF":
                continue
            raw = pd.read_csv(os.path.join(subdir, fname), header=None, sep=",", usecols=[0, 1, 2],
                              dtype=float, on_bad_lines="skip").values
            if len(raw) < (C.SISFALL_HZ // C.TARGET_HZ) * C.WINDOW_SIZE:
                continue
            sig = downsample(magnitude_channel(raw * C.ADXL_SCALE), C.SISFALL_HZ // C.TARGET_HZ)
            wins = sliding_windows(sig)
            if not wins:
                continue
            activity, _ = sisfall_file_meta(fname)
            labels = (label_fall_windows(wins, None, peak_radius) if fname[0] == "F"
                      else np.zeros(len(wins), dtype=int))
            for i, (w, l) in enumerate(zip(wins, labels)):
                X.append(w); y.append(int(l)); trial.append(fname); subj.append(subject)
                act.append(activity); widx.append(i)
            secs[fname] = len(raw) / C.SISFALL_HZ
    out = Windows(np.asarray(X, np.float32), np.asarray(y, np.int32), np.asarray(trial),
                  np.asarray(subj), np.asarray(act), np.asarray(widx, np.int32), secs)
    if len(out) == 0:
        raise RuntimeError(
            f"SisFall loader found 0 windows in '{root}'. "
            "Please check that the directory contains subject subdirectories (e.g. SA01..SA23, SE01..SE15) "
            "with raw accelerometer .txt files."
        )
    if verbose:
        print(f"SisFall: {len(out)} windows, {len(secs)} trials, {len(set(subj))} subjects, "
              f"fall windows {int(out.y.sum())} ({out.y.mean():.1%})")
    if cache:
        out.save(cache)
    return out if subjects is None else out.select_subjects(subjects)


def fit_norm(X_train: np.ndarray):
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_norm(X, mean, std):
    return ((X - mean) / (std + 1e-8)).astype(np.float32)


def subject_kfold(k: int = 5, seed: int = 0, subjects=None):
    """Subject-wise k-fold stratified by cohort (SA young / SE elderly).

    Returns list of dicts {train, val, test}. Val = next fold (rotating), test = fold i.
    """
    subjects = list(subjects or C.ALL_SISFALL_SUBJECTS)
    rng = np.random.RandomState(seed)
    folds = [[] for _ in range(k)]
    for prefix in ("SA", "SE"):
        grp = [s for s in subjects if s.startswith(prefix)]
        rng.shuffle(grp)
        for i, s in enumerate(grp):
            folds[i % k].append(s)
    out = []
    for i in range(k):
        te, va = folds[i], folds[(i + 1) % k]
        tr = [s for j, f in enumerate(folds) if j not in (i, (i + 1) % k) for s in f]
        out.append(dict(train=sorted(tr), val=sorted(va), test=sorted(te)))
    return out


# ---------------------------------------------------------------------------
# UniMiB SHAR (source, 17 classes, includes 8 fall classes)
UNIMIB_CLASSES = [
    "StandUpLay", "StandUpSit", "Walking", "Running", "GoUpStairs", "Jumping", "GoDownStairs",
    "LyingDown", "SitDown", "FallFwdHands", "FallFwdKnees", "FallBack", "FallSideward",
    "FallSitChair", "FallProtect", "FallBackChair", "Syncope"]


def load_unimib(csv_path, to_g="auto"):
    """Returns X (N,60,4) at 20 Hz [x,y,z,|a|] in units of g, y in 0..16.

    UniMiB is recorded by a smartphone (trouser pocket) at 50 Hz, 3 s segments, in m/s^2.
    SisFall is in g. ``to_g='auto'`` divides by 9.80665 when the median |a| of the data is
    > 5 (i.e. data are in m/s^2); pass True/False to force.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"UniMiB CSV file does not exist: {csv_path}")
    df = pd.read_csv(csv_path)
    X, y = [], []
    for _, grp in df.groupby("ID"):
        grp = grp.sort_values("t")
        f20 = resample(grp[["ax", "ay", "az"]].values, 60, axis=0)
        X.append(f20)
        y.append(grp["label"].iloc[0])
    X = np.asarray(X, np.float32)
    med = float(np.median(np.sqrt((X ** 2).sum(-1))))
    convert = (med > 5.0) if to_g == "auto" else bool(to_g)
    if convert:
        X = X / 9.80665
    X = np.stack([*(X[..., i] for i in range(3)), np.sqrt((X ** 2).sum(-1))], axis=-1).astype(np.float32)
    y = np.asarray(y, np.int32) - 1
    print(f"UniMiB {os.path.basename(csv_path)}: {X.shape}, median|a|(raw)={med:.2f}, converted_to_g={convert}")
    return X, y


def unimib_diagnostics(X):
    """Print per-channel stats for the alignment table (g units, after conversion)."""
    for i, n in enumerate(["x", "y", "z", "|a|"]):
        v = X[..., i]
        print(f"  {n:>3}: mean={v.mean():+.3f} std={v.std():.3f} min={v.min():+.2f} max={v.max():+.2f}")


# ---------------------------------------------------------------------------
# KFall (control source; waist/lower back, 100 Hz, g). Labels: fall onset & impact frames.
def _find_dir(root, key):
    for d, subs, _ in os.walk(root):
        for s in subs:
            if key in s.lower():
                return os.path.join(d, s)
    return None


def inspect_kfall(root=None):
    """Print the KFall tree summary; raises if the structure is not as expected."""
    root = root or C.KFALL_ROOT
    sd, ld = _find_dir(root, "sensor"), _find_dir(root, "label")
    print("root:", root, "| SensorData dir:", sd, "| LabelData dir:", ld)
    assert sd and ld, "KFall mirror must contain both SensorData and LabelData folders"
    csvs = [os.path.join(d, f) for d, _, fs in os.walk(sd) for f in fs if f.lower().endswith(".csv")]
    xl = [os.path.join(d, f) for d, _, fs in os.walk(ld) for f in fs if f.lower().endswith((".xlsx", ".xls"))]
    print(f"{len(csvs)} sensor csv files, {len(xl)} label workbooks")
    head = pd.read_csv(csvs[0], nrows=3)
    print("csv columns:", list(head.columns))
    lab = pd.read_excel(xl[0])
    print("label columns:", list(lab.columns)); print(lab.head(5))
    return dict(sensor_dir=sd, label_dir=ld, n_csv=len(csvs), n_labels=len(xl))


_KF_NAME = re.compile(r"S[A]?(\d+)T(\d+)R(\d+)", re.I)


def _load_kfall_labels(label_dir):
    """-> {(subject_int, task_int, trial_int): (onset_frame, impact_frame)} for fall trials."""
    labels = {}
    for d, _, fs in os.walk(label_dir):
        for f in fs:
            if not f.lower().endswith((".xlsx", ".xls")):
                continue
            m = re.search(r"S[A]?(\d+)", f, re.I)
            if not m:
                continue
            subj = int(m.group(1))
            df = pd.read_excel(os.path.join(d, f))
            cols = {c: str(c).lower() for c in df.columns}
            c_task = next((c for c, n in cols.items() if "task" in n and "code" in n or n.startswith("task")), None)
            c_trial = next((c for c, n in cols.items() if "trial" in n), None)
            c_on = next((c for c, n in cols.items() if "onset" in n), None)
            c_im = next((c for c, n in cols.items() if "impact" in n), None)
            assert all([c_task, c_trial, c_on, c_im]), f"unexpected label columns in {f}: {list(df.columns)}"
            df[c_task] = df[c_task].ffill()          # merged cells in the workbook
            for _, r in df.iterrows():
                if pd.isna(r[c_on]) or pd.isna(r[c_im]):
                    continue
                tnum = re.search(r"\((\d+)\)", str(r[c_task]))
                task = int(tnum.group(1)) if tnum else int(re.search(r"\d+", str(r[c_task])).group())
                labels[(subj, task, int(r[c_trial]))] = (int(r[c_on]), int(r[c_im]))
    return labels


def load_kfall(root=None, anchor="peak", peak_radius=C.PEAK_RADIUS, cache=None, verbose=True) -> Windows:
    """KFall -> same pipeline as SisFall (|a| 4th channel, 100->20 Hz, 80/40 windows).

    anchor='peak'   : same peak-magnitude labelling as SisFall (apples-to-apples transfer test)
    anchor='impact' : anchor window = window containing the annotated impact frame
    Falls are identified from the LabelData workbooks (rows with onset/impact frames).
    """
    if cache and os.path.exists(cache):
        return Windows.load(cache)
    root = root or C.KFALL_ROOT
    info = inspect_kfall(root) if verbose else dict(sensor_dir=_find_dir(root, "sensor"), label_dir=_find_dir(root, "label"))
    falls = _load_kfall_labels(info["label_dir"])
    q = C.KFALL_HZ // C.TARGET_HZ
    X, y, trial, subj, act, widx, secs = [], [], [], [], [], [], {}
    for d, _, fs in sorted(os.walk(info["sensor_dir"])):
        for f in sorted(fs):
            m = _KF_NAME.search(f)
            if not f.lower().endswith(".csv") or not m:
                continue
            s_i, t_i, r_i = (int(g) for g in m.groups())
            df = pd.read_csv(os.path.join(d, f))
            acc = df[["AccX", "AccY", "AccZ"]].values.astype(float) if "AccX" in df.columns else df.iloc[:, 2:5].values.astype(float)
            if len(acc) < q * C.WINDOW_SIZE:
                continue
            sig = downsample(magnitude_channel(acc), q)
            wins = sliding_windows(sig)
            if not wins:
                continue
            is_fall = (s_i, t_i, r_i) in falls
            if is_fall:
                anchor_idx = None
                if anchor == "impact":
                    impact_row = falls[(s_i, t_i, r_i)][1]
                    fc = df["FrameCounter"].values if "FrameCounter" in df.columns else np.arange(len(df))
                    row = int(np.argmin(np.abs(fc - impact_row)))
                    s20 = row // q
                    anchor_idx = int(np.argmin([abs((i * C.STRIDE + C.WINDOW_SIZE // 2) - s20) for i in range(len(wins))]))
                labels = label_fall_windows(wins, anchor_idx, peak_radius)
            else:
                labels = np.zeros(len(wins), dtype=int)
            tid, sid = f"{'F' if is_fall else 'D'}_{f}", f"KF{s_i:02d}"
            for i, (w, l) in enumerate(zip(wins, labels)):
                X.append(w); y.append(int(l)); trial.append(tid); subj.append(sid)
                act.append(f"{'F' if is_fall else 'D'}{t_i:02d}"); widx.append(i)
            secs[tid] = len(acc) / C.KFALL_HZ
    out = Windows(np.asarray(X, np.float32), np.asarray(y, np.int32), np.asarray(trial), np.asarray(subj),
                  np.asarray(act), np.asarray(widx, np.int32), secs)
    if verbose:
        n_fall_trials = len({t for t in out.trial if t.startswith("F_")})
        print(f"KFall: {len(out)} windows, {len(secs)} trials ({n_fall_trials} fall), {len(set(out.subject))} subjects")
    assert len(out) > 0 and out.y.sum() > 0, "KFall loader found no fall windows; check inspect_kfall() output"
    if cache:
        out.save(cache)
    return out


def kfall_subject_split(windows: Windows, seed=0, frac=(0.6, 0.2, 0.2)):
    subs = sorted(set(windows.subject.tolist()))
    rng = np.random.RandomState(seed)
    rng.shuffle(subs)
    n = len(subs)
    a, b = int(round(frac[0] * n)), int(round((frac[0] + frac[1]) * n))
    return dict(train=sorted(subs[:a]), val=sorted(subs[a:b]), test=sorted(subs[b:]))

