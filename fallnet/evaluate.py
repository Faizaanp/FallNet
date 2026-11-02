"""Metrics, operating-point selection, trial aggregation and inference utilities.

Everything here works on saved per-window probabilities so that every table in the
paper can be regenerated (``make_tables.py``) from the run artefacts.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (average_precision_score, roc_auc_score, roc_curve,
                             precision_recall_curve)


# ---------------------------------------------------------------- window level
def confusion(y, pred):
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp = int((y & pred).sum()); tn = int((~y & ~pred).sum())
    fp = int((~y & pred).sum()); fn = int((y & ~pred).sum())
    return tp, tn, fp, fn


def prf(tp, tn, fp, fn):
    n = tp + tn + fp + fn
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return dict(accuracy=(tp + tn) / n if n else 0.0, f1=f1, sensitivity=sens,
                specificity=spec, precision=prec)


def window_metrics(y, probs, thr=0.5, with_auc=True):
    y = np.asarray(y).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    m = prf(*confusion(y, probs >= thr))
    if with_auc and 0 < y.sum() < len(y):
        m["auroc"] = float(roc_auc_score(y, probs))
        m["auprc"] = float(average_precision_score(y, probs))
    return m


def pick_threshold(y_val, p_val, rule="f1"):
    """Operating point from validation data only.

    rule: 'f1'     -> threshold maximising validation F1 (grid 0.05..0.95)
          'sens95' -> largest threshold with validation sensitivity >= 0.95
          float    -> fixed threshold
    """
    if isinstance(rule, (int, float)):
        return float(rule)
    y_val = np.asarray(y_val).astype(int)
    grid = np.arange(0.05, 0.951, 0.01)
    if rule == "f1":
        f1s = [prf(*confusion(y_val, p_val >= t))["f1"] for t in grid]
        return float(grid[int(np.argmax(f1s))])
    if rule == "sens95":
        ok = [t for t in grid if prf(*confusion(y_val, p_val >= t))["sensitivity"] >= 0.95]
        return float(max(ok)) if ok else float(grid[0])
    raise ValueError(rule)


def expected_calibration_error(y, probs, bins=10):
    y = np.asarray(y).astype(float); probs = np.asarray(probs, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs >= lo) & (probs < hi if hi < 1 else probs <= hi)
        if m.any():
            ece += m.mean() * abs(y[m].mean() - probs[m].mean())
    return float(ece)


# ---------------------------------------------------------------- trial level
def _run_events(pred, n):
    """Number of maximal runs of consecutive positives with length >= n (alarm events)."""
    ev, run = 0, 0
    for p in pred:
        run = run + 1 if p else 0
        if run == n:
            ev += 1
    return ev


def trial_table(trial_ids, subjects, activities, widx, y, pred, n=2):
    """One row per trial: truth, prediction (>= n consecutive positive windows), alarm events."""
    df = pd.DataFrame(dict(trial=trial_ids, subject=subjects, activity=activities,
                           widx=widx, y=np.asarray(y).astype(int), pred=np.asarray(pred).astype(int)))
    rows = []
    for t, g in df.sort_values(["trial", "widx"]).groupby("trial", sort=False):
        p = g["pred"].values
        if len(p) >= n:
            hit = _run_events(p, n) > 0
            ev = _run_events(p, n)
        else:
            hit = bool(p.any()); ev = int(hit)
        rows.append(dict(trial=t, subject=g["subject"].iloc[0], activity=g["activity"].iloc[0],
                         y_true=int(g["y"].max() == 1), y_pred=int(hit), events=ev))
    return pd.DataFrame(rows)


def trial_metrics(tt: pd.DataFrame):
    return prf(*confusion(tt["y_true"].values, tt["y_pred"].values))


def false_alarms_per_hour(tt: pd.DataFrame, trial_seconds: dict):
    adl = tt[tt["y_true"] == 0]
    hours = sum(trial_seconds[t] for t in adl["trial"]) / 3600.0
    return float(adl["events"].sum() / hours) if hours > 0 else float("nan")


def per_activity_false_positive_rate(tt: pd.DataFrame):
    """Fraction of ADL trials flagged as falls, per activity code (D01..D19)."""
    adl = tt[tt["y_true"] == 0]
    return (adl.groupby("activity")["y_pred"].agg(["mean", "sum", "count"])
            .rename(columns={"mean": "fp_rate", "sum": "fp", "count": "n"}))


def per_cohort_metrics(tt: pd.DataFrame):
    """Trial metrics per cohort. SisFall elderly (SE) participants performed ADLs only (no falls), so
    sensitivity / F1 / precision are undefined for them and reported as NaN with the trial counts."""
    out = {}
    for prefix, name in (("SA", "young"), ("SE", "elderly")):
        sub = tt[tt["subject"].str.startswith(prefix)]
        if len(sub):
            m = trial_metrics(sub)
            n_fall = int((sub["y_true"] == 1).sum())
            if n_fall == 0:
                for k in ("f1", "sensitivity", "precision"):
                    m[k] = float("nan")
            m["n_trials"], m["n_fall_trials"] = int(len(sub)), n_fall
            out[name] = m
    return out


# ---------------------------------------------------------------- inference stats
def paired_subject_bootstrap(tt_a: pd.DataFrame, tt_b: pd.DataFrame, metric="f1",
                             n_boot=2000, seed=0):
    """Paired bootstrap over subjects of metric(a) - metric(b). tt_a/tt_b share trial ids."""
    a = tt_a.set_index("trial")
    b = tt_b.set_index("trial").loc[a.index]
    subs = np.array(sorted(set(a["subject"])))
    by_sub = {s: (a[a["subject"] == s], b[b["subject"] == s]) for s in subs}
    rng = np.random.RandomState(seed)

    def metric_of(frames):
        df = pd.concat(frames)
        return prf(*confusion(df["y_true"].values, df["y_pred"].values))[metric]

    point = metric_of([a]) - metric_of([b])
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(subs, len(subs), replace=True)
        diffs.append(metric_of([by_sub[s][0] for s in pick]) - metric_of([by_sub[s][1] for s in pick]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(diff=float(point), ci_lo=float(lo), ci_hi=float(hi))


def subject_bootstrap_ci(tt: pd.DataFrame, metric="f1", n_boot=2000, seed=0):
    subs = np.array(sorted(set(tt["subject"])))
    by_sub = {s: tt[tt["subject"] == s] for s in subs}
    rng = np.random.RandomState(seed)
    vals = [prf(*confusion(*(pd.concat([by_sub[s] for s in rng.choice(subs, len(subs))])
                             [["y_true", "y_pred"]].values.T)))[metric] for _ in range(n_boot)]
    return tuple(float(v) for v in np.percentile(vals, [2.5, 97.5]))


def tost_paired(diffs, margin, alpha=0.05):
    """Paired TOST on mean difference: equivalent if the (1-2*alpha) CI lies in (-margin, margin).

    Returns dict(mean, se, p_tost, ci_lo, ci_hi, equivalent). Uses a t-distribution (df=n-1).
    """
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    df = n - 1
    p_lower = 1 - stats.t.cdf((mean + margin) / se, df)      # H0: diff <= -margin
    p_upper = stats.t.cdf((mean - margin) / se, df)          # H0: diff >= +margin
    tcrit = stats.t.ppf(1 - alpha, df)
    lo, hi = mean - tcrit * se, mean + tcrit * se
    return dict(mean=float(mean), se=float(se), p_tost=float(max(p_lower, p_upper)),
                ci_lo=float(lo), ci_hi=float(hi), equivalent=bool(lo > -margin and hi < margin), n=n)


def wilcoxon_report(a, b):
    """Exact two-sided Wilcoxon. States zeros/ties handling (zero_method='wilcox', exact if possible)."""
    d = np.asarray(a) - np.asarray(b)
    n_zero = int((d == 0).sum())
    try:
        res = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto")
        p = float(res.pvalue)
    except ValueError:
        p = float("nan")
    n_eff = len(d) - n_zero
    min_p = 2.0 / (2 ** n_eff) if n_eff else float("nan")
    return dict(p=p, n=len(d), zeros=n_zero, min_attainable_p=min_p)


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


# ---------------------------------------------------------------- curves (for figures)
def roc_pr_curves(y, probs):
    fpr, tpr, _ = roc_curve(y, probs)
    prec, rec, _ = precision_recall_curve(y, probs)
    return dict(fpr=fpr, tpr=tpr, precision=prec, recall=rec)


# ---------------------------------------------------------------- classical baselines
def threshold_detector_probs(X_train_raw: np.ndarray, y_train: np.ndarray,
                             X_eval_raw: np.ndarray) -> np.ndarray:
    """Single-feature peak-acceleration-magnitude detector (calibrated to [0,1] via 1D logistic).

    Since logistic regression on a single feature is strictly monotonic in peak |a|, its ROC/PR
    curve is identical to raw peak-|a| thresholding while providing well-scaled probabilities.
    """
    from sklearn.linear_model import LogisticRegression
    peak_tr = X_train_raw[:, :, 3].max(axis=1, keepdims=True)
    peak_ev = X_eval_raw[:, :, 3].max(axis=1, keepdims=True)
    clf = LogisticRegression(class_weight="balanced")
    clf.fit(peak_tr, y_train.astype(int))
    return clf.predict_proba(peak_ev)[:, 1].astype(np.float64)


def engineer_time_features(X: np.ndarray) -> np.ndarray:
    """Extract 9 time-domain features x 4 channels = 36 features per window."""
    feats = []
    for c in range(X.shape[2]):
        xc = X[:, :, c].astype(np.float64)
        mean = xc.mean(axis=1)
        std = xc.std(axis=1) + 1e-8
        mn = xc.min(axis=1)
        mx = xc.max(axis=1)
        ptp = mx - mn
        rms = np.sqrt((xc ** 2).mean(axis=1))
        z = (xc - mean[:, None]) / std[:, None]
        skew = (z ** 3).mean(axis=1)
        kurt = (z ** 4).mean(axis=1)
        madiff = np.abs(np.diff(xc, axis=1)).mean(axis=1)
        feats.extend([mean, std, mn, mx, ptp, rms, skew, kurt, madiff])
    return np.column_stack(feats).astype(np.float32)


def classical_rf_probs(X_train: np.ndarray, y_train: np.ndarray,
                       X_val: np.ndarray, X_test: np.ndarray, seed: int = 0):
    """Random Forest baseline on 36 engineered time-domain features."""
    from sklearn.ensemble import RandomForestClassifier
    ftr = engineer_time_features(X_train)
    fva = engineer_time_features(X_val)
    fte = engineer_time_features(X_test)
    rf = RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced",
                                random_state=seed, n_jobs=-1)
    rf.fit(ftr, y_train.astype(int))
    return rf.predict_proba(fva)[:, 1], rf.predict_proba(fte)[:, 1]


# ---------------------------------------------------------------- robustness perturbations
def _rodrigues_batch(n: int, angle_rad: float, rng: np.random.RandomState) -> np.ndarray:
    """Sample n random 3x3 rotation matrices each with exact rotation angle ``angle_rad``."""
    u = rng.randn(n, 3)
    u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-12)
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    O = np.zeros(n)
    K = np.stack([
        np.stack([O, -uz, uy], axis=-1),
        np.stack([uz, O, -ux], axis=-1),
        np.stack([-uy, ux, O], axis=-1),
    ], axis=-2)
    I = np.broadcast_to(np.eye(3), (n, 3, 3))
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return (I + s * K + (1.0 - c) * (K @ K)).astype(np.float32)


def perturb_windows(X_raw: np.ndarray, mean: np.ndarray, std: np.ndarray,
                    noise_sigma_g: float = 0.0, rot_deg: float = 0.0, seed: int = 0) -> np.ndarray:
    """Apply sensor-placement 3D rotation (deg) and/or additive Gaussian noise (g) to raw windows,
    recompute the 4th magnitude channel, and z-score normalize with training (mean, std)."""
    rng = np.random.RandomState(seed)
    xyz = X_raw[:, :, :3].astype(np.float32).copy()
    if rot_deg > 0.0:
        R = _rodrigues_batch(len(xyz), np.deg2rad(rot_deg), rng)
        xyz = np.einsum("nlt,ntk->nlk", xyz, R)
    if noise_sigma_g > 0.0:
        xyz = xyz + rng.normal(0.0, noise_sigma_g, size=xyz.shape).astype(np.float32)
    mag = np.sqrt(np.sum(xyz ** 2, axis=2, keepdims=True))
    out = np.concatenate([xyz, mag], axis=2)
    return ((out - mean) / (std + 1e-8)).astype(np.float32)

