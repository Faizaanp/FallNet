import numpy as np
import pandas as pd

from fallnet import evaluate as E


def test_prf_and_window_metrics():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.4, 0.2, 0.7, 0.8, 0.1])
    m = E.window_metrics(y, p, 0.5)
    assert abs(m["sensitivity"] - 2 / 3) < 1e-9 and abs(m["specificity"] - 2 / 3) < 1e-9
    assert 0 <= m["auroc"] <= 1 and 0 <= m["auprc"] <= 1


def test_trial_aggregation_consecutive_rule():
    # trial A: positives at windows 1,2 (consecutive) ; trial B: isolated positives 0 and 2
    trial = ["A"] * 4 + ["B"] * 4
    subj = ["SA01"] * 8
    act = ["F01"] * 4 + ["D01"] * 4
    widx = [0, 1, 2, 3] * 2
    y = [0, 1, 1, 0] + [0, 0, 0, 0]
    pred = [0, 1, 1, 0] + [1, 0, 1, 0]
    t1 = E.trial_table(trial, subj, act, widx, y, pred, n=1).set_index("trial")
    t2 = E.trial_table(trial, subj, act, widx, y, pred, n=2).set_index("trial")
    assert t1.loc["B", "y_pred"] == 1       # n=1: any positive window flags the trial
    assert t2.loc["B", "y_pred"] == 0       # n=2: isolated positives ignored
    assert t2.loc["A", "y_pred"] == 1
    assert t1.loc["B", "events"] == 2 and t2.loc["A", "events"] == 1


def test_false_alarms_per_hour():
    tt = pd.DataFrame(dict(trial=["a", "b"], subject=["SA01"] * 2, activity=["D01"] * 2,
                           y_true=[0, 0], y_pred=[1, 0], events=[3, 0]))
    assert abs(E.false_alarms_per_hour(tt, {"a": 1800.0, "b": 1800.0}) - 3.0) < 1e-9


def test_tost_detects_equivalence_and_non_equivalence():
    rng = np.random.RandomState(0)
    tight = rng.normal(0.0, 0.003, 12)
    assert E.tost_paired(tight, 0.02)["equivalent"]
    wide = rng.normal(0.03, 0.05, 12)
    assert not E.tost_paired(wide, 0.02)["equivalent"]


def test_wilcoxon_min_p_with_six_seeds():
    r = E.wilcoxon_report(np.arange(6) + 1.0, np.zeros(6))
    assert abs(r["min_attainable_p"] - 0.03125) < 1e-9


def test_threshold_rules():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    assert E.pick_threshold(y, p, "sens95") > 0.0
    assert E.pick_threshold(y, p, 0.5) == 0.5
    t = E.pick_threshold(y, p, "f1")
    assert 0.3 <= t <= 0.6

