import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "real"))
from calib import *

def test_auroc_known_values():
    assert auroc([3, 4], [1, 2]) == 1.0 and auroc([1, 2], [3, 4]) == 0.0
    assert auroc([1, 1], [1, 1]) == 0.5               # ties count half
    assert abs(auroc([1, 3], [2]) - 0.5) < 1e-9

def test_softmax_rows_sum_to_one_and_temperature_flattens():
    L = np.array([[2.0, 0.0, -1.0]]); p1, p3 = softmax(L, 1), softmax(L, 3)
    assert abs(p1.sum() - 1) < 1e-9 and p3.max() < p1.max()

def test_ece_perfectly_calibrated_and_overconfident():
    labels = np.array([0] * 10); good = np.tile([1.0, 0.0], (10, 1)); assert ece(good, labels) < 1e-9
    wrong = np.tile([1.0, 0.0], (10, 1)); assert abs(ece(wrong, np.array([1] * 10)) - 1.0) < 1e-9

def test_temperature_fit_reduces_nll_on_overconfident_logits():
    rng = np.random.default_rng(0); y = rng.integers(0, 5, 2000); L = rng.normal(size=(2000, 5)) * 0.5
    L[np.arange(2000), y] += 2.0; flip = rng.random(2000) < 0.25; L[flip] = rng.normal(size=(flip.sum(), 5)) * 0.5; L *= 6   # overconfident
    T = fit_temperature(L, y); assert T > 1.5 and nll(L, y, T) < nll(L, y, 1.0)

def test_threshold_and_selective_report():
    conf_v = np.linspace(0.5, 1.0, 1000); thr = threshold_for_acceptance(conf_v, 0.95)
    assert abs((conf_v >= thr).mean() - 0.95) < 0.01
    ci = np.array([0.99, 0.9, 0.6]); correct = np.array([1.0, 1.0, 0.0]); r = selective_report(ci, correct, np.array([0.5, 0.95]), 0.8)
    assert r["in_scope_accept_rate"] == 0.6667 and r["acc_on_accepted"] == 1.0 and r["oos_reject_rate"] == 0.5

def test_accuracy_at_coverage_is_monotone_for_informative_confidence():
    conf = np.linspace(1, 0, 100); correct = (conf > 0.3).astype(float); a = accuracy_at_coverage(conf, correct)
    assert a["0.7"] >= a["0.9"] >= a["1.0"] and a["0.7"] == 1.0
