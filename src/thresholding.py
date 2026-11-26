"""Metric-specific 0/1 thresholds.

Scores are first mapped to calibrated test-conditional probabilities q = P(churn | x, in test):
  1. Platt-calibrate the model's P(churn | x, active) on out-of-fold rows (pseudo-cutoffs >= EVAL_FROM),
  2. apply the test-selection transform r -> r / (r + s0[chunk] (1 - r)).
For each metric the threshold maximises the *expected* metric on the test users (y_i ~ Bernoulli(q_i)); it is then
checked on 20 test-like pseudo test sets (earlier cutoffs, non-churners weighted by s0[chunk]).
"""
import numpy as np
from scipy.optimize import minimize

from cv import EVAL_FROM

METRICS = ["accuracy", "f1", "macro_f1", "balanced_accuracy", "mcc", "kappa"]
GRID = np.round(np.arange(0.02, 0.901, 0.005), 3)


def scores_from_confusion(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    acc = (tp + tn) / n
    f1 = 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0
    f1n = 2 * tn / (2 * tn + fn + fp) if tn > 0 else 0.0
    tpr = tp / (tp + fn) if tp + fn > 0 else 0.0
    tnr = tn / (tn + fp) if tn + fp > 0 else 0.0
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 0.0
    return {"accuracy": acc, "f1": f1, "macro_f1": 0.5 * (f1 + f1n), "balanced_accuracy": 0.5 * (tpr + tnr),
            "mcc": mcc, "kappa": kappa}


def expected_curves(q, grid=GRID):
    """Expected metrics on a test set whose labels are Bernoulli(q)."""
    out = {m: np.zeros(len(grid)) for m in METRICS}
    pos = np.zeros(len(grid), dtype=int)
    for i, t in enumerate(grid):
        p = q >= t
        s = scores_from_confusion(q[p].sum(), (1 - q[p]).sum(), q[~p].sum(), (1 - q[~p]).sum())
        for m in METRICS:
            out[m][i] = s[m]
        pos[i] = p.sum()
    return out, pos


def pseudo_test_curves(T, y, q, w, grid=GRID, from_T=EVAL_FROM):
    """Mean over cutoffs of the weighted metric (weights reproduce the test composition)."""
    cuts = np.unique(T[T >= from_T])
    acc = {m: np.zeros((len(cuts), len(grid))) for m in METRICS}
    for c, t0 in enumerate(cuts):
        m0 = T == t0
        yy, qq, ww = y[m0], q[m0], w[m0]
        for i, t in enumerate(grid):
            p = qq >= t
            s = scores_from_confusion((ww * (yy == 1) * p).sum(), (ww * (yy == 0) * p).sum(),
                                      (ww * (yy == 1) * ~p).sum(), (ww * (yy == 0) * ~p).sum())
            for m in METRICS:
                acc[m][c, i] = s[m]
    return {m: v.mean(axis=0) for m, v in acc.items()}


def platt(r_oof, y_oof):
    """Fit logit(p) = a + b * logit(r) by maximum likelihood."""
    z = np.log(np.clip(r_oof, 1e-7, 1 - 1e-7) / (1 - np.clip(r_oof, 1e-7, 1 - 1e-7)))

    def nll(ab):
        p = 1 / (1 + np.exp(-(ab[0] + ab[1] * z)))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -(y_oof * np.log(p) + (1 - y_oof) * np.log(1 - p)).mean()

    a, b = minimize(nll, np.array([0.0, 1.0]), method="Nelder-Mead").x
    return a, b


def apply_platt(r, ab):
    z = np.log(np.clip(r, 1e-7, 1 - 1e-7) / (1 - np.clip(r, 1e-7, 1 - 1e-7)))
    return 1 / (1 + np.exp(-(ab[0] + ab[1] * z)))


def to_test_prob(r, chunk, s0):
    return r / (r + s0[chunk] * (1 - r))
