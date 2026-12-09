"""Blends of the theory model with other model families, evaluated with the test-like harness.

All members predict r = P(churn | x, active). Blends are in logit space; q = P(churn | x, in test) via the run-averaged
sampling rate. Stacking weights are fitted on one half of the validation cutoffs (day parity) and scored on the
other half, both ways, so every reported number is out-of-sample for the blend weights too.
"""
import itertools
import sys

import numpy as np
import polars as pl
from scipy.optimize import minimize

from data import WORK
from evalh import EVAL_FROM, evaluate, eval_weights, fit_s0, latest_runs, paired, q_from_r
from runs import K

COLS = ["uid", "T", "y", "active_fut", "run", "th_pcond", "ths_pcond"] + [f"p_run{k}" for k in range(K)]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def load(names):
    tr = pl.read_parquet(WORK / "train.parquet", columns=COLS).filter(pl.col("active_fut") == 1)
    assert (np.load(WORK / "oof_rowkey_uid.npy") == tr["uid"].to_numpy()).all()
    assert (np.load(WORK / "oof_rowkey_T.npy") == tr["T"].to_numpy()).all()
    R = {"theory_soft": tr["ths_pcond"].to_numpy(), "theory_hard": tr["th_pcond"].to_numpy()}
    for n in names:
        R[n] = np.load(WORK / f"oof_{n}.npy")
    return tr, R


def stack_fit(Z, y, w):
    """Logistic regression on member logits (intercept + one weight per member), weighted log-loss."""
    def nll(b):
        p = np.clip(sig(b[0] + Z @ b[1:]), 1e-9, 1 - 1e-9)
        return -(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum()
    b0 = np.zeros(Z.shape[1] + 1)
    b0[1:] = 1.0 / Z.shape[1]
    return minimize(nll, b0, method="L-BFGS-B").x


def main(names):
    tr, R = load(names)
    cut = pl.read_parquet(WORK / "cut.parquet")
    s0, _ = fit_s0(cut, n_boot=50, verbose=False)
    w = eval_weights(tr, s0, latest_runs())
    P = tr.select([f"p_run{k}" for k in range(K)]).to_numpy()
    y, T = tr["y"].to_numpy(), tr["T"].to_numpy()
    res = {}

    def ev(name, r):
        res[name] = evaluate(tr, q_from_r(r, P, s0), r, w, name)
        if name != "theory_soft":
            m1, s1 = paired(res[name], res["theory_soft"], "wauc")
            m2, s2 = paired(res[name], res["theory_soft"], "ba_rule")
            print(f"      vs theory_soft: wAUC {m1:+.4f} ± {s1:.4f} | BA rule {m2:+.4f} ± {s2:.4f}", flush=True)

    for n, r in R.items():
        ev(n, r)
    print("--- equal-weight logit blends with the soft theory", flush=True)
    for n in [m for m in R if m != "theory_soft"]:
        for a in (0.5, 0.7):
            ev(f"{a:.1f}*theory_soft + {1 - a:.1f}*{n}", sig(a * logit(R["theory_soft"]) + (1 - a) * logit(R[n])))
    print("--- stacking (weights fitted on the other half of the cutoffs)", flush=True)
    day = (T - EVAL_FROM) // 86400
    evm = T >= EVAL_FROM
    combos = [tuple(R)] + [("theory_soft", n) for n in R if n != "theory_soft"]
    for combo in combos:
        Z = np.stack([logit(R[n]) for n in combo], 1)
        out = R["theory_soft"].copy()
        coefs = []
        for half in (0, 1):
            fm = evm & (day % 2 == half)
            am = evm & (day % 2 != half)
            for wname, wt in (("unweighted", np.ones(len(y))),):
                b = stack_fit(Z[fm], y[fm], wt[fm])
                out[am] = sig(b[0] + Z[am] @ b[1:])
                coefs.append(np.round(b, 3))
        ev(f"stack[{'+'.join(combo)}]", out)
        print(f"      coefficients (two halves): {coefs}", flush=True)
    return res


if __name__ == "__main__":
    main(sys.argv[1:] or ["gbm_all", "gbm_raw", "gbm_w", "xgb_all", "mlp"])
