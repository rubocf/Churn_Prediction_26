"""Ensembles of theory variants (soft/hard runs x prior strength) and other members, with threshold multipliers."""
import sys

import numpy as np
import polars as pl

from data import WORK
from evalh import EVAL_FROM, evaluate, eval_weights, fit_s0, latest_runs, paired, q_from_r, rule_threshold, ba_at
from exp_blend import load, logit, sig
from runs import K


def main():
    others = ["gbm_all", "gbm_raw", "gbm_w", "gbm_w_init", "xgb_all", "mlp"]
    th = [f"th_k{k}_{t}" for k in (1, 2, 4, 8) for t in ("s", "h")]
    tr, R = load(others + th)
    s0, _ = fit_s0(pl.read_parquet(WORK / "cut.parquet"), n_boot=50, verbose=False)
    w = eval_weights(tr, s0, latest_runs())
    P = tr.select([f"p_run{k}" for k in range(K)]).to_numpy()
    res = {}

    def ev(name, r, quiet=False):
        res[name] = evaluate(tr, q_from_r(r, P, s0), r, w, name, quiet=quiet)
        if name != "theory_soft" and not quiet:
            m1, s1 = paired(res[name], res["theory_soft"], "wauc"); m2, s2 = paired(res[name], res["theory_soft"], "ba_rule")
            m3, s3 = paired(res[name], res["theory_soft"], "ba_best")
            print(f"      vs theory_soft: wAUC {m1:+.4f}±{s1:.4f} | BA best {m3:+.4f}±{s3:.4f} | BA rule {m2:+.4f}±{s2:.4f}", flush=True)

    ev("theory_soft", R["theory_soft"])
    for n in others + th:
        ev(n, R[n])
    avg = lambda names, wts=None: sig(np.average(np.stack([logit(R[n]) for n in names], 1), axis=1, weights=wts))
    ens = {
        "ENS theory k1 soft+hard": ["th_k1_s", "th_k1_h"],
        "ENS theory k1,k2 soft+hard": ["th_k1_s", "th_k1_h", "th_k2_s", "th_k2_h"],
        "ENS theory k1,k2,k4 soft+hard": ["th_k1_s", "th_k1_h", "th_k2_s", "th_k2_h", "th_k4_s", "th_k4_h"],
        "ENS theory all 8": th,
        "ENS theory k1,k2,k4 + gbm_w_init": ["th_k1_s", "th_k1_h", "th_k2_s", "th_k2_h", "th_k4_s", "th_k4_h", "gbm_w_init"],
        "ENS theory k1,k2,k4 + mlp": ["th_k1_s", "th_k1_h", "th_k2_s", "th_k2_h", "th_k4_s", "th_k4_h", "mlp"],
        "ENS theory k1,k2,k4 + gbm_all + xgb": ["th_k1_s", "th_k1_h", "th_k2_s", "th_k2_h", "th_k4_s", "th_k4_h", "gbm_all", "xgb_all"],
    }
    for name, members in ens.items():
        ev(name, avg(members))
    # threshold multipliers for the main ensemble and the base
    T, y = tr["T"].to_numpy(), tr["y"].to_numpy()
    for name, r in (("theory_soft", R["theory_soft"]), ("ENS theory k1,k2,k4 soft+hard", avg(ens["ENS theory k1,k2,k4 soft+hard"]))):
        q = q_from_r(r, P, s0)
        line = []
        for c in (0.9, 0.95, 1.0, 1.05):
            v = []
            for t in np.unique(T[T >= EVAL_FROM]):
                m = T == t
                v.append(ba_at(y[m], q[m] >= rule_threshold(q[m], r[m]) * c, w[m]))
            line.append(f"x{c}: {np.mean(v):.4f}")
        print(f"threshold sweep {name}: " + "  ".join(line), flush=True)


if __name__ == "__main__":
    main()
