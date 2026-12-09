"""Per-run weighted Platt recalibration of q, cross-validated over cutoffs (fit on even days, score odd, and back)."""
import numpy as np
import polars as pl
from scipy.optimize import minimize

from data import WORK
from evalh import EVAL_FROM, evaluate, eval_weights, fit_s0, latest_runs, paired, q_soft
from runs import K

COLS = ["uid", "T", "y", "active_fut", "run", "ths_pcond"] + [f"p_run{k}" for k in range(K)] + \
       [f"pc_k{k}" for k in range(K)] + [f"pa_k{k}" for k in range(K)]


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_platt(z, y, w):
    def nll(ab):
        p = np.clip(1 / (1 + np.exp(-(ab[0] + ab[1] * z))), 1e-9, 1 - 1e-9)
        return -(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum()
    return minimize(nll, [0.0, 1.0], method="Nelder-Mead").x


def main():
    tr = pl.read_parquet(WORK / "train.parquet", columns=COLS)
    s0, _ = fit_s0(pl.read_parquet(WORK / "cut.parquet"), n_boot=50, verbose=False)
    act = tr.filter(pl.col("active_fut") == 1)
    w = eval_weights(act, s0, latest_runs())
    P = act.select([f"p_run{k}" for k in range(K)]).to_numpy()
    PC = act.select([f"pc_k{k}" for k in range(K)]).to_numpy()
    PA = act.select([f"pa_k{k}" for k in range(K)]).to_numpy()
    q = q_soft(P, PC, PA, s0)
    r = act["ths_pcond"].to_numpy()
    y, T, run = act["y"].to_numpy(), act["T"].to_numpy(), act["run"].to_numpy()
    z = logit(q)
    base = evaluate(act, q, r, w, "soft theory")
    day = (T - EVAL_FROM) // 86400
    for mode in ("global", "per_run"):
        q2 = q.copy()
        for half in (0, 1):
            fit_m = (T >= EVAL_FROM) & (day % 2 == half)          # fit on one half of the validation cutoffs
            app_m = (T >= EVAL_FROM) & (day % 2 != half)          # apply to the other half
            groups = [np.ones(len(q), bool)] if mode == "global" else [run == k for k in range(K)]
            for g in groups:
                a, b = fit_platt(z[fit_m & g], y[fit_m & g], w[fit_m & g])
                q2[app_m & g] = 1 / (1 + np.exp(-(a + b * z[app_m & g])))
        # recalibrated q changes each row's implied test mass consistently: keep mass = r/q, so r2 = mass * q2
        r2 = r / q * q2
        res = evaluate(act, q2, r2, w, f"recalibrated ({mode}, 2-fold over cutoffs)")
        for key in ("wauc", "ba_rule"):
            m, se = paired(res, base, key)
            print(f"      vs base [{key}] {m:+.4f} ± {se:.4f}")


if __name__ == "__main__":
    main()
