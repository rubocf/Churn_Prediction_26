"""Variants of the session-rate prior / likelihood in the theory model, each with its own s0 refit."""
import sys
import time

import numpy as np
import polars as pl

from data import WORK
from evalh import EVAL_FROM, evaluate, eval_weights, fit_s0, latest_runs, paired, q_soft
from runs import K
from theory2 import recompute

COLS = ["uid", "T", "y", "active_fut", "run", "paid_now", "th_N", "th_E", "dsl"] + [f"p_run{k}" for k in range(K)]


def run_variant(tr, cut, w, act_mask, **kw):
    PC, PA = recompute(tr, **kw)
    PCc, PAc = recompute(cut.with_columns(pl.lit(int(cut["T"][0]) if "T" in cut.columns else 0).alias("T")), **kw) \
        if False else recompute(cut, **kw)
    cut2 = cut.with_columns(*[pl.Series(f"pc_k{k}", PCc[:, k]) for k in range(K)],
                            *[pl.Series(f"pa_k{k}", PAc[:, k]) for k in range(K)])
    s0, _ = fit_s0(cut2, n_boot=50, verbose=False)
    P = tr.select([f"p_run{k}" for k in range(K)]).to_numpy()
    q = q_soft(P[act_mask], PC[act_mask], PA[act_mask], s0)
    r = (P[act_mask] * PC[act_mask]).sum(1) / (P[act_mask] * PA[act_mask]).sum(1)
    return q, r, s0


def main(variants):
    t0 = time.time()
    tr = pl.read_parquet(WORK / "train.parquet", columns=COLS)
    cut = pl.read_parquet(WORK / "cut.parquet", columns=[c for c in COLS if c not in ("T", "y", "active_fut")] + ["is_test"])
    cut = cut.with_columns(pl.lit(1542672001).alias("T"))
    act_mask = (tr["active_fut"] == 1).to_numpy()
    act = tr.filter(pl.Series(act_mask))
    s0_base, _ = fit_s0(pl.read_parquet(WORK / "cut.parquet"), n_boot=50, verbose=False)
    w = eval_weights(act, s0_base, latest_runs())
    res = {}
    for name, kw in variants:
        q, r, s0 = run_variant(tr, cut, w, act_mask, **kw)
        res[name] = evaluate(act, q, r, w, f"{name}  s0={np.round(s0, 3)}")
        if name != variants[0][0]:
            for key in ("wauc", "ba_rule"):
                m, se = paired(res[name], res[variants[0][0]], key)
                print(f"      vs {variants[0][0]} [{key}] {m:+.4f} ± {se:.4f}", flush=True)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    V = [("default", {}), ("kappa0.5", dict(kappa=0.5)), ("kappa0.25", dict(kappa=0.25)), ("kappa2", dict(kappa=2.0)),
         ("noise0.5", dict(noise_factor=0.5)), ("disp0.7", dict(disp=0.7)), ("disp0.5", dict(disp=0.5))]
    main(V)
