"""Partner's idea: blend theory models with different run assignments (session-id runs vs behaviour-only runs)."""
import numpy as np
import polars as pl

from data import WORK
from evalh import EVAL_FROM, evaluate, eval_weights, fit_s0, latest_runs, paired, q_from_r, rule_threshold, ba_at
from exp_blend import load, logit, sig
from runs import K
from submit import ENSEMBLE


def main():
    tr, R = load(ENSEMBLE + ["mk_s", "mk_h"])
    s0, _ = fit_s0(pl.read_parquet(WORK / "cut.parquet"), n_boot=50, verbose=False)
    w = eval_weights(tr, s0, latest_runs())
    P = tr.select([f"p_run{k}" for k in range(K)]).to_numpy()
    T, y = tr["T"].to_numpy(), tr["y"].to_numpy()
    Z = {n: logit(v) for n, v in R.items()}
    ens = np.mean([Z[n] for n in ENSEMBLE], 0)
    res = {}

    def ev(name, z, ref="ENS1"):
        r = sig(z)
        res[name] = evaluate(tr, q_from_r(r, P, s0), r, w, name)
        if name != ref:
            print("      vs ENS1: " + " | ".join(f"{k} {m:+.4f}±{se:.4f}" for k in ("wauc", "ba_best", "ba_rule")
                                               for m, se in [paired(res[name], res[ref], k)]), flush=True)

    ev("ENS1", ens)
    ev("markov-run theory soft", Z["mk_s"])
    ev("markov-run theory hard", Z["mk_h"])
    for a in (0.1, 0.2, 0.3):
        ev(f"(1-{a})*ENS1 + {a}*markov(s+h)", (1 - a) * ens + a * (Z["mk_s"] + Z["mk_h"]) / 2)
    # honesty check: choose the weight on half of the cutoffs, score on the other half
    day = (T - EVAL_FROM) // 86400
    cuts = np.unique(T[T >= EVAL_FROM])
    def ba_rule_on(z, half):
        r = sig(z); q = q_from_r(r, P, s0); v = []
        for t in cuts:
            if ((t - EVAL_FROM) // 86400) % 2 != half:
                continue
            m = T == t
            v.append(ba_at(y[m], q[m] >= rule_threshold(q[m], r[m]), w[m]))
        return np.mean(v)
    grid = (0.0, 0.1, 0.2, 0.3, 0.5)
    for fit_half in (0, 1):
        sc = {a: ba_rule_on((1 - a) * ens + a * (Z["mk_s"] + Z["mk_h"]) / 2, fit_half) for a in grid}
        a_best = max(sc, key=sc.get)
        held = ba_rule_on((1 - a_best) * ens + a_best * (Z["mk_s"] + Z["mk_h"]) / 2, 1 - fit_half)
        base = ba_rule_on(ens, 1 - fit_half)
        print(f"honesty: weight chosen on half {fit_half} = {a_best} -> held-out BA rule {held:.4f} vs ENS1 {base:.4f}", flush=True)


if __name__ == "__main__":
    main()
