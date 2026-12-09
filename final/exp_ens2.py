"""Second round of theory ensembles: tempered likelihoods (bursty sessions) and recent-window session rates."""
import numpy as np
import polars as pl

from data import WORK
from evalh import evaluate, eval_weights, fit_s0, latest_runs, paired, q_from_r
from exp_blend import load, logit, sig
from runs import K

BASE = [f"th_k{k}_{t}" for k in (1, 2, 4) for t in ("s", "h")]
DISP = [f"th_d{d}_{t}" for d in ("15", "2", "3") for t in ("s", "h")]
WIN = ["th_w28_h", "th_w14_h"]


def main():
    tr, R = load(BASE + DISP + WIN)
    s0, _ = fit_s0(pl.read_parquet(WORK / "cut.parquet"), n_boot=50, verbose=False)
    w = eval_weights(tr, s0, latest_runs())
    P = tr.select([f"p_run{k}" for k in range(K)]).to_numpy()
    res = {}

    def ev(name, r):
        res[name] = evaluate(tr, q_from_r(r, P, s0), r, w, name)
        if name != "theory_soft":
            out = []
            for key in ("wauc", "ba_best", "ba_rule"):
                m, se = paired(res[name], res["theory_soft"], key)
                out.append(f"{key} {m:+.4f}±{se:.4f}")
            print("      vs theory_soft: " + " | ".join(out), flush=True)

    avg = lambda names: sig(np.mean(np.stack([logit(R[n]) for n in names], 1), axis=1))
    ev("theory_soft", R["theory_soft"])
    for n in DISP + WIN:
        ev(n, R[n])
    ev("ENS1 base (k1,k2,k4 x s,h)", avg(BASE))
    ev("ENS2 base + disp", avg(BASE + DISP))
    ev("ENS3 base + windows", avg(BASE + WIN))
    ev("ENS4 base + disp + windows", avg(BASE + DISP + WIN))
    ev("ENS5 disp only (1.5,2,3 x s,h)", avg(DISP))


if __name__ == "__main__":
    main()
