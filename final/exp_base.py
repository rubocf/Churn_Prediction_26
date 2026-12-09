"""Baseline comparison: theory model with recovered runs (hard / soft) vs the original true-chunk theory model."""
import numpy as np
import polars as pl

from data import ROOT, WORK, true_chunk
from evalh import evaluate, eval_weights, fit_s0, latest_runs, paired, q_soft
from runs import K


def load():
    tr = pl.read_parquet(WORK / "train.parquet")
    cut = pl.read_parquet(WORK / "cut.parquet")
    return tr, cut


def main():
    tr, cut = load()
    s0, _ = fit_s0(cut)
    act = tr.filter(pl.col("active_fut") == 1)
    w = eval_weights(act, s0, latest_runs())
    # run accuracy (EVALUATION ONLY)
    MAP = {0: 0, 1: 3, 2: 2, 3: 1}
    j = act.select("uid", "T", "run").join(true_chunk(), on="uid", how="left", maintain_order="left")
    acc = (j["run"].replace_strict(MAP) == j["true_chunk"]).to_numpy()
    print(f"run accuracy on active training rows: {acc.mean():.4f}  (T>=10-22: {acc[act['T'].to_numpy() >= 1540166400].mean():.4f})")

    res = {}
    run = act["run"].to_numpy()
    r = act["th_pcond"].to_numpy()
    q = r / (r + s0[run] * (1 - r))
    res["hard"] = evaluate(act, q, r, w, "theory, hard recovered run")
    P = act.select([f"p_run{k}" for k in range(K)]).to_numpy()
    PC = act.select([f"pc_k{k}" for k in range(K)]).to_numpy()
    PA = act.select([f"pa_k{k}" for k in range(K)]).to_numpy()
    qs = q_soft(P, PC, PA, s0)
    rs = act["ths_pcond"].to_numpy()
    res["soft"] = evaluate(act, qs, rs, w, "theory, soft recovered runs")

    # reference: original true-chunk theory (index) -- evaluation only, same rows
    if not (ROOT / "work" / "train_v5.parquet").exists():
        print("(reference skipped: work/train_v5.parquet not built)")
        return res
    v5 = pl.read_parquet(ROOT / "work" / "train_v5.parquet", columns=["uid", "T", "chunk", "th_pcond"])
    ref = act.select("uid", "T").join(v5, on=["uid", "T"], how="left", maintain_order="left")
    ok = ref["th_pcond"].is_not_null().to_numpy()
    print(f"rows matched with the true-chunk table: {ok.mean():.4f}")
    S0_TRUE = np.array([0.1753, 0.2111, 0.1640, 0.1442])
    rr = ref["th_pcond"].fill_null(0.05).to_numpy()
    qr = rr / (rr + S0_TRUE[ref["chunk"].fill_null(0).to_numpy()] * (1 - rr))
    res["true"] = evaluate(act, qr, rr, w, "REFERENCE theory with true chunk (index)")
    for a, b in (("soft", "hard"), ("soft", "true"), ("hard", "true")):
        for key in ("wauc", "ba_rule"):
            m, se = paired(res[a], res[b], key)
            print(f"   {a} - {b} [{key}]: {m:+.4f} ± {se:.4f}")
    return res


if __name__ == "__main__":
    main()
