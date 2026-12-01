"""Rebuild the original feature pipeline with chunk := behavioural segment (point in time).

For each cutoff T the segment of every user is the argmax posterior of the page-count mixture using only events before
T. Mixture parameters are re-fitted at every T by EM (initialised from the reference fit, which keeps labels aligned).
Output: work_none/train_seg.parquet, work_none/test_seg.parquet (+ segment posterior features seg_p0..3, seg_conf).
"""
import time
import numpy as np
import polars as pl
from scipy.special import logsumexp

from evalkit import ROOT
from prep import build_tables
from features import TEST_CUTOFF, DAY, add_transitions, features_at, labels_at
from theory import session_table
from dataset import default_cutoffs, encode_cats
import segments3 as sg3

OUT = ROOT / "work_none"


def refit(X, pi, theta, iters=100, min_events=200):
    Xf = X[X.sum(1) >= min_events]
    for _ in range(iters):
        L = Xf @ np.log(theta).T + np.log(pi)
        R = np.exp(L - logsumexp(L, axis=1, keepdims=True))
        pi = R.mean(0) + 1e-12
        theta = R.T @ Xf + 0.5
        for b in range(2):
            sl = slice(b * NP, (b + 1) * NP)
            theta[:, sl] /= theta[:, sl].sum(1, keepdims=True)
    return pi, theta


def soft_theory(f, S, us, T):
    """Theory prediction averaged over segments with posterior weights: sum_k P(k|x) P(churn|x, k)."""
    import theory as th
    from features import DATA_START
    cp = th.chain_params_from_sessions(S, T)
    H = th.effective_horizon(T, DATA_START)
    d = f.select(["uid", "chunk", "paid_now", "dsl", "th_N", "th_E"] + [f"seg_p{k}" for k in range(4)])
    N, E, ch = d["th_N"].to_numpy().astype(float), d["th_E"].to_numpy().astype(float), d["chunk"].to_numpy().astype(int)
    L0, pon = d["paid_now"].to_numpy().astype(int), th.p_ongoing(d["dsl"].to_numpy() * 1440.0)
    pri = {c: th.gamma_prior(N[ch == c], E[ch == c]) for c in np.unique(ch)}
    pc_k, pa_k = [], []
    for k in range(4):
        kk = np.full(len(N), k)
        pr = {k: pri.get(k, pri[0])}
        pc, pa = th.predict_gamma(N, E, L0, kk, {k: cp[k]}, pr, horizon=H, p_on=pon)
        pc_k.append(pc); pa_k.append(pa)
    W = d.select([f"seg_p{k}" for k in range(4)]).to_numpy()
    # add the session-rate evidence: negative-binomial marginal of N sessions in E days under each segment's prior
    from scipy.special import gammaln
    logL = np.zeros_like(W)
    for k in range(4):
        a, b = pri.get(k, pri[0])
        logL[:, k] = gammaln(a + N) - gammaln(a) + a * np.log(b / (b + E)) + N * np.log(E / (b + E))
    lw = np.log(np.clip(W, 1e-300, None)) + logL
    W2 = np.exp(lw - lw.max(1, keepdims=True)); W2 /= W2.sum(1, keepdims=True)
    pcW, paW = None, None
    pc_k, pa_k = np.stack(pc_k, 1), np.stack(pa_k, 1)
    pc, pa = (W * pc_k).sum(1), (W * pa_k).sum(1)
    pc2, pa2 = (W2 * pc_k).sum(1), (W2 * pa_k).sum(1)
    cols = {"uid": d["uid"], "ths_p": pc, "ths_pa": pa, "ths_pcond": pc / np.clip(pa, 1e-9, None),
            "ths2_pcond": pc2 / np.clip(pa2, 1e-9, None), **{f"seg2_p{k}": W2[:, k] for k in range(4)}}
    for k in range(4):
        cols[f"ths_pcond_k{k}"] = pc_k[:, k] / np.clip(pa_k[:, k], 1e-9, None)
    return pl.DataFrame(cols)


def main():
    t0 = time.time()
    ev, us = build_tables()
    ev = add_transitions(ev)
    uids = us["uid"].to_numpy()
    C = sg3.Counter(ev, uids)
    Xref = C.matrix(TEST_CUTOFF)
    pi0, th0 = sg3.fit(Xref, K=4)
    true = pl.read_parquet(ROOT / "work" / "users.parquet").sort("uid")["chunk"].to_numpy()
    z = sg3.posteriors(Xref, pi0, th0).argmax(1); ct = np.zeros((4, 4), int); np.add.at(ct, (z, true), 1)
    print("segment purity at test cutoff (all users, eval only):", round(ct.max(1).sum() / ct.sum(), 4), flush=True)
    rows = []
    for T in default_cutoffs() + [TEST_CUTOFF]:
        X = C.matrix(T)
        pi, th = sg3.fit(X, init=(pi0, th0), iters=100)
        Pz = sg3.posteriors(X, pi, th)
        seg = pl.DataFrame({"uid": uids, "seg": Pz.argmax(1).astype(np.int8),
                            **{f"seg_p{k}": Pz[:, k] for k in range(4)}, "seg_conf": Pz.max(1)})
        evT = ev.drop("chunk").join(seg.select("uid", pl.col("seg").alias("chunk")), on="uid", how="left",
                                    maintain_order="left")
        S = session_table(evT)
        is_test_cut = T == TEST_CUTOFF
        f = features_at(evT, us, T + 1 if is_test_cut else T, S)
        f = f.join(seg.drop("seg"), on="uid", how="left", maintain_order="left")
        f = f.join(soft_theory(f, S, us, T + 1 if is_test_cut else T), on="uid", how="left", maintain_order="left")
        if is_test_cut:
            f = f.filter(pl.col("is_test") == 1)
        else:
            lab = labels_at(ev, T)
            f = f.join(lab, on="uid", how="left", maintain_order="left").with_columns(
                pl.col("y").fill_null(0).cast(pl.Int8),
                (pl.col("n_future").fill_null(0) > 0).cast(pl.Int8).alias("active_fut")).filter(pl.col("active_fut") == 1)
        f = f.with_columns(pl.lit(int(is_test_cut)).alias("_te"))
        rows.append(f)
        print(f"T={pl.from_epoch(pl.Series([T]))[0].date()} rows {f.height} ({time.time() - t0:.0f}s)", flush=True)
    both = encode_cats(pl.concat(rows, how="diagonal_relaxed"))
    both.filter(pl.col("_te") == 0).drop("_te").write_parquet(OUT / "train_seg.parquet")
    both.filter(pl.col("_te") == 1).drop(["_te", "y", "n_future", "active_fut"], strict=False).write_parquet(OUT / "test_seg.parquet")
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
