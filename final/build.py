"""Point-in-time training/test tables with runs recovered from the data (no index).

For every pseudo-cutoff T (2018-10-08 .. 11-10, daily) and the real cutoff:
  1. runs: session-id curves + Markov-chain behaviour mixture + pending-session evidence, all from events before T
     only (runs.py);
  2. features: the original feature set (src/features.py) with chunk := recovered run, so every per-run statistic
     (cancel hazards, switch rates, session-rate priors) is estimated from events before T for the recovered runs;
  3. soft theory: the theory model evaluated under each run, kept per run (pc_k, pa_k) and averaged with the run
     posteriors;
  4. labels for pseudo-cutoffs: churn in [T, T+10d) and activity in the window.
Outputs (work_final/): train.parquet (all users subscribed at T, every T) and cut.parquet (all users subscribed
at the real cutoff, with is_test; needed to estimate how the test set was sampled).
"""
import sys
import time

import numpy as np
import polars as pl

from data import ROOT, WORK, base_tables

sys.path.insert(0, str(ROOT / "experiments"))
import segments3 as sg3  # noqa: E402
import theory as th  # noqa: E402
from dataset import default_cutoffs, encode_cats  # noqa: E402
from features import DATA_START, TEST_CUTOFF, add_transitions, features_at, labels_at  # noqa: E402
from data import anon_events  # noqa: E402
from runs import K, apply_pending, combine, pending_likelihood, pending_stats, recover_runs  # noqa: E402


def soft_theory(f: pl.DataFrame, S: pl.DataFrame, us: pl.DataFrame, T: int, P: np.ndarray, hard: np.ndarray):
    """Theory model under each run k for every user in f (same order as P / hard)."""
    cp = th.chain_params_from_sessions(S, T)
    H = th.effective_horizon(T, DATA_START)
    d = f.select(["uid", "paid_now", "dsl", "th_N", "th_E"])
    N, E = d["th_N"].to_numpy().astype(float), d["th_E"].to_numpy().astype(float)
    L0 = d["paid_now"].to_numpy().astype(int)
    pon = th.p_ongoing(d["dsl"].to_numpy() * 1440.0)
    cols = {}
    pcs, pas = [], []
    for k in range(K):
        m = hard == k
        prior = th.gamma_prior(N[m], E[m]) if m.sum() > 50 else th.gamma_prior(N, E)
        pc, pa = th.predict_gamma(N, E, L0, np.full(len(N), k), {k: cp[k]}, {k: prior}, horizon=H, p_on=pon)
        cols[f"pc_k{k}"], cols[f"pa_k{k}"] = pc, pa
        pcs.append(pc); pas.append(pa)
    pcs, pas = np.stack(pcs, 1), np.stack(pas, 1)
    ps, pas_ = (P * pcs).sum(1), (P * pas).sum(1)
    cols.update(ths_p=ps, ths_pa=pas_, ths_pcond=ps / np.clip(pas_, 1e-9, None))
    return pl.DataFrame({"uid": d["uid"], **cols})


def build(verbose=True):
    t0 = time.time()
    ev, us = base_tables()
    anon = anon_events()
    ev = add_transitions(ev)
    uids_all = us["uid"].sort().to_numpy()
    C = sg3.Counter(ev, uids_all)
    cutoffs = default_cutoffs() + [TEST_CUTOFF + 1]
    init, rows, runs_log = None, [], []
    for T in cutoffs:
        is_test_cut = T == TEST_CUTOFF + 1
        # ---- runs from events before T
        sid, curves = recover_runs(ev, T)
        X = C.matrix(T)
        pi, lth = sg3.fit(X, K=K, init=init, iters=300 if init is None else 150)
        init = (pi, lth)                                   # warm start for the next (later) cutoff
        mk = sg3.posteriors(X, pi, lth)
        has_ev = X.sum(1) > 0
        runs = combine(sid, mk[has_ev], uids_all[has_ev])
        # pending-session evidence for users with a single session (calibrated on alive users with certain runs)
        cancelled = ev.filter((pl.col("t") < T) & (pl.col("page") == "Cancellation Confirmation"))["uid"].unique()
        alive = np.setdiff1d(runs["uid"].to_numpy(), cancelled.to_numpy())
        runs = apply_pending(runs, pending_likelihood(pending_stats(ev, anon, T, sid, curves), sid, alive, T))
        runs_log.append(runs.with_columns(pl.lit(T).alias("T")))
        # ---- features with chunk := recovered run
        evT = ev.drop("chunk").join(runs.select("uid", pl.col("run").alias("chunk")), on="uid", how="left",
                                    maintain_order="left").with_columns(pl.col("chunk").fill_null(0).cast(pl.Int8))
        S = th.session_table(evT)
        f = features_at(evT, us, T, S)
        f = f.join(runs, on="uid", how="left", maintain_order="left")
        P = f.select([f"p_run{k}" for k in range(K)]).to_numpy()
        hard = f["run"].to_numpy().astype(int)
        f = f.join(soft_theory(f, S, us, T, P, hard), on="uid", how="left", maintain_order="left")
        if not is_test_cut:
            lab = labels_at(ev, T)
            f = f.join(lab, on="uid", how="left", maintain_order="left").with_columns(
                pl.col("y").fill_null(0).cast(pl.Int8),
                (pl.col("n_future").fill_null(0) > 0).cast(pl.Int8).alias("active_fut"))
        f = f.with_columns(pl.lit(int(is_test_cut)).alias("_cut"))
        rows.append(f)
        if verbose:
            print(f"T={pl.from_epoch(pl.Series([T]))[0]}  rows {f.height}  ({time.time() - t0:.0f}s)", flush=True)
    both = encode_cats(pl.concat(rows, how="diagonal_relaxed"))
    both.filter(pl.col("_cut") == 0).drop("_cut").write_parquet(WORK / "train.parquet")
    both.filter(pl.col("_cut") == 1).drop(["_cut", "y", "n_future", "active_fut"], strict=False).write_parquet(
        WORK / "cut.parquet")
    pl.concat(runs_log).write_parquet(WORK / "runs_by_cutoff.parquet")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    build()
