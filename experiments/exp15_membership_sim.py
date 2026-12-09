"""Does learning P(in test | x) on the real cutoff's users improve the ranking? Simulation at pseudo-cutoffs.

At a pseudo-cutoff T, among active users: test = all churners + Bernoulli(s0[chunk]) non-churners (like the real test).
Base model r(x) = P(churn | active) (OOF). Membership model: LightGBM cross-fitted over users at T, init = logit(r + s0(1-r)).
Ranking test members by the learned q(x) vs by r(x); score = best and fixed-share balanced accuracy on the members.
"""
import sys
import numpy as np
import polars as pl
import lightgbm as lgb
from evalkit import ROOT
from cv import EVAL_FROM, S0, logit, fold_ids
from modeling import feature_list
from exp13_index_combo import load_combo


def bal_acc_best(score, y):
    o = np.argsort(-score); yy = y[o]
    tpr = np.cumsum(yy) / yy.sum(); fpr = np.cumsum(1 - yy) / (1 - yy).sum()
    return np.max(0.5 * (tpr + 1 - fpr))


def bal_acc_share(score, y, share):
    thr = np.quantile(score, 1 - share); f = score >= thr
    return 0.5 * ((f & (y == 1)).sum() / (y == 1).sum() + (~f & (y == 0)).sum() / (y == 0).sum())


def membership_q(X, M, init, uids, params, rounds, n_splits=5, seed=0):
    fold = fold_ids(uids, n_splits, seed); q = np.zeros(len(M))
    for k in range(n_splits):
        a, b = fold != k, fold == k
        m = lgb.train(params, lgb.Dataset(X[a], M[a], init_score=init[a]), rounds)
        q[b] = 1 / (1 + np.exp(-(m.predict(X[b], raw_score=True) + init[b])))
    return q


if __name__ == "__main__":
    tr, _ = load_combo()
    oof = np.load(ROOT / "work" / "oof_combo_boost.npy")
    feats = [f for f in feature_list(tr) if f != "_true_chunk"]
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    P = dict(objective="binary", learning_rate=0.02, num_leaves=7, min_child_samples=200, feature_fraction=0.7,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=50.0, verbose=-1, n_jobs=-1, seed=0)
    T = tr["T"].to_numpy(); rng = np.random.default_rng(0)
    res = []
    for t in np.unique(T[T >= EVAL_FROM])[::2]:
        m = T == t; d = tr.filter(pl.Series(m)); y = d["y"].to_numpy(); c = d["chunk"].to_numpy(); r = oof[m]
        X = d.select(feats).to_numpy().astype(np.float32)
        for rep in range(2):
            M = ((y == 1) | (rng.random(len(y)) < S0[c])).astype(int)
            q0 = r + S0[c] * (1 - r)
            q = membership_q(X, M, logit(q0), d["uid"].to_numpy(), P, rounds, seed=rep)
            mem = M == 1
            rb = r / (r + S0[c] * (1 - r))            # base P(churn | in test)
            rr = [bal_acc_best(rb[mem], y[mem]), bal_acc_best(q[mem], y[mem]),
                  bal_acc_share(rb[mem], y[mem], 0.44), bal_acc_share(q[mem], y[mem], 0.44)]
            res.append(rr)
            print(pl.from_epoch(pl.Series([t]))[0].date(), rep, "base best %.4f  memb best %.4f | share.44 base %.4f memb %.4f" % tuple(rr), flush=True)
    r = np.array(res).mean(0)
    print(f"MEAN rounds={rounds}: base best {r[0]:.4f}  membership best {r[1]:.4f} | fixed share: base {r[2]:.4f} membership {r[3]:.4f}")
