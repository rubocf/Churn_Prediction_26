"""Index-free model with CAUSAL Markov-segment EM (no 50-day look-ahead).

exp03 fits the mixture on all 50 days (test cutoff) and uses that fit to initialise the EM at every training cutoff,
so training-cutoff segments start from parameters that saw future events. Here the EM is walked forward in time:
  * first cutoff (2018-10-08): fitted from random starts on events before that cutoff only;
  * every later cutoff: initialised from the previous cutoff's fit, refitted on events before that cutoff;
  * test cutoff: initialised from the last training cutoff, refitted on all pre-cutoff events (legitimate at test time).
Segment labels stay aligned through the warm starts. Everything else is identical to exp03 + exp08.

Outputs (nothing existing is overwritten):
  work_none/train_seg_causal.parquet, work_none/test_seg_causal.parquet
  submissions/noindex_causal/noindex_causal_balacc.csv (+ _prob.csv)

    python exp16_causal_segments.py            # build + validate + submit
    python exp16_causal_segments.py --skip-build
"""
import sys
import time
import numpy as np
import polars as pl
import lightgbm as lgb

from evalkit import ROOT, report, weights
from prep import build_tables
from features import TEST_CUTOFF, add_transitions, features_at, labels_at
from theory import session_table
from dataset import default_cutoffs, encode_cats
from modeling import prepare, feature_list
from cv import lgb_oof, logit, EVAL_FROM
from exp03_build_segment_dataset import soft_theory
import segments3 as sg3

OUT = ROOT / "work_none"
TR_PATH, TE_PATH = OUT / "train_seg_causal.parquet", OUT / "test_seg_causal.parquet"


def build():
    t0 = time.time()
    ev, us = build_tables()
    ev = add_transitions(ev)
    uids = us["uid"].to_numpy()
    C = sg3.Counter(ev, uids)
    true = pl.read_parquet(ROOT / "work" / "users.parquet").sort("uid")["chunk"].to_numpy()   # purity print only
    assert (np.sort(uids) == pl.read_parquet(ROOT / "work" / "users.parquet").sort("uid")["uid"].to_numpy()).all()
    order = np.argsort(uids)
    rows, prev = [], None
    for T in default_cutoffs() + [TEST_CUTOFF]:
        X = C.matrix(T)                                          # events before T only
        pi, th = sg3.fit(X, K=4) if prev is None else sg3.fit(X, init=prev, iters=100)
        prev = (pi, th)
        Pz = sg3.posteriors(X, pi, th)
        z = Pz.argmax(1)[order]; ct = np.zeros((4, 4), int); np.add.at(ct, (z, true), 1)
        seg = pl.DataFrame({"uid": uids, "seg": Pz.argmax(1).astype(np.int8),
                            **{f"seg_p{k}": Pz[:, k] for k in range(4)}, "seg_conf": Pz.max(1)})
        evT = ev.drop("chunk").join(seg.select("uid", pl.col("seg").alias("chunk")), on="uid", how="left",
                                    maintain_order="left")
        S = session_table(evT)
        is_test_cut = T == TEST_CUTOFF
        Tf = T + 1 if is_test_cut else T
        f = features_at(evT, us, Tf, S)
        f = f.join(seg.drop("seg"), on="uid", how="left", maintain_order="left")
        f = f.join(soft_theory(f, S, us, Tf), on="uid", how="left", maintain_order="left")
        if is_test_cut:
            f = f.filter(pl.col("is_test") == 1)
        else:
            lab = labels_at(ev, T)
            f = f.join(lab, on="uid", how="left", maintain_order="left").with_columns(
                pl.col("y").fill_null(0).cast(pl.Int8),
                (pl.col("n_future").fill_null(0) > 0).cast(pl.Int8).alias("active_fut")).filter(pl.col("active_fut") == 1)
        rows.append(f.with_columns(pl.lit(int(is_test_cut)).alias("_te")))
        print(f"T={pl.from_epoch(pl.Series([T]))[0].date()} rows {f.height} pi {np.round(pi, 3)} "
              f"purity(eval only) {ct.max(1).sum() / ct.sum():.3f} ({time.time() - t0:.0f}s)", flush=True)
    both = encode_cats(pl.concat(rows, how="diagonal_relaxed"))
    both.filter(pl.col("_te") == 0).drop("_te").write_parquet(TR_PATH)
    both.filter(pl.col("_te") == 1).drop(["_te", "y", "n_future", "active_fut"], strict=False).write_parquet(TE_PATH)
    print("built", time.time() - t0)


def validate_and_submit():
    true = pl.read_parquet(ROOT / "work" / "users.parquet").select("uid", pl.col("chunk").alias("_true_chunk"))
    tr = prepare(pl.read_parquet(TR_PATH)).join(true, on="uid", how="left", maintain_order="left")
    te = prepare(pl.read_parquet(TE_PATH)).sort("uid")
    report("theory, soft causal segment", tr, tr["ths_pcond"].to_numpy())
    feats = [f for f in feature_list(tr) if f != "_true_chunk"]
    P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_child_samples=500, feature_fraction=0.7,
             bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, n_jobs=-1, seed=0)
    oof, iters = lgb_oof(tr, feats, P, init_col="ths_pcond")
    report("LGBM boosted from theory, causal segments", tr, oof)

    T, y, w = tr["T"].to_numpy(), tr["y"].to_numpy(), weights(tr)
    shares = []
    for t in np.unique(T[T >= EVAL_FROM]):
        m = T == t
        o = np.argsort(-oof[m]); yy, ww = y[m][o], w[m][o]
        tpr = np.cumsum(ww * (yy == 1)) / (ww * (yy == 1)).sum()
        fpr = np.cumsum(ww * (yy == 0)) / (ww * (yy == 0)).sum()
        k = np.argmax(0.5 * (tpr + 1 - fpr)); shares.append(np.cumsum(ww)[k] / ww.sum())
    share = float(np.median(shares))
    print(f"best flagged share: median {share:.3f} (range {min(shares):.3f}-{max(shares):.3f})")

    rounds = max(50, int(np.mean(iters) * 1.1))
    X, Xt = tr.select(feats).to_numpy().astype(np.float32), te.select(feats).to_numpy().astype(np.float32)
    init, init_t = logit(tr["ths_pcond"].to_numpy()), logit(te["ths_pcond"].to_numpy())
    raw = np.zeros(len(te))
    for sd in range(5):
        m = lgb.train({**P, "seed": sd}, lgb.Dataset(X, y, init_score=init), rounds)
        raw += m.predict(Xt, raw_score=True) / 5
    p = 1 / (1 + np.exp(-(raw + init_t)))
    thr = np.quantile(p, 1 - share)
    lab = pl.DataFrame({"id": te["uid"], "target": (p >= thr).astype(np.int64)})
    sub = pl.read_csv(ROOT / "example_submission.csv").select("id").join(lab, on="id", how="left", maintain_order="left")
    sub = sub.with_columns(pl.col("target").fill_null(0))
    out = ROOT / "submissions" / "noindex_causal"
    out.mkdir(parents=True, exist_ok=True)
    sub.write_csv(out / "noindex_causal_balacc.csv")
    pl.DataFrame({"id": te["uid"], "target": p}).write_csv(out / "noindex_causal_prob.csv")
    print(f"rounds {rounds}; flagged {sub['target'].sum()} of {sub.height}; wrote {out}")
    for f in ("noindex/noindex_segments_balacc.csv", "index_combo/index_combo_balacc.csv"):
        o = pl.read_csv(ROOT / "submissions" / f); j = sub.join(o, on="id", suffix="_o")
        print(f"agreement with {f}: {(j['target'] == j['target_o']).mean():.4f}")


if __name__ == "__main__":
    if "--skip-build" not in sys.argv:
        build()
    validate_and_submit()
