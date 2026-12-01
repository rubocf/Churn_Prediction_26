"""Exploit-free model zoo on the clean dataset (see exp09_clean.py for the rules).

Models: LightGBM (baseline / regularised / + 28-day activity sequence), logistic regression, neural net (MLP on
features + 28-day sequence). Out-of-fold by user; every OOF vector is saved so blends can be scored later.
"""
import sys
import time
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from evalkit import ROOT
from exp09_clean import SETS, P, clean_bacc, tr, te
from cv import lgb_oof, fold_ids, EVAL_FROM
from features import DATA_START, DAY, TEST_CUTOFF
from segments import COUNT_PAGES

OUT = ROOT / "work_none"
F = SETS["generic + learned page risk"]
W = 28

# ---------- 28-day activity sequence: per day, log1p counts of key pages (free+paid) and paid share ----------
KEY = ["NextSong", "Thumbs Up", "Thumbs Down", "Roll Advert", "Downgrade", "Settings", "Add to Playlist", "Home"]
dc = pl.read_parquet(OUT / "daily_counts.parquet")
uids = np.unique(np.concatenate([tr["uid"].to_numpy(), te["uid"].to_numpy()]))
upos = {u: i for i, u in enumerate(uids)}
ND = 52
A = np.zeros((len(uids), ND, len(KEY) + 2), dtype=np.float32)       # KEY pages, all events, paid events
d = dc.filter(pl.col("uid").is_in(uids))
ui = np.array([upos[u] for u in d["uid"].to_numpy()])
day, pc, n, paid = d["day"].to_numpy(), d["pc"].to_numpy(), d["len"].to_numpy(), d["paid"].to_numpy()
ok = (day >= 0) & (day < ND)
np.add.at(A, (ui[ok], day[ok], len(KEY)), n[ok])
np.add.at(A, (ui[ok], day[ok], len(KEY) + 1), (n * paid)[ok])
for k, p in enumerate(KEY):
    m = ok & (pc == COUNT_PAGES.index(p))
    np.add.at(A, (ui[m], day[m], k), n[m])
A[..., len(KEY) + 1] = A[..., len(KEY) + 1] / np.maximum(A[..., len(KEY)], 1)
A[..., :len(KEY) + 1] = np.log1p(A[..., :len(KEY) + 1])


def seq(df, T_override=None):
    T = df["T"].to_numpy() if T_override is None else np.full(df.height, T_override)
    dT = (T - DATA_START) // DAY
    idx = dT[:, None] - W + np.arange(W)[None, :]                     # days dT-28 .. dT-1
    u = np.array([upos[x] for x in df["uid"].to_numpy()])
    S = A[u[:, None], np.clip(idx, 0, ND - 1)]
    S[idx < 0] = 0
    return S.reshape(len(df), -1)


S_tr, S_te = seq(tr), seq(te, (TEST_CUTOFF - DATA_START) // DAY * DAY + DATA_START)
seq_names = [f"s{d}_{k}" for d in range(W) for k in range(len(KEY) + 2)]
print("sequence block", S_tr.shape, flush=True)

y, T = tr["y"].to_numpy(), tr["T"].to_numpy()
fold = fold_ids(tr["uid"].to_numpy(), 5, 0)
act = (tr["active_fut"] == 1).to_numpy()


def score(name, oof):
    from evalkit import report
    b, a, th = clean_bacc(tr, oof)
    r = report("", tr.filter(pl.Series(act)), oof[act], quiet=True)
    print(f"{name:34s} clean best {b:.4f} | clean fixed-thr {a:.4f} | [comparison] test-like {r['bacc']:.4f}", flush=True)
    np.save(OUT / f"clean_oof_{name}.npy", oof)


def numeric(X, Xt):
    """sign-log transform, NaN -> 0 with indicators, standardise (fitted on train)."""
    f = lambda Z: np.sign(Z) * np.log1p(np.abs(Z))
    X, Xt = f(X), f(Xt)
    nan_cols = np.where(np.isnan(X).any(0) | np.isnan(Xt).any(0))[0]
    X = np.hstack([np.nan_to_num(X), np.isnan(X[:, nan_cols])]); Xt = np.hstack([np.nan_to_num(Xt), np.isnan(Xt[:, nan_cols])])
    sc = StandardScaler().fit(X)
    return sc.transform(X).astype(np.float32), sc.transform(Xt).astype(np.float32)


which = sys.argv[1:] or ["lgb", "lgb_reg", "lgb_seq", "logreg", "mlp"]
t0 = time.time()

if "lgb" in which:
    oof, _ = lgb_oof(tr, F, P); score("lgb", oof)
if "lgb_reg" in which:
    PR = dict(P, learning_rate=0.01, num_leaves=15, min_child_samples=1000, feature_fraction=0.5, lambda_l2=50.0)
    oof, _ = lgb_oof(tr, F, PR); score("lgb_reg", oof)
if "lgb_seq" in which:
    trs = tr.with_columns([pl.Series(n, S_tr[:, i]) for i, n in enumerate(seq_names)])
    oof, _ = lgb_oof(trs, F + seq_names, P); score("lgb_seq", oof)

if "logreg" in which or "mlp" in which:
    Xs = tr.select([f for f in F if f not in ("state", "os", "browser")]).to_numpy().astype(np.float64)
for model in [m for m in ("logreg", "mlp") if m in which]:
    oof = np.zeros(len(tr))
    for k in range(5):
        trm, vam = fold != k, fold == k
        Xa, Xb = numeric(Xs[trm], Xs[vam])
        if model == "mlp":
            Xa, Xb = np.hstack([Xa, S_tr[trm]]), np.hstack([Xb, S_tr[vam]])
            sub = np.random.RandomState(k).rand(trm.sum()) < 0.5                # half the rows per fold for speed
            clf = MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-3, batch_size=1024, learning_rate_init=1e-3,
                                max_iter=25, early_stopping=True, n_iter_no_change=4, random_state=k)
            clf.fit(Xa[sub], y[trm][sub])
        else:
            clf = LogisticRegression(C=0.1, max_iter=500).fit(Xa, y[trm])
        oof[vam] = clf.predict_proba(Xb)[:, 1]
        print(f"   {model} fold {k} done ({time.time() - t0:.0f}s)", flush=True)
    score(model, oof)
print(f"total {time.time() - t0:.0f}s")
