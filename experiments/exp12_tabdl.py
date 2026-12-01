"""Exploit-free tabular deep learning: TabM and RealMLP (open-source, pytabkit) on the clean feature set.

Same rules, folds and scoring as exp09/exp10. usage: python exp12_tabdl.py tabm|realmlp [quick]
"""
import sys
import time
import numpy as np
import polars as pl
from sklearn.preprocessing import StandardScaler
from pytabkit import TabM_D_Classifier, RealMLP_TD_Classifier
from evalkit import ROOT, report
from exp09_clean import SETS, clean_bacc, tr, te
from cv import fold_ids, EVAL_FROM

NAME = sys.argv[1] if len(sys.argv) > 1 else "tabm"
QUICK = "quick" in sys.argv
DEV = "mps" if "mps" in sys.argv else "cpu"
OUT = ROOT / "work_none"
F = [f for f in SETS["generic + learned page risk"] if f not in ("state", "os", "browser")]


def numeric(X, Xt):
    f = lambda Z: np.sign(Z) * np.log1p(np.abs(Z))
    X, Xt = f(X), f(Xt)
    nan = np.where(np.isnan(X).any(0) | np.isnan(Xt).any(0))[0]
    X = np.hstack([np.nan_to_num(X), np.isnan(X[:, nan])]); Xt = np.hstack([np.nan_to_num(Xt), np.isnan(Xt[:, nan])])
    sc = StandardScaler().fit(X)
    return np.clip(sc.transform(X), -6, 6).astype(np.float32), np.clip(sc.transform(Xt), -6, 6).astype(np.float32)


def make(seed):
    common = dict(device=DEV, random_state=seed, batch_size=2048, n_epochs=2 if QUICK else 10,
                  val_metric_name="cross_entropy", verbosity=0)
    if NAME == "tabm":
        return TabM_D_Classifier(**common, patience=3)
    return RealMLP_TD_Classifier(**common)


Xall, Xte_raw = tr.select(F).to_numpy().astype(np.float64), te.select(F).to_numpy().astype(np.float64)
y, T = tr["y"].to_numpy(), tr["T"].to_numpy()
fold = fold_ids(tr["uid"].to_numpy(), 5, 0)
oof, pte = np.zeros(len(tr)), np.zeros(te.height)
t0 = time.time()
for k in range(1 if QUICK else 5):
    trm, vam = np.where(fold != k)[0], np.where(fold == k)[0]
    if QUICK:
        trm = trm[np.random.RandomState(0).rand(len(trm)) < 0.1]
    es = vam[T[vam] >= EVAL_FROM]                                 # early stopping on held-out users (as lgb_oof)
    Xa, Xv = numeric(Xall[trm], Xall)
    _, Xt = numeric(Xall[trm], Xte_raw)
    m = make(k).fit(Xa, y[trm], X_val=Xv[es], y_val=y[es])
    oof[vam] = m.predict_proba(Xv[vam])[:, 1]
    pte += m.predict_proba(Xt)[:, 1] / 5
    print(f"{NAME} fold {k} done ({time.time() - t0:.0f}s)", flush=True)

if QUICK:
    from sklearn.metrics import roc_auc_score
    print("quick val AUC", roc_auc_score(y[es], oof[es]))
else:
    np.save(OUT / f"clean_oof_{NAME}.npy", oof)
    np.save(OUT / f"clean_test_{NAME}.npy", pte)
    b, a, th = clean_bacc(tr, oof)
    act = (tr["active_fut"] == 1).to_numpy()
    r = report("", tr.filter(pl.Series(act)), oof[act], quiet=True)
    print(f"{NAME}: clean best {b:.4f} | clean fixed-thr {a:.4f} | [comparison] test-like {r['bacc']:.4f}")
print(f"total {time.time() - t0:.0f}s")
