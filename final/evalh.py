"""Evaluation harness that mimics the real test set.

The test holds every user who churns in the window plus a share s0[run] of the other active users. At a pseudo-cutoff
we therefore score active users only, with weight 1 for churners and s0[run] for non-churners. s0 is estimated at the
real cutoff from which users ended up in the test file, using RECOVERED runs (never the index).

Metrics per cutoff (T >= 2018-10-22), averaged:
  wauc   weighted ROC AUC
  ba_best balanced accuracy at the best threshold for that cutoff (optimistic; comparable with earlier tables)
  ba_rule balanced accuracy when flagging q >= t*, where t* is decided from the model's own probabilities exactly as on
          the test set: t* = expected share of churners in the (test-like) set. This is the honest estimate.
"""
import numpy as np
import polars as pl
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from data import WORK
from runs import K

EVAL_FROM = 1540166400          # 2018-10-22


# ---------------------------------------------------------------- test-selection model
def selection_nll(s0, Pk, PCk, PAk, is_test):
    m = (Pk * (PCk + s0[None, :] * (PAk - PCk))).sum(1)
    m = np.clip(m, 1e-9, 1 - 1e-9)
    return -(is_test * np.log(m) + (1 - is_test) * np.log(1 - m)).sum()


def fit_s0(cut: pl.DataFrame, n_boot=200, seed=0, verbose=True):
    """MLE of s0 per run at the real cutoff (soft runs), bootstrap SE, empirical-Bayes shrinkage to the global rate."""
    cut = cut.sort("uid")
    Pk = cut.select([f"p_run{k}" for k in range(K)]).to_numpy()
    PCk = cut.select([f"pc_k{k}" for k in range(K)]).to_numpy()
    PAk = np.maximum(cut.select([f"pa_k{k}" for k in range(K)]).to_numpy(), PCk + 1e-9)
    z = cut["is_test"].to_numpy().astype(float)

    def fit(idx):
        r = minimize(selection_nll, np.full(K, 0.18), args=(Pk[idx], PCk[idx], PAk[idx], z[idx]),
                     method="L-BFGS-B", bounds=[(1e-3, 1.0)] * K)
        return r.x

    def fit_glob(idx):
        f = lambda s: selection_nll(np.full(K, s[0]), Pk[idx], PCk[idx], PAk[idx], z[idx])
        return minimize(f, [0.18], method="L-BFGS-B", bounds=[(1e-3, 1.0)]).x[0]

    allidx = np.arange(len(z))
    s_mle, s_glob = fit(allidx), fit_glob(allidx)
    rng = np.random.RandomState(seed)
    boots = np.array([fit(rng.randint(0, len(z), len(z))) for _ in range(n_boot)])
    se = boots.std(0)
    dev = s_mle - s_glob
    tau2 = max(np.mean(dev ** 2 - se ** 2), 1e-6)
    w = tau2 / (tau2 + se ** 2)
    s_shr = s_glob + w * dev
    if verbose:
        print("s0 MLE", s_mle.round(4), "SE", se.round(4), "global", round(s_glob, 4), "-> shrunk", s_shr.round(4))
    return s_shr, dict(mle=s_mle, se=se, glob=s_glob)


# ---------------------------------------------------------------- probabilities
def q_soft(Pk, PCk, PAk, s0):
    """P(churn | x, in test) with soft runs: sum_k w_k p_k / sum_k w_k (p_k + s0_k (pa_k - p_k))."""
    PAk = np.maximum(PAk, PCk + 1e-12)
    num = (Pk * PCk).sum(1)
    den = (Pk * (PCk + s0[None, :] * (PAk - PCk))).sum(1)
    return num / np.clip(den, 1e-12, None)


def q_from_r(r, Pk, s0):
    """P(churn | x, active) -> P(churn | x, in test), using the run-averaged sampling rate."""
    s = Pk @ s0
    return r / (r + s * (1 - r))


# ---------------------------------------------------------------- metrics
def eval_weights(df: pl.DataFrame, s0, eval_run):
    """weight 1 for churners, s0[run] for active non-churners (run: latest recovered run of the user)."""
    r = df.select("uid").join(eval_run, on="uid", how="left", maintain_order="left")["eval_run"].to_numpy()
    y = df["y"].to_numpy()
    return np.where(y == 1, 1.0, s0[r])


def latest_runs():
    """Each user's run as recovered at the latest cutoff where the user appears (evaluation weights only)."""
    rb = pl.read_parquet(WORK / "runs_by_cutoff.parquet")
    return rb.sort("T").group_by("uid").agg(pl.col("run").last().alias("eval_run"))


def ba_curve_best(y, q, w):
    o = np.argsort(-q)
    yy, ww = y[o], w[o]
    tp = np.cumsum(ww * (yy == 1)) / (ww * (yy == 1)).sum()
    fp = np.cumsum(ww * (yy == 0)) / (ww * (yy == 0)).sum()
    return float(np.max(0.5 * (tp + 1 - fp)))


def ba_at(y, flag, w):
    pos, neg = y == 1, y == 0
    tpr = (w * (pos & flag)).sum() / (w * pos).sum()
    tnr = (w * (neg & ~flag)).sum() / (w * neg).sum()
    return 0.5 * (tpr + tnr)


def rule_threshold(q, r):
    """t* = expected churner share in the test-like set. Row i's expected test mass is m_i = r_i / q_i."""
    m = r / np.clip(q, 1e-12, None)
    return float((m * q).sum() / m.sum())


def evaluate(df: pl.DataFrame, q, r, w, name="", quiet=False, from_T=EVAL_FROM):
    """df: active rows (y, T). q: P(churn | x, test-like); r: P(churn | x, active) (to get each row's test mass)."""
    T, y = df["T"].to_numpy(), df["y"].to_numpy()
    res = {"wauc": [], "ba_best": [], "ba_rule": []}
    for t in np.unique(T[T >= from_T]):
        m = T == t
        res["wauc"].append(roc_auc_score(y[m], q[m], sample_weight=w[m]))
        res["ba_best"].append(ba_curve_best(y[m], q[m], w[m]))
        thr = rule_threshold(q[m], r[m])
        res["ba_rule"].append(ba_at(y[m], q[m] >= thr, w[m]))
    out = {k: float(np.mean(v)) for k, v in res.items()}
    out["per_cut"] = {k: np.array(v) for k, v in res.items()}
    if not quiet:
        print(f"{name:46s} wAUC {out['wauc']:.4f} | BA best {out['ba_best']:.4f} | BA rule {out['ba_rule']:.4f}",
              flush=True)
    return out


def paired(a, b, key="ba_rule"):
    d = a["per_cut"][key] - b["per_cut"][key]
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
