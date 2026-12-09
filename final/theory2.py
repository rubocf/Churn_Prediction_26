"""Recompute the per-run theory model for stored rows under variants (prior strength, prior family, ...).

Inputs per cutoff T come from the built tables: th_N, th_E (sessions and exposure), paid_now, dsl, run posteriors.
Per-run chain parameters (cancel hazard and level-switch rates per session) are re-estimated from events before T
with the runs recovered at T (runs_by_cutoff.parquet), exactly like the build.
"""
import numpy as np
import polars as pl
from scipy.special import gammaln

import theory as th
from data import WORK, base_tables
from features import DATA_START
from runs import K

_CP = {}
_EV = {}


def _events():
    if "ev" not in _EV:
        _EV["ev"] = base_tables()[0].select("uid", "t", "sess", "paid", "page")
        _EV["rb"] = pl.read_parquet(WORK / "runs_by_cutoff.parquet").select("uid", "T", "run")
    return _EV["ev"], _EV["rb"]


def chain_params(T):
    """Per-run (h_free, h_paid, sw_free, sw_paid) from sessions finished before T (cached)."""
    if T in _CP:
        return _CP[T]
    ev, rb = _events()
    rb = rb.filter(pl.col("T") == T).select("uid", "run")
    evT = ev.filter(pl.col("t") < T).join(rb.rename({"run": "chunk"}), on="uid", how="left")
    evT = evT.with_columns(pl.col("chunk").fill_null(0).cast(pl.Int8))
    S = th.session_table(evT)
    _CP[T] = th.chain_params_from_sessions(S, T)
    return _CP[T]


def gamma_prior_mm(N, E, min_E=14.0, noise_factor=1.0):
    """Moment-matched Gamma prior; noise_factor scales the Poisson-noise correction (renewal processes < 1)."""
    min_E = min(min_E, 0.7 * E.max())
    m = E >= min_E
    lam = N[m] / E[m]
    pm, pv = lam.mean(), lam.var()
    noise = noise_factor * (lam / E[m]).mean()
    tv = max(pv - noise, 1e-4)
    return pm ** 2 / tv, pm / tv


def predict_nb(N, E, L0, cp, a, b, horizon, p_on, disp=1.0, nmax=300):
    """Negative-binomial predictive with a tempered likelihood: posterior Gamma(a + N/disp, b + E/disp)."""
    n = np.arange(nmax + 1)
    sh = a + N / disp
    rt = b + E / disp
    p = rt / (rt + horizon)
    logpn = (gammaln(sh[:, None] + n[None, :]) - gammaln(sh)[:, None] - gammaln(n + 1)[None, :]
             + sh[:, None] * np.log(p)[:, None] + n[None, :] * np.log1p(-p)[:, None])
    pn = np.exp(logpn)
    Sv = th.survival_table(*cp, nmax + 1)
    surv_off = (pn * Sv[L0, :-1]).sum(axis=1)
    surv_on = (pn * Sv[L0, 1:]).sum(axis=1)
    churn = 1 - ((1 - p_on) * surv_off + p_on * surv_on)
    act = 1 - (1 - p_on) * p ** sh
    return churn, act


def recompute(df: pl.DataFrame, kappa=1.0, noise_factor=1.0, disp=1.0, horizon_shift=0.0):
    """Per-run (pc_k, pa_k) for every row of df (needs T, th_N, th_E, paid_now, dsl, run). Returns PC, PA arrays.
    kappa scales the prior strength (a, b) -> (kappa a, kappa b) at fixed mean."""
    PC = np.zeros((df.height, K))
    PA = np.zeros((df.height, K))
    T_all = df["T"].to_numpy()
    for T in np.unique(T_all):
        m = T_all == T
        d = df.filter(pl.Series(m))
        N, E = d["th_N"].to_numpy().astype(float), d["th_E"].to_numpy().astype(float)
        L0 = d["paid_now"].to_numpy().astype(int)
        pon = th.p_ongoing(d["dsl"].to_numpy() * 1440.0)
        hard = d["run"].to_numpy()
        H = th.effective_horizon(int(T), DATA_START) + horizon_shift
        cp = chain_params(int(T))
        for k in range(K):
            mk = hard == k
            a, b = gamma_prior_mm(N[mk], E[mk], noise_factor=noise_factor) if mk.sum() > 50 else gamma_prior_mm(N, E)
            pc, pa = predict_nb(N, E, L0, cp[k], kappa * a, kappa * b, H, pon, disp=disp)
            PC[m, k], PA[m, k] = pc, pa
    return PC, PA
