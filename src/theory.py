"""Generative-model ("theory") churn predictor.

EDA showed the data is produced by an Eventsim-like simulator where
  * users differ only by their session rate lambda_u (page mix and session length are
    identical for all users of a given chunk and level),
  * each session cancels with probability h(chunk, level at session start),
  * each session switches level (free<->paid) with probability sw(chunk, level).
So P(churn in the next H days) = E_{N ~ posterior predictive}[1 - S_N(level_now)], where
S_n is the survival through n sessions of a 2-state level Markov chain.
"""
import numpy as np
import polars as pl
from scipy.special import gammaln

DAY = 86400


def session_table(ev: pl.DataFrame) -> pl.DataFrame:
    """One row per (user, session) for all users, including churners."""
    return ev.group_by(["uid", "sess"]).agg(
        pl.col("chunk").first(),
        pl.col("t").min().alias("s_start"),
        pl.col("t").max().alias("s_end"),
        pl.len().alias("s_n"),
        pl.col("paid").first().alias("s_paid"),
        pl.col("paid").last().alias("s_paid_last"),
        (pl.col("page") == "Cancel").any().alias("s_cancel"),
        (pl.col("page") == "Cancel").cast(pl.Int64).arg_max().alias("cancel_pos"),
    ).sort(["uid", "s_start"])


def chain_params_from_sessions(S: pl.DataFrame, T: int, min_start=None) -> dict:
    """Per chunk (h_free, h_paid, sw_free, sw_paid) from sessions finished before T."""
    s = S.filter(pl.col("s_end") < T)
    if min_start is not None:
        s = s.filter(pl.col("s_start") >= min_start)
    g = s.group_by(["chunk", "s_paid"]).agg(
        pl.col("s_cancel").mean().alias("h"),
        (pl.col("s_paid_last") != pl.col("s_paid")).filter(~pl.col("s_cancel")).mean().alias("sw"),
        pl.len().alias("n"),
    )
    cp = {}
    for c in range(4):
        vals = {}
        for lv in (0, 1):
            r = g.filter((pl.col("chunk") == c) & (pl.col("s_paid") == lv))
            vals[lv] = (r["h"][0], r["sw"][0]) if r.height else (0.0, 0.0)
        cp[c] = (vals[0][0], vals[1][0], vals[0][1], vals[1][1])
    return cp


def survival_table(hf, hp, up, dn, nmax):
    D = np.diag([1 - hf, 1 - hp])
    P = np.array([[1 - up, up], [dn, 1 - dn]])
    M = D @ P
    S = np.zeros((2, nmax + 1))
    for L0 in (0, 1):
        v = np.eye(2)[L0]
        S[L0, 0] = 1.0
        for n in range(1, nmax + 1):
            v = v @ M
            S[L0, n] = v.sum()
    return S


def user_exposure(S: pl.DataFrame, users: pl.DataFrame, T: int, data_start: int, window_days=None) -> pl.DataFrame:
    """Number of (non-forced) sessions and exposure (days) per user before T.

    Existing users (registered before the data start) are exposed from data_start; new users
    from their first (registration) session, which is excluded from the count."""
    s = S.filter(pl.col("s_start") < T)
    lo = data_start if window_days is None else max(data_start, T - window_days * DAY)
    agg = s.group_by("uid").agg(
        pl.col("s_start").min().alias("first_s"),
        (pl.col("s_start") >= lo).sum().alias("n_win"),
    )
    agg = agg.join(users.select(["uid", "reg_t"]), on="uid", how="left")
    new = pl.col("reg_t") > data_start
    start = pl.when(new).then(pl.max_horizontal(pl.col("first_s"), pl.lit(lo))).otherwise(pl.lit(lo))
    forced = (new & (pl.col("first_s") >= lo)).cast(pl.Int64)
    return agg.select(
        "uid",
        (pl.col("n_win") - forced).clip(lower_bound=0).alias("N"),
        ((pl.lit(T) - start) / DAY).clip(lower_bound=0.25).alias("E"),
    )


def gamma_prior(N, E, min_E=14.0):
    min_E = min(min_E, 0.7 * E.max())
    m = E >= min_E
    lam = N[m] / E[m]
    pm, pv = lam.mean(), lam.var()
    noise = (lam / E[m]).mean()
    tv = max(pv - noise, 1e-4)
    return pm ** 2 / tv, pm / tv


def predict_gamma(N, E, L0, chunk, cp, prior, horizon=10.0, nmax=300, p_on=None):
    """Negative-binomial posterior predictive over the number of future sessions.

    p_on: optional per-user probability that a session is in progress at the cutoff; such a
    session continues into the window (memoryless length => ~one extra full session)."""
    out_churn = np.zeros(len(N))
    out_act = np.zeros(len(N))
    n = np.arange(nmax + 1)
    p_on = np.zeros(len(N)) if p_on is None else p_on
    for c in np.unique(chunk):
        m = chunk == c
        a, b = prior[c]
        sh = a + N[m]
        rt = b + E[m]
        p = rt / (rt + horizon)
        logpn = (gammaln(sh[:, None] + n[None, :]) - gammaln(sh)[:, None] - gammaln(n + 1)[None, :]
                 + sh[:, None] * np.log(p)[:, None] + n[None, :] * np.log1p(-p)[:, None])
        pn = np.exp(logpn)
        Sv = survival_table(*cp[c], nmax + 1)
        surv_off = (pn * Sv[L0[m], :-1]).sum(axis=1)
        surv_on = (pn * Sv[L0[m], 1:]).sum(axis=1)
        po = p_on[m]
        out_churn[m] = 1 - ((1 - po) * surv_off + po * surv_on)
        out_act[m] = 1 - (1 - po) * p ** sh
    return out_churn, out_act


# relative activity by weekday (Mon..Sun), from daily event volumes 2018-10-01..2018-11-19
WEEKDAY_W = np.array([1.037, 1.162, 1.137, 1.158, 1.142, 0.730, 0.635])


def effective_horizon(T: int, data_start: int, H: int = 10) -> float:
    """Horizon in 'average history days': the window's activity weight relative to the history."""
    d0 = int((T - data_start) // DAY)
    fut = sum(WEEKDAY_W[(d0 + i) % 7] for i in range(H))
    past = np.mean([WEEKDAY_W[i % 7] for i in range(max(d0, 1))])
    return fut / past


# P(session still in progress | minutes since last event), estimated on training cutoffs
ONGOING_BINS = np.array([2, 5, 10, 20, 30, 60, 120])
ONGOING_P = np.array([0.989, 0.982, 0.812, 0.263, 0.074, 0.012, 0.0012, 0.0])


def p_ongoing(delta_minutes):
    return ONGOING_P[np.searchsorted(ONGOING_BINS, delta_minutes, side="left")]


def lognormal_grid_prior(N, E, min_E=14.0, grid=None):
    """Fit a log-normal prior for lambda by maximising the marginal (Poisson-lognormal) likelihood."""
    from scipy.optimize import minimize
    from scipy.stats import poisson
    grid = grid if grid is not None else np.exp(np.linspace(np.log(1e-3), np.log(20), 400))
    min_E = min(min_E, 0.7 * E.max())
    m = E >= min_E
    Nm, Em = N[m], E[m]
    lg = np.log(grid)
    lik = poisson.pmf(Nm[:, None], Em[:, None] * grid[None, :])  # users x grid

    def nll(theta):
        mu, ls = theta
        w = np.exp(-0.5 * ((lg - mu) / np.exp(ls)) ** 2)
        w /= w.sum()
        return -np.log(lik @ w + 1e-300).sum()

    lam0 = np.log(np.clip(Nm / Em, 1e-3, None))
    res = minimize(nll, x0=[lam0.mean(), np.log(lam0.std() + 1e-3)], method="Nelder-Mead")
    mu, ls = res.x
    w = np.exp(-0.5 * ((lg - mu) / np.exp(ls)) ** 2)
    return grid, w / w.sum()


def predict_grid(N, E, L0, chunk, cp, priors, horizon=10.0, nmax=300):
    """Posterior over a lambda grid (any prior), Poisson future session count."""
    from scipy.stats import poisson
    out_churn = np.zeros(len(N))
    out_act = np.zeros(len(N))
    n = np.arange(nmax + 1)
    for c in np.unique(chunk):
        m = chunk == c
        grid, w = priors[c]
        post = poisson.pmf(N[m][:, None], E[m][:, None] * grid[None, :]) * w[None, :]
        post /= post.sum(axis=1, keepdims=True)
        Sv = survival_table(*cp[c], nmax)
        pn_grid = poisson.pmf(n[None, :], horizon * grid[:, None])  # grid x n
        F = pn_grid @ Sv.T  # grid x 2  : survival prob given lambda and L0
        surv = (post * F[:, L0[m]].T).sum(axis=1)
        p0 = np.exp(-horizon * grid)
        out_churn[m] = 1 - surv
        out_act[m] = 1 - post @ p0
    return out_churn, out_act
