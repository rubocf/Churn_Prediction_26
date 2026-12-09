"""Unsupervised recovery of the 4 simulator runs from the sessionId column (never reads the row index).

Each run had its own session counter. A user's next session gets its id when the current session ends, so the pair
(previous session end, session id) lies on the run's counter curve c_k(t), which is monotone in t. Each curve rises at
a very different speed (about 3,700 / 340 / 510 / 670 ids per day), so the curves separate the runs.

Algorithm (only events before the cutoff T are used):
  1. points: for every observed session except a user's first, (a, v) = (end of the user's previous session, id).
  2. initialise: per-user id growth rate (sum dv / sum da), 1-D k-means on log rate, 4 clusters.
  3. repeat: fit one monotone curve per cluster (isotonic regression on inlier points), then give every user the
     curve with the highest robust log-likelihood summed over the user's points.
  4. users without points (one observed session): the id is only possible for runs whose counter had already
     reached it when the session started (v <= c_k(start)); the remaining ambiguity is returned as a uniform
     distribution over the feasible runs, to be combined with behavioural evidence.
Runs are labelled by curve height at the end (the biggest run first): this ordering is stable across cutoffs.
"""
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression

K = 4
B_LAPLACE = 3.0          # spread of on-curve residuals (ids)
P_ON = 0.90              # share of points exactly on the curve
S_LATE = 300.0           # scale of positive residuals (true allocation later than the observed previous end)
FLOOR = 1e-7
P_INITIAL = 0.95       # share of single-session users whose id comes from the initial block


def session_table(ev: pl.DataFrame, T: int) -> pl.DataFrame:
    e = ev.filter(pl.col("t") < T)
    s = (e.group_by(["uid", "sess"]).agg(pl.col("t").min().alias("st"), pl.col("t").max().alias("en"))
         .sort(["uid", "st"]))
    return s.with_columns(pl.col("en").shift(1).over("uid").alias("a"))


def _loglik(r):
    on = P_ON / (2 * B_LAPLACE) * np.exp(-np.abs(r) / B_LAPLACE)
    late = np.where(r > 0, (1 - P_ON) / S_LATE * np.exp(-r / S_LATE), 0.0)
    return np.log(on + late + FLOOR)


def _fit_curve(a, v):
    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(a, v)
    for _ in range(3):                     # refit on inliers (on-curve points)
        r = v - ir.predict(a)
        keep = np.abs(r) <= max(20.0, np.percentile(np.abs(r), 80))
        if keep.sum() < 10:
            break
        ir = IsotonicRegression(out_of_bounds="clip").fit(a[keep], v[keep])
    return ir


def _kmeans1d(x, cent, iters=100):
    for _ in range(iters):
        lab = np.abs(x[:, None] - cent[None, :]).argmin(1)
        cent = np.array([x[lab == k].mean() if (lab == k).any() else cent[k] for k in range(len(cent))])
    return lab, cent


def _init_labels(lr):
    """Hierarchical start: the big fast run first (2-means on log rate), then 3-means on the slower users."""
    lab2, cent2 = _kmeans1d(lr, np.percentile(lr, [5, 95]))
    fast = lab2 == int(np.argmax(cent2))
    lab = np.zeros(len(lr), int)
    slow = np.where(~fast)[0]
    l3, _ = _kmeans1d(lr[slow], np.percentile(lr[slow], [15, 50, 85]))
    lab[slow] = 1 + l3
    return lab


def recover_runs(ev: pl.DataFrame, T: int, n_iter: int = 15, verbose: bool = False):
    """Returns (DataFrame uid, run, run_conf, has_pts, p_run0..3) for every user with an event before T, and curves."""
    s = session_table(ev, T)
    pts = s.filter(pl.col("a").is_not_null())
    uids_all = s["uid"].unique().sort().to_numpy()
    pu = pts["uid"].to_numpy()
    a = pts["a"].to_numpy().astype(float)
    v = pts["sess"].to_numpy().astype(float)
    # ---- init: id growth rate per user
    d = pts.with_columns((pl.col("sess") - pl.col("sess").shift(1).over("uid")).alias("dv"),
                         (pl.col("a") - pl.col("a").shift(1).over("uid")).alias("da"))
    g = d.filter(pl.col("da") > 0.2 * 86400).group_by("uid").agg(
        (pl.col("dv").sum() / (pl.col("da").sum() / 86400)).alias("rate"))
    g = g.filter(pl.col("rate") > 1)
    lr = np.log(g["rate"].to_numpy())
    lab = _init_labels(lr)
    user_lab = dict(zip(g["uid"].to_numpy(), lab))
    uu, inv = np.unique(pu, return_inverse=True)
    lab_u = np.array([user_lab.get(u, -1) for u in uu])
    for it in range(n_iter):
        curves = []
        for k in range(K):
            m = lab_u[inv] == k
            curves.append(_fit_curve(a[m], v[m]) if m.sum() > 20 else None)
        L = np.full((len(pu), K), np.log(FLOOR))
        for k in range(K):
            if curves[k] is not None:
                L[:, k] = _loglik(v - curves[k].predict(a))
        LU = np.zeros((len(uu), K))
        np.add.at(LU, inv, L)
        new = LU.argmax(1)
        changed = (new != lab_u).sum()
        lab_u = new
        if verbose:
            print(f"   iter {it}: changed {changed}")
        if changed == 0:
            break
    # ---- order runs by final curve height (largest counter first)
    tmax = float(a.max())
    height = np.array([c.predict([tmax])[0] if c is not None else -1 for c in curves])
    order = np.argsort(-height)            # new label j = old label order[j]
    remap = np.empty(K, int); remap[order] = np.arange(K)
    curves = [curves[o] for o in order]
    LU = LU[:, order]
    post = np.exp(LU - LU.max(1, keepdims=True)); post /= post.sum(1, keepdims=True)
    # ---- users without points: feasibility of their (first) session id
    first = s.group_by("uid").agg(pl.col("sess").first().alias("v1"), pl.col("st").first().alias("st1"))
    first = first.filter(~pl.col("uid").is_in(uu))
    fv, fs = first["v1"].to_numpy().astype(float), first["st1"].to_numpy().astype(float)
    # Initial users got their first id from the run's initial block [1, B_k] at the simulation start (B_k = counter
    # just after the start); otherwise the id is anywhere the counter had reached by the session start.
    t_first = float(s["st"].min())
    B = np.array([max(c.predict([t_first + 3600])[0], 50.0) for c in curves])
    lik = []
    for k, c in enumerate(curves):
        ck = np.maximum(c.predict(fs), B[k])
        lik.append(P_INITIAL * (fv <= B[k]) / B[k] + (1 - P_INITIAL) * (fv <= ck + 5) / ck)
    feas = np.stack(lik, 1)
    feas[feas.sum(1) == 0] = 1.0
    feas /= feas.sum(1, keepdims=True)
    P = np.vstack([post, feas])
    U = np.concatenate([uu, first["uid"].to_numpy()])
    has = np.concatenate([np.ones(len(uu), bool), np.zeros(len(fv), bool)])
    o = np.argsort(U)
    out = pl.DataFrame({"uid": U[o], "run": P[o].argmax(1).astype(np.int8), "run_conf": P[o].max(1),
                        "has_pts": has[o], **{f"p_run{k}": P[o][:, k] for k in range(K)}})
    return out, curves


def markov_posteriors(ev: pl.DataFrame, T: int, uids, seed: int = 0):
    """Behavioural evidence: the partner's mixture of 4 Markov chains (experiments/segments3.py), fitted from scratch
    on events before T. Returns (posterior matrix aligned with uids, prior pi)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import segments3 as sg3
    C = sg3.Counter(ev, uids)
    X = C.matrix(T)
    pi, lth = sg3.fit(X, K=K, seed=seed)
    return sg3.posteriors(X, pi, lth), pi


def combine(sid: pl.DataFrame, mk_post: np.ndarray, uids) -> pl.DataFrame:
    """Align the Markov components with the session-id runs (Hungarian on users with id evidence) and multiply:
    P(k | ids, behaviour) ∝ P_markov(k | behaviour) * L_ids(k)."""
    from scipy.optimize import linear_sum_assignment
    d = pl.DataFrame({"uid": uids, **{f"m{k}": mk_post[:, k] for k in range(K)}})
    j = sid.join(d, on="uid", how="left", maintain_order="left")
    M = j.select([f"m{k}" for k in range(K)]).fill_null(1.0 / K).to_numpy()
    S = j.select([f"p_run{k}" for k in range(K)]).to_numpy()
    has = j["has_pts"].to_numpy()
    conf = np.zeros((K, K))                      # conf[run, comp]
    np.add.at(conf, (S[has].argmax(1)[:, None].repeat(K, 1), np.arange(K)[None, :].repeat(has.sum(), 0)), M[has])
    r, c = linear_sum_assignment(-conf)
    M = M[:, c[np.argsort(r)]]                   # column k now = component matched to run k
    P = np.clip(M, 1e-12, None) * S
    P /= P.sum(1, keepdims=True)
    return j.select("uid", "has_pts").with_columns(
        pl.Series("run", P.argmax(1).astype(np.int8)), pl.Series("run_conf", P.max(1)),
        *[pl.Series(f"p_run{k}", P[:, k]) for k in range(K)])


def pending_stats(ev: pl.DataFrame, anon: pl.DataFrame, T: int, sid: pl.DataFrame, curves, lo=-1, hi=3):
    """Pending-session evidence. When a session ends the user's next session id is handed out at once, so a user
    with no later session leaves an UNOBSERVED id on their own run's curve right at their last session's end.
    For every user and run k: g_k = 1 if some id in [c_k(end) + lo, c_k(end) + hi] never appears in run k.
    Ids observed in run k: sessions of users assigned to k with id evidence, single-session users' ids (all runs,
    conservative) and logged-out sessions whose id run k's counter had reached when they started."""
    e = ev.filter(pl.col("t") < T)
    s = e.group_by(["uid", "sess"]).agg(pl.col("t").min().alias("st"), pl.col("t").max().alias("en"))
    a = anon.filter(pl.col("t") < T).group_by("sess").agg(pl.col("t").alias("ta"))
    # extend each user session by its logged-out continuation (same id, within 3 h after the last logged-in event)
    s = s.join(a, on="sess", how="left").with_columns(
        pl.col("ta").list.eval(pl.element().filter(pl.element() >= 0)).alias("ta"))
    s = s.with_columns(pl.struct(["en", "ta"]).map_elements(
        lambda r: max([r["en"]] + [x for x in (r["ta"] or []) if r["en"] < x <= r["en"] + 3 * 3600]),
        return_dtype=pl.Int64).alias("en_x")).drop("ta")
    s = s.join(sid.select("uid", "run", "has_pts", "run_conf"), on="uid", how="left")
    obs = [set() for _ in range(K)]
    sure = s.filter(pl.col("has_pts") & (pl.col("run_conf") > 0.99))
    for k in range(K):
        obs[k].update(sure.filter(pl.col("run") == k)["sess"].to_list())
    nopt = s.filter(~pl.col("has_pts").fill_null(False))["sess"].to_list()
    for k in range(K):
        obs[k].update(nopt)
    an = anon.filter(pl.col("t") < T).group_by("sess").agg(pl.col("t").min().alias("st"))
    av, ast = an["sess"].to_numpy().astype(float), an["st"].to_numpy().astype(float)
    for k, c in enumerate(curves):
        ok = c.predict(ast) + 5 >= av
        obs[k].update(an.filter(pl.Series(ok))["sess"].to_list())
    last = s.sort(["uid", "st"]).group_by("uid").agg(pl.col("en_x").last().alias("e"))
    ee = last["e"].to_numpy().astype(float)
    G = np.zeros((len(ee), K), dtype=np.int8)
    for k, c in enumerate(curves):
        cen = np.round(c.predict(ee)).astype(np.int64)
        ob = obs[k]
        G[:, k] = [any((v not in ob) for v in range(x + lo, x + hi + 1)) for x in cen]
    return last.select("uid", "e").with_columns(*[pl.Series(f"g{k}", G[:, k]) for k in range(K)])


AGO_EDGES = np.array([1.0, 3.0, 7.0, 14.0])        # days since the last session ended


def pending_likelihood(g: pl.DataFrame, sid: pl.DataFrame, alive_uids, T: int):
    """Likelihood L[u, k] of the pending-session pattern if user u is in run k, calibrated (per bucket of days since
    the last session) on alive users whose run is certain from their session ids. Index-free."""
    d = g.join(sid.select("uid", "run", "has_pts", "run_conf"), on="uid", how="left")
    ago = (T - d["e"].to_numpy()) / 86400.0
    b = np.searchsorted(AGO_EDGES, ago)
    G = d.select([f"g{k}" for k in range(K)]).to_numpy().astype(bool)
    run = d["run"].to_numpy()
    sure = (d["has_pts"].to_numpy() & (d["run_conf"].to_numpy() > 0.99)
            & np.isin(d["uid"].to_numpy(), alive_uids))
    p_own, p_oth = np.zeros(len(AGO_EDGES) + 1), np.zeros(len(AGO_EDGES) + 1)
    for i in range(len(AGO_EDGES) + 1):
        m = sure & (b == i)
        own = G[np.where(m)[0], run[m]]
        oth = np.concatenate([G[j, [k for k in range(K) if k != run[j]]] for j in np.where(m)[0]]) if m.any() else np.array([0.5])
        p_own[i] = (own.sum() + 1) / (len(own) + 2)
        p_oth[i] = (oth.sum() + 1) / (len(oth) + 2)
    po, pt = p_own[b][:, None], p_oth[b][:, None]
    l_own = np.where(G, po, 1 - po)
    l_oth = np.where(G, pt, 1 - pt)
    L = np.exp(np.log(l_oth).sum(1, keepdims=True) - np.log(l_oth) + np.log(l_own))
    L /= L.sum(1, keepdims=True)
    return d.select("uid").with_columns(*[pl.Series(f"L{k}", L[:, k]) for k in range(K)])


def apply_pending(runs_df: pl.DataFrame, Lp: pl.DataFrame) -> pl.DataFrame:
    """Multiply the pending-session likelihood into the run posteriors of users WITHOUT id points only."""
    j = runs_df.join(Lp, on="uid", how="left", maintain_order="left")
    P = j.select([f"p_run{k}" for k in range(K)]).to_numpy()
    L = j.select([f"L{k}" for k in range(K)]).fill_null(1.0).to_numpy()
    nop = ~j["has_pts"].to_numpy()
    P2 = P.copy()
    P2[nop] = P[nop] * L[nop]
    P2 /= P2.sum(1, keepdims=True)
    return runs_df.with_columns(pl.Series("run", P2.argmax(1).astype(np.int8)), pl.Series("run_conf", P2.max(1)),
                                *[pl.Series(f"p_run{k}", P2[:, k]) for k in range(K)])
