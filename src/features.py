"""Point-in-time feature engineering.

``features_at(ev, us, T)`` returns one row per user that is *alive* at cutoff ``T``
(at least one event before T and no cancellation before T), using only events with
``t < T``. ``labels_at`` returns, for the same users, whether they cancel in
``[T, T + horizon)`` and whether they have any activity in that window.
"""
from datetime import datetime, timezone

import numpy as np
import polars as pl

from prep import PAGES

DAY = 86400
DATA_START = int(datetime(2018, 10, 1, tzinfo=timezone.utc).timestamp())
TEST_CUTOFF = int(datetime(2018, 11, 20, tzinfo=timezone.utc).timestamp())
WINDOWS = (1, 3, 7, 14, 28)
GATEWAYS = ("Downgrade", "Roll Advert", "Settings", "Thumbs Down")
FEATURE_PAGES = [p for p in PAGES if p not in ("Cancel", "Cancellation Confirmation")]
PC_UNIT = 1e12      # cancel probabilities summed in integer units of 1e-12
LEN_UNIT = 1e5      # song lengths summed in integer units of 1e-5 s


def ts(y, m, d):
    return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())


def slug(p: str) -> str:
    return p.lower().replace(" ", "_")


def add_transitions(ev: pl.DataFrame) -> pl.DataFrame:
    """Add next page / next time within user (used to estimate cancel transition probs)."""
    return ev.with_columns(
        pl.col("page").shift(-1).over("uid").alias("next_page"),
        pl.col("t").shift(-1).over("uid").alias("next_t"),
    )


def cancel_prob_table(ev: pl.DataFrame, T: int) -> pl.DataFrame:
    """P(next page == Cancel | page, paid, chunk) estimated from transitions completed before T."""
    tr = ev.filter((pl.col("next_t") < T) & pl.col("page").is_in(GATEWAYS))
    tab = tr.group_by(["chunk", "page", "paid"]).agg(
        pl.len().alias("n"), (pl.col("next_page") == "Cancel").sum().alias("k")
    )
    # light smoothing towards the page-level pooled rate
    pooled = tab.group_by(["chunk", "page"]).agg((pl.col("k").sum() / pl.col("n").sum()).alias("p_pool"))
    tab = tab.join(pooled, on=["chunk", "page"]).with_columns(
        ((pl.col("k") + 50 * pl.col("p_pool")) / (pl.col("n") + 50)).alias("pc")
    )
    return tab.select(["chunk", "page", "paid", "pc"])


def labels_at(ev: pl.DataFrame, T: int, horizon_days: int = 10) -> pl.DataFrame:
    E = T + horizon_days * DAY
    w = ev.filter((pl.col("t") >= T) & (pl.col("t") < E))
    return w.group_by("uid").agg(
        (pl.col("page") == "Cancellation Confirmation").any().cast(pl.Int8).alias("y"),
        pl.len().alias("n_future"),
    )


def theory_features(S: pl.DataFrame, us: pl.DataFrame, f: pl.DataFrame, T: int) -> pl.DataFrame:
    """Generative-model predictions (see theory.py) for the users in f."""
    import theory as th
    cp = th.chain_params_from_sessions(S, T)
    H = th.effective_horizon(T, DATA_START)
    out = f.select(["uid", "chunk", "paid_now", "dsl"]).sort("uid")
    pon = th.p_ongoing(out["dsl"].to_numpy() * 1440.0)
    for tag, wd in (("", None), ("_28", 28), ("_14", 14)):
        ex = th.user_exposure(S, us, T, DATA_START, window_days=wd)
        d = out.join(ex, on="uid", how="left", maintain_order="left").with_columns(pl.col("N").fill_null(0), pl.col("E").fill_null(0.25))
        N, E = d["N"].to_numpy().astype(float), d["E"].to_numpy().astype(float)
        L0, ch = d["paid_now"].to_numpy().astype(int), d["chunk"].to_numpy().astype(int)
        pri = {c: th.gamma_prior(N[ch == c], E[ch == c]) for c in np.unique(ch)}
        pc, pa = th.predict_gamma(N, E, L0, ch, cp, pri, horizon=H, p_on=pon)
        cols = [pl.Series(f"th_p{tag}", pc), pl.Series(f"th_pa{tag}", pa), pl.Series(f"th_pcond{tag}", pc / np.clip(pa, 1e-9, None))]
        if tag == "":
            cols += [pl.Series("th_N", N), pl.Series("th_E", E), pl.Series("th_rate", N / E)]
            ga = np.array([pri[c][0] for c in ch]); gb = np.array([pri[c][1] for c in ch])
            cols += [pl.Series("th_rate_post", (ga + N) / (gb + E))]
            # no level-switching variant and per-chunk parameters as features
            cp0 = {c: (v[0], v[1], 0.0, 0.0) for c, v in cp.items()}
            pc0, pa0 = th.predict_gamma(N, E, L0, ch, cp0, pri, horizon=H, p_on=pon)
            cols += [pl.Series("th_pcond_nosw", pc0 / np.clip(pa0, 1e-9, None))]
            cols += [pl.Series("th_h_free", np.array([cp[c][0] for c in ch])), pl.Series("th_h_paid", np.array([cp[c][1] for c in ch])),
                     pl.Series("th_sw_free", np.array([cp[c][2] for c in ch])), pl.Series("th_sw_paid", np.array([cp[c][3] for c in ch]))]
        out = out.with_columns(cols)
    return out.drop(["chunk", "paid_now", "dsl"])


def features_at(ev: pl.DataFrame, us: pl.DataFrame, T: int, S: pl.DataFrame = None) -> pl.DataFrame:
    f = _features_at(ev, us, T).sort("uid")
    if S is not None:
        f = f.join(theory_features(S, us, f, T), on="uid", how="left", maintain_order="left")
    return f


def _features_at(ev: pl.DataFrame, us: pl.DataFrame, T: int) -> pl.DataFrame:
    e = ev.filter(pl.col("t") < T)
    # alive users: no cancellation before T
    cancelled = e.filter(pl.col("page") == "Cancellation Confirmation")["uid"].unique()
    e = e.filter(~pl.col("uid").is_in(cancelled.implode()))   # a filter keeps the (uid, t) order that .last() relies on

    pc = cancel_prob_table(ev, T)
    e = e.join(pc, on=["chunk", "page", "paid"], how="left").with_columns(pl.col("pc").fill_null(0.0))
    # Integer units make every sum exact: float sums in polars depend on the frame's memory layout (chunking), which
    # would make features (and hence LightGBM) differ between a cached and a freshly built event table.
    e = e.with_columns((pl.col("pc") * PC_UNIT).round().cast(pl.Int64).alias("pc_i"),
                       (pl.col("length").cast(pl.Float64) * LEN_UNIT).round().cast(pl.Int64).alias("len_i"))
    e = e.with_columns(((pl.col("t") - DATA_START) // DAY).alias("day"))

    t = pl.col("t")
    page = pl.col("page")
    aggs = [
        pl.len().alias("n_all"),
        t.min().alias("first_t"),
        t.max().alias("last_t"),
        t.filter(page == "NextSong").max().alias("last_song_t"),
        pl.col("paid").last().alias("paid_now"),
        pl.col("paid").mean().alias("paid_frac_all"),
        pl.col("chunk").first().alias("chunk"),
        (pl.col("pc_i").sum() / PC_UNIT).alias("haz_all"),
        (pl.col("len_i").sum() / LEN_UNIT).alias("len_all"),
        pl.col("day").n_unique().alias("adays_all"),
        pl.col("sess").n_unique().alias("nsess_all"),
        (pl.col("status") == 404).sum().alias("err404_all"),
        t.filter(page == "Submit Upgrade").max().alias("last_upg_t"),
        t.filter(page == "Submit Downgrade").max().alias("last_dng_t"),
        t.filter(page == "Downgrade").max().alias("last_downgrade_page_t"),
        t.filter(page == "Thumbs Down").max().alias("last_td_t"),
        t.filter(page == "Settings").max().alias("last_settings_t"),
        t.filter(page == "Roll Advert").max().alias("last_ad_t"),
    ]
    for p in FEATURE_PAGES:
        aggs.append((page == p).sum().alias(f"c_{slug(p)}_all"))
    # gateway visits split by level
    for g in GATEWAYS:
        for lv, name in ((1, "paid"), (0, "free")):
            aggs.append(((page == g) & (pl.col("paid") == lv)).sum().alias(f"gw_{slug(g)}_{name}_all"))
    for W in WINDOWS:
        m = t >= T - W * DAY
        aggs += [
            m.sum().alias(f"n_{W}"),
            (pl.col("pc_i").filter(m).sum() / PC_UNIT).alias(f"haz_{W}"),
            (pl.col("len_i").filter(m).sum() / LEN_UNIT).alias(f"len_{W}"),
            pl.col("sess").filter(m).n_unique().alias(f"nsess_{W}"),
            pl.col("paid").filter(m).mean().alias(f"paid_frac_{W}"),
        ]
        if W > 1:
            aggs.append(pl.col("day").filter(m).n_unique().alias(f"adays_{W}"))
        for p in FEATURE_PAGES:
            if p == "Cancel":
                continue
            aggs.append(((page == p) & m).sum().alias(f"c_{slug(p)}_{W}"))
    f = e.group_by("uid").agg(aggs)

    # ---------------- session level ----------------
    s = e.group_by(["uid", "sess"]).agg(
        t.min().alias("s_start"), t.max().alias("s_end"), pl.len().alias("s_n"),
        (page == "NextSong").sum().alias("s_songs"),
        pl.col("paid").first().alias("s_paid"), pl.col("paid").last().alias("s_paid_last"),
        (pl.col("pc_i").sum() / PC_UNIT).alias("s_pc"), pl.col("chunk").first().alias("chunk"),
    ).sort(["uid", "s_start"])
    f = f.join(session_model_features(s, f, T), on="uid", how="left")
    s = s.with_columns(
        (pl.col("s_start") - pl.col("s_end").shift(1).over("uid")).alias("gap"),
        (pl.col("s_end") - pl.col("s_start")).alias("s_dur"),
    )
    sa = s.group_by("uid").agg(
        pl.col("s_n").mean().alias("sess_len_mean"),
        pl.col("s_n").median().alias("sess_len_med"),
        pl.col("s_n").max().alias("sess_len_max"),
        pl.col("s_n").std().alias("sess_len_std"),
        pl.col("s_dur").mean().alias("sess_dur_mean"),
        pl.col("s_songs").mean().alias("sess_songs_mean"),
        (pl.col("gap") / 3600).mean().alias("gap_mean_h"),
        (pl.col("gap") / 3600).median().alias("gap_med_h"),
        (pl.col("gap") / 3600).std().alias("gap_std_h"),
        (pl.col("gap") / 3600).max().alias("gap_max_h"),
        (pl.col("gap") / 3600).last().alias("gap_last_h"),
        pl.col("s_n").last().alias("sess_last_len"),
        pl.col("s_start").last().alias("last_sess_start"),
        (pl.col("gap") / 3600).filter(pl.col("s_start") >= T - 14 * DAY).mean().alias("gap_mean_h_14"),
        pl.col("s_n").filter(pl.col("s_start") >= T - 14 * DAY).mean().alias("sess_len_mean_14"),
    )
    f = f.join(sa, on="uid", how="left")

    # ---------------- derived ----------------
    f = f.join(us.select(["uid", "male", "reg_t", "state", "os", "browser", "is_test"]), on="uid", how="left")
    obs_days = ((pl.lit(T) - pl.max_horizontal(pl.col("first_t"), pl.lit(DATA_START))) / DAY).clip(lower_bound=1.0)
    f = f.with_columns(obs_days.alias("obs_days"))
    od = pl.col("obs_days")
    derived = [
        ((T - pl.col("last_t")) / DAY).alias("dsl"),
        ((T - pl.col("last_song_t")) / DAY).alias("dsl_song"),
        ((T - pl.col("last_sess_start")) / DAY).alias("ds_last_sess"),
        ((T - pl.col("first_t")) / DAY).alias("ds_first"),
        ((T - pl.col("reg_t")) / DAY).alias("tenure"),
        ((pl.col("first_t") - pl.col("reg_t")) / DAY).alias("reg_to_first"),
        ((T - pl.col("last_upg_t")) / DAY).alias("ds_upg"),
        ((T - pl.col("last_dng_t")) / DAY).alias("ds_dng"),
        ((T - pl.max_horizontal(pl.col("last_upg_t").fill_null(0), pl.col("last_dng_t").fill_null(0))) / DAY).alias("ds_level_change"),
        ((T - pl.col("last_downgrade_page_t")) / DAY).alias("ds_downgrade_page"),
        ((T - pl.col("last_td_t")) / DAY).alias("ds_td"),
        ((T - pl.col("last_settings_t")) / DAY).alias("ds_settings"),
        ((T - pl.col("last_ad_t")) / DAY).alias("ds_ad"),
        (pl.col("n_all") / od).alias("r_n_all"),
        (pl.col("haz_all") / od).alias("r_haz_all"),
        (pl.col("len_all") / od).alias("r_len_all"),
        (pl.col("adays_all") / od).alias("r_adays_all"),
        (pl.col("nsess_all") / od).alias("r_nsess_all"),
        (pl.col("n_all") / pl.col("nsess_all")).alias("ev_per_sess_all"),
        (pl.col("c_thumbs_down_all") / (pl.col("c_thumbs_up_all") + pl.col("c_thumbs_down_all") + 1)).alias("td_share_all"),
        (pl.col("c_roll_advert_all") / (pl.col("c_nextsong_all") + 1)).alias("ads_per_song_all"),
        (pl.col("c_thumbs_down_all") / (pl.col("c_nextsong_all") + 1)).alias("td_per_song_all"),
        (pl.col("c_downgrade_all") / (pl.col("c_nextsong_all") + 1)).alias("dg_per_song_all"),
        (pl.col("c_settings_all") / (pl.col("n_all") + 1)).alias("settings_per_ev_all"),
        (pl.col("c_error_all") / (pl.col("n_all") + 1)).alias("err_per_ev_all"),
        (pl.col("c_help_all") / (pl.col("n_all") + 1)).alias("help_per_ev_all"),
        (pl.col("c_add_friend_all") / (pl.col("n_all") + 1)).alias("friend_per_ev_all"),
        (pl.col("c_add_to_playlist_all") / (pl.col("n_all") + 1)).alias("playlist_per_ev_all"),
        (pl.col("c_thumbs_up_all") / (pl.col("n_all") + 1)).alias("tu_per_ev_all"),
        (pl.col("c_upgrade_all") / (pl.col("n_all") + 1)).alias("upgrade_per_ev_all"),
        (pl.col("haz_all") / (pl.col("n_all") + 1)).alias("haz_per_ev_all"),
    ]
    for W in WINDOWS:
        derived += [
            (pl.col(f"haz_{W}") / W).alias(f"r_haz_{W}"),
            (pl.col(f"n_{W}") / W).alias(f"r_n_{W}"),
            (pl.col(f"n_{W}") / (pl.col("n_all") / od * min(W, 50) + 1)).alias(f"trend_n_{W}"),
            (pl.col(f"haz_{W}") / (pl.col("haz_all") / od * min(W, 50) + 1e-6)).alias(f"trend_haz_{W}"),
        ]
    f = f.with_columns(derived)
    # physics-style expected churn probability over 10 days from per-day hazard estimates
    f = f.with_columns(
        [(1 - (-10 * pl.col(f"r_haz_{W}")).exp()).alias(f"pchurn_{W}") for W in (7, 14, 28)]
        + [(1 - (-10 * pl.col("r_haz_all")).exp()).alias("pchurn_all")]
        + [((pl.col(f"n_{W}") > 0)).cast(pl.Int8).alias(f"active_{W}") for W in (1, 3, 7)]
    )
    # weekday of cutoff (test cutoff is a Tuesday)
    f = f.with_columns(
        pl.lit(T).alias("T"),
        pl.lit(datetime.fromtimestamp(T, tz=timezone.utc).weekday()).cast(pl.Int8).alias("cut_dow"),
    )
    f = f.drop(["last_t", "last_song_t", "last_sess_start", "first_t", "reg_t", "last_upg_t", "last_dng_t",
                "last_downgrade_page_t", "last_td_t", "last_settings_t", "last_ad_t"])
    return f


def _group_stats(df: pl.DataFrame, keys: list, aggs: dict) -> pl.DataFrame:
    """Deterministic aggregation for a few large groups (numpy over the frame's row order).

    polars' multi-threaded group_by merges partial float sums in a run-dependent order, which changes the last
    bits of means between runs; these population-level constants must be bit-for-bit reproducible."""
    keyvals = [df[k].to_numpy() for k in keys]
    rows = []
    for key in df.select(keys).unique().sort(keys).rows():
        m = np.ones(df.height, dtype=bool)
        for kv, v in zip(keyvals, key):
            m &= kv == v
        row = dict(zip(keys, key))
        for name, (col, fn) in aggs.items():
            row[name] = float(fn(df[col].to_numpy()[m].astype(np.float64)))
        rows.append(row)
    schema = {**{k: df.schema[k] for k in keys}, **{name: pl.Float64 for name in aggs}}
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows).with_columns([pl.col(c).cast(t) for c, t in schema.items()])


def session_model_features(s: pl.DataFrame, f: pl.DataFrame, T: int) -> pl.DataFrame:
    """Features derived from the simulator's generative structure.

    Users only differ by their session rate; per-session churn hazard depends on
    (chunk, level). So the expected hazard is session_rate x h(chunk, level).
    """
    # population per-session hazard and length by chunk x level (sessions with a constant level)
    hs = _group_stats(s.filter(pl.col("s_paid") == pl.col("s_paid_last")), ["chunk", "s_paid"],
                      {"h": ("s_pc", np.mean), "slen": ("s_n", np.mean)})
    h_paid = hs.filter(pl.col("s_paid") == 1).select(["chunk", pl.col("h").alias("h_paid"), pl.col("slen").alias("slen_paid")])
    h_free = hs.filter(pl.col("s_paid") == 0).select(["chunk", pl.col("h").alias("h_free"), pl.col("slen").alias("slen_free")])

    first_t = s.group_by("uid").agg(pl.col("s_start").min().alias("u_first"))
    od = ((pl.lit(T) - pl.max_horizontal(pl.col("u_first"), pl.lit(DATA_START))) / DAY).clip(lower_bound=0.5)
    aggs = []
    for W in (3, 7, 14, 28, None):
        m = pl.col("s_start") >= T - W * DAY if W else pl.lit(True)
        tag = W if W else "all"
        aggs += [
            (m & (pl.col("s_paid") == 1)).sum().alias(f"ns_paid_{tag}"),
            (m & (pl.col("s_paid") == 0)).sum().alias(f"ns_free_{tag}"),
        ]
    u = s.group_by("uid").agg(aggs).join(first_t, on="uid")
    u = u.join(f.select(["uid", "chunk", "paid_now"]), on="uid").join(h_paid, on="chunk", how="left").join(h_free, on="chunk", how="left")
    u = u.with_columns(od.alias("_od")).sort("uid")
    h_now = pl.when(pl.col("paid_now") == 1).then(pl.col("h_paid")).otherwise(pl.col("h_free"))
    out = [h_now.alias("h_now"), pl.col("h_paid"), pl.col("h_free"), (pl.col("h_paid") / pl.col("h_free")).alias("h_ratio")]
    for W in (3, 7, 14, 28, None):
        tag = W if W else "all"
        span = pl.min_horizontal(pl.col("_od"), pl.lit(float(W))) if W else pl.col("_od")
        ns = pl.col(f"ns_paid_{tag}") + pl.col(f"ns_free_{tag}")
        eh = (pl.col(f"ns_paid_{tag}") * pl.col("h_paid") + pl.col(f"ns_free_{tag}") * pl.col("h_free")) / span
        out += [
            (ns / span).alias(f"srate_{tag}"),
            eh.alias(f"eh_{tag}"),
            (ns / span * h_now).alias(f"ehnow_{tag}"),
            (1 - (-10 * ns / span * h_now).exp()).alias(f"p_ehnow_{tag}"),
            (pl.col(f"ns_paid_{tag}") / (ns + 1e-9)).alias(f"paid_sess_frac_{tag}"),
        ]
    u = u.with_columns(out)

    # Gamma-Poisson posterior for the session rate (per day), prior fitted per chunk
    lam = pl.col("srate_all")
    pri = _group_stats(u.filter(pl.col("_od") >= 14).with_columns(lam.alias("_lam"), (lam / pl.col("_od")).alias("_noise")),
                       ["chunk"], {"pm": ("_lam", np.mean), "pv": ("_lam", lambda x: np.var(x, ddof=1)),
                                   "noise": ("_noise", np.mean)})
    pri = pri.with_columns((pl.col("pv") - pl.col("noise")).clip(lower_bound=1e-4).alias("tv"))
    pri = pri.with_columns((pl.col("pm") ** 2 / pl.col("tv")).alias("ga"), (pl.col("pm") / pl.col("tv")).alias("gb"))
    u = u.join(pri.select(["chunk", "ga", "gb"]), on="chunk", how="left")
    shape = pl.col("ga") + pl.col("ns_paid_all") + pl.col("ns_free_all")
    rate = pl.col("gb") + pl.col("_od")
    u = u.with_columns(
        (shape / rate).alias("srate_bayes"),
        (1 - (rate / (rate + 10 * pl.col("h_now"))) ** shape).alias("p_bayes"),
        (1 - (rate / (rate + 10.0)) ** shape).alias("p_active_bayes"),
        (1 - (rate / (rate + 10 * pl.col("eh_all") / (pl.col("srate_all") + 1e-9))) ** shape).alias("p_bayes_mix"),
    )
    u = u.with_columns((pl.col("p_bayes") / pl.col("p_active_bayes")).alias("p_bayes_cond"),
                       (pl.col("p_bayes_mix") / pl.col("p_active_bayes")).alias("p_bayes_mix_cond"))

    # exact expectation over future sessions with a 2-state (free/paid) level Markov chain
    cp = chain_params(s)
    u = chain_predict(u, cp, shape_col=shape, rate_col=rate, horizon=10.0, tag="")
    # same but using only the last 28 days of history for the rate posterior
    u = chain_predict(u, cp, shape_col=pl.col("ga") + pl.col("ns_paid_28") + pl.col("ns_free_28"),
                      rate_col=pl.col("gb") + pl.min_horizontal(pl.col("_od"), pl.lit(28.0)), horizon=10.0, tag="_28")
    keep = [c for c in u.columns if c not in ("chunk", "paid_now", "u_first", "_od", "ga", "gb")]
    return u.select(keep)


def chain_params(s: pl.DataFrame) -> dict:
    """Per chunk: per-session cancel hazard by starting level and level switch probabilities."""
    g = _group_stats(s.with_columns((pl.col("s_paid_last") != pl.col("s_paid")).alias("_sw")), ["chunk", "s_paid"],
                     {"h": ("s_pc", np.mean), "sw": ("_sw", np.mean)})
    cp = {}
    for c in range(4):
        r = g.filter(pl.col("chunk") == c)
        hf = r.filter(pl.col("s_paid") == 0)["h"].to_list()
        hp = r.filter(pl.col("s_paid") == 1)["h"].to_list()
        sf = r.filter(pl.col("s_paid") == 0)["sw"].to_list()
        sp = r.filter(pl.col("s_paid") == 1)["sw"].to_list()
        cp[c] = (hf[0] if hf else 0.0, hp[0] if hp else 0.0, sf[0] if sf else 0.0, sp[0] if sp else 0.0)
    return cp


def _survival_table(hf, hp, up, dn, nmax):
    """S[L0, n] = P(survive n sessions | start level L0) for the 2-state level chain."""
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


def chain_predict(u: pl.DataFrame, cp: dict, shape_col, rate_col, horizon=10.0, tag="", nmax=250) -> pl.DataFrame:
    from scipy.special import gammaln
    tmp = u.select(pl.col("chunk"), pl.col("paid_now"), shape_col.alias("_sh"), rate_col.alias("_rt"))
    chunk = tmp["chunk"].to_numpy()
    L0 = tmp["paid_now"].to_numpy().astype(int)
    sh = tmp["_sh"].to_numpy().astype(float)
    rt = tmp["_rt"].to_numpy().astype(float)
    p = rt / (rt + horizon)
    n = np.arange(nmax + 1)
    logpn = (gammaln(sh[:, None] + n[None, :]) - gammaln(sh)[:, None] - gammaln(n + 1)[None, :]
             + sh[:, None] * np.log(p)[:, None] + n[None, :] * np.log1p(-p)[:, None])
    pn = np.exp(logpn)
    surv = np.zeros(len(u))
    for c in range(4):
        m = chunk == c
        if not m.any():
            continue
        S = _survival_table(*cp[c], nmax)
        surv[m] = (pn[m] * S[L0[m]]).sum(axis=1)
    p_act = 1 - p ** sh
    p_churn = 1 - surv
    return u.with_columns(
        pl.Series(f"p_chain{tag}", p_churn),
        pl.Series(f"p_chain_cond{tag}", p_churn / np.clip(p_act, 1e-9, None)),
        pl.Series(f"p_act_chain{tag}", p_act),
    )


def build_dataset(ev, us, cutoffs, horizon_days=10, active_only=True, S=None):
    """Stack feature rows + labels for several cutoffs."""
    out = []
    for T in cutoffs:
        f = features_at(ev, us, T, S)
        if T + horizon_days * DAY <= TEST_CUTOFF:
            lab = labels_at(ev, T, horizon_days)
            f = f.join(lab, on="uid", how="left", maintain_order="left").with_columns(
                pl.col("y").fill_null(0).cast(pl.Int8),
                (pl.col("n_future").fill_null(0) > 0).cast(pl.Int8).alias("active_fut"),
            )
            if active_only:
                f = f.filter(pl.col("active_fut") == 1)
        out.append(f)
    return pl.concat(out, how="diagonal_relaxed")
