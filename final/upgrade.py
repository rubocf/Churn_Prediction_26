"""Index-free experiments with waiting-time exposure and the last observed page.

Run after final/build.py. Forecasts are evaluated at historical cutoffs before
exporting any binary predictions. Kaggle scores are not an input.
"""

import argparse
import csv
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.model_selection import GroupKFold

from data import ROOT, WORK
from evalh import EVAL_FROM, ba_at, evaluate, eval_weights, fit_s0, latest_runs, q_from_r, rule_threshold
from features import DATA_START, TEST_CUTOFF
from prep import ANON_USER, PAGES
from theory import DAY, WEEKDAY_W, effective_horizon, gamma_prior, p_ongoing

OUT = ROOT / "submissions" / "upgrade"
RUN_COLUMNS = [f"p_run{k}" for k in range(4)]
BASE_COLS = ["uid", "T", "run", *RUN_COLUMNS, "th_N", "th_E", "paid_now", "dsl",
             "pc_k0", "pc_k1", "pc_k2", "pc_k3", "pa_k0", "pa_k1", "pa_k2", "pa_k3"]
AGE_BINS = np.array([45, 105, 165, 225, 300, 450, 720, 1200, 2100, 3600, 7200])
AGES = np.r_[AGE_BINS[0] // 2, (AGE_BINS[1:] + AGE_BINS[:-1]) // 2]
EVENT_STATES = 4 * 2 * len(PAGES) * 2


@dataclass(frozen=True)
class Model:
    clock: str = "calendar"
    prior: str = "gamma"
    strength: float = 1.0
    dispersion: float = 1.0
    ongoing: str = "recency"
    horizon: str = "standard"


MODELS = {
    "waiting_gamma": Model("waiting"),
    "waiting_shrunk": Model("waiting", strength=2.5),
    "waiting_lognormal": Model("waiting", "lognormal"),
    "waiting_mixture": Model("waiting", "mixture"),
    "weekday_waiting": Model("weekday", strength=2.0),
    "weekday_lognormal": Model("weekday", "lognormal"),
    "renewal_tempered": Model("weekday", strength=1.5, dispersion=1.6),
    "page_remaining": Model(ongoing="page"),
    "page_waiting": Model("waiting", strength=2.0, ongoing="page"),
    "page_lognormal": Model("waiting", "lognormal", ongoing="page"),
    "page_mixture": Model("weekday", "mixture", ongoing="page"),
    "page_renewal": Model("weekday", strength=1.5, dispersion=1.6, ongoing="page"),
    "page_holiday": Model("weekday", strength=2.0, ongoing="page", horizon="holiday"),
}


def run_matrix(df):
    return df.select(RUN_COLUMNS).to_numpy()


def clock(t):
    """Integrate the observed weekday activity profile up to event time t."""
    days = (t - DATA_START) / DAY
    whole = np.floor(days).astype(int)
    elapsed_weeks, weekday = np.divmod(whole, 7)
    return elapsed_weeks * WEEKDAY_W.sum() + np.r_[0, WEEKDAY_W.cumsum()][weekday] + (
        days - whole) * WEEKDAY_W[weekday]


def event_history():
    """Build event summaries using only timestamps, page and session columns."""
    path = WORK / "upgrade_events.parquet"
    if path.exists():
        return pl.read_parquet(path)
    ev = pl.read_parquet(WORK / "events.parquet", columns=["uid", "t", "sess", "item", "page", "paid", "length"])
    ev = ev.sort("uid", "t", "sess", "item")
    keys = ["uid", "sess"]
    ev = ev.with_columns(
        pl.col("t").shift().over(keys).alias("prior_t"),
        pl.col("t").shift(-1).over(keys).alias("next_t"),
        pl.col("t").shift(-1).over("uid").alias("next_user_t"),
        pl.col("t").last().over(keys).alias("end_t"),
        pl.col("paid").last().over(keys).alias("end_paid"),
        (pl.col("page") == "Cancellation Confirmation").any().over(keys).alias("cancelled"),
        pl.when(pl.col("page") == "NextSong").then(pl.col("t") + pl.col("length").cast(pl.Int64))
        .otherwise(None).forward_fill().over(keys).fill_null(0).alias("song_end"),
        pl.col("page").to_physical().cast(pl.Int16).alias("page_id"),
    ).drop("item", "page", "length")
    ev = ev.with_columns(
        ((pl.col("t") - pl.col("prior_t").fill_null(pl.col("t"))) / DAY).alias("duration"),
        pl.Series("weekday_duration", clock(ev["t"].to_numpy()) - clock(ev["prior_t"].fill_null(ev["t"]).to_numpy())),
    )
    ev.write_parquet(path)
    return ev


def exposure(df, events, cutoff):
    observed = events.filter(pl.col("t") < cutoff)
    agg = observed.group_by("uid").agg(
        pl.col("duration").sum().alias("duration"), pl.col("weekday_duration").sum().alias("weekday_duration"),
        pl.col("page_id").last().alias("page_id"), pl.col("song_end").last().alias("song_end"),
    )
    return df.join(agg, on="uid", how="left", maintain_order="left")


def page_states(run, paid, page, playing):
    return ((run.astype(int) * 2 + paid) * len(PAGES) + page) * 2 + playing


def ongoing_table(events, runs, cutoff):
    """Estimate remaining session outcomes from completed historical sessions.

    At each candidate age, retain events with no subsequent event by that age.
    Outcomes are session ended, still running then free/paid, or still running
    then cancelled. Pool sparse states across runs with the same page and level.
    """
    history = events.filter(
        (pl.col("t") >= cutoff - 17 * DAY) & (pl.col("end_t") < cutoff - 6 * 3600)
        & (pl.col("next_t").is_null() | (pl.col("next_t") - pl.col("t") >= AGES[0]))
    ).select("uid", "t", "next_t", "next_user_t", "paid", "page_id", "song_end", "cancelled", "end_paid")
    history = history.join(runs, on="uid", how="inner")
    t = history["t"].to_numpy()
    nt = history["next_user_t"].fill_null(cutoff).to_numpy()
    song = history["song_end"].to_numpy()
    ongoing = history["next_t"].is_not_null().to_numpy()
    outcome = np.where(ongoing, np.where(history["cancelled"].to_numpy(), 3,
                                        1 + history["end_paid"].to_numpy()), 0)
    run, paid, page = (history[key].to_numpy() for key in ("run", "paid", "page_id"))
    result = np.empty((len(AGES), EVENT_STATES, 4))
    for i, age in enumerate(AGES):
        ok = nt > t + age
        state = page_states(run[ok], paid[ok], page[ok], song[ok] > t[ok] + age)
        count = np.bincount(state * 4 + outcome[ok], minlength=EVENT_STATES * 4).reshape(4, -1, 4)
        pool = count.sum(axis=0).astype(float)
        pool += [3.0, 0.1, 0.1, 0.005]
        pool /= pool.sum(axis=-1, keepdims=True)
        count = count + 40 * pool[None, :, :]
        result[i] = (count / count.sum(axis=-1, keepdims=True)).reshape(EVENT_STATES, 4)
    return result


def completed_session_params(sessions, runs, cutoff):
    history = sessions.filter(pl.col("end_t") < cutoff).join(runs, on="uid", how="inner")
    counts = history.group_by("run", "start_paid", "outcome").len()
    n = np.zeros((4, 2, 3))
    n[counts["run"].to_numpy(), counts["start_paid"].to_numpy(), counts["outcome"].to_numpy()] = counts["len"].to_numpy()
    n += 0.5
    return n[:, :, :2] / n.sum(axis=-1, keepdims=True)


def gamma_predict(n, e, horizon, matrix, a, b, dispersion):
    """E[M**N] and P(N=0) from the negative-binomial generating function."""
    shape, rate = a + n / dispersion, b + e / dispersion
    values = np.linalg.eigvals(matrix).real
    ratio = horizon / rate
    f = np.exp(-shape[:, None] * np.log1p(ratio[:, None] * (1 - values)))
    return matrix_function(matrix, values, f), np.exp(-shape * np.log1p(ratio))


def matrix_function(matrix, values, f):
    """Row sums of f(M) for a two-state substochastic transition matrix."""
    slope = (f[:, 1] - f[:, 0]) / (values[1] - values[0])
    return f[:, :1] + slope[:, None] * (matrix.sum(axis=1) - values[0])


def grid_predict(n, e, horizon, matrix, family, dead_time):
    grid = np.exp(np.linspace(-5.3, 2.8, 84))
    ll = np.log(grid)[None, :] * n[:, None] - e[:, None] * grid
    mean_rate = (n.sum() + 1) / (e.sum() + 1)
    mu = np.log(mean_rate) - 0.3
    prior = np.exp(-0.5 * ((np.log(grid) - mu) / 0.85) ** 2)
    prior /= prior.sum()
    if family == "mixture":
        # Smooth empirical Bayes fit to the observed distribution of counts.
        background = prior.copy()
        for _ in range(12):
            target = ll + np.log(prior.clip(1e-100))
            post = np.exp(target - logsumexp(target, axis=1, keepdims=True))
            prior = (post.sum(axis=0) + 100 * background) / (len(n) + 100)
    posterior = ll + np.log(prior.clip(1e-100))
    posterior = np.exp(posterior - logsumexp(posterior, axis=1, keepdims=True))
    rate = grid / (1 + dead_time * grid)
    values = np.linalg.eigvals(matrix).real
    f = posterior @ np.exp(-horizon * rate[:, None] * (1 - values))
    return matrix_function(matrix, values, f), posterior @ np.exp(-horizon * rate)


def predict_cutoff(df, states, matrix, cutoff, model):
    n, e, paid, run = [df[c].to_numpy() for c in ("th_N", "th_E", "paid_now", "run")]
    h = effective_horizon(cutoff, DATA_START)
    duration = df["duration"].to_numpy()
    if model.clock == "waiting":
        e = np.maximum(e - duration - n * 0.021, 0.25)
    elif model.clock == "weekday":
        e = np.maximum(clock(cutoff) - clock(cutoff - e * DAY) - df["weekday_duration"].to_numpy() - n * 0.021, 0.25)
        h = clock(cutoff + 10 * DAY) - clock(cutoff)
    if model.horizon == "holiday" and cutoff > TEST_CUTOFF:
        h -= 0.40  # Sensitivity to a Thanksgiving traffic dip.
    age = df["dsl"].to_numpy() * DAY
    on = p_ongoing(age / 60)
    page, song = df["page_id"].to_numpy(), df["song_end"].to_numpy()
    age_bin = np.searchsorted(AGE_BINS, age)
    pc, pa = np.empty((len(n), 4)), np.empty((len(n), 4))
    row = np.arange(len(n))
    for k in range(4):
        mk = run == k
        transition = matrix[k]
        dead_time = (duration[mk].sum() / np.maximum(n[mk].sum(), 1) + 0.021) if model.clock != "calendar" else 0
        if model.prior == "gamma":
            a, b = gamma_prior(n[mk], e[mk])
            future_h = h / (1 + dead_time * (a + n) / (b + e))
            survival, p_zero = gamma_predict(n, e, future_h, transition, a * model.strength,
                                              b * model.strength, model.dispersion)
        else:
            survival, p_zero = grid_predict(n, e, h, transition, model.prior, dead_time)
        off = survival[row, paid]
        if model.ongoing == "page":
            kinds = page_states(np.full(len(n), k), paid, page, song > cutoff)
            state = states[np.minimum(age_bin, len(AGES) - 1), kinds].copy()
            state[age_bin == len(AGES)] = [1, 0, 0, 0]
            pc[:, k] = 1 - (state[:, 0] * off + (state[:, 1:3] * survival).sum(axis=1))
            pa[:, k] = 1 - state[:, 0] * p_zero
        else:
            extra = (transition[paid] * survival).sum(axis=1)
            pc[:, k] = 1 - ((1 - on) * off + on * extra)
            pa[:, k] = 1 - (1 - on) * p_zero
    return pc, pa


def forecast(frame):
    path = WORK / "upgrade_forecasts.parquet"
    if path.exists():
        saved = pl.read_parquet(path)
        if saved.select("uid", "T").equals(frame.select("uid", "T")):
            return saved.drop("uid", "T")
    events = event_history()
    sessions = events.group_by("uid", "sess").agg(
        pl.col("end_t").first(), pl.col("paid").first().alias("start_paid"),
        pl.when(pl.col("cancelled").first()).then(2).otherwise(pl.col("end_paid").first()).alias("outcome"),
    ).drop("sess")
    recovered = pl.read_parquet(WORK / "runs_by_cutoff.parquet", columns=["T", "uid", "run"])
    output = []
    for period in frame.partition_by("T", maintain_order=True):
        t = period["T"][0]
        r = recovered.filter(pl.col("T") == t).select("uid", "run")
        d = exposure(period, events, t)
        matrix = completed_session_params(sessions, r, t)
        states = ongoing_table(events, r, t)
        results = {}
        for name, options in MODELS.items():
            pc, pa = predict_cutoff(d, states, matrix, t, options)
            for k in range(4):
                results[f"{name}_pc{k}"] = pc[:, k]
                results[f"{name}_pa{k}"] = pa[:, k]
        # Reproduce the original soft/hard ensemble with the same fast matrix calculation.
        n, e, paid, run = [period[c].to_numpy() for c in ("th_N", "th_E", "paid_now", "run")]
        on = p_ongoing(period["dsl"].to_numpy() * 1440)
        h = effective_horizon(t, DATA_START)
        mix = run_matrix(period)
        hard = np.eye(4)[run]
        logits = []
        from theory2 import chain_params
        old = chain_params(t)
        for strength in (1, 2, 4):
            pc, pa = np.empty((len(n), 4)), np.empty((len(n), 4))
            for k, (hf, hp, up, down) in old.items():
                # theory2's moment estimator uses a 1e-4 variance floor.
                from theory2 import gamma_prior_mm
                a, b = gamma_prior_mm(n[run == k], e[run == k])
                m = np.array([[(1 - hf) * (1 - up), (1 - hf) * up],
                              [(1 - hp) * down, (1 - hp) * (1 - down)]])
                sv, pz = gamma_predict(n, e, h, m, a * strength, b * strength, 1)
                pc[:, k] = 1 - ((1 - on) * sv[np.arange(len(n)), paid] + on * (m[paid] * sv).sum(1))
                pa[:, k] = 1 - (1 - on) * pz
            for assignment in (mix, hard):
                logits.append(logit(np.sum(assignment * pc, axis=1) / np.sum(assignment * pa, axis=1)))
        results["baseline"] = expit(np.mean(logits, axis=0))
        output.append(period.select("uid", "T").hstack(pl.DataFrame(results)))
        print(f"Forecasted {t} for {len(period)} subscribers", flush=True)
    saved = pl.concat(output)
    saved.write_parquet(path)
    return saved.drop("uid", "T")


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def inputs():
    train = pl.read_parquet(WORK / "train.parquet", columns=BASE_COLS + ["y", "active_fut"])
    cut = pl.read_parquet(WORK / "cut.parquet", columns=BASE_COLS + ["is_test"])
    return train.sort("T", "uid"), cut.sort("uid")


def write_candidate(name, uid, flags):
    example = pl.read_csv(ROOT / "example_submission.csv").select("id")
    predictions = pl.DataFrame({"id": uid, "target": flags.astype(int)})
    submission = example.join(predictions, on="id", how="left", validate="1:1", maintain_order="left")
    submission = submission.with_columns(
        pl.when(pl.col("id") == int(ANON_USER)).then(0).otherwise(pl.col("target")).alias("target")
    )
    assert submission.height == example.height == 2904
    assert submission["target"].null_count() == 0 and submission["target"].n_unique() == 2
    OUT.mkdir(exist_ok=True, parents=True)
    submission.write_csv(OUT / f"{name}.csv")
    return submission["target"].to_numpy()


def residual_fit(p, X, y, train, predict, penalty):
    z = logit(p)
    x, s, label = X[train], z[train], y[train]
    reg = np.full(X.shape[1], penalty)
    reg[0] = 0.1 * penalty

    def objective(beta):
        score = s + x @ beta
        loss = np.logaddexp(0, score).sum() - label @ score + 0.5 * (reg * beta) @ beta
        gradient = x.T @ (expit(score) - label) + reg * beta
        return loss, gradient

    fit = minimize(objective, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    return expit(z[predict] + X[predict] @ fit.x)


def calibrated(train, test, r, rt, expanded):
    """Cross-fit the small calibration layer by user and then refit it for test."""
    both = pl.concat([train.select("uid", "paid_now", "dsl", *RUN_COLUMNS),
                      test.select("uid", "paid_now", "dsl", *RUN_COLUMNS)])
    prob = np.r_[r, rt]
    y = train["y"].to_numpy()
    run = run_matrix(both)[:, 1:]
    paid = both["paid_now"].to_numpy()
    z = (logit(prob) + 3) / 2
    idle = np.log1p(both["dsl"].to_numpy()) / 2
    parts = [np.ones(len(both)), paid, z, run, run * paid[:, None]]
    if expanded:
        parts += [idle, idle * paid, run * idle[:, None], run * z[:, None]]
    X = np.column_stack(parts)
    fitted = np.empty(len(train))
    for fit, hold in GroupKFold(n_splits=5).split(X[:len(train)], y, groups=train["uid"].to_numpy()):
        fitted[hold] = residual_fit(prob, X, y, fit, hold, 150)
    pred = residual_fit(prob, X, y, np.arange(len(train)), np.arange(len(train), len(both)), 150)
    return fitted, pred


def logit_blend(predictions, weights):
    return expit(sum(w * logit(p) for w, p in zip(weights, predictions, strict=True)) / sum(weights))


def validation_metrics(train, r, q, weights, multiplier):
    t, y = train["T"].to_numpy(), train["y"].to_numpy()
    rows = []
    for cutoff in np.unique(t[t >= EVAL_FROM]):
        m = t == cutoff
        threshold = rule_threshold(q[m], r[m]) * multiplier
        rows.append(ba_at(y[m], q[m] >= threshold, weights[m]))
    return np.mean(rows), np.mean(rows[:12]), np.mean(rows[12:])


def compare(train, cut, predictions, limit, export, with_activity, refine_hybrid, threshold_sensitivity):
    test_mask = cut["is_test"].to_numpy() == 1
    active = np.r_[train["active_fut"].to_numpy() == 1, np.zeros(cut.height, dtype=bool)]
    at_test = np.r_[np.zeros(train.height, dtype=bool), test_mask]
    tr = train.filter(pl.Series(active[:train.height]))
    te = cut.filter(pl.Series(test_mask))
    run = run_matrix(pl.concat([train.select(RUN_COLUMNS), cut.select(RUN_COLUMNS)]))
    pv, pt = run[active], run[at_test]
    s0, _ = fit_s0(cut, n_boot=100, verbose=False)
    weights = eval_weights(tr, s0, latest_runs())
    rs = {"theory_ensemble": (predictions["baseline"].to_numpy()[active], predictions["baseline"].to_numpy()[at_test])}
    for name in MODELS:
        pc = predictions.select([f"{name}_pc{k}" for k in range(4)]).to_numpy()
        pa = predictions.select([f"{name}_pa{k}" for k in range(4)]).to_numpy()
        probability = (run * pc).sum(1) / (run * pa).sum(1)
        rs[name] = probability[active], probability[at_test]

    def blend(name, members, weights):
        rs[name] = tuple(logit_blend([rs[n][part] for n in members], weights) for part in range(2))

    blend("page_ensemble", ["page_remaining", "page_waiting", "page_renewal"], [1, 1, 1])
    blend("waiting_ensemble", ["waiting_shrunk", "weekday_waiting", "waiting_lognormal"], [1, 1, 1])
    blend("renewal_ensemble", ["renewal_tempered", "weekday_lognormal", "page_renewal"], [1, 1, 1])
    blend("mechanistic_ensemble", ["page_ensemble", "waiting_ensemble", "renewal_ensemble"], [2, 1, 1])
    blend("theory_page_blend", ["theory_ensemble", "page_ensemble"], [1, 1])
    blend("theory_waiting_blend", ["theory_ensemble", "waiting_ensemble"], [1, 1])
    blend("theory_renewal_blend", ["theory_ensemble", "renewal_ensemble"], [1, 1])
    blend("theory_mechanistic_blend", ["theory_ensemble", "mechanistic_ensemble"], [1, 1])

    for name, underlying, expanded in (
        ("page_calibrated", "page_ensemble", True),
        ("theory_calibrated", "theory_ensemble", True),
        ("mechanistic_calibrated", "mechanistic_ensemble", False),
        ("renewal_calibrated", "renewal_ensemble", False),
    ):
        oof, pred = calibrated(tr, te, *rs[underlying], expanded=expanded)
        rs[name] = tuple(logit_blend([base, fit], [3, 1]) for base, fit in zip(rs[underlying], (oof, pred)))

    fixed_thresholds = {}
    if with_activity or refine_hybrid or threshold_sensitivity:
        from activity_upgrade import activity_models

        rs.update(activity_models(tr, te, *rs["theory_mechanistic_blend"], refine_hybrid=refine_hybrid,
                                  hybrid_only=threshold_sensitivity))
        blend("activity_hybrid_blend", ["exposure_hybrid", "mechanistic_ensemble"], [1, 2])
        if threshold_sensitivity:
            for value in (0.975, 0.980, 0.985, 0.995, 1.000, 1.005):
                name = f"activity_threshold_{round(value * 1000):04d}"
                fixed_thresholds[name] = value
                rs[name] = rs["activity_hybrid_blend"]
        elif refine_hybrid:
            refinements = ["balanced", "dominant", "shallow", "regularized", "interactions", "user_weighted"]
            for name in refinements:
                blend(f"hybrid_{name}", [f"proxy_{name}", "activity_hybrid_blend", "mechanistic_ensemble"], [1, 3, 2])
            blend("hybrid_proxy_average", [f"proxy_{name}" for name in refinements], [1] * len(refinements))
            blend("hybrid_proxy_consensus", ["hybrid_proxy_average", "activity_hybrid_blend", "mechanistic_ensemble"], [1, 3, 2])
            blend("hybrid_proxy_waiting", ["hybrid_proxy_average", "activity_hybrid_blend", "waiting_ensemble"], [1, 4, 1])
            blend("hybrid_proxy_page", ["hybrid_proxy_average", "activity_hybrid_blend", "page_ensemble"], [1, 4, 1])
            blend("hybrid_proxy_renewal", ["hybrid_proxy_average", "activity_hybrid_blend", "renewal_ensemble"], [1, 4, 1])
            blend("hybrid_proxy_theory", ["hybrid_proxy_average", "activity_hybrid_blend", "theory_ensemble"], [1, 4, 1])
            blend("hybrid_proxy_shrunk", ["hybrid_proxy_average", "activity_hybrid_blend", "waiting_shrunk"], [1, 4, 1])
        else:
            blend("activity_theory_blend", ["exposure_survival", "theory_ensemble"], [1, 2])
            blend("activity_page_blend", ["exposure_survival", "page_ensemble"], [1, 2])

    baseline = pl.read_csv(ROOT / "submissions" / "final" / "ens_theory_x1.00.csv")["target"].to_numpy()
    existing = set()
    example = pl.read_csv(ROOT / "example_submission.csv")["id"].to_list()
    for path in (ROOT / "submissions").glob("**/*.csv"):
        if OUT in path.parents:
            continue
        old = pl.read_csv(path)
        if old.columns != ["id", "target"] or old["id"].to_list() != example:
            continue
        if all(x in [0, 1] for x in old["target"].to_list()):
            existing.add(np.packbits(old["target"].to_numpy().astype(bool)).tobytes())
    output_rows = []
    flags_by_name = {}
    for name, (r, rt) in rs.items():
        q = q_from_r(r, pv, s0)
        qt = q_from_r(rt, pt, s0)
        row = dict(model=name)
        rule = evaluate(tr, q, r, weights, quiet=True)
        row["weighted_auc"] = rule["wauc"]
        # Tune a single threshold multiplier on early validation windows, with
        # neighboring thresholds averaged to reduce sensitivity to individual labels.
        grid = np.array([fixed_thresholds[name]]) if name in fixed_thresholds else np.arange(0.94, 1.031, 0.01)
        scores = np.array([validation_metrics(tr, r, q, weights, c) for c in grid])
        if name in fixed_thresholds:
            j = 0
        elif name.startswith("hybrid_"):
            j = int(np.argmin(np.abs(grid - 0.99)))
        else:
            j = int(np.argmax(np.convolve(scores[:, 1], [0.25, 0.5, 0.25], mode="valid")) + 1)
        multiplier = round(float(grid[j]), 3)
        flag = qt >= qt.mean() * multiplier
        if name == "theory_ensemble":
            reproduced = dict(zip(te["uid"].to_list(), (qt >= qt.mean()).astype(int), strict=True))
            agreement = (np.array([reproduced.get(i, 0) for i in example]) == baseline).sum()
            print(f"Baseline reproduction at x1.00: {agreement}/2904 matching predictions", flush=True)
        row.update(multiplier=multiplier, validation_ba=scores[j, 0], early_ba=scores[j, 1],
                   late_ba=scores[j, 2], rule_ba=rule["ba_rule"], flagged=int(flag.sum()))
        row["ranking_score"] = 0.65 * row["validation_ba"] + 0.35 * row["late_ba"]
        flags_by_name[name] = flag
        output_rows.append(row)
    output_rows.sort(key=lambda row: row["ranking_score"], reverse=True)
    for row in output_rows:
        print(f"{row['model']:26} BA {row['validation_ba']:.5f} | late {row['late_ba']:.5f} | "
              f"wAUC {row['weighted_auc']:.5f} | threshold x{row['multiplier']:.3f} | {row['flagged']} flagged")
    if not export:
        return
    selected, prev = [], []
    uids = te["uid"].to_numpy()
    for row in output_rows:
        name = row["model"]
        flag = flags_by_name[name]
        if threshold_sensitivity:
            eligible = name in fixed_thresholds
        elif refine_hybrid:
            eligible = name.startswith("hybrid_") and name != "hybrid_proxy_average"
        elif with_activity:
            eligible = name.startswith(("exposure_", "activity_"))
        else:
            eligible = name != "theory_ensemble"
        if not eligible or any(np.array_equal(flag, existing_flag) for existing_flag in prev):
            continue
        by_uid = dict(zip(uids, flag, strict=True))
        aligned = np.array([by_uid.get(i, False) for i in example])
        key = np.packbits(aligned).tobytes()
        if key in existing:
            continue
        written = write_candidate(name, uids, flag)
        np.testing.assert_array_equal(written, aligned)
        row["changed_vs_public_best"] = int((written != baseline).sum())
        selected.append(name)
        prev.append(flag)
        if len(selected) >= limit:
            break
    with (OUT / "validation.csv").open("w", newline="") as file:
        fields = [*output_rows[0].keys()]
        if "changed_vs_public_best" not in fields:
            fields.append("changed_vs_public_best")
        writer = csv.DictWriter(file, fieldnames=[*fields, "exported"])
        writer.writeheader()
        writer.writerows({**row, "exported": int(row["model"] in selected)} for row in output_rows)
    print(f"Exported {len(selected)} distinct candidates: {', '.join(selected)}")
    if len(selected) < limit:
        raise RuntimeError(f"Requested {limit} distinct candidates but generated {len(selected)}")


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--benchmark-only", action="store_true")
    activity = parser.add_mutually_exclusive_group()
    activity.add_argument("--with-activity", action="store_true")
    activity.add_argument("--refine-hybrid", action="store_true")
    activity.add_argument("--threshold-sensitivity", action="store_true")
    args = parser.parse_args()
    if args.threshold_sensitivity:
        OUT = OUT / "thresholds"
    elif args.refine_hybrid:
        OUT = OUT / "hybrid"
    elif args.with_activity:
        OUT = OUT / "activity"
    train, cut = inputs()
    frame = pl.concat([train.select(BASE_COLS), cut.select(BASE_COLS)])
    predictions = forecast(frame)
    default_limit = 6 if args.threshold_sensitivity else 9 if args.refine_hybrid else 6 if args.with_activity else 14
    limit = args.limit if args.limit is not None else default_limit
    compare(train, cut, predictions, limit, export=not args.benchmark_only, with_activity=args.with_activity,
            refine_hybrid=args.refine_hybrid, threshold_sensitivity=args.threshold_sensitivity)


if __name__ == "__main__":
    main()
