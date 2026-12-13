"""Compare ensemble rankings near the balanced-accuracy decision boundary."""

import csv

import numpy as np
import polars as pl
from scipy.special import expit

import upgrade
from data import ROOT, WORK
from evalh import EVAL_FROM, ba_at, eval_weights, fit_s0, latest_runs, q_from_r, rule_threshold
from upgrade import logit

OUT = ROOT / "submissions" / "upgrade" / "boundary"


def main():
    train, cut = upgrade.inputs()
    saved = pl.read_parquet(WORK / "upgrade_forecasts.parquet")
    keys = pl.concat([train.select("uid", "T"), cut.select("uid", "T")])
    if not keys.equals(saved.select("uid", "T")):
        raise ValueError("Regenerate the forecast cache with final/upgrade.py.")
    active = np.r_[train["active_fut"].to_numpy().astype(bool), np.zeros(len(cut), bool)]
    test = np.r_[np.zeros(len(train), bool), cut["is_test"].to_numpy().astype(bool)]
    tr = train.filter(pl.Series(active[:len(train)]))
    te = cut.filter(pl.Series(test[len(train):]))
    p = upgrade.run_matrix(pl.concat([train.select(upgrade.RUN_COLUMNS), cut.select(upgrade.RUN_COLUMNS)]))
    val_p, test_p = p[active], p[test]
    s0, _ = fit_s0(cut, n_boot=100, verbose=False)
    w = eval_weights(tr, s0, latest_runs())
    time, y = tr["T"].to_numpy(), tr["y"].to_numpy()
    blocks = [np.flatnonzero(time == t) for t in np.unique(time[time >= EVAL_FROM])]
    base = saved["baseline"].to_numpy()
    base_q = q_from_r(base[active], val_p, s0)
    base_qt = q_from_r(base[test], test_p, s0)
    base_count = int((base_qt >= base_qt.mean()).sum())
    budgets = np.array([w[i][base_q[i] >= rule_threshold(base_q[i], base[active][i])].sum() for i in blocks])
    weight_total = np.array([w[i].sum() for i in blocks])
    base_logit = logit(base)
    scores = {}
    for variant in upgrade.MODELS:
        pc = saved.select([f"{variant}_pc{k}" for k in range(4)]).to_numpy()
        pa = saved.select([f"{variant}_pa{k}" for k in range(4)]).to_numpy()
        scores[variant] = logit((pc * p).sum(1) / (pa * p).sum(1))
    # Each member reflects a different exposure or ongoing-session assumption.
    candidates = (
        ("waiting_shrink", ["waiting_shrunk"], 0.35),
        ("waiting_lognormal", ["waiting_lognormal"], 0.3),
        ("weekday_lognormal", ["weekday_lognormal"], 0.3),
        ("waiting_mixture", ["waiting_mixture"], 0.3),
        ("page_remaining", ["page_remaining"], 0.5),
        ("page_waiting", ["page_waiting"], 0.3),
        ("page_mixture", ["page_mixture"], 0.3),
        ("page_holiday", ["page_holiday"], 0.4),
        ("renewal_tempered", ["renewal_tempered"], 0.35),
        ("renewal_page", ["page_renewal"], 0.3),
        ("renewal_average", ["renewal_tempered", "weekday_lognormal", "page_renewal"], 0.42),
        ("mixed_clock", ["page_remaining", "waiting_shrunk", "page_waiting", "weekday_lognormal"], 0.4),
        ("mixed_prior", ["waiting_shrunk", "page_lognormal", "page_mixture"], 0.5),
    )
    example = pl.read_csv(ROOT / "example_submission.csv")["id"].to_list()
    seen = set()
    for path in (ROOT / "submissions").glob("**/*.csv"):
        if OUT in path.parents:
            continue
        old = pl.read_csv(path)
        if (old.columns == ["id", "target"] and old["id"].to_list() == example
                and ((old["target"] == 0) | (old["target"] == 1)).all()):
            seen.add(np.packbits(old["target"].to_numpy().astype(bool)).tobytes())
    rows = []
    for label, members, fraction in candidates:
        fitted = expit((1 - fraction) * base_logit + fraction * np.mean([scores[m] for m in members], axis=0))
        q = q_from_r(fitted[active], val_p, s0)
        qt = q_from_r(fitted[test], test_p, s0)
        val_order = [i[np.argsort(-q[i], kind="stable")] for i in blocks]
        results = []
        for change in (-0.004, 0.0, 0.004):
            ba = []
            for i, order, budget in zip(blocks, val_order, budgets + change * weight_total, strict=True):
                k = max(1, np.searchsorted(np.cumsum(w[order]), budget) + 1)
                ba.append(ba_at(y[order], np.arange(len(i)) < k, w[order]))
            results.append((change, np.mean(ba), np.mean(ba[:12]), np.mean(ba[12:])))
        # Keep the ordinary rule in a plateau; change the prevalence target only
        # where earlier validation rewards the change by at least 0.00015 BA.
        choice = max(results, key=lambda a: a[2] - 0.00015 * (a[0] != 0))
        change, val, early, late = choice
        chosen = base_count + round(change * len(qt))
        flag = np.zeros(len(qt), dtype=bool)
        flag[np.argsort(-qt, kind="stable")[:chosen]] = True
        row = dict(model=f"boundary_{label}", validation_ba=val, early_ba=early, late_ba=late, multiplier=1.0,
                   flagged=chosen, prevalence_offset=change)
        rows.append((row, flag))
    rows.sort(key=lambda pair: 0.65 * pair[0]["validation_ba"] + 0.35 * pair[0]["late_ba"], reverse=True)
    OUT.mkdir(exist_ok=True, parents=True)
    upgrade.OUT = OUT
    report = []
    total = 0
    for row, flag in rows:
        by_uid = dict(zip(te["uid"].to_list(), flag, strict=True))
        key = np.packbits(np.array([by_uid.get(i, False) for i in example])).tobytes()
        row["exported"] = int(key not in seen and total < 10)
        if row["exported"]:
            total += 1
            seen.add(key)
            upgrade.write_candidate(row["model"], te["uid"].to_numpy(), flag)
        report.append(row)
        print(row)
    with (OUT / "validation.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    main()
