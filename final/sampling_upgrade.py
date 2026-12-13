"""Sensitivity of the test-population model to conditioning and sample-rate shrinkage."""

import csv

import numpy as np
import polars as pl
from scipy.optimize import minimize

from data import ROOT, WORK
from evalh import eval_weights, fit_s0, latest_runs, q_soft
from prep import ANON_USER
from upgrade import inputs, run_matrix, validation_metrics

OUT = ROOT / "submissions" / "upgrade" / "sampling"


def probabilities(frame, forecasts, members):
    churn = np.mean([forecasts.select([f"{m}_pc{k}" for k in range(4)]).to_numpy() for m in members], axis=0)
    activity = np.mean([forecasts.select([f"{m}_pa{k}" for k in range(4)]).to_numpy() for m in members], axis=0)
    assert len(frame) == len(churn)
    return churn, activity


def estimate_sampling(p, pc, pa, outcome, paid, prior, by_level=False, penalty=500):
    """Regularized membership likelihood with a shared paid/free rate shift."""
    def rates(beta):
        base = beta[:4][None, :]
        if by_level:
            base = base + beta[4] * (paid[:, None] - paid.mean())
        return np.clip(base, 0.001, 1)

    def nll(beta):
        s0 = rates(beta)
        membership = np.sum(p * (pc + s0 * (pa - pc)), axis=1).clip(1e-8, 1 - 1e-8)
        likelihood = -np.log(np.where(outcome, membership, 1 - membership)).sum()
        return likelihood + 0.5 * penalty * ((beta[:4] - prior) ** 2).sum() + (
            100 * beta[4] ** 2 if by_level else 0)

    x0 = np.r_[prior, 0] if by_level else prior.copy()
    bounds = [(0.01, 0.7)] * 4 + ([(-0.2, 0.2)] if by_level else [])
    result = minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
    return result.x


def main():
    train, cut = inputs()
    saved = pl.read_parquet(WORK / "upgrade_forecasts.parquet")
    both = pl.concat([train.select("uid", "T"), cut.select("uid", "T")])
    if not both.equals(saved.select("uid", "T")):
        raise ValueError("Regenerate the forecast cache with final/upgrade.py.")
    act = train["active_fut"].to_numpy().astype(bool)
    test = cut["is_test"].to_numpy().astype(bool)
    tr = train.filter(pl.Series(act))
    pv, pt = run_matrix(tr), run_matrix(cut)
    paid_val, paid_cut = tr["paid_now"].to_numpy(), cut["paid_now"].to_numpy()
    s0, info = fit_s0(cut, n_boot=100, verbose=False)
    weights = eval_weights(tr, s0, latest_runs())
    groups = {
        "recency": ["waiting_gamma", "waiting_shrunk", "renewal_tempered"],
        "page": ["page_remaining", "page_waiting", "page_renewal"],
        "renewal": ["waiting_shrunk", "page_renewal", "weekday_waiting", "page_holiday"],
    }
    example = pl.read_csv(ROOT / "example_submission.csv").select("id")
    ids = cut["uid"].to_numpy()[test]
    seen = set()
    for path in (ROOT / "submissions").glob("**/*.csv"):
        if OUT in path.parents:
            continue
        old = pl.read_csv(path)
        if (old.columns == ["id", "target"] and old["id"].equals(example["id"])
                and ((old["target"] == 0) | (old["target"] == 1)).all()):
            seen.add(np.packbits(old["target"].to_numpy().astype(bool)).tobytes())
    results = []
    for label, members in groups.items():
        pc, pa = probabilities(both, saved, members)
        pc_cut, pa_cut = pc[len(train):], pa[len(train):]
        pc_val, pa_val = pc[:len(train)][act], pa[:len(train)][act]
        base_val, base_cut = saved["baseline"].to_numpy()[:len(train)][act], saved["baseline"].to_numpy()[len(train):]
        # Preserve half the validated ensemble's conditional risk, retaining the
        # mechanistic estimate of the probability of at least one future event.
        pc_val = 0.5 * (pc_val + base_val[:, None] * pa_val)
        pc_cut = 0.5 * (pc_cut + base_cut[:, None] * pa_cut)
        r = (pv * pc_val).sum(1) / (pv * pa_val).sum(1)
        for mode, prior, by_level, penalty in (
            ("run", s0, False, 1800),
            ("level", s0, True, 1800),
            ("partial_pool", np.repeat(info["glob"], 4), False, 5000),
            ("unpooled", info["mle"], False, 150),
        ):
            fit = estimate_sampling(pt, pc_cut, pa_cut, test, paid_cut, prior, by_level, penalty)
            if by_level:
                val_rate = fit[:4][None, :] + fit[4] * (paid_val[:, None] - paid_cut.mean())
                cut_rate = fit[:4][None, :] + fit[4] * (paid_cut[:, None] - paid_cut.mean())
                q = (pv * pc_val).sum(1) / (pv * (pc_val + val_rate * (pa_val - pc_val))).sum(1)
                qt = ((pt * pc_cut).sum(1) / (pt * (pc_cut + cut_rate * (pa_cut - pc_cut))).sum(1))[test]
            else:
                q = q_soft(pv, pc_val, pa_val, fit)
                qt = q_soft(pt[test], pc_cut[test], pa_cut[test], fit)
            # The expected test prevalence is the fixed theoretical threshold.
            # The late validation block is used to compare alternative calibrations.
            val, early, late = validation_metrics(tr, r, q, weights, 1.0)
            name = f"sampling_{label}_{mode}"
            result = dict(model=name, validation_ba=val, early_ba=early, late_ba=late, multiplier=1.0)
            results.append((result, qt >= qt.mean()))
    results.sort(key=lambda pair: 0.65 * pair[0]["validation_ba"] + 0.35 * pair[0]["late_ba"], reverse=True)
    OUT.mkdir(exist_ok=True, parents=True)
    report = []
    total = 0
    for row, flag in results:
        sub = example.join(pl.DataFrame({"id": ids, "target": flag.astype(int)}), on="id", how="left",
                           validate="1:1", maintain_order="left")
        sub = sub.with_columns(pl.when(pl.col("id") == int(ANON_USER)).then(0).otherwise(pl.col("target")).alias("target"))
        assert sub["target"].null_count() == 0
        key = np.packbits(sub["target"].to_numpy().astype(bool)).tobytes()
        row.update(flagged=int(flag.sum()), exported=int(key not in seen and total < 10))
        if row["exported"]:
            total += 1
            seen.add(key)
            sub.write_csv(OUT / f"{row['model']}.csv")
        report.append(row)
        print(row)
    with (OUT / "validation.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    main()
