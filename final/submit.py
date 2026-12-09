"""Test probabilities, threshold and submission files for the final pipeline."""
import numpy as np
import polars as pl

from data import ROOT, WORK
from evalh import fit_s0, q_soft
from runs import K

from prep import ANON_USER  # noqa: E402  (src)
from thresholding import METRICS, expected_curves  # noqa: E402

OUT = ROOT / "submissions" / "final"


def test_q(cut: pl.DataFrame = None, s0=None):
    """q = P(churn | x, in test) for the test users (soft runs), sorted by uid."""
    cut = cut if cut is not None else pl.read_parquet(WORK / "cut.parquet")
    if s0 is None:
        s0, _ = fit_s0(cut, verbose=False)
    te = cut.filter(pl.col("is_test") == 1).sort("uid")
    P = te.select([f"p_run{k}" for k in range(K)]).to_numpy()
    PC = te.select([f"pc_k{k}" for k in range(K)]).to_numpy()
    PA = te.select([f"pa_k{k}" for k in range(K)]).to_numpy()
    return te["uid"].to_numpy(), q_soft(P, PC, PA, s0), te


def expected_ba(q, flag):
    """Expected balanced accuracy on the test users if labels ~ Bernoulli(q)."""
    P, N = q.sum(), (1 - q).sum()
    return 0.5 * (q[flag].sum() / P + (1 - q[~flag]).sum() / N)


def write(uid, flag, name):
    sub = pl.read_csv(ROOT / "example_submission.csv").select("id")
    lab = pl.DataFrame({"id": uid, "target": flag.astype(np.int64)})
    sub = sub.join(lab, on="id", how="left", maintain_order="left")
    anon = pl.col("id") == int(ANON_USER)
    sub = sub.with_columns(pl.when(anon).then(0).otherwise(pl.col("target")).cast(pl.Int64).alias("target"))
    assert sub["target"].null_count() == 0 and sub.height == 2904
    OUT.mkdir(parents=True, exist_ok=True)
    sub.write_csv(OUT / name)
    return sub


def agreement(sub, path):
    o = pl.read_csv(path)
    j = sub.join(o, on="id", suffix="_o")
    return float((j["target"] == j["target_o"]).mean())


ENSEMBLE = [f"th_k{k}_{t}" for k in (1, 2, 4) for t in ("s", "h")]   # theory: prior strength x1/x2/x4, soft/hard runs


def ensemble_test_q(names=ENSEMBLE, cut: pl.DataFrame = None, s0=None):
    """Logit-average of the members' r = P(churn | x, active) for the test users, then q with the run-averaged s0.
    Members' test predictions come from exp_theory_variants.py (sorted by uid)."""
    from evalh import q_from_r
    cut = cut if cut is not None else pl.read_parquet(WORK / "cut.parquet")
    if s0 is None:
        s0, _ = fit_s0(cut, verbose=False)
    te = cut.filter(pl.col("is_test") == 1).sort("uid")
    Z = np.stack([np.load(WORK / f"test_{n}.npy") for n in names], 1)
    Z = np.log(np.clip(Z, 1e-6, 1 - 1e-6) / (1 - np.clip(Z, 1e-6, 1 - 1e-6)))
    r = 1 / (1 + np.exp(-Z.mean(1)))
    P = te.select([f"p_run{k}" for k in range(K)]).to_numpy()
    return te["uid"].to_numpy(), q_from_r(r, P, s0), te
