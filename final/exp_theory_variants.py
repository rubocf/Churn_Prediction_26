"""Theory-model variants as blend members: r on the active training rows (same order as exp_models) and test users."""
import numpy as np
import polars as pl

from data import WORK
from runs import K
from theory2 import recompute

COLS = ["uid", "T", "y", "active_fut", "run", "paid_now", "th_N", "th_E", "dsl"] + [f"p_run{k}" for k in range(K)]


def soft_r(df, PC, PA):
    P = df.select([f"p_run{k}" for k in range(K)]).to_numpy()
    return (P * PC).sum(1) / np.clip((P * PA).sum(1), 1e-12, None)


def hard_r(df, PC, PA):
    k = df["run"].to_numpy().astype(int)
    i = np.arange(df.height)
    return PC[i, k] / np.clip(PA[i, k], 1e-12, None)


def main(variants=(("th_k1", dict(kappa=1.0)), ("th_k2", dict(kappa=2.0)), ("th_k4", dict(kappa=4.0)),
                   ("th_k8", dict(kappa=8.0)))):
    tr = pl.read_parquet(WORK / "train.parquet", columns=COLS)
    cut = pl.read_parquet(WORK / "cut.parquet", columns=[c for c in COLS if c not in ("T", "y", "active_fut")] + ["is_test"])
    cut = cut.with_columns(pl.lit(1542672001).alias("T"))
    act = (tr["active_fut"] == 1).to_numpy()
    te = (cut["is_test"] == 1).to_numpy()
    order = np.argsort(cut["uid"].to_numpy()[te])
    for name, kw in variants:
        PC, PA = recompute(tr, **kw)
        PCc, PAc = recompute(cut, **kw)
        for tag, f in (("s", soft_r), ("h", hard_r)):
            r = f(tr, PC, PA)[act]
            rt = f(cut, PCc, PAc)[te][order]
            np.save(WORK / f"oof_{name}_{tag}.npy", r)
            np.save(WORK / f"test_{name}_{tag}.npy", rt)
        print(name, "saved (soft and hard)", flush=True)


if __name__ == "__main__":
    main()
