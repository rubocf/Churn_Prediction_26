"""Build and cache the stacked multi-cutoff training set and the test feature set."""
import time
from datetime import timedelta

import polars as pl

from features import DAY, TEST_CUTOFF, add_transitions, build_dataset, features_at, ts
from prep import WORK, build_tables
from theory import session_table

CAT_COLS = ["state", "os", "browser"]


def default_cutoffs(first=(2018, 10, 8), last=(2018, 11, 10), step_days=1):
    T, L = ts(*first), ts(*last)
    out = []
    while T <= L:
        out.append(T)
        T += step_days * DAY
    return out


def encode_cats(df: pl.DataFrame) -> pl.DataFrame:
    """Deterministic integer codes: rank of the value in sorted order (nulls stay null)."""
    return df.with_columns([(pl.col(c).rank("dense") - 1).cast(pl.Int32).alias(c) for c in CAT_COLS if c in df.columns])


def get_data(force=False, tag="v1", active_only=True, cutoffs=None):
    tr_path, te_path = WORK / f"train_{tag}.parquet", WORK / f"test_{tag}.parquet"
    if tr_path.exists() and te_path.exists() and not force:
        return pl.read_parquet(tr_path), pl.read_parquet(te_path)
    t0 = time.time()
    ev, us = build_tables()
    ev = add_transitions(ev)
    S = session_table(ev)
    cutoffs = cutoffs or default_cutoffs()
    tr = build_dataset(ev, us, cutoffs, active_only=active_only, S=S)
    # test: features using every event up to and including the cutoff second
    te = features_at(ev, us, TEST_CUTOFF + 1, S).filter(pl.col("is_test") == 1)
    # consistent categorical encoding
    both = encode_cats(pl.concat([tr.with_columns(pl.lit(0).alias("_te")), te.with_columns(pl.lit(1).alias("_te"))], how="diagonal_relaxed"))
    tr = both.filter(pl.col("_te") == 0).drop("_te")
    te = both.filter(pl.col("_te") == 1).drop(["_te", "y", "n_future", "active_fut"], strict=False)
    tr.write_parquet(tr_path)
    te.write_parquet(te_path)
    print(f"built dataset {tag}: train {tr.shape}, test {te.shape} in {time.time() - t0:.1f}s")
    return tr, te


if __name__ == "__main__":
    tr, te = get_data(force=True)
    print(tr.group_by("T").agg(pl.len(), pl.col("y").mean()).sort("T"))
