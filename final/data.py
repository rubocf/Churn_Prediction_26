"""Index-free base tables for the final pipeline (never reads __index_level_0__).

Events are ordered by (uid, t, sessionId, itemInSession); `chunk` is a placeholder (0) that later holds the
recovered run. Cached in work_final/.
"""
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "final")]
WORK = ROOT / "work_final"
WORK.mkdir(exist_ok=True)

from prep import ANON_USER, DATA  # noqa: E402


def base_tables(force=False):
    ev_p, us_p = WORK / "events.parquet", WORK / "users.parquet"
    if ev_p.exists() and us_p.exists() and not force:
        return pl.read_parquet(ev_p), pl.read_parquet(us_p)
    from clean_submissions import load_tables_clean
    ev, us = load_tables_clean()
    ev.write_parquet(ev_p)
    us.write_parquet(us_p)
    return ev, us


def anon_events(force=False):
    """Logged-out / guest events (catch-all user), without the row index."""
    p = WORK / "anon.parquet"
    if p.exists() and not force:
        return pl.read_parquet(p)
    a = (pl.read_parquet(DATA / "test.parquet", columns=["userId", "ts", "sessionId", "page", "auth", "level",
                                                        "itemInSession"])
         .filter(pl.col("userId") == ANON_USER)
         .select((pl.col("ts") // 1000).alias("t"), pl.col("sessionId").alias("sess"), "page", "auth", "level",
                 pl.col("itemInSession").alias("item"))
         .sort(["t", "sess", "item"]))
    a.write_parquet(p)
    return a


def true_chunk():
    """EVALUATION ONLY: the index-derived chunk, to measure run-recovery accuracy. Never used by a model."""
    return pl.read_parquet(ROOT / "work" / "users.parquet").select("uid", pl.col("chunk").alias("true_chunk"))
