"""Load raw parquet files and build compact, model-ready event and user tables.

Key facts discovered during EDA (see notebook):
* The original dataframe index (``__index_level_0__``) reveals that the data is the
  concatenation of 4 independently simulated user groups ("chunks"). Each chunk is
  time-sorted and its post-cutoff rows were cut out, leaving gaps in the index.
  Chunks have very different churn dynamics, so the chunk id is a key feature.
* userId 1261737 (test file only) is a catch-all for logged-out / guest events.
"""
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
# CHUNK_SOURCE=index (default, original behaviour) derives the simulation "chunk" from the leftover pandas index;
# CHUNK_SOURCE=none never reads the index: every user gets chunk 0, so all per-chunk statistics are pooled.
import os
CHUNK_SOURCE = os.environ.get("CHUNK_SOURCE", "index")
assert CHUNK_SOURCE in ("index", "none"), CHUNK_SOURCE
WORK = ROOT / ("work" if CHUNK_SOURCE == "index" else f"work_{CHUNK_SOURCE}")
ANON_USER = "1261737"

# index boundaries of the 4 chunks (last index of chunks 0, 1, 2)
CHUNK_BOUNDS = (16470805, 20998015, 22612207)

PAGES = [
    "NextSong", "Thumbs Up", "Home", "Add to Playlist", "Roll Advert", "Add Friend", "Logout",
    "Thumbs Down", "Downgrade", "Settings", "Help", "Upgrade", "About", "Save Settings", "Error",
    "Submit Upgrade", "Submit Downgrade", "Cancel", "Cancellation Confirmation",
]
PAGE_CODE = {p: i for i, p in enumerate(PAGES)}


def chunk_expr(col: str = "__index_level_0__") -> pl.Expr:
    b0, b1, b2 = CHUNK_BOUNDS
    return (
        pl.when(pl.col(col) <= b0).then(0)
        .when(pl.col(col) <= b1).then(1)
        .when(pl.col(col) <= b2).then(2)
        .otherwise(3)
        .cast(pl.Int8)
    )


def detect_chunk_bounds() -> tuple:
    """Re-derive chunk boundaries from the index/time structure (sanity check)."""
    cols = ["ts", "__index_level_0__"]
    al = pl.concat([pl.read_parquet(DATA / f, columns=cols) for f in ("train.parquet", "test.parquet")])
    al = al.sort("__index_level_0__")
    idx = al["__index_level_0__"].to_numpy()
    ts = al["ts"].to_numpy()
    brk = np.where(np.diff(ts) < 0)[0]
    return tuple(int(idx[b]) for b in brk)


def build_tables(force: bool = False):
    WORK.mkdir(exist_ok=True)
    ev_path, us_path, anon_path = WORK / "events.parquet", WORK / "users.parquet", WORK / "anon_events.parquet"
    if ev_path.exists() and us_path.exists() and not force:
        return pl.read_parquet(ev_path), pl.read_parquet(us_path)

    if CHUNK_SOURCE == "index":
        assert detect_chunk_bounds() == CHUNK_BOUNDS, "chunk boundaries changed?"
    frames = []
    for name, is_test in (("train.parquet", 0), ("test.parquet", 1)):
        df = pl.read_parquet(DATA / name).with_columns(pl.lit(is_test, dtype=pl.Int8).alias("is_test"))
        frames.append(df)
    raw = pl.concat(frames)
    raw = raw.with_columns(chunk_expr().alias("chunk") if CHUNK_SOURCE == "index" else pl.lit(0, dtype=pl.Int8).alias("chunk"))

    anon = raw.filter(pl.col("userId") == ANON_USER)
    anon.select(["ts", "sessionId", "page", "auth", "level", "itemInSession", "chunk", "__index_level_0__"]).write_parquet(anon_path)
    raw = raw.filter(pl.col("userId") != ANON_USER)

    page_enum = pl.Enum(PAGES)
    ev = raw.select(
        pl.col("userId").cast(pl.Int64).alias("uid"),
        (pl.col("ts") // 1000).alias("t"),  # seconds
        pl.col("page").cast(page_enum),
        (pl.col("level") == "paid").cast(pl.Int8).alias("paid"),
        pl.col("sessionId").alias("sess"),
        pl.col("itemInSession").alias("item"),
        pl.col("length").fill_null(0.0).cast(pl.Float32),
        pl.col("status").cast(pl.Int16),
        pl.col("chunk"),
        pl.col("__index_level_0__").alias("idx"),
    ).sort(["uid", "t", "idx"])

    us = raw.group_by("userId").agg(
        pl.col("is_test").first(),
        pl.col("chunk").first(),
        pl.col("gender").first(),
        pl.col("location").first(),
        pl.col("userAgent").first(),
        (pl.col("registration").first().cast(pl.Int64) // 1_000_000).alias("reg_t"),
    ).with_columns(pl.col("userId").cast(pl.Int64).alias("uid"))
    ua = pl.col("userAgent").fill_null("")
    us = us.with_columns(
        pl.col("location").str.extract(r", ([A-Z]{2})").alias("state"),
        pl.when(ua.str.contains("Windows")).then(pl.lit("win"))
        .when(ua.str.contains("Macintosh")).then(pl.lit("mac"))
        .when(ua.str.contains("iPhone|iPad")).then(pl.lit("ios"))
        .when(ua.str.contains("Linux")).then(pl.lit("linux"))
        .otherwise(pl.lit("other")).alias("os"),
        pl.when(ua.str.contains("Firefox")).then(pl.lit("firefox"))
        .when(ua.str.contains("Chrome")).then(pl.lit("chrome"))
        .when(ua.str.contains("Trident|MSIE")).then(pl.lit("ie"))
        .when(ua.str.contains("Safari")).then(pl.lit("safari"))
        .otherwise(pl.lit("other")).alias("browser"),
        (pl.col("gender") == "M").cast(pl.Int8).alias("male"),
    ).drop("userId").sort("uid")
    ev.write_parquet(ev_path)
    us.write_parquet(us_path)
    return ev, us


if __name__ == "__main__":
    ev, us = build_tables(force=True)
    print(ev.shape, us.shape)
    print(us.group_by(["chunk", "is_test"]).len().sort(["chunk", "is_test"]))
