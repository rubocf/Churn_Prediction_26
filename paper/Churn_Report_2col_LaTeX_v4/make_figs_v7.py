"""Figures for v7 of the report: larger fonts, run numbers matching Table 1 (index numbering) everywhere.

Recovered runs are mapped to Table 1's numbering (recovered label -> run: 0->0, 1->3, 2->2, 3->1); the mapping is
the label match established when checking run recovery, so the figures stay index-free in content.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "final"), str(ROOT / "src")]
WORK = ROOT / "work_final"
SCR = Path(r"C:/Users/ruboc/AppData/Local/Temp/claude/7baf0d9db3f430ca/ca57a8c1-7e28-423a-88df-dba6445eab7f/scratchpad")
OUT = HERE / "figs"
TO_TABLE1 = {0: 0, 1: 3, 2: 2, 3: 1}
COL = {0: "#4C78A8", 1: "#E45756", 2: "#54A24B", 3: "#F58518"}       # colour per Table-1 run
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
W = 3.35   # inches, one column


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", name)


def latest_runs():
    rb = pl.read_parquet(WORK / "runs_by_cutoff.parquet").sort("T").group_by("uid").agg(pl.col("run").last())
    return rb.with_columns(pl.col("run").replace_strict(TO_TABLE1).alias("run"))


def fig1():
    cut = pl.read_parquet(WORK / "cut.parquet", columns=["dsl", "is_test"])
    edges = [0, 1, 2, 4, 7, 14, 28, 1e9]
    labels = ["<1", "1-2", "2-4", "4-7", "7-14", "14-28", "28+"]
    d = cut["dsl"].to_numpy(); z = cut["is_test"].to_numpy()
    share = [z[(d >= lo) & (d < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
    fig, ax = plt.subplots(figsize=(W, 1.65))
    bars = ax.bar(labels, share, color="#4C78A8")
    for b, v in zip(bars, share):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.0%}", ha="center", fontsize=7.5)
    ax.set_xlabel("days since last activity at the cutoff"); ax.set_ylabel("share in test file")
    ax.set_ylim(0, max(share) * 1.2)
    save(fig, "fig1_test_share.png")


def fig2():
    ev = pl.read_parquet(WORK / "events.parquet", columns=["uid", "sess", "t", "paid"])
    s = (ev.group_by(["uid", "sess"]).agg(pl.len().alias("n"), pl.col("paid").first().alias("paid"),
                                          pl.col("t").min().alias("st"))
         .join(latest_runs(), on="uid"))
    s = s.with_columns(((pl.col("st") % 86400) // 3600).alias("hour"))
    runs = [0, 1, 2, 3]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 1.65), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(4)
    for j, (lv, name, alpha) in enumerate(((0, "free", 0.55), (1, "paid", 1.0))):
        v = [s.filter((pl.col("run") == r) & (pl.col("paid") == lv))["n"].mean() for r in runs]
        a1.bar(x + (j - 0.5) * 0.38, v, width=0.38, color=[COL[r] for r in runs], alpha=alpha,
               label=name, edgecolor="black", linewidth=0.3)
    a1.set_xticks(x, [str(r) for r in runs]); a1.set_xlabel("run"); a1.set_title("Events per session")
    a1.set_ylim(0, 175)
    a1.legend(frameon=False, loc="upper right", ncol=2, handlelength=0.9, columnspacing=0.6, fontsize=7)
    v = [s.filter(pl.col("run") == r).select(pl.col("hour").is_between(12, 17).mean()).item() for r in runs]
    a2.bar(x, v, color=[COL[r] for r in runs])
    for xi, vi in zip(x, v):
        a2.text(xi, vi + 0.01, f"{vi:.0%}", ha="center", fontsize=7)
    a2.set_xticks(x, [str(r) for r in runs]); a2.set_xlabel("run"); a2.set_ylim(0, 0.5); a2.set_title("Starting 12:00-17:59")
    save(fig, "fig2_fingerprints.png")


def fig3():
    c = np.array([0.95, 0.975, 1.0, 1.025, 1.05])
    ba = np.array([0.6898, 0.6907, 0.6894, 0.6875, 0.6860])
    fig, ax = plt.subplots(figsize=(W, 1.7))
    ax.plot(c, ba, "o-", color="#E45756")
    ax.annotate("validation optimum", (0.975, 0.6907), xytext=(0.985, 0.6904), fontsize=7.5,
                arrowprops=dict(arrowstyle="-", color="grey", lw=0.6))
    ax.axvline(1.0, color="grey", ls="--", lw=0.7)
    ax.text(0.996, 0.6861, "rule: $q \\geq$ mean $q$", fontsize=7.5, color="grey", ha="right")
    ax.set_xticks(c, ["×0.95", "×0.975", "×1", "×1.025", "×1.05"])
    ax.set_xlabel("threshold multiplier $c$ (flag $q \\geq c\\cdot$mean $q$)"); ax.set_ylabel("balanced accuracy")
    save(fig, "fig3_threshold.png")


def fig4a():
    from data import base_tables
    from features import TEST_CUTOFF
    from runs import recover_runs
    ev, _ = base_tables()
    T = TEST_CUTOFF + 1
    sid, _ = recover_runs(ev, T)
    sid = sid.with_columns(pl.col("run").replace_strict(TO_TABLE1).alias("run"))
    s = (ev.filter(pl.col("t") < T).group_by(["uid", "sess"]).agg(pl.col("t").min().alias("st"), pl.col("t").max().alias("en"))
         .sort(["uid", "st"]).with_columns(pl.col("en").shift(1).over("uid").alias("a")).filter(pl.col("a").is_not_null())
         .join(sid.select("uid", "run"), on="uid").sample(40000, seed=0))
    fig, ax = plt.subplots(figsize=(W * 1.05, 2.05))
    for r in (0, 1, 2, 3):
        d = s.filter(pl.col("run") == r)
        ax.scatter((d["a"].to_numpy() - 1538352000) / 86400, d["sess"].to_numpy(), s=0.8, alpha=0.35,
                   color=COL[r], label=f"run {r}", rasterized=True)
    ax.set_yscale("log"); ax.set_xlabel("end of previous session (days since 2018-10-01)"); ax.set_ylabel("next session id (log)")
    ax.legend(markerscale=8, frameon=False, loc="lower right", ncol=2)
    save(fig, "fig4a_runs.png")


def fig4b():
    d = pl.read_parquet(SCR / "all_scores.parquet").filter(pl.col("publicScore") > 0.70)
    fig, ax = plt.subplots(figsize=(W * 1.05, 2.05))
    ax.scatter(d["publicScore"], d["privateScore"], s=10, color="#9DB4D3")
    sel = {"vote3_idx.csv": ("final vote", "#E45756"),
           "ens_theory_x1.00.csv": ("index-free ensemble", "#F58518"),
           "share_40.csv": ("best private", "#54A24B")}
    for f, (lab, c) in sel.items():
        r = d.filter(pl.col("fileName") == f).sort("publicScore", descending=True).head(1)
        ax.scatter(r["publicScore"], r["privateScore"], s=34, color=c, zorder=3, label=lab, edgecolor="black", lw=0.5)
    rho = d.select(pl.corr("publicScore", "privateScore", method="spearman")).item()
    ax.set_xlabel("public score"); ax.set_ylabel("private score")
    ax.legend(frameon=False, loc="lower left", fontsize=6.8, handletextpad=0.2, borderaxespad=0.1)
    save(fig, "fig4b_public_private.png")


def fig5():
    priv = np.load(SCR / "paper" / "sim_priv.npy")
    d = pl.read_parquet(SCR / "all_scores.parquet").filter(pl.col("publicScore") > 0.70)
    lo, hi = d["privateScore"].min(), d["privateScore"].max()
    fig, ax = plt.subplots(figsize=(W, 1.75))
    ax.hist(priv, bins=40, color="#4C78A8", alpha=0.85, label=f"one file (s.d. {priv.std():.3f})")
    ax.axvspan(lo, hi, color="#F58518", alpha=0.3, label="our 104 files")
    ax.set_xlabel("private balanced accuracy"); ax.set_ylabel("simulated draws")
    ax.legend(frameon=False, loc="upper right", fontsize=7)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    save(fig, "fig5_noise.png")


if __name__ == "__main__":
    for f in [globals()[n] for n in (sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4a", "fig4b", "fig5"])]:
        f()
