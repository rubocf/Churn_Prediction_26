"""Exploit-free deep learning: GRU over each user's raw clickstream (+ optional tabular features).

Rules as in exp09_clean.py: no index (events are ordered by time only; `idx` and `chunk` are never read), no
test-selection knowledge, all rows of users still subscribed at each cutoff, plain validation.
Each training row (user, cutoff T) sees the user's last L events before T. Per event: page, hour of day, paid,
new-session flag, log gap since previous event, log time until the cutoff, HTTP 404 flag.

usage: python exp11_gru.py [hybrid|seq] [quick]
"""
import sys
import time
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from evalkit import ROOT, report
from exp09_clean import SETS, clean_bacc, tr, te
from cv import fold_ids, EVAL_FROM
from features import DAY, TEST_CUTOFF

MODE = sys.argv[1] if len(sys.argv) > 1 else "hybrid"
QUICK = "quick" in sys.argv
L, BS, EPOCHS, H = 192, 1024, (1 if QUICK else 6), 96
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
torch.manual_seed(0)
OUT = ROOT / "work_none"

# ---------------- flat event arrays (time order only) ----------------
ev = (pl.read_parquet(OUT / "events.parquet", columns=["uid", "t", "page", "paid", "sess", "status"])
      .sort(["uid", "t", "sess"]))
ev = ev.with_columns(
    pl.col("page").to_physical().cast(pl.Int64).alias("pc"),
    (pl.col("sess") != pl.col("sess").shift(1).over("uid")).fill_null(True).cast(pl.Float32).alias("new_sess"),
    ((pl.col("t") - pl.col("t").shift(1).over("uid")).fill_null(0).clip(lower_bound=0) + 1).log().cast(pl.Float32).alias("lgap"),
    ((pl.col("t") % DAY) // 3600).cast(pl.Int64).alias("hour"),
)
U, TT = ev["uid"].to_numpy(), ev["t"].to_numpy()
PC, HR = ev["pc"].to_numpy(), ev["hour"].to_numpy()
CONT = np.stack([ev["paid"].to_numpy().astype(np.float32), ev["new_sess"].to_numpy(), ev["lgap"].to_numpy() / 10,
                 (ev["status"].to_numpy() == 404).astype(np.float32)], 1)
KEY = U * 10**10 + TT
NPAGE = int(PC.max()) + 1
del ev


def bounds(uids, Ts):
    return np.searchsorted(KEY, uids * 10**10, "left"), np.searchsorted(KEY, uids * 10**10 + Ts, "left")


def batch(st, en, Ts):
    idx = en[:, None] - L + np.arange(L)[None, :]
    m = idx >= st[:, None]
    idx = np.where(m, idx, 0)
    pc = np.where(m, PC[idx], NPAGE)                                   # NPAGE = padding token
    hr = np.where(m, HR[idx], 0)
    ttc = np.log1p(np.maximum(Ts[:, None] - TT[idx], 0) / 3600.0).astype(np.float32) / 5
    cont = np.concatenate([CONT[idx], ttc[..., None], m[..., None].astype(np.float32)], -1) * m[..., None]
    return (torch.from_numpy(pc).to(dev), torch.from_numpy(hr).to(dev), torch.from_numpy(cont).to(dev))


# ---------------- tabular block ----------------
F = [f for f in SETS["generic + learned page risk"] if f not in ("state", "os", "browser")]


def numeric(X, Xt):
    f = lambda Z: np.sign(Z) * np.log1p(np.abs(Z))
    X, Xt = f(X), f(Xt)
    nan = np.where(np.isnan(X).any(0) | np.isnan(Xt).any(0))[0]
    X = np.hstack([np.nan_to_num(X), np.isnan(X[:, nan])]); Xt = np.hstack([np.nan_to_num(Xt), np.isnan(Xt[:, nan])])
    sc = StandardScaler().fit(X)
    return np.clip(sc.transform(X), -6, 6).astype(np.float32), np.clip(sc.transform(Xt), -6, 6).astype(np.float32)


class Net(nn.Module):
    def __init__(self, n_tab):
        super().__init__()
        self.pe, self.he = nn.Embedding(NPAGE + 1, 16), nn.Embedding(24, 4)
        self.gru = nn.GRU(16 + 4 + 6, H, batch_first=True)
        self.tab = nn.Sequential(nn.Linear(n_tab, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.GELU()) if n_tab else None
        self.head = nn.Sequential(nn.Linear(H + (64 if n_tab else 0), 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, pc, hr, cont, xt=None):
        _, h = self.gru(torch.cat([self.pe(pc), self.he(hr), cont], -1))
        z = h[-1]
        if self.tab is not None:
            z = torch.cat([z, self.tab(xt)], -1)
        return self.head(z).squeeze(-1)


def predict(net, st, en, Ts, Xt):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(st), 4096):
            s = slice(i, i + 4096)
            xt = torch.from_numpy(Xt[s]).to(dev) if Xt is not None else None
            out.append(torch.sigmoid(net(*batch(st[s], en[s], Ts[s]), xt)).float().cpu().numpy())
    return np.concatenate(out)


uids, Ts, y = tr["uid"].to_numpy(), tr["T"].to_numpy(), tr["y"].to_numpy().astype(np.float32)
st, en = bounds(uids, Ts)
te_T = np.full(te.height, TEST_CUTOFF + 1)
st_te, en_te = bounds(te["uid"].to_numpy(), te_T)
Xall, Xte_raw = tr.select(F).to_numpy().astype(np.float64), te.select(F).to_numpy().astype(np.float64)
fold = fold_ids(uids, 5, 0)
oof, pte = np.zeros(len(tr)), np.zeros(te.height)
t0 = time.time()
for k in range(1 if QUICK else 5):
    trm, vam = np.where(fold != k)[0], np.where(fold == k)[0]
    ev_m = vam[Ts[vam] >= EVAL_FROM]
    if MODE == "hybrid":
        Xa, Xb = numeric(Xall[trm], Xall)
        _, Xt_te = numeric(Xall[trm], Xte_raw)
    else:
        Xa = Xb = Xt_te = None
    net = Net(Xa.shape[1] if Xa is not None else 0).to(dev)
    steps = EPOCHS * (len(trm) // BS)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state = -1, None
    rng = np.random.RandomState(k)
    for epoch in range(EPOCHS):
        net.train()
        perm = rng.permutation(len(trm))
        for b in range(len(trm) // BS):
            ii = trm[perm[b * BS:(b + 1) * BS]]
            xt = torch.from_numpy(Xa[perm[b * BS:(b + 1) * BS]]).to(dev) if Xa is not None else None
            loss = lossf(net(*batch(st[ii], en[ii], Ts[ii]), xt), torch.from_numpy(y[ii]).to(dev))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            if QUICK and b == 200:
                break
        pv = predict(net, st[ev_m], en[ev_m], Ts[ev_m], Xb[ev_m] if Xb is not None else None)
        auc = roc_auc_score(y[ev_m], pv)
        print(f"fold {k} epoch {epoch} val AUC {auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if auc > best:
            best, best_state = auc, {n: v.detach().clone() for n, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    oof[vam] = predict(net, st[vam], en[vam], Ts[vam], Xb[vam] if Xb is not None else None)
    pte += predict(net, st_te, en_te, te_T, Xt_te) / 5

if not QUICK:
    np.save(OUT / f"clean_oof_gru_{MODE}.npy", oof)
    np.save(OUT / f"clean_test_gru_{MODE}.npy", pte)
    b, a, th = clean_bacc(tr, oof)
    act = (tr["active_fut"] == 1).to_numpy()
    r = report("", tr.filter(pl.Series(act)), oof[act], quiet=True)
    print(f"GRU {MODE}: clean best {b:.4f} | clean fixed-thr {a:.4f} | [comparison] test-like {r['bacc']:.4f}")
print(f"total {time.time() - t0:.0f}s")
