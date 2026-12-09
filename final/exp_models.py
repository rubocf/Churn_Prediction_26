"""Different model families, out-of-fold by user (same 5 folds for all), saved for blending.

Every model predicts r = P(churn in the window | x, active in the window) on the active training rows; the
test-like weighted LightGBM predicts q = P(churn | x, in a test-like set) directly and is converted back to r.
Also fits each model on all rows and predicts the test users (work_final/test_<name>.npy, sorted by uid).

    python exp_models.py gbm_all gbm_raw gbm_w xgb_all mlp
"""
import re
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

from data import WORK
from evalh import fit_s0
from runs import K

from cv import fold_ids  # noqa: E402  (src)
from modeling import feature_list, prepare  # noqa: E402

EVAL_FROM = 1540166400
THEORY = r"^(th_|ths_|pc_k|pa_k|p_chain|p_act_chain|p_bayes|p_active_bayes|srate_bayes|eh_|ehnow_|p_ehnow_|h_now|h_paid|h_free|h_ratio)"
P_LGB = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=300, feature_fraction=0.5,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, n_jobs=-1, seed=0,
             deterministic=True, force_col_wise=True)


def load():
    tr = prepare(pl.read_parquet(WORK / "train.parquet").filter(pl.col("active_fut") == 1))
    cut = prepare(pl.read_parquet(WORK / "cut.parquet"))
    te = cut.filter(pl.col("is_test") == 1).sort("uid")
    s0, _ = fit_s0(cut, n_boot=50, verbose=False)
    return tr, te, cut, s0


def run_weight(df, s0):
    """Test-like training weight from the row's OWN recovered run at its cutoff (no look-ahead)."""
    P = df.select([f"p_run{k}" for k in range(K)]).to_numpy()
    return np.where(df["y"].to_numpy() == 1, 1.0, P @ s0)


def lgb_fit(X, y, w, Xv=None, yv=None, wv=None, rounds=5000, params=P_LGB, init=None, init_v=None):
    dtr = lgb.Dataset(X, y, weight=w, init_score=init, free_raw_data=False)
    if Xv is None:
        return lgb.train(params, dtr, rounds)
    dva = lgb.Dataset(Xv, yv, weight=wv, init_score=init_v, reference=dtr)
    return lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(200, verbose=False)])


def theory_q(df, s0):
    """Soft-theory q (exact soft formula), used as the starting point of the weighted boosted model."""
    from evalh import q_soft
    P = df.select([f"p_run{k}" for k in range(K)]).to_numpy()
    PC = df.select([f"pc_k{k}" for k in range(K)]).to_numpy()
    PA = df.select([f"pa_k{k}" for k in range(K)]).to_numpy()
    return q_soft(P, PC, PA, s0)


def oof_and_test(name, tr, te, feats, s0, weighted=False, family="lgb", init_theory=False):
    t0 = time.time()
    X = tr.select(feats).to_numpy().astype(np.float32)
    Xt = te.select(feats).to_numpy().astype(np.float32)
    y, T = tr["y"].to_numpy(), tr["T"].to_numpy()
    w = run_weight(tr, s0) if weighted else np.ones(len(y))
    fold = fold_ids(tr["uid"].to_numpy(), 5, 0)
    oof = np.zeros(len(y))
    iters = []
    z0 = zt0 = None
    if init_theory:
        lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        z0, zt0 = lg(theory_q(tr, s0)), lg(theory_q(te, s0))
    for k in range(5):
        trm, vam = fold != k, fold == k
        es = vam & (T >= EVAL_FROM)
        if family == "lgb":
            m = lgb_fit(X[trm], y[trm], w[trm], X[es], y[es], w[es],
                        init=None if z0 is None else z0[trm], init_v=None if z0 is None else z0[es])
            raw = m.predict(X[vam], num_iteration=m.best_iteration, raw_score=True)
            oof[vam] = 1 / (1 + np.exp(-(raw + (0 if z0 is None else z0[vam]))))
            iters.append(m.best_iteration)
        elif family == "xgb":
            import xgboost as xgb
            p = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", device="cuda",
                     learning_rate=0.03, max_depth=6, min_child_weight=50, subsample=0.8, colsample_bytree=0.5,
                     reg_lambda=10.0, seed=0)
            dtr = xgb.DMatrix(X[trm], y[trm], weight=w[trm]); dva = xgb.DMatrix(X[es], y[es], weight=w[es])
            m = xgb.train(p, dtr, 5000, evals=[(dva, "va")], early_stopping_rounds=200, verbose_eval=False)
            oof[vam] = m.predict(xgb.DMatrix(X[vam]), iteration_range=(0, m.best_iteration + 1))
            iters.append(m.best_iteration + 1)
        print(f"   {name} fold {k}: iters {iters[-1]} ({time.time() - t0:.0f}s)", flush=True)
    rounds = max(50, int(np.mean(iters) * 1.1))
    pt = np.zeros(len(Xt))
    for sd in range(3):
        if family == "lgb":
            m = lgb_fit(X, y, w, rounds=rounds, params={**P_LGB, "seed": sd}, init=z0)
            pt += 1 / (1 + np.exp(-(m.predict(Xt, raw_score=True) + (0 if zt0 is None else zt0)))) / 3
        else:
            import xgboost as xgb
            p = dict(objective="binary:logistic", tree_method="hist", device="cuda", learning_rate=0.03, max_depth=6,
                     min_child_weight=50, subsample=0.8, colsample_bytree=0.5, reg_lambda=10.0, seed=sd)
            m = xgb.train(p, xgb.DMatrix(X, y, weight=w), rounds)
            pt += m.predict(xgb.DMatrix(Xt)) / 3
    if weighted:                           # q -> r with the row's run-averaged sampling rate
        s_tr = tr.select([f"p_run{k}" for k in range(K)]).to_numpy() @ s0
        s_te = te.select([f"p_run{k}" for k in range(K)]).to_numpy() @ s0
        oof = oof * s_tr / (1 - oof + oof * s_tr)
        pt = pt * s_te / (1 - pt + pt * s_te)
    np.save(WORK / f"oof_{name}.npy", oof)
    np.save(WORK / f"test_{name}.npy", pt)
    print(f"{name}: {len(feats)} features, iters {iters}, done ({time.time() - t0:.0f}s)", flush=True)


def mlp_oof(name, tr, te, feats, s0):
    """Torch MLP on sign-log standardised features (GPU), 5 folds + test."""
    import torch
    import torch.nn as nn
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def prep(A, mu=None, sd=None):
        A = np.sign(A) * np.log1p(np.abs(A))
        A = np.nan_to_num(A, nan=0.0)
        if mu is None:
            mu, sd = A.mean(0), A.std(0) + 1e-6
        return ((A - mu) / sd).astype(np.float32), mu, sd

    Xr = tr.select(feats).to_numpy().astype(np.float64)
    Xtr_ = te.select(feats).to_numpy().astype(np.float64)
    y, T = tr["y"].to_numpy().astype(np.float32), tr["T"].to_numpy()
    fold = fold_ids(tr["uid"].to_numpy(), 5, 0)

    def train(Xa, ya, Xv=None, yv=None, epochs=12, seed=0):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(Xa.shape[1], 256), nn.SiLU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.SiLU(),
                            nn.Dropout(0.2), nn.Linear(128, 1)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        Xa_t, ya_t = torch.tensor(Xa, device=dev), torch.tensor(ya, device=dev)
        lossf = nn.BCEWithLogitsLoss()
        best, best_state = 1e9, None
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(Xa_t), device=dev)
            for i in range(0, len(perm), 2048):
                b = perm[i:i + 2048]
                opt.zero_grad()
                loss = lossf(net(Xa_t[b]).squeeze(1), ya_t[b])
                loss.backward()
                opt.step()
            if Xv is not None:
                net.eval()
                with torch.no_grad():
                    lv = lossf(net(torch.tensor(Xv, device=dev)).squeeze(1), torch.tensor(yv, device=dev)).item()
                if lv < best:
                    best, best_state = lv, {k: v.clone() for k, v in net.state_dict().items()}
        if best_state is not None:
            net.load_state_dict(best_state)
        return net

    def predict(net, A):
        net.eval()
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor(A, device=dev)).squeeze(1)).cpu().numpy()

    oof = np.zeros(len(y))
    for k in range(5):
        trm, vam = fold != k, fold == k
        Xa, mu, sd = prep(Xr[trm])
        Xv, _, _ = prep(Xr[vam], mu, sd)
        es = (T[vam] >= EVAL_FROM)
        net = train(Xa, y[trm], Xv[es], y[vam][es])
        oof[vam] = predict(net, Xv)
        print(f"   {name} fold {k} ({time.time() - t0:.0f}s)", flush=True)
    Xa, mu, sd = prep(Xr)
    Xt, _, _ = prep(Xtr_, mu, sd)
    pt = np.mean([predict(train(Xa, y, epochs=8, seed=s), Xt) for s in range(3)], axis=0)
    np.save(WORK / f"oof_{name}.npy", oof)
    np.save(WORK / f"test_{name}.npy", pt)
    print(f"{name}: done ({time.time() - t0:.0f}s)", flush=True)


def main(which):
    tr, te, cut, s0 = load()
    allf = [f for f in feature_list(tr) if f not in ("has_pts", "is_test")]
    raw = [f for f in allf if not re.match(THEORY, f)]
    print(f"rows {tr.height:,}; all features {len(allf)}, raw (no theory outputs) {len(raw)}", flush=True)
    np.save(WORK / "oof_rowkey_T.npy", tr["T"].to_numpy())
    np.save(WORK / "oof_rowkey_uid.npy", tr["uid"].to_numpy())
    for name in which:
        if name == "gbm_all":
            oof_and_test(name, tr, te, allf, s0)
        elif name == "gbm_raw":
            oof_and_test(name, tr, te, raw, s0)
        elif name == "gbm_w":
            oof_and_test(name, tr, te, allf, s0, weighted=True)
        elif name == "gbm_w_init":
            oof_and_test(name, tr, te, allf, s0, weighted=True, init_theory=True)
        elif name == "xgb_all":
            oof_and_test(name, tr, te, allf, s0, family="xgb")
        elif name == "mlp":
            mlp_oof(name, tr, te, allf, s0)


if __name__ == "__main__":
    main(sys.argv[1:] or ["gbm_all", "gbm_raw", "gbm_w", "xgb_all", "mlp"])
