"""Index-free baselines: pooled theory model and LightGBM on all features."""
from evalkit import load, report
from cv import lgb_oof
from modeling import feature_list

tr, te = load()
report("theory model, pooled (no chunk)", tr, tr["th_pcond"].to_numpy())
P = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=200, feature_fraction=0.5,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, n_jobs=-1, seed=0)
feats = [f for f in feature_list(tr) if f not in ("chunk", "_true_chunk")]
oof, it = lgb_oof(tr, feats, P)
report(f"LGBM all {len(feats)} features (no index)", tr, oof)
import numpy as np
np.save(__import__("evalkit").ROOT / "work_none" / "oof_lgbm_all.npy", oof)
