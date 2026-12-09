# Final model: index-free runs + theory model

0/1 submissions for balanced accuracy. The leftover row index (`__index_level_0__`) is **never a model input**.

| File | Flagged | Public score | Note |
|---|---|---|---|
| `ens_theory_x0.975.csv` | 1,263 | 0.72117 | **final model**, validation-optimal threshold — **select** |
| `ens_theory_x1.00.csv` | 1,215 | **0.72374** | **final model**, threshold rule — **select** |
| `ens_theory_x1.025.csv` | 1,153 | 0.72227 | final model, threshold ×1.025 (equivalent alternative to ×1.00) |
| `ens_theory_x0.95.csv` / `x1.05` | 1,282 / 1,145 | 0.72076 / 0.72090 | final model, other thresholds |
| `soft_theory_v1_x1.00.csv` | 1,213 | 0.72328 | single theory model, first run recovery |
| `soft_theory_x1.00.csv` / `x0.95` / `x1.05` | 1,216 / 1,280 / 1,137 | 0.72104 / 0.71941 / 0.72042 | single theory model |

v1 and the final version differ on 5 users only. Their 0.0022 public gap is about one public churner: the public
board moves by about ±0.02 per file, so it cannot rank these files.

## How it works

1. **Simulator runs from session ids.** Each of the 4 simulator runs had its own session counter, and a user's next
   session id is assigned when the current session ends. The pair (end of the previous session, id of the next one)
   therefore lies on one monotone curve per run, and the four curves rise at very different speeds. An unsupervised
   curve-fitting loop recovers each user's run. For users with a single session, three more clues are combined: the
   run's initial id block, the Markov-chain behaviour mixture, and the unused id their pending next session leaves on
   their own run's curve. Accuracy on test users: 99.6% (checked against the index chunk, evaluation only).
2. **Theory model per run.** Churn in 10 days = sessions to come (Bayesian session rate) × per-session cancel risk of
   the run and level, with free/paid switching and a possible session in progress at midnight. It is computed under
   each run and averaged with the run probabilities.
3. **Test sampling.** The test holds every churner plus a share s0 of the other active users (per run: 0.175, 0.145,
   0.164, 0.210, estimated from which users are in the test file). q = P(churn | user, in the test).
4. **Ensemble.** The theory model is averaged (in logits) over prior strength ×1/×2/×4 and soft/hard run
   assignment: +0.0015 balanced accuracy on validation. LightGBM, XGBoost and an MLP were worse alone and added
   nothing in blends.
5. **Threshold.** Flag q ≥ c × mean(q); mean(q) maximises the model's expected balanced accuracy, and validation puts
   the best c at 0.975 (the probabilities run slightly high).

## Validation (20 pseudo-cutoffs, test-like weighting)

| Model | wAUC | Balanced accuracy at our rule |
|---|---|---|
| Final ensemble (no index) | 0.7540 | 0.6895 (0.6907 at ×0.975) |
| Single soft theory model (no index) | 0.7540 | 0.6879 |
| Theory model with the index chunk | 0.7545 | 0.6881 |

LightGBM on top of the theory model, prior variants and recalibration add nothing (≤ ±0.001).

## Which two files to select

Kaggle ranks a team by the best of its selected submissions on the private part. Two good files that disagree on some
users have a higher expected best-of-two than two copies. Centred on the validation optimum, the best pair is
**`ens_theory_x0.975.csv` + `ens_theory_x1.00.csv`** (×0.975 + ×1.025 is equivalent). The partner's `blend_all.csv`
(public 0.72565) uses the index and is not selectable under the team's rule.

Created by `final_submissions.ipynb` (code in `final/`).
