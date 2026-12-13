# Churn Prediction 26/27: project notes

Working log of the project: what we found, what we built, every important score, and the conventions we followed.
Last updated 2026-12-13, after the competition ended. Start here when resuming work, and update this file whenever
something important changes (new scores, decisions, files). `README.md` has the short overview and the repository map.

Contents: 1 Outcome · 2 Task and data · 3 Key discoveries · 4 The theory model · 5 Training setup · 6 Final
index-free pipeline · 7 Other model families · 8 Calibration and thresholds · 9 Leaderboard log · 10 Submission
folders · 11 Code and how to re-run · 12 Reproducibility rules · 13 Environment · 14 Conventions

---

## 1. Outcome

- **Final result: 4th of 48 teams on the private leaderboard, 0.66993**, with `submissions/final/vote3_idx.csv`
  (majority vote of three model families: theory ensemble, activity hybrid, index blend; it uses the index).
  Public 0.72780, 2nd on the public board.
- **Final index-free model** (the one in the report): `final/` + `final_submissions.ipynb` →
  `submissions/final/ens_theory_*`. Runs recovered from `sessionId`, theory model averaged over prior strength
  ×1/×2/×4 and soft/hard runs, test-sampling transform, flag q ≥ c·mean(q). Validation balanced accuracy 0.6895
  (0.6907 at c = 0.975). Private 0.66295 (`x1.00`) / 0.66566 (`x0.975`). See section 6.
- **Label noise decides the private ranking.** A single file's private score has s.d. ≈ 0.012 from label noise alone.
  Our 104 competitive submissions (public > 0.70) span 0.657–0.673 privately (s.d. 0.0025), and public vs private
  Spearman is 0.07. Our best private file was a simple share probe (`share_40.csv`, 0.67338), which says more about
  noise than about the model.
- **Report:** `paper/Final_Report_Ruben_Abdelilah.pdf` (4 pages), source in `paper/latex/`. Old drafts are in commit
  `9a3a148`. All submission scores (public and private) are in `paper/latex/fig_data/kaggle_scores.parquet`.
- **Metric:** balanced accuracy on 0/1 labels (equal to ROC-AUC computed on 0/1 labels). Kaggle rejects probability
  files.
- **Our rule on the index:** the leftover row index `__index_level_0__` is never a model input in the index-free
  pipeline. Recovering the runs unsupervised (knowing there were 4 simulations) is allowed, and the index-derived
  chunk may be used only to *evaluate* run recovery. Index-based models are labelled as such. On 2026-12-09 evening we
  relaxed the rule for public-board attempts only, which produced `v_idx_*` and `vote3_idx`.
- **Kaggle CLI:** `python -m kaggle competitions submissions -c churn-prediction-26-27 --page-size 200` lists all
  scores. The token lives in `~/.kaggle/access_token`, outside the repository; never commit it.
- **Git:** `main` and `first_try_ruben` are in sync. `work/`, `work_*/`, `__pycache__/` and `data/*.parquet` are
  git-ignored.

## 2. Task and data

- **Task (`description.txt`):** churn for an audio-streaming service. A churner visits "Cancellation Confirmation".
  Cutoff 2018-11-20: predict churn in the 10 days after the cutoff for every test user.
- **`data/train.parquet`:** 17,499,636 events, 19,140 users. **`data/test.parquet`:** 4,393,179 events, 2,904 ids
  (2,903 real users + a catch-all).
- **Time range:** both files cover 2018-10-01 → 2018-11-20 00:00:00, and train and test users are disjoint. Train has
  no post-cutoff data, so labels come from pseudo-cutoffs.
- **Columns:** status, gender, firstName, level (free/paid), lastName, userId, ts (ms), auth, page, sessionId,
  location, itemInSession, userAgent, method, length (null when not a song), song, artist, time, registration,
  `__index_level_0__` (leftover pandas row index).
- **Pages (train counts):** NextSong 14.3M, Thumbs Up 789k, Home 645k, Add to Playlist 410k, Roll Advert 285k, Add
  Friend 262k, Logout 205k, Thumbs Down 165k, Downgrade 124k, Settings 101k, Help 89k, Upgrade 38k, About 33k, Save
  Settings 20k, Error 17k, Submit Upgrade 11k, Submit Downgrade 4.4k, Cancel 4,271, Cancellation Confirmation 4,271.
  Test also has Login, Register and Submit Registration (logged-out events).
- **Test users:** no test user cancelled before the cutoff (no Cancel events in test), so the test set is drawn from
  users still subscribed.
- **Catch-all user:** userId `1261737` (test only) holds all 653,681 logged-out/guest events. It must be in every
  submission (or Kaggle rejects the file) and is always predicted 0.
- **`example_submission.csv`:** `id,target`, 2,904 rows of random 0/1. We keep its ids and their order.
- **Static attributes** (gender, location, userAgent, registration) are random in the simulator and carry no signal.

## 3. Key discoveries

### 3.1 The data is Eventsim-simulated
Eventsim is the open-source generator behind the "Sparkify" datasets. Each user clicks through pages following a
Markov chain whose probabilities depend on the level (free/paid); sessions start at a user-specific rate.

### 3.2 How churn happens
- **Gateway pages.** *Cancel* is reached only from Downgrade (1,788), Roll Advert (1,300), Settings (714) and Thumbs
  Down (469), and is always followed by *Cancellation Confirmation*.
- **P(next page = Cancel | page, level)** is constant over tenure and calendar time and differs strongly by run:

| Page (level) | Run 0 | Run 1 | Run 2 | Run 3 |
|---|---|---|---|---|
| Downgrade (paid) | 0.0100 | 0.0339 | 0.0223 | 0.0050 |
| Roll Advert (free) | 0.0009 | 0.0098 | 0.0048 | 0.0013 |
| Roll Advert (paid) | 0.0057 | 0.0491 | 0.0136 | 0.0038 |
| Settings (free) | 0.0043 | 0.0201 | 0.0100 | 0.0038 |
| Settings (paid) | 0.0053 | 0.0208 | 0.0109 | 0.0012 |
| Thumbs Down (free) | 0.0011 | 0.0123 | 0.0053 | 0.0013 |
| Thumbs Down (paid) | 0.0010 | 0.0099 | 0.0045 | 0.0014 |

- **Per session** (cancel probability, level-switch probability, mean events):

| Run | Free session | Paid session |
|---|---|---|
| 0 | 0.0053, 0.097, 49 | 0.0178, 0.033, 130 |
| 1 | 0.0896, 0.140, 67 | 0.0867, 0.074, 75 |
| 2 | 0.0233, 0.062, 49 | 0.0431, 0.071, 82 |
| 3 | 0.0051, **0.344**, 71 | 0.0038, 0.007, 84 |

  Levels change only within sessions. Per-session hazards are stationary week to week.

### 3.3 Four simulator runs ("chunks")
- **How it shows.** Sorting train and test together by `__index_level_0__`, timestamps run Oct 1 → Nov 20 and jump
  back to Oct 1 three times: 4 blocks of disjoint users. Boundaries (last index of chunks 0, 1, 2): 16,470,805 ·
  20,998,015 · 22,612,207.

| Chunk | Users | Train / test | Churned by cutoff | 50-day churn rate | Rows removed after cutoff |
|---|---|---|---|---|---|
| 0 | 14,814 | 12,737 / 2,077 | 2,070 | 14% | 3,407,886 |
| 1 | 2,317 | 2,074 / 243 | 1,349 | 58% | 113,289 |
| 2 | 2,443 | 2,143 / 300 | 718 | 29% | 247,654 |
| 3 | 2,469 | 2,186 / 283 | 134 | 5% | (end of file) |

- The index gaps match about 11 days of each block's normal activity (the post-cutoff rows were cut out).
- 10-day churn among subscribed users by chunk: ~3.3%, 12–18%, ~6.6%, ~1%.
- **Session ids restart per run** (max 207,018 vs 18,740 / 29,078 / 37,675), which is what makes index-free run
  recovery possible (section 6).

### 3.4 Users differ only in session frequency
- Pearson dispersion of per-user page shares ≈ 1.0 (pure binomial noise) for all main pages, and 0.96–0.97 for session
  length: no user effect on behaviour within a run and level.
- Session frequency varies about 5× across users (median gap between sessions 58–64 h; 5th/95th percentiles ≈ 20 h /
  112 h; within-user CV ≈ 0.85).
- **Consequence:** risk ≈ session rate × per-session hazard(run, level). Ratio features (thumbs-down share etc.) are
  noise.

### 3.5 Session ids
Global per run and assigned when the *previous* session ends (Spearman 0.998 with the previous session's end). The
"missing" ids before the cutoff are each user's pending next session; they reveal silent attrition or an in-progress
session, not churn, so there is no leak.

### 3.6 How the test set was sampled
- Among the 17,772 users subscribed at the cutoff, the share in test rises with churn risk (~20% of users active the
  day before vs ~8% of users idle 4+ weeks) and differs by run.
- **Model, fitted by maximum likelihood:** P(test | x) = s1·p + s0[run]·(pa − p), with p = P(churn in window) and
  pa = P(active in window) from the theory model.
  - s1 = 1 (every churner is in test; unconstrained estimate 1.16, not significant).
  - s0 per run (shrunk) ≈ 0.175, 0.211, 0.164, 0.144 by index chunk; per-run vs global LR = 18.4, p ≈ 0.0004.
  - Predicted vs observed test share matches by risk decile; an adversarial LightGBM finds no extra structure.
- **Implications:** the test is ~23% churners (~680 of 2,903); training rows are users active in [T, T+10d); test
  probability q = r / (r + s0[run]·(1 − r)) with r = P(churn | active).

## 4. The theory model (`src/theory.py`; per-run version `final/theory2.py`)

- **Exposure.** Users registered before 10-01 are exposed from 10-01; new users (307) from their first session, which
  isn't counted because it's forced at registration (+0.005 AUC).
- **Session rate.** Gamma prior per run, fitted by moments (subtracting Poisson noise) on users with ≥14 days of
  exposure. Posterior Gamma(a + N, b + E); future sessions in the window are negative binomial.
- **Effective horizon.** 10 days in "average history days" with weekday weights (Mon..Sun 1.037, 1.162, 1.137, 1.158,
  1.142, 0.730, 0.635); 10.45 at the test cutoff.
- **Level chain.** Each session cancels with h(run, level) and switches level with sw(run, level); survival through
  n sessions via 2×2 matrix powers.
- **In-progress session.** P(still running | minutes since last event) for bins ≤2, 5, 10, 20, 30, 60, 120, >120 =
  0.989, 0.982, 0.812, 0.263, 0.074, 0.012, 0.0012, 0. About 7% of active users are mid-session at a midnight cutoff.
- **Outputs:** p = 1 − E[S_N], pa = P(≥1 session), r = p/pa (`th_pcond`), plus 28/14-day and no-switch variants.
- **Ablations (AUC):** level chain +0.0015, conditioning on active +0.0014, in-progress session +0.0004; log-normal
  prior = Gamma prior; prior strength, per-level prior and horizon changes ≤ 0.0007.
- **Calibration** per run at training cutoffs: observed/predicted ≈ 1.01, 1.03, 1.00, 0.97.

## 5. Training setup

- **Pseudo-cutoffs:** daily T = 2018-10-08 … 2018-11-10 (34). Features use events before T; label = Cancellation
  Confirmation in [T, T+10d). Test features use T = cutoff + 1 s.
- **Training population:** users subscribed at T and active in the window → 489,004 rows, 5.43% churn. ("Clean"
  variants use everyone subscribed at T → 606,355 rows, 4.38% churn.)
- **Features** (~300, `src/features.py`): page counts over 1/3/7/14/28 days and full history (as per-day rates),
  events, sessions, active days, listening time, recencies, level history, session statistics, cancel-hazard sums,
  session-model features, theory outputs (`th_*`), run.
- **Validation:** 5 folds grouped by user, out-of-fold predictions; metrics averaged over the 20 cutoffs 10-22 …
  11-10. "Test-like" weighting gives non-churners weight s0[run] so each pseudo test set looks like the real one.
- **LightGBM:** lr 0.02, num_leaves 31, min_child_samples 200, feature_fraction 0.5, bagging 0.8, lambda_l2 10,
  deterministic, ~160 rounds, 5 seeds.

## 6. Final index-free pipeline (`final/`, `final_submissions.ipynb`)

**Run recovery from session ids (`final/runs.py`).** Each run had its own session counter, and a user's next
session id is assigned when the current session ends, so (end of previous session, next session id) lies on one
monotone curve per run, rising ~3,700 / 670 / 510 / 340 ids per day; ~90% of points sit exactly on their curve.
Algorithm (events before the cutoff only): k-means on each user's id growth rate → isotonic curve per group →
reassign users by robust likelihood → repeat. Users with a single session combine three more clues: the run's
initial id block (initial users got ids 1..B_k), a Markov-chain behaviour mixture (section 7.1, refit at every
cutoff and matched to the id runs), and pending-session evidence (the unused id a user's next session leaves on their
own run's curve).
- Accuracy vs the index chunk (evaluation only): all users at the real cutoff 0.991, users with ≥2 sessions 0.998,
  **test users 0.996**. Behaviour-only runs reach ~0.94–0.96.

**Build (`final/build.py`, ~3.5 min → `work_final/`).** Index-free event table (sorted by uid, t, session, item); at
every pseudo-cutoff and the real cutoff: recovered runs, features with run := recovered run, theory model under each
run averaged with the run probabilities.

**Evaluation (`final/evalh.py`).** Active rows at the 20 cutoffs; churners weight 1, non-churners s0[recovered run]
with s0 = [0.1754, 0.1448, 0.1642, 0.2095] (MLE from test membership; labels 0–3 = index chunks 0, 3, 2, 1).
Metrics: weighted AUC, best balanced accuracy per cutoff, and **balanced accuracy at the rule** (flag q ≥ expected
churner share, decided from the model's own q, exactly as on the test).

| Model | wAUC | BA best | BA rule |
|---|---|---|---|
| Soft theory, recovered runs | 0.7540 | 0.6918 | 0.6879 |
| Hard theory, recovered runs | 0.7539 | 0.6919 | 0.6884 |
| Theory with index chunk (reference) | 0.7545 | 0.6921 | 0.6881 |
| **Final ensemble** (prior ×1/×2/×4 × soft/hard, logit average) | 0.7540 | — | **0.6895** (0.6907 at ×0.975) |

**Threshold sweep for the ensemble:** ×0.95 0.6898, **×0.975 0.6907**, ×1.00 0.6894, ×1.025 0.6875, ×1.05 0.6860
(q runs slightly high).

**What did not help (validation):** LightGBM boosted from the theory model (stops after 1–2 trees); LightGBM,
XGBoost and MLP alone (−0.002 to −0.006) or in blends (no gain); fitted stacking (−0.001, it moves the threshold);
Platt recalibration (−0.0006); tempered likelihoods and window variants as extra members; blending in behaviour-only
runs (no held-out gain).

**Calibration.** q is well calibrated overall (expected churner share 0.245 vs 0.242 observed) but slightly too flat
(realised BA − model-expected BA = +0.005). No inactive users are in the test.

**Public-board behaviour.** Public scores of our balanced-accuracy files sit 2.4–3.2σ above the model's expectation;
we checked file order, post-cutoff events, inactive users and selection effects and found nothing. Conclusion: luck
plus the slight under-dispersion; the model is at the information ceiling, and the public gap to first place (about
two public churners) is noise. We ruled out leaderboard probing and the original Sparkify dump as cheating.

## 7. Other model families

### 7.1 Behavioural-segment model (`noindex_solution.ipynb`, `experiments/`, commit b0fe9d7)
- A mixture of 4 Markov chains over pages (`experiments/segments3.py`: transitions by level with START/END states,
  plus session start hour), fitted by EM without labels or index. It recovers the runs for ~96% of test users. The
  theory model is averaged over segments, LightGBM is boosted from it, and the top 43% of test users are flagged.
  Validation 0.681; public 0.72156, private 0.67033.
- Not strictly index-free: `src/prep.py` sorts same-second events by the index, and the 43% share was tuned on
  index-weighted validation. Small look-ahead in the EM warm start (validation slightly optimistic only).
- `CHUNK_SOURCE=none` in `src/prep.py` pools everyone into one chunk (cache `work_none/`).
- Model comparison (`experiments/exp10–12`): GRU on raw clicks, TabM, RealMLP, MLP and logistic regression are all
  worse than LightGBM on the clean features; blends add < 0.001.

### 7.2 Blends and stacking (`experiments/exp17–20`)

| File / model | Validation | Public | Private |
|---|---|---|---|
| `blend_all.csv` (rank blend 2× index LightGBM + 0.5× segment LightGBM; uses the index) | 0.6902 | 0.72565 | 0.66938 |
| `blend_noindex.csv` (segments + causal segments + a little GRU) | 0.6783 | 0.72184 | 0.67098 |
| index LightGBM alone / theory with chunk alone | 0.6896 / 0.6897 | 0.72252 | 0.66653 |
| stacking meta-LightGBM | 0.6895 | not submitted | |

### 7.3 Activity hybrids (`balanced_accuracy_submissions.ipynb`, `final/*upgrade.py`, `submissions/upgrade/`)
- LightGBM trained on a lower-variance soft target (observed cancellation mixed with a risk proxy from the number of
  sessions in each 10-day window), blended with the theory forecasts. Strictly index-free (uses only `final/`
  modules and `work_final/`).
- Validation 0.6886–0.6887 vs 0.6899 for the theory ensemble on the same harness. 55 files submitted; the best public
  was 0.72600 (`hybrid_balanced`, `hybrid_proxy_consensus`, `hybrid_interactions`), private 0.66714–0.66902. Across
  all 55 files private scores span 0.661–0.671, inside the label-noise band.

### 7.4 Votes (`submissions/final/vote3_*`)
Majority of one file per family. `vote3_idx` = `v_idx_x1.00` (theory ensemble with index runs) + `hybrid_balanced` +
`blend_all`: public 0.72780, **private 0.66993 (ranked)**. Index-free versions (`vote3_indexfree_renewal`,
`vote3_indexfree_boundary`) scored 0.66524 / 0.66481 privately.

### 7.5 Early models (`src/`, root notebooks)
| Model | Grey-area info | Test-like wAUC | Validation BA |
|---|---|---|---|
| Theory q (index chunks, s0 transform) | yes | 0.7541 | 0.688 |
| LightGBM, all ~300 features | yes | 0.7516 | 0.688 |
| LightGBM clean (no index, no sampling inference) | no | — | 0.696 (natural population) |
| LightGBM clean, theory-free | no | — | 0.692 |
| Theory clean (pooled parameters) | no | — | 0.645 |

## 8. Calibration and thresholds

- **Early pipeline (`src/thresholding.py`):** Platt calibration on out-of-fold rows, then the s0 transform, then a
  threshold per target metric (balanced accuracy, F1, MCC, macro-F1/kappa, accuracy), chosen as the argmax of the
  *expected* metric over test users (labels ~ Bernoulli(q)) and checked on 20 test-like pseudo test sets. We made five
  files per model because the metric was not known at first.
- **How we identified the metric:** the five LightGBM files scored in the order of their expected *balanced accuracy*
  (and the accuracy file matched exactly); an all-zeros file scored exactly 0.5 = (TPR 0 + TNR 1)/2.
- **Final pipeline (`final/submit.py`):** flag q ≥ c·mean(q). mean(q) is the expected churner share, which maximises
  the model's expected balanced accuracy; validation puts the best c at 0.975.
- **Clean caveat:** only the balanced-accuracy threshold transfers from the natural population to the test, because
  balanced accuracy is prevalence-invariant.

## 9. Leaderboard log

| File | Public | Private | Note |
|---|---|---|---|
| `lgbm/lgbm_1_balanced_accuracy_t0.235.csv` | 0.71836 | 0.66803 | first LightGBM (index chunks) |
| `lgbm_clean/lgbm_clean_1_balanced_accuracy_t0.040.csv` | 0.69318 | 0.64835 | clean LightGBM |
| `lgbm_nt/lgbm_nt_1_balanced_accuracy_t0.040.csv` | 0.69919 | 0.64805 | clean, theory-free |
| `noindex/clean_generic_learned_page_risk.csv` | 0.69437 | 0.63170 | clean |
| `noindex/noindex_segments_balacc.csv` | 0.72156 | 0.67033 | behavioural segments |
| `theory_optimal/theory_1_balanced_accuracy_t0.230.csv` | 0.72106 | 0.66760 | first theory model (index chunks) |
| `index_combo/index_combo_balacc.csv` | 0.72252 | 0.66653 | uses the index |
| `noindex_causal/noindex_causal_balacc.csv` | 0.71969 | 0.67088 | causal segments |
| `multi_blend/blend_noindex.csv` | 0.72184 | 0.67098 | |
| `multi_blend/blend_all.csv` | 0.72565 | 0.66938 | uses the index |
| `lb_share/share_40.csv` | 0.71819 | 0.67338 | segment model, top 40% flagged (share scan 30–58%) |
| `final/soft_theory_x1.00.csv` | 0.72104 | 0.66716 | single theory model, recovered runs |
| `final/ens_theory_x1.00.csv` | 0.72374 | 0.66295 | **final index-free model** |
| `final/ens_theory_x0.975.csv` | 0.72117 | 0.66566 | same, validation-optimal threshold |
| `final/v_idx_x1.00.csv` | 0.72552 | 0.66528 | theory ensemble with index runs |
| `upgrade/hybrid/hybrid_balanced.csv` | 0.72600 | 0.66855 | activity hybrid |
| `upgrade/sampling/sampling_recency_partial_pool.csv` | 0.72237 | 0.67098 | best private of the upgrade batch |
| `final/vote3_idx.csv` | 0.72780 | **0.66993** | **ranked submission** |
| `final/vote3_indexfree_renewal.csv` | 0.72333 | 0.66524 | index-free vote |

Paths are relative to `submissions/`. Every scored submission is in `paper/latex/fig_data/kaggle_scores.parquet`.

**Kaggle mechanics.** The public board shows the best public score across all submissions. The private ranking uses
only the submissions selected by hand (up to 2); if none are selected, Kaggle picks the best public ones.

## 10. Submission folders

| Folder | Produced by | Content |
|---|---|---|
| `final/` | `final_submissions.ipynb` | final index-free ensemble at several thresholds, index variants, votes |
| `theory_optimal/` | `theory_optimal_submissions.ipynb` | theory model, 5 metric-targeted files |
| `theory_clean/` | `theory_clean_submissions.ipynb` | pooled theory model (no index), 5 files |
| `lgbm/` | `lgbm_submissions.ipynb` | LightGBM, 5 files |
| `lgbm_clean/` | `lgbm_clean_submissions.ipynb` | clean LightGBM, 5 files |
| `lgbm_nt/` | `lgbm_nt_submissions.ipynb` | clean, theory-free LightGBM, 5 files |
| `noindex/` | `noindex_solution.ipynb` | behavioural-segment model, clean model |
| `noindex_causal/`, `index_combo/`, `blend/`, `multi_blend/` | `experiments/exp13–20` | segment variants and blends |
| `lb_share/` | segment model | share scan, top 30–58% flagged |
| `upgrade/` | `balanced_accuracy_submissions.ipynb` | activity hybrids and sensitivity checks |
| `submission_theory.csv`, `submission_blend.csv` | `src/predict.py` | probability files (Kaggle rejects these) |

Most folders have their own README with thresholds and expected scores.

## 11. Code and how to re-run

| Path | Purpose |
|---|---|
| `final/data.py`, `final/build.py` | index-free tables; `true_chunk()` is the only place the index is read (evaluation only) |
| `final/runs.py` | run recovery from session ids |
| `final/theory2.py` | per-run theory model and its variants |
| `final/evalh.py` | test-like validation harness |
| `final/submit.py` | probabilities → threshold → CSVs |
| `final/exp_*.py` | experiments behind the ensemble (models, blends, priors, recalibration, index model) |
| `src/prep.py`, `src/features.py`, `src/dataset.py` | early pipeline: event tables, point-in-time features, cached training set (`work/`) |
| `src/theory.py`, `src/selection.py` | theory model; test-sampling fit (s0, bootstrap, shrinkage) |
| `src/cv.py`, `src/modeling.py`, `src/thresholding.py` | grouped CV, LightGBM helpers, metric-specific thresholds |
| `src/threshold_submissions.py`, `src/clean_submissions.py`, `src/predict.py` | scripts that write the early submission folders |
| `experiments/` | behavioural segments, GRU/TabM, blends, stacking (`evalkit.py` is their shared evaluation) |
| `churn_solution.ipynb` | analysis notebook: discoveries, theory model, model comparison, thresholds |
| `final_presentation.ipynb` | presentation notebook |
| `exploration.ipynb` | first data exploration |

- **Final model:** run `final_submissions.ipynb` (set `REBUILD = True` to rebuild `work_final/`).
- **Early models:** `python src/threshold_submissions.py`, `python src/clean_submissions.py`,
  `python src/predict.py --blend`, or run the matching notebook. The submission notebooks were generated from `src/`
  and write byte-identical files to the scripts; if `src/` changes, update the notebooks to match.
- **Notebooks** are executed with
  `python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 <nb>`.
- **Paper figures:** `python paper/latex/make_figs.py`; build with `pdflatex main && bibtex main && pdflatex main &&
  pdflatex main` in `paper/latex/`.

## 12. Reproducibility rules (keep these)

- **Row order.** Polars `group_by`/`join` order isn't guaranteed: sort by uid and use `join(..., maintain_order="left")`
  wherever rows are aligned by position.
- **Float sums** depend on memory chunking in polars; sums of cancel probability and song length use integer units
  (`PC_UNIT = 1e12`, `LEN_UNIT = 1e5`).
- **Low-cardinality float means** (per run × level) use numpy (`features._group_stats`).
- **Cancelled users** are removed with `filter(~is_in)`, not an anti-join, so `.last()` keeps time order.
- **Categorical codes:** dense rank (`encode_cats`). **LightGBM:** `deterministic=True, force_col_wise=True`.
- **Submission ids:** `write_submission` joins with `maintain_order="left"` to keep the example's order; the
  catch-all user must be filled with 0.
- **Bootstrap:** rows sorted by uid before the seeded bootstrap.

## 13. Environment

- **Machine:** Windows 11, Intel Core Ultra 9 275HX (24 threads), 32 GB RAM, RTX 5070 Laptop (12 GB, CUDA 13).
- **Python 3.14.7:** polars 2.2.0, pandas 3.0.5, pyarrow 25.0.1, numpy 2.5.2, scipy 1.18.0, scikit-learn 1.9.0,
  lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, torch 2.14+cu130, optuna 5.1.0, duckdb 2.0.1, nbconvert 7.17.1.
  `experiments/exp12_tabdl.py` also needs pytabkit.
- **Console:** printing polars tables on Windows needs `PYTHONIOENCODING=utf-8`.

## 14. Conventions

- **Goal:** we aimed to win the competition, with no limit on time or compute.
- **One notebook per set of submission files**, each writing its own folder under `submissions/`.
- **Keep old work:** we don't delete existing pipelines or results; new work goes in new files.
- **No index as a model input** in anything called index-free; index-based files are labelled.
- **Clean variants** (no index, no test-sampling inference) exist because we wanted a leakage-free reference.
- **No leaderboard probing:** we never flipped individual users to read their labels from the public score.
- **Naming:** no judgement words like "suboptimal" in file names (LightGBM = `lgbm`).
- **Documentation:** describe all work as the team's; no per-person attributions.
