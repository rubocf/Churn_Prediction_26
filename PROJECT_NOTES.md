# Churn Prediction 26/27: project notes

Shared memory for this project (you + Claude). Last updated 2026-11-27. **Read this first when resuming**, and update
it whenever something important changes (new scores, decisions, files).

Contents: 1 Status · 2 Leaderboard log · 3 Task and data · 4 Discoveries · 5 The theory model · 6 Features and
training setup · 7 Model results · 8 Calibration, selection and thresholds · 9 Submission files · 10 Code and how to
re-run · 11 Reproducibility rules and bugs fixed · 12 Environment · 13 Decisions and user preferences · 14 Ideas for
the clean model · 15 Open questions

---

## 1. Status

- **Metric:** balanced accuracy on 0/1 labels (the same number as ROC-AUC computed on 0/1 labels). Kaggle **rejects
  probability files**; only 0/1 is accepted.
- **Best public score:** 0.71836, original LightGBM, balanced-accuracy threshold.
- **Clean LightGBM:** 0.69318. "Clean" means no original-index information and no inference from test-file
  membership.
- **Cheating concern:** the user worried that the two grey-area tricks (sections 4.3, 4.6) may count as cheating, so
  the final selection may be the clean model. To be confirmed with the instructor.
- **Clean theory-free LightGBM** (2026-11-27): `submissions/lgbm_nt/`, validation AUC 0.7531, balanced acc.
  0.692 (vs 0.7588 / 0.696 with theory features). **Public 0.69919**, best clean score so far (clean with theory:
  0.69318). The 0.006 gap is within public-board noise; validation still slightly favours the theory version.
- **Not submitted yet:** the theory-model files, files 2–5 of the theory-free set, and any improved clean model.
- **Git:** nothing committed (branch `first_try_ruben`). `work/` and `__pycache__/` are git-ignored.

## 2. Leaderboard log (public)

| Date | File | Public score |
|---|---|---|
| 2026-11-26 | `submissions/lgbm/lgbm_1_balanced_accuracy_t0.235.csv` | **0.71836** |
| 2026-11-26 | `submissions/lgbm/lgbm_2_f1_t0.245.csv` | 0.71778 |
| 2026-11-26 | `submissions/lgbm/lgbm_3_mcc_t0.280.csv` | 0.71371 |
| 2026-11-26 | `submissions/lgbm/lgbm_4_macro_f1_kappa_t0.325.csv` | 0.68180 |
| 2026-11-26 | `submissions/lgbm/lgbm_5_accuracy_t0.500.csv` | 0.57322 |
| 2026-11-26 | `submissions/lgbm_clean/lgbm_clean_1_balanced_accuracy_t0.040.csv` | 0.69318 |
| 2026-11-26 | `submissions/lgbm_clean/lgbm_clean_5_accuracy_t0.530.csv` (predicts all 0) | 0.50000 |
| 2026-11-27 | `submissions/lgbm_nt/lgbm_nt_1_balanced_accuracy_t0.040.csv` (clean, theory-free) | **0.69919** |
| 2026-11-26 | `submissions/lgbm/lgbm_probabilities.csv` | rejected (not 0/1) |

**How the metric was identified.** The five scores follow the *balanced accuracy* column of the LightGBM README:
predicted 0.678 / 0.677 / 0.672 / 0.657 / 0.573, observed 0.718 / 0.718 / 0.714 / 0.682 / 0.573 (same order, and the
accuracy file matches exactly). An all-zeros file scored exactly 0.5 = (TPR 0 + TNR 1) / 2. Under plain accuracy it
would score about 0.77; under F1, 0.

**Why the scores sit above the estimates.** Public scores run about 0.04 above the expected values. The public board
uses only part of the test set (noise), and the ordering matched. The clean validation estimate (0.696) matched its
public score (0.693) closely.

**Kaggle mechanics.** The public board always shows your best public score across all submissions; it can't be
hidden or chosen. The final (private) ranking uses only the submissions you *select* (usually up to 2). If none are
selected, Kaggle picks the best public ones. To compete clean, select only clean files. Hosts can delete submissions
on request.

**ROC-AUC on 0/1 labels.** The ROC curve has a single corner at (FPR, TPR), so AUC = (TPR + 1 − FPR) / 2 = balanced
accuracy. Probabilities would score higher (the within-group ranking is kept), but Kaggle doesn't accept them here.

## 3. Task and data

- **Description (`description.txt`):** churn data for audio streaming. A churner visits page "Cancellation
  Confirmation". Cutoff 2018-11-20: predict churn in the 10 days after the cutoff for the test users.
- **`data/train.parquet`:** 17,499,636 events, 19,140 users.
- **`data/test.parquet`:** 4,393,179 events, 2,904 ids (2,903 real users + catch-all).
- **Time range:** both files cover 2018-10-01 → 2018-11-20 00:00:00, and train and test users are disjoint. Train has
  no post-cutoff data, so labels come from pseudo-cutoffs.
- **Columns:** status, gender, firstName, level (free/paid), lastName, userId, ts (ms), auth, page, sessionId,
  location, itemInSession, userAgent, method, length (null when not a song), song, artist, time, registration,
  `__index_level_0__` (original pandas row index).
- **Pages (train counts):**

  | Page | Count | Page | Count |
  |---|---|---|---|
  | NextSong | 14.3M | Help | 89k |
  | Thumbs Up | 789k | Upgrade | 38k |
  | Home | 645k | About | 33k |
  | Add to Playlist | 410k | Save Settings | 20k |
  | Roll Advert | 285k | Error | 17k |
  | Add Friend | 262k | Submit Upgrade | 11k |
  | Logout | 205k | Submit Downgrade | 4.4k |
  | Thumbs Down | 165k | Cancel | 4,271 |
  | Downgrade | 124k | Cancellation Confirmation | 4,271 |
  | Settings | 101k | | |

  Test also has Login, Register and Submit Registration (logged-out events).
- **Test users:** no test user has cancelled before the cutoff, so the test set is drawn from users still subscribed.
  There are no Cancel events in test.
- **Catch-all user:** userId `1261737` (test file only) holds all 653,681 logged-out/guest events. It's in the
  submission and is always predicted 0.
- **`example_submission.csv`:** `id,target`, 2,904 rows, random 0/1 values. Submissions must keep these ids. We keep
  the same order too.
- **Static attributes:** gender, location, userAgent and registration are constant per user. They're random
  attributes in the simulator and carry no signal.

## 4. Key discoveries (EDA)

### 4.1 The data is Eventsim-simulated
Eventsim is the open-source generator behind the "Sparkify" datasets. Each user clicks through pages according to a
Markov chain of probabilities that depends on the level (free/paid). Sessions start with user-specific frequency.

### 4.2 How churn happens
- **Gateway pages.** *Cancel* is reached only from 4 pages, and *Cancel* is always followed by *Cancellation
  Confirmation*. Page before Cancel: Downgrade 1,788, Roll Advert 1,300, Settings 714, Thumbs Down 469.
- **P(next page = Cancel | page, level), by chunk.** The rate is constant over tenure and calendar time:

| Page (level) | Chunk 0 | Chunk 1 | Chunk 2 | Chunk 3 |
|---|---|---|---|---|
| Downgrade (paid) | 0.0100 | 0.0339 | 0.0223 | 0.0050 |
| Roll Advert (free) | 0.0009 | 0.0098 | 0.0048 | 0.0013 |
| Roll Advert (paid) | 0.0057 | 0.0491 | 0.0136 | 0.0038 |
| Settings (free) | 0.0043 | 0.0201 | 0.0100 | 0.0038 |
| Settings (paid) | 0.0053 | 0.0208 | 0.0109 | 0.0012 |
| Thumbs Down (free) | 0.0011 | 0.0123 | 0.0053 | 0.0013 |
| Thumbs Down (paid) | 0.0010 | 0.0099 | 0.0045 | 0.0014 |

- **Per session (start level → cancel probability, level-switch probability, mean events):**

| Chunk | Free session | Paid session |
|---|---|---|
| 0 | cancel 0.0053, switch 0.097, 49 events | cancel 0.0178, switch 0.033, 130 events |
| 1 | 0.0896, 0.140, 67 | 0.0867, 0.074, 75 |
| 2 | 0.0233, 0.062, 49 | 0.0431, 0.071, 82 |
| 3 | 0.0051, **0.344**, 71 | 0.0038, 0.007, 84 |

  Levels change only within sessions (0 jumps between sessions). Per-session hazards are stationary week to week.
  An apparent upward trend was only the population shifting from free to paid.

### 4.3 Four simulator runs ("chunks") — GREY AREA
- **How it shows.** Sorting train and test together by `__index_level_0__`, timestamps run Oct 1 → Nov 20, then
  jump back to Oct 1, three times. That gives 4 blocks of disjoint users.
- **Boundaries** (last index of chunks 0, 1, 2): 16,470,805 · 20,998,015 · 22,612,207.

| Chunk | Users | Train / test | Churned by cutoff | 50-day churn rate | Rows removed after cutoff (index gap) |
|---|---|---|---|---|---|
| 0 | 14,814 | 12,737 / 2,077 | 2,070 | 14% | 3,407,886 |
| 1 | 2,317 | 2,074 / 243 | 1,349 | 58% | 113,289 |
| 2 | 2,443 | 2,143 / 300 | 718 | 29% | 247,654 |
| 3 | 2,469 | 2,186 / 283 | 134 | 5% | (end of file) |

- **Gap sizes.** They match about 11 days (11-20 → 12-01) of each block's normal activity: post/pre ratio 0.999,
  0.893, 0.991.
- **Session IDs** restart per block: max 207,018 vs 18,740 / 29,078 / 37,675.
- **Recoverable without the index.** A depth-6 tree on thumbs-down share, max sessionId and number of events
  recovers the chunk with 91% accuracy.
- **10-day churn among subscribed users,** by chunk: ~3.3%, 12–18%, ~6.6%, ~1% (about 4–5% overall).

### 4.4 Users differ only in session frequency
- **No user effect on page mix.** Pearson dispersion of per-user page shares ≈ 1.0 (pure binomial noise) for Thumbs
  Down/Up, Downgrade, Roll Advert, Help, Error, Home, Logout and NextSong. Add Friend (~1.8) and Settings (~1.2) come
  from self-transitions in bursts, not preferences.
- **No user effect on session length** (dispersion 0.96–0.97).
- **Session frequency varies about 5× across users.** Mean hours between sessions: 5th/50th/95th percentile ≈
  17–24 / 58–64 / 110–114. The within-user coefficient of variation of gaps is ≈ 0.85.
- **Consequence:** risk ≈ session rate × per-session hazard(chunk, level). Ratio features (thumbs-down share etc.)
  are noise.

### 4.5 Session IDs
They're global per chunk and assigned when the *previous* session ends (Spearman 0.998 with the previous session's
end). The "missing" IDs before the cutoff are each user's pending next session. That reveals only silent attrition or
an in-progress session, not churn, so there is no leak.

### 4.6 How the test set was sampled — GREY AREA
- **The clue.** Among the 17,772 users subscribed at the cutoff, the share that ended up in test rises with churn
  risk: ~20% of users active yesterday versus ~8% of users idle 4+ weeks, and by chunk 15% (chunk 3) to 25–40%
  (chunk 1).
- **Model fitted by maximum likelihood:** P(test | x) = s1·p + s0[chunk]·(pa − p), where p = P(churn in window) and
  pa = P(active in window) come from the theory model.
  - s1 = 1.0 (every churner is in test; the unconstrained estimate is 1.16, not significant).
  - s0 per chunk (MLE) = 0.1754, 0.2343, 0.1628, 0.1421; bootstrap SE 0.0042, 0.0242, 0.0132, 0.0091; global 0.1707.
  - Per-chunk vs global: LR = 18.4, df 3, p ≈ 0.0004.
  - Empirical-Bayes shrunk values used: **0.1753, 0.2111, 0.1640, 0.1442**.
- **Fit check.** By decile of churn risk the predicted test share matches the observed (e.g. 0.290 vs 0.288 in the
  top decile). An adversarial LightGBM boosted from this formula found no extra structure (log-loss 0.42868 →
  0.42865).
- **Implications:**
  - The test is ~23% churners (expected 674–686 churners among 2,903).
  - Training rows are restricted to users active in [T, T+10d).
  - Test probability: q = r / (r + s0[chunk]·(1 − r)), with r = P(churn | active).

## 5. The theory model (`src/theory.py`, used via `features.theory_features`)

- **Exposure.** Existing users (registered before 10-01) are exposed from 2018-10-01. New users (307) are exposed from
  their first session, which isn't counted because it's forced at registration. This exposure fix was worth +0.005
  AUC over measuring from the first observed session.
- **Session rate.** Gamma prior per chunk, fitted by moments (subtracting Poisson noise), on users with ≥14 days of
  exposure. Posterior Gamma(a + N, b + E). The number of future sessions in the window is negative binomial.
- **Effective horizon.** 10 days expressed in "average history days" using weekday weights (Mon..Sun 1.037, 1.162,
  1.137, 1.158, 1.142, 0.730, 0.635). The test cutoff gives 10.45.
- **Level chain.** 2 states (free/paid). Each session cancels with h(chunk, level) and switches with sw(chunk, level).
  S_n(L0) = survival through n sessions via 2×2 matrix powers.
- **In-progress session.** P(session still running | minutes since last event) by bins ≤2, 5, 10, 20, 30, 60, 120, >120
  = 0.989, 0.982, 0.812, 0.263, 0.074, 0.012, 0.0012, 0. A running session adds one memoryless session and
  guarantees the user is active. About 7% of active users are mid-session at a midnight cutoff.
- **Outputs:**
  - p = 1 − E[S_N]
  - pa = P(≥1 session) (adjusted for the in-progress session)
  - r = p/pa (`th_pcond`)
  - variants using the last 28 and 14 days, and a no-switch variant
- **Ablations (mean AUC over 31 cutoffs):** level chain +0.0015, conditioning on active +0.0014, in-progress session
  +0.0004. A log-normal prior equals the Gamma prior. Prior strength ×0.5 / ×2, a per-level prior and horizon 11 all
  changed results by ≤0.0007.
- **Calibration.** The theory model is calibrated per chunk at training cutoffs: observed/predicted churn ≈ 1.01,
  1.03, 1.00, 0.97.

## 6. Features and training setup

- **Pseudo-cutoffs:** daily T = 2018-10-08 … 2018-11-10 (34). Features use events with t < T. Label: Cancellation
  Confirmation in [T, T+10d). The test features use T = cutoff + 1 s.
- **Training population:**
  - Original: subscribed at T **and** active in the window → 489,004 rows, 5.43% churn.
  - Clean: everyone subscribed at T → 606,355 rows, 4.38% churn.
- **Features (`features._features_at` + `session_model_features` + `theory_features`, ~300 after `prepare`):**
  - counts of every page in the last 1/3/7/14/28 days and the full history
  - full-history counts converted to per-day rates, since test history is 50 days versus ≤40 in training
  - events, sessions, active days, listening length per window
  - recency: days since last event, song, session, upgrade/downgrade, gateway pages
  - level now, paid fraction, level changes
  - session stats: length mean/median/max/std, duration, gaps mean/median/std/max/last
  - cancel-hazard sums (gateway visits × P(cancel | page, level, chunk)) and trends
  - session-model features: per-level session counts, expected hazards, Bayes and chain probabilities
  - theory outputs (`th_*`), chunk, cut weekday
  - state/os/browser (noise, kept)
  - excluded: uid, T, y, n_future, active_fut, is_test, obs_days, ds_first
- **Cross-validation:** 5 folds grouped by user (seed 0), with out-of-fold predictions for all rows. Early stopping
  uses held-out rows with T ≥ 2018-10-22. Validation = mean per-cutoff AUC over the 20 cutoffs 2018-10-22 … 11-10.
  "Test-like wAUC" weights non-churners by s0[chunk].
- **LightGBM params:** lr 0.02, num_leaves 31, min_child_samples 200, feature_fraction 0.5, bagging 0.8 every
  iteration, lambda_l2 10, deterministic=True, force_col_wise=True.
  - Original: OOF best iterations [111, 122, 143, 224, 144] → final 163 rounds.
  - Clean: [208, 201, 259, 208, 259] → 249 rounds.
  - Both: final model averages 5 seeds.

## 7. Model results (validation, 20 pseudo-cutoffs)

| Model | Grey-area info | AUC | Test-like wAUC | Balanced acc. at best threshold |
|---|---|---|---|---|
| Theory q (s0 transform) | yes | 0.7628 | 0.7541 | 0.688 (test-like) |
| LightGBM boosted from theory | yes | 0.7629 | 0.7543 | — |
| LightGBM, 44 compact features | yes | 0.7612 | 0.7530 | — |
| LightGBM, all 300 features | yes | 0.7598 | 0.7516 | 0.688 (test-like) |
| **LightGBM clean** | no | 0.7588 (all subscribed) | — | **0.696** |
| Theory clean (pooled parameters) | no | 0.6977 (all subscribed) | — | 0.645 |
| LightGBM clean, theory-free (226 features) | no | 0.7531 (all subscribed) | — | 0.692 |

- **Early baselines:** LightGBM on raw features 0.750 (temporal holdout) and 0.755 (grouped CV). The first
  closed-form feature reached 0.756 alone, which led to the theory model.
- **Comparability.** The clean numbers use all subscribed users, so their AUC isn't directly comparable with the
  window-active numbers.

## 8. Calibration, selection transform and thresholds (`src/thresholding.py`)

1. **Platt calibration.** logit(r') = a + b·logit(r), fitted on validation/out-of-fold rows with T ≥ 10-22.
2. **Test probability (original models only):** q = r'/(r' + s0[chunk](1 − r')).
3. **Thresholds.** Grid 0.02–0.90, step 0.005. Each target metric gets its own threshold:
   - **Original:** argmax of the *expected* metric over test users (labels ~ Bernoulli(q)), checked on 20 test-like
     pseudo test sets.
   - **Clean:** argmax of the metric on validation (natural population).
4. **Targets:** balanced accuracy, F1, MCC, macro-F1 (Cohen's kappa peaks at nearly the same threshold), accuracy.
5. **Clean caveat:** only the balanced-accuracy threshold transfers to the test set, because balanced accuracy is
   prevalence-invariant. The other clean files are tuned for ~4% churn while the test has ~23%; the clean
   accuracy-optimal files predict no churners.

## 9. Submission files

**`submissions/theory_optimal/`** (expected scores on test; s0 transform applied):

| File | Threshold | Ones | Accuracy | F1 | Macro-F1 | Balanced acc. | MCC | Kappa |
|---|---|---|---|---|---|---|---|---|
| theory_1_balanced_accuracy_t0.230 | 0.230 | 1227 | 0.670 | 0.497 | 0.626 | **0.680** | 0.308 | 0.280 |
| theory_2_f1_t0.250 | 0.250 | 1089 | 0.695 | **0.498** | 0.639 | 0.679 | 0.313 | 0.296 |
| theory_3_mcc_t0.290 | 0.290 | 869 | 0.730 | 0.492 | 0.654 | 0.671 | **0.317** | 0.312 |
| theory_4_macro_f1_kappa_t0.325 | 0.325 | 721 | 0.749 | 0.479 | **0.657** | 0.660 | 0.314 | **0.314** |
| theory_5_accuracy_t0.500 | 0.500 | 221 | **0.781** | 0.290 | 0.580 | 0.576 | 0.242 | 0.198 |

**`submissions/lgbm/`:**

| File | Threshold | Ones | Accuracy | F1 | Macro-F1 | Balanced acc. | MCC | Kappa |
|---|---|---|---|---|---|---|---|---|
| lgbm_1_balanced_accuracy_t0.235 | 0.235 | 1232 | 0.668 | 0.494 | 0.623 | **0.678** | 0.304 | 0.277 |
| lgbm_2_f1_t0.245 | 0.245 | 1173 | 0.678 | **0.495** | 0.629 | 0.677 | 0.306 | 0.283 |
| lgbm_3_mcc_t0.280 | 0.280 | 968 | 0.712 | 0.491 | 0.645 | 0.672 | **0.308** | 0.298 |
| lgbm_4_macro_f1_kappa_t0.325 | 0.325 | 748 | 0.742 | 0.474 | **0.651** | 0.657 | 0.304 | 0.303 |
| lgbm_5_accuracy_t0.500 | 0.500 | 212 | **0.780** | 0.282 | 0.576 | 0.573 | 0.237 | 0.192 |
| lgbm_probabilities.csv | — | — | rejected by Kaggle | | | | | |

**`submissions/lgbm_clean/`** (validation scores on the natural population):

| File | Threshold | Ones | Validation score |
|---|---|---|---|
| lgbm_clean_1_balanced_accuracy_t0.040 | 0.040 | 1214 | balanced acc. 0.696 |
| lgbm_clean_2_f1_t0.110 | 0.110 | 258 | F1 0.208 |
| lgbm_clean_3_mcc_t0.075 | 0.075 | 576 | MCC 0.176 |
| lgbm_clean_4_macro_f1_kappa_t0.125 | 0.125 | 197 | macro-F1 0.583 |
| lgbm_clean_5_accuracy_t0.530 | 0.530 | 0 | accuracy 0.959 (all zeros) |

**`submissions/lgbm_nt/`** (clean and theory-free; validation scores on the natural population):

| File | Threshold | Ones | Validation score |
|---|---|---|---|
| lgbm_nt_1_balanced_accuracy_t0.040 | 0.040 | 1313 | balanced acc. 0.692 |
| lgbm_nt_2_f1_t0.105 | 0.105 | 289 | F1 0.204 |
| lgbm_nt_3_mcc_t0.055 | 0.055 | 932 | MCC 0.172 |
| lgbm_nt_4_macro_f1_kappa_t0.110 | 0.110 | 257 | macro-F1 0.579 |
| lgbm_nt_5_accuracy_t0.520 | 0.520 | 0 | accuracy 0.959 (all zeros) |

Dropped 56 features: `th_*`, session-model hazards/Bayes/chain (`h_*`, `eh_*`, `ehnow_*`, `p_ehnow_*`, `srate_bayes`,
`p_bayes*`, `p_active_bayes`, `p_chain*`, `p_act_chain*`), cancel-hazard sums (anything with `haz`, `pchurn_*`) and
`chunk`. Top features by gain: `c_thumbs_down_28`, `gw_roll_advert_paid_all`, `tu_per_ev_all`, `ads_per_song_all`,
`c_thumbs_down_all`, which are likely chunk proxies plus gateway-page counts.

**`submissions/theory_clean/`:**

| File | Threshold | Ones | Validation score |
|---|---|---|---|
| theory_clean_1_balanced_accuracy_t0.035 | 0.035 | 1602 | balanced acc. 0.645 |
| theory_clean_2_f1_t0.075 | 0.075 | 499 | F1 0.152 |
| theory_clean_3_mcc_t0.050 | 0.050 | 1024 | MCC 0.122 |
| theory_clean_4_macro_f1_kappa_t0.095 | 0.095 | 280 | macro-F1 0.547 |
| theory_clean_5_accuracy_t0.325 | 0.325 | 0 | accuracy 0.959 (all zeros) |

**Probability files** (Kaggle rejects these): `submissions/submission_theory.csv` (theory q, mean 0.236) and
`submission_blend.csv` (70% theory / 30% GBM residual in logit space, correlation 0.99995).

**Platt parameters (a, b):** theory (0.046, 1.024); lgbm (0.112, 1.047); theory clean (−0.447, 0.886); lgbm clean
(0.046, 1.019).

**File changes on 2026-11-26.** LightGBM files from before the reproducibility fixes differed by 22–42 labels per
file; the current ones are final and reproducible. The folder was renamed `lgbm_suboptimal` → `lgbm` at the user's
request. The theory files never changed.

## 10. Code and how to re-run

| Path | Purpose |
|---|---|
| `churn_solution.ipynb` | Main analysis notebook: EDA, discoveries, model comparison, threshold analysis (reads the folders; writes `submission_theory.csv`) |
| `theory_optimal_submissions.ipynb` | Self-contained → `submissions/theory_optimal/` (~30 s) |
| `lgbm_submissions.ipynb` | Self-contained → `submissions/lgbm/` (~2.5 min) |
| `theory_clean_submissions.ipynb` | Self-contained → `submissions/theory_clean/` (~1 min) |
| `lgbm_clean_submissions.ipynb` | Self-contained → `submissions/lgbm_clean/` (~4 min) |
| `lgbm_nt_submissions.ipynb` | Clean, no theory features → `submissions/lgbm_nt/` (~2.5 min). Imports helpers from `src/` (not self-contained); the feature filter lives in the notebook |
| `src/prep.py` | Loads parquet into a compact event table + user table (cached in `work/`), chunk boundaries |
| `src/features.py` | Point-in-time features, labels, `build_dataset` |
| `src/theory.py` | Session table, theory model |
| `src/selection.py` | s0 fit, bootstrap, shrinkage |
| `src/thresholding.py` | Metrics, expected/pseudo-test curves, Platt |
| `src/dataset.py` | Builds and caches `work/train_v5.parquet` / `test_v5.parquet` |
| `src/modeling.py` | `prepare` (count → rate), feature list |
| `src/cv.py` | Grouped CV with OOF predictions, weighted AUC, s0 |
| `src/predict.py` | Probability submissions (`--blend` also writes the blend) |
| `src/threshold_submissions.py` | Writes the `theory_optimal/` and `lgbm/` folders (identical to the notebooks) |
| `src/clean_submissions.py` | Writes the `theory_clean/` and `lgbm_clean/` folders (identical to the clean notebooks) |
| `.gitignore` | `work/`, `__pycache__/` |
| `exploration.ipynb`, `proyect_notebook.ipynb` | The user's own notebooks (empty; never touched) |

- **How to run.** From the project folder: `python src/threshold_submissions.py`, `python src/clean_submissions.py`,
  `python src/predict.py --blend`, or run any notebook top to bottom.
- **Generated notebooks.** The four submission notebooks were generated from `src/` with `inspect.getsource` by
  scripts in Claude's temporary scratchpad, which may be gone. If `src/` changes, the notebooks must be regenerated or
  edited to match.
- **Verified.** Each notebook, run from scratch with its folder deleted, writes byte-identical files to its `src`
  script.
- **Deep-dive document** (ideas for the clean model): https://claude.ai/artifact/Nuu9qtduHSCPHCuoPm45KJ

## 11. Reproducibility rules and bugs fixed (keep these)

- **Row order.** Polars `group_by`/`join` row order isn't guaranteed. Sort by uid and use
  `join(..., maintain_order="left")` where rows are aligned by position (e.g. `theory_features`). The old alignment
  was checked and was correct (values matched to 3e-14).
- **Float sums.** Polars float sums depend on memory chunking (cached vs freshly built tables gave `len_all`
  differences of 0.125). Sums of cancel probability and song length are now done in integer units (`PC_UNIT = 1e12`,
  `LEN_UNIT = 1e5`).
- **Low-cardinality float means** (per chunk × level) use numpy (`features._group_stats`).
- **Order-preserving filter.** Cancelled users are removed with `filter(~is_in)`, not an anti-join, so `.last()`
  (current level) relies on time order.
- **Categorical codes:** `encode_cats` uses dense rank (deterministic).
- **LightGBM:** `deterministic=True, force_col_wise=True`.
- **Submission ids.** `write_submission` joins with `maintain_order="left"` to keep the example's id order.
- **Single group.** The prior loop uses `np.unique(ch)` so it works with one pooled group (clean pipeline).
- **Bootstrap:** rows are sorted by uid before the seeded bootstrap.

## 12. Environment

- **Machine:** Windows 11, Intel Core Ultra 9 275HX (24 threads), 32 GB RAM, RTX 5070 Laptop (12 GB, CUDA 13).
- **Python 3.14.7:** polars 2.2.0, pandas 3.0.5, pyarrow 25.0.1, numpy 2.5.2, scipy 1.18.0, scikit-learn 1.9.0,
  lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, torch 2.14+cu130, optuna 5.1.0, duckdb 2.0.1, nbconvert 7.17.1.
  Claude installed polars, duckdb and optuna.
- **Console:** printing polars tables needs `PYTHONIOENCODING=utf-8` (cp1252 console otherwise crashes).
- **Notebooks:** executed with
  `python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 <nb>`.

## 13. Decisions and user preferences

- **Goal** (CLAUDE.md): win the competition; time and resources aren't constrained.
- **Separate notebooks:** the user wants one notebook per set of submission files.
- **Naming:** no "suboptimal" in names (LightGBM = `lgbm`).
- **Keep old work:** don't delete existing processes or results; add new files instead.
- **Clean variants:** the user worries about leakage. Clean variants exist; the final selection may be clean only.
- **Thresholds:** five metric-targeted 0/1 files per model, each threshold a real optimum for one metric.

## 14. Ideas to improve the clean model (prioritised)

Judge each idea on validation balanced accuracy over the 20 cutoffs. It matched the leaderboard (0.696 vs 0.693), so
use the leaderboard only as a final check.

| # | Idea | Expected gain (balanced acc.) | Effort |
|---|---|---|---|
| 1 | Behavioural segments: cluster users on page-mix rates (GMM/k-means, k = 2–6) and feed soft memberships as features; possibly sessionId-range features (ask the instructor) | +0.005 to +0.015 | Medium |
| 2 | Drop or down-weight users inactive ≥14–21 days before the cutoff when training; or a two-stage model P(active) × P(churn \| active) learned from history | +0.003 to +0.010 | Low |
| 3 | Per-segment theory model (or a per-user hazard from own gateway visits, shrunk), using P(churn \| active); stack into LightGBM | +0.003 to +0.010 | High |
| 4 | Feature pruning (permutation importance) + small Optuna search; class weighting | +0.001 to +0.004 | Medium |
| 5 | Ensemble: CatBoost, XGBoost (GPU), logistic regression on theory features; 10–20 seeds | +0.001 to +0.003 | Low |
| 6 | Per-segment thresholds, or a rank-based threshold (fixed share of churners) | 0 to +0.003 | Low |
| 7 | Later cutoffs only (history closer to the test's 50 days), weight Tuesday cutoffs, 9/11-day horizons | small | Low |
| 8 | Sequence features: last-session pages, session time of day, sessions trend (7 vs prior 21 days) | small | Medium |

Gains are rough and don't simply add. A realistic clean target is about 0.70–0.71, still below the 0.718 that used the
index.

## 15. Open questions

- Does the instructor allow `__index_level_0__` (chunks) and the test-sampling inference? Is sessionId-range
  segmentation acceptable?
- Which submissions to select for final evaluation (clean only, or original)?
- Theory-model files haven't been submitted yet (expected to match or slightly beat LightGBM).
