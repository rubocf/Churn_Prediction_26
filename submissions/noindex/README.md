# Index-free model: churn prediction without the hidden row index

**Kaggle public leaderboard (balanced accuracy): `noindex_segments_balacc.csv` → 0.72156**

This folder holds a submission that never reads the leftover pandas row index (`__index_level_0__`). This README
explains why we built it, how it works, and how it compares with the original pipeline.

| File | What it is |
|---|---|
| `noindex_segments_balacc.csv` | 0/1 labels (1 = churns), tuned for balanced accuracy: 1,256 of 2,904 users flagged |
| `noindex_segments_prob.csv` | The same model's churn probabilities, before thresholding |

---

## 1. Why a second model?

The original pipeline (`src/`, notebook `churn_solution.ipynb`) found that the training and test files still contain
the organizers' original row number, `__index_level_0__`. Sorted by that number, the timestamps restart three times.
The data is really **four separate simulator runs glued together** ("chunks"). The runs have very different churn
rates: between 5% and 58% of users churn over the 50 days.

The chunk taken from that index is the single most valuable piece of information in the original model:

| Model (validation, see section 4) | Best balanced accuracy |
|---|---|
| Original theory model, using the index chunk | 0.691 |
| Same features with the chunk simply removed | 0.616 |

The index column is an accident of how the data was exported, not real customer information. We wanted a model that
does not depend on that artifact, which is easier to defend in the presentation, and we wanted to see how much of the
score we could keep.

## 2. The idea: rediscover the groups from behaviour

Each simulator run uses different settings. The same settings cause different *behaviour*, so users from different
runs leave different fingerprints in ordinary columns:

* **Which page follows which.** The simulator is a Markov chain over pages (NextSong → Thumbs Up → NextSong → …). The
  transition probabilities differ between runs and between free and paid users.
* **Session length.** For example, paid sessions average about 128 events in one run and 70–85 in the others.
* **Time of day.** In one run 32% of sessions start in the afternoon, against 42% in the others.

Profile columns (registration date, gender, device, US state) turned out to be identical across runs, so they don't
help.

### The segment model (`experiments/segments3.py`)

We fit a **mixture of 4 Markov chains** to every user's event history. This is unsupervised: it never sees the
index or the churn labels. For each user we count:

* every page-to-page transition inside a session, separately for free and paid, including a START state at the
  beginning of a session and an END state at its end;
* the hour at which each session started.

The EM algorithm then finds 4 groups ("segments"). Each has its own transition probabilities and hour profile. For
every user it returns the probability of belonging to each segment.

**How well does it recover the true runs?** We checked against the index chunk, for evaluation only:

| Users with… | Page counts only | Markov chain + session end + hour |
|---|---|---|
| fewer than 50 events | 68% correct | 73% |
| 200–1,000 events | 92% | 96% |
| more than 1,000 events | 99.7% | 99.9% |
| **test users** | 93% | **94–96%** |

Asking for 5 or 6 groups only splits the largest group in two, so 4 is the natural number of groups.

**No look-ahead.** At every training cutoff, the counts use only events before that date, and a session counts as
finished only if its last event is more than one hour before the cutoff.

## 3. From segments to churn predictions

We reuse the original pipeline and replace "chunk from the index" with "segment from behaviour":

1. **Training data from fake cutoffs** (unchanged). For each day T from 2018-10-08 to 2018-11-10, the features use
   events before T and the label is whether the user cancels in the 10 days after T. That gives 489,004 rows and about
   310 features.
2. **Theory model, averaged over segments (soft).** The original "theory" model is a probability formula built around
   the simulator. It combines each user's session rate, the chance of cancelling in each session (per segment and
   level), and free/paid switching. Here it is computed **under each of the 4 segments** and averaged, weighted by the
   user's segment probabilities:

   P(churn) = Σₖ P(segment k | behaviour) × P(churn | behaviour, segment k)

   This handles uncertain users, such as new ones with little history, better than picking a single segment.
3. **LightGBM boosted from the theory model.** A small, heavily regularised gradient-boosting model starts from the
   theory prediction and corrects what it misses. It also receives the segment probabilities as features. The final
   model averages 5 random seeds.
4. **Threshold.** Balanced accuracy needs 0/1 labels. On the validation sets, flagging the riskiest **43%** of
   users maximised balanced accuracy (median over cutoffs), so we label the top 43% of test users as churners.

## 4. Results

Validation uses the 20 fake cutoffs from 2018-10-22 to 2018-11-10, with out-of-fold predictions grouped by user. The
pseudo test sets are weighted to look like the real test set, which is mostly churners plus about 15–21% of the other
active users. That weighting uses the true chunk, but **only for scoring**; no model ever sees it.

| Model | Uses index? | Test-like weighted AUC | Best balanced acc. |
|---|---|---|---|
| Original theory model | yes | 0.753 | 0.691 |
| No chunk at all | no | 0.653 | 0.616 |
| LightGBM, all features, no chunk | no | 0.719 | 0.668 |
| + segments from page counts | no | 0.729 | 0.673 |
| + Markov chain, session end, start hour (**this submission**) | no | **0.738** | **0.681** |

**Leaderboard: 0.72156.** That's higher than the validation estimate. Two likely reasons:

* At the real cutoff every user has 50 days of history, more than at any training cutoff, so segments are more
  accurate on the test users (about 94%, against 77–92% at the fake cutoffs).
* The public leaderboard scores only part of the test set, so it carries some random noise.

Our labels match the original balanced-accuracy file (`theory_optimal/theory_1_balanced_accuracy_t0.230.csv`) for
95.6% of test users.

## 5. What we tried that didn't help

* **Session length as a separate geometric term:** almost no gain once page counts were in. Adding the END state to
  the Markov chain worked better.
* **Session-rate evidence in the segment probabilities:** no change.
* **Deep learning:** not used. With the true chunk, the original model is already close to the best possible (a GBM
  boosted from it stops after a few trees). Without the chunk, what's missing is *information*, which a neural net
  can't create. The useful signal a sequence model (RNN/GRU) could pick up is page order, and the Markov mixture
  captures it directly with the exact likelihood of how the data was generated.

## 6. Note on the test-set construction

The test set is not a random sample. It contains every user who churns in the window plus a fraction of the other
active users. This model still relies on that finding in two places: it trains only on users active in the window,
and it weights the validation sets. Neither uses the index. The fraction we flag (43%) comes from validation.

## 7. How to reproduce

The code is on branch `abdel/no-index`. Run from the `experiments/` folder with the project virtual environment:

```bash
# 0. original pipeline cache (needed only for the evaluation-only true chunk)
cd src && python -c "from dataset import get_data; get_data(force=True, tag='v5')"
# 1. index-free base tables and features
CHUNK_SOURCE=none python -c "from dataset import get_data; get_data(force=True, tag='v5')"
cd ../experiments
python exp02_segments.py                 # page-count mixture + daily counts cache
python exp03_build_segment_dataset.py    # point-in-time Markov segments + full feature set (~90 s)
python exp04_segment_models.py           # validation table
python exp08_submission_noindex.py       # writes this folder's CSVs
```

`CHUNK_SOURCE=none` (in `src/prep.py`) makes the pipeline ignore the index: every user starts in one pooled group.
Without it, the original behaviour is unchanged.

| File | Role |
|---|---|
| `experiments/evalkit.py` | Shared validation: AUC, test-like weighted AUC, best balanced accuracy |
| `experiments/segments3.py` | Markov-chain mixture (final segment model) |
| `experiments/exp03_build_segment_dataset.py` | Builds the training/test features with point-in-time segments and the soft theory model |
| `experiments/exp08_submission_noindex.py` | Final model, threshold, submission files |
| `experiments/exp01…exp07` | Intermediate experiments behind the tables above |
