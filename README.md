# Churn Prediction 26/27

Kaggle in-class competition `churn-prediction-26-27`. For each test user of a simulated music-streaming service
(Eventsim), predict whether they reach *Cancellation Confirmation* in the 10 days after the cutoff 2018-11-20. Scored by
balanced accuracy on 0/1 labels. The task statement is in [description.txt](description.txt).

**Result: 4th of 48 teams (private 0.66993).**

**Report:** [paper/Final_Report_Ruben_Abdelilah.pdf](paper/Final_Report_Ruben_Abdelilah.pdf) (4 pages). It covers
the approach, its justification and the results.

## The approach in short

1. **The data is 4 stitched simulator runs.** They are recovered *without the row index*, from the `sessionId` counter
   curves. Each run has its own session counter, so the pair (end of a user's session, id of their next session) lies
   on one monotone curve per run. 99.6% of test users are assigned to the right run.
2. **Theory model per run.** It combines a Gamma–Poisson session rate, a per-session cancel hazard by run and level,
   free/paid switching, and the session in progress at the cutoff.
3. **Test-sampling correction.** The test holds every churner plus 14–21% of the other active users, depending on the
   run. Probabilities are corrected for this.
4. **Ensemble and threshold.** We average over prior strength ×1/×2/×4 and soft/hard run assignment, then flag
   `q ≥ c · mean(q)` with c ≈ 0.975–1.0.

LightGBM (about 300 features), XGBoost, MLPs, GRUs, TabM and stacking were all tried. None of them beat the theory
model, alone or in blends.

## Key submissions

| File | Public | Private | What it is |
|---|---|---|---|
| `submissions/final/vote3_idx.csv` | 0.72780 | **0.66993** | Majority vote of 3 families (theory ensemble + activity hybrid + index blend); uses the index. **Ranked submission.** |
| `submissions/final/ens_theory_x1.00.csv` | 0.72374 | 0.66295 | Final index-free theory ensemble (the model in the report) |
| `submissions/final/ens_theory_x0.975.csv` | 0.72117 | 0.66566 | Same, validation-optimal threshold |
| `submissions/noindex/` (`noindex_segments_balacc.csv`) | 0.72156 | 0.67033 | Index-free model from behavioural segments + LightGBM |
| `submissions/theory_optimal/` | 0.72106 | 0.66760 | First theory model (index-based runs) |
| `submissions/lgbm/` | 0.71836 | 0.66803 | LightGBM on engineered features |

A single file's private score has a standard deviation of about 0.012 from label noise. That is larger than the spread
between our good submissions, so the private ranking among them is mostly luck (see the report, Fig. 5).

## Repository map

```
├── README.md                    this file
├── PROJECT_NOTES.md             detailed working log: findings, every leaderboard score, open questions
├── description.txt              competition description
├── example_submission.csv       submission format
├── data/                        train.parquet, test.parquet (not in git; download from Kaggle)
│
├── paper/                       final report + LaTeX source
│   ├── Final_Report_Ruben_Abdelilah.pdf
│   └── latex/                   main.tex, refs.bib, figs/, make_figs.py (regenerates the figures), fig_data/
│
├── final_submissions.ipynb      ★ FINAL index-free pipeline → submissions/final/
├── final/                       code behind it
│   ├── data.py, build.py        index-free base tables, point-in-time train/test tables
│   ├── runs.py                  recovery of the 4 simulator runs from sessionId
│   ├── theory2.py               per-run theory model
│   ├── evalh.py                 validation harness (20 pseudo-cutoffs, test-like weighting)
│   ├── submit.py                probabilities → threshold → CSVs
│   ├── exp_*.py                 experiments (ensembles, blends, priors, recalibration, GBM, index model)
│   └── *upgrade.py              activity hybrids and boundary/sampling checks (section 19 of the notes)
├── balanced_accuracy_submissions.ipynb  runs final/*upgrade.py → submissions/upgrade/
│
├── churn_solution.ipynb         original analysis: 4 runs, theory model, test sampling (index-based)
├── theory_optimal_submissions.ipynb   → submissions/theory_optimal/
├── theory_clean_submissions.ipynb     → submissions/theory_clean/   (pooled theory model, no index)
├── lgbm_submissions.ipynb             → submissions/lgbm/
├── lgbm_clean_submissions.ipynb       → submissions/lgbm_clean/     (no index, no test-sampling knowledge)
├── lgbm_nt_submissions.ipynb          → submissions/lgbm_nt/        (clean, no theory-model features)
├── src/                         code for the notebooks above (features, CV, theory model, sampling, thresholds)
│
├── noindex_solution.ipynb       index-free behavioural-segment model → submissions/noindex/
├── final_presentation.ipynb     presentation notebook
├── experiments/                 experiments exp01–exp20 (segments, GRU, TabM, blends, stacking)
│                                → submissions/blend, multi_blend, index_combo, noindex_causal
│
├── exploration.ipynb            first data exploration
└── submissions/                 every CSV we submitted, one folder per model family (most have a README)
    └── lb_share/                share scan: index-free model with the top 30–58% flagged
```

`work/` and `work_final/` are caches that the pipelines rebuild. They are not in git.

## Rules we followed

- The leftover row index `__index_level_0__` is **never a model input** in the index-free pipeline (`final/`). It is
  read only to measure run-recovery accuracy. Index-based models are labelled as such.
- All features are point-in-time: nothing after a (pseudo-)cutoff is used.

## Reproducing

```bash
pip install polars pandas numpy scipy scikit-learn lightgbm matplotlib
# experiments/ also need: xgboost torch pytabkit
# put train.parquet and test.parquet in data/
jupyter nbconvert --execute final_submissions.ipynb   # → submissions/final/
python paper/latex/make_figs.py                       # → paper/latex/figs/
cd paper/latex && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
