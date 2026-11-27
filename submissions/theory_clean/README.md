# Theory model, clean version: 0/1 submissions

Generative model of the simulator (Gamma-Poisson session rate, free/paid level chain, in-progress session) with ONE set of population parameters for all users; the score is P(churn in the next 10 days) for a still-subscribed user.

Clean: no use of the original row index (no simulator-run/chunk information) and no inference about how the test set was sampled; thresholds are chosen on validation data only.

Validation (20 pseudo-cutoffs 2018-10-22..11-10, all subscribed users, out-of-fold for LightGBM): mean AUC 0.6977.

Each threshold applies to the model's calibrated P(churn in the next 10 days) and maximises one metric on the validation data. Balanced accuracy (and AUC) do not depend on the share of churners, so that threshold transfers to the test set; the other metrics do depend on it, and the test set has far more churners than the validation population, so their files are much less reliable.

| File | Best for | Threshold | Users labelled 1 | Validation score |
|---|---|---|---|---|
| `theory_clean_1_balanced_accuracy_t0.035.csv` | balanced accuracy (= ROC-AUC computed on 0/1 labels) | 0.035 | 1602 | balanced acc. 0.645 |
| `theory_clean_2_f1_t0.075.csv` | F1 of the churn class | 0.075 | 499 | F1 0.152 |
| `theory_clean_3_mcc_t0.050.csv` | Matthews correlation coefficient | 0.050 | 1024 | MCC 0.122 |
| `theory_clean_4_macro_f1_kappa_t0.095.csv` | macro-averaged F1, Cohen's kappa | 0.095 | 280 | macro-F1 0.547 |
| `theory_clean_5_accuracy_t0.325.csv` | accuracy | 0.325 | 0 | accuracy 0.959 |

Platt calibration on validation rows: a = -0.447, b = 0.886.

Created by `theory_clean_submissions.ipynb`; `python src/clean_submissions.py` writes identical files.
