# LightGBM on all ~300 engineered features, clean version: 0/1 submissions

LightGBM (lr 0.02, 31 leaves, min 200 samples/leaf, 50% feature sampling, L2 10) trained on every user still subscribed at 34 daily pseudo-cutoffs; final model = average of 5 seeds.

Clean: no use of the original row index (no simulator-run/chunk information) and no inference about how the test set was sampled; thresholds are chosen on validation data only.

Validation (20 pseudo-cutoffs 2018-10-22..11-10, all subscribed users, out-of-fold for LightGBM): mean AUC 0.7588.

Each threshold applies to the model's calibrated P(churn in the next 10 days) and maximises one metric on the validation data. Balanced accuracy (and AUC) do not depend on the share of churners, so that threshold transfers to the test set; the other metrics do depend on it, and the test set has far more churners than the validation population, so their files are much less reliable.

| File | Best for | Threshold | Users labelled 1 | Validation score |
|---|---|---|---|---|
| `lgbm_clean_1_balanced_accuracy_t0.040.csv` | balanced accuracy (= ROC-AUC computed on 0/1 labels) | 0.040 | 1214 | balanced acc. 0.696 |
| `lgbm_clean_2_f1_t0.110.csv` | F1 of the churn class | 0.110 | 258 | F1 0.208 |
| `lgbm_clean_3_mcc_t0.075.csv` | Matthews correlation coefficient | 0.075 | 576 | MCC 0.176 |
| `lgbm_clean_4_macro_f1_kappa_t0.125.csv` | macro-averaged F1, Cohen's kappa | 0.125 | 197 | macro-F1 0.583 |
| `lgbm_clean_5_accuracy_t0.530.csv` | accuracy | 0.530 | 0 | accuracy 0.959 |

Platt calibration on validation rows: a = 0.046, b = 1.019.

Created by `lgbm_clean_submissions.ipynb`; `python src/clean_submissions.py` writes identical files.
