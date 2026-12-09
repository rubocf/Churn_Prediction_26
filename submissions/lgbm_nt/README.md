# LightGBM, clean and theory-free: 0/1 submissions

LightGBM (lr 0.02, 31 leaves, min 200 samples/leaf, 50% feature sampling, L2 10) on 226 engineered features, trained on every user still subscribed at 34 daily pseudo-cutoffs; final model = average of 5 seeds.

Clean: no use of the original row index (no simulator-run/chunk information) and no inference about how the test set was sampled; thresholds are chosen on validation data only.

Theory-free: none of the 56 features derived from the generative model of the simulator (theory-model outputs, per-session cancel hazards, Bayesian session-rate and chain probabilities, cancel-hazard sums) is used.

Validation (20 pseudo-cutoffs 2018-10-22..11-10, all subscribed users, out-of-fold): mean AUC 0.7531. For comparison, the clean LightGBM with theory features: 0.7588.

Only the balanced-accuracy threshold transfers to the test set; the other metrics depend on the share of churners, which is much higher in the test set than in validation.

| File | Best for | Threshold | Users labelled 1 | Validation score |
|---|---|---|---|---|
| `lgbm_nt_1_balanced_accuracy_t0.040.csv` | balanced accuracy (= ROC-AUC computed on 0/1 labels) | 0.040 | 1313 | balanced acc. 0.692 |
| `lgbm_nt_2_f1_t0.105.csv` | F1 of the churn class | 0.105 | 289 | F1 0.204 |
| `lgbm_nt_3_mcc_t0.055.csv` | Matthews correlation coefficient | 0.055 | 932 | MCC 0.172 |
| `lgbm_nt_4_macro_f1_kappa_t0.110.csv` | macro-averaged F1, Cohen's kappa | 0.110 | 257 | macro-F1 0.579 |
| `lgbm_nt_5_accuracy_t0.520.csv` | accuracy | 0.520 | 0 | accuracy 0.959 |

Platt calibration on validation rows: a = 0.048, b = 1.025.

Created by `lgbm_nt_submissions.ipynb`.
