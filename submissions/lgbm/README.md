# LightGBM on all ~300 engineered features: 0/1 submissions

LightGBM (lr 0.02, 31 leaves, min 200 samples/leaf, 50% feature sampling, L2 10) trained on 489k user-cutoff rows; final model = average of 5 seeds; probabilities mapped to the test composition with the same selection transform. Validation over the 20 pseudo-cutoffs from 2018-10-22 (out-of-fold for LightGBM): AUC 0.7598 on window-active users, 0.7517 on test-like weighted pseudo test sets.

Each file labels a user 1 when the model's calibrated probability of churning *given that the user is in the test set* is at least the threshold. Each threshold maximises the expected value of one metric over the test users. The "simulated" column is the same metric measured on 20 test-like pseudo test sets from earlier dates (real outcomes), which validates the choice.

| File | Best for | Threshold | Users labelled 1 | Expected on test | Simulated test sets |
|---|---|---|---|---|---|
| `lgbm_1_balanced_accuracy_t0.235.csv` | balanced accuracy (= ROC-AUC computed on 0/1 labels) | 0.235 | 1232 | balanced acc. 0.678 | balanced acc. 0.688 (best possible 0.688) |
| `lgbm_2_f1_t0.245.csv` | F1 of the churn class | 0.245 | 1173 | F1 0.495 | F1 0.514 (best possible 0.515) |
| `lgbm_3_mcc_t0.280.csv` | Matthews correlation coefficient | 0.280 | 968 | MCC 0.308 | MCC 0.326 (best possible 0.328) |
| `lgbm_4_macro_f1_kappa_t0.325.csv` | macro-averaged F1, Cohen's kappa | 0.325 | 748 | macro-F1 0.651 | macro-F1 0.658 (best possible 0.658) |
| `lgbm_5_accuracy_t0.500.csv` | accuracy | 0.500 | 212 | accuracy 0.780 | accuracy 0.775 (best possible 0.775) |

Expected score of every file under every metric (on the test users):

| File | accuracy | F1 | macro-F1 | balanced acc. | MCC | kappa |
|---|---|---|---|---|---|---|
| `lgbm_1_balanced_accuracy_t0.235.csv` | 0.668 | 0.494 | 0.623 | 0.678 | 0.304 | 0.277 |
| `lgbm_2_f1_t0.245.csv` | 0.678 | 0.495 | 0.629 | 0.677 | 0.306 | 0.283 |
| `lgbm_3_mcc_t0.280.csv` | 0.712 | 0.491 | 0.645 | 0.672 | 0.308 | 0.298 |
| `lgbm_4_macro_f1_kappa_t0.325.csv` | 0.742 | 0.474 | 0.651 | 0.657 | 0.304 | 0.303 |
| `lgbm_5_accuracy_t0.500.csv` | 0.780 | 0.282 | 0.576 | 0.573 | 0.237 | 0.192 |

For reference, predicting 0 for everyone scores accuracy ≈ 0.767 (F1 = 0). Expected churners among the test users: 677 of 2903.
Platt calibration of the model on out-of-fold rows: a = 0.112, b = 1.047.

Created by `lgbm_submissions.ipynb`; `python src/threshold_submissions.py` writes identical files.
