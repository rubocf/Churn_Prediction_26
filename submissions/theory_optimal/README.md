# Theory model (best model): 0/1 submissions

Generative model of the simulator (Gamma-Poisson session rate, free/paid level chain, in-progress session) followed by the test-selection transform. Validation over the 20 pseudo-cutoffs from 2018-10-22 (out-of-fold for LightGBM): AUC 0.7629 on window-active users, 0.7541 on test-like weighted pseudo test sets.

Each file labels a user 1 when the model's calibrated probability of churning *given that the user is in the test set* is at least the threshold. Each threshold maximises the expected value of one metric over the test users. The "simulated" column is the same metric measured on 20 test-like pseudo test sets from earlier dates (real outcomes), which validates the choice.

| File | Best for | Threshold | Users labelled 1 | Expected on test | Simulated test sets |
|---|---|---|---|---|---|
| `theory_1_balanced_accuracy_t0.230.csv` | balanced accuracy (= ROC-AUC computed on 0/1 labels) | 0.230 | 1227 | balanced acc. 0.680 | balanced acc. 0.688 (best possible 0.688) |
| `theory_2_f1_t0.250.csv` | F1 of the churn class | 0.250 | 1089 | F1 0.498 | F1 0.515 (best possible 0.515) |
| `theory_3_mcc_t0.290.csv` | Matthews correlation coefficient | 0.290 | 869 | MCC 0.317 | MCC 0.331 (best possible 0.331) |
| `theory_4_macro_f1_kappa_t0.325.csv` | macro-averaged F1, Cohen's kappa | 0.325 | 721 | macro-F1 0.657 | macro-F1 0.662 (best possible 0.663) |
| `theory_5_accuracy_t0.500.csv` | accuracy | 0.500 | 221 | accuracy 0.781 | accuracy 0.775 (best possible 0.776) |

Expected score of every file under every metric (on the test users):

| File | accuracy | F1 | macro-F1 | balanced acc. | MCC | kappa |
|---|---|---|---|---|---|---|
| `theory_1_balanced_accuracy_t0.230.csv` | 0.670 | 0.497 | 0.626 | 0.680 | 0.308 | 0.280 |
| `theory_2_f1_t0.250.csv` | 0.695 | 0.498 | 0.639 | 0.679 | 0.313 | 0.296 |
| `theory_3_mcc_t0.290.csv` | 0.730 | 0.492 | 0.654 | 0.671 | 0.317 | 0.312 |
| `theory_4_macro_f1_kappa_t0.325.csv` | 0.749 | 0.479 | 0.657 | 0.660 | 0.314 | 0.314 |
| `theory_5_accuracy_t0.500.csv` | 0.781 | 0.290 | 0.580 | 0.576 | 0.242 | 0.198 |

For reference, predicting 0 for everyone scores accuracy ≈ 0.767 (F1 = 0). Expected churners among the test users: 677 of 2903.
Platt calibration of the model on out-of-fold rows: a = 0.046, b = 1.024.

Created by `theory_optimal_submissions.ipynb`; `python src/threshold_submissions.py` writes identical files.
