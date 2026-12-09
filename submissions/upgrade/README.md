# Balanced-accuracy submissions

Three index-free hybrids scored **0.72600** on the public Kaggle leaderboard. The previous index-free best was
0.72374 and the previous team best was 0.72565. Ten new model variants and one additional threshold exceeded 0.72374.
[Kaggle submission results](kaggle_scores.csv).

| Highest-scoring file | Public balanced accuracy | Historical balanced accuracy |
| --- | ---: | ---: |
| [Hybrid with balanced targets](hybrid/hybrid_balanced.csv) | 0.72600 | 0.68860 |
| [Hybrid with averaged proxies](hybrid/hybrid_proxy_consensus.csv) | 0.72600 | 0.68869 |
| [Hybrid with additional tree interactions](hybrid/hybrid_interactions.csv) | 0.72600 | 0.68874 |
| Previous index-free ensemble | 0.72374 | 0.68987 |

The models combine session-based churn probabilities with LightGBM trained on historical cancellations and a risk
proxy derived from future session counts. At inference, model features use events through the cutoff. The forecasts
use the project's estimated test-population sampling rates. Historical results cover 20 pseudo-cutoffs and use
user-grouped cross-fitting for fitted models. The public results guided the hybrid follow-up. Private scores are
pending release.

Run [the reproduction notebook](../../balanced_accuracy_submissions.ipynb) from the project directory with the two
parquet files in `data/`. The Python environment needs NumPy, Polars, SciPy, scikit-learn and LightGBM. The notebook
writes candidate files and their historical validation results. The Kaggle results table records the scores of the
55 submitted files.
