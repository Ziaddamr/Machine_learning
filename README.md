# CSE382 – City Hotel Booking Demand (H2): End-to-End ML Project

An end-to-end machine-learning system for the City Hotel dataset (`H2.csv`, 79,330 bookings × 31
variables; António, Almeida & Nunes, *Data in Brief*, 2019). It predicts a booking's price per
night, predicts whether it will be canceled, and groups bookings into customer segments. Everything
runs from a command-line interface and a Streamlit app that load saved pipelines.

| Task | Target | Type | Final model | Test result (scored once) |
|---|---|---|---|---|
| A – ADR regression | `ADR` (average daily rate) | predict a number | Tuned gradient boosting | RMSE 14.97, MAE 9.21, R² 0.866 |
| B – Cancellation classification | `IsCanceled` (0/1) | predict a category | Tuned gradient boosting | F1 0.661, recall 0.846, precision 0.542, ROC-AUC 0.849 |
| C – Booking segmentation | none | unsupervised clustering | K-Means, Agglomerative, GMM | all three select k = 2 (families vs the rest); k = 3 reported for interpretation |

- **GitHub repository:** <https://github.com/Ziaddamr/Machine_learning>
- **Submitted commit SHA:** `FILL_IN` (run `git rev-parse HEAD` on the submitted commit)
- **Final report:** [`report/CSE382_Final_Report.pdf`](report/CSE382_Final_Report.pdf)

## Team

| Name | Student ID | GitHub account |
|---|---|---|
| Yehia Mohamed Yossry | 24P0484 | [@YehiaYossry](https://github.com/YehiaYossry) |
| Youssef Ahmed Salah | 24P0111 | [@YoussefSalah07](https://github.com/YoussefSalah07) (commits appear as `youssefff287`) |
| Youssef Ahmed Mohamed Shawky | 24P0132 | [@Youssefshawky1](https://github.com/Youssefshawky1) (commits appear as `Youssef Shawky`) |
| Ziad Amr Mahmoud | 24P0158 | [@Ziaddamr](https://github.com/Ziaddamr) |

## Project status

| Stage | Status |
|---|---|
| Data loading, verification, cleaning, deduplication | ✅ done |
| Reproducible train / validation / test split | ✅ done |
| EDA tables and plots (`analyze`) | ✅ done |
| Leakage-aware feature sets per task + leakage audit | ✅ done |
| Reusable preprocessing pipeline (fitted on train only) | ✅ done |
| Regression: 4 models + dummy, baseline and tuned | ✅ done |
| Classification: 4 models + dummy, baseline and tuned | ✅ done |
| Hyperparameter tuning (`RandomizedSearchCV`, CV on train only) | ✅ done |
| Overfitting check (train vs validation score for every model) | ✅ done |
| Final model selection rule + single test-set evaluation | ✅ done |
| PCA / LDA experiments | ✅ done |
| Clustering: K-Means, Agglomerative, GMM, baseline and tuned | ✅ done |
| Prediction from saved pipelines (`predict` CLI + Streamlit app) | ✅ done |
| Tests (`tests/test_pipeline.py`, 14 tests) | ✅ done |
| Final report | ✅ done |

## 1. Environment setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, `py` can be used in place of `python` in every command below.

`data/H2.csv` is included. If it is missing, download it from
<https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv>
into `data/`.

## 2. Run commands

Run every command from the project root. The order below rebuilds every result and saved model
from scratch (trained `.joblib` files are not in the repository, as the specification requires).

```bash
# 1. Data
python main.py split                               # clean + deduplicate -> data/processed/{train,validation,test}.csv
python main.py analyze                             # EDA tables and plots -> outputs/eda/

# 2. Supervised models (each task)
python main.py train --task regression             # baselines: dummy, linear regression, decision tree, random forest, gradient boosting
python main.py train --task classification         # baselines: dummy, logistic regression, decision tree, random forest, gradient boosting
python main.py tune --task regression              # RandomizedSearchCV, best settings, tuned results
python main.py tune --task classification
python main.py evaluate --task regression          # print baseline + tuned results, best first (no retraining)
python main.py evaluate --task classification

# 3. Final models (run once per task: scores the test set and saves final_model.joblib)
python main.py final --task regression
python main.py final --task classification

# 4. Dimensionality reduction and clustering
python main.py reduce                              # PCA explained variance; original vs PCA vs LDA
python main.py cluster --algorithm kmeans          # baseline + tuned K-Means
python main.py cluster --algorithm agglomerative   # baseline + tuned, dendrogram (10,000-booking sample)
python main.py cluster --algorithm gmm             # baseline + tuned Gaussian Mixture

# 5. Application
python main.py predict                             # type a booking, get predicted ADR + cancellation
python -m streamlit run app.py                     # web app: live prediction + model results

# Tests
python -m pytest -q
```

**Generated files**

- `outputs/eda/` – EDA tables (CSV) and plots (PNG)
- `outputs/milestone2/regression/`, `outputs/milestone2/classification/` – baseline and tuned
  results (`baseline_results.csv`, `tuned_results.csv`, one `_run.json` per model), best settings,
  diagnostic plots, and `final_test_results.json` with the final test plots
- `outputs/milestone2/reduction/` – PCA explained variance, the validation score for each number of
  components (`*_pca_components_curve.csv/.png`) and the original vs PCA vs LDA tables
- `outputs/milestone2/clustering/` – search grids, baseline vs tuned tables, cluster profiles,
  PCA cluster plots, the dendrogram, the GMM `reg_covar` sweep (`gmm_reg_covar_sweep.csv`) and the
  K-Means k = 3 interpretation view (`kmeans_k3_*`)
- `outputs/milestone1/` – the Milestone 1 record (K-Means baseline and results summary)
- `artifacts/<task>/*.joblib` – fitted pipelines, including `final_model.joblib` used by `predict`
  and the app. Git-ignored and excluded from the ZIP; the commands above regenerate them.
  `final_model_info.json` (model, selection rule, features) is kept in git.
- `data/processed/` – the split files, regenerated by `python main.py split`.

## 3. Repository structure

```
main.py                            CLI entry point
app.py                             Streamlit app (Predict + Models tabs)
config.yaml                        seed, paths, split sizes, preprocessing and clustering settings
src/config.py                      loads config.yaml
src/data/load.py                   load + verify H2.csv (shape, columns), strip padded text
src/data/split.py                  reproducible stratified train/validation/test split
src/data/explore.py                EDA tables and plots
src/preprocessing/cleaning.py      fixed-rule cleaning (no learned statistics)
src/preprocessing/builders.py      sklearn Pipeline: prepare -> preprocess -> (PCA/LDA) -> model
src/preprocessing/splits.py        read a saved split
src/features/engineering.py        TotalNights, TotalGuests
src/features/feature_sets.py       per-task feature lists, banned (leaky) columns and reasons
src/features/reduction.py          PCA / LDA experiments
src/regression/models.py           regression models
src/classification/models.py       classification models
src/tuning/search_spaces.py        all hyperparameter search spaces
src/tuning/tune.py                 RandomizedSearchCV for regression and classification
src/tuning/tune_clustering.py      K-Means tuning
src/clustering/baseline.py         K-Means baseline, internal metrics, profiles, PCA plot
src/clustering/agglomerative.py    Agglomerative clustering, dendrogram, tuning
src/clustering/gmm.py              Gaussian Mixture baseline and tuning
src/evaluation/experiment.py       shared protocol: 5-fold CV + validation + train scores
src/evaluation/metrics.py          regression and classification metrics
src/evaluation/plotting.py         result plots (diagnostics, confusion matrix, ROC / PR)
src/evaluation/final.py            selection rule, single test evaluation, final_model.joblib
src/inference/predict.py           load saved pipelines, predict a new booking
tests/test_pipeline.py             data, cleaning, leakage and pipeline tests
```

Column names are the **exact source labels** from the specification (`IsCanceled`, `LeadTime`, ...).
No renaming is done.

## 4. Data preparation

**Verification.** `load_raw()` checks the 79,330 × 31 shape and the column list, and strips the
padding spaces in text values (`"HB       "` → `"HB"`).

**Missing values**

| Column | Problem | Handling |
|---|---|---|
| `Country` | 24 missing | `"UNKNOWN"` |
| `Children` | 4 missing | 0 |
| `Agent`, `Company` | `"NULL"` = no agent / company | `"MISSING"` category; IDs are treated as categories, not numbers |
| any column, new input | missing at prediction time | median / most-frequent imputers inside the pipeline |

**Rows removed (fixed rules, no learned statistics)**

- bookings with 0 guests or 0 nights
- one booking with ADR 5400 (the next highest is 510)
- **25,902 exact duplicate rows (32.7%)**, so identical bookings cannot appear in both train and test.
  This leaves **53,042 bookings** and changes the cancel rate from 41.7% to 30.2%.

**Split** (seed 42, stratified on `IsCanceled`)

| Part | Rows | Used for |
|---|---|---|
| Train | 33,946 (64%) | fitting, 5-fold cross-validation and tuning |
| Validation | 8,487 (16%) | model comparison and selection |
| Test | 10,609 (20%) | one final evaluation of the two chosen models |

**Preprocessing pipeline** – `prepare → preprocess → (reduce) → model`, fitted on train only (and
re-fitted inside every CV fold):

1. `prepare`: cleaning rules + engineered features (`TotalNights`, `TotalGuests`)
2. `preprocess`:
   - skewed counts (`LeadTime`, `TotalNights`, `DaysInWaitingList`, `Previous*`): median impute → `log1p` → `StandardScaler`
   - other numeric columns: median impute → `StandardScaler`
   - categorical columns: most-frequent impute → one-hot (levels under 1% pooled; unseen levels tolerated)
3. `reduce` (optional): PCA or LDA, only in the dimensionality-reduction experiments
4. `model`: any scikit-learn estimator

## 5. Leakage decisions

Prediction point: **when the booking is confirmed**. Only information known at that moment is used.

| Column | Decision | Reason |
|---|---|---|
| `ReservationStatus` | ❌ excluded | is the final outcome (Canceled / Check-Out / No-Show) |
| `ReservationStatusDate` | ❌ excluded | only exists after the outcome |
| `AssignedRoomType` | ❌ excluded | set at check-in; differs from reserved room only if the guest arrived |
| `BookingChanges` | ❌ excluded | keeps counting until check-in or cancellation |
| `RequiredCarParkingSpaces` | ❌ excluded | usually recorded at arrival |
| `TotalOfSpecialRequests` | ❌ excluded | keeps growing until arrival |
| `IsCanceled` | ❌ excluded from regression and clustering | future outcome |
| `ADR` | ✅ input for classification only | the price is agreed at booking; the app feeds the *predicted* ADR |
| `Country` | ✅ kept, named as a residual risk | cancel rate by country ranges ~20–40%, no leak-like signal |

The leak checks are enforced in code (`feature_sets._check_no_leaks()`) and in
`tests/test_pipeline.py`, which also checks that the experiment code never reads the test split.
Clustering never uses `IsCanceled`; per-cluster cancel rates are added afterwards only to describe
the segments. The full audit is in the report.

## 6. Results

### Model selection rule

Lowest validation RMSE (regression) / highest validation F1 (classification), dummy excluded.
Models within 0.1 RMSE / 0.005 F1 of the best count as tied, and the one with the **smallest
train–validation gap** wins. The chosen model is refit on train + validation and scored on the test
set **once** (`src/evaluation/final.py`).

### Regression (ADR), validation set

| Model | Baseline RMSE | Tuned RMSE | Tuned R² | Train–val gap (tuned) |
|---|---|---|---|---|
| **Gradient boosting** | 17.79 | **16.10** | **0.854** | 3.58 |
| Random forest | 17.13 | 16.79 | 0.841 | 10.14 |
| Decision tree | 23.69 | 20.59 | 0.761 | 7.06 |
| Linear regression | 22.72 | – (nothing to tune) | 0.709 | −0.02 |
| Dummy (mean) | 42.14 | – | 0.000 | – |

**Final test (gradient boosting, tuned):** RMSE 14.97, MAE 9.21, R² 0.866.

### Classification (IsCanceled), validation set

| Model | Baseline F1 | Tuned F1 | Tuned recall | Tuned ROC-AUC | Train–val gap (tuned) |
|---|---|---|---|---|---|
| Random forest | 0.582 | 0.660 | 0.764 | 0.851 | 0.184 |
| **Gradient boosting** | 0.555 | **0.659** | 0.839 | 0.849 | **0.031** |
| Decision tree | 0.555 | 0.635 | 0.897 | 0.790 | −0.006 |
| Logistic regression | 0.469 | 0.613 | 0.773 | 0.802 | 0.004 |
| Dummy (majority) | 0.000 | – | – | 0.500 | – |

Random forest and gradient boosting tie on F1; gradient boosting wins on the much smaller
train–validation gap. **Final test (gradient boosting, tuned):** F1 0.661, recall 0.846,
precision 0.542, accuracy 0.738, ROC-AUC 0.849.

### PCA / LDA

34 components keep ≥ 95% of the variance (from 80–81 columns). PCA lowers every tree model's score
(e.g. decision tree R² 0.761 → 0.509); logistic regression is unchanged (F1 0.613). LDA gives one
component; logistic regression keeps F1 0.612 from it. PCA/LDA are comparison experiments, not
final-model candidates.

The 95% rule is checked against the validation score at 5, 10, 20, 34, 50 and all components
(`python main.py reduce`). Scores improve as components are added, but at 34 components tuned
gradient boosting is still clearly worse than without PCA: RMSE 20.04 vs 16.08, F1 0.648 vs 0.662.
Kept variance is not the same as kept predictive information. Numeric columns are scaled to
variance 1 while one-hot columns stay 0/1 (variance at most 0.25), so PCA also gives the categories
less weight.

### Clustering

| Algorithm | Baseline | Tuned | Silhouette | Davies–Bouldin |
|---|---|---|---|---|
| K-Means (all bookings) | k = 4 | k = 2 | 0.185 → 0.423 | 1.530 → 1.076 |
| Agglomerative (10,000 sample) | ward, k = 4 | ward, k = 2 | 0.178 → 0.423 | 1.802 → 1.097 |
| GMM (all bookings) | full, k = 4 | full, k = 2 | 0.150 → 0.416 | 1.858 → 1.100 |

Selection rule for all three: highest silhouette, Davies–Bouldin as tie-break, every cluster at least
1% (Agglomerative) or 2% (GMM) of bookings. GMM uses BIC only to pick the covariance type for each k.

All three select **k = 2**: families with children (9%, 99% with children, 3.4 guests, ADR ≈ 156) and
everyone else (91%, ADR ≈ 107).

**Interpretation view (K-Means, k = 3; not the selected model).** Calinski–Harabasz peaks at
k = 3 (16,376 vs 15,651 at k = 2), but silhouette falls from 0.42 to 0.26. The extra segment is
last-minute short stays:

| Segment | Share | Lead time (days) | Nights | Guests | ADR | Repeat guests | Cancel rate (post hoc) |
|---|---|---|---|---|---|---|---|
| Early planners | 62.6% | 106 | 3.8 | 2.0 | 110 | 0.3% | 35.5% |
| Last-minute short stays | 28.4% | 15 | 1.7 | 1.6 | 101 | 9.5% | 17.0% |
| Families | 9.0% | 86 | 3.3 | 3.4 | 157 | 0.5% | 35.3% |

**Two fixes made during tuning.** (1) With `reg_covar = 1e-6` the GMM collapsed onto the 0/1
columns (log-likelihood +67.5 per booking, every assignment ~100% certain); `reg_covar = 0.1` fixes
it (−4.9 per booking; sweep in `gmm_reg_covar_sweep.csv`). (2) `IsRepeatedGuest` was scaled as a
number, which put the 3% of repeat guests about 5.8 standard deviations from everyone else and made
that one flag decide the clusters. It is now one-hot encoded like the other categories.

## 7. Application

- **CLI:** `python main.py predict` asks for the 22 booking details known at confirmation, predicts
  ADR with the saved regression pipeline, feeds it as the price to the saved classification
  pipeline, and prints the predicted ADR, cancellation probability and decision.
- **Streamlit (`python -m streamlit run app.py`):**
  - *Predict* tab: booking form with a live prediction that updates on every change.
  - *Models* tab: selected model and rule, validation and test scores, the overfitting check, and
    all models ranked.
- Both load `artifacts/<task>/final_model.joblib` once and never retrain at start-up.

## 8. Member contributions

| Member | Student ID | Files | Commits |
|---|---|---|---|
| Yehia Mohamed Yossry | 24P0484 | `main.py` (CLI), `app.py` (Streamlit app), `src/evaluation/metrics.py`, `src/evaluation/plotting.py`, `src/clustering/agglomerative.py`, `src/evaluation/final.py`, final report | [commits](https://github.com/Ziaddamr/Machine_learning/commits?author=YehiaYossry) |
| Youssef Ahmed Salah | 24P0111 | `src/clustering/baseline.py`,`src/tuning/tune_clustering.py`, `src/inference/predict.py`, `src/data/split.py`, `src/tuning/search_spaces.py` (with Youssef Shawky) | [commits](https://github.com/Ziaddamr/Machine_learning/commits?author=youssefff287) |
| Youssef Ahmed Mohamed Shawky | 24P0132 | `src/data/load.py`, `src/features/feature_sets.py`, `src/evaluation/experiment.py`, `src/regression/models.py`, `src/classification/models.py`, `src/tuning/tune.py`, `src/tuning/search_spaces.py` (with Youssef Salah) | [commits](https://github.com/Ziaddamr/Machine_learning/commits) (author `Youssef Shawky`) |
| Ziad Amr Mahmoud | 24P0158 | `src/preprocessing/builders.py`, `src/preprocessing/cleaning.py`, `src/preprocessing/splits.py`, `src/features/engineering.py`, `src/features/reduction.py`, `src/clustering/gmm.py` | [commits](https://github.com/Ziaddamr/Machine_learning/commits?author=Ziaddamr) |

What each part does:

- **Yehia:** the command-line interface for every step, the Streamlit app (live prediction, test
  scores, overfitting check), the metrics and result plots, Agglomerative clustering with the
  dendrogram, and the final model selection rule with the single test-set evaluation.
- **Youssef Ahmed Salah:** the train / validation / test split, K-Means tuning, prediction from the
  saved pipelines, and the hyperparameter search spaces.
- **Youssef Ahmed Shawky:** data loading and verification, the leakage-aware feature sets, the shared
  experiment protocol, the regression and classification models, `RandomizedSearchCV` tuning, and the
  search spaces.
- **Ziad Amr:** the cleaning rules, the reusable preprocessing pipeline, feature engineering, reading
  the saved splits, the PCA / LDA experiments, and GMM clustering.

Full history: <https://github.com/Ziaddamr/Machine_learning/commits/main>
