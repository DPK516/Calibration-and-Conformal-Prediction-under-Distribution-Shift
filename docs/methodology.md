# Methodology

This document specifies the experimental protocol used in the study. Every number in
`results/` and `reports/report.md` is produced by `configs/default.yaml`.

## 1. Research questions

1. **RQ1.** How well calibrated are the probabilities of common classical classifiers,
   and in which direction (over- or under-confident) do they err?
2. **RQ2.** Do post-hoc calibrators (Platt, isotonic, temperature scaling) reduce
   miscalibration, and does the benefit survive distribution shift?
3. **RQ3.** Does split conformal prediction keep its 90% coverage guarantee under shift,
   and does density-ratio weighting recover coverage?
4. **RQ4.** Does the severity of a shift, measured without labels, predict how much
   calibration and coverage degrade?

## 2. Data

Nine tabular classification problems, all available offline.

| Dataset | Source | n | features | classes |
|---|---|---|---|---|
| `breast_cancer` | scikit-learn | 569 | 30 | 2 |
| `wine` | scikit-learn | 178 | 13 | 3 |
| `digits` | scikit-learn | 1797 | 64 | 10 |
| `syn_linear` | `make_classification` | 2500 | 20 | 2 |
| `syn_nonlinear` | `make_classification` (4 clusters per class) | 2500 | 15 | 2 |
| `syn_imbalanced` | `make_classification` (88/12 split) | 3000 | 20 | 2 |
| `syn_highdim` | `make_classification` | 2000 | 60 | 2 |
| `syn_multiclass` | `make_classification` | 3000 | 20 | 4 |
| `syn_noisy` | `make_classification` (12% label flips) | 2500 | 20 | 2 |

## 3. Splits

For each dataset and each of 10 seeds, the data are split with stratification into
**train (50%)**, **calibration (20%)** and **test (30%)**. Models are fitted on the
training split only. Calibrators and conformal thresholds use the calibration split only.
The test split is then transformed by each shift condition.

## 4. Models

Logistic Regression, RBF SVM, Random Forest (200 trees), Gradient Boosting
(100 trees, depth 3), k-NN (k = 15) and Gaussian Naive Bayes. No deep learning is used.
Scale-sensitive models are wrapped with `StandardScaler`. The SVM obtains probabilities
from Platt-scaled margins fitted by 5-fold cross-fitting on the training split
(`CalibratedClassifierCV(..., method="sigmoid", ensemble=False)`), so its "uncalibrated"
row refers to that built-in training-time scaling, not to raw margins.

## 5. Calibrators

| Name | Description |
|---|---|
| `none` | Predicted probabilities as produced by the model |
| `platt` | One-vs-rest sigmoid on the logit of each class probability, renormalised |
| `isotonic` | One-vs-rest isotonic regression, probabilities floored at 1e-4 and renormalised |
| `temperature` | One scalar `T` fitted by minimising calibration-set negative log-likelihood of `softmax(log p / T)` |

## 6. Distribution shifts

| Name | Definition |
|---|---|
| `iid` | The untouched test split |
| `cov_mild` / `cov_strong` | Test points are subsampled (60%, without replacement) with probability proportional to `exp(gamma * z)`, `z` being the standardised first-principal-component score computed on the training data, with `gamma` = 1 and 2. `P(y given x)` is unchanged: a pure covariate shift |
| `noise_mild` / `noise_strong` | Gaussian noise with standard deviation `sigma` times each feature's training standard deviation is added to every test feature, with `sigma` = 0.5 and 1.0. This violates exchangeability between calibration and test data |

All models see exactly the same shifted samples within a (dataset, seed) pair.

**Shift severity** is the cross-fitted ROC-AUC of a domain classifier that separates
calibration features from shifted-test features (0.5 means indistinguishable).

## 7. Conformal prediction

Target miscoverage `alpha = 0.10`. Conformity scores are computed on the calibration split
from the uncalibrated probabilities of each model.

* **LAC:** `s(x, y) = 1 - p_y(x)`; the set contains every label with `1 - p_k <= q`.
* **APS:** randomised adaptive prediction sets with `s(x, y) = (mass of labels ranked above y) + U * p_y`.
* **Weighted variants (`lac_w`, `aps_w`):** the quantile is replaced by the weighted
  quantile of Tibshirani et al. (2019) with weights `w(x) = p_target(x) / p_cal(x)`.
  Weights come from a domain classifier: standardise, project on the leading 10
  principal components, add squares, fit an L2-regularised logistic regression (C = 0.02)
  with 5-fold cross-fitting, and convert odds to a density ratio. Weights are clipped to
  `[0.02, 30]`.

## 8. Metrics

* Accuracy, log-loss, multiclass Brier score.
* **ECE:** top-label expected calibration error with 10 equal-width bins.
* **Coverage:** fraction of test points whose label is in the prediction set.
* **Set size:** mean number of labels per set; **empty fraction:** share of empty sets.

## 9. Statistical analysis

Results are averaged over seeds within each **block** = (dataset, model), giving
`9 x 6 = 54` blocks. For each shift condition:

* A **Friedman test** compares treatments (calibrators, or conformal variants) across blocks.
* Average ranks and the **Nemenyi** critical difference (alpha = 0.05) and pairwise
  p-values follow Demsar (2006). For conformal variants the ranked quantity is the
  absolute coverage gap `|coverage - 0.90|`.
* The **calibration gain** is the per-block reduction in ECE (or log-loss) relative to
  the uncalibrated model, with a 95% percentile bootstrap interval (2000 resamples).
* **Severity analysis:** Spearman correlation between domain-classifier AUC and the
  per-run change in ECE / log-loss / coverage relative to the no-shift run.

## 10. Reproducibility

Splits, shifts, model seeds and the APS randomisation are all seeded, so rerunning
`make all` regenerates identical tables and figures on the same library versions.
