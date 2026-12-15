# Can You Trust a Classical Model's Confidence When the Data Shift? Calibration and Conformal Prediction under Distribution Shift

**Author:** Deepak Kumar Ghadei  
**Scope:** classical machine learning only (linear models, SVM, trees, ensembles, k-NN, Naive Bayes); no deep learning.

## Abstract

Predicted probabilities are only useful if they mean what they say. We study how well six
classical classifiers are calibrated, whether post-hoc calibration (Platt scaling, isotonic
regression, temperature scaling) fixes them, and whether split conformal prediction keeps its
90% coverage guarantee when the test data differ from the calibration data. Across nine
datasets, six models, five shift conditions and ten random splits (54 dataset-model blocks per
condition), uncalibrated models are mostly miscalibrated even without shift (mean expected
calibration error, ECE, 0.068). Post-hoc calibration roughly halves it (0.030 to 0.035), with
isotonic regression best on ECE and Platt and temperature scaling best on log-loss. The
benefit holds under covariate shift but disappears under strong feature noise, where isotonic
regression becomes significantly worse than the other methods and Gaussian Naive Bayes degrades
sharply. Split conformal prediction attains 0.90 to 0.91 coverage without shift and under a
principal-component covariate tilt, but falls to 0.73 (LAC) and 0.82 (APS) under strong noise.
Classifier-based density-ratio weighting recovers part of the loss (0.77 and 0.84) while
enlarging the sets. A label-free severity score (domain-classifier AUC) is positively
associated with the increase in ECE (Spearman rho = 0.22) and negatively with conformal
coverage (rho = -0.20 for LAC).

## 1. Introduction

A classifier that reports 90% confidence should be right about nine times in ten. Two families
of tools address this: **calibration**, which post-processes probabilities so that confidence
matches accuracy (Platt, 1999; Zadrozny and Elkan, 2002; Niculescu-Mizil and Caruana, 2005;
Guo et al., 2017), and **conformal prediction**, which turns any model's scores into prediction
sets with a finite-sample coverage guarantee under exchangeability (Vovk et al., 2005;
Angelopoulos and Bates, 2021). Both are fitted on held-out calibration data and both silently
assume that deployment data resemble it. Ovadia et al. (2019) showed that deep models' uncertainty degrades under
shift; far less is documented about the classical models that still dominate tabular work.

We ask four questions (RQ1 to RQ4, see `docs/methodology.md`): how miscalibrated are classical
models, does post-hoc calibration help, does conformal coverage survive shift and can
importance weighting repair it, and can the severity of a shift be measured without labels.

## 2. Methods in brief

**Data and models.** Nine offline tabular datasets (three from scikit-learn and six generated
with `make_classification`, covering linear, non-linear, imbalanced, high-dimensional,
multiclass and noisy-label regimes). Models: Logistic Regression, RBF SVM, Random Forest,
Gradient Boosting, k-NN and Gaussian Naive Bayes. Splits are 50% train, 20% calibration and
30% test, repeated over 10 seeds.

**Shifts.** (i) *No shift*; (ii) *covariate shift*: the test set is exponentially tilted
along its first principal component (gamma = 1 and 2), leaving `P(y | x)` unchanged;
(iii) *feature noise*: Gaussian noise with standard deviation 0.5 or 1.0 times each feature's
standard deviation. Severity is measured by the ROC-AUC of a cross-fitted domain classifier
(Table 0).

| Condition | Domain-classifier AUC | Mean accuracy (uncalibrated) |
|---|---|---|
| No shift | 0.52 | 0.858 |
| Covariate, mild | 0.61 | 0.860 |
| Covariate, strong | 0.65 | 0.859 |
| Noise, mild | 0.57 | 0.805 |
| Noise, strong | 0.77 | 0.714 |

**Calibrators and conformal methods.** Platt, isotonic and temperature scaling, fitted on the
calibration split. Split conformal prediction with the LAC score (Sadinle et al., 2019) and
randomised APS (Romano et al., 2020) at `alpha = 0.10`, plus weighted versions following
Tibshirani et al. (2019) with density ratios from a domain classifier.

**Statistics.** Friedman tests with Nemenyi post-hoc comparisons (Demsar, 2006) across 54
dataset-model blocks, and bootstrap confidence intervals for calibration gains.

## 3. Results

### 3.1 Uncalibrated models are mostly miscalibrated, in model-specific directions (RQ1)

| Model | No shift | Cov. mild | Cov. strong | Noise mild | Noise strong | Signed gap, no shift |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.038 | 0.044 | 0.044 | 0.045 | 0.106 | -0.007 |
| SVM (RBF) | 0.042 | 0.045 | 0.047 | 0.044 | 0.089 | -0.028 |
| Gradient Boosting | 0.043 | 0.047 | 0.048 | 0.050 | 0.120 | -0.026 |
| Gaussian NB | 0.075 | 0.079 | 0.082 | 0.181 | 0.284 | +0.069 |
| k-NN | 0.081 | 0.086 | 0.086 | 0.067 | 0.048 | -0.075 |
| Random Forest | 0.128 | 0.131 | 0.133 | 0.158 | 0.146 | -0.133 |

*Mean ECE per model and shift; the last column is mean confidence minus accuracy without
shift (negative = underconfident).*

Logistic Regression, SVM and Gradient Boosting are the best calibrated without shift (ECE of
about 0.04). Random Forest is the worst (0.128) and is **underconfident** by 13 points, the
familiar effect of averaging many trees whose votes rarely reach 0 or 1. k-NN is also
underconfident (coarse neighbour fractions), while Gaussian Naive Bayes is the only
**overconfident** model without shift (+6.9 points), as its independence assumption multiplies
correlated evidence (Figure 1).

![Reliability diagrams without shift](../figures/fig01_reliability_no_shift.png)

### 3.2 Post-hoc calibration roughly halves ECE without shift (RQ2)

| Calibrator | ECE, no shift | Log-loss, no shift | ECE, strong noise | Log-loss, strong noise |
|---|---|---|---|---|
| Uncalibrated | 0.068 | 0.438 | 0.132 | 1.330 |
| Platt | 0.034 | 0.364 | 0.122 | 0.905 |
| Isotonic | 0.030 | 0.375 | 0.148 | 1.021 |
| Temperature | 0.035 | 0.367 | 0.119 | 0.862 |

Without shift, all three calibrators beat the uncalibrated baseline in ECE (Friedman
chi-square = 39.3, N = 54, critical difference 0.64). Isotonic (average rank 2.07) and
temperature scaling (2.09) are statistically indistinguishable from Platt (2.41) and clearly
better than doing nothing (3.43; Nemenyi p < 0.001 for isotonic and temperature, p = 0.0002
for Platt). The mean ECE reduction is 0.038 for isotonic (95% CI 0.025 to 0.051), 0.034 for
Platt and 0.033 for temperature scaling. For log-loss, the one-parameter and two-parameter
methods (temperature, Platt) are preferred, because isotonic regression's step functions
produce extreme probabilities on the small calibration sets (the wine data has only 36
calibration points).

![ECE reduction](../figures/fig05_calibration_gain.png)

### 3.3 The benefit survives covariate shift but not strong feature noise (RQ2)

Under both covariate shifts the ordering is unchanged and gains stay close to the no-shift
values (isotonic 0.039, Platt 0.032 to 0.033, temperature 0.032). Under **strong noise** the
picture changes (Figure 4):

* The ECE reductions of Platt (0.010, CI -0.005 to 0.028) and temperature scaling (0.013, CI
  -0.005 to 0.033) are no longer distinguishable from zero.
* Isotonic regression is the only method that gets *worse* than the baseline in mean ECE
  (0.148 versus 0.132), and its average rank (3.50) is significantly worse than every other
  option (Nemenyi p < 0.001); the other three are not separable (ranks 1.89 for temperature,
  2.24 for Platt, 2.37 for no calibration).
* Log-loss still improves substantially on average (1.330 to 0.862 for temperature scaling),
  but a heavy tail of blocks, chiefly Gaussian NB (log-loss 0.78 without shift and 4.41 under
  strong noise), keeps the bootstrap interval across blocks wide.
* Calibration errors change sign for several models: Gradient Boosting and Logistic Regression
  move from slightly underconfident (-0.026, -0.007) to overconfident (+0.101, +0.107), while
  Naive Bayes reaches +0.256. k-NN's underconfidence disappears (-0.075 to -0.008).

![ECE vs shift](../figures/fig04_ece_vs_shift.png)

A recalibration map learned on clean data therefore transfers when the input distribution
moves but the conditional label distribution is unchanged, and breaks when the input-to-label
relationship effectively changes, as it does when features are corrupted.

![Critical difference diagrams](../figures/fig09_critical_difference.png)

### 3.4 Conformal coverage holds under covariate tilt, fails under noise, and weighting helps partially (RQ3)

| Condition | LAC | LAC weighted | APS | APS weighted |
|---|---|---|---|---|
| No shift | 0.908 (1.18) | 0.910 (1.21) | 0.902 (1.29) | 0.901 (1.29) |
| Covariate, mild | 0.911 (1.18) | 0.911 (1.18) | 0.901 (1.29) | 0.901 (1.29) |
| Covariate, strong | 0.908 (1.18) | 0.908 (1.18) | 0.903 (1.29) | 0.901 (1.28) |
| Noise, mild | 0.842 (1.16) | 0.852 (1.21) | 0.872 (1.35) | 0.877 (1.40) |
| Noise, strong | 0.730 (1.11) | 0.773 (1.29) | 0.823 (1.43) | 0.841 (1.57) |

*Mean marginal coverage (mean set size in parentheses); target 0.90.*

* **Without shift** all four methods are valid: 0.90 to 0.91, as the finite-sample guarantee
  predicts. LAC produces smaller sets (1.18 labels) than APS (1.29) at slightly higher coverage.
* **Covariate tilt along the first principal component does not break coverage.** Accuracy
  barely moves (0.858 to 0.859), so the conformity-score distribution is essentially
  unchanged and weighting has nothing to repair. This is a property of the tilt used here;
  shifts that concentrate on regions where the model is wrong would behave differently.
* **Feature noise breaks coverage.** At strong noise LAC covers only 73.0% of labels and
  returns empty sets for 9.6% of points; APS degrades more gracefully (82.3%). The damage is
  uneven across datasets: LAC coverage falls to 47.0% on `digits` but stays at 82.5% on
  `syn_highdim`.
* **Density-ratio weighting recovers part of the gap, at the price of larger sets.** At
  strong noise it lifts LAC from 0.730 to 0.773 (set size 1.11 to 1.29) and APS from 0.823 to
  0.841 (1.43 to 1.57); on `digits` LAC rises from 0.470 to 0.619. Friedman tests on the
  absolute coverage gap at strong noise (chi-square = 73.2, p < 0.001) rank weighted APS first
  (1.61), then APS (1.96), weighted LAC (2.94) and LAC (3.49). The two APS variants are not separable from each other, nor are the two LAC
  variants (critical difference 0.64), but both APS variants rank significantly better than
  both LAC variants.

Weighting cannot fully restore coverage here because the weights are only as good as the
domain classifier: its AUC under strong noise is 0.77, the estimated weights are clipped at 30
and have mean 2.9 (they should average 1), and the validity theory of weighted conformal
prediction requires the covariate-shift assumption, which feature noise violates.

![Conformal coverage](../figures/fig06_conformal_coverage.png)

### 3.5 Shift severity predicts degradation without labels (RQ4)

Across 2160 model runs under shift, the domain-classifier AUC correlates positively with the
rise in uncalibrated ECE relative to the no-shift run (Spearman rho = 0.22) and log-loss
(rho = 0.19), and negatively with the coverage gap of LAC (rho = -0.20), LAC weighted
(-0.14), APS (-0.10) and APS weighted (-0.05); all p < 0.05. The associations are modest
because severity is a single scalar shared by all models, while sensitivity to shift is
strongly model-specific (Naive Bayes versus k-NN, for example). It is nonetheless a free
early-warning signal: it needs unlabeled deployment features only.

![Shift severity](../figures/fig10_shift_severity.png)

## 4. Discussion

1. **Choose the calibrator for the metric and the regime.** With representative calibration
   data, isotonic regression gives the lowest ECE, whereas Platt scaling and temperature
   scaling give the best log-loss with far less variance on small calibration sets. When shift
   is expected, temperature scaling is the safest option: one parameter, no step function,
   best average rank under strong noise.
2. **Model choice matters more than the calibrator for the worst offenders.** Random Forest
   and k-NN are structurally underconfident and benefit most from recalibration; Naive Bayes
   is the model whose confidence cannot be trusted once inputs are corrupted.
3. **Conformal guarantees are only as strong as exchangeability.** Marginal coverage held to
   within about one point of the target wherever the shift left conformity scores unchanged
   and fell as low as 0.73 where it did not. A coverage monitor and the AUC severity score above are cheap
   safeguards.
4. **APS is more robust than LAC under noise,** at the cost of larger sets (1.43 versus 1.11
   labels at strong noise).

## 5. Limitations

* Shifts are simulated. Covariate shift is a tilt along a single direction and noise is
  isotropic Gaussian; real shifts (new sensors, population changes, label shift) may behave
  differently, and label shift is not covered.
* Nine datasets (three real, six synthetic), with small calibration sets for `wine` (36
  points) and `breast_cancer` (114 points), where isotonic regression is unreliable.
* Models use fixed, reasonable hyperparameters rather than tuned ones; tuning could change
  the calibration ranking.
* ECE depends on the binning scheme (10 equal-width bins here); log-loss and Brier score are
  reported alongside it.
* Averaging over seeds before ranking gives 54 blocks per test, but blocks that share a
  dataset are not independent; Nemenyi p-values should be read as indicative.
* Weighted conformal prediction uses estimated, clipped density ratios, so its guarantees are
  approximate.

## 6. Conclusion

For classical models, post-hoc calibration is cheap and effective when the data are
representative: ECE falls by about half and the Friedman-Nemenyi comparison identifies
isotonic, temperature and Platt scaling as equivalent winners on ECE. Under strong feature
noise those gains vanish, isotonic regression becomes harmful, and conformal coverage drops
from 0.90 to 0.73 (LAC) or 0.82 (APS). Importance weighting and APS recover part of the
shortfall, and a domain-classifier AUC computed from unlabeled features flags when to
distrust both. Calibrated probabilities and conformal sets should therefore be monitored,
not assumed, after deployment.

## References

1. Angelopoulos, A. N., and Bates, S. (2021). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv:2107.07511.
2. Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1-3.
3. Demsar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, 7, 1-30.
4. Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
5. Niculescu-Mizil, A., and Caruana, R. (2005). Predicting good probabilities with supervised learning. *ICML*.
6. Ovadia, Y., et al. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS*.
7. Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*. MIT Press.
8. Romano, Y., Sesia, M., and Candes, E. J. (2020). Classification with valid and adaptive coverage. *NeurIPS*.
9. Sadinle, M., Lei, J., and Wasserman, L. (2019). Least ambiguous set-valued classifiers with bounded error levels. *Journal of the American Statistical Association*, 114(525), 223-234.
10. Shimodaira, H. (2000). Improving predictive inference under covariate shift by weighting the log-likelihood function. *Journal of Statistical Planning and Inference*, 90(2), 227-244.
11. Tibshirani, R. J., Barber, R. F., Candes, E. J., and Ramdas, A. (2019). Conformal prediction under covariate shift. *NeurIPS*.
12. Vovk, V., Gammerman, A., and Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
13. Zadrozny, B., and Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *KDD*.
