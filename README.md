# Calibration and Conformal Prediction of Classical ML Models under Distribution Shift

Can you trust a classical model's confidence when the data shift? This repository studies
that question with **classical machine learning only** (no deep learning): six classifiers,
three post-hoc calibrators, four split-conformal methods, five shift conditions, nine
datasets and ten random splits, analysed with Friedman + Nemenyi tests.

Full write-up: [`reports/report.md`](reports/report.md) · Protocol: [`docs/methodology.md`](docs/methodology.md) · All tables: [`results/tables.md`](results/tables.md)

## Headline findings

| Question | Result |
|---|---|
| How miscalibrated are uncalibrated classical models? | Mean ECE 0.068 without shift. Random Forest (0.128) and k-NN (0.081) are underconfident, Gaussian NB (0.075) is overconfident; Logistic Regression, SVM and Gradient Boosting are best (about 0.04). |
| Does post-hoc calibration help? | Yes without shift: ECE falls to 0.030 (isotonic), 0.034 (Platt), 0.035 (temperature). Isotonic is best on ECE; Platt and temperature are best on log-loss. |
| Does that survive shift? | Under covariate tilt, yes. Under strong feature noise the gains vanish and isotonic regression becomes significantly worse than the alternatives (ECE 0.148 vs 0.132 uncalibrated). |
| Does conformal coverage survive shift? | Target 90%. Holds under covariate tilt (0.90 to 0.91). Under strong noise LAC drops to 0.73 and APS to 0.82. |
| Does density-ratio weighting help? | Partly: LAC 0.73 to 0.77, APS 0.82 to 0.84, at the cost of larger sets. |
| Can severity be measured without labels? | Domain-classifier AUC correlates with the rise in ECE (Spearman 0.22) and with the coverage shortfall of LAC (-0.20). |

![Conformal coverage under shift](figures/fig06_conformal_coverage.png)

![Critical-difference diagrams](figures/fig09_critical_difference.png)

## Repository layout

```
calibration-conformal-under-shift/
├── configs/
│   ├── default.yaml          # full study (9 datasets x 6 models x 5 shifts x 10 seeds)
│   └── smoke.yaml            # small configuration used by CI
├── src/calshift/
│   ├── data.py               # dataset registry (offline)
│   ├── models.py             # six classical classifiers
│   ├── calibration.py        # Platt, isotonic, temperature scaling
│   ├── conformal.py          # LAC / APS split conformal + weighted conformal
│   ├── shift.py              # covariate / noise shifts, density-ratio estimator
│   ├── metrics.py            # accuracy, log-loss, Brier, ECE, reliability bins
│   ├── experiment.py         # experiment runner and result merging
│   ├── stats.py              # Friedman, Nemenyi, bootstrap CI
│   ├── analysis.py           # summary tables and statistical tests
│   ├── plots.py              # all figures
│   └── config.py
├── scripts/
│   ├── run_experiments.py    # run the grid, write results/*.csv
│   ├── analyze_results.py    # build results/tables/*.csv and results/tables.md
│   └── make_figures.py       # render figures/*.png
├── tests/                    # 34 unit and end-to-end tests
├── results/                  # merged metrics, conformal, reliability, shift + tables/
├── figures/                  # fig01 ... fig10
├── reports/report.md         # research report
├── docs/methodology.md       # experimental protocol
├── .github/workflows/ci.yml  # tests + smoke run on every push
├── Makefile, run_all.sh, pyproject.toml, requirements.txt, LICENSE, CITATION.cff
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
pip install -e .

make test        # 34 tests
make smoke       # fast end-to-end run on the small configuration
make all         # full study: experiments -> tables -> figures (about 3 minutes on one core)
```

Equivalent explicit commands:

```bash
python scripts/run_experiments.py --n-jobs 4      # results/*.csv (finished datasets are cached in results/raw)
python scripts/analyze_results.py                 # results/tables/*.csv and results/tables.md
python scripts/make_figures.py                    # figures/*.png
```

Everything is seeded, so reruns reproduce the committed tables and figures on the same library versions.

## Study design

* **Models:** Logistic Regression, RBF SVM, Random Forest, Gradient Boosting, k-NN, Gaussian Naive Bayes.
* **Calibrators:** uncalibrated, Platt (one-vs-rest sigmoid), isotonic (one-vs-rest), temperature scaling.
* **Conformal:** split conformal with LAC and randomised APS scores, each with and without covariate-shift weighting (Tibshirani et al., 2019), `alpha = 0.10`.
* **Shifts:** none; PCA-direction covariate tilt (mild, strong); Gaussian feature noise (mild, strong). Severity = cross-fitted domain-classifier AUC.
* **Data:** breast cancer, wine, digits (scikit-learn) and six synthetic problems (linear, non-linear, imbalanced, high-dimensional, multiclass, noisy labels). Nothing is downloaded.
* **Statistics:** Friedman test + Nemenyi post-hoc over 54 dataset-model blocks, bootstrap CIs for calibration gains, Spearman correlation for severity.

## Using the library

```python
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from calshift.calibration import build_calibrator
from calshift.conformal import conformal_quantile, lac_scores, lac_sets, evaluate_sets
from calshift.data import load_dataset
from calshift.metrics import expected_calibration_error

X, y = load_dataset("syn_nonlinear")
X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)
X_cal, X_te, y_cal, y_te = train_test_split(X_rest, y_rest, test_size=0.6, stratify=y_rest, random_state=0)

clf = GaussianNB().fit(X_tr, y_tr)
P_cal, P_te = clf.predict_proba(X_cal), clf.predict_proba(X_te)

temp = build_calibrator("temperature").fit(P_cal, y_cal)
print("ECE before/after:", expected_calibration_error(P_te, y_te),
      expected_calibration_error(temp.transform(P_te), y_te))

q = conformal_quantile(lac_scores(P_cal, y_cal), alpha=0.1)
print(evaluate_sets(lac_sets(P_te, q), y_te))
```

## References

Platt (1999); Zadrozny and Elkan (2002); Niculescu-Mizil and Caruana (2005); Guo et al. (2017);
Vovk, Gammerman and Shafer (2005); Sadinle, Lei and Wasserman (2019); Romano, Sesia and Candes (2020);
Tibshirani, Barber, Candes and Ramdas (2019); Angelopoulos and Bates (2021); Demsar (2006);
Ovadia et al. (2019). Full citations are in the report.

## License

MIT, see [`LICENSE`](LICENSE).
