"""Classical (non deep learning) base classifiers."""
from __future__ import annotations

from sklearn.base import ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODEL_NAMES = ["logreg", "svm", "rf", "gb", "knn", "nb"]

MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "svm": "SVM (RBF)",
    "rf": "Random Forest",
    "gb": "Gradient Boosting",
    "knn": "k-NN",
    "nb": "Gaussian NB",
}


def build_model(name: str, seed: int = 0) -> ClassifierMixin:
    """Build an unfitted classifier that exposes ``predict_proba``."""
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    if name == "svm":
        # Platt-scaled margins (5-fold, single refit) give the SVM a probability output.
        return make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(
                SVC(kernel="rbf", random_state=seed), method="sigmoid", ensemble=False
            ),
        )
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
    if name == "gb":
        return GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=seed)
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
    if name == "nb":
        return GaussianNB()
    raise KeyError(f"Unknown model '{name}'. Available: {MODEL_NAMES}")
