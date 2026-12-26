"""The five models: how each one is built, which settings it runs with and its tuning grid.

Every model is a plain scikit-learn estimator, so the same code runs on the CPU
or, when started through cuml.accel, on the GPU.

Usage:
    model = SPECS["rf"].build({"max_depth": 16}, weights=None)
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from sklearn import config_context
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsOneClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from dr18_data import RANDOM_STATE
from preprocessing import CLASS_WEIGHTS, IMBALANCE, SCALINGS


class OneVsOneSVC(ClassifierMixin, BaseEstimator):
    """RBF support vector machine with one two-class SVC per pair of classes.

    The GPU version of SVC only takes two classes and a numeric gamma. gamma is
    set to `gamma_scale` / (number of features x variance of the training data),
    so a gamma_scale of 1 is scikit-learn's own "scale" default. A fixed gamma
    couldn't be reused across the grid, because the distances it is compared
    with depend on the scaling and on the number of features.
    """

    def __init__(self, C=1.0, gamma_scale=1.0, class_weight=None):
        self.C = C
        self.gamma_scale = gamma_scale
        self.class_weight = class_weight

    def fit(self, X, y):
        X = np.asarray(X)
        self.gamma_ = float(self.gamma_scale / (X.shape[1] * X.var(dtype="float64")))
        svc = SVC(kernel="rbf", C=self.C, gamma=self.gamma_, cache_size=1000)
        if self.class_weight is None:
            self.pairs_ = OneVsOneClassifier(svc).fit(X, y)
        else:
            # Each pair is relabelled 0 and 1, so class weights would no longer
            # match their classes. Weights per object do, but scikit-learn only
            # passes them on to the pairs when metadata routing is switched on
            weights = compute_sample_weight(self.class_weight, y)
            with config_context(enable_metadata_routing=True):
                pairs = OneVsOneClassifier(svc.set_fit_request(sample_weight=True))
                self.pairs_ = pairs.fit(X, y, sample_weight=weights)
        self.classes_ = self.pairs_.classes_
        return self

    def decision_function(self, X):
        return self.pairs_.decision_function(np.asarray(X))

    def predict(self, X):
        return self.pairs_.predict(np.asarray(X))


def logistic_regression(params, weights):
    """Logistic Regression, on the CPU if it has class weights.

    The GPU version ignores class weights for three classes without a warning,
    so a weighted run would return the unweighted result.
    """
    model = LogisticRegression
    if weights is not None:
        # cuml.accel keeps the original scikit-learn class here; without it there is only one
        model = getattr(LogisticRegression, "_cpu_class", LogisticRegression)
    return model(max_iter=1000, class_weight=weights, **params)


@dataclass(frozen=True)
class ModelSpec:
    # (hyperparameters, class weights or None) -> unfitted model
    build: Callable
    # Values tried once on the reference configuration
    tuning_grid: dict = field(default_factory=dict)
    # Hyperparameters the whole grid runs with. None: the best combination from tuning
    grid_params: dict | None = None
    scalings: tuple = tuple(SCALINGS)
    imbalance: tuple = tuple(IMBALANCE)
    # Scaling of the reference configuration
    reference_scaling: str = "standard"
    # Class whose fits show in the cuml.accel record; None if it never runs on the GPU
    gpu_class: str | None = None
    # Precision of the data the model is fitted on. Preprocessing is always 64-bit
    precision: str = "float64"
    # False if the model gives decision scores instead of probabilities
    probabilities: bool = True


SPECS = {
    # Always predicts the largest class: the score any real model has to beat
    "dummy": ModelSpec(
        build=lambda params, weights: DummyClassifier(strategy="most_frequent"),
        scalings=("none",), imbalance=("none",), reference_scaling="none",
    ),
    "lr": ModelSpec(
        build=logistic_regression,
        tuning_grid={"C": [0.01, 0.1, 1, 10, 100]},
        gpu_class="LogisticRegression",
    ),
    # KNN has no class weights
    "knn": ModelSpec(
        build=lambda params, weights: KNeighborsClassifier(n_jobs=-1, **params),
        tuning_grid={"n_neighbors": [3, 5, 9, 15, 25, 50], "weights": ["uniform", "distance"]},
        imbalance=tuple(name for name in IMBALANCE if name not in CLASS_WEIGHTS),
        gpu_class="KNeighborsClassifier",
    ),
    # Trees split on one feature at a time, so scaling changes nothing for them
    "dt": ModelSpec(
        build=lambda params, weights: DecisionTreeClassifier(
            random_state=RANDOM_STATE, class_weight=weights, **params),
        tuning_grid={"max_depth": [4, 6, 8, 12, 16, 24], "min_samples_leaf": [1, 5, 20, 50]},
        scalings=("none",), reference_scaling="none",
    ),
    "rf": ModelSpec(
        build=lambda params, weights: RandomForestClassifier(
            random_state=RANDOM_STATE, class_weight=weights, n_jobs=-1, **params),
        tuning_grid={"n_estimators": [100, 300], "max_depth": [12, 16, 24],
                     "min_samples_leaf": [1, 5]},
        # 300 trees scored 0.0002 higher in macro-F1 but took three times as long to fit
        grid_params={"n_estimators": 100, "max_depth": 24, "min_samples_leaf": 1},
        scalings=("none",), reference_scaling="none",
        gpu_class="RandomForestClassifier",
    ),
    "svm": ModelSpec(
        build=lambda params, weights: OneVsOneSVC(class_weight=weights, **params),
        tuning_grid={"C": [1, 10, 100], "gamma_scale": [0.3, 1, 3]},
        # C = 100 with a gamma_scale of 0.3 scored 0.0004 higher in macro-F1, but fits slow down as C grows
        grid_params={"C": 10, "gamma_scale": 1},
        # Two to three times faster on the GPU than 64-bit, with the same scores
        gpu_class="SVC", precision="float32", probabilities=False,
    ),
}
