"""Preprocessing choices compared in the experiments, as scikit-learn steps.

Four factors are applied here: label quality, outlier treatment, scaling and
class imbalance. Rules that need no fitting (which rows to train on) are
applied to the training rows of each fold. Everything learned from data
(percentiles, scaling, feature ranking, resampling) is a pipeline step, so it
only ever sees training folds.

Usage:
    X = build_features(train, "all")
    for fit_rows, score_rows in cv_folds(train, outliers="T1", labels="all_labels"):
        model = make_pipeline("all", "T1", "standard", "none", LogisticRegression())
        model.fit(X.iloc[fit_rows], train["class"].iloc[fit_rows])
"""

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import (
    FunctionTransformer, MaxAbsScaler, MinMaxScaler, PowerTransformer, QuantileTransformer,
    RobustScaler, StandardScaler)

from check_dr18_export import BANDS
from dr18_data import RANDOM_STATE, stratified_sample
from feature_sets import FLUXES, MAGNITUDES, RADII, SURFACE_BRIGHTNESS, TOP_K

LABELS = ["all_labels", "clean_labels"]
OUTLIERS = ["T0", "T1", "T2", "T3"]
SCALINGS = ["none", "standard", "robust", "minmax", "maxabs",
            "quantile_uniform", "quantile_normal", "yeo_johnson", "log10"]
CLASS_WEIGHTS = ["balanced", "partial_weights"]
RESAMPLING = ["over_full", "over_partial", "under_full", "under_partial",
              "smote_full", "smote_partial"]
IMBALANCE = ["none"] + CLASS_WEIGHTS + RESAMPLING

# Default radii (arcsec) SDSS stores when it can't measure a Petrosian radius,
# read off the histogram in 01_data_exploration.ipynb
PILE_UP_RADII = [2.970, 4.584, 7.356, 11.306, 18.02, 27.92, 43.77, 68.31, 106.74, 166.5, 258.4]
# Bit 8 of the SDSS photometry flags: no Petrosian radius in at least one band
NOPETRO = 1 << 8

# SDSS magnitudes are asinh magnitudes, which stay finite at zero flux. These are
# the magnitude at zero flux and the softening flux (nanomaggies) in each band
ZERO_FLUX_MAG = {"u": 24.63, "g": 25.11, "r": 24.80, "i": 24.36, "z": 22.83}
SOFTENING_FLUX = {"u": 0.14, "g": 0.09, "r": 0.12, "i": 0.18, "z": 0.74}


# --- Which rows to train on ---------------------------------------------------

def impossible_or_failed(df):
    """T1: rows with an impossible value or a failed Petrosian radius."""
    radius = df[[f"petroRad_{b}" for b in BANDS]].to_numpy()
    half_light = df[[f"petroR50_{b}" for b in BANDS]].to_numpy()

    impossible_size = ((radius > 250) | (half_light > radius)).any(axis=1)
    # u is left out, since faint objects are often undetected in u
    failed_magnitude = np.any(
        # 0.02 mag of slack, since the published limits are rounded
        [(df[b] > 23) | (df[b] >= ZERO_FLUX_MAG[b] - 0.02) for b in ("g", "r", "i", "z")], axis=0)
    at_default = np.any(
        [np.abs(radius / default - 1) < 0.0015 for default in PILE_UP_RADII], axis=0).any(axis=1)
    failed_radius = at_default & ((df["flags"] & NOPETRO) != 0).to_numpy()

    return impossible_size | failed_magnitude | failed_radius


def training_rows(df, outliers, labels):
    """True for the rows a configuration trains on."""
    if outliers not in OUTLIERS or labels not in LABELS:
        raise ValueError(f"Unknown setting: {outliers}, {labels}")
    keep = np.ones(len(df), dtype=bool)
    if outliers == "T1":
        keep &= ~impossible_or_failed(df)
    elif outliers == "T2":
        keep &= (df["clean"] == 1).to_numpy()
    if labels == "clean_labels":
        keep &= (df["zWarning"] == 0).to_numpy()
    return keep


def cv_folds(train, outliers, labels, n_splits=5):
    """Yield (fitting rows, scoring rows) as positions, for stratified cross-validation.

    The folds are the same for every configuration. The outlier and label
    settings only remove fitting rows. Scoring rows follow the test set rules
    (zWarning = 0, outliers kept), so every configuration is scored on the same
    objects.
    """
    keep = training_rows(train, outliers, labels)
    reliable = (train["zWarning"] == 0).to_numpy()
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
    for fit, score in folds.split(np.zeros(len(train)), train["class"]):
        yield fit[keep[fit]], score[reliable[score]]


# --- Steps learned from the training folds ------------------------------------

class PercentileClipper(TransformerMixin, BaseEstimator):
    """T3: clip each feature at the 0.5th and 99.5th percentiles, faint side open.

    The training data stops at u = 19.6, so an upper percentile would set u to
    about 19.6 for every object in the faint test set. Magnitudes are capped at
    their zero-flux value instead, and fluxes and surface brightness have no
    limit on the faint side.
    """

    def __init__(self, low=0.005, high=0.995):
        self.low = low
        self.high = high

    def fit(self, X, y=None):
        self.lower_ = X.quantile(self.low)
        self.upper_ = X.quantile(self.high)
        for name in X.columns:
            if name in MAGNITUDES:
                self.upper_[name] = ZERO_FLUX_MAG[MAGNITUDES[name]]
            elif name in SURFACE_BRIGHTNESS:
                self.upper_[name] = np.inf
            elif name in FLUXES:
                self.lower_[name] = -np.inf
        return self

    def transform(self, X):
        return X.clip(self.lower_, self.upper_, axis=1)


# Rankings already computed in this session. The three top_mi sets, and every
# scaling and imbalance setting, share the ranking of the same training rows
_rankings = {}


class TopMutualInformation(TransformerMixin, BaseEstimator):
    """Keep the k features with the highest mutual information with the class."""

    def __init__(self, k, sample_size=100_000):
        self.k = k
        self.sample_size = sample_size

    def fit(self, X, y):
        # Mutual information is slow on every row, so it uses a random sample
        # that keeps the class shares
        labels = pd.DataFrame({"class": np.asarray(y)})
        rows = stratified_sample(labels, min(self.sample_size, len(labels))).index
        sample, sample_y = X.iloc[rows], labels["class"].iloc[rows].to_numpy()

        key = joblib.hash((list(X.columns), sample.to_numpy(), sample_y.astype("U6")))
        if key not in _rankings:
            _rankings[key] = pd.Series(
                mutual_info_classif(sample, sample_y, random_state=RANDOM_STATE),
                index=X.columns,
            ).sort_values(ascending=False, kind="stable")
        self.scores_ = _rankings[key]
        self.features_ = list(self.scores_.index[:self.k])
        return self

    def transform(self, X):
        return X[self.features_]


def log_flux_radius(X):
    """log10 of the fluxes and radii; other features are left as they are.

    Fluxes can be zero or negative when an object is fainter than the sky noise,
    where log10 is undefined. They use the asinh form SDSS defines its
    magnitudes with: it equals log10 for bright objects and passes smoothly
    through zero for faint ones.
    """
    X = X.copy()
    for name in X.columns:
        if name in FLUXES:
            softening = SOFTENING_FLUX[FLUXES[name]]
            X[name] = np.arcsinh(X[name] / (2 * softening)) / np.log(10) + np.log10(softening)
        elif name in RADII:
            X[name] = np.log10(X[name])
    return X


def scaling_steps(scaling):
    """Unfitted steps for one scaling option; the last one returns a plain array."""
    if scaling == "log10":
        return [("log", FunctionTransformer(log_flux_radius)), ("scale", StandardScaler())]
    scalers = {
        "none": FunctionTransformer(np.asarray),
        "standard": StandardScaler(),
        "robust": RobustScaler(),
        "minmax": MinMaxScaler(),
        "maxabs": MaxAbsScaler(),
        "quantile_uniform": QuantileTransformer(random_state=RANDOM_STATE),
        "quantile_normal": QuantileTransformer(output_distribution="normal", random_state=RANDOM_STATE),
        "yeo_johnson": PowerTransformer(),
    }
    return [("scale", scalers[scaling])]


# --- Class imbalance ----------------------------------------------------------

def class_weights(y, imbalance):
    """Weight per class for the fitting rows `y`, or None if the setting uses no weights.

    Balanced weights are inversely proportional to the class sizes. Partial
    weights are their square roots.
    """
    if imbalance not in CLASS_WEIGHTS:
        return None
    counts = pd.Series(np.asarray(y)).value_counts().sort_index()
    weights = len(y) / (len(counts) * counts)
    if imbalance == "partial_weights":
        weights = np.sqrt(weights)
    return {label: float(weight) for label, weight in weights.items()}


def _partial_sizes(y, reference):
    """Class sizes proportional to the square root of their counts."""
    counts = pd.Series(np.asarray(y)).value_counts()
    return {label: int(round(np.sqrt(n * reference(counts)))) for label, n in counts.items()}


def partial_over(y):
    """The largest class keeps its size and the others are raised."""
    return _partial_sizes(y, max)


def partial_under(y):
    """The smallest class keeps its size and the others are reduced."""
    return _partial_sizes(y, min)


def make_sampler(imbalance):
    """Unfitted resampling step."""
    samplers = {
        "over_full": RandomOverSampler(random_state=RANDOM_STATE),
        "over_partial": RandomOverSampler(sampling_strategy=partial_over, random_state=RANDOM_STATE),
        "under_full": RandomUnderSampler(random_state=RANDOM_STATE),
        "under_partial": RandomUnderSampler(sampling_strategy=partial_under, random_state=RANDOM_STATE),
        "smote_full": SMOTE(random_state=RANDOM_STATE),
        "smote_partial": SMOTE(sampling_strategy=partial_over, random_state=RANDOM_STATE),
    }
    return samplers[imbalance]


def make_pipeline(feature_set, outliers, scaling, imbalance, model):
    """Unfitted pipeline for one configuration.

    T1, T2 and the label setting choose training rows, so they are applied by
    `training_rows` or `cv_folds` before fitting. Class weights belong to the
    model and come from `class_weights`. Resampling follows scaling, because
    SMOTE looks for neighbours by distance; it only runs while fitting.
    """
    if outliers not in OUTLIERS or imbalance not in IMBALANCE:
        raise ValueError(f"Unknown setting: {outliers}, {imbalance}")
    steps = []
    if outliers == "T3":
        steps.append(("clip", PercentileClipper()))
    if feature_set in TOP_K:
        steps.append(("select", TopMutualInformation(TOP_K[feature_set])))
    steps += scaling_steps(scaling)
    if imbalance in RESAMPLING:
        steps.append(("resample", make_sampler(imbalance)))
    steps.append(("model", model))
    return Pipeline(steps)
