"""Run the experiment grid: train, score and save every configuration.

A configuration is one combination of feature set, outlier treatment, scaling,
class imbalance strategy and label setting. Each one is scored by stratified
5-fold cross-validation on the training set, then fitted on the whole training
set and scored on the same-selection test set. Test scores are saved but never
used to choose anything.

Every configuration is saved as soon as it finishes, and its JSON file is
written last. A run can therefore be stopped at any point, with Ctrl+C or by
switching the computer off, and the same command carries on where it stopped.

Usage, from the repo root (leave out "-m cuml.accel" to run on the CPU):
    python -m cuml.accel src/experiment_runner.py tune lr --train-size 50000 --test-size 100000
    python -m cuml.accel src/experiment_runner.py run lr --train-size 50000 --test-size 100000 --hours 24
    python src/experiment_runner.py summary lr

or from a notebook:
    runner = ExperimentRunner(train_size=50_000, same_selection_size=100_000)
    runner.tune("lr")
    runner.run("lr", hours=24)
    table = summarize("lr")
"""

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import signal
import subprocess
import sys
import time
import traceback
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# cuml.accel doesn't add the script's own folder to the import path, as Python does
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_dr18_export import CLASSES, REPO_ROOT
from dr18_data import RANDOM_STATE, SAME_SELECTION, data_hashes, load_objects, make_sets
from evaluation import evaluate
from feature_sets import FEATURE_SETS, FLUXES, RADII, TOP_K, build_features
from model_specs import SPECS
from preprocessing import (
    LABELS, OUTLIERS, RESAMPLING, class_weights, cv_folds, impossible_or_failed, make_pipeline,
    training_rows)

RESULTS_DIR = REPO_ROOT / "results"
# Version of the file layout described in results/schema.json
SCHEMA_VERSION = 1
# This many failures in a row means something is broken, not one odd configuration
MAX_FAILURES_IN_A_ROW = 5


# --- Configurations -----------------------------------------------------------

@dataclass(frozen=True)
class Config:
    model: str
    feature_set: str = "all"
    outliers: str = "T0"
    scaling: str = "standard"
    imbalance: str = "none"
    labels: str = "all_labels"

    @property
    def id(self):
        return "__".join(asdict(self).values())

    @property
    def data_key(self):
        """Everything that decides the preprocessed data; the rest only affects the fit."""
        return SPECS[self.model].precision, self.feature_set, self.outliers, self.scaling, self.labels


def reference_config(model):
    """The configuration hyperparameters are tuned on."""
    return Config(model, scaling=SPECS[model].reference_scaling)


def make_grid(model, feature_sets=None):
    """Every configuration of one model, ordered so that work can be shared.

    Configurations that differ only in the imbalance strategy come one after
    the other, because they use the same preprocessed data.
    """
    if model == "dummy":
        return [reference_config(model)]
    spec = SPECS[model]
    return [
        Config(model, feature_set, outliers, scaling, imbalance, labels)
        for feature_set, labels, outliers, scaling, imbalance in itertools.product(
            feature_sets or FEATURE_SETS, LABELS, OUTLIERS, spec.scalings, spec.imbalance)
    ]


def equivalent_config(config):
    """The configuration that gives the same result as this one, or None.

    log10 scaling only changes fluxes and radii. Without them it is the same as
    standard scaling, so the result doesn't have to be computed twice.
    """
    features = FEATURE_SETS[config.feature_set]
    if config.scaling == "log10" and not any(f in FLUXES or f in RADII for f in features):
        return Config(**{**asdict(config), "scaling": "standard"})
    return None


# --- Files --------------------------------------------------------------------

def write_safely(path, write):
    """Write a file under a temporary name, then rename it.

    A file with its final name is therefore always complete, whatever
    interrupts the run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(temporary, "wb") as file:
            write(file)
            file.flush()
            # Without this, a power cut could leave an empty file behind the final name
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, content, indent=None):
    text = json.dumps(content, indent=indent, allow_nan=False)
    write_safely(path, lambda file: file.write(text.encode("utf-8")))


def write_csv(path, table):
    write_safely(path, lambda file: table.to_csv(file, index=False, lineterminator="\n"))


def result_path(config, results_dir=RESULTS_DIR):
    return results_dir / "runs" / config.model / config.feature_set / f"{config.id}.json"


def load_result(config, results_dir=RESULTS_DIR):
    """Saved record and per-object predictions of one configuration."""
    path = result_path(config, results_dir)
    record = json.loads(path.read_text(encoding="utf-8"))
    source = Config(**record["same_as"]) if record["same_as"] else config
    with np.load(result_path(source, results_dir).with_suffix(".npz")) as arrays:
        return record, {name: arrays[name] for name in arrays.files}


def finished_ids(model, results_dir=RESULTS_DIR):
    folder = results_dir / "runs" / model
    return {path.stem for path in folder.glob("*/*.json")}


# --- What a run was made with -------------------------------------------------

def gpu_enabled():
    """True when the script was started through cuml.accel."""
    accel = sys.modules.get("cuml.accel")
    return accel is not None and accel.enabled()


@contextmanager
def record_backend(gpu_class):
    """Collect where the fits of a model really ran, since cuml.accel can fall back to the CPU."""
    used = {"backend": "cpu", "fallback_reasons": []}
    if not gpu_enabled() or gpu_class is None:
        yield used
        return
    from cuml.accel import profile
    with profile(quiet=True) as calls:
        yield used
    fits = calls.method_calls.get(f"{gpu_class}.fit")
    if fits is not None and fits.gpu_calls:
        used["backend"] = "mixed" if fits.cpu_calls else "gpu"
    used["fallback_reasons"] = sorted(
        {reason for name, stats in calls.method_calls.items()
         if name.startswith(f"{gpu_class}.") for reason in stats.fallback_reasons})


def library_versions():
    versions = {"python": platform.python_version()}
    for name in ("scikit-learn", "imbalanced-learn", "numpy", "pandas", "scipy", "cuml-cu13"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def hardware():
    info = {"system": platform.platform(), "cpu_threads": os.cpu_count(), "gpu": None}
    if gpu_enabled():
        import cupy
        info["gpu"] = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
    return info


def git_commit():
    run = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    return run.stdout.strip() if run.returncode == 0 else None


def code_hash():
    """One hash over src/, so results can be tied to code that wasn't committed yet."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        # Windows and Linux checkouts differ in line endings only
        digest.update(path.name.encode() + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


# --- Runner -------------------------------------------------------------------

@dataclass
class Split:
    """Preprocessed data of one cross-validation fold, or of the final fit."""
    X_fit: np.ndarray
    y_fit: np.ndarray
    X_score: np.ndarray
    y_score: np.ndarray
    seconds: float
    # Columns the model sees, which the top_mi sets choose on the fitting rows
    features: list


class ExperimentRunner:
    """Loads the data once, then tunes models and runs their grids."""

    def __init__(self, train_size, same_selection_size, results_dir=RESULTS_DIR,
                 source="src/experiment_runner.py"):
        self.results_dir = Path(results_dir)
        # Script or notebook that started the run
        self.source = source

        print("Loading the data...", flush=True)
        # The data settings every configuration of a grid has to share
        self.settings = {
            "schema_version": SCHEMA_VERSION,
            "train_size": train_size,
            "same_selection_size": same_selection_size,
            "random_state": RANDOM_STATE,
            "accelerated": gpu_enabled(),
            "versions": library_versions(),
            "data_sha256": data_hashes(),
        }
        self.run_info = {"hardware": hardware(), "git_commit": git_commit(), "code_sha256": code_hash()}

        sets = make_sets(load_objects(), train_size, same_selection_size)
        self.train, self.test = sets.train, sets.tests[SAME_SELECTION]
        # Integer codes in the order of CLASSES, which is also scikit-learn's order
        self.y_train = self.train["class"].map(CLASSES.index).to_numpy("int64")
        self.y_test = self.test["class"].map(CLASSES.index).to_numpy("int64")
        self.test_failed = impossible_or_failed(self.test)
        self.test_clean = (self.test["clean"] == 1).to_numpy()
        self._splits_key, self._splits = None, None

        print(f"{len(self.train):,} training objects, {len(self.test):,} test objects, "
              f"running on the {'GPU' if gpu_enabled() else 'CPU'}", flush=True)

    # Data

    def _make_splits(self, config):
        """The five folds and the final fit, preprocessed for one configuration.

        The last result is kept, because the configurations that follow each
        other in the grid only differ in the imbalance strategy.
        """
        if self._splits_key == config.data_key:
            return self._splits
        self._splits = None

        X = build_features(self.train, config.feature_set)
        X_test = build_features(self.test, config.feature_set)
        rows = [(X.iloc[fit], self.y_train[fit], X.iloc[score], self.y_train[score])
                for fit, score in cv_folds(self.train, config.outliers, config.labels)]
        final = training_rows(self.train, config.outliers, config.labels)
        rows.append((X[final], self.y_train[final], X_test, self.y_test))

        dtype = SPECS[config.model].precision
        splits = []
        for X_fit, y_fit, X_score, y_score in rows:
            start = time.perf_counter()
            preprocessing, _ = self._split_pipeline(config, "passthrough")
            X_fit = np.asarray(preprocessing.fit_transform(X_fit, y_fit), dtype)
            X_score = np.asarray(preprocessing.transform(X_score), dtype)
            features = (preprocessing.named_steps["select"].features_
                        if config.feature_set in TOP_K else list(X.columns))
            splits.append(Split(X_fit, y_fit, X_score, y_score,
                                time.perf_counter() - start, features))
        self._splits_key, self._splits = config.data_key, splits
        return splits

    @staticmethod
    def _split_pipeline(config, model):
        """The configuration's pipeline in two parts: preprocessing, then resampling and model."""
        pipeline = make_pipeline(
            config.feature_set, config.outliers, config.scaling, config.imbalance, model)
        n_last = 2 if config.imbalance in RESAMPLING else 1
        return pipeline[:-n_last], pipeline[-n_last:]

    # One configuration

    def _fit_and_score(self, config, params, split):
        """Scores per class for the scoring rows, with the times and iterations it took."""
        spec = SPECS[config.model]
        weights = class_weights(split.y_fit, config.imbalance)
        _, model = self._split_pipeline(config, spec.build(params, weights))

        start = time.perf_counter()
        model.fit(split.X_fit, split.y_fit)
        fitted = time.perf_counter()
        scores = (model.predict_proba if spec.probabilities else model.decision_function)(split.X_score)
        scores = np.asarray(scores, dtype="float64")
        done = time.perf_counter()
        if spec.probabilities:
            # The GPU models return 32-bit probabilities, which add up to 1 only roughly
            scores /= scores.sum(axis=1, keepdims=True)

        if list(model.classes_) != list(range(len(CLASSES))):
            raise ValueError(f"Unexpected classes: {model.classes_}")
        times = {"fit_seconds": fitted - start, "predict_seconds": done - fitted}
        # Shows a solver that ran into its limit, which the GPU version doesn't warn about
        n_iter = getattr(model[-1], "n_iter_", None)
        times["n_iter"] = None if n_iter is None else int(np.max(n_iter))
        return scores, times

    def cross_validate(self, config, params):
        """Metrics and times of each fold."""
        folds = []
        for split in self._make_splits(config)[:-1]:
            scores, times = self._fit_and_score(config, params, split)
            folds.append({**evaluate(split.y_score, scores, SPECS[config.model].probabilities), **times})
        return folds

    def evaluate_config(self, config, params):
        """Run one configuration. Returns its record and the arrays saved next to it."""
        spec = SPECS[config.model]
        started = datetime.now(timezone.utc)
        with warnings.catch_warnings(record=True) as caught, record_backend(spec.gpu_class) as used:
            warnings.simplefilter("always")
            folds = self.cross_validate(config, params)
            final = self._make_splits(config)[-1]
            scores, times = self._fit_and_score(config, params, final)

        # Outliers stay in the test set, so it is also scored with and without
        # the objects each outlier rule would have removed
        groups = {
            "all": np.ones(len(self.test), dtype=bool),
            "T1_flagged": self.test_failed, "T1_kept": ~self.test_failed,
            "T2_flagged": ~self.test_clean, "T2_kept": self.test_clean,
        }
        test_metrics = {
            name: evaluate(self.y_test[rows], scores[rows], spec.probabilities) if rows.any() else None
            for name, rows in groups.items()}

        record = {
            "config_id": config.id,
            "config": asdict(config),
            "same_as": None,
            "params": params,
            "features": final.features,
            "n_fit": len(final.y_fit),
            "cv": {"folds": folds, **self._fold_summary(folds)},
            SAME_SELECTION: {**test_metrics, **times},
            "preprocess_seconds": sum(split.seconds for split in self._make_splits(config)),
            **used,
            "warnings": sorted({f"{w.category.__name__}: {w.message}"[:300] for w in caught}),
            "started_utc": started.isoformat(timespec="seconds"),
            "source": self.source,
            **self.run_info,
            **self.settings,
        }
        # Half precision keeps three significant digits, at half the disk space
        arrays = {"predicted": scores.argmax(axis=1).astype("uint8"),
                  "scores": scores.astype("float16")}
        return record, arrays

    @staticmethod
    def _fold_summary(folds):
        """Mean and standard deviation over the folds of every single-number metric."""
        names = [name for name, value in folds[0].items() if isinstance(value, float)]
        values = {name: [fold[name] for fold in folds] for name in names}
        return {"mean": {name: float(np.mean(v)) for name, v in values.items()},
                "std": {name: float(np.std(v)) for name, v in values.items()}}

    # Tuning

    def tune(self, model):
        """Try every hyperparameter combination on the reference configuration.

        Each combination is saved when it finishes, so tuning can be resumed too.
        Returns the combination with the highest mean macro-F1.
        """
        path = self.results_dir / "tuning" / f"{model}.csv"
        sizes = {key: self.settings[key] for key in ("train_size", "same_selection_size", "accelerated")}
        rows = []
        if path.exists():
            rows = pd.read_csv(path).to_dict("records")
            if any(row[key] != value for row in rows for key, value in sizes.items()):
                raise ValueError(f"{path} was made with other settings; move it away to tune again")

        grid = SPECS[model].tuning_grid
        done = {row["params"] for row in rows}
        config = reference_config(model)
        for values in itertools.product(*grid.values()):
            params = dict(zip(grid, values))
            key = json.dumps(params)
            if key in done:
                continue
            with warnings.catch_warnings(record=True) as caught, \
                    record_backend(SPECS[model].gpu_class) as used:
                warnings.simplefilter("always")
                folds = self.cross_validate(config, params)
            summary = self._fold_summary(folds)
            rows.append({
                "config_id": config.id, "params": key,
                "macro_f1_mean": summary["mean"]["macro_f1"], "macro_f1_std": summary["std"]["macro_f1"],
                **{f"macro_f1_fold{i}": fold["macro_f1"] for i, fold in enumerate(folds)},
                **{f"{name}_mean": summary["mean"].get(name)
                   for name in ("accuracy", "balanced_accuracy", "mcc", "macro_roc_auc", "log_loss",
                                "fit_seconds", "predict_seconds")},
                "backend": used["backend"], "n_warnings": len(caught), **sizes,
            })
            write_csv(path, pd.DataFrame(rows))
            print(f"{key}: macro-F1 {rows[-1]['macro_f1_mean']:.4f}", flush=True)
        return best_params(model, self.results_dir)

    # Grid

    def _check_settings(self, model, params):
        """Refuse to mix results made with different data, versions or hyperparameters."""
        path = self.results_dir / "runs" / model / "settings.json"
        # Through JSON, so both sides hold the same types
        settings = json.loads(json.dumps({**self.settings, "params": params}))
        if not path.exists():
            write_json(path, settings, indent=2)
            return
        saved = json.loads(path.read_text(encoding="utf-8"))
        different = [key for key in settings.keys() | saved.keys() if settings.get(key) != saved.get(key)]
        if different:
            details = "\n".join(f"  {key}: {saved.get(key)} before, {settings.get(key)} now"
                                for key in sorted(different))
            raise ValueError(f"The results in {path.parent} were made with other settings:\n{details}\n"
                             "Go back to those settings, or move the folder away to start again.")

    def _save_objects(self):
        """Test objects in the row order of the saved predictions."""
        path = self.results_dir / "objects" / f"{SAME_SELECTION}.csv"
        table = self.test[["objID", "specObjID", "class", "clean", "flags"]].assign(
            T1_flagged=self.test_failed)
        if path.exists():
            saved = pd.read_csv(path, usecols=["specObjID"], dtype=str)["specObjID"]
            if saved.tolist() != table["specObjID"].tolist():
                raise ValueError(f"{path} lists other objects than this run's test set")
            return
        write_csv(path, table)

    def _save(self, config, record, arrays):
        path = result_path(config, self.results_dir)
        if arrays is not None:
            write_safely(path.with_suffix(".npz"), lambda file: np.savez_compressed(file, **arrays))
        # Last, since the JSON file is what marks a configuration as finished
        write_json(path, record)
        path.with_suffix(".error.txt").unlink(missing_ok=True)

    def run(self, model, params=None, feature_sets=None, hours=None):
        """Run the configurations that aren't finished yet.

        Uses the model's grid hyperparameters unless `params` is given. Stops
        after `hours`, on Ctrl+C or when the grid is done. A configuration
        that fails is noted in an .error.txt file and tried again next time.
        """
        if params is None:
            params = grid_params(model, self.results_dir)
        self._check_settings(model, params)
        self._save_objects()

        grid = make_grid(model, feature_sets)
        finished = finished_ids(model, self.results_dir)
        todo = [config for config in grid if config.id not in finished]
        print(f"{model}: {len(grid) - len(todo):,} of {len(grid):,} configurations already finished",
              flush=True)

        start = last_report = time.monotonic()
        n_done = n_failed = failures_in_a_row = 0
        try:
            for config in todo:
                if hours is not None and time.monotonic() - start > hours * 3600:
                    print("Time is up.", flush=True)
                    break
                try:
                    twin = equivalent_config(config)
                    if twin is not None and twin.id in finished:
                        record = json.loads(result_path(twin, self.results_dir).read_text(encoding="utf-8"))
                        record.update(config_id=config.id, config=asdict(config), same_as=asdict(twin))
                        arrays = None
                    else:
                        record, arrays = self.evaluate_config(config, params)
                    self._save(config, record, arrays)
                except Exception:
                    n_failed += 1
                    failures_in_a_row += 1
                    error = traceback.format_exc()
                    write_safely(result_path(config, self.results_dir).with_suffix(".error.txt"),
                                 lambda file: file.write(error.encode("utf-8")))
                    print(f"FAILED {config.id}: {error.splitlines()[-1]}", flush=True)
                    if failures_in_a_row == MAX_FAILURES_IN_A_ROW:
                        raise RuntimeError(f"{MAX_FAILURES_IN_A_ROW} configurations failed in a row")
                    continue
                finished.add(config.id)
                n_done += 1
                failures_in_a_row = 0
                if time.monotonic() - last_report > 60:
                    last_report = time.monotonic()
                    pace = (last_report - start) / n_done
                    left = len(todo) - n_done - n_failed
                    print(f"{datetime.now():%H:%M}  {n_done:,} done, {left:,} left, {pace:.1f} s each, "
                          f"about {left * pace / 3600:.1f} h to go", flush=True)
        except KeyboardInterrupt:
            print("Stopped. The same command carries on from here.", flush=True)
        finally:
            print(f"{model}: {n_done:,} finished in this sitting, {n_failed:,} failed, "
                  f"{len(todo) - n_done:,} left", flush=True)


# --- Reading results back -----------------------------------------------------

def best_params(model, results_dir=RESULTS_DIR):
    """Hyperparameters with the highest mean macro-F1 in the tuning table."""
    path = results_dir / "tuning" / f"{model}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} doesn't exist yet; tune {model} first")
    table = pd.read_csv(path)
    n_expected = len(list(itertools.product(*SPECS[model].tuning_grid.values())))
    if len(table) != n_expected:
        raise ValueError(f"{path} has {len(table)} of {n_expected} combinations; finish tuning first")
    return json.loads(table.loc[table["macro_f1_mean"].idxmax(), "params"])


def grid_params(model, results_dir=RESULTS_DIR):
    """Hyperparameters the grid runs with: the ones set in SPECS, otherwise the best from tuning."""
    spec = SPECS[model]
    if spec.grid_params is not None:
        return dict(spec.grid_params)
    return best_params(model, results_dir) if spec.tuning_grid else {}


def summarize(model, results_dir=RESULTS_DIR):
    """Collect every finished configuration in one table and save it to summary/."""
    rows = []
    for path in sorted((results_dir / "runs" / model).glob("*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        row = {"config_id": record["config_id"], **record["config"]}
        for statistic in ("mean", "std"):
            row |= {f"cv_{name}_{statistic}": value for name, value in record["cv"][statistic].items()}
        for group, metrics in record[SAME_SELECTION].items():
            if not isinstance(metrics, dict):
                continue
            # The full test set gets every metric, the outlier groups only the main ones
            names = metrics if group == "all" else ("n_objects", "macro_f1", "recall")
            prefix = "test" if group == "all" else f"test_{group}"
            for name in names:
                if name.startswith("confusion"):
                    continue
                value = metrics[name]
                row |= ({f"{prefix}_{name}_{label}": v for label, v in value.items()}
                        if isinstance(value, dict) else {f"{prefix}_{name}": value})
        row |= {
            "n_fit": record["n_fit"],
            "fit_seconds": record[SAME_SELECTION]["fit_seconds"],
            "n_iter": record[SAME_SELECTION]["n_iter"],
            "predict_seconds": record[SAME_SELECTION]["predict_seconds"],
            "backend": record["backend"],
            "n_warnings": len(record["warnings"]),
            "same_as": Config(**record["same_as"]).id if record["same_as"] else None,
            "git_commit": record["git_commit"],
        }
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No finished configurations for {model} in {results_dir}")
    table = pd.DataFrame(rows)
    write_csv(results_dir / "summary" / f"{model}.csv", table)
    return table


def main():
    parser = argparse.ArgumentParser(description="Tune a model, run its grid or summarize the results.")
    parser.add_argument("action", choices=["tune", "run", "summary"])
    parser.add_argument("model", choices=list(SPECS))
    parser.add_argument("--train-size", type=int, help="number of training objects")
    parser.add_argument("--test-size", type=int, help="number of same-selection test objects")
    parser.add_argument("--hours", type=float, help="stop after this many hours")
    parser.add_argument("--feature-sets", nargs="+", choices=list(FEATURE_SETS), metavar="SET",
                        help="only run these feature sets")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    if args.action == "summary":
        table = summarize(args.model, args.results_dir)
        print(f"{len(table):,} configurations")
        return
    if not args.train_size or not args.test_size:
        parser.error("--train-size and --test-size are needed to tune or run")
    # Closing the terminal or stopping the process ends a run the same way as Ctrl+C
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.default_int_handler)

    runner = ExperimentRunner(args.train_size, args.test_size, args.results_dir)
    if args.action == "tune":
        print("Best:", runner.tune(args.model))
    else:
        runner.run(args.model, feature_sets=args.feature_sets, hours=args.hours)


if __name__ == "__main__":
    main()
