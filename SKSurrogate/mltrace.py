"""
MLTrace: A machine learning progress tracker
====================================================

This module provides some basic functionality to track the process of machine learning model development.
It sets up a SQLite db-file and stores selected models, graphs, and data (for convenience) and recovers them
as requested.

``mltrace`` uses `peewee <http://docs.peewee-orm.com/en/latest/>`_ and `pandas <https://pandas.pydata.org/>`_ for
data manipulation.

It also has built in capabilities to generate some typical plots and graph in machine learning.
"""

import hashlib
import json
import time
import numpy
import joblib
import warnings
from typing import Any
from peewee import (
    BareField,
    CharField,
    DateTimeField,
    FloatField,
    ForeignKeyField,
    IntegerField,
    Model,
    SqliteDatabase,
    TextField,
)
from datetime import datetime

from .dtypes import dtypes_agree
from .forecast_metrics import BASELINE_METHODS

from .temporal import (
    TEMPORAL_METADATA_KEY,
    TEMPORAL_REPORT_METADATA_KEY,
    ForecastFeatureBuilder,
    RollingOriginSplit,
    TemporalSpec,
    TemporalValidationError,
    make_supervised,
    recursive_steps,
    rolling_origin_indices,
    temporal_columns,
    validate_temporal_frame,
)

MLTRACK_DB = SqliteDatabase(None)

#: Metadata key under which the task's cross-validation splitter is stored.
CV_METADATA_KEY = "cv_splitter"

#: scikit-learn splitters offered as standard options for partitioning data
#: into train/test folds (see ``sklearn.model_selection``).
STANDARD_CV_SPLITTERS = [
    "KFold",
    "StratifiedKFold",
    "LeaveOneOut",
    "LeavePOut",
    "ShuffleSplit",
    "StratifiedShuffleSplit",
    "TimeSeriesSplit",
]

#: Splitters that respect observation order. A task with a declared temporal
#: spec may only use these: shuffled splitters train on the future and score on
#: the past, which leaks information and makes the reported score meaningless.
#: Kept separate from :data:`STANDARD_CV_SPLITTERS` so the tabular pickers never
#: offer a horizon-blind option.
TEMPORAL_CV_SPLITTERS = [
    "TimeSeriesSplit",
    "RollingOriginSplit",
]

#: Order-respecting splitters implemented by this library rather than by
#: scikit-learn; ``build_cv`` resolves these names before falling back to
#: ``sklearn.model_selection``.
TEMPORAL_SPLITTER_CLASSES = {
    "RollingOriginSplit": RollingOriginSplit,
}


def cv_to_spec(cv):
    """Serialize a cross-validation splitter into a JSON-serializable spec.

    Accepts an integer (number of ``(Stratified)KFold`` folds, the scikit-learn
    convention), ``None`` (the library default), or any object exposing
    ``get_params()`` such as the splitters in ``sklearn.model_selection``.
    """
    if cv is None:
        return {"type": "default"}
    if isinstance(cv, (int, numpy.integer)):
        value = int(cv)
        if value < 2:
            raise ValueError("cv must be an integer >= 2 when given as a fold count")
        return {"type": "n_splits", "value": value}
    params = _splitter_params(cv)
    spec = {key: (list(value) if isinstance(value, tuple) else value) for key, value in params.items()}
    spec["type"] = type(cv).__name__
    return spec


def _splitter_params(splitter):
    """Collect the constructor parameters of a cross-validation splitter.

    Estimator-like objects expose ``get_params``; plain splitters from
    ``sklearn.model_selection`` do not, so fall back to reading the attributes
    named in their ``__init__`` signature.
    """
    if hasattr(splitter, "get_params"):
        return splitter.get_params()
    import inspect

    params = {}
    try:
        signature = inspect.signature(type(splitter).__init__)
    except (TypeError, ValueError):
        return params
    for name, param in signature.parameters.items():
        if name == "self" or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        value = getattr(splitter, name, None)
        if value is not None and not callable(value):
            params[name] = value
    return params


def build_cv(spec):
    """Rebuild a cross-validation splitter from a spec produced by :func:`cv_to_spec`.

    Accepts an integer (number of ``(Stratified)KFold`` folds), ``None``, or a
    dictionary with a ``type`` key naming a class in ``sklearn.model_selection``
    plus its constructor parameters.
    """
    if spec is None:
        return None
    if isinstance(spec, (int, numpy.integer)):
        value = int(spec)
        if value < 2:
            raise ValueError("cv must be an integer >= 2 when given as a fold count")
        return value
    if not isinstance(spec, dict):
        raise ValueError("cv spec must be None, an integer, or a dictionary with a 'type' key")
    name = spec.get("type")
    if name == "default":
        return None
    if name == "n_splits":
        value = int(spec["value"])
        if value < 2:
            raise ValueError("cv must be an integer >= 2 when given as a fold count")
        return value
    import sklearn.model_selection

    cls = TEMPORAL_SPLITTER_CLASSES.get(name)
    if cls is None:
        cls = getattr(sklearn.model_selection, name, None)
    if cls is None or not isinstance(cls, type):
        raise ValueError(
            "Unknown cv splitter %r; expected one of %s"
            % (name, ", ".join(STANDARD_CV_SPLITTERS + list(TEMPORAL_SPLITTER_CLASSES)))
        )
    params = {key: value for key, value in spec.items() if key != "type"}
    return cls(**params)


def default_cv_spec():
    """Spec describing the library's default splitter."""
    from sklearn.model_selection import ShuffleSplit

    return cv_to_spec(ShuffleSplit(n_splits=3, test_size=0.25))


def cv_is_temporal_safe(cv):
    """Whether ``cv`` respects observation order.

    Accepts the same shapes :func:`cv_to_spec` accepts (a splitter instance, a
    spec dictionary, an integer fold count, or ``None``). ``None``, integer fold
    counts and the library default all resolve to a shuffled splitter, so they
    are *not* temporal-safe.
    """
    if cv is None:
        return False
    if isinstance(cv, dict):
        name = cv.get("type")
    elif isinstance(cv, (int, numpy.integer)):
        return False
    else:
        name = type(cv).__name__
    return name in TEMPORAL_CV_SPLITTERS


def prediction_interval_diagnostics(
    y_true,
    lower,
    upper,
    *,
    alpha=0.1,
    confidence_level=0.95,
    groups=None,
    max_groups=20,
):
    """Summarize held-out coverage, interval width, and central interval score.

    The Wilson interval quantifies binomial sampling uncertainty under an
    independent-held-out-observations assumption. It is not the split-conformal
    coverage guarantee and does not address distribution shift.
    """
    import math

    import numpy as np
    from scipy.stats import norm

    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1.")
    if not math.isfinite(confidence_level) or not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1.")
    if (
        isinstance(max_groups, bool)
        or not isinstance(max_groups, (int, numpy.integer))
        or not 1 <= max_groups <= 100
    ):
        raise ValueError("max_groups must be an integer between 1 and 100.")

    targets = np.asarray(y_true, dtype=float)
    lower_bounds = np.asarray(lower, dtype=float)
    upper_bounds = np.asarray(upper, dtype=float)
    if (
        targets.ndim != 1
        or lower_bounds.ndim != 1
        or upper_bounds.ndim != 1
        or targets.size == 0
        or lower_bounds.shape != targets.shape
        or upper_bounds.shape != targets.shape
    ):
        raise ValueError("Targets and interval bounds must be non-empty 1D arrays of equal length.")
    if not np.isfinite(targets).all():
        raise ValueError("Held-out targets must all be finite.")
    if np.isnan(lower_bounds).any() or np.isnan(upper_bounds).any():
        raise ValueError("Interval bounds cannot contain NaN.")
    if (
        np.isposinf(lower_bounds).any()
        or np.isneginf(upper_bounds).any()
        or np.any(lower_bounds > upper_bounds)
    ):
        raise ValueError("Intervals must have ordered bounds and may only be unbounded outward.")

    covered = (targets >= lower_bounds) & (targets <= upper_bounds)
    sample_size = int(targets.size)
    covered_count = int(np.sum(covered))
    empirical_coverage = covered_count / sample_size
    z_value = float(norm.ppf((1.0 + confidence_level) / 2.0))
    denominator = 1.0 + z_value**2 / sample_size
    center = (
        empirical_coverage + z_value**2 / (2.0 * sample_size)
    ) / denominator
    margin = z_value * math.sqrt(
        empirical_coverage * (1.0 - empirical_coverage) / sample_size
        + z_value**2 / (4.0 * sample_size**2)
    ) / denominator

    with np.errstate(over="ignore", invalid="ignore"):
        widths = upper_bounds - lower_bounds
        penalty = 2.0 / alpha
        scores = (
            widths
            + penalty * np.maximum(lower_bounds - targets, 0.0)
            + penalty * np.maximum(targets - upper_bounds, 0.0)
        )

    def safe_mean(values):
        if not np.isfinite(values).all():
            return None
        scale = float(np.max(np.abs(values)))
        if scale == 0.0:
            return 0.0
        result = float(np.mean(values / scale) * scale)
        return result if math.isfinite(result) else None

    def safe_median(values):
        if not np.isfinite(values).all():
            return None
        scale = float(np.max(np.abs(values)))
        if scale == 0.0:
            return 0.0
        result = float(np.median(values / scale) * scale)
        return result if math.isfinite(result) else None

    result = {
        "sample_size": sample_size,
        "covered_count": covered_count,
        "nominal_coverage": float(1.0 - alpha),
        "empirical_coverage": float(empirical_coverage),
        "coverage_interval": {
            "method": "Wilson score interval",
            "confidence_level": float(confidence_level),
            "lower": float(max(0.0, center - margin)),
            "upper": float(min(1.0, center + margin)),
        },
        "mean_interval_width": safe_mean(widths),
        "median_interval_width": safe_median(widths),
        "finite_interval_count": int(np.isfinite(widths).sum()),
        "unbounded_interval_count": int((~np.isfinite(widths)).sum()),
        "mean_interval_score": safe_mean(scores),
        "interval_score_method": "Winkler score for a central two-sided interval",
        "diagnostic_assumption": (
            "The Wilson interval assumes independent held-out coverage indicators; "
            "it is descriptive and is not a conformal guarantee."
        ),
    }
    if groups is not None:
        import pandas as pd

        group_values = pd.Series(groups, dtype="object").astype("string")
        if group_values.size != sample_size:
            raise ValueError("groups must have the same number of rows as the targets.")
        group_codes, group_labels = pd.factorize(group_values, sort=False)
        counts = numpy.bincount(
            group_codes[group_codes >= 0], minlength=len(group_labels)
        )
        ordered_codes = sorted(
            range(len(group_labels)),
            key=lambda code: (-int(counts[code]), str(group_labels[code])),
        )
        retained = ordered_codes[: int(max_groups)]
        subgroup_results = []
        for code in retained:
            mask = group_codes == code
            subgroup = prediction_interval_diagnostics(
                targets[mask],
                lower_bounds[mask],
                upper_bounds[mask],
                alpha=alpha,
                confidence_level=confidence_level,
            )
            subgroup_results.append(
                {
                    "group": str(group_labels[code]),
                    "row_count": int(counts[code]),
                    "sample_size": subgroup["sample_size"],
                    "covered_count": subgroup["covered_count"],
                    "empirical_coverage": subgroup["empirical_coverage"],
                    "coverage_interval": subgroup["coverage_interval"],
                }
            )
        other_count = int(sum(counts[code] for code in ordered_codes[max_groups:]))
        if other_count:
            mask = numpy.isin(group_codes, ordered_codes[max_groups:])
            subgroup = prediction_interval_diagnostics(
                targets[mask],
                lower_bounds[mask],
                upper_bounds[mask],
                alpha=alpha,
                confidence_level=confidence_level,
            )
            subgroup_results.append(
                {
                    "group": "Other (combined)",
                    "row_count": other_count,
                    "sample_size": subgroup["sample_size"],
                    "covered_count": subgroup["covered_count"],
                    "empirical_coverage": subgroup["empirical_coverage"],
                    "coverage_interval": subgroup["coverage_interval"],
                }
            )
        result["subgroup_coverage"] = {
            "group_limit": int(max_groups),
            "missing_group_count": int(numpy.sum(group_codes < 0)),
            "other_group_count": other_count,
            "groups": subgroup_results,
            "interpretation": (
                "Subgroup coverage estimates are diagnostic and can be highly "
                "uncertain for small groups; marginal conformal coverage does "
                "not imply conditional or subgroup coverage."
            ),
        }
    else:
        result["subgroup_coverage"] = None
    return result


def split_conformal_regression_interval(
    estimator,
    X_train,
    y_train,
    X_calibration,
    y_calibration,
    X_test,
    alpha=0.1,
):
    """Fit a regressor and produce split-conformal absolute-residual intervals.

    The estimator is fitted only on ``X_train``/``y_train``. Calibration labels
    determine the finite-sample corrected residual quantile, and test labels
    are not accepted. The marginal coverage guarantee assumes exchangeable
    calibration and future examples and a model fixed independently of the
    calibration set.
    """
    import math

    import numpy as np
    from sklearn.base import clone, is_classifier

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1.")
    if is_classifier(estimator):
        raise ValueError("Split conformal intervals require a regression estimator")

    y_train = np.asarray(y_train, dtype=float)
    y_calibration = np.asarray(y_calibration, dtype=float)
    if y_train.ndim != 1 or y_calibration.ndim != 1:
        raise ValueError("Split conformal regression supports single-target outputs only")
    if len(X_train) != y_train.size or len(X_calibration) != y_calibration.size:
        raise ValueError("Each feature matrix must have the same number of rows as its targets")
    if y_train.size < 1 or y_calibration.size < 1:
        raise ValueError("Training and calibration data must each contain at least one sample")
    if not np.isfinite(y_train).all() or not np.isfinite(y_calibration).all():
        raise ValueError("Training and calibration targets must all be finite")

    fitted_estimator = clone(estimator)
    fitted_estimator.fit(X_train, y_train)
    calibration_predictions = np.asarray(
        fitted_estimator.predict(X_calibration), dtype=float
    )
    test_predictions = np.asarray(fitted_estimator.predict(X_test), dtype=float)
    if (
        calibration_predictions.ndim != 1
        or calibration_predictions.shape != y_calibration.shape
        or test_predictions.ndim != 1
    ):
        raise ValueError("Estimator predictions must be one-dimensional")
    if not np.isfinite(calibration_predictions).all() or not np.isfinite(test_predictions).all():
        raise ValueError("Estimator predictions must all be finite")

    residuals = np.abs(y_calibration - calibration_predictions)
    rank = math.ceil((residuals.size + 1) * (1.0 - alpha))
    quantile = (
        float(np.partition(residuals, rank - 1)[rank - 1])
        if rank <= residuals.size
        else float("inf")
    )
    return {
        "estimator": fitted_estimator,
        "predictions": test_predictions,
        "lower": test_predictions - quantile,
        "upper": test_predictions + quantile,
        "quantile": quantile,
        "alpha": float(alpha),
        "coverage_level": float(1.0 - alpha),
        "calibration_size": int(residuals.size),
        "method": "split conformal regression (absolute residuals)",
        "coverage_assumption": (
            "marginal coverage under exchangeability when the fitted model is "
            "independent of the calibration set"
        ),
    }


def split_conformal_quantile_interval(
    lower_estimator,
    upper_estimator,
    X_train,
    y_train,
    X_calibration,
    y_calibration,
    X_test,
    alpha=0.1,
):
    """Fit quantile regressors and produce conformalized prediction intervals.

    The estimators should predict lower and upper conditional quantiles,
    commonly at ``alpha / 2`` and ``1 - alpha / 2``. They are cloned and fit
    only on the training partition. Calibration scores are
    ``max(lower - y, y - upper)`` after ordering the two predicted bounds.
    The finite-sample corrected score expands (or, when negative, contracts)
    test intervals. Test labels are not accepted.

    Marginal coverage assumes exchangeable calibration and future examples and
    estimators selected independently of the calibration set.
    """
    import math

    import numpy as np
    from sklearn.base import clone, is_classifier

    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1.")
    if is_classifier(lower_estimator) or is_classifier(upper_estimator):
        raise ValueError("Split conformal intervals require regression estimators")

    y_train = np.asarray(y_train, dtype=float)
    y_calibration = np.asarray(y_calibration, dtype=float)
    if y_train.ndim != 1 or y_calibration.ndim != 1:
        raise ValueError("Split conformal regression supports single-target outputs only")
    if len(X_train) != y_train.size or len(X_calibration) != y_calibration.size:
        raise ValueError("Each feature matrix must have the same number of rows as its targets")
    if y_train.size < 1 or y_calibration.size < 1:
        raise ValueError("Training and calibration data must each contain at least one sample")
    if not np.isfinite(y_train).all() or not np.isfinite(y_calibration).all():
        raise ValueError("Training and calibration targets must all be finite")

    fitted_lower = clone(lower_estimator)
    fitted_upper = clone(upper_estimator)
    fitted_lower.fit(X_train, y_train)
    fitted_upper.fit(X_train, y_train)

    calibration_lower = np.asarray(fitted_lower.predict(X_calibration), dtype=float)
    calibration_upper = np.asarray(fitted_upper.predict(X_calibration), dtype=float)
    test_lower = np.asarray(fitted_lower.predict(X_test), dtype=float)
    test_upper = np.asarray(fitted_upper.predict(X_test), dtype=float)
    if (
        calibration_lower.ndim != 1
        or calibration_upper.shape != calibration_lower.shape
        or calibration_lower.shape != y_calibration.shape
        or test_lower.ndim != 1
        or test_upper.shape != test_lower.shape
    ):
        raise ValueError("Estimator predictions must be one-dimensional and match their input rows")
    if (
        not np.isfinite(calibration_lower).all()
        or not np.isfinite(calibration_upper).all()
        or not np.isfinite(test_lower).all()
        or not np.isfinite(test_upper).all()
    ):
        raise ValueError("Estimator predictions must all be finite")

    calibration_lower, calibration_upper = (
        np.minimum(calibration_lower, calibration_upper),
        np.maximum(calibration_lower, calibration_upper),
    )
    test_lower, test_upper = (
        np.minimum(test_lower, test_upper),
        np.maximum(test_lower, test_upper),
    )
    scores = np.maximum(
        calibration_lower - y_calibration,
        y_calibration - calibration_upper,
    )
    rank = math.ceil((scores.size + 1) * (1.0 - alpha))
    correction = (
        float(np.partition(scores, rank - 1)[rank - 1])
        if rank <= scores.size
        else float("inf")
    )
    interval_lower = test_lower - correction
    interval_upper = test_upper + correction
    return {
        "lower_estimator": fitted_lower,
        "upper_estimator": fitted_upper,
        "lower": interval_lower,
        "upper": interval_upper,
        "empty_interval_mask": interval_lower > interval_upper,
        "correction": correction,
        "alpha": float(alpha),
        "coverage_level": float(1.0 - alpha),
        "calibration_size": int(scores.size),
        "method": "split conformalized quantile regression",
        "coverage_assumption": (
            "marginal coverage under exchangeability when the quantile "
            "estimators are fitted and selected independently of calibration data"
        ),
    }


def cv_param_defs(splitter_name):
    """Constructor parameter definitions for a standard CV splitter.

    Returns a list of ``{"name", "kind", "default"}`` entries (``kind`` is one
    of ``"int"``, ``"float"``, or ``"bool"``) covering the scalar parameters
    whose defaults are non-None, e.g. ``n_splits``, ``shuffle``, and ``gap``.
    ``test_size`` is included even when its default is ``None`` (scikit-learn's
    "auto"), in which case ``default`` is ``null`` — a UI can render it as an
    optional field where leaving it blank keeps the auto behavior. The result
    is JSON-serializable so an API can render editable form fields for each
    parameter.
    """
    import inspect

    import sklearn.model_selection

    cls = TEMPORAL_SPLITTER_CLASSES.get(splitter_name)
    if cls is None:
        cls = getattr(sklearn.model_selection, splitter_name, None)
    if cls is None or not isinstance(cls, type):
        return []
    try:
        signature = inspect.signature(cls.__init__)
        instance = cls()
    except (TypeError, ValueError):
        return []
    defs = []
    for name in signature.parameters:
        if name == "self":
            continue
        value = getattr(instance, name, None)
        # test_size defaults to None ("auto") on the (Stratified)ShuffleSplit
        # splitters and min_train defaults to None on RollingOriginSplit; both
        # are surfaced as optional fields with a null default.
        if value is None and name not in ("test_size", "min_train"):
            continue
        if isinstance(value, bool):
            kind = "bool"
        elif isinstance(value, int):
            kind = "int"
        elif isinstance(value, float) or (value is None and name == "test_size"):
            kind = "float"
        elif value is None and name == "min_train":
            kind = "int"
        else:
            continue
        defs.append({"name": name, "kind": kind, "default": value})
    return defs


class np2df(object):
    """
    A class to convert numpy ndarray to a pandas DataFrame. It produces a callable object which returns a
    `pandas.DataFrame`

    :param data: `numpy.ndarray` data
    :param clmns: a list of titles for pandas DataFrame column names.

        If None, it produces `C{num}` where `num` changes as the index of the ndarray does.
    """

    def __init__(self, data, clmns=None):
        self.data = data
        self.N = len(data[0])
        if clmns is None:
            self.Columns = ["C%d" % (_) for _ in range(self.N)]
        else:
            self.Columns = clmns

    def __call__(self, *args, **kwargs):
        from pandas import DataFrame

        dct = {}
        for idx in range(self.N):
            dct[self.Columns[idx]] = list(self.data[:, idx])
        return DataFrame(dct)


class Task(Model):
    """
    The class to generate the 'task` table in the SQLite db-file.
    This table keeps basic information about the task on hand, e.g., the task name, a brief description,
    target column, and columns to be ignored.
    """

    try:
        task_id = IntegerField(primary_key=True, unique=True, null=False, default=1)
        name = CharField(null=True)
        description = TextField(null=True)
        target = CharField(null=True)
        ignore = CharField(null=True)
        init_date = DateTimeField(default=datetime.now, null=True)
        last_mod_date = DateTimeField(default=datetime.now, null=True)
    except:
        pass

    class Meta:
        database = MLTRACK_DB


class TaskMetadata(Model):
    """Versioned key/value metadata associated with a tracked task."""

    try:
        metadata_id = IntegerField(primary_key=True, unique=True, null=False)
        task_id = ForeignKeyField(Task)
        key = CharField(null=False)
        value = TextField(null=True)
        date_modified = DateTimeField(default=datetime.now, null=True)
    except:
        pass

    class Meta:
        database = MLTRACK_DB


class MLModel(Model):
    """
    The class to generate the 'mlmodel` table in the SQLite db-file.
    It stores the scikit-learn scheme of the model/pipeline, its parameters, etc.
    """

    try:
        model_id = IntegerField(primary_key=True, unique=True, null=False)
        task_id = ForeignKeyField(Task)
        name = CharField(null=True)
        model_str = TextField(null=True)
        model_type = CharField(null=True)
        parameters = BareField(null=True)
        date_modified = DateTimeField(default=datetime.now, null=True)
    except:
        pass

    class Meta:
        database = MLTRACK_DB


class Metrics(Model):
    """
    The class to generate the 'metrics` table in the SQLite db-file.
    This table stores the calculated metrics of each stored model.
    """

    try:
        metrics_id = IntegerField(primary_key=True, unique=True, null=False)
        model_id = ForeignKeyField(MLModel)
        accuracy = FloatField(null=True)
        auc = FloatField(null=True)
        precision = FloatField(null=True)
        recall = FloatField(null=True)
        f1 = FloatField(null=True)
        mcc = FloatField(null=True)
        logloss = FloatField(null=True)
        variance = FloatField(null=True)
        max_error = FloatField(null=True)
        mse = FloatField(null=True)
        mae = FloatField(null=True)
        r2 = FloatField(null=True)
    except:
        pass

    class Meta:
        database = MLTRACK_DB


class Saved(Model):
    """
    The class to generate the 'saved` table in the SQLite db-file.
    It keeps the pickled version of a stored model that can be later recovered.
    """

    try:
        pickle_id = IntegerField(primary_key=True, unique=True, null=False)
        model_id = ForeignKeyField(MLModel)
        pickle = BareField(null=True)
        init_date = DateTimeField(default=datetime.now, null=True)
    except:
        pass

    class Meta:
        database = MLTRACK_DB


class Plots(Model):
    """
    The class to generate the 'plots` table in the SQLite db-file.
    This table stores `matplotlib` plots associated to each model.
    """

    try:
        plot_id = IntegerField(primary_key=True, unique=True, null=False)
        model_id = ForeignKeyField(MLModel)
        title = CharField(null=True)
        plot = BareField(null=True)
        init_date = DateTimeField(default=datetime.now, null=True)
    except:
        pass

    class Meta:
        database = MLTRACK_DB


class Data(Model):
    """
    The class to generate the 'data` table in the SQLite db-file.
    This table stores the whole given data for convenience.
    """

    class Meta:
        database = MLTRACK_DB


class Weights(Model):
    """
    The class to generate the 'weights` table in the SQLite db-file.
    Stores some sensitivity measures, correlations, etc.
    """

    class Meta:
        database = MLTRACK_DB


class mltrack(object):
    """
    This class instantiates an object that tracks the ML activities and store them upon request.

    :param task: 'str' the task name
    :param task_id: the id of an existing task, if the name is not provided.
    :param db_name: a file name for the SQLite database
    :param cv: the default cross validation method, must be a valid cv based on `sklearn.model_selection`;
            default: `ShuffleSplit(n_splits=3, test_size=.25)`
    :param encode: whether to preprocess the data automatically or not;
        default: `False`. This eagerly fits preprocessing on the full frame;
        use `FoldLocalDataPreprocessor` in a scikit-learn pipeline for CV.
    """

    def __init__(self, task, task_id=None, db_name="mltrack.db", cv=None, encode=False):
        self.db_name = db_name
        tables = [Task, TaskMetadata, MLModel, Metrics, Saved, Plots, Data, Weights]
        for tbl in tables:
            tbl._meta.database.init(self.db_name)
        MLTRACK_DB.connect(reuse_if_open=True)
        MLTRACK_DB.create_tables(tables)
        res = Task.select().where((Task.name == task) | (Task.task_id == task_id))
        if len(res) > 0:
            self.task = res[0].name
            self.task_id = res[0].task_id
            self.target = res[0].target
        else:
            new_task = Task.create(name=task, description="Initiated automatically")
            self.task = new_task.name
            self.task_id = new_task.task_id
        import sqlite3

        self.conn = sqlite3.connect(self.db_name)
        if cv is None:
            # Restore the splitter persisted for this task (if any), so every
            # tracker opened later keeps using the same partitioning method.
            stored_spec = self.GetMetadata().get(CV_METADATA_KEY)
            if stored_spec is not None:
                try:
                    self.cv = build_cv(stored_spec)
                except Exception:
                    from sklearn.model_selection import ShuffleSplit

                    self.cv = ShuffleSplit(n_splits=3, test_size=0.25)
            else:
                from sklearn.model_selection import ShuffleSplit

                self.cv = ShuffleSplit(n_splits=3, test_size=0.25)
        elif isinstance(cv, dict):
            self.cv = build_cv(cv)
        else:
            self.cv = cv
        self.X: Any = None
        self.y: Any = None
        self.encode = encode
        self.Updated, self.Loaded, self.Recovered = [], [], []
        self._split_cache = {}
        self._register_environment_metadata()

    def close(self):
        """Release SQLite handles held by this tracker instance and the shared Peewee database."""
        try:
            if getattr(self, "conn", None) is not None:
                self.conn.close()
                self.conn = None
        finally:
            try:
                MLTRACK_DB.close()
            except Exception:
                pass

    def __del__(self):
        """Close only this instance's sqlite handle.

        The shared Peewee database is process-wide: closing it from a garbage-
        collected tracker can tear down a connection another request is using.
        Explicit :meth:`close` remains responsible for the shared handle.
        """
        try:
            conn = getattr(self, "conn", None)
            if conn is not None:
                conn.close()
            self.conn = None
        except Exception:
            pass

    def _register_environment_metadata(self):
        """Record interpreter, dependency, hardware and git facts for reproducibility.

        The flat ``*_version`` keys are the historical contract and stay in place;
        the additive keys (``scipy_version`` and the optional backends only when
        installed, ``git_revision``/``git_dirty``, ``hardware``) let a manifest
        reader reconstruct the environment without touching the database schema.
        """
        import importlib.metadata
        import platform

        from .manifest import git_revision, hardware_snapshot

        def version(package):
            try:
                return importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                return None

        hardware = hardware_snapshot()
        revision = git_revision()
        metadata = {
            "python_version": platform.python_version(),
            "numpy_version": importlib.metadata.version("numpy"),
            "pandas_version": importlib.metadata.version("pandas"),
            "scikit_learn_version": importlib.metadata.version("scikit-learn"),
            "sksurrogate_version": importlib.metadata.version("SKSurrogate"),
            "scipy_version": version("scipy"),
            "xgboost_version": version("xgboost"),
            "lightgbm_version": version("lightgbm"),
            "git_revision": revision.get("revision"),
            "git_dirty": revision.get("dirty"),
            "hardware": hardware,
        }
        self.UpdateMetadata({key: value for key, value in metadata.items() if value is not None})

    def UpdateMetadata(self, metadata):
        """Create or replace JSON-serializable task metadata values."""
        import json

        for key, value in metadata.items():
            record = TaskMetadata.select().where(
                (TaskMetadata.task_id == self.task_id) & (TaskMetadata.key == key)
            )
            serialized = json.dumps(value, sort_keys=True, default=str)
            if len(record) == 0:
                TaskMetadata.create(task_id=self.task_id, key=key, value=serialized)
            else:
                record[0].value = serialized
                record[0].date_modified = datetime.now()
                record[0].save()

    def GetMetadata(self):
        """Return task metadata decoded into a dictionary."""
        import json

        return {
            record.key: json.loads(record.value or "null")
            for record in TaskMetadata.select().where(TaskMetadata.task_id == self.task_id)
        }

    def SetCV(self, cv):
        """
        Persist the task's cross-validation splitter and activate it on this tracker.

        A task with a declared temporal spec may only use an order-respecting
        splitter (:data:`TEMPORAL_CV_SPLITTERS`): shuffled folds train on future
        observations and score on past ones, which leaks information.

        :param cv: an integer fold count, ``None`` (library default), or a
            scikit-learn splitter from ``sklearn.model_selection``; also accepts
            a spec dictionary as produced by :func:`cv_to_spec`.
        :return: the JSON-serializable spec that was stored.
        """
        if isinstance(cv, dict):
            splitter = build_cv(cv)
        else:
            splitter = cv
        spec = cv_to_spec(splitter)
        temporal_spec = self.GetTemporalSpec()
        if temporal_spec is not None and not cv_is_temporal_safe(spec):
            raise ValueError(
                "task %r declares temporal data (time_column=%r, horizon=%d); "
                "splitter %r ignores observation order. Use one of %s instead."
                % (
                    self.task,
                    temporal_spec.get("time_column"),
                    int(temporal_spec.get("horizon", 1)),
                    spec.get("type"),
                    ", ".join(TEMPORAL_CV_SPLITTERS),
                )
            )
        self.cv = splitter
        self.UpdateMetadata({CV_METADATA_KEY: spec})
        return spec

    def GetCVSpec(self):
        """Return the stored cross-validation spec, or ``None`` if never set."""
        return self.GetMetadata().get(CV_METADATA_KEY)

    def GetTemporalSpec(self):
        """Return the stored temporal spec as a dict, or ``None`` when absent."""
        spec = self.GetMetadata().get(TEMPORAL_METADATA_KEY)
        return spec if isinstance(spec, dict) else None

    def SetTemporalSpec(self, spec, partitions=None):
        """Declare (or replace) the task's temporal structure.

        The spec is validated against every currently registered partition
        unless ``partitions`` names a subset. A failing partition raises
        :class:`SKSurrogate.temporal.TemporalValidationError` carrying that
        partition's report, so nothing is stored on failure.

        :param spec: a :class:`~SKSurrogate.temporal.TemporalSpec` or mapping.
        :param partitions: optional iterable of partition names to validate;
            defaults to every partition table present in the tracking database.
        :return: ``(spec_dict, reports)`` where ``reports`` maps partition name
            to the validation report.
        """
        temporal_spec = TemporalSpec.from_dict(spec)
        metadata = self.GetMetadata()
        target = metadata.get("target_name") or self.target
        if target is not None and target in temporal_spec.temporal_columns:
            raise ValueError(
                "column %r is both the target and a temporal column: time_column must "
                "name *when* each observation happened (and series_id *which series*), "
                "while %r is the value being predicted. Pass the timestamp column as "
                "time_column — e.g. time_column='date' — and leave the target out of "
                "the temporal declaration."
                % (target, target)
            )
        known = metadata.get("dataset_columns") or []
        missing = [
            column
            for column in temporal_spec.temporal_columns
            if known and column not in known
        ]
        if missing:
            raise ValueError(
                "temporal column(s) not present in the registered dataset: %s"
                % ", ".join(missing)
            )
        selected = list(partitions) if partitions is not None else self.available_partitions()
        if not selected:
            raise ValueError(
                "no registered partition to validate; register data before declaring a temporal spec"
            )
        reports = {}
        for partition in selected:
            frame = self.get_dataframe(partition=partition)
            try:
                reports[partition] = validate_temporal_frame(frame, temporal_spec)
            except TemporalValidationError as exc:
                exc.report["partition"] = partition
                raise
        self.UpdateMetadata(
            {
                TEMPORAL_METADATA_KEY: temporal_spec.to_dict(),
                TEMPORAL_REPORT_METADATA_KEY: reports,
            }
        )
        return temporal_spec.to_dict(), reports

    def ClearTemporalSpec(self):
        """Remove the task's temporal declaration and its validation reports."""
        TaskMetadata.delete().where(
            (TaskMetadata.task_id == self.task_id)
            & (TaskMetadata.key.in_([TEMPORAL_METADATA_KEY, TEMPORAL_REPORT_METADATA_KEY]))
        ).execute()
        return None

    def available_partitions(self):
        """Partition names present in the tracking database, ``train``/``default`` first.

        Only tables that actually hold registered rows qualify. The peewee
        ``data`` model always exists as an empty one-column stub, so it is
        reported as ``"default"`` only after an unpartitioned ``RegisterData``
        call has written real columns and rows into it.
        """
        cursor = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'data%'"
        )
        names = [row[0] for row in cursor.fetchall()]
        partitions = []
        for name in names:
            columns = [
                row[1]
                for row in self.conn.execute('PRAGMA table_info("%s")' % name).fetchall()
            ]
            if len(columns) <= 1:
                continue
            rows = self.conn.execute('SELECT COUNT(*) FROM "%s"' % name).fetchone()[0]
            if not rows:
                continue
            if name == "data":
                partitions.append("default")
            elif name.startswith("data_"):
                partitions.append(name[len("data_"):])
        order = {"train": 0, "default": 1, "validation": 2, "test": 3}
        return sorted(partitions, key=lambda item: (order.get(item, 9), item))

    def UpdateTask(self, data):
        """
        Updates the current task info.

        :param data: a dictionary that may include some the followings as its keys:

                + 'name': the corresponding value will replace the current task name

                + 'description': the corresponding value will replace the current description

                + 'ignore': the corresponding value will replace the current ignored columns
        :return: None
        """
        task = Task.select().where(Task.task_id == self.task_id).get()
        if "name" in data:
            task.name = data["name"]
        if "description" in data:
            task.description = data["description"]
        if "ignore" in data:
            task.ignore = ",".join(data["ignore"])
        task.last_mod_date = datetime.now()
        task.save()

    def UpdateModel(self, mdl, name):
        """
        Updates an already logged model which has `mltrack_id` set.

        :param mdl: a scikit-learn compatible estimator/pipeline
        :param name: an arbitrary string to name the model
        :return:  None
        """
        from pickle import dumps

        if "mltrack_id" not in mdl.__dict__:
            return
        else:
            mltrack_id = mdl.mltrack_id
        model = MLModel.select().where(MLModel.model_id == mltrack_id).get()
        model.name = name
        model.model_str = str(mdl)
        model.parameters = dumps(mdl.get_params())
        model.date_modified = datetime.now()
        model.save()
        if mltrack_id not in self.Updated:
            self.Updated.append(mltrack_id)

    def LogModel(self, mdl, name=None):
        """
        Log a machine learning model

        :param mdl: a scikit-learn compatible estimator/pipeline
        :param name: an arbitrary string to name the model
        :return: modified instance of `mdl` which carries a new attribute `mltrack_id` as its id.
        """
        from pickle import dumps

        if name is not None:
            setattr(mdl, 'mltrack_name', name)
        else:
            setattr(mdl, 'mltrack_name', name if name is not None else str(mdl).split("(")[0])
        if "mltrack_id" not in mdl.__dict__:
            model = MLModel.create(
                task_id=self.task_id,
                name=mdl.mltrack_name,
                model_str=str(mdl),
                model_type=str(type(mdl)).split("'")[1],
                parameters=dumps(mdl.get_params()),
            )
            mdl.mltrack_id = model.model_id
        else:
            res = MLModel.select().where(MLModel.model_id == mdl.mltrack_id)[0]
            res.name = mdl.mltrack_name
            res.model_str = str(mdl)
            res.parameters = dumps(mdl.get_params())
            res.date_modified = datetime.now()
            res.save()
            # TBM
            Tskres = Task.select().where(Task.task_id == self.task_id)[0]
            Tskres.last_mod_date = datetime.now()
            Tskres.save()
        return mdl

    @staticmethod
    def _build_dataset_schema(source_df):
        """Construct a deterministic, JSON-serializable schema for a DataFrame."""
        schema = {}
        for column in source_df.columns:
            series = source_df[column]
            unique_values = list(series.dropna().unique())
            normalized = []
            for value in unique_values:
                if value is None:
                    continue
                normalized.append(str(value))
            schema[str(column)] = {
                "dtype": str(series.dtype),
                "null_count": int(series.isna().sum()),
                "nullable": bool(series.isna().any()),
                "row_count": int(len(series)),
                "unique_count": int(series.nunique(dropna=True)),
                "categorical_values": sorted(set(normalized)),
            }
        return schema

    @staticmethod
    def _compute_dataset_fingerprint(source_df):
        """Hash both schema and contents so a changed column or value changes identity."""
        schema = mltrack._build_dataset_schema(source_df)
        payload = {
            "schema": schema,
            "data": json.loads(source_df.to_json(orient="split", date_format="iso")),
        }
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _require_registered_dataset(self):
        """Fetch the last registered schema or fail with a clear message."""
        metadata = self.GetMetadata()
        if "dataset_schema" not in metadata or "dataset_columns" not in metadata:
            raise ValueError(
                "No registered dataset schema was found. Call register_data(...) before validating data."
            )
        return metadata

    @staticmethod
    def _format_schema_difference(expected_columns, actual_columns):
        """Return a readable description for missing/extra/reordered columns."""
        missing = [column for column in expected_columns if column not in actual_columns]
        extra = [column for column in actual_columns if column not in expected_columns]
        if missing or extra:
            detail = []
            if missing:
                detail.append("missing columns: %s" % ", ".join(missing))
            if extra:
                detail.append("unexpected columns: %s" % ", ".join(extra))
            if list(expected_columns) != list(actual_columns):
                detail.append(
                    "expected order: [%s], received: [%s]" % (
                        ", ".join(expected_columns),
                        ", ".join(actual_columns),
                    )
                )
            return "; ".join(detail)
        return "columns are in a different order"

    def _validate_schema_compatibility(
        self,
        source_df,
        expected_schema,
        target_name=None,
        unknown_categories="raise",
        missing_columns="raise",
    ):
        """Check dtype/null/category compatibility against a stored schema."""
        for column, expected in expected_schema.items():
            if column not in source_df.columns:
                if missing_columns == "ignore":
                    continue
                raise ValueError("Dataset schema mismatch: missing column '%s'." % column)
            actual = source_df[column]
            if not dtypes_agree(str(actual.dtype), expected["dtype"]):
                raise ValueError(
                    "Column '%s' has dtype '%s' but expected '%s'." % (
                        column,
                        actual.dtype,
                        expected["dtype"],
                    )
                )
            if not expected.get("nullable", True) and actual.isna().any():
                raise ValueError("Column '%s' contains null values but the schema marks it as non-nullable." % column)
            allowed_categories = expected.get("categorical_values")
            # Continuous float columns are not categorical: unseen values are expected.
            if allowed_categories and getattr(actual.dtype, "kind", "") != "f":
                actual_values = set(str(value) for value in actual.dropna().unique())
                unknown = sorted(actual_values - set(allowed_categories))
                if unknown and unknown_categories == "raise":
                    raise ValueError(
                        "Column '%s' includes values not seen during training: %s" % (
                            column,
                            ", ".join(unknown[:5]),
                        )
                    )
        if target_name is not None and target_name not in source_df.columns:
            if missing_columns == "ignore":
                return
            raise ValueError("Target column '%s' is missing from the dataset." % target_name)

    def validate_data(
        self,
        source_df: Any,
        target=None,
        missing_columns="raise",
        unknown_categories="raise",
    ):
        """Validate a training dataset against the registered schema for this task."""
        metadata = self._require_registered_dataset()
        expected_columns = list(metadata.get("dataset_columns", []))
        expected_target = target if target is not None else self.target or metadata.get("target_name")
        if expected_target is None:
            raise ValueError("A target column must be provided to validate a training dataset.")
        if expected_target not in source_df.columns:
            if missing_columns == "ignore":
                return True
            raise ValueError("Target column '%s' is missing from the dataset." % expected_target)
        actual_columns = list(source_df.columns)
        if actual_columns != expected_columns:
            if missing_columns == "ignore":
                ordered_present = [column for column in expected_columns if column in actual_columns]
                extra = [column for column in actual_columns if column not in expected_columns]
                if extra or ordered_present != actual_columns:
                    raise ValueError(
                        "Dataset schema mismatch: %s" % self._format_schema_difference(expected_columns, actual_columns)
                    )
            elif missing_columns == "allow":
                if set(actual_columns) != set(expected_columns):
                    raise ValueError(
                        "Dataset schema mismatch: %s" % self._format_schema_difference(expected_columns, actual_columns)
                    )
            else:
                raise ValueError(
                    "Dataset schema mismatch: %s" % self._format_schema_difference(expected_columns, actual_columns)
                )
        self._validate_schema_compatibility(
            source_df,
            metadata["dataset_schema"],
            target_name=expected_target,
            unknown_categories=unknown_categories,
            missing_columns=missing_columns,
        )
        return True

    def validate_prediction_data(
        self,
        source_df: Any,
        missing_columns="raise",
        unknown_categories="raise",
    ):
        """Validate input features for prediction against the registered feature schema."""
        metadata = self._require_registered_dataset()
        target_name = metadata.get("target_name", self.target)
        expected_columns = [
            column for column in metadata.get("dataset_columns", []) if column != target_name
        ]
        actual_columns = list(source_df.columns)
        if actual_columns != expected_columns:
            if missing_columns == "ignore":
                ordered_present = [column for column in expected_columns if column in actual_columns]
                extra = [column for column in actual_columns if column not in expected_columns]
                if extra or ordered_present != actual_columns:
                    raise ValueError(
                        "Prediction schema mismatch: %s" % self._format_schema_difference(expected_columns, actual_columns)
                    )
            elif missing_columns == "allow":
                if set(actual_columns) != set(expected_columns):
                    raise ValueError(
                        "Prediction schema mismatch: %s" % self._format_schema_difference(expected_columns, actual_columns)
                    )
            else:
                raise ValueError(
                    "Prediction schema mismatch: %s" % self._format_schema_difference(expected_columns, actual_columns)
                )
        feature_schema = {
            column: metadata["dataset_schema"][column]
            for column in expected_columns
            if column in metadata["dataset_schema"]
        }
        self._validate_schema_compatibility(
            source_df,
            feature_schema,
            unknown_categories=unknown_categories,
            missing_columns=missing_columns,
        )
        return True

    def RegisterData(
        self,
        source_df: Any,
        target,
        source_uri=None,
        partition=None,
        ingestion_timestamp=None,
        preprocess_kwargs=None,
        temporal=None,
    ):
        """
        Registers a pandas DataFrame into the SQLite database.
        Upon a call, it also sets `self.X` and `self.y` which are numpy arrays.

        :param source_df: the pandas DataFrame to be stored
        :param target: the name of the target column to be predicted
        :param source_uri: optional dataset source identifier or URI
        :param partition: optional partition label such as train/validation/test
        :param ingestion_timestamp: optional timestamp for the dataset ingestion event
        :param preprocess_kwargs: optional keyword arguments forwarded to
            ``DataPreprocess`` (e.g. ``bin_threshold``, ``cat_threshold``,
            ``force_impute``) when encoding is enabled; defaults are unchanged
        :param temporal: optional :class:`SKSurrogate.temporal.TemporalSpec` (or
            mapping) declaring the frame's time column, optional series id,
            horizon and expected frequency. The frame is validated *before* it is
            written and the spec is persisted for later evaluation. The temporal
            columns are excluded from ``self.X`` — time reaches a model through
            generated features, not as a scaled epoch number.
        :return: None
        :raises TemporalValidationError: when the frame violates ``temporal``
            (unordered rows, duplicate timestamps, gaps, unparseable times).
        """
        # TBM
        res = Task.select().where(Task.task_id == self.task_id)[0]
        res.target = target
        res.last_mod_date = datetime.now()
        res.save()
        self.target = target
        self._split_cache.clear()

        temporal_spec = None
        temporal_report = None
        if temporal is not None:
            temporal_spec = TemporalSpec.from_dict(temporal)
            if target in temporal_spec.temporal_columns:
                raise ValueError(
                    "column %r is both the target and a temporal column: time_column "
                    "must name *when* each observation happened (and series_id *which "
                    "series*), while %r is the value being predicted. Pass the timestamp "
                    "column as time_column — e.g. time_column='date' — and leave the "
                    "target out of the temporal declaration."
                    % (target, target)
                )
            temporal_report = validate_temporal_frame(source_df, temporal_spec)
        if self.encode:
            warnings.warn(
                "mltrack encode=True fits preprocessing on the complete "
                "registered frame. For cross-validation, use "
                "FoldLocalDataPreprocessor inside the estimator pipeline.",
                UserWarning,
                stacklevel=2,
            )
            from .DataProcess import DataPreprocess

            encoder = DataPreprocess(source_df, **(preprocess_kwargs or {}))
            encoder.encode()
            source_df = encoder.transformed_df
        clmns = list(source_df.columns)
        if target not in clmns:
            raise BaseException("`%s` is not a part of data source." % target)
        dataset_schema = self._build_dataset_schema(source_df)
        dataset_fingerprint = self._compute_dataset_fingerprint(source_df)
        timestamp = ingestion_timestamp or datetime.now().isoformat(timespec="seconds")
        metadata = self.GetMetadata()
        partition_history = metadata.get("dataset_partition_history", {})
        partition_key = partition or "unknown"
        partition_history[partition_key] = {
            "source_uri": source_uri,
            "ingestion_timestamp": timestamp,
            "fingerprint": dataset_fingerprint,
            "rows": int(len(source_df)),
            "columns": list(source_df.columns),
            "target": target,
            "feature_count": int(len([column for column in source_df.columns if column != target])),
        }
        if temporal_report is not None:
            partition_history[partition_key]["temporal"] = temporal_report
        metadata_update = {
            "dataset_schema": dataset_schema,
            "dataset_fingerprint": dataset_fingerprint,
            "dataset_rows": int(len(source_df)),
            "dataset_columns": list(source_df.columns),
            "dataset_feature_count": int(len([column for column in source_df.columns if column != target])),
            "dataset_source_uri": source_uri,
            "dataset_partition": partition_key,
            "dataset_ingestion_timestamp": timestamp,
            "dataset_partition_history": partition_history,
            "target_name": target,
        }
        if temporal_spec is not None:
            reports = metadata.get(TEMPORAL_REPORT_METADATA_KEY) or {}
            reports = dict(reports) if isinstance(reports, dict) else {}
            reports[partition_key] = temporal_report
            metadata_update[TEMPORAL_METADATA_KEY] = temporal_spec.to_dict()
            metadata_update[TEMPORAL_REPORT_METADATA_KEY] = reports
        self.UpdateMetadata(metadata_update)
        table_name = "data"
        partition_key = partition or "default"
        if partition_key and partition_key != "default":
            table_name = "data_%s" % str(partition_key).lower()
        source_df.to_sql(table_name, self.conn, if_exists="replace", index=False)
        if partition_key == "default":
            source_df.to_sql("data", self.conn, if_exists="replace", index=False)
        clmns.remove(target)
        if temporal_spec is None:
            stored_spec = self.GetTemporalSpec()
            temporal_spec = TemporalSpec.from_dict(stored_spec) if stored_spec else None
        if temporal_spec is not None:
            # Opt-in by construction: a declared spec means the time/index
            # columns describe *when*, not *what*, so they never enter X.
            for column in temporal_spec.temporal_columns:
                if column in clmns:
                    clmns.remove(column)
        self.X = source_df[clmns].values
        self.y = source_df[target].values

    def SetTarget(self, new_target):
        """Re-point the registered dataset's prediction target column.

        Updates the ``Task.target`` row (the source of ``self.target``, which
        ``get_data``/``get_dataframe``/``split_train`` read directly) and the
        ``target_name`` metadata, plus the derived ``dataset_feature_count`` so
        it matches the new exclusion. The stored frames, schema and fingerprint
        are untouched: a target change is metadata-only and reversible.

        :param new_target: the name of an existing column to predict.
        :return: the new target name.
        """
        metadata = self.GetMetadata()
        # API-registered partitions live in `data_<partition>` tables (e.g.
        # ``data_train``); the default ``data`` table only exists for
        # unpartitioned (``RegisterData`` with no partition) registrations.
        partition = metadata.get("dataset_partition") or "default"
        partition = None if partition == "default" else partition
        frame = self.get_dataframe(partition=partition)
        if new_target not in frame.columns:
            raise ValueError("Target column '%s' is not part of the registered dataset." % new_target)
        res = Task.select().where(Task.task_id == self.task_id)[0]
        res.target = new_target
        res.last_mod_date = datetime.now()
        res.save()
        self.target = new_target
        self._split_cache.clear()
        columns = list(frame.columns)
        self.UpdateMetadata(
            {
                "target_name": new_target,
                "dataset_feature_count": int(
                    len([column for column in columns if column != new_target])
                ),
            }
        )
        return new_target

    def dataset_splits(self):
        """Return the stored dataset-partition metadata keyed by split name."""
        metadata = self.GetMetadata()
        history = metadata.get("dataset_partition_history", {})
        return history if isinstance(history, dict) else {}

    def get_data(self, partition=None):
        """
        Retrieves data in numpy format.

        :param partition: optional split label, such as 'train', 'validation', or 'test'.
        :return: numpy arrays X, y
        """
        from pandas import read_sql

        table_name = "data"
        if partition is not None:
            table_name = "data_%s" % str(partition).lower()
            if not self._partition_table_exists(table_name):
                raise ValueError("No registered data is available for partition '%s'." % partition)

        df = read_sql("SELECT * FROM %s" % table_name, self.conn)
        clmns = list(df.columns)
        if self.target not in clmns:
            raise ValueError("Target column '%s' is missing from the %s partition." % (self.target, table_name))
        clmns.remove(self.target)
        stored_spec = self.GetTemporalSpec()
        if stored_spec is not None:
            for column in temporal_columns(stored_spec):
                if column in clmns:
                    clmns.remove(column)
        self.X = df[clmns].values
        self.y = df[self.target].values
        return self.X, self.y

    def _partition_table_exists(self, table_name):
        """Check whether a partition-specific data table exists in the tracker database."""
        cursor = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        )
        return cursor.fetchone() is not None

    def get_dataframe(self, partition=None):
        """
        Retrieves data in pandas DataFrame format.

        :param partition: optional split label, such as 'train', 'validation', or 'test'.
        :return: pandas DataFrame containing all data
        """
        from pandas import read_sql

        table_name = "data"
        if partition is not None:
            table_name = "data_%s" % str(partition).lower()
            if not self._partition_table_exists(table_name):
                raise ValueError("No registered data is available for partition '%s'." % partition)

        df = read_sql("SELECT * FROM %s" % table_name, self.conn)
        return df

    def backtest(
        self,
        estimator,
        *,
        horizon=None,
        n_splits=3,
        step=None,
        min_train=None,
        expanding=True,
        refit="every_fold",
        scoring=None,
        scoring_label=None,
        strategy="direct",
        train_partition="train",
        exclude_columns=None,
        feature_kwargs=None,
        seasonality=1,
        baselines=BASELINE_METHODS,
        alpha=0.1,
        interval_method="absolute",
        min_residuals=10,
        cost_limit=64,
        max_records=5000,
        store=True,
    ):
        """Evaluate an estimator with a rolling-origin (walk-forward) backtest.

        Origins move forward through the registered partition; each fold trains
        on everything before the origin and predicts the next ``horizon``
        observations. Features come from
        :class:`SKSurrogate.temporal.ForecastFeatureBuilder`, so every training
        row only ever reads observations up to ``origin - horizon``.

        The refit policy is recorded and enforced by counting fits:

        * ``"every_fold"`` — refit at every origin;
        * ``"first"`` — fit once on the first training window, reuse after;
        * ``"every:k"`` — refit when ``fold_index % k == 0``.

        :param estimator: any scikit-learn compatible estimator; it is cloned per
            fit, so a fitted instance is not mutated.
        :param horizon: forecast horizon in steps (default: the task's declared
            horizon; also the length of each test window).
        :param n_splits: number of origins to evaluate.
        :param step: distance between origins (default: ``horizon``).
        :param min_train: fixed training-window length when ``expanding=False``.
        :param refit: refit policy, see above.
        :param scoring: scikit-learn scorer callable; defaults to the estimator's
            ``score`` method.
        :param strategy: only ``"direct"`` is supported today; recursive
            multi-step evaluation needs the serving state (phase P6).
        :param feature_kwargs: forwarded to ``make_supervised`` (e.g. ``lags``,
            ``rolling``, ``calendar``); defaults to ``lags=[horizon]``.
        :param seasonality: season length in steps, used both for the MASE
            denominator and by the ``seasonal_naive`` baseline.
        :param baselines: baseline methods scored on the same origins
            (``naive``, ``seasonal_naive``, ``drift``, ``mean``); a model that
            cannot beat them has not earned the word "forecast".
        :param alpha: miscoverage level for the prediction intervals calibrated
            from the backtest residuals (``0.1`` targets 90 % coverage).
        :param interval_method: ``"absolute"`` (symmetric conformal interval) or
            ``"asymmetric"`` (empirical alpha/2 and 1-alpha/2 residual quantiles,
            for skewed errors).
        :param min_residuals: refuse to calibrate from fewer held-out residuals
            than this; the result then reports ``intervals.available = False``
            with the reason instead of a quantile built from three points.
        :param cost_limit: hard ceiling on the number of fits, so a large grid of
            origins fails with a clear message instead of running for hours.
        :param max_records: how many per-origin records to persist.
        :return: a JSON-safe result dict (also stored in task metadata under
            ``backtest:<config hash>`` unless ``store=False``).
        """
        import numpy as np
        from sklearn.base import clone
        from sklearn.metrics import mean_absolute_error, mean_squared_error

        from .forecast_metrics import (
            baseline_prediction,
            forecast_ranking,
            mase_denominator,
            smape,
        )

        spec_dict = self.GetTemporalSpec()
        if spec_dict is None:
            raise ValueError(
                "task %r has no temporal spec; declare one with SetTemporalSpec "
                "before backtesting" % self.task
            )
        spec = TemporalSpec.from_dict(spec_dict)
        horizon = int(spec.horizon if horizon is None else horizon)
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        step = int(horizon if step is None else step)
        if strategy not in ("direct", "recursive"):
            raise ValueError("strategy must be 'direct' or 'recursive'")
        seasonality = int(seasonality)
        if seasonality < 1:
            raise ValueError("seasonality must be >= 1")
        alpha = float(alpha)
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1")
        baseline_methods = tuple(baselines or ())
        unknown_baselines = [
            method for method in baseline_methods if method not in BASELINE_METHODS
        ]
        if unknown_baselines:
            raise ValueError(
                "unknown baseline method(s) %s; expected one of %s"
                % (", ".join(unknown_baselines), ", ".join(BASELINE_METHODS))
            )

        # The control plane lists the temporal columns in `ignored_columns` so they
        # never become model features. They must still reach the feature builder
        # here, which reads the time index; only genuinely ignored features drop.
        excluded = [
            column
            for column in (exclude_columns or [])
            if column not in spec.temporal_columns
        ]
        frame = self.get_dataframe(train_partition)
        if excluded:
            present = [column for column in excluded if column in frame.columns]
            if present:
                frame = frame.drop(columns=present)
        metadata = self.GetMetadata()
        target = self.target or metadata.get("target_name") or frame.columns[-1]
        if target not in frame.columns:
            raise ValueError(
                "target column %r is not present in partition %r"
                % (target, train_partition)
            )

        design_spec = TemporalSpec(**{**spec.to_dict(), "horizon": horizon})
        builder_kwargs = dict(feature_kwargs or {})
        builder_kwargs.setdefault("lags", [horizon])
        # One builder instance serves both strategies: the direct design labels
        # ``y_{t+horizon}``, the recursive design labels ``y_{t+1}`` while the
        # declared horizon still constrains every feature shift. Keeping the
        # fitted builder also lets the recursive walk reuse the exact transform
        # serving uses (``serving_twin`` + ``recursive_steps``).
        builder = ForecastFeatureBuilder(spec=design_spec, target=target, **builder_kwargs)
        builder.fit(frame)
        design = builder.build(
            frame, target_horizon=1 if strategy == "recursive" else None
        )
        design.strategy = strategy
        if not len(design.X):
            raise ValueError(
                "the feature configuration leaves no usable rows in partition %r"
                % train_partition
            )

        def _scalar(value):
            if value is None:
                return None
            if isinstance(value, (int, float, bool)):
                return value
            return str(value)

        if strategy == "direct":
            if spec.series_id is None:
                group_positions = {None: list(range(len(design.X)))}
            else:
                group_positions = {}
                for position, label in enumerate(design.meta["series"].tolist()):
                    group_positions.setdefault(label, []).append(position)

            per_group_folds = {}
            skipped = {}
            for label, positions in group_positions.items():
                try:
                    folds_for_group = rolling_origin_indices(
                        len(positions),
                        n_splits=n_splits,
                        horizon=horizon,
                        step=step,
                        min_train=min_train,
                        expanding=expanding,
                    )
                except ValueError as exc:
                    skipped[str(_scalar(label))] = str(exc)
                    continue
                per_group_folds[label] = (positions, folds_for_group)
            if not per_group_folds:
                raise ValueError(
                    "no series has enough history for n_splits=%d, horizon=%d: %s"
                    % (n_splits, horizon, skipped)
                )

            folds = []
            for fold in range(n_splits):
                train_positions, test_positions = [], []
                for positions, folds_for_group in per_group_folds.values():
                    train_part, test_part = folds_for_group[fold]
                    train_positions.extend(positions[index] for index in train_part)
                    test_positions.extend(positions[index] for index in test_part)
                folds.append(
                    (
                        np.asarray(sorted(train_positions), dtype="int64"),
                        np.asarray(test_positions, dtype="int64"),
                    )
                )
        else:
            # Recursive folds walk the *observation* axis: each fold trains on
            # origins whose one-step label is observed at or before the cutoff,
            # then replays the horizon by feeding predictions back. The fold's
            # test window is the ``horizon`` observations after the cutoff.
            if spec.series_id is None:
                ordered_groups = {
                    None: frame.sort_values(spec.time_column, kind="stable")
                }
            else:
                ordered_groups = {
                    key: group.sort_values(spec.time_column, kind="stable")
                    for key, group in frame.groupby(spec.series_id, sort=False)
                }
            origin_index = {}
            for position, row in enumerate(design.meta.to_dict("records")):
                origin_index.setdefault(str(_scalar(row["series"])), {})[
                    str(row["origin_time"])
                ] = position
            usable_groups = {}
            skipped = {}
            for key, ordered in ordered_groups.items():
                try:
                    folds_for_group = rolling_origin_indices(
                        len(ordered),
                        n_splits=n_splits,
                        horizon=horizon,
                        step=step,
                        min_train=min_train,
                        expanding=expanding,
                    )
                except ValueError as exc:
                    skipped[str(_scalar(key))] = str(exc)
                    continue
                usable_groups[key] = (ordered, folds_for_group)
            if not usable_groups:
                raise ValueError(
                    "no series has enough history for n_splits=%d, horizon=%d: %s"
                    % (n_splits, horizon, skipped)
                )
            folds = []
            for fold in range(n_splits):
                train_rows = []
                group_plan = []
                for key, (ordered, folds_for_group) in usable_groups.items():
                    train_obs, test_obs = folds_for_group[fold]
                    cutoff = int(test_obs[0]) - 1
                    times = list(ordered[spec.time_column])
                    index_map = origin_index.get(str(_scalar(key)), {})
                    # Origin ``p`` carries the label ``y[p + 1]``; stop at
                    # ``cutoff - 1`` so no test-window observation is trained on.
                    for position in train_obs:
                        position = int(position)
                        if position >= cutoff:
                            continue
                        row = index_map.get(str(times[position]))
                        if row is not None:
                            train_rows.append(row)
                    group_plan.append((key, ordered, cutoff))
                folds.append((np.asarray(sorted(train_rows), dtype="int64"), group_plan))

        if refit == "every_fold":
            refit_every = 1
        elif refit == "first":
            refit_every = None
        elif isinstance(refit, str) and refit.startswith("every:"):
            try:
                refit_every = int(refit.split(":", 1)[1])
            except (IndexError, ValueError):
                raise ValueError("refit must be 'every_fold', 'first' or 'every:k'")
            if refit_every < 1:
                raise ValueError("refit 'every:k' requires k >= 1")
        else:
            raise ValueError("refit must be 'every_fold', 'first' or 'every:k'")
        fits_needed = len(folds) if refit_every is not None else 1
        if fits_needed > int(cost_limit):
            raise ValueError(
                "the backtest would fit %d model(s), above cost_limit=%d; reduce "
                "n_splits, use refit='first'/'every:k', or raise the limit"
                % (fits_needed, int(cost_limit))
            )

        X, y = design.X, design.y
        label = scoring_label or ("estimator.score" if scoring is None else "scoring")
        fitted = None
        fit_count = 0
        fold_records = []
        origin_records = []
        for fold_index, fold in enumerate(folds):
            train_idx = fold[0]
            if fitted is None or (refit_every is not None and fold_index % refit_every == 0):
                fitted = clone(estimator)
                fit_start = time.perf_counter()
                fitted.fit(X.iloc[train_idx], y.iloc[train_idx])
                fit_seconds = time.perf_counter() - fit_start
                fit_count += 1
                refitted = True
            else:
                fit_seconds = 0.0
                refitted = False
            predict_start = time.perf_counter()
            if strategy == "direct":
                test_idx = fold[1]
                predictions = np.asarray(fitted.predict(X.iloc[test_idx]), dtype=float).ravel()
                truth = y.iloc[test_idx].to_numpy(dtype=float)
                X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
                if scoring is None:
                    # R^2 on a single held-out row is undefined (and scikit-learn warns);
                    # a one-step test window is legitimate for horizon-1 backtests, so the
                    # score is recorded as None rather than as a warning-generating number.
                    fold_score = (
                        float(fitted.score(X_test, y_test)) if len(test_idx) >= 2 else None
                    )
                    label = scoring_label or "estimator.score"
                else:
                    fold_score = float(scoring(fitted, X_test, y_test))
                    label = scoring_label or "scoring"
                test_rows = int(len(test_idx))
            else:
                # Recursive evaluation: replay the horizon from each cutoff with
                # the same ``recursive_steps`` serving uses, so offline and
                # served forecasts agree by construction. One record per step.
                group_plan = fold[1]
                twin = builder.serving_twin()
                predictions_list: list[float] = []
                truth_list: list[float] = []
                for key, ordered, cutoff in group_plan:
                    times = list(ordered[spec.time_column])
                    future_times = times[cutoff + 1 : cutoff + 1 + horizon]
                    observed = ordered[target].to_numpy(dtype="float64")
                    actual_values = observed[cutoff + 1 : cutoff + 1 + horizon]
                    if len(future_times) != horizon or len(actual_values) != horizon:
                        continue
                    source_rows = ordered.iloc[cutoff + 1 : cutoff + 1 + horizon]
                    working = ordered.iloc[: cutoff + 1].reset_index(drop=True)
                    series_value = (
                        ordered[spec.series_id].iloc[cutoff]
                        if spec.series_id is not None
                        else None
                    )
                    working_columns = list(working.columns)

                    def build_row(_working, step, prediction, source=source_rows):
                        row = {column: np.nan for column in working_columns}
                        row[spec.time_column] = future_times[step]
                        if spec.series_id is not None:
                            row[spec.series_id] = series_value
                        row[target] = prediction
                        # Future exogenous values are known at evaluation time;
                        # copying the observed row keeps the comparison honest.
                        for column in working_columns:
                            if column in (spec.time_column, target, spec.series_id):
                                continue
                            row[column] = source.iloc[step][column]
                        return row

                    step_values = recursive_steps(
                        twin.transform,
                        fitted,
                        working,
                        target,
                        horizon,
                        future_times=future_times,
                        build_row=build_row,
                    )
                    origin_time = str(times[cutoff])
                    origin_records.extend(
                        {
                            "fold": fold_index,
                            "series": _scalar(series_value),
                            "origin_time": origin_time,
                            "target_time": str(future_times[step]),
                            "target_step": int(step) + 1,
                            "y_true": float(actual_values[step]),
                            "y_pred": float(step_values[step]),
                            "fit_time": float(fit_seconds),
                            "predict_time": float(time.perf_counter() - predict_start),
                        }
                        for step in range(len(step_values))
                    )
                    predictions_list.extend(float(value) for value in step_values)
                    truth_list.extend(float(value) for value in actual_values)
                predictions = np.asarray(predictions_list, dtype=float)
                truth = np.asarray(truth_list, dtype=float)
                test_rows = int(predictions.size)
                if scoring is None and truth.size >= 2:
                    residual = truth - predictions
                    total = float(np.sum((truth - truth.mean()) ** 2))
                    fold_score = (
                        1.0 - float(np.sum(residual**2)) / total if total > 0 else None
                    )
                    label = scoring_label or "estimator.score"
                else:
                    # A custom scorer needs a feature matrix; recursive folds do
                    # not have one (they rebuild features per step), so the fold
                    # score is recorded as unavailable rather than faked.
                    fold_score = None
            fold_records.append(
                {
                    "fold": fold_index,
                    "train_rows": int(len(train_idx)),
                    "test_rows": int(test_rows),
                    "refitted": bool(refitted),
                    "score": fold_score,
                    "mae": float(mean_absolute_error(truth, predictions)),
                    "rmse": float(np.sqrt(mean_squared_error(truth, predictions))),
                    "bias": float(np.mean(predictions - truth)),
                    "fit_time": float(fit_seconds),
                    "predict_time": float(time.perf_counter() - predict_start),
                }
            )
            if strategy == "direct":
                for position, prediction, actual in zip(test_idx, predictions, truth):
                    row = design.meta.iloc[position]
                    origin_time = row.get("origin_time")
                    target_time = row.get("target_time")
                    origin_records.append(
                        {
                            "fold": fold_index,
                            "series": _scalar(row.get("series")),
                            "origin_time": None if origin_time is None else str(origin_time),
                            "target_time": None if target_time is None else str(target_time),
                            "target_step": int(row.get("target_step", horizon)),
                            "y_true": float(actual),
                            "y_pred": float(prediction),
                            "fit_time": float(fit_seconds),
                            "predict_time": float(time.perf_counter() - predict_start),
                        }
                    )

        # MASE needs the in-sample scale of each origin's own training history, and
        # the naive baselines need that history too. Both come from the partition,
        # not from the design matrix (which only carries features).
        history = {}
        if spec.series_id is None:
            ordered = frame.sort_values(spec.time_column)
            history["None"] = (
                {str(value): position for position, value in enumerate(ordered[spec.time_column])},
                ordered[target].to_numpy(dtype="float64"),
            )
        else:
            for key, group in frame.groupby(spec.series_id, sort=False):
                ordered = group.sort_values(spec.time_column)
                history[str(_scalar(key))] = (
                    {
                        str(value): position
                        for position, value in enumerate(ordered[spec.time_column])
                    },
                    ordered[target].to_numpy(dtype="float64"),
                )

        for record in origin_records:
            times, values = history[str(record["series"])]
            position = times.get(record["origin_time"])
            if position is None:
                record["mase_scale"] = None
                record["baselines"] = {}
                continue
            insample = values[: position + 1]
            try:
                scale = mase_denominator(insample, seasonality)
            except ValueError:
                scale = float("nan")
            record["mase_scale"] = float(scale) if np.isfinite(scale) else None
            predictions = {}
            for method in baseline_methods:
                try:
                    prediction = baseline_prediction(
                        insample, method, horizon, seasonality
                    )
                except ValueError:
                    prediction = None
                # A gap in the history makes the naive family undefined at that
                # origin (its "last observation" is a missing value). Record it as
                # unavailable instead of carrying a NaN into the pooled metrics.
                if prediction is not None and not np.isfinite(prediction):
                    prediction = None
                predictions[method] = prediction
            record["baselines"] = predictions

        def _metrics(records, predicted_values=None):
            if not records:
                return {
                    "rows": 0,
                    "mae": None,
                    "rmse": None,
                    "bias": None,
                    "smape": None,
                    "mase": None,
                }
            actual = np.asarray([record["y_true"] for record in records], dtype=float)
            if predicted_values is None:
                predicted = np.asarray([record["y_pred"] for record in records], dtype=float)
            else:
                predicted = np.asarray(predicted_values, dtype=float)
            usable = np.isfinite(actual) & np.isfinite(predicted)
            if not usable.all():
                # Baselines (and, in principle, a model) can be undefined on rows
                # whose history is incomplete. Score what is defined and say how
                # much was dropped rather than raising or silently averaging NaN.
                dropped = int(actual.size - usable.sum())
                if not usable.any():
                    return {
                        "rows": 0,
                        "dropped_rows": dropped,
                        "mae": None,
                        "rmse": None,
                        "bias": None,
                        "smape": None,
                        "mase": None,
                    }
                actual = actual[usable]
                predicted = predicted[usable]
                records = [
                    record
                    for record, keep in zip(records, usable)
                    if keep
                ]
            block = {
                "rows": int(actual.size),
                "dropped_rows": int(len(usable) - actual.size) if not usable.all() else 0,
                "mae": float(mean_absolute_error(actual, predicted)),
                "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
                "bias": float(np.mean(predicted - actual)),
                "smape": float(smape(actual, predicted)),
                "mase": None,
            }
            scales = np.asarray(
                [
                    record["mase_scale"] if record.get("mase_scale") is not None else np.nan
                    for record in records
                ],
                dtype=float,
            )
            usable = np.isfinite(scales) & (scales > 0)
            if usable.any():
                block["mase"] = float(
                    np.mean(np.abs(actual[usable] - predicted[usable]) / scales[usable])
                )
            return block

        per_series = {}
        for record in origin_records:
            per_series.setdefault(str(record["series"]), []).append(record)
        per_horizon = {}
        for record in origin_records:
            per_horizon.setdefault(str(record["target_step"]), []).append(record)

        # Baselines are scored on exactly the same origins, so the comparison is
        # apples to apples: same folds, same horizon, same MASE scale.
        baseline_metrics = {}
        for method in baseline_methods:
            usable = [
                (record, record["baselines"].get(method))
                for record in origin_records
                if record["baselines"].get(method) is not None
            ]
            if not usable:
                baseline_metrics[method] = _metrics([])
                continue
            baseline_metrics[method] = _metrics(
                [record for record, _ in usable],
                [prediction for _, prediction in usable],
            )
            baseline_metrics[method]["scored_origins"] = len(usable)
            baseline_metrics[method]["skipped_origins"] = int(
                len(origin_records) - len(usable)
            )

        config = {
            "task_name": self.task,
            "train_partition": train_partition,
            "horizon": horizon,
            "n_splits": int(n_splits),
            "step": step,
            "min_train": min_train,
            "expanding": bool(expanding),
            "refit": refit,
            "strategy": strategy,
            "scoring": scoring_label,
            "seasonality": seasonality,
            "baselines": list(baseline_methods),
            "alpha": alpha,
            "interval_method": interval_method,
            "min_residuals": int(min_residuals),
            "feature_kwargs": {
                key: value for key, value in builder_kwargs.items()
            },
            "temporal_spec": design_spec.to_dict(),
        }
        import hashlib
        import json as _json

        digest = hashlib.sha1(
            _json.dumps(config, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:12]
        ranking = forecast_ranking(
            [
                {"label": "model", "metrics": _metrics(origin_records)},
                *[
                    {"label": "baseline:%s" % method, "metrics": metrics}
                    for method, metrics in baseline_metrics.items()
                    if metrics.get("rows")
                ],
            ],
            metric="mase",
            baseline="seasonal_naive" if seasonality > 1 else "naive",
        )
        from .forecast_intervals import (
            CONFORMAL_METHODS,
            calibrate_from_residuals,
            interval_diagnostics,
        )

        if interval_method not in CONFORMAL_METHODS:
            raise ValueError(
                "unknown interval method %r; expected one of %s"
                % (interval_method, ", ".join(CONFORMAL_METHODS))
            )
        try:
            calibration = calibrate_from_residuals(
                [record["y_true"] - record["y_pred"] for record in origin_records],
                alpha=alpha,
                method=interval_method,
                target_step=horizon,
                min_residuals=min_residuals,
            )
            lower, upper = calibration.bounds(
                [record["y_pred"] for record in origin_records]
            )
            diagnostics = interval_diagnostics(
                [record["y_true"] for record in origin_records],
                lower,
                upper,
                alpha=alpha,
                horizon=[record["target_step"] for record in origin_records],
            )
            intervals = {
                "available": True,
                "calibration": calibration.to_dict(),
                "diagnostics": diagnostics,
            }
        except (TypeError, ValueError) as exc:
            intervals = {"available": False, "reason": str(exc)}

        result = {
            "task_name": self.task,
            "config": config,
            "score_label": label,
            "fits": fit_count,
            "fold_scores": [record["score"] for record in fold_records],
            "mean_fold_score": (
                float(
                    np.mean(
                        [
                            record["score"]
                            for record in fold_records
                            if record["score"] is not None
                        ]
                    )
                )
                if any(record["score"] is not None for record in fold_records)
                else None
            ),
            "folds": fold_records,
            "pooled": _metrics(origin_records),
            "baselines": baseline_metrics,
            "per_series": {
                key: _metrics(records) for key, records in per_series.items()
            },
            "per_horizon": {
                key: _metrics(records) for key, records in per_horizon.items()
            },
            "skipped_series": skipped,
            "ranking": ranking,
            "intervals": intervals,
            "design": {
                "rows": int(len(design.X)),
                "dropped_rows": int(design.dropped_rows),
                "features": [spec.to_dict() for spec in design.feature_specs],
            },
            "origins": origin_records[: int(max_records)],
            "origins_truncated": max(len(origin_records) - int(max_records), 0),
            "artifact_key": "backtest:" + digest,
        }
        if store:
            self.UpdateMetadata({result["artifact_key"]: result})
        return result

    def nested_cv_evaluation(
        self,
        estimator,
        inner_cv=2,
        outer_cv=2,
        train_partition="train",
        validation_partition="validation",
        scoring=None,
        groups=None,
        repeats=1,
        confidence_level=0.95,
        exclude_columns=None,
        design=None,
    ):
        """Evaluate a model with nested CV while reserving the validation partition for the final score.

        ``scoring`` should be a scikit-learn scorer callable taking
        ``(estimator, X, y)`` (such as the result of
        ``sklearn.metrics.get_scorer``). When omitted, the estimator's
        ``score`` method is used when available; otherwise accuracy is used.

        ``exclude_columns`` drops named feature columns from both partitions
        before evaluation (the control plane passes a dataset's ignored columns).

        ``design`` replaces the partition read with prebuilt matrices
        ``(X_train, y_train, X_valid, y_valid)``; ``X_valid``/``y_valid`` may be
        ``None``. The control plane uses it for a temporal task, whose partition
        carries no raw feature column: the generated forecast design (and the bare
        estimator behind a bundle's feature builder) is what gets cross-validated.
        The matrices must be numeric and already aligned column-for-column.

        Metric semantics:
        - ``outer_scores`` are fold-level scores computed on each held-out outer split.
        - ``mean_outer_score`` is the arithmetic mean across those outer folds.
        - ``inner_scores`` are the per-outer-fold average validation scores used during model selection.
        - ``fold_metrics`` stores the per-fold predictions and scores for each outer split.
        - ``final_validation_score`` is a pooled score on the untouched validation partition after selection.
        - ``repeated_outer_scores`` and ``confidence_interval`` summarize repeat-level means across repeated CV runs.
        """
        import pandas as pd
        from scipy.stats import norm
        from sklearn.base import clone, is_classifier
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold

        from .DataProcess import preprocesses_frames

        if not isinstance(repeats, int) or repeats < 1:
            raise ValueError("repeats must be an integer greater than or equal to 1.")
        if not 0.0 < confidence_level < 1.0:
            raise ValueError("confidence_level must be between 0 and 1.")

        # A TimeSeriesSplit whose gap is shorter than the forecast horizon lets a
        # training row share information with the step it is scored on. Warn instead
        # of silently reporting a number that looks like a horizon-h score. A
        # caller-supplied ``design`` defines its own label semantics (the control
        # plane's is one-step), so the horizon rule does not apply to it.
        temporal_spec = self.GetTemporalSpec()
        if design is None and temporal_spec is not None and int(temporal_spec.get("horizon", 1)) > 1:
            horizon = int(temporal_spec["horizon"])
            for label, candidate in (("inner_cv", inner_cv), ("outer_cv", outer_cv)):
                try:
                    splitter = build_cv(candidate) if isinstance(candidate, dict) else candidate
                except (TypeError, ValueError):
                    continue
                if type(splitter).__name__ != "TimeSeriesSplit":
                    continue
                gap = int(getattr(splitter, "gap", 0) or 0)
                if gap < horizon:
                    warnings.warn(
                        "%s uses TimeSeriesSplit(gap=%d) on a task whose declared "
                        "forecast horizon is %d; the gap should be >= the horizon, "
                        "or use RollingOriginSplit, otherwise fold scores mix "
                        "horizon-step performance with one-step performance."
                        % (label, gap, horizon),
                        UserWarning,
                        stacklevel=2,
                    )

        if design is not None:
            # A prebuilt design is already the estimator's input space: no
            # partition read, no ignored-column drop, no dtype inference or
            # column alignment. Numeric matrices by contract.
            X_train, y_train, X_valid, y_valid = design
            X_train = numpy.asarray(X_train, dtype=float)
            y_train = numpy.asarray(y_train)
            if X_valid is not None:
                X_valid = numpy.asarray(X_valid, dtype=float)
            if y_valid is not None:
                y_valid = numpy.asarray(y_valid)
            uses_fold_local_preprocessing = False
        else:
            train_frame = self.get_dataframe(train_partition)
            if exclude_columns:
                present = [column for column in exclude_columns if column in train_frame.columns]
                if present:
                    train_frame = train_frame.drop(columns=present)
            target: str = str(self.target or train_frame.columns[-1])
            y_train = train_frame[target].to_numpy()
            X_train_frame = train_frame.drop(columns=[target])

            x_valid_frame = None
            y_valid = None
            if validation_partition is not None:
                # ``None`` means "this task has no validation partition". Passing it to
                # ``get_dataframe`` would read the unpartitioned ``data`` stub instead of
                # failing, which then died later with a bare ``KeyError: <target>``.
                try:
                    validation_frame = self.get_dataframe(validation_partition)
                    if exclude_columns:
                        present = [column for column in exclude_columns if column in validation_frame.columns]
                        if present:
                            validation_frame = validation_frame.drop(columns=present)
                    y_valid = validation_frame[target].to_numpy()
                    x_valid_frame = validation_frame.drop(columns=[target])
                except ValueError:
                    x_valid_frame = None
                    y_valid = None
            X_valid_frame = x_valid_frame

            feature_dtypes = list(X_train_frame.dtypes)
            if X_valid_frame is not None:
                feature_dtypes.extend(X_valid_frame.dtypes)
            uses_fold_local_preprocessing = any(
                not pd.api.types.is_numeric_dtype(dtype)
                or pd.api.types.is_bool_dtype(dtype)
                or pd.api.types.is_complex_dtype(dtype)
                for dtype in feature_dtypes
            )

            if X_valid_frame is not None:
                X_train_frame, X_valid_frame = X_train_frame.align(
                    X_valid_frame,
                    join="outer",
                    axis=1,
                    fill_value=numpy.nan if uses_fold_local_preprocessing else 0,
                )

            if uses_fold_local_preprocessing:
                X_train = X_train_frame
                X_valid = X_valid_frame
            else:
                X_train = X_train_frame.to_numpy()
                X_valid = X_valid_frame.to_numpy() if X_valid_frame is not None else None

        def clone_for_fit():
            candidate = clone(estimator)
            if uses_fold_local_preprocessing and not preprocesses_frames(candidate):
                from sklearn.pipeline import Pipeline

                from .DataProcess import FoldLocalDataPreprocessor

                return Pipeline(
                    [
                        ("preprocessor", FoldLocalDataPreprocessor()),
                        ("estimator", candidate),
                    ]
                )
            return candidate

        def take_rows(data, indices):
            return data.iloc[indices] if isinstance(data, pd.DataFrame) else data[indices]

        def can_use_stratified(labels, cv_spec):
            if not (is_classifier(estimator) and labels is not None):
                return False
            labels = numpy.asarray(labels)
            unique_labels = numpy.unique(labels)
            if len(unique_labels) <= 1:
                return False
            label_codes = numpy.searchsorted(unique_labels, labels)
            counts = numpy.bincount(label_codes, minlength=len(unique_labels))
            return numpy.min(counts) >= cv_spec

        def make_splitter(cv_spec, labels=None, group_values=None, random_state_seed=42):
            if not isinstance(cv_spec, int):
                return cv_spec
            if group_values is not None:
                group_values = numpy.asarray(group_values)
                if len(numpy.unique(group_values)) >= cv_spec:
                    return GroupKFold(n_splits=cv_spec)
            if can_use_stratified(labels, cv_spec):
                return StratifiedKFold(n_splits=cv_spec, shuffle=True, random_state=random_state_seed)
            return KFold(n_splits=cv_spec, shuffle=True, random_state=random_state_seed)

        def iter_splits(splitter, X, y, split_groups=None, random_state_seed=42):
            if isinstance(splitter, StratifiedKFold):
                labels = numpy.asarray(y)
                unique_labels = numpy.unique(labels)
                if len(unique_labels) <= 1:
                    fallback = KFold(n_splits=splitter.n_splits, shuffle=True, random_state=random_state_seed)
                    return list(fallback.split(X, y))
                label_codes = numpy.searchsorted(unique_labels, labels)
                counts = numpy.bincount(label_codes, minlength=len(unique_labels))
                if numpy.min(counts) < splitter.n_splits:
                    fallback = KFold(n_splits=splitter.n_splits, shuffle=True, random_state=random_state_seed)
                    return list(fallback.split(X, y))
            if split_groups is None:
                return list(splitter.split(X, y))
            try:
                return list(splitter.split(X, y, split_groups))
            except ValueError:
                if isinstance(splitter, GroupKFold):
                    fallback = KFold(n_splits=splitter.n_splits, shuffle=True, random_state=random_state_seed)
                    return list(fallback.split(X, y))
                raise

        def score_model(model, X, y):
            if scoring is not None:
                return float(scoring(model, X, y))

            def has_score(candidate):
                if hasattr(candidate, "steps") and candidate.steps:
                    return has_score(candidate.steps[-1][1])
                return callable(getattr(candidate, "score", None))

            if has_score(model):
                return float(model.score(X, y))
            predictions = model.predict(X)
            return float(accuracy_score(y, predictions))

        if scoring is None:
            scoring_protocol = {
                "type": "estimator_default",
                "verified": False,
            }
        elif hasattr(scoring, "_score_func"):
            score_function = scoring._score_func
            scoring_protocol = {
                "type": "sklearn_scorer",
                "function": "%s.%s" % (
                    getattr(score_function, "__module__", type(score_function).__module__),
                    getattr(score_function, "__qualname__", type(score_function).__qualname__),
                ),
                "kwargs": json.loads(
                    json.dumps(getattr(scoring, "_kwargs", {}), sort_keys=True, default=str)
                ),
                "sign": getattr(scoring, "_sign", None),
                "verified": True,
            }
        else:
            scoring_protocol = {
                "type": "callable",
                "function": "%s.%s" % (
                    getattr(scoring, "__module__", type(scoring).__module__),
                    getattr(scoring, "__qualname__", type(scoring).__qualname__),
                ),
                "verified": False,
            }

        repeated_outer_scores = []
        repeated_metrics = []
        for repeat_index in range(repeats):
            inner_splitter = make_splitter(inner_cv, y_train, groups, random_state_seed=42 + repeat_index)
            outer_splitter = make_splitter(outer_cv, y_train, groups, random_state_seed=42 + repeat_index)

            outer_scores = []
            inner_scores = []
            fold_metrics = []

            for outer_split in iter_splits(outer_splitter, X_train, y_train, groups, random_state_seed=42 + repeat_index):
                outer_train_idx, outer_test_idx = outer_split
                X_outer_train = take_rows(X_train, outer_train_idx)
                y_outer_train = y_train[outer_train_idx]
                X_outer_test = take_rows(X_train, outer_test_idx)
                y_outer_test = y_train[outer_test_idx]

                fold_scores = []
                if len(numpy.unique(y_outer_train)) < 2:
                    candidate = clone_for_fit()
                    candidate.fit(X_outer_train, y_outer_train)
                    score = score_model(candidate, X_outer_test, y_outer_test)
                    fold_scores = [float(score)]
                else:
                    inner_groups = groups[outer_train_idx] if groups is not None else None
                    for inner_split in iter_splits(inner_splitter, X_outer_train, y_outer_train, inner_groups, random_state_seed=42 + repeat_index):
                        inner_train_idx, inner_valid_idx = inner_split
                        if len(numpy.unique(y_outer_train[inner_train_idx])) < 2:
                            candidate = clone_for_fit()
                            candidate.fit(X_outer_train, y_outer_train)
                        else:
                            candidate = clone_for_fit()
                            candidate.fit(
                                take_rows(X_outer_train, inner_train_idx),
                                y_outer_train[inner_train_idx],
                            )
                        score = score_model(
                            candidate,
                            take_rows(X_outer_train, inner_valid_idx),
                            y_outer_train[inner_valid_idx],
                        )
                        fold_scores.append(float(score))

                best_candidate = clone_for_fit()
                best_candidate.fit(X_outer_train, y_outer_train)
                outer_predictions = best_candidate.predict(X_outer_test)
                outer_score = score_model(best_candidate, X_outer_test, y_outer_test)

                outer_scores.append(float(outer_score))
                inner_mean_score = float(sum(fold_scores) / max(len(fold_scores), 1))
                inner_scores.append(inner_mean_score)
                fold_metrics.append({
                    "outer_fold": len(fold_metrics),
                    "inner_scores": [float(score) for score in fold_scores],
                    "outer_predictions": [value.item() if hasattr(value, "item") else value for value in outer_predictions.tolist()],
                    "outer_truth": [value.item() if hasattr(value, "item") else value for value in y_outer_test.tolist()],
                    "outer_score": float(outer_score),
                    "inner_score_mean": inner_mean_score,
                })

            repeat_result = {
                "repeat_index": repeat_index,
                "outer_scores": outer_scores,
                "inner_scores": inner_scores,
                "mean_outer_score": float(sum(outer_scores) / max(len(outer_scores), 1)),
                "fold_metrics": fold_metrics,
            }
            repeated_metrics.append(repeat_result)
            repeated_outer_scores.append(repeat_result["mean_outer_score"])

        mean_score = float(sum(repeated_outer_scores) / max(len(repeated_outer_scores), 1))
        sample_variance = 0.0
        if len(repeated_outer_scores) > 1:
            sample_variance = float(sum((value - mean_score) ** 2 for value in repeated_outer_scores) / (len(repeated_outer_scores) - 1))
        z_value = float(norm.ppf((1.0 + confidence_level) / 2.0))
        margin = z_value * numpy.sqrt(sample_variance / max(len(repeated_outer_scores), 1)) if len(repeated_outer_scores) > 1 else 0.0
        confidence_interval = {
            "confidence_level": confidence_level,
            "lower": float(mean_score - margin),
            "upper": float(mean_score + margin),
        }

        result = {
            "outer_scores": repeated_metrics[0]["outer_scores"] if repeated_metrics else [],
            "inner_scores": repeated_metrics[0]["inner_scores"] if repeated_metrics else [],
            "mean_outer_score": mean_score,
            "fold_metrics": repeated_metrics[0]["fold_metrics"] if repeated_metrics else [],
            "repeat_count": repeats,
            "repeated_outer_scores": repeated_outer_scores,
            "confidence_interval": confidence_interval,
            "preprocessing": (
                "fold_local" if uses_fold_local_preprocessing else "none"
            ),
        }

        partition_history = self.dataset_splits()
        train_identity = partition_history.get(str(train_partition), {})
        validation_identity = partition_history.get(str(validation_partition), {})
        group_fingerprint = None
        if groups is not None:
            group_values = groups.tolist() if hasattr(groups, "tolist") else list(groups)
            group_payload = json.dumps(group_values, sort_keys=True, default=str)
            group_fingerprint = hashlib.sha256(group_payload.encode("utf-8")).hexdigest()
        result["evaluation_protocol"] = {
            "train_partition": train_partition,
            "train_fingerprint": train_identity.get("fingerprint"),
            "validation_partition": validation_partition,
            "validation_fingerprint": (
                validation_identity.get("fingerprint") if X_valid is not None else None
            ),
            "validation_used": X_valid is not None,
            "inner_cv": json.loads(
                json.dumps(cv_to_spec(inner_cv), sort_keys=True, default=str)
            ),
            "outer_cv": json.loads(
                json.dumps(cv_to_spec(outer_cv), sort_keys=True, default=str)
            ),
            "repeat_count": repeats,
            "integer_split_seed": 42,
            "preprocessing": result["preprocessing"],
            "scoring": scoring_protocol,
            "group_fingerprint": group_fingerprint,
            "model_selection": "fixed_estimator_no_hyperparameter_search",
        }

        if X_valid is not None and y_valid is not None:
            final_model = clone_for_fit()
            final_model.fit(X_train, y_train)
            final_score = score_model(final_model, X_valid, y_valid)
            result["final_validation_score"] = final_score

        self.UpdateMetadata({
            "nested_cv_evaluation": {
                "inner_cv": inner_cv,
                "outer_cv": outer_cv,
                "train_partition": train_partition,
                "validation_partition": validation_partition,
                "preprocessing": result["preprocessing"],
                "evaluation_protocol": result["evaluation_protocol"],
                "repeat_count": repeats,
                "confidence_interval": confidence_interval,
                "outer_scores": result.get("outer_scores"),
                "mean_outer_score": result.get("mean_outer_score"),
                "final_validation_score": result.get("final_validation_score"),
                "groups": list(groups) if groups is not None else None,
                "fold_metrics": result.get("fold_metrics"),
                "repeated_outer_scores": repeated_outer_scores,
            }
        })
        return result

    @staticmethod
    def compare_repeated_cv_results(
        reference_result,
        candidate_result,
        confidence_level=0.95,
        n_resamples=10000,
        random_state=0,
    ):
        """Compare paired repeat-level scores with a bootstrap interval and effect size.

        ``candidate_result`` and ``reference_result`` should come from evaluations
        on the same data with identical repeat/split protocols. The interval
        describes variability across repeats; repeated CV runs overlap in their
        training data, so it is not a formal independent-sample inference.
        """
        import numpy as np

        if not 0.0 < confidence_level < 1.0:
            raise ValueError("confidence_level must be between 0 and 1.")
        if not isinstance(n_resamples, int) or n_resamples < 1:
            raise ValueError("n_resamples must be a positive integer.")
        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, (int, numpy.integer))
        ):
            raise ValueError("random_state must be an integer or None.")

        reference_scores = np.asarray(
            reference_result.get("repeated_outer_scores", []), dtype=float
        )
        candidate_scores = np.asarray(
            candidate_result.get("repeated_outer_scores", []), dtype=float
        )
        if (
            reference_scores.ndim != 1
            or candidate_scores.ndim != 1
            or reference_scores.size != candidate_scores.size
            or reference_scores.size < 2
        ):
            raise ValueError(
                "Paired comparison requires at least two repeat scores per result "
                "with matching lengths"
            )
        if not np.isfinite(reference_scores).all() or not np.isfinite(candidate_scores).all():
            raise ValueError("Repeated CV scores must all be finite")

        reference_protocol = reference_result.get("evaluation_protocol")
        candidate_protocol = candidate_result.get("evaluation_protocol")
        if isinstance(reference_protocol, dict) and isinstance(candidate_protocol, dict):
            fields = (
                "train_fingerprint",
                "validation_fingerprint",
                "validation_used",
                "inner_cv",
                "outer_cv",
                "repeat_count",
                "integer_split_seed",
                "preprocessing",
                "scoring",
                "group_fingerprint",
                "model_selection",
            )
            mismatched = [
                field
                for field in fields
                if reference_protocol.get(field) is not None
                and candidate_protocol.get(field) is not None
                and reference_protocol.get(field) != candidate_protocol.get(field)
            ]
            if mismatched:
                raise ValueError(
                    "Incomparable repeated CV results; protocol fields differ: %s"
                    % ", ".join(mismatched)
                )
            unverified = [
                field
                for field in fields
                if (
                    reference_protocol.get(field) is None
                    or candidate_protocol.get(field) is None
                )
                and not (
                    reference_protocol.get(field) is None
                    and candidate_protocol.get(field) is None
                    and field in ("validation_fingerprint", "group_fingerprint")
                )
            ]
            if (
                reference_protocol.get("train_fingerprint") is None
                and candidate_protocol.get("train_fingerprint") is None
            ):
                unverified.append("train_fingerprint")
            if (
                reference_protocol.get("validation_used")
                and reference_protocol.get("validation_fingerprint") is None
                and candidate_protocol.get("validation_fingerprint") is None
            ):
                unverified.append("validation_fingerprint")
            if (
                not reference_protocol.get("scoring", {}).get("verified", False)
                or not candidate_protocol.get("scoring", {}).get("verified", False)
            ):
                unverified.append("scoring")
            comparability = {
                "status": "unverified" if unverified else "verified",
                "checked_fields": [field for field in fields if field not in unverified],
                "unverified_fields": sorted(set(unverified)),
            }
        else:
            comparability = {
                "status": "unverified",
                "checked_fields": [],
                "unverified_fields": ["evaluation_protocol"],
            }

        differences = candidate_scores - reference_scores
        rng = np.random.default_rng(random_state)
        bootstrap_means = np.empty(n_resamples, dtype=float)
        batch_size = max(1, min(256, 1_000_000 // differences.size))
        for start in range(0, n_resamples, batch_size):
            stop = min(start + batch_size, n_resamples)
            sample_indices = rng.integers(
                0, differences.size, size=(stop - start, differences.size)
            )
            bootstrap_means[start:stop] = differences[sample_indices].mean(axis=1)

        alpha = (1.0 - confidence_level) / 2.0
        interval = np.quantile(bootstrap_means, [alpha, 1.0 - alpha])
        difference_std = float(np.std(differences, ddof=1))
        mean_difference = float(np.mean(differences))
        score_scale = max(
            1.0,
            float(numpy.max(numpy.abs(reference_scores))),
            float(numpy.max(numpy.abs(candidate_scores))),
        )
        effect_size_defined = difference_std > numpy.finfo(float).eps * score_scale
        return {
            "repeat_count": int(differences.size),
            "reference_mean": float(np.mean(reference_scores)),
            "candidate_mean": float(np.mean(candidate_scores)),
            "mean_difference": mean_difference,
            "median_difference": float(np.median(differences)),
            "cohens_dz": (
                float(mean_difference / difference_std)
                if effect_size_defined
                else None
            ),
            "confidence_interval": {
                "confidence_level": float(confidence_level),
                "lower": float(interval[0]),
                "upper": float(interval[1]),
            },
            "resampling": "paired percentile bootstrap over repeat-level means",
            "comparability": comparability,
            "random_state": int(random_state) if random_state is not None else None,
            "n_resamples": n_resamples,
        }

    def LogMetrics(self, mdl, cv=None):
        """
        Logs metrics of an already logged model using a cross validation method

        :param mdl: the model to be measured
        :param cv: cross validation method
        :return: a dictionary of all measures with their corresponding values for the model
        """
        if cv is not None:
            self.cv = cv
        if self.X is None:
            self.get_data()
        X_data = self.X
        y_data = self.y
        if X_data is None or y_data is None:
            raise RuntimeError("No registered data is available")
        if "mltrack_id" not in mdl.__dict__:
            mdl = self.LogModel(mdl)
        mdl_id = mdl.mltrack_id
        from sklearn.base import is_classifier, is_regressor

        if is_classifier(mdl):
            mdl_type = "classifier"
        elif is_regressor(mdl):
            mdl_type = "regressor"
        else:
            raise TypeError("mdl must be a scikit-learn classifier or regressor")
        #######################################################
        prds = []
        prbs = []
        scores = []
        for train_idx, test_idx in self.cv.split(X_data, y_data):
            X_train, y_train = X_data[train_idx], y_data[train_idx]
            X_test, y_test = X_data[test_idx], y_data[test_idx]
            mdl.fit(X_train, y_train)
            prds.append((mdl.predict(X_test), y_test))
            try:
                probabilities = mdl.predict_proba(X_test)
                prbs.append(probabilities)
                scores.append(probabilities[:, 1])
            except AttributeError:
                try:
                    scores.append(mdl.decision_function(X_test))
                except AttributeError:
                    pass
        #######################################################
        acc = None
        f_1 = None
        prs = None
        rcl = None
        aur = None
        mcc = None
        lgl = None
        vrn = None
        mxe = None
        mse = None
        mae = None
        r2 = None
        n_ = float(len(prds))
        if mdl_type == "classifier":
            from sklearn.metrics import (
                accuracy_score,
                f1_score,
                precision_score,
                recall_score,
                roc_curve,
                auc,
                log_loss,
                matthews_corrcoef,
            )

            acc = sum([accuracy_score(y_tst, y_prd) for y_prd, y_tst in prds]) / n_
            f_1 = sum([f1_score(y_tst, y_prd, average='weighted') for y_prd, y_tst in prds]) / n_
            prs = sum([precision_score(y_tst, y_prd, average='weighted') for y_prd, y_tst in prds]) / n_
            rcl = sum([recall_score(y_tst, y_prd, average='weighted') for y_prd, y_tst in prds]) / n_
            mcc = sum([matthews_corrcoef(y_tst, y_prd) for y_prd, y_tst in prds]) / n_
            if len(prbs) == len(prds):
                lgl = sum(
                    log_loss(y_tst, probabilities, labels=numpy.unique(y_data))
                    for probabilities, (_, y_tst) in zip(prbs, prds)
                ) / n_
            aur = None
            if len(scores) == len(prds):
                aur = 0.0
                try:
                    for i in range(int(n_)):
                        fpr, tpr, _ = roc_curve(prds[i][1], scores[i])
                        aur += auc(fpr, tpr)
                except ValueError:
                    aur = 0
                aur /= n_
        elif mdl_type == "regressor":
            from sklearn.metrics import (
                explained_variance_score,
                median_absolute_error,
                mean_squared_error,
                mean_absolute_error,
                r2_score,
            )

            vrn = (
                    sum([explained_variance_score(y_tst, y_prd) for y_prd, y_tst in prds])
                    / n_
            )
            mxe = (
                    sum([median_absolute_error(y_tst, y_prd) for y_prd, y_tst in prds]) / n_
            )
            mse = sum([mean_squared_error(y_tst, y_prd) for y_prd, y_tst in prds]) / n_
            mae = sum([mean_absolute_error(y_tst, y_prd) for y_prd, y_tst in prds]) / n_
            r2 = sum([r2_score(y_tst, y_prd) for y_prd, y_tst in prds]) / n_
        Metrics.create(
            model_id=mdl_id,
            accuracy=acc,
            auc=aur,
            precision=prs,
            f1=f_1,
            recall=rcl,
            mcc=mcc,
            logloss=lgl,
            variance=vrn,
            max_error=mxe,
            mse=mse,
            mae=mae,
            r2=r2,
        )
        # TBM
        res = Task.select().where(Task.task_id == self.task_id)[0]
        res.last_mod_date = datetime.now()
        res.save()
        return dict(
            accuracy=acc,
            auc=aur,
            precision=prs,
            f1=f_1,
            recall=rcl,
            mcc=mcc,
            logloss=lgl,
            variance=vrn,
            max_error=mxe,
            mse=mse,
            mae=mae,
            r2=r2,
        )

    def LoadModel(self, mid):
        """
        Loads a model corresponding to an id

        :param mid: the model id
        :return: an unfitted model
        """
        from pickle import loads

        from .deps import require

        res = MLModel.select().where(MLModel.model_id == mid)
        if len(res) == 0:
            raise BaseException("No model with id '%d' were found" % (mid))
        detail = res[0].model_type.split(".")
        module_str = ".".join(detail[:-1])
        clss = detail[-1]
        module = require(module_str, purpose=f"the stored model {res[0].model_type!r}")
        params = loads(res[0].parameters)
        mdl = module.__getattribute__(clss)()
        mdl.set_params(**params)
        mdl.mltrack_id = mid
        if mid not in self.Loaded:
            self.Loaded.append(mid)
        return mdl

    @staticmethod
    def getBest(metric):
        """
        Finds the model with the best metric.

        :param metric: the metric to find the best stored model for
        :return: the model wiith the best `metric`
        """
        res = (
            Metrics.select()
            .order_by(Metrics.__dict__[metric].__dict__["field"].desc())
            .dicts()
        )
        return res[0]

    def allTasks(self):
        """
        Lists all tasks as a pandas DataFrame

        :return: a pandas DataFrame
        """
        from pandas import read_sql

        return read_sql("SELECT * FROM task", self.conn)

    def allModels(self):
        """
        Lists all logged models as a pandas DataFrame

        :return: a pandas DataFrame
        """
        from pandas import read_sql

        return read_sql(
            "SELECT model_id, task_id, name, model_str, model_type, date_modified FROM mlmodel WHERE task_id=%d"
            % (self.task_id),
            self.conn,
        )

    def allPreserved(self):
        """
        Lists all pickled models as a pandas DataFrame

        :return: a pandas DataFrame
        """
        from pandas import read_sql

        return read_sql("SELECT pickle_id, model_id, init_date FROM saved", self.conn)

    def PreserveModel(self, mdl):
        """
        Pickles and preserves an already logged model

        :param mdl: a logged model
        :return: None
        """

        import io

        if "mltrack_id" not in mdl.__dict__:
            mdl = self.LogModel(mdl)
        mdl_id = mdl.mltrack_id
        # Serialize straight into memory: staging through a file in the process
        # working directory used a fixed name, which both raced between
        # concurrent requests and littered leftover files wherever the caller
        # happened to run from.
        buffer = io.BytesIO()
        joblib.dump(mdl, buffer)
        Saved.create(model_id=mdl_id, pickle=buffer.getvalue())

    def RecoverModel(self, mdl_id):
        """
        Recovers a pickled model

        :param mdl_id: a valid `mltrack_id`
        :return: a fitted model
        """

        import io

        res = (
            Saved.select()
            .where(Saved.model_id == mdl_id)
            .order_by(Saved.init_date.desc())
            .dicts()
        )
        mdl = joblib.load(io.BytesIO(res[0]["pickle"]))
        if mdl_id not in self.Recovered:
            self.Recovered.append(mdl_id)
        return mdl

    def allPlots(self, mdl_id):
        """
        Lists all stored plots for a model with `mdl_id` as a pandas DataFrame

        :param mdl_id: a valid `mltrack_id`
        :return: a pandas DataFrame
        """
        from pandas import read_sql

        return read_sql(
            "SELECT plot_id, model_id, title, init_date FROM plots WHERE model_id=%d"
            % (mdl_id),
            self.conn,
        )

    @staticmethod
    def LoadPlot(pid):
        """
        Loads a `matplotlib` plot

        :param pid: the id of the plot
        :return: a `matplotlib` figure
        """
        from pickle import loads

        # ax = plt.subplot(111)
        res = Plots.select().where(Plots.plot_id == pid).dicts()
        fig = loads(res[0]["plot"])
        return fig

    def plot_learning_curve(
            self, mdl, title, ylim=None, cv=None, n_jobs=1, train_sizes=None, **kwargs
    ):
        """
        Generate a simple plot of the test and training learning curve.

        :param mdl: object type that implements the "fit" and "predict" methods;
            An object of that type which is cloned for each validation.
        :param title: string;
            Title for the chart.
        :param measure: string, a performance measure. For a classification target one of
            `accuracy`, `f1`, `precision`, `recall`, `roc_auc` (default `accuracy`); for a
            regression target one of `r2`, `neg_root_mean_squared_error`,
            `neg_mean_absolute_error` (default `r2`). A measure that does not belong to the
            target type raises ``ValueError``.
        :param ylim: tuple, shape (ymin, ymax), optional;
            Defines minimum and maximum yvalues plotted.
        :param cv: int, cross-validation generator or an iterable, optional;
            Determines the cross-validation splitting strategy.
            Possible inputs for cv are:

              - None, to use the default 3-fold cross-validation,

              - integer, to specify the number of folds.

              - An object to be used as a cross-validation generator.

              - An iterable yielding train/test splits.

            For integer/None inputs, if ``y`` is binary or multiclass,
            :class:`StratifiedKFold` used. If the mdl is not a classifier
            or if ``y`` is neither binary nor multiclass, :class:`KFold` is used.
        :param n_jobs: integer, optional;
            Number of jobs to run in parallel (default 1).
        :return: a `matplotlib` plot
        """
        import matplotlib.pyplot as plt
        import numpy as np
        from sklearn.model_selection import learning_curve

        if cv is not None:
            self.cv = cv

        if self.X is None:
            self.get_data()
        X_data = self.X
        y_data = self.y
        if X_data is None or y_data is None:
            raise RuntimeError("No registered data is available")

        if "mltrack_id" not in mdl.__dict__:
            mdl = self.LogModel(mdl)
        mdl_id = mdl.mltrack_id

        # The task decides which measures exist. A regression target scored with
        # ``accuracy`` raises inside scikit-learn (continuous targets are unsupported),
        # which the earlier fallback to "accuracy" turned into an all-NaN chart; an
        # incompatible measure is now an error instead of a silently empty plot.
        classification_measures = ["accuracy", "f1", "precision", "recall", "roc_auc"]
        regression_measures = ["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"]
        y_array = np.asarray(y_data)
        is_regression = np.issubdtype(y_array.dtype, np.floating) and (
            np.unique(y_array).size > max(20, int(0.05 * y_array.size))
        )
        allowed = regression_measures if is_regression else classification_measures
        meas = kwargs.get("measure")
        if meas is None:
            meas = "r2" if is_regression else "accuracy"
        if meas not in allowed:
            raise ValueError(
                f"measure {meas!r} is not available for a "
                f"{'regression' if is_regression else 'classification'} target; "
                f"choose one of {allowed}"
            )
        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 5)
        fig = plt.figure()
        plt.subplot(111)
        plt.title(title)
        if ylim is None and not is_regression:
            ylim = (-0.05, 1.05)
        if ylim is not None:
            plt.ylim(*ylim)
        plt.xlabel("Training size")
        plt.ylabel("Score (%s)" % (meas))
        learning_result = learning_curve(
            mdl,
            X_data,
            y_data,
            cv=self.cv,
            n_jobs=n_jobs,
            train_sizes=train_sizes,
            scoring=meas,
            return_times=False,
        )
        train_sizes, train_scores, test_scores = learning_result[:3]
        xlbls = np.array(
            [str(round(_ * 100, 1)) + " %" for _ in train_sizes / len(self.y)]
        )
        train_scores_mean = np.mean(train_scores, axis=1)
        train_scores_std = np.std(train_scores, axis=1)
        test_scores_mean = np.mean(test_scores, axis=1)
        test_scores_std = np.std(test_scores, axis=1)
        plt.grid()

        plt.fill_between(
            xlbls,
            train_scores_mean - train_scores_std,
            train_scores_mean + train_scores_std,
            alpha=0.1,
            color="r",
        )
        plt.fill_between(
            xlbls,
            test_scores_mean - test_scores_std,
            test_scores_mean + test_scores_std,
            alpha=0.1,
            color="g",
        )
        plt.plot(xlbls, train_scores_mean, "o-", color="r", label="Training score")
        plt.plot(
            xlbls, test_scores_mean, "o-", color="g", label="Cross-validation score"
        )
        plt.legend(loc="best")

        from pickle import dumps

        pckl = dumps(fig)
        Plots.create(model_id=mdl_id, title=meas, plot=pckl)

        return plt

    def split_train(self, mdl):
        from sklearn.model_selection import train_test_split

        if "mltrack_id" not in mdl.__dict__:
            mdl = self.LogModel(mdl)
        mdl_id = mdl.mltrack_id

        if mdl_id in self._split_cache:
            return self._split_cache[mdl_id]

        if self.X is None:
            self.get_data()

        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, train_size=0.75
        )

        from sklearn.exceptions import NotFittedError

        x_ = X_test[0]
        try:
            mdl.predict([x_])
        except NotFittedError as _:
            mdl.fit(X_train, y_train)

        result = mdl, mdl_id, X_train, X_test, y_train, y_test
        self._split_cache[mdl_id] = result
        return result

    def _explanation_reference_data(
        self, mdl, reference_partition, max_samples, random_state
    ):
        import numpy as np

        if max_samples is not None and (
            isinstance(max_samples, bool)
            or not isinstance(max_samples, (int, np.integer))
            or max_samples < 1
        ):
            raise ValueError("max_samples must be a positive integer or None")
        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, (int, np.integer))
        ):
            raise ValueError("random_state must be an integer or None")
        random_state = int(random_state) if random_state is not None else None

        mdl, mdl_id, _, X_test, _, y_test = self.split_train(mdl)
        if self.target is None:
            raise RuntimeError("Register data with a target before explaining a model")
        frame = self.get_dataframe(reference_partition)
        feature_names = [str(column) for column in frame.columns if column != self.target]
        if not feature_names:
            raise ValueError("Model explanations require at least one feature")

        if reference_partition is None:
            X_reference = np.asarray(X_test)
            y_reference = np.asarray(y_test)
            source = "cached_test_split"
        else:
            X_reference = frame.drop(columns=[self.target]).to_numpy()
            y_reference = frame[self.target].to_numpy()
            source = "partition"

        if X_reference.ndim != 2 or X_reference.shape[1] != len(feature_names):
            raise ValueError("Reference data must be a two-dimensional feature matrix")
        if len(X_reference) != len(y_reference) or len(X_reference) == 0:
            raise ValueError("Reference data must contain matching, non-empty features and targets")
        if len(feature_names) != len(set(feature_names)):
            raise ValueError("Feature names must be unique for model explanations")

        available_rows = len(X_reference)
        if max_samples is not None and available_rows > max_samples:
            rng = np.random.default_rng(random_state)
            sample_indices = rng.choice(available_rows, size=max_samples, replace=False)
            X_reference = X_reference[sample_indices]
            y_reference = y_reference[sample_indices]

        metadata = {
            "source": source,
            "partition": reference_partition,
            "available_rows": int(available_rows),
            "sampled_rows": int(len(X_reference)),
            "max_samples": max_samples,
            "random_state": int(random_state) if random_state is not None else None,
            "feature_count": int(len(feature_names)),
        }
        feature_columns = [column for column in frame.columns if column != self.target]
        categorical_features = [
            index
            for index, column in enumerate(feature_columns)
            if not np.issubdtype(frame[column].dtype, np.number)
            or np.issubdtype(frame[column].dtype, np.bool_)
        ]
        return (
            mdl,
            mdl_id,
            X_reference,
            y_reference,
            feature_names,
            metadata,
            categorical_features,
        )

    @staticmethod
    def _resolve_explanation_features(features, feature_names):
        import numpy as np

        if isinstance(features, (str, int, np.integer)) and not isinstance(features, bool):
            features = [features]
        if not isinstance(features, (list, tuple)) or not features:
            raise ValueError("features must be a non-empty sequence of names or indices")

        resolved = []
        for feature in features:
            if isinstance(feature, str):
                if feature not in feature_names:
                    raise ValueError("Unknown feature name %r" % feature)
                index = feature_names.index(feature)
            elif isinstance(feature, (int, np.integer)) and not isinstance(feature, bool):
                index = int(feature)
                if index < 0 or index >= len(feature_names):
                    raise ValueError("Feature index %d is out of range" % index)
            else:
                raise ValueError("Feature selectors must be names or integer indices")
            resolved.append(index)
        if len(resolved) != len(set(resolved)):
            raise ValueError("Feature selectors must be unique")
        return resolved

    def permutation_importance(
        self,
        mdl,
        *,
        reference_partition=None,
        features=None,
        scoring=None,
        n_repeats=5,
        max_samples=1000,
        max_features=100,
        random_state=0,
    ):
        """Return bounded model-agnostic permutation importance on a reference set.

        By default, the reference set is the tracker's cached 25% holdout.
        Set ``reference_partition`` to use a registered partition explicitly.
        If the dataset exceeds ``max_samples``, rows are sampled without
        replacement using ``random_state``. Inputs wider than ``max_features``
        require an explicit feature selection rather than silently truncating
        the reported ranking. Importance is the baseline score minus the score
        after shuffling that feature; it describes this fitted model/reference
        set and is not a causal effect.
        """
        import numpy as np
        import pandas as pd
        from sklearn.metrics import check_scoring

        if (
            not isinstance(n_repeats, (int, np.integer))
            or isinstance(n_repeats, bool)
            or n_repeats < 1
        ):
            raise ValueError("n_repeats must be a positive integer")
        if (
            not isinstance(max_features, (int, np.integer))
            or isinstance(max_features, bool)
            or max_features < 1
        ):
            raise ValueError("max_features must be a positive integer")

        (
            mdl,
            mdl_id,
            X_reference,
            y_reference,
            feature_names,
            reference_info,
            _,
        ) = self._explanation_reference_data(
            mdl, reference_partition, max_samples, random_state
        )
        if features is None:
            if len(feature_names) > max_features:
                raise ValueError(
                    "Dataset has %d features, exceeding max_features=%d; "
                    "select features explicitly" % (len(feature_names), max_features)
                )
            selected_indices = list(range(len(feature_names)))
        else:
            selected_indices = self._resolve_explanation_features(features, feature_names)
            if len(selected_indices) > max_features:
                raise ValueError(
                    "Selected %d features, exceeding max_features=%d"
                    % (len(selected_indices), max_features)
                )

        scorer = check_scoring(mdl, scoring=scoring)
        baseline_score = float(scorer(mdl, X_reference, y_reference))
        if not np.isfinite(baseline_score):
            raise ValueError("Baseline explanation score must be finite")
        rng = np.random.default_rng(random_state)
        rows = []
        for feature_index in selected_indices:
            drops = np.empty(n_repeats, dtype=float)
            for repeat_index in range(n_repeats):
                permuted = X_reference.copy()
                permuted[:, feature_index] = X_reference[
                    rng.permutation(len(X_reference)), feature_index
                ]
                permuted_score = float(scorer(mdl, permuted, y_reference))
                if not np.isfinite(permuted_score):
                    raise ValueError(
                        "Permuted explanation score must be finite for feature %r"
                        % feature_names[feature_index]
                    )
                drops[repeat_index] = baseline_score - permuted_score
            rows.append(
                {
                    "feature": feature_names[feature_index],
                    "importance_mean": float(np.mean(drops)),
                    "importance_std": (
                        float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0
                    ),
                    "importance_samples": drops.tolist(),
                }
            )

        importance_frame = pd.DataFrame(rows).sort_values(
            "importance_mean", ascending=False, kind="stable"
        ).reset_index(drop=True)
        return {
            "importances": importance_frame,
            "baseline_score": baseline_score,
            "scoring": scoring or "estimator.score",
            "reference": reference_info,
            "selected_features": [feature_names[index] for index in selected_indices],
            "model_id": mdl_id,
        }

    def plot_permutation_importance(
        self, mdl, *, top_n=20, title="Permutation Importance", **kwargs
    ):
        """Plot and persist the highest-ranked permutation importances."""
        import matplotlib.pyplot as plt

        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
            raise ValueError("top_n must be a positive integer")
        result = self.permutation_importance(mdl, **kwargs)
        displayed = result["importances"].head(top_n).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, max(3, 0.35 * len(displayed))))
        ax.barh(displayed["feature"], displayed["importance_mean"], xerr=displayed["importance_std"])
        ax.axvline(0.0, color="black", linewidth=1)
        ax.set(xlabel="Baseline score minus permuted score", title=title)
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()

        from pickle import dumps

        Plots.create(
            model_id=result["model_id"],
            title="permutation importance",
            plot=dumps(fig),
        )
        return plt

    def plot_partial_dependence(
        self,
        mdl,
        features,
        *,
        reference_partition=None,
        kind="both",
        max_samples=1000,
        ice_samples=100,
        grid_resolution=50,
        random_state=0,
        title="Partial Dependence and ICE",
    ):
        """Plot selected partial-dependence/ICE profiles on a bounded reference set.

        The feature selector list is explicit and limited to six entries. ICE
        draws at most ``ice_samples`` individual curves per one-dimensional
        feature; two-dimensional feature pairs show average partial dependence.
        """
        import matplotlib.pyplot as plt
        from sklearn.inspection import PartialDependenceDisplay

        if kind not in {"average", "individual", "both"}:
            raise ValueError("kind must be 'average', 'individual', or 'both'")
        if (
            not isinstance(ice_samples, int)
            or isinstance(ice_samples, bool)
            or ice_samples < 1
        ):
            raise ValueError("ice_samples must be a positive integer")
        if (
            not isinstance(grid_resolution, int)
            or isinstance(grid_resolution, bool)
            or not 2 <= grid_resolution <= 100
        ):
            raise ValueError("grid_resolution must be an integer between 2 and 100")
        (
            mdl,
            mdl_id,
            X_reference,
            _,
            feature_names,
            _,
            categorical_features,
        ) = self._explanation_reference_data(
            mdl, reference_partition, max_samples, random_state
        )
        if not isinstance(features, (list, tuple)) or not features:
            raise ValueError("features must be a non-empty sequence of names or indices")
        if len(features) > 6:
            raise ValueError("At most six feature profiles may be plotted at once")
        normalized_features = []
        for feature in features:
            pair = feature if isinstance(feature, tuple) else (feature,)
            if len(pair) not in {1, 2}:
                raise ValueError("Each partial-dependence selector must name one or two features")
            indices = self._resolve_explanation_features(pair, feature_names)
            if kind != "average" and len(indices) == 2:
                raise ValueError("ICE is supported only for one-dimensional features")
            normalized_features.append(indices[0] if len(indices) == 1 else tuple(indices))

        display = PartialDependenceDisplay.from_estimator(
            mdl,
            X_reference,
            normalized_features,
            categorical_features=categorical_features or None,
            feature_names=feature_names,
            method="brute",
            kind=kind,
            subsample=min(ice_samples, len(X_reference)),
            random_state=random_state,
            grid_resolution=grid_resolution,
        )
        display.figure_.suptitle(title)
        display.figure_.tight_layout()

        from pickle import dumps

        Plots.create(
            model_id=mdl_id,
            title="partial dependence",
            plot=dumps(display.figure_),
        )
        plt.figure(display.figure_.number)
        return plt

    def _regression_diagnostic_data(self, mdl):
        import numpy as np
        from sklearn.base import is_classifier
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        if is_classifier(mdl):
            raise ValueError("Regression diagnostics require a regression estimator")
        mdl, mdl_id, _, X_test, _, y_test = self.split_train(mdl)

        y_true = np.asarray(y_test, dtype=float)
        y_pred = np.asarray(mdl.predict(X_test), dtype=float)
        if y_true.ndim != 1 or y_pred.ndim != 1:
            raise ValueError("Regression diagnostics support single-target outputs only")
        if y_true.shape != y_pred.shape:
            raise ValueError(
                "Regression predictions must have the same shape as the target"
            )
        if y_true.size < 2:
            raise ValueError("Regression diagnostics require at least two test samples")
        if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
            raise ValueError("Regression diagnostics require finite targets and predictions")

        residuals = y_true - y_pred
        summary = {
            "n_samples": int(y_true.size),
            "mean_absolute_error": float(mean_absolute_error(y_true, y_pred)),
            "root_mean_squared_error": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": float(r2_score(y_true, y_pred)),
            "residual_mean": float(np.mean(residuals)),
            "residual_std": float(np.std(residuals, ddof=1)),
        }
        return mdl_id, y_true, y_pred, residuals, summary

    def regression_diagnostics(self, mdl):
        """Return held-out metrics and residual summaries for a single-target regressor.

        The method uses the same cached 75/25 split as the tracker's other
        diagnostic plots. Metrics are descriptive estimates on that split, not
        confidence intervals or guarantees of out-of-sample performance.
        """
        _, _, _, _, summary = self._regression_diagnostic_data(mdl)
        return summary

    def plot_regression_diagnostics(self, mdl, title="Regression Diagnostics", bins=20):
        """Plot held-out predictions, residuals, residual distribution, and a Q-Q plot.

        The Q-Q panel is a descriptive check of residual normality, not a
        hypothesis test. Multi-output regression is not currently supported.
        """
        import matplotlib.pyplot as plt
        from scipy import stats

        mdl_id, y_true, y_pred, residuals, _ = self._regression_diagnostic_data(mdl)
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        actual_ax, residual_ax, distribution_ax, qq_ax = axes.ravel()

        actual_ax.scatter(y_true, y_pred, alpha=0.7)
        limits = (
            min(float(y_true.min()), float(y_pred.min())),
            max(float(y_true.max()), float(y_pred.max())),
        )
        actual_ax.plot(limits, limits, "k--", linewidth=1)
        actual_ax.set(xlabel="Actual", ylabel="Predicted", title="Predicted vs. actual")
        actual_ax.grid(True)

        residual_ax.scatter(y_pred, residuals, alpha=0.7)
        residual_ax.axhline(0.0, color="k", linestyle="--", linewidth=1)
        residual_ax.set(xlabel="Predicted", ylabel="Residual", title="Residuals vs. predicted")
        residual_ax.grid(True)

        distribution_ax.hist(residuals, bins=bins, edgecolor="black", alpha=0.75)
        distribution_ax.set(xlabel="Residual", ylabel="Count", title="Residual distribution")

        stats.probplot(residuals, dist="norm", plot=qq_ax)
        qq_ax.set_title("Residual normal Q-Q (descriptive)")
        qq_ax.grid(True)

        fig.suptitle(title)
        fig.tight_layout()

        from pickle import dumps

        Plots.create(model_id=mdl_id, title="regression diagnostics", plot=dumps(fig))
        return plt

    def plot_calibration_curve(self, mdl, name, fig_index=1, bins=10):
        """
        Plots calibration curves.

        :param mdl: object type that implements the "fit" and "predict" methods;
            An object of that type which is cloned for each validation.
        :param name: string;
            Title for the chart.
        :param bins: number of bins to partition samples
        :return: a `matplotlib` plot
        """
        import matplotlib.pyplot as plt
        from sklearn.calibration import calibration_curve

        fig = plt.figure(fig_index, figsize=(10, 10))
        ax1 = plt.subplot2grid((3, 1), (0, 0), rowspan=2)
        ax2 = plt.subplot2grid((3, 1), (2, 0))

        ax1.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")

        mdl, mdl_id, _, X_test, _, y_test = self.split_train(mdl)

        classes = numpy.asarray(mdl.classes_)
        if classes.size < 2:
            raise ValueError("Calibration curves require at least two classes")
        if classes.size > 2:
            if not hasattr(mdl, "predict_proba"):
                raise ValueError(
                    "Multiclass calibration curves require predict_proba"
                )
            probabilities = numpy.asarray(mdl.predict_proba(X_test), dtype=float)
            if probabilities.shape != (len(y_test), classes.size):
                raise ValueError(
                    "Multiclass probabilities must have shape "
                    "(n_samples, n_classes)"
                )
            if (
                not numpy.isfinite(probabilities).all()
                or numpy.any(probabilities < 0.0)
                or numpy.any(probabilities > 1.0)
            ):
                raise ValueError("Class probabilities must be finite values in [0, 1]")
            observed_classes = numpy.unique(y_test)
            if any(not numpy.any(observed_classes == class_name) for class_name in classes):
                raise ValueError(
                    "The calibration split must contain examples from every class"
                )
            for class_index, class_name in enumerate(classes):
                fraction_of_positives, mean_predicted_value = calibration_curve(
                    numpy.asarray(y_test) == class_name,
                    probabilities[:, class_index],
                    n_bins=bins,
                )
                curve_label = "%s: class %s" % (name, class_name)
                ax1.plot(
                    mean_predicted_value,
                    fraction_of_positives,
                    "s-",
                    label=curve_label,
                )
                ax2.hist(
                    probabilities[:, class_index],
                    range=(0, 1),
                    bins=bins,
                    label=curve_label,
                    histtype="step",
                    lw=2,
                )
        else:
            if hasattr(mdl, "predict_proba"):
                prob_pos = mdl.predict_proba(X_test)[:, 1]
            else:  # use decision function
                prob_pos = mdl.decision_function(X_test)
                prob_pos = (prob_pos - prob_pos.min()) / (prob_pos.max() - prob_pos.min())

            y_positive = numpy.asarray(y_test) == classes[1]
            if numpy.unique(y_positive).size != 2:
                raise ValueError(
                    "The calibration split must contain both binary classes"
                )
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_positive, prob_pos, n_bins=bins
            )
            ax1.plot(
                mean_predicted_value,
                fraction_of_positives,
                "s-",
                label="%s" % (name),
            )
            ax2.hist(prob_pos, range=(0, 1), bins=bins, label=name, histtype="step", lw=2)

        ax1.set_ylabel("Fraction of positives")
        ax1.set_ylim((-0.05, 1.05))
        ax1.legend(loc="lower right")
        ax1.set_title("Calibration plots  (reliability curve)")

        ax2.set_xlabel("Mean predicted value")
        ax2.set_ylabel("Count")
        ax2.legend(loc="upper center", ncol=2)

        plt.tight_layout()

        from pickle import dumps

        pckl = dumps(fig)
        Plots.create(model_id=mdl_id, title="calibration", plot=pckl)

        return plt

    def plot_roc_curve(self, mdl, label=None):
        """Plot a binary ROC curve or multiclass one-vs-rest and micro-average curves.

        :param mdl: object type that implements the "fit" and "predict" methods;
            An object of that type which is cloned for each validation.
        :param label: string;
            optional prefix for the curve labels.
        :return: a `matplotlib` plot
        """
        import matplotlib.pyplot as plt
        import numpy as np
        from sklearn.metrics import auc, roc_curve
        from sklearn.preprocessing import label_binarize

        mdl, mdl_id, _, X_test, _, y_test = self.split_train(mdl)
        classes = np.asarray(mdl.classes_)
        if classes.size < 2:
            raise ValueError("ROC curves require at least two classes in the fitted estimator")
        if hasattr(mdl, "predict_proba"):
            scores = np.asarray(mdl.predict_proba(X_test), dtype=float)
        elif hasattr(mdl, "decision_function"):
            scores = np.asarray(mdl.decision_function(X_test), dtype=float)
        else:
            raise ValueError("ROC curves require predict_proba or decision_function")
        if scores.ndim == 1 and classes.size == 2:
            scores = scores.reshape(-1, 1)
        if not np.isfinite(scores).all():
            raise ValueError("ROC scores must all be finite")
        if classes.size == 2:
            if scores.shape == (len(y_test), 2):
                positive_scores = scores[:, 1]
            elif scores.shape == (len(y_test), 1):
                positive_scores = scores[:, 0]
            else:
                raise ValueError("Binary ROC scores must have one or two columns")
            binary_target = np.asarray(y_test) == classes[1]
            if np.unique(binary_target).size != 2:
                raise ValueError(
                    "The ROC test split must contain both binary classes"
                )
            fpr, tpr, _ = roc_curve(binary_target, positive_scores)
            curve_label = label or str(classes[1])
            plt_label = f"{curve_label} (AUC={auc(fpr, tpr):.2f})"
            curve_data = [(fpr, tpr, plt_label)]
        else:
            if scores.shape != (len(y_test), classes.size):
                raise ValueError(
                    "Multiclass ROC scores must have shape "
                    "(n_samples, n_classes)"
                )
            binary_targets = label_binarize(y_test, classes=classes)
            if binary_targets.shape != scores.shape or np.any(binary_targets.sum(axis=0) == 0):
                raise ValueError(
                    "The ROC test split must contain at least one sample from every class"
                )
            prefix = f"{label}: " if label else ""
            curve_data = []
            for class_index, class_name in enumerate(classes):
                fpr, tpr, _ = roc_curve(
                    binary_targets[:, class_index], scores[:, class_index]
                )
                curve_data.append(
                    (
                        fpr,
                        tpr,
                        f"{prefix}{class_name} (AUC={auc(fpr, tpr):.2f})",
                    )
                )
            fpr, tpr, _ = roc_curve(binary_targets.ravel(), scores.ravel())
            curve_data.append(
                (fpr, tpr, f"{prefix}micro-average (AUC={auc(fpr, tpr):.2f})")
            )

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_title("ROC Curve")
        for fpr, tpr, curve_label in curve_data:
            ax.plot(fpr, tpr, linewidth=2, label=curve_label)
        ax.plot([0, 1], [0, 1], "k--")
        ax.axis((-0.005, 1, 0, 1.005))
        ax.set_xticks(np.arange(0, 1.05, 0.05))
        ax.tick_params(axis="x", labelrotation=90)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.legend(loc="best")

        from pickle import dumps

        pckl = dumps(fig)
        Plots.create(model_id=mdl_id, title="roc curve", plot=pckl)

        return plt

    def plot_cumulative_gain(
            self,
            mdl,
            title="Cumulative Gains Curve",
            figsize=None,
            title_fontsize="large",
            text_fontsize="medium",
    ):
        """
        Generates the Cumulative Gains Plot from labels and scores/probabilities
        The cumulative gains chart is used to determine the effectiveness of a
        binary classifier. A detailed explanation can be found at
        `http://mlwiki.org/index.php/Cumulative_Gain_Chart <http://mlwiki.org/index.php/Cumulative_Gain_Chart>`_.
        The implementation here works only for binary classification.

        :param mdl: object type that implements the "fit" and "predict" methods;

            An object of that type which is cloned for each validation.
        :param title: (string, optional): Title of the generated plot.

            Defaults to "Cumulative Gains Curve".
        :param figsize: (2-tuple, optional): Tuple denoting figure size of the plot e.g. (6, 6).

            Defaults to ``None``.
        :param title_fontsize: (string or int, optional): Matplotlib-style fontsizes.

            Use e.g., "small", "medium", "large" or integer-values. Defaults to "large".
        :param text_fontsize: (string or int, optional): Matplotlib-style fontsizes.

            Use e.g. "small", "medium", "large" or integer-values. Defaults to "medium".
        :return: ax (:class:`matplotlib.axes.Axes`): The axes on which the plot was drawn.
        """
        from numpy import array, unique
        import matplotlib.pyplot as plt

        mdl, mdl_id, _, X_test, _, y_test = self.split_train(mdl)

        y_true = array(y_test)
        try:
            y_probas = mdl.predict_proba(X_test)
            y_probas = array(y_probas)
            prob_pos0 = y_probas[:, 0]
            prob_pos1 = y_probas[:, 1]
        except:
            prob_pos = mdl.decision_function(X_test)
            prob_pos1 = (prob_pos - prob_pos.min()) / (prob_pos.max() - prob_pos.min())
            prob_pos0 = (prob_pos.max() - prob_pos) / (prob_pos.max() - prob_pos.min())

        classes = unique(y_true)
        if len(classes) != 2:
            raise ValueError(
                "Cannot calculate Cumulative Gains for data with "
                "{} category/ies".format(len(classes))
            )

        # Compute Cumulative Gain Curves
        percentages, gains1 = self.cumulative_gain_curve(y_true, prob_pos0, classes[0])
        percentages, gains2 = self.cumulative_gain_curve(y_true, prob_pos1, classes[1])

        fig, ax = plt.subplots(1, 1, figsize=figsize)

        ax.set_title(title, fontsize=title_fontsize)

        ax.plot(percentages, gains1, lw=3, label="Class {}".format(classes[0]))
        ax.plot(percentages, gains2, lw=3, label="Class {}".format(classes[1]))

        ax.set_xlim((0.0, 1.0))
        ax.set_ylim((0.0, 1.0))

        ax.plot([0, 1], [0, 1], "k--", lw=2, label="Baseline")

        ax.set_xlabel("Percentage of sample", fontsize=text_fontsize)
        ax.set_ylabel("Gain", fontsize=text_fontsize)
        ax.tick_params(labelsize=text_fontsize)
        ax.grid(True)
        ax.legend(loc="lower right", fontsize=text_fontsize)

        from pickle import dumps

        pckl = dumps(fig)
        Plots.create(model_id=mdl_id, title="cumulative gain", plot=pckl)

        return ax

    @staticmethod
    def cumulative_gain_curve(y_true, y_score, pos_label=None):
        """
        This function generates the points necessary to plot the Cumulative Gain
        Note: This implementation is restricted to the binary classification task.

        :param y_true: (array-like, shape (n_samples)): True labels of the data.
        :param y_score: (array-like, shape (n_samples)): Target scores, can either be probability estimates of
            the positive class, confidence values, or non-thresholded measure of decisions (as returned by
            decision_function on some classifiers).
        :param pos_label: (int or str, default=None): Label considered as positive and others are considered negative
        :return:
            percentages (numpy.ndarray): An array containing the X-axis values for plotting the Cumulative Gains chart.
            gains (numpy.ndarray): An array containing the Y-axis values for one curve of the Cumulative Gains chart.
        :raise:
            ValueError: If `y_true` is not composed of 2 classes. The Cumulative Gain Chart is only relevant in
            binary classification.
        """
        from numpy import asarray, array_equal, cumsum, arange, insert, unique, argsort

        y_true, y_score = asarray(y_true), asarray(y_score)

        # ensure binary classification if pos_label is not specified
        classes = unique(y_true)
        if pos_label is None and not (
                array_equal(classes, [0, 1])
                or array_equal(classes, [-1, 1])
                or array_equal(classes, [0])
                or array_equal(classes, [-1])
                or array_equal(classes, [1])
        ):
            raise ValueError("Data is not binary and pos_label is not specified")
        elif pos_label is None:
            pos_label = 1.0

        # make y_true a boolean vector
        y_true = y_true == pos_label

        sorted_indices = argsort(y_score)[::-1]
        y_true = y_true[sorted_indices]
        gains = cumsum(y_true)

        percentages = numpy.arange(1, int(len(y_true) + 1), dtype=int)

        gains = gains / float(sum(y_true))
        percentages = percentages / float(len(y_true))

        gains = insert(gains, 0, [0])
        percentages = insert(percentages, 0, [0])

        return percentages, gains

    def plot_lift_curve(
            self,
            mdl,
            title="Lift Curve",
            figsize=None,
            title_fontsize="large",
            text_fontsize="medium",
    ):
        """
        Generates the Lift Curve from labels and scores/probabilities The lift curve is used to
        determine the effectiveness of a binary classifier. A detailed explanation can be found at
        `http://www2.cs.uregina.ca/~dbd/cs831/notes/lift_chart/lift_chart.html <http://www2.cs.uregina.ca/~dbd/cs831/notes/lift_chart/lift_chart.html>`_.
        The implementation here works only for binary classification.

        :param mdl: object type that implements the "fit" and "predict" methods;
            An object of that type which is cloned for each validation.
        :param title: (string, optional): Title of the generated plot. Defaults to "Lift Curve".
        :param figsize: (2-tuple, optional): Tuple denoting figure size of the plot e.g. (6, 6). Defaults to ``None``.
        :param title_fontsize: (string or int, optional): Matplotlib-style fontsizes. Use e.g. "small", "medium",
            "large" or integer-values. Defaults to "large".
        :param text_fontsize: (string or int, optional): Matplotlib-style fontsizes. Use e.g. "small", "medium",
            "large" or integer-values. Defaults to "medium".
        :return: ax (:class:`matplotlib.axes.Axes`): The axes on which the plot was drawn.
        """
        import matplotlib.pyplot as plt
        from numpy import array, unique

        mdl, mdl_id, _, X_test, _, y_test = self.split_train(mdl)

        y_true = array(y_test)
        try:
            y_probas = mdl.predict_proba(X_test)
            y_probas = array(y_probas)
            prob_pos0 = y_probas[:, 0]
            prob_pos1 = y_probas[:, 1]
        except:
            prob_pos = mdl.decision_function(X_test)
            prob_pos1 = (prob_pos - prob_pos.min()) / (prob_pos.max() - prob_pos.min())
            prob_pos0 = (prob_pos.max() - prob_pos) / (prob_pos.max() - prob_pos.min())

        classes = unique(y_true)
        if len(classes) != 2:
            raise ValueError(
                "Cannot calculate Lift Curve for data with "
                "{} category/ies".format(len(classes))
            )

        # Compute Cumulative Gain Curves
        percentages, gains1 = self.cumulative_gain_curve(y_true, prob_pos0, classes[0])
        percentages, gains2 = self.cumulative_gain_curve(y_true, prob_pos1, classes[1])

        percentages = percentages[1:]
        gains1 = gains1[1:]
        gains2 = gains2[1:]

        gains1 = gains1 / percentages
        gains2 = gains2 / percentages

        fig, ax = plt.subplots(1, 1, figsize=figsize)

        ax.set_title(title, fontsize=title_fontsize)

        ax.plot(percentages, gains1, lw=3, label="Class {}".format(classes[0]))
        ax.plot(percentages, gains2, lw=3, label="Class {}".format(classes[1]))

        ax.plot([0, 1], [1, 1], "k--", lw=2, label="Baseline")

        ax.set_xlabel("Percentage of sample", fontsize=text_fontsize)
        ax.set_ylabel("Lift", fontsize=text_fontsize)
        ax.tick_params(labelsize=text_fontsize)
        ax.grid(True)
        ax.legend(loc="lower right", fontsize=text_fontsize)

        from pickle import dumps

        pckl = dumps(fig)
        Plots.create(model_id=mdl_id, title="lift curve", plot=pckl)

        return ax

    def heatmap(
            self,
            corr_df=None,
            sort_by=None,
            ascending=False,
            font_size=3,
            cmap="gnuplot2",
            idx_col="feature",
            ignore=(),
            figsize=(12, 16)
    ):
        """
        Plots a heatmap from the values of the dataframe `corr_df`

        :param corr_df: value container
        :param idx_col: the column whose values will be used as index
        :param sort_by: dataframe will be sorted descending by values of this column.

            If None, the first column is used
        :param font_size: font size, defalut 3
        :param cmap: color mapping. Must be one of the followings

            'viridis', 'plasma', 'inferno', 'magma', 'cividis', 'Greys', 'Purples',

            'Blues', 'Greens', 'Oranges', 'Reds', 'YlOrBr', 'YlOrRd', 'OrRd', 'PuRd',

            'RdPu', 'BuPu', 'GnBu', 'PuBu', 'YlGnBu', 'PuBuGn', 'BuGn', 'YlGn',

            'binary', 'gist_yarg', 'gist_gray', 'gray', 'bone', 'pink', 'spring',

            'summer', 'autumn', 'winter', 'cool', 'Wistia', 'hot', 'afmhot',

            'gist_heat', 'copper', 'PiYG', 'PRGn', 'BrBG', 'PuOr', 'RdGy', 'RdBu',

            'RdYlBu', 'RdYlGn', 'Spectral', 'coolwarm', 'bwr', 'seismic', 'twilight',

            'twilight_shifted', 'hsv', 'Pastel1', 'Pastel2', 'Paired', 'Accent',

            'Dark2', 'Set1', 'Set2', 'Set3', 'tab10', 'tab20', 'tab20b', 'tab20c',

            'flag', 'prism', 'ocean', 'gist_earth', 'terrain', 'gist_stern', 'gnuplot',

            'gnuplot2', 'CMRmap', 'cubehelix', 'brg', 'gist_rainbow', 'rainbow',

            'jet', 'nipy_spectral', 'gist_ncar'
        :return: matplotlib pyplot instance
        """
        import matplotlib.pyplot as plt
        from numpy import arange, amin, amax
        from pandas import read_sql

        plt.figure(figsize=figsize)
        ax = plt.gca()
        idx_col = idx_col
        if corr_df is None:
            df = read_sql("SELECT * FROM weights", self.conn)
            clmns = list(df.columns)
            df = df.sort_values(
                by=clmns[0] if sort_by is None else sort_by, ascending=ascending
            )
            if idx_col is None:
                idx_col = clmns[0]
            clmns.remove(idx_col)
        else:
            df = corr_df
            clmns = list(df.columns)
            # df = df.sort_values(by=clmns[0] if sort_by is None else sort_by, ascending=ascending)
            if idx_col is not None:
                # idx_col = clmns[0]
                clmns.remove(idx_col)
        for itm in ignore:
            clmns.remove(itm)
        data = df[clmns].values
        mn, mx = amin(data), amax(data)
        im = ax.imshow(data, cmap=cmap, interpolation="bilinear")
        # ax.set_adjustable(adjustable='box', share=False)
        ax.autoscale(False)
        cbar_kw = {
            "fraction": 0.2,
            "ticks": [mn, 0.0, (mn + mx) / 2.0, mx],
            "drawedges": False,
        }
        cbar = ax.figure.colorbar(im, ax=ax, aspect=max(20, len(df)), **cbar_kw)
        cbarlabel = ""
        cbar.ax.set_ylabel(cbarlabel, rotation=-90, va="bottom")
        cbar.ax.tick_params(labelsize=font_size + 1)
        ax.set_xticks(arange(data.shape[1]))
        ax.set_yticks(arange(data.shape[0]))
        ax.set_xticklabels(clmns, fontdict={"fontsize": font_size})
        if idx_col is not None:
            ax.set_yticklabels(list(df[idx_col]), fontdict={"fontsize": font_size})
        else:
            ax.set_yticklabels(list(df.index), fontdict={"fontsize": font_size})
        # Let the horizontal axes labeling appear on top.
        ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
        # Rotate the tick labels and set their alignment.
        plt.setp(
            ax.get_xticklabels(),
            rotation=-305,
            ha="left",
            va="top",
            rotation_mode="anchor",
        )
        # Turn spines off and create white grid.
        for _, spine in ax.spines.items():
            spine.set_visible(False)
        ax.set_xticks(arange(data.shape[1] + 1) - 0.5, minor=True)
        ax.set_yticks(arange(data.shape[0] + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="w", linestyle="-", linewidth=0)
        ax.tick_params(which="minor", bottom=False, left=False)
        return plt

    def FeatureWeights(self, weights=("pearson", "variance"), **kwargs):
        """
        Calculates the requested weights and log them

        :param weights: a list of weights, a subset of {'pearson', 'variance', 'relieff',
            'surf', 'sobol', 'morris', 'delta_mmnt', 'info-gain'}
        :param kwargs: all input acceptable by ``skrebate.ReliefF``, ``skrebate.surf``,
            ``sensapprx.SensAprx``
        :return: None
        """
        from pandas import DataFrame, read_sql, to_numeric

        from .deps import require

        self.data = read_sql("SELECT * FROM data", self.conn)
        features = list(self.data.columns)
        features.remove(self.target)
        weights_df = read_sql("SELECT * FROM weights", self.conn)
        if len(weights_df) == 0:
            weights_df = DataFrame({"feature": features})
        X = self.data[features].values
        y = self.data[self.target].values
        n_features = kwargs.get("n_features", int(len(features) / 2))
        domain = None
        probs = None
        regressor = kwargs.get("regressor", None)
        reduce = kwargs.get("reduce", True)
        num_smpl = kwargs.get("num_smpl", 700)
        W = {"feature": features}
        for factor in weights:
            if factor == "pearson":
                Res = dict(self.data.corr(method="pearson").fillna(0)[self.target])
                W["pearson"] = [Res[v] for v in features]
            elif factor == "variance":
                Res = dict(self.data.var())
                W["variance"] = [Res[v] for v in features]
            elif factor == "relieff":
                ReliefF = require("skrebate", purpose="ReliefF feature weights").ReliefF

                n_neighbors = kwargs.get("n_neighbors", 80)
                RF = ReliefF(n_features_to_select=n_features, n_neighbors=n_neighbors)
                RF.fit(X, y)
                W["relieff"] = [
                    RF.feature_importances_[features.index(v)] for v in features
                ]
            elif factor == "surf":
                SURF = require("skrebate", purpose="SURF feature weights").SURF

                RF = SURF(n_features_to_select=n_features)
                RF.fit(X, y)
                W["surf"] = [
                    RF.feature_importances_[features.index(v)] for v in features
                ]
            elif factor == "sobol":
                from .sensapprx import SensAprx

                SF = SensAprx(
                    method="sobol",
                    domain=domain,
                    probs=probs,
                    regressor=regressor,
                    reduce=reduce,
                    num_smpl=num_smpl,
                )
                SF.fit(X, y)
                domain = SF.domain
                probs = SF.probs
                if SF.weights_ is None:
                    raise RuntimeError("Sensitivity analysis did not produce weights")
                W["sobol"] = [SF.weights_[features.index(v)] for v in features]
            elif factor == "morris":
                from .sensapprx import SensAprx

                SF = SensAprx(
                    method="morris",
                    domain=domain,
                    probs=probs,
                    regressor=regressor,
                    reduce=reduce,
                    num_smpl=num_smpl,
                )
                SF.fit(X, y)
                domain = SF.domain
                probs = SF.probs
                if SF.weights_ is None:
                    raise RuntimeError("Sensitivity analysis did not produce weights")
                W["morris"] = [SF.weights_[features.index(v)] for v in features]
            elif factor == "delta-mmnt":
                from .sensapprx import SensAprx

                SF = SensAprx(
                    method="delta-mmnt",
                    domain=domain,
                    probs=probs,
                    regressor=regressor,
                    reduce=reduce,
                    num_smpl=num_smpl,
                )
                SF.fit(X, y)
                domain = SF.domain
                probs = SF.probs
                if SF.weights_ is None:
                    raise RuntimeError("Sensitivity analysis did not produce weights")
                W["delta_mmnt"] = [SF.weights_[features.index(v)] for v in features]
            elif factor == "info-gain":
                from sklearn.feature_selection import mutual_info_classif

                Res = mutual_info_classif(X, y, discrete_features=True)
                W["info_gain"] = [Res[features.index(v)] for v in features]
        new_w_df = DataFrame(W)
        merged = weights_df.merge(new_w_df, on="feature")
        for column in merged.columns:
            if column != "feature":
                merged[column] = to_numeric(merged[column], errors="coerce").fillna(0.0)
        merged.to_sql("weights", self.conn, if_exists="replace", index=False)
        return merged

    def PersistWeights(self, weights, features=None):
        """Merge externally computed feature weights into the ``weights`` table.

        ``FeatureWeights`` computes and stores weights in one go, but it reads an
        unpartitioned ``data`` table that API-registered tasks do not have. This
        entry point accepts weights that were computed elsewhere (for example by
        the control plane after a ``SensAprx`` run on a registered partition) and
        merges them into the same table, so ``RetrieveWeights``, ``TopFeatures``
        and ``mltrack.heatmap`` see them.

        :param weights: mapping ``{column name: sequence of values per feature}``
        :param features: feature names in the same order as each value sequence;
            required when the table is still empty
        :return: the merged :class:`pandas.DataFrame` now stored in the database
        """
        from pandas import DataFrame, read_sql, to_numeric

        if not weights:
            raise ValueError("weights must contain at least one column")
        existing = read_sql("SELECT * FROM weights", self.conn)
        if features is None:
            if len(existing) == 0:
                raise ValueError("features are required when the weights table is empty")
            feature_list = [str(value) for value in existing["feature"]]
        else:
            feature_list = [str(value) for value in features]
            if len(set(feature_list)) != len(feature_list):
                raise ValueError("features must be unique")

        frame = DataFrame({"feature": feature_list})
        for column, values in weights.items():
            series = list(values)
            if len(series) != len(feature_list):
                raise ValueError(
                    "weight column %r has %d values for %d features"
                    % (column, len(series), len(feature_list))
                )
            frame[str(column)] = series

        if len(existing) == 0:
            merged = frame
        else:
            # Outer merge keeps rows from weightings computed on a different
            # feature set (e.g. an earlier run before a column was dropped).
            merged = existing.merge(frame, on="feature", how="outer")
        for column in merged.columns:
            if column != "feature":
                merged[column] = to_numeric(merged[column], errors="coerce").fillna(0.0)
        merged.to_sql("weights", self.conn, if_exists="replace", index=False)
        self.conn.commit()
        return merged

    def RetrieveWeights(self):
        """
        Obtains the previously calculated weights for features and returns the corresponding DataFrame.
        :return: A DataFrame containing all of previously calculated feature wights.
        """
        from pandas import read_sql
        weights_df = read_sql("SELECT * FROM weights", self.conn)
        return weights_df

    def TopFeatures(self, num=10):
        """
        Returns `num` of top features in the data based on calculated weights

        :param num: number of top features to return
        :return: an OrderedDict of top features
        """
        from pandas import read_sql
        from collections import OrderedDict

        weights_df = read_sql("SELECT * FROM weights", self.conn)
        weights = list(weights_df.columns)
        weights.remove("feature")
        fields = {}
        for w in weights:
            weights_df.sort_values(by=w, ascending=False, inplace=True)
            if w == "pearson":
                feat = list(weights_df["feature"])
                candids = set(feat[:num]).union(feat[-num:])
            else:
                feat = list(weights_df["feature"])
                candids = set(feat[:num])
            for fld in candids:
                if fld in fields:
                    fields[fld] += 1
                else:
                    fields[fld] = 1
        return OrderedDict(sorted(fields.items(), key=lambda t: t[1], reverse=True))

    def Stats(self):
        df = self.get_dataframe()[self.target]
        return dict(df.describe())

    update_metadata = UpdateMetadata
    get_metadata = GetMetadata
    set_cv = SetCV
    get_cv_spec = GetCVSpec
    update_task = UpdateTask
    update_model = UpdateModel
    register_data = RegisterData
    log_model = LogModel
    log_metrics = LogMetrics
    load_model = LoadModel
    get_best = getBest
    all_tasks = allTasks
    all_models = allModels
    all_preserved = allPreserved
    preserve_model = PreserveModel
    recover_model = RecoverModel
    all_plots = allPlots
    load_plot = LoadPlot
    feature_weights = FeatureWeights
    persist_weights = PersistWeights
    retrieve_weights = RetrieveWeights
    top_features = TopFeatures
    stats = Stats
