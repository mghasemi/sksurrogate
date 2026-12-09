"""
Optimized Pipeline Detector
===============================

"""
import logging
import math

from sklearn.base import BaseEstimator, TransformerMixin
from typing import Any

from ._logutil import emit, get_logger
from .deps import require

logger = get_logger(__name__)


class _DefaultScoring:
    def __repr__(self):
        return "default"


_DEFAULT_SCORING = _DefaultScoring()


def _supports(estimator, method):
    """Return True when ``method`` can actually be called on ``estimator``.

    ``hasattr`` alone is not enough for scikit-learn's ``SVC``: it always exposes
    ``predict_proba`` but raises ``AttributeError`` unless ``probability=True``.
    A stacking step that asked for probabilities therefore failed inside every
    fold instead of degrading to the ``decision``/``res`` features it can supply.
    """
    if not hasattr(estimator, method):
        return False
    if method == "predict_proba" and getattr(estimator, "probability", None) is False:
        return False
    return True


def _stacking_kinds(options):
    """Whether ``options`` ask for any out-of-fold feature at all.

    When every kind is false the ``StackingEstimator`` wrapper degenerates to
    ``transform(X) == X``; the caller skips it rather than paying a fit whose
    output nothing consumes.
    """
    return any(bool(options.get(name)) for name in ("probs", "decision", "res"))


class StackingEstimator(BaseEstimator, TransformerMixin):
    """
    Meta-transformer for adding predictions and/or class probabilities as synthetic feature(s).

    Cost note: every enabled feature kind generates out-of-fold predictions, so a
    stacked step costs ``1 + cv * (#enabled kinds)`` base-estimator fits, and each
    of those sits inside the outer cross-validation. A three-step sequence under
    5-fold CV with the defaults therefore fits its base estimators in the hundreds
    of times per candidate; disable ``probs``/``decision`` for expensive kernels.

    :param estimator: object with fit, predict, and predict_proba methods. The estimator to generate
        synthetic features from.
    :param res: True (default), stacks the final result of estimator
    :param probs: True (default), stacks probabilities calculated by estimator
    :param decision: True (default), stacks the result of decision function of the estimator
    :param cv: cross-validation splitter used to create out-of-fold training features; default=5
    :param n_jobs: number of parallel jobs used for out-of-fold predictions; default=None
    """

    def __init__(self, estimator, res=True, probs=True, decision=True, cv=5, n_jobs=None):

        self.estimator = estimator
        self.res = res
        self.probs = probs
        self.decision = decision
        self.cv = cv
        self.n_jobs = n_jobs

    def fit(self, X, y=None, **fit_params):
        """
        Fit the StackingEstimator meta-transformer.

        With ``res``/``probs``/``decision`` all false there is no synthetic
        feature to produce, so :meth:`transform` returns ``X`` unchanged and the
        wrapped estimator's predictions are never consulted. In that case the
        estimator is **not** fitted at all: fitting it would be a wasted model fit
        inside every outer fold for output nothing consumes. The step stays in the
        pipeline (a plain estimator cannot be an intermediate step) and is a
        pass-through.

        :param X: array-like of shape (n_samples, n_features). The training input samples.
        :param y: array-like, shape (n_samples,). The target values (integers that correspond to classes
            in classification, real numbers in regression).
        :param fit_params: Other estimator-specific parameters.
        :return: self, object. Returns a copy of the estimator
        """
        if not _stacking_kinds({"probs": self.probs, "decision": self.decision, "res": self.res}):
            return self
        self.estimator.fit(X, y, **fit_params)
        return self

    def transform(self, X):
        """
        Transform data by adding two synthetic feature(s).

        :param X: numpy ndarray, {n_samples, n_components}. New data, where n_samples is the number of
            samples and n_components is the number of components.
        :return: X_transformed: array-like, shape (n_samples, n_features + 1) or
            (n_samples, n_features + 1 + n_classes) for classifier with predict_proba attribute;
            The transformed feature set.
        """
        import numpy as np
        from sklearn.utils import check_array

        X = check_array(X)
        features = [X]
        # add class probabilities as a synthetic feature
        if self.probs and _supports(self.estimator, "predict_proba"):
            features.append(self.estimator.predict_proba(X))

        # add class decision_function as a synthetic feature
        if self.decision and _supports(self.estimator, "decision_function"):
            features.append(np.reshape(self.estimator.decision_function(X), (-1, 1)))

        # add class prediction as a synthetic feature
        if self.res:
            features.append(np.reshape(self.estimator.predict(X), (-1, 1)))

        return np.hstack(features)

    def fit_transform(self, X, y=None, **fit_params):
        """Fit the estimator and return leakage-safe out-of-fold features.

        During pipeline training, predictions are generated by cloned estimators
        on folds that did not contain each sample. The wrapped estimator is then
        fitted on all training data for use by :meth:`transform` on later data.

        The internal fold count is clamped to what the training block can supply:
        a nested evaluation leaves small outer/inner blocks, and ``cross_val_predict``
        would otherwise fail with "Cannot have number of splits n_splits=5 greater
        than the number of samples" before the outer fold could be scored.
        """
        import numpy as np
        from sklearn.base import clone, is_classifier
        from sklearn.model_selection import cross_val_predict

        cv = self.cv
        if isinstance(cv, int) and len(X) > 2:
            rows = len(X) - 1
            if is_classifier(self.estimator) and y is not None:
                counts = np.unique(np.asarray(y), return_counts=True)[1]
                rows = min(int(rows), int(counts.min()))
            cv = max(2, min(cv, rows)) if rows >= 2 else None
        elif isinstance(cv, int):
            cv = None
        if y is None or self.cv is None or cv is None:
            return self.fit(X, y, **fit_params).transform(X)

        predictions = {}
        if self.probs and _supports(self.estimator, "predict_proba"):
            predictions["probs"] = cross_val_predict(
                clone(self.estimator),
                X,
                y,
                cv=cv,
                method="predict_proba",
                n_jobs=self.n_jobs,
            )
        if self.decision and _supports(self.estimator, "decision_function"):
            predictions["decision"] = cross_val_predict(
                clone(self.estimator),
                X,
                y,
                cv=cv,
                method="decision_function",
                n_jobs=self.n_jobs,
            )
        if self.res:
            predictions["res"] = cross_val_predict(
                clone(self.estimator),
                X,
                y,
                cv=cv,
                method="predict",
                n_jobs=self.n_jobs,
            )

        self.fit(X, y, **fit_params)
        features = [np.asarray(X)]
        if self.probs and "probs" in predictions:
            features.append(predictions["probs"])
        if self.decision and "decision" in predictions:
            decision = np.asarray(predictions["decision"])
            features.append(np.reshape(decision, (-1, 1)) if decision.ndim == 1 else decision)
        if self.res:
            result = np.asarray(predictions["res"])
            features.append(np.reshape(result, (-1, 1)))
        return np.hstack(features)


class Words(object):
    """
    This class takes a set as alphabet and generates words of a given length accordingly.
    A `Words` instant accepts the following parameters:

    :param letters: is a set of letters (symbols) to make up the words
    :param last: a subset of `letters` that are allowed to appear at the end of a word
    :param first: a set of words that can only appear at the beginning of a word
    :param repeat: whether consecutive occurrence of a letter is allowed
    """

    def __init__(self, letters, last=None, first=None, repeat=False):
        self.letters = letters
        self.last = last
        self.first = first
        self.words = []
        self.repeat = repeat

    def _check_cons_repeat(self, o):
        lng = len(o)
        for i in range(1, lng):
            if self.repeat:
                return True
            if o[i - 1] == o[i]:
                return False
        return True

    def _check_mid_first(self, o):
        if (self.first is None) or (self.first == []):
            return True
        n_ = len(o)
        for i in range(1, n_):
            if o[i] in self.first:
                return False
        return True

    def Generate(self, l):
        """
        Generates the set of legitimate words of length `l`

        :param l: int, the length of words
        :return: set of all legitimate words of length `l`
        """
        from itertools import product

        words = []
        for o in product(self.letters, repeat=l):
            if self.last is not None:
                if o[-1] in self.last:
                    if self._check_cons_repeat(o) and self._check_mid_first(o):
                        words.append(o)
            else:
                if self._check_cons_repeat(o) and self._check_mid_first(o):
                    words.append(o)
        return words


try:
    from .structsearch import Real, Integer, Categorical, HDReal
except ModuleNotFoundError:
    Real = lambda a, b: None
    Integer = lambda a, b: None
    Categorical = lambda a: None
    HDReal = lambda a, b: None
except ImportError:
    Real = lambda a, b: None
    Integer = lambda a, b: None
    Categorical = lambda a: None
    HDReal = lambda a, b: None

default_config = {
        # Classifiers
        "sklearn.naive_bayes.BernoulliNB": {
            "alpha": Real(10.0e-5, 100.0),
            "fit_prior": Categorical([True, False]),
        },
        "sklearn.naive_bayes.GaussianNB": {"var_smoothing": Real(1.0e-9, 2.0e-1)},
        "sklearn.tree.DecisionTreeClassifier": {
            "criterion": Categorical(["gini", "entropy"]),
            "splitter": Categorical(["best", "random"]),
            "min_samples_split": Integer(2, 10),
            "min_samples_leaf": Integer(1, 10),
            "class_weight": HDReal((1.0e-5, 1.0e-5), (20.0, 20.0)),
        },
        "sklearn.linear_model.LogisticRegression": {
            # sklearn >= 1.8: 'penalty' is deprecated (removed in 1.10); L1/L2
            # are now selected via l1_ratio, which constrains the solver
            # (L1 needs liblinear/saga). The invalid (lbfgs, l1) cell is never
            # evaluated: SurrogateRandomCV._pin_penalty_solver sets liblinear
            # next to every l1_ratio=1 candidate whose solver is a default.
            "solver": Categorical(["lbfgs", "liblinear"]),
            "l1_ratio": Categorical([0.0, 1.0]),
            "C": Real(1.0e-6, 10.0),
            "class_weight": HDReal((1.0e-5, 1.0e-5), (20.0, 20.0))
            # 'dual': Categorical([True, False])
        },
        "sklearn.svm.SVC": {
            "C": Real(1e-6, 20.0),
            "gamma": Real(1e-6, 10.0),
            "tol": Real(1e-6, 10.0),
            "class_weight": HDReal((1.0e-5, 1.0e-5), (20.0, 20.0)),
        },
        "sklearn.ensemble.RandomForestClassifier": {
            "n_estimators": Integer(10, 200),
            "criterion": Categorical(["gini", "entropy"]),
            "min_samples_split": Integer(2, 10),
            "min_samples_leaf": Integer(1, 10),
            "class_weight": HDReal((1.0e-5, 1.0e-5), (20.0, 20.0)),
        },
        "sklearn.ensemble.GradientBoostingClassifier": {
            "loss": Categorical(["log_loss", "exponential"]),
            "learning_rate": Real(1.0e-6, 1.0 - 1.0e-6),
            "n_estimators": Integer(10, 500),
            "subsample": Real(1.0e-6, 1.0),
            "criterion": Categorical(["friedman_mse", "squared_error"]),
            # "min_samples_split": Integer(2, 20),
            # "min_samples_leaf": Integer(1, 20),
            # "min_weight_fraction_leaf": Real(0., .5),
            # "max_depth": Integer(2, 20),
            # "min_impurity_decrease": Real(0., 10.),
            # "min_impurity_split": Real(0., 10.),
            # "max_features": Categorical(['auto', 'sqrt', 'log2', None]),
            "tol": Real(1.0e-6, 0.1),
        },
        "lightgbm.LGBMClassifier": {
            "boosting_type": Categorical(["gbdt", "dart", "goss", "rf"]),
            "num_leaves": Integer(2, 100),
            "learning_rate": Real(1.0e-7, 1.0 - 1.0e-6),
            "n_estimators": Integer(5, 250),
            "min_split_gain": Real(0.0, 1.0),
            # "min_child_weight": Real(1.e-6, 1.),
            # "min_child_samples": Integer(5, 200),
            "subsample": Real(1.0e-6, 1.0),
            # "subsample_freq": Integer(0, 10),
            # "colsample_bytree": Real(1.e-5, 1.),
            # "class_weight": HDReal((1.e-5, 1.e-5), (20., 20.)),
            # "reg_alpha": Real(0., 10.),
            # "reg_lambda": Real(0., 10.),
            "importance_type": Categorical(["split", "gain"]),
        },
        "xgboost.XGBClassifier": {
            "n_estimators": Integer(50, 400),
            "max_depth": Integer(2, 20),
            "max_leaves": Integer(0, 200),
            "learning_rate": Real(1.0e-5, 1.0),
            "objective": Categorical(
                ["binary:logistic", "binary:logitraw", "binary:hinge"]
            ),
            "booster": Categorical(["gbtree", "gblinear", "dart"]),
            "gamma": Real(0.0, 100.0),
            # 'min_child_weight': Real(0., 100.),
            # 'max_delta_step': Real(0., 100.),
            "subsample": Real(1.0e-6, 1.0),
            # 'colsample_bytree': Real(1.e-6, 1.),
            # 'colsample_bylevel': Real(1.e-6, 1.),
            # 'reg_alpha': Real(0., 10.),
            # 'reg_lambda': Real(0., 10.),
            # 'scale_pos_weight': Real(1.e-5, 1.e3),
            # 'base_score': Real(1.e-5, .9999)
        },
        # 'sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis': {
        #    'tol': Real(1.e-5, 2.)
        # },
        # Feature Selectors
        "sklearn.feature_selection.VarianceThreshold": {"threshold": Real(0.0, 0.3)},
        "sklearn.decomposition.PCA": {
            # 'svd_solver': Categorical(['randomized']),
            "iterated_power": Integer(1, 11),
            "n_components": Integer(2, 30),
        },
        "sklearn.decomposition.TruncatedSVD": {
            "n_components": Integer(2, 30),
            "algorithm": Categorical(["randomized", "arpack"]),
        },
        # Preprocesssors
        "sklearn.preprocessing.StandardScaler": {
            "with_mean": Categorical([True, False]),
            "with_std": Categorical([True, False]),
        },
        "sklearn.preprocessing.Normalizer": {"norm": Categorical(["l1", "l2", "max"])},
        # Transformers
        # 'sklearn.preprocessing.PowerTransformer': {
        #    'method': Categorical(['yeo-johnson', 'box-cox']),
        #    'standardize': Categorical([True, False])
        # },
        "sklearn.kernel_approximation.Nystroem": {
            "kernel": Categorical(["rbf", "poly", "sigmoid"]),
            "gamma": Real(1.0e-2, 10.0),
            "n_components": Integer(10, 100),
        },
        "sklearn.kernel_approximation.RBFSampler": {
            "gamma": Real(1.0e-3, 10.0),
            "n_components": Integer(10, 100),
        },
        "sklearn.kernel_approximation.AdditiveChi2Sampler": {"sample_steps": Integer(1, 3)},
        "sklearn.kernel_approximation.SkewedChi2Sampler": {
            "skewedness": Real(0.1, 5.0),
            "n_components": Integer(10, 100),
        },
        # Sensitivity Analysis
        "SKSurrogate.SensAprx": {
            "n_features_to_select": Integer(2, 30),
            "method": Categorical(["sobol", "morris", "delta-mmnt"]),
            # 'regressor': Categorical([None, regressor])
        },
        # Manifold Learning
        # 'sklearn.manifold.Isomap': {
        #    'n_neighbors': Integer(2, 12),
        #    'n_components': Integer(1, 10),
        # },
        # 'sklearn.manifold.LocallyLinearEmbedding': {
        #    'n_neighbors': Integer(2, 12),
        #    'n_components': Integer(1, 10),
        #    'reg ': Real(1.e-5, .2),
        #    'method': Categorical(['standard', 'ltsa'])
        # },
        # 'sklearn.manifold.MDS': {
        #    'n_components': Integer(1, 10),
        #    'n_init': Integer(2, 8),
        # },
        # 'sklearn.manifold.SpectralEmbedding': {
        #    'n_components': Integer(1, 10),
        #    'affinity': Categorical(['nearest_neighbors', 'rbf', 'precomputed'])
        # },
        # 'sklearn.manifold.TSNE': {
        #    'n_components': Integer(1, 10),
        #    'perplexity': Real(5., 50.),
        #    'early_exaggeration': Real(5., 25.),
        #    'learning_rate ': Real(10., 500.)
        # },
        # Sampler
        "imblearn.over_sampling.SMOTE": {"k_neighbors": Integer(3, 10)},
    }


#: Canonical parameter specs for the bounded task presets, in plain JSON shape
#: (``real`` / ``integer`` / ``categorical``). Single source of truth: both the
#: search space that ``AML(preset=...)`` actually searches (:func:`_preset_config`)
#: and the API's ``/api/experiments/presets`` payload — which pre-fills the
#: Experiments page's Advanced "Search space" editor for a regression task — are
#: derived from this table, so they cannot drift apart.
PRESET_PARAM_SPECS = {
    "n_estimators": {"type": "integer", "low": 50, "high": 150},
    "min_samples_leaf": {"type": "integer", "low": 1, "high": 10},
    "max_features": {"type": "categorical", "items": ["sqrt", "log2", None]},
}

#: Ensemble family names shared by the task presets (see :func:`_preset_config`).
PRESET_ESTIMATOR_NAMES = ("RandomForest", "ExtraTrees")


def _spec_to_search(spec):
    """Convert one entry of :data:`PRESET_PARAM_SPECS` into a search object."""
    if spec["type"] == "integer":
        return Integer(int(spec["low"]), int(spec["high"]))
    if spec["type"] == "categorical":
        return Categorical(list(spec["items"]))
    # "real" (unused by the presets today, kept for table completeness)
    low = None if spec.get("low") is None else float(spec["low"])
    high = None if spec.get("high") is None else float(spec["high"])
    return Real(low, high)


def _preset_config(preset):
    """Build a bounded task-specific search space using only scikit-learn."""
    estimator_suffix = "Classifier" if preset == "classification" else "Regressor"
    config = {}
    for estimator_name in PRESET_ESTIMATOR_NAMES:
        estimator = "sklearn.ensemble.%s%s" % (estimator_name, estimator_suffix)
        config[estimator] = {name: _spec_to_search(spec) for name, spec in PRESET_PARAM_SPECS.items()}
    return config


def _default_surrogates():
    """Single Gaussian-Process surrogate, matching the Experiments default.

    Used when no surrogate family is supplied (``surrogates=None``): EOA and
    exhaustive pipeline searches then optimize every candidate with this one
    surrogate instead of a fixed pairwise family.
    """
    from .surrogate_family import build_surrogate

    return build_surrogate("gpr", 30, "BoxSample")


def _preset_surrogates():
    """Backwards-compatible alias of :func:`_default_surrogates` for presets."""
    return _default_surrogates()


class AML(BaseEstimator):
    """
    A class that accepts a nested dictionary with machine learning libraries as its keys
    and a dictionary of their parameters and their ranges as value of each key and finds
    an optimum combination based on training data.

    :param config: A dictionary whose keys are scikit-learn-style objects (as strings) and its corresponding
        values are dictionaries of the parameters and their acceptable ranges/values. Mutually exclusive with
        ``preset``.
    :param preset: Optional ``"classification"`` or ``"regression"`` search preset. Presets use only
        scikit-learn estimators, one-estimator pipelines, and at most 20 evaluations per candidate by default.
        For pandas DataFrames with ``cat_cols=None``, preprocessing is fitted within each CV fold.
    :param length: Maximum number of objects in generated pipelines; defaults to 5 for the legacy
        configuration and 1 for task-specific presets
    :param scoring: Scoring method to optimize. Defaults to accuracy for classification, negative RMSE for
        regression presets, and accuracy for the legacy default configuration.
    :param cat_cols: default=None; Categorical column names for DataFrames or
        indices for array-like inputs. When set, one-hot encoding is fitted as
        part of each candidate pipeline, within each CV training fold; fitted
        models accept the original unencoded input. Mutually exclusive with
        ``frame_native``: the automatic one-hot would run *before* the selected
        encoder and leave it nothing to encode.
    :param frame_native: default=None; the "raw frame" contract. A collection of
        component FQNs (or a predicate ``fqn -> bool``) allowed as the **first**
        pipeline step when the caller has suppressed ``cat_cols``. Every candidate
        whose first step is outside the set is rejected before a fold runs and is
        recorded in ``evaluation_history_`` with ``status="invalid"`` so the search
        explains itself. Used by the control plane's ``"frame": "raw"`` search-space
        directive; see :data:`SKSurrogate.frame_native.FRAME_NATIVE_COMPONENTS`.
    :param surrogates: default=None; A list of 4-tuples determining surrogates. The first entity of each tuple is
        a scikit-learn regressor and the
        2nd entity is the number of iterations that this surrogate needs to be estimated and optimized.
        The 3rd is the sampling strategy and the
        4th is the `scipy.optimize` solver
    :param min_random_evals: default=15; Number of randomly sampled initial values for hyper parameters
    :param cv: default=3; The cross-validation method. Integer values use
        stratified folds for classification and regular folds for regression.
    :param check_point: default='./'; The path where the optimization results will be stored
    :param stack_res: default=True; `StackingEstimator`s `res`
    :param stack_probs: default=True; `StackingEstimator`s `probs`
    :param stack_decision: default=True; `StackingEstimator`s `decision`
    :param stack_cv: default=5; cross-validation splitter used to build the out-of-fold
        features of the automatic `StackingEstimator` wrappers
    :param resume: default=False; when True, each surrogate search resumes from its checkpoint in
        ``check_point`` (only appropriate for the same data and configuration); otherwise every ``fit``
        starts fresh and overwrites the checkpoint
    :param stacking: default=None; optional dict (keys ``res``, ``probs``, ``decision``, ``cv``, ``n_jobs``)
        that overrides the individual ``stack_*`` arguments
    :param stack_n_jobs: default=None; parallel jobs used for those out-of-fold predictions
    :param verbose: default=1; Level of output details
    :param n_jobs: int, default=-1; number of processes to run in parallel
    :param cpu_limit: Optional maximum CPU parallelism to respect for each surrogate search.
    :param memory_limit: Optional memory limit descriptor carried in the summary metadata.
    :param random_state: Optional seed for the default CV and evolutionary search.
    :param time_limit: Optional wall-clock limit in seconds for each surrogate search.
    :param max_evals: Optional maximum objective evaluations for each surrogate search.
    :param forbidden: Iterable of forbidden parameter rules forwarded to every
        ``SurrogateRandomCV`` (dicts mapping param name -> disallowed value, or callables).
        Parameter names may be bare API-level names (e.g. ``l1_ratio``); each rule is
        applied against every pipeline step that declares the named parameter, and a
        candidate is rejected when any of its steps matches. A list value means "any of
        these values".
    :param conditional: Mapping of param name -> rule describing when the parameter is active;
        inactive parameters are dropped from each candidate before evaluation. Rules follow
        the same bare-name convention as ``forbidden`` (a list value means "any of these
        values").
    :param callbacks: default=None; a callable or iterable of callables forwarded to every
        ``SurrogateRandomCV`` stage, receiving one event dictionary per evaluated candidate
        (the trial record plus zero-based ``trial`` and ``phase``). A raising callback is
        logged and skipped. See :doc:`telemetry`.
    """

    def __init__(
            self,
            config=None,
            length=None,
            scoring=_DEFAULT_SCORING,
            cat_cols=None,
            surrogates=None,
            min_random_evals=15,
            cv=None,
            check_point="./",
            stack_res=True,
            stack_probs=True,
            stack_decision=True,
            stack_cv=5,
            stack_n_jobs=None,
            stacking=None,
            verbose=1,
            n_jobs=-1,
            random_state=None,
            time_limit=None,
            fit_timeout=None,
            max_evals=None,
            cpu_limit=None,
            memory_limit=None,
            forbidden=(),
            conditional=(),
            preset=None,
            resume=False,
            callbacks=None,
            stop_check=None,
            frame_native=None,
    ):
        from collections import OrderedDict

        if preset not in (None, "classification", "regression"):
            raise ValueError("preset must be None, 'classification', or 'regression'")
        if preset is not None and config is not None:
            raise ValueError("config and preset are mutually exclusive")
        self.preset = preset
        self._uses_preset_scoring = scoring is _DEFAULT_SCORING
        if preset is None:
            self.config: dict = default_config if config is None else config
        else:
            self.config = _preset_config(preset)
        self.config_types = {}
        self.couldBlast = []
        self.couldBfirst = []
        self.feature_selector = set()
        self.known_feature_selectors = {
            "sklearn.decomposition.FactorAnalysis",
            "sklearn.decomposition.FastICA",
            "sklearn.decomposition.IncrementalPCA",
            "sklearn.decomposition.KernelPCA",
            "sklearn.decomposition.LatentDirichletAllocation",
            "sklearn.decomposition.MiniBatchDictionaryLearning",
            "sklearn.decomposition.MiniBatchSparsePCA",
            "sklearn.decomposition.NMF",
            "sklearn.decomposition.PCA",
            "sklearn.decomposition.SparsePCA",
            "sklearn.decomposition.TruncatedSVD",
            "sklearn.feature_selection.VarianceThreshold",
            "sklearn.manifold.LocallyLinearEmbedding",
            "sklearn.manifold.Isomap",
            "sklearn.manifold.MDS",
            "sklearn.manifold.SpectralEmbedding",
            "sklearn.manifold.TSNE",
            "SKSurrogate.SensAprx",
            "skrebate.ReliefF",
            "skrebate.SURF",
            "skrebate.SURFstar",
            "skrebate.MultiSURF",
            "skrebate.MultiSURFstar",
            "skrebate.TuRF",
        }
        self.letters = self.config_types.keys()
        self._uses_default_length = length is None
        self.length = length if length is not None else (1 if preset is not None else 5)
        if scoring is _DEFAULT_SCORING:
            self.scoring = (
                "neg_root_mean_squared_error"
                if preset == "regression"
                else "accuracy"
            )
        else:
            self.scoring = scoring
        # Reject a directionless scorer at construction, not as a per-candidate
        # failure half way through the search.
        from .structsearch import check_scoring_direction

        check_scoring_direction(self.scoring)
        self.cat_cols = cat_cols
        self.frame_native = frame_native
        if frame_native is not None:
            # The raw-frame contract only has meaning when the automatic encoder
            # is off and the search space itself supplies the encoders. Both
            # combinations would silently do something other than what the caller
            # asked for, so refuse them at construction instead of at the first
            # fold.
            if cat_cols is not None:
                raise ValueError(
                    "frame_native requires cat_cols=None: the automatic one-hot "
                    "encoder would run before the selected frame-native step."
                )
            if preset is not None:
                raise ValueError(
                    "frame_native is not supported with preset: a preset's search "
                    "space is numeric scikit-learn estimators only."
                )
        if preset is not None and surrogates is None:
            self.surrogates = _preset_surrogates()
        else:
            self.surrogates = surrogates
        self._uses_implicit_surrogates = surrogates is None
        self.check_point = check_point
        self.min_random_evals = min_random_evals
        self.stack_res = stack_res
        self.stack_probs = stack_probs
        self.stack_decision = stack_decision
        self.stack_cv = stack_cv
        self.stack_n_jobs = stack_n_jobs
        self.stacking = stacking
        self.resume = resume
        self.callbacks = callbacks
        #: Optional ``Callable[[], bool]`` forwarded to every search stage so a
        #: job can be paused between candidate evaluations (see api/control.py).
        self.stop_check = stop_check
        self.verbose = verbose
        self.num_features_upper_bound = 2
        self.cpu_limit = cpu_limit
        self.memory_limit = memory_limit
        self.forbidden = tuple(forbidden)
        self.conditional = conditional if isinstance(conditional, dict) else dict(conditional)
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.time_limit = time_limit
        if fit_timeout is not None and float(fit_timeout) < 0:
            raise ValueError("fit_timeout must be non-negative or None")
        self.fit_timeout = float(fit_timeout) if fit_timeout else None
        self._uses_default_max_evals = max_evals is None
        self.max_evals = 20 if max_evals is None and preset is not None else max_evals
        self._apply_resource_limits()
        if cv is None:
            self.cv = 3
        elif isinstance(cv, dict):
            # Accept a JSON spec as produced by ``mltrace.cv_to_spec`` /
            # ``mltrace.GetCVSpec`` and rebuild the splitter. A raw dict has no
            # ``split`` method, so scikit-learn's ``check_cv`` would treat it as
            # an iterable of pre-computed (train, test) folds and fail with a
            # confusing "too many values to unpack" error.
            from .mltrace import build_cv

            rebuilt = build_cv(cv)
            self.cv = 3 if rebuilt is None else rebuilt
        else:
            self.cv = cv
        self.types()
        self.words = Words(self.letters, last=self.couldBlast, first=self.couldBfirst)
        self.models = OrderedDict([])
        self.evaluation_history_ = []
        self.stage_audits_history_ = []
        self.last_candidate_duration_ = None
        self.best_estimator_ = None
        self._best_sequence_ = None
        self.best_estimator_score = 0.0
        self.best_score_ = None
        self.termination_reason = None
        self.summary_ = {}

    def _stacking_options(self):
        """Stacking options: ``stack_*`` arguments overridden by the ``stacking`` dict."""
        options = {
            "res": self.stack_res,
            "probs": self.stack_probs,
            "decision": self.stack_decision,
            "cv": self.stack_cv,
            "n_jobs": self.stack_n_jobs,
        }
        extra = dict(self.stacking or {})
        unknown = sorted(set(extra) - set(options))
        if unknown:
            raise ValueError("Unknown stacking options: %s" % ", ".join(unknown))
        options.update(extra)
        self._warn_stacking_cost(options)
        return options

    def _warn_stacking_cost(self, options):
        """Warn once when stacking multiplies the cost of every candidate.

        Each stacked step pays ``1 + cv * (#enabled feature kinds)`` base fits —
        one out-of-fold prediction per kind plus a refit — and every one of those
        runs inside each outer fold. With the defaults that is 16 fits per stacked
        step, so a three-step sequence under 5-fold CV fits its base estimators in
        the hundreds of times per candidate. That product belongs in the log, not
        in a user's surprise after a single evaluation has run for an hour.
        """
        if getattr(self, "_stacking_cost_warned", False):
            return
        self._stacking_cost_warned = True
        kinds = [name for name in ("probs", "decision", "res") if options.get(name)]
        cv = options.get("cv")
        if not kinds or not isinstance(cv, int) or cv < 2:
            return
        # ``stacking`` may be None: the individual ``stack_*`` arguments default to
        # True, so stacking is on unless a caller turns it off explicitly. Gating
        # this warning on the dict would hide the cost in the most common case.
        emit(
            logging.WARNING,
            "Stacking is enabled (%s, cv=%d): each stacked step costs up to %d× a plain "
            "fit, multiplied by the outer fold count and by the number of stacked steps "
            "in the pipeline. Set stacking.probs/decision to false for expensive "
            "estimators (kernel SVC, boosting) or give the run a time budget."
            % (", ".join(kinds), cv, 1 + cv * len(kinds)),
        )

    def _apply_resource_limits(self):
        """Clamp the effective parallelism to the configured CPU budget."""
        if self.cpu_limit is None:
            return
        limit = int(self.cpu_limit)
        if limit < 1:
            raise ValueError("cpu_limit must be a positive integer")
        if self.n_jobs == -1 or self.n_jobs > limit:
            self.n_jobs = limit

    def _feature_count_upper_bound(self, X):
        import numpy as np

        values = np.asarray(X)
        upper_bound = values.shape[1]
        if self.cat_cols is not None:
            # Each encoded categorical column can contribute at most one
            # output column per input row; use shape only, not held-out values.
            upper_bound += values.shape[0] * len(self.cat_cols)
        return upper_bound

    def types(self):
        """
        Recognizes the type of each estimator to determine proper placement of each

        :return: None
        """
        from sklearn.base import is_classifier, is_regressor
        from sklearn.feature_selection import SelectorMixin

        for alg in self.config:
            if alg != "sklearn.pipeline.FeatureUnion":
                detail = alg.split(".")
                module_str = ".".join(detail[:-1])
                # Optional backends (xgboost, lightgbm, rgf, ...) are resolved
                # here; a missing one raises MissingOptionalDependency naming
                # the extra that installs it instead of a bare ImportError.
                module = require(module_str, purpose=f"the pipeline component {alg!r}")
                clss = module.__getattribute__(detail[-1])
                mdl = self._new_estimator(clss)
                if is_classifier(mdl):
                    self.config_types[alg] = "classifier"
                    self.couldBlast.append(alg)
                elif is_regressor(mdl):
                    self.config_types[alg] = "regressor"
                    self.couldBlast.append(alg)
                elif hasattr(mdl, "_estimator_type") and mdl._estimator_type == "sampler":
                    self.config_types[alg] = "sampler"
                    self.couldBfirst.append(alg)
                else:
                    self.config_types[alg] = "transformer"
                if (
                        issubclass(clss, SelectorMixin)
                        or alg in self.known_feature_selectors
                ):
                    self.feature_selector.add(alg)
            else:
                self.config_types[alg] = "transformer"

    def _frame_native_allowed(self, fqn):
        """Whether ``fqn`` may be the first step under the raw-frame contract."""
        allowed = self.frame_native
        if allowed is None:
            return True
        if callable(allowed):
            return bool(allowed(fqn))
        return fqn in allowed

    def _frame_first_step_error(self, seq):
        """The rejection reason for a candidate that violates ``frame_native``.

        Returns ``None`` when the candidate is admissible or no contract is set.
        The message names the offending step, because it is attached to the
        candidate's history record and surfaces in the job payload.
        """
        if self.frame_native is None or self._frame_native_allowed(seq[0]):
            return None
        return (
            "frame: 'raw' requires the first pipeline step to be a frame-native "
            "transformer (a categorical encoder, CategoricalImputer or "
            "MatchCategories), but %r is not one"
            % (seq[0],)
        )

    def _record_rejected_candidate(self, seq, error):
        """Record a candidate the raw-frame rule rejected before any fold ran.

        The entry mirrors a failed candidate (``score=inf``, ``rule_rejected``)
        so ``_set_best_candidate`` can explain an all-rejected search and
        ``to_audit_dict`` carries the reason. It is never added to ``models``,
        so it cannot enter ``get_top``.
        """
        self.evaluation_history_.append(
            {
                "pipeline": tuple(seq),
                "estimator": None,
                "score": float("inf"),
                "errors": [error],
                "rule_rejected": True,
                "status": "invalid",
            }
        )
        # Keep the stage-audit list index-aligned with the history.
        self.stage_audits_history_.append([])

    def _validate_sequence(self, seq):
        """
        Validates the structure of the building sequence

        :param seq: a sequence of (genes) estimators
        :return: True or False
        """
        # Check the validity of the final estimator
        if self.config_types[seq[-1]] not in ["regressor", "classifier"]:
            return False
        # The raw-frame contract: the caller suppressed the automatic one-hot, so
        # the pipeline itself must encode the frame before any numeric step.
        if self.frame_native is not None and not self._frame_native_allowed(seq[0]):
            return False
        n = len(seq) - 1
        # The second to last estimator can't be `FeatureUnion`
        if seq[n - 1] == "sklearn.pipeline.FeatureUnion":
            return False
        flag = False
        cnt = 0
        for idx in range(n):
            gene = seq[idx]
            if gene == "sklearn.pipeline.FeatureUnion":
                flag = True
            elif (
                    (gene in self.feature_selector)
                    or (self.config_types[gene] in ["regressor", "classifier"])
            ) and flag:
                cnt += 1
            elif flag and not (
                    (gene in self.feature_selector)
                    or (self.config_types[gene] in ["regressor", "classifier"])
            ):
                if cnt == 0:
                    return False
                else:
                    flag = False
                    cnt = 0
        return True

    def add_surrogate(self, estimator, itrs, sampling=None, optim="L-BFGS-B"):
        """
        Adding a regressor for surrogate optimization procedure.

        :param estimator: A scikit-learn style regressor
        :param itrs: Number of iterations the `estimator` needs to be fitted and optimized
        :param sampling: default= BoxSample; The sampling strategy (`CompactSample`, `BoxSample` or `SphereSample`)
        :param optim: default='L-BFGS-B';`scipy.optimize` solver
        :return: None
        """
        if self.surrogates is None:
            self.surrogates = []
        from .structsearch import resolve_sampling

        sampling = resolve_sampling(sampling)
        if sampling is None:
            from .structsearch import BoxSample

            sampling = BoxSample
        self.surrogates.append((estimator, itrs, sampling, optim))

    def _cast(self, n, X, y):
        """
        Evaluates and optimizes all acceptable combinations of length `n`

        :param n: The length of pipelines
        :param X: Training data. Preset DataFrames without ``cat_cols`` are
            preprocessed inside each CV fold. If ``cat_cols`` is set, pass the
            original, unencoded feature matrix.
        :param y: Observed values
        :return: None
        """
        if self.surrogates is None:
            self.surrogates = _default_surrogates()
            self.min_random_evals = 10
        surrogates = self.surrogates
        if surrogates is None:
            raise RuntimeError("No surrogate regressors are configured")
        Pop = []
        candidates = self.words.Generate(n)
        for cnddt in candidates:
            error = self._frame_first_step_error(cnddt)
            if error is not None:
                self._record_rejected_candidate(cnddt, error)
                continue
            if self._validate_sequence(cnddt):
                Pop.append(cnddt)
        for seq in Pop:
            if not self._validate_sequence(seq):
                continue
            best_mdl, best_scr = self.optimize_pipeline(seq, X, y)
            self.models[seq] = (best_mdl, best_scr)
            result = {"pipeline": seq, "estimator": best_mdl, "score": best_scr}
            if self.last_candidate_errors_:
                result["errors"] = list(self.last_candidate_errors_)
            result["rule_rejected"] = getattr(
                self, "_last_candidate_rule_rejected_", False
            )
            self.evaluation_history_.append(result)
            self.stage_audits_history_.append(list(self._last_candidate_stage_audits_))
            if self.verbose > 0:
                emit(logging.INFO, "score:%f" % -best_scr)
                emit(logging.INFO, best_mdl)

    def fit(self, X: Any, y: Any, strategy="exhaustive", **kwargs):
        """
        Generates and optimizes all legitimate pipelines. The best pipeline can be retrieved from `self.best_estimator_`

        :param X: Training data. Preset DataFrames without ``cat_cols`` are
            preprocessed inside each CV fold. If ``cat_cols`` is set, pass the
            original, unencoded feature matrix.
        :param y: Corresponding observations
        :param strategy: ``"exhaustive"`` (default: walk every admissible
            pipeline) or ``"eoa"`` (search the pipeline space genetically, the
            same as :meth:`eoa_fit`, forwarding ``kwargs`` to it).
        :return: `self`
        """
        if strategy == "eoa":
            return self.eoa_fit(X, y, **kwargs)
        if strategy != "exhaustive":
            raise ValueError("strategy must be 'exhaustive' or 'eoa'")
        if kwargs:
            raise TypeError("unexpected fit arguments for strategy='exhaustive': %s" % sorted(kwargs))
        self.models.clear()
        self.evaluation_history_.clear()
        self.stage_audits_history_.clear()
        self.last_candidate_errors_ = []
        self.termination_reason = None
        self._best_sequence_ = None
        self.summary_ = {}
        self.num_features_upper_bound = self._feature_count_upper_bound(X)
        for l in range(1, self.length + 1):
            self._cast(l, X, y)
        self._set_best_candidate()
        return self

    def _set_best_candidate(self):
        best = self.get_top(1)
        if not best:
            # Every candidate was filtered before evaluation (a frame-rule
            # rejection or a structurally invalid space). Name the recorded
            # reason when there is one; otherwise keep the historical message.
            details = "; ".join(
                dict.fromkeys(
                    str(error)
                    for item in self.evaluation_history_
                    for error in (item.get("errors") or [])
                )
            )
            message = "AML generated no candidate pipelines"
            if details:
                message += ": " + details
            raise ValueError(message)
        best_sequence, (best_estimator, best_score) = next(iter(best.items()))
        if not math.isfinite(best_score):
            failed_items = [
                item for item in self.evaluation_history_
                if not math.isfinite(item.get("score", float("inf")))
            ]
            if failed_items and all(bool(item.get("rule_rejected")) for item in failed_items):
                details = "; ".join(
                    dict.fromkeys(
                        str(error)
                        for item in failed_items
                        for error in (item.get("errors") or [])
                    )
                )
                message = "No search candidate could be fitted: every candidate was rejected."
                if details:
                    # The raw-frame rule records one reason per rejected candidate;
                    # naming it beats the generic "check the forbidden rules" text.
                    message += " " + details
                else:
                    message += (
                        " Check that the forbidden rules (and any conditional "
                        "parameters) leave at least one viable configuration."
                    )
                emit(logging.ERROR, message)
                raise ValueError(message)
            errors = next(
                (
                    item.get("errors", [])
                    for item in self.evaluation_history_
                    if item.get("pipeline") == best_sequence and item.get("errors")
                ),
                [],
            )
            detail = "; ".join(dict.fromkeys(errors))
            message = "All candidate pipelines failed to produce a finite CV score"
            if detail:
                message += ": " + detail
            emit(logging.ERROR, message)
            raise ValueError(message)
        self.best_estimator_ = best_estimator
        self.best_estimator_score = best_score
        # best_estimator_score is the minimized loss; best_score_ follows the
        # scikit-learn convention (higher is better), mirroring SurrogateRandomCV.
        self.best_score_ = -best_score
        self._best_sequence_ = best_sequence
        return best_estimator

    @staticmethod
    def _get_class(library):
        """
        Takes a string that refers to a class in an accessible module and returns the associated class

        :param library: string referring to a class
        :return: the actual class
        """
        detail = library.split(".")
        module_str = ".".join(detail[:-1])
        module = require(module_str, purpose=f"the estimator {library!r}")
        clss = module.__getattribute__(detail[-1])
        return clss

    def _new_estimator(self, estimator_class):
        """Instantiate an estimator and seed it when it exposes ``random_state``."""
        estimator = estimator_class()
        if estimator_class.__module__.startswith("lightgbm"):
            estimator.set_params(verbosity=-1)
        if self.random_state is not None and hasattr(estimator, "get_params"):
            params = estimator.get_params(deep=False)
            if "random_state" in params:
                estimator.set_params(random_state=self.random_state)
        return estimator

    def eoa_fit(self, X: Any, y: Any, **kwargs):
        """
        Applies evolutionary optimization methods to find an optimum pipeline

        :param X: Training data. Preset DataFrames without ``cat_cols`` are
            preprocessed inside each CV fold. If ``cat_cols`` is set, pass the
            original, unencoded feature matrix.
        :param y: Corresponding observations
        :param kwargs: `EOA` parameters
        :return: `self`
        """
        from .eoa import EOA

        self.models.clear()
        self.evaluation_history_.clear()
        self.stage_audits_history_.clear()
        self.termination_reason = None
        self._best_sequence_ = None
        self.summary_ = {}
        self.num_features_upper_bound = self._feature_count_upper_bound(X)
        Pop = []
        for l in range(1, self.length + 1):
            candidates = self.words.Generate(l)
            for cnddt in candidates:
                error = self._frame_first_step_error(cnddt)
                if error is not None:
                    self._record_rejected_candidate(cnddt, error)
                    continue
                if self._validate_sequence(cnddt):
                    Pop.append(cnddt)
        if not Pop:
            raise ValueError(
                "AML generated no admissible candidate pipeline for this search "
                "space%s"
                % (
                    " (frame: 'raw' requires a frame-native first step)"
                    if self.frame_native is not None
                    else ""
                )
            )

        def _eval(ppl):
            # if self.couldBfirst == []:
            #    from sklearn.pipeline import Pipeline
            # else:
            #    from imblearn.pipeline import Pipeline
            if self.surrogates is None:
                self.surrogates = _default_surrogates()
                self.min_random_evals = 10
            from collections import OrderedDict

            fitted = OrderedDict([])
            for seq in ppl:
                if self.stop_check is not None and self.stop_check():
                    from .structsearch import SearchStopped

                    raise SearchStopped("Search stopped by request")
                best_mdl, best_scr = self.optimize_pipeline(seq, X, y)
                if seq not in self.models:
                    self.models[seq] = (best_mdl, best_scr)
                    result = {
                        "pipeline": seq,
                        "estimator": best_mdl,
                        "score": best_scr,
                        "duration": getattr(self, "last_candidate_duration_", None),
                    }
                    if self.last_candidate_errors_:
                        result["errors"] = list(self.last_candidate_errors_)
                    result["rule_rejected"] = getattr(
                        self, "_last_candidate_rule_rejected_", False
                    )
                    self.evaluation_history_.append(result)
                    self.stage_audits_history_.append(list(self._last_candidate_stage_audits_))
                if self.verbose > 0:
                    emit(logging.INFO, "score:%f" % -best_scr)
                    emit(logging.INFO, best_mdl)
                fitted[seq] = -best_scr
            return fitted

        num_parents = kwargs.pop("num_parents", None)
        parent_prop_names = {"parents_prop", "parents_porp"}
        if num_parents is not None:
            # The admissible population can be smaller than the requested parent
            # count — a `frame: raw` space with one encoder and one estimator has
            # exactly one legal sequence of each useful length — and EOA refuses a
            # parent count above its population. Clamp instead of failing a search
            # the engine itself just proved admissible.
            num_parents = max(1, min(int(num_parents), len(Pop)))
            kwargs["num_parents"] = num_parents
        elif not parent_prop_names.intersection(kwargs):
            kwargs["num_parents"] = max(1, min(30, len(Pop)))
        mutation_prob = kwargs.pop("mutation_prob", 0.1)
        # Allow an explicit fit-level override; otherwise use the AML-level flag.
        resume = kwargs.pop("resume", self.resume)
        # Wall-clock budget: a fit-level override wins, else the AML-level value.
        # Without it, EOA runs until ``max_generations`` no matter how slow each
        # candidate pipeline turns out to be.
        time_limit = kwargs.pop("time_limit", self.time_limit)
        from time import monotonic

        started = monotonic()
        _eoa = EOA(
            population=Pop,
            fitness=_eval,
            mutation_prob=mutation_prob,
            term_genes=self.couldBlast,
            init_genes=self.couldBfirst,
            check_point=self.check_point,
            resume=resume,
            random_state=self.random_state,
            time_limit=time_limit,
            **kwargs
        )
        _eoa()
        self.termination_reason = getattr(_eoa, "termination_reason", None) or "completed"
        self.summary_ = {
            "termination_reason": self.termination_reason,
            "status": "completed" if self.termination_reason == "max_generations" else "terminated",
            "budget": {
                "time_limit": time_limit,
                "max_generations": getattr(_eoa, "max_generations", None),
                "max_evals": self.max_evals,
                "cpu_limit": self.cpu_limit,
                "memory_limit": self.memory_limit,
                # Generations completed and candidate pipelines evaluated: the two
                # counts that stay meaningful after the run (raw fitness calls
                # are not recoverable afterwards).
                "iterations": getattr(_eoa, "generation_num", 0),
                "evaluations": len(self.evaluation_history_),
                "elapsed_seconds": monotonic() - started,
            },
            "current_value": None,
        }
        self._set_best_candidate()
        return self

    def get_top(self, num=5):
        """
        Finds the top `n` pipelines

        :param num: Number of pipelines to be returned
        :return: An OrderedDict of top models
        """
        from collections import OrderedDict

        return OrderedDict(sorted(self.models.items(), key=lambda x: x[1][1])[:num])

    def pareto_frontier(self, score_key="score", cost_key="duration"):
        """Return the non-dominated candidates across ``evaluation_history_``.

        Scores are maximized and costs (per-candidate wall-clock duration) are
        minimized, mirroring :meth:`SurrogateRandomCV.pareto_frontier`. Entries
        missing either metric are skipped. Stored scores are the negated search
        objective, so they are flipped back to the scorer's higher-is-better
        units before dominance testing; the returned records carry that flipped
        value under ``score_key``.
        """
        from types import SimpleNamespace

        from .structsearch import SurrogateRandomCV

        records = []
        for entry in self.evaluation_history_:
            raw_score = entry.get(score_key)
            cost = entry.get(cost_key)
            if raw_score is None or cost is None:
                continue
            record = dict(entry)
            record[score_key] = -float(raw_score)
            # AML history entries carry no status; mark them complete so the
            # structsearch dominance filter (status == "complete") keeps them.
            record.setdefault("status", "complete")
            records.append(record)
        holder = SimpleNamespace(evaluation_history_=records)
        return SurrogateRandomCV.pareto_frontier(holder, score_key=score_key, cost_key=cost_key)

    def to_audit_dict(self):
        """Return a JSON-safe audit bundle describing the pipeline search.

        Schema version ``2`` of the telemetry contract (:doc:`telemetry`): one
        top-level bundle for this :class:`AML` instance whose ``candidates``
        embed, per candidate, the schema-version-1 bundles produced by each of
        its ``SurrogateRandomCV`` stages — so trial records and sampling
        provenance are carried without duplicating that contract.

        The bundle is JSON-native: ``json.dumps(aml.to_audit_dict())`` succeeds
        without a custom encoder. Fitted estimator objects stay out of the
        bundle (they remain reachable through ``evaluation_history_`` and
        ``models``), non-finite scores become ``None``, and other values that
        are not JSON-native are reduced to their string form.

        ``sampling_sources`` aggregates every stage's per-evaluation tags into
        counts, e.g. ``{"init": 4, "explore": 12, "surrogate_exploit": 20}``;
        the per-trial detail stays inside each stage bundle. Works before
        ``fit`` as well, with empty candidate lists.
        """
        from .structsearch import SurrogateRandomCV

        safe = SurrogateRandomCV._json_safe
        history = self.evaluation_history_
        stage_lists = getattr(self, "stage_audits_history_", None) or []
        candidates = []
        source_counts = {}
        total_evaluations = 0
        total_elapsed = 0.0
        for index, item in enumerate(history):
            stages = list(stage_lists[index]) if index < len(stage_lists) else []
            errors = [str(error) for error in (item.get("errors") or [])]
            candidates.append(
                {
                    "candidate": index,
                    "pipeline": safe(list(item.get("pipeline", ()))),
                    "score": safe(item.get("score")),
                    "rule_rejected": bool(item.get("rule_rejected", False)),
                    "errors": errors or None,
                    "stages": stages,
                }
            )
            for stage in stages:
                budget = stage.get("budget") or {}
                evaluations = budget.get("evaluations")
                if isinstance(evaluations, (int, float)) and not isinstance(
                    evaluations, bool
                ):
                    total_evaluations += int(evaluations)
                elapsed = budget.get("elapsed_seconds")
                if isinstance(elapsed, (int, float)) and not isinstance(
                    elapsed, bool
                ):
                    total_elapsed += float(elapsed)
                for tag in stage.get("sampling_sources") or []:
                    source_counts[tag] = source_counts.get(tag, 0) + 1
        best_sequence = getattr(self, "_best_sequence_", None)
        if self.best_estimator_ is not None and best_sequence is not None:
            best_candidate = {
                "pipeline": safe(list(best_sequence)),
                "score": safe(self.best_estimator_score),
                "best_score": safe(self.best_score_),
            }
        else:
            best_candidate = None
        return {
            "schema_version": 2,
            "object": "aml",
            "estimator": {
                "class": "%s.%s" % (self.__class__.__module__, self.__class__.__qualname__),
                "params": safe(self.get_params(deep=False)),
            },
            "preset": self.preset,
            "scoring": safe(self.scoring),
            "cv": safe(self.cv),
            "length": self.length,
            "min_random_evals": self.min_random_evals,
            "random_state": safe(self.random_state),
            "budget": {
                # Configured per-stage limits; the last two aggregate over all
                # stages of all candidates (sum of stage wall times).
                "time_limit": safe(self.time_limit),
                "max_evals": safe(self.max_evals),
                "cpu_limit": safe(self.cpu_limit),
                "memory_limit": safe(self.memory_limit),
                "candidates": len(history),
                "evaluations": total_evaluations,
                "elapsed_seconds": total_elapsed,
            },
            "termination": {
                # AML-level verdict; per-stage termination reasons stay inside
                # each candidate's stage bundles.
                "status": "completed" if self.best_estimator_ is not None else None,
                "termination_reason": safe(self.termination_reason),
            },
            "candidates": candidates,
            "best_candidate": best_candidate,
            "sampling_sources": source_counts,
        }

    def _require_fitted(self):
        if self.best_estimator_ is None:
            raise RuntimeError("AML has not been fitted")
        return self.best_estimator_

    def predict(self, X):
        """Predict targets with the best pipeline found by ``fit`` or ``eoa_fit``."""
        return self._require_fitted().predict(X)

    def predict_proba(self, X):
        """Predict class probabilities with the best classifier pipeline."""
        estimator = self._require_fitted()
        if not hasattr(estimator, "predict_proba"):
            raise AttributeError("The selected estimator does not provide predict_proba")
        return estimator.predict_proba(X)

    def score(self, X, y):
        """Return the best pipeline's estimator score on ``X`` and ``y``."""
        return self._require_fitted().score(X, y)

    def get_params(self, deep=True):
        """Return constructor parameters using the scikit-learn convention."""
        return {
            "config": None if self.preset is not None else self.config,
            "preset": self.preset,
            "length": self.length,
            "scoring": self.scoring,
            "cat_cols": self.cat_cols,
            "frame_native": self.frame_native,
            "surrogates": self.surrogates,
            "min_random_evals": self.min_random_evals,
            "cv": self.cv,
            "check_point": self.check_point,
            "stack_res": self.stack_res,
            "stack_probs": self.stack_probs,
            "stack_decision": self.stack_decision,
            "stack_cv": self.stack_cv,
            "stack_n_jobs": self.stack_n_jobs,
            "stacking": self.stacking,
            "resume": self.resume,
            "verbose": self.verbose,
            "n_jobs": self.n_jobs,
            "cpu_limit": self.cpu_limit,
            "memory_limit": self.memory_limit,
            "random_state": self.random_state,
            "time_limit": self.time_limit,
            "fit_timeout": self.fit_timeout,
            "max_evals": self.max_evals,
            "forbidden": self.forbidden,
            "conditional": self.conditional,
        }

    def set_params(self, **params):
        """Set constructor parameters and return this AML instance."""
        valid_params = self.get_params()
        invalid = sorted(set(params) - set(valid_params))
        if invalid:
            raise ValueError("Invalid AML parameters: %s" % ", ".join(invalid))
        preset = params.get("preset", self.preset)
        if preset not in (None, "classification", "regression"):
            raise ValueError("preset must be None, 'classification', or 'regression'")
        config = params.get("config", None if preset is not None else self.config)
        if preset is not None and config is not None:
            raise ValueError("config and preset are mutually exclusive")
        previous_preset = self.preset
        if "preset" in params and previous_preset != preset:
            if self._uses_default_length and "length" not in params:
                self.length = 1 if preset is not None else 5
            if self._uses_default_max_evals and "max_evals" not in params:
                self.max_evals = 20 if preset is not None else None
        if "preset" in params and "scoring" not in params and self._uses_preset_scoring:
            self.scoring = (
                "neg_root_mean_squared_error"
                if preset == "regression"
                else "accuracy"
            )
        if "scoring" in params:
            from .structsearch import check_scoring_direction

            check_scoring_direction(params["scoring"])
            self.scoring = params["scoring"]
            self._uses_preset_scoring = False
        if ("preset" in params or "config" in params):
            self.preset = preset
            self.config = default_config if preset is None and config is None else (
                config if preset is None else _preset_config(preset)
            )
            self.config_types = {}
            self.couldBlast = []
            self.couldBfirst = []
            self.feature_selector = set()
            self.types()
            self.letters = self.config_types.keys()
            self.words = Words(self.letters, last=self.couldBlast, first=self.couldBfirst)
        if "preset" in params and previous_preset != preset and self._uses_implicit_surrogates:
            self.surrogates = _preset_surrogates() if preset is not None else None
        if "surrogates" in params:
            self.surrogates = params["surrogates"]
            self._uses_implicit_surrogates = False
        for key, value in params.items():
            if key in {"config", "preset", "scoring", "surrogates"}:
                continue
            setattr(self, key, value)
        if "length" in params:
            self._uses_default_length = False
        if "max_evals" in params:
            self._uses_default_max_evals = False
        if getattr(self, "frame_native", None) is not None:
            # Same contract as __init__: the raw-frame rule needs the automatic
            # encoder off and no preset, even when the flags are set one at a time.
            if getattr(self, "cat_cols", None) is not None:
                raise ValueError(
                    "frame_native requires cat_cols=None: the automatic one-hot "
                    "encoder would run before the selected frame-native step."
                )
            if getattr(self, "preset", None) is not None:
                raise ValueError(
                    "frame_native is not supported with preset: a preset's search "
                    "space is numeric scikit-learn estimators only."
                )
        self._apply_resource_limits()
        self.best_estimator_ = None
        self.evaluation_history_ = []
        self.stage_audits_history_ = []
        self._best_sequence_ = None
        self.termination_reason = None
        self.summary_ = {}
        return self

    @staticmethod
    def _surrogate_rejection_profile(history):
        """Classify one surrogate stage's trial history for rule rejection.

        Returns ``"forbidden"`` when at least one trial was evaluated and every
        trial was invalidated by a forbidden-parameter rule, and ``None``
        otherwise (no trials, or completed / fit-failed evaluations present),
        so callers can tell "blocked by rules" apart from ordinary failures.
        """
        if not history:
            return None
        invalid_only = all(item.get("status") == "invalid" for item in history)
        rule_blocked = any(
            record.get("type") == "ForbiddenParameterCombination"
            for item in history
            for record in (item.get("failure_records") or [])
        )
        return "forbidden" if invalid_only and rule_blocked else None

    @staticmethod
    def _prefixed_param_variants(name, param_names):
        """Search-space keys of a pipeline that refer to a parameter name.

        Pipeline search spaces key parameters by step prefix (``stp_0__C``) while
        rules written for the API use bare names (``C``); an already-prefixed name
        is used as-is when it exists in the space, otherwise every key whose base
        name matches is returned.
        """
        if name in param_names:
            return [name]
        base = name.rsplit("__", 1)[-1]
        return sorted(k for k in param_names if k.rsplit("__", 1)[-1] == base)

    def _expand_forbidden_rules(self, rules, param_names):
        """Expand forbidden rules to one pipeline's step-prefixed parameter names.

        Each dict rule becomes one rule per declaring step (a candidate is rejected
        when any of its steps matches); a rule naming no declared parameter can never
        match and is dropped, mirroring the legacy silent-skip behavior. Callables
        pass through untouched: they inspect the full candidate mapping themselves.
        """
        from itertools import product

        expanded = []
        for rule in tuple(rules or ()):
            if callable(rule):
                expanded.append(rule)
                continue
            if not isinstance(rule, dict) or not rule:
                raise ValueError("Forbidden rules must be callables or parameter mappings")
            keys = list(rule)
            variants = [self._prefixed_param_variants(key, param_names) for key in keys]
            if any(not options for options in variants):
                continue
            values = tuple(rule[key] for key in keys)
            expanded.extend(dict(zip(combo, values)) for combo in product(*variants))
        return tuple(expanded)

    def _expand_conditional_map(self, conditional, param_names):
        """Expand a conditional map to one pipeline's step-prefixed parameter names.

        Both the conditioned parameter and its dependency keys may be bare API names;
        each is rewritten to every variant declared by the pipeline. When several steps
        declare the same name the entry becomes a callable so that any matching step
        keeps the parameter active. A condition referencing an undeclared parameter can
        never match, which leaves the conditioned parameter inactive.
        """
        from itertools import product

        from .structsearch import SurrogateRandomCV

        expanded = {}
        for name, rule in dict(conditional or {}).items():
            variants = self._prefixed_param_variants(name, param_names)
            if not variants:
                continue  # this pipeline does not declare the parameter; nothing to condition on
            if callable(rule):
                for key in variants:
                    expanded[key] = rule
                continue
            if not isinstance(rule, dict) or not rule:
                raise ValueError("Conditional rules must be callables or parameter mappings")
            deps = list(rule)
            dep_variants = [self._prefixed_param_variants(dep, param_names) for dep in deps]
            values = tuple(rule[dep] for dep in deps)
            if any(not options for options in dep_variants):
                # The condition names a parameter this pipeline does not declare; it can
                # never match, so the conditioned parameter stays inactive.
                for key in variants:
                    expanded.setdefault(key, rule)
                continue
            combos = list(product(*dep_variants))
            if len(variants) == 1 and len(combos) == 1:
                expanded[variants[0]] = dict(zip(combos[0], values))
            else:

                def _matches(params, combos=combos, values=values):
                    return any(
                        SurrogateRandomCV._condition_matches(dict(zip(combo, values)), params)
                        for combo in combos
                    )

                for key in variants:
                    expanded[key] = _matches
        return expanded

    def optimize_pipeline(self, seq, X, y):
        """
        Constructs and optimizes a pipeline according to the steps passed through `seq` which is a tuple of
        estimators and transformers.

        :param seq: the tuple of steps of the pipeline to be optimized
        :param X: Training features; preset DataFrames without ``cat_cols``
            are preprocessed inside the candidate pipeline.
        :param y: numpy array of training values
        :return: the optimized pipeline and its score
        """
        self.last_candidate_errors_ = []
        self._last_candidate_stage_audits_ = []
        from .structsearch import SurrogateRandomCV
        surrogates = self.surrogates
        if surrogates is None:
            raise RuntimeError("No surrogate regressors are configured")

        if self.couldBfirst == []:
            from sklearn.pipeline import Pipeline
        else:
            Pipeline = require(
                "imblearn.pipeline", purpose="an imbalanced-learn sampler in the pipeline"
            ).Pipeline
        OPTIM = None
        n = len(seq)
        idx = 0
        ent_idx = 0
        steps = []
        config = {}
        task_name = self.check_point + "_".join(seq)
        if self.preset is not None and self.cat_cols is None:
            import pandas as pd

            if isinstance(X, pd.DataFrame):
                from .DataProcess import FoldLocalDataPreprocessor

                # scale_numeric=True matches the baseline path: scale-sensitive
                # candidates (ridge/SVR/kernel) otherwise receive raw magnitudes.
                # Trees are invariant to it, so presets are unaffected.
                steps.append(("preprocess", FoldLocalDataPreprocessor(scale_numeric=True)))
        elif self.cat_cols is not None:
            OneHotEncoder = require(
                "category_encoders.one_hot", purpose="encoding the cat_cols columns"
            ).OneHotEncoder

            steps.append(
                (
                    "categorical_encoder",
                    OneHotEncoder(
                        cols=self.cat_cols,
                        return_df=False,
                        handle_unknown="value",
                    ),
                )
            )
        while ent_idx < n:
            est = seq[ent_idx]
            clss = self._get_class(est)
            pre = "stp_%d" % idx
            step_param_prefix = ""
            if (
                    self.config_types[est] in ["regressor", "classifier"]
                    and ent_idx < n - 1
            ):
                # Always a StackingEstimator: a plain estimator cannot be a
                # non-final pipeline step (no ``transform``). With every kind off
                # the wrapper is a pass-through that does not fit its estimator —
                # see ``StackingEstimator.fit`` — so "stacking off" costs nothing
                # while the step keeps its ``estimator__`` parameter prefix.
                mdl = self._new_estimator(clss)
                steps.append(
                    (
                        pre,
                        StackingEstimator(
                            mdl,
                            **self._stacking_options(),
                        ),
                    )
                )
                step_param_prefix = "estimator__"
                ent_idx += 1
            elif est == "sklearn.pipeline.FeatureUnion":
                self.config[est] = dict()
                int_idx = 1
                int_steps = []
                next_est = seq[ent_idx + int_idx]
                # Find the rest of the sequence before the last or the next feature selector
                while (
                        (self.config_types[next_est] in ["regressor", "classifier"])
                        or (next_est in self.known_feature_selectors)
                ) and (ent_idx + int_idx < n - 1):
                    int_pre = "int_%d" % int_idx
                    if next_est in self.known_feature_selectors:
                        int_mdl = self._new_estimator(self._get_class(next_est))
                        # set the parameter's dictionary
                        for kw in self.config[next_est]:
                            self.config[est][int_pre + "__" + kw] = self.config[
                                next_est
                            ][kw]
                    else:
                        PermutationImportance = require(
                            "eli5.sklearn", purpose="the permutation-importance selector"
                        ).PermutationImportance
                        from sklearn.feature_selection import SelectFromModel
                        from numpy import inf

                        int_est = self._new_estimator(self._get_class(next_est))
                        int_mdl = SelectFromModel(
                            PermutationImportance(int_est, scoring=self.scoring, cv=3),  # type: ignore[arg-type]
                            threshold=-inf,
                        )
                        self.config[est][int_pre + "__" + "max_features"] = Integer(
                            1, self.num_features_upper_bound
                        )
                        for kw in self.config[next_est]:
                            self.config[est][
                                int_pre + "__" + "estimator__estimator__" + kw
                                ] = self.config[next_est][kw]
                    int_steps.append((int_pre, int_mdl))
                    int_idx += 1
                    next_est = seq[ent_idx + int_idx]
                if int_steps != []:
                    mdl = clss(int_steps)
                    steps.append((pre, mdl))
                ent_idx += int_idx
            else:
                mdl = self._new_estimator(clss)
                steps.append((pre, mdl))
                ent_idx += 1
            idx += 1
            for kw in self.config[est]:
                config[pre + "__" + step_param_prefix + kw] = self.config[est][kw]
        ppln = Pipeline(steps)
        if self.verbose > 0:
            emit(logging.INFO, "=" * 90)
            emit(logging.INFO, seq)
            emit(logging.INFO, "-" * 90)
        from time import perf_counter

        started = perf_counter()
        if not config:
            from sklearn.model_selection import cross_val_score

            scores = cross_val_score(
                ppln,
                X,
                y,
                scoring=self.scoring,
                cv=self.cv,
                n_jobs=self.n_jobs,
            )
            ppln.fit(X, y)
            score = float(scores.mean())
            self.termination_reason = "completed"
            self.summary_ = {
                "termination_reason": "completed",
                "status": "completed",
                "budget": {
                    "time_limit": self.time_limit,
                    "max_evals": self.max_evals,
                    "cpu_limit": self.cpu_limit,
                    "memory_limit": self.memory_limit,
                    "elapsed_seconds": 0.0,
                    "iterations": 0,
                    "evaluations": 0,
                },
                "current_value": None,
            }
            self.last_candidate_duration_ = perf_counter() - started
            # The surrogate branch below returns the *minimized loss* (the negated
            # scorer value); this no-config branch must match, or a candidate with
            # no tunable parameters would store the raw higher-is-better score and
            # rank backwards in get_top / EOA fitness (see the sign contract in
            # docs/surrogate.rst).
            return ppln, -score
        # Rewrite API-level rules (bare parameter names) into this pipeline's
        # step-prefixed search-space keys so forbidden/conditional matching can
        # actually see the candidates it is meant to constrain.
        param_names = set(config)
        pipeline_forbidden = self._expand_forbidden_rules(self.forbidden, param_names)
        pipeline_conditional = self._expand_conditional_map(self.conditional, param_names)
        best_stage = None
        failed_trial_errors = []
        stage_profiles = []
        for srgt in surrogates:
            OPTIM = SurrogateRandomCV(
                ppln,
                param_distributions=config,
                n_iter=srgt[1],
                min_evals=self.min_random_evals,
                scoring=self.scoring,
                cv=self.cv,
                verbose=max(self.verbose - 1, 0),
                sampling=srgt[2],
                regressor=srgt[0],
                scipy_solver=srgt[3],
                task_name=task_name,
                continue_=self.resume,
                # Documented contract: without ``resume`` every fit starts fresh and
                # only overwrites the checkpoint. ``warm_start=True`` here used to
                # restore a previous fit's evaluations, so a second fit on different
                # data spent its whole budget replaying stale candidates.
                warm_start=self.resume,
                n_jobs=self.n_jobs,
                time_limit=self.time_limit,
                fit_timeout=self.fit_timeout,
                max_evals=self.max_evals,
                random_state=self.random_state,
                forbidden=pipeline_forbidden,
                conditional=pipeline_conditional,
                callbacks=self.callbacks,
                stop_check=self.stop_check,
            )
            OPTIM.fit(X, y)
            # Capture this stage's audit bundle (JSON-safe by construction) so
            # the candidate-level record stays complete after fit.
            self._last_candidate_stage_audits_.append(OPTIM.to_audit_dict())
            stage_profiles.append(
                self._surrogate_rejection_profile(OPTIM.evaluation_history_)
            )
            if not math.isfinite(OPTIM.best_estimator_score):
                failed_trial_errors.extend(
                    item["error"]
                    for item in OPTIM.evaluation_history_
                    if item.get("error")
                )
            # A later stage may run out of budget and evaluate nothing; keep the best stage.
            if best_stage is None or OPTIM.best_estimator_score <= best_stage[1]:
                best_stage = (OPTIM.best_estimator_, OPTIM.best_estimator_score)
            if getattr(OPTIM, "summary_", None):
                self.termination_reason = getattr(
                    OPTIM, "termination_reason", self.termination_reason
                )
                self.summary_ = dict(OPTIM.summary_)
        self._last_candidate_rule_rejected_ = any(
            profile == "forbidden" for profile in stage_profiles
        ) and all(profile in ("forbidden", None) for profile in stage_profiles)
        if OPTIM is None:
            raise RuntimeError("No surrogate search was executed")
        self.last_candidate_errors_ = (
            failed_trial_errors
            if best_stage is not None and not math.isfinite(best_stage[1])
            else []
        )
        self.last_candidate_duration_ = perf_counter() - started
        return best_stage
