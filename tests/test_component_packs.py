"""The optional component packs must work through ``AML``, not just standalone.

The catalog audit (``scripts/audit_component_catalog.py``) fits each component in
a plain scikit-learn pipeline, which proves the constructor and the sampled
values but not the search itself: ``AML`` wraps non-final estimators in
``StackingEstimator``, resolves the FQN through ``deps.require``, hands the frame
to every step and scores the fold with the task's metric. These tests run that
path, so a pack row that only works in isolation fails here.

``pytest.importorskip`` keeps the file green where a pack is absent — CI installs
``requirements-extras.txt`` (which carries both), so there it always runs.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from SKSurrogate import AML, Categorical, Integer, Real
from SKSurrogate.frame_native import is_frame_native


def _regression_frame(n: int = 90, p: int = 5):
    X, y = make_regression(n_samples=n, n_features=p, noise=3.0, random_state=0)
    columns = pd.Index([f"x{i}" for i in range(p)], dtype=object)
    return pd.DataFrame(X, columns=columns), pd.Series(y, name="target")


def _classification_frame(n: int = 90, p: int = 5):
    X, y = make_classification(
        n_samples=n, n_features=p, n_informative=3, n_redundant=0, random_state=0
    )
    columns = pd.Index([f"x{i}" for i in range(p)], dtype=object)
    return pd.DataFrame(X, columns=columns), pd.Series(y, name="target")


def _mixed_classification_frame(n: int = 90, p: int = 5):
    """A classification frame that still carries a genuine string column."""
    X, y = _classification_frame(n=n, p=p)
    X = X.copy()
    X["sector"] = np.random.RandomState(0).choice(["alpha", "beta", "gamma"], size=len(X))
    return X, y


def _raw_frame_aml(config, X, y, **overrides):
    """An AML search under the raw-frame contract (no automatic one-hot)."""
    return AML(
        config=config,
        frame_native=is_frame_native,
        length=2,
        verbose=0,
        max_evals=4,
        min_random_evals=2,
        n_jobs=1,
        cv=2,
        random_state=7,
        scoring="accuracy",
        **overrides,
    ).fit(X, y, strategy="exhaustive")


def _fit(config, X, y, scoring):
    return AML(
        config=config,
        length=len(config),
        verbose=0,
        max_evals=6,
        min_random_evals=3,
        n_jobs=1,
        cv=2,
        random_state=7,
        scoring=scoring,
    ).fit(X, y)


def test_feature_engine_transformer_and_selector_in_an_aml_pipeline():
    pytest.importorskip("feature_engine")
    X, y = _regression_frame()
    aml = _fit(
        {
            "feature_engine.outliers.winsorizer.Winsorizer": {
                "capping_method": Categorical(["gaussian"])
            },
            "feature_engine.selection.drop_correlated_features.DropCorrelatedFeatures": {
                "threshold": Real(0.7, 0.95)
            },
            "sklearn.linear_model.Ridge": {"alpha": Real(0.1, 10.0)},
        },
        X,
        y,
        "neg_root_mean_squared_error",
    )
    assert np.isfinite(aml.best_estimator_score)
    assert aml.predict(X).shape == (len(X),)


def test_feature_engine_imputer_and_discretiser_run_after_the_one_hot():
    """The API one-hot-encodes categoricals first; the numeric rows must survive it."""
    pytest.importorskip("feature_engine")
    X, y = _classification_frame()
    X = X.copy()
    X["cat"] = np.random.RandomState(0).choice(["a", "b", "c"], size=len(X))
    aml = AML(
        config={
            "feature_engine.imputation.mean_median.MeanMedianImputer": {},
            "feature_engine.discretisation.equal_frequency.EqualFrequencyDiscretiser": {
                "q": Integer(3, 5)
            },
            "sklearn.linear_model.LogisticRegression": {"C": Real(0.1, 10.0)},
        },
        cat_cols=["cat"],
        length=3,
        verbose=0,
        max_evals=6,
        min_random_evals=3,
        n_jobs=1,
        cv=2,
        random_state=7,
        scoring="accuracy",
    ).fit(X, y)
    assert np.isfinite(aml.best_estimator_score)
    assert aml.predict(X).shape == (len(X),)


def test_scikit_lego_estimator_and_transformer_in_an_aml_search():
    pytest.importorskip("sklego")
    X, y = _regression_frame()
    aml = _fit(
        {
            "sklego.preprocessing.columncapper.ColumnCapper": {},
            "sklego.linear_model.LADRegression": {"alpha": Real(0.0, 1.0)},
        },
        X,
        y,
        "neg_root_mean_squared_error",
    )
    assert np.isfinite(aml.best_estimator_score)
    assert aml.predict(X).shape == (len(X),)


def test_scikit_lego_mixture_classifier_is_a_selectable_letter():
    pytest.importorskip("sklego")
    X, y = _classification_frame()
    aml = _fit(
        {"sklego.mixture.gmm_classifier.GMMClassifier": {"n_components": Integer(1, 3)}},
        X,
        y,
        "accuracy",
    )
    assert np.isfinite(aml.best_estimator_score)
    assert aml.predict(X).shape == (len(X),)


# --------------------------------------------------------------------------- #
# frame: raw — the encoder is the pipeline's first step
# --------------------------------------------------------------------------- #

_MEAN_ENCODER = "feature_engine.encoding.mean_encoding.MeanEncoder"
_LOGISTIC = "sklearn.linear_model.LogisticRegression"


def test_raw_frame_encoder_is_the_first_step_and_scores():
    """With ``frame_native`` set, the selected encoder runs before any numeric step.

    The API's default path one-hot encodes the categorical columns first, so a
    feature-engine encoder has nothing left to encode. Suppressing that step and
    constraining the first component is what makes the encoder reachable.
    """
    pytest.importorskip("feature_engine")
    X, y = _mixed_classification_frame()
    aml = _raw_frame_aml(
        {
            _MEAN_ENCODER: {"smoothing": Real(0.0, 2.0)},
            _LOGISTIC: {"C": Real(0.1, 5.0)},
        },
        X,
        y,
    )
    assert math.isfinite(aml.best_estimator_score)
    assert aml._best_sequence_[0] == _MEAN_ENCODER
    assert aml.predict(X).shape == (len(X),)

    # The rejected numeric-first candidate is recorded with its reason, so a
    # direct AML caller can see why it was skipped without reading the engine.
    rejected = [
        entry for entry in aml.evaluation_history_ if entry.get("rule_rejected")
    ]
    assert rejected, aml.evaluation_history_
    assert "frame: 'raw'" in rejected[0]["errors"][0]
    assert rejected[0]["pipeline"] == (_LOGISTIC,)


def test_raw_frame_rule_is_load_bearing_on_the_default_path():
    """The same document *without* the directive records the encoder as invalid.

    This is the before/after contrast the plan asks for: the directive is what
    changes the candidate set, not a cosmetic flag.
    """
    pytest.importorskip("feature_engine")
    X, y = _mixed_classification_frame()
    default_path = AML(
        config={
            _MEAN_ENCODER: {"smoothing": Real(0.0, 2.0)},
            _LOGISTIC: {"C": Real(0.1, 5.0)},
        },
        cat_cols=["sector"],
        length=2,
        verbose=0,
        max_evals=4,
        min_random_evals=2,
        n_jobs=1,
        cv=2,
        random_state=7,
        scoring="accuracy",
    ).fit(X, y, strategy="exhaustive")

    assert default_path._best_sequence_ == (_LOGISTIC,)
    encoder_candidates = [
        entry
        for entry in default_path.evaluation_history_
        if entry["pipeline"][0] == _MEAN_ENCODER
    ]
    assert encoder_candidates
    assert not math.isfinite(encoder_candidates[0]["score"])
    assert default_path.predict(X).shape == (len(X),)


def test_raw_frame_without_an_encoder_fails_with_a_named_reason():
    """A numeric-only space under the contract is rejected before every fold.

    The engine filters structurally invalid candidates before evaluation, so the
    old message was the bare "AML generated no candidate pipelines". The frame
    rule now names the missing first step.
    """
    X, y = _classification_frame()
    with pytest.raises(ValueError, match="frame: 'raw'"):
        AML(
            config={_LOGISTIC: {}},
            frame_native=is_frame_native,
            length=1,
            verbose=0,
            n_jobs=1,
            cv=2,
            random_state=7,
            scoring="accuracy",
        ).fit(X, y, strategy="exhaustive")


def test_raw_frame_and_cat_cols_are_mutually_exclusive():
    """The automatic one-hot would run before the selected encoder: refuse it."""
    with pytest.raises(ValueError, match="frame_native requires cat_cols=None"):
        AML(config={_LOGISTIC: {}}, cat_cols=["sector"], frame_native=is_frame_native)


def test_frame_native_defaults_to_none_so_old_scores_do_not_move():
    """The new parameter must be inert unless a caller asks for it.

    A mixed-type search on the historical path (``cat_cols`` set, no directive)
    must select the same structure and score whether ``frame_native`` is omitted
    or explicitly ``None`` — the two spellings the parameter can arrive in.
    """
    pytest.importorskip("feature_engine")
    X, y = _mixed_classification_frame()
    config = {_LOGISTIC: {"C": Real(0.1, 5.0)}}
    common = dict(
        config=config,
        cat_cols=["sector"],
        length=1,
        verbose=0,
        max_evals=4,
        min_random_evals=2,
        n_jobs=1,
        cv=2,
        random_state=11,
        scoring="accuracy",
    )
    omitted = AML(**common).fit(X, y, strategy="exhaustive")
    explicit = AML(frame_native=None, **common).fit(X, y, strategy="exhaustive")
    assert omitted.best_estimator_score == explicit.best_estimator_score
    assert omitted._best_sequence_ == explicit._best_sequence_
    assert omitted.get_params(deep=False)["frame_native"] is None


def test_target_encoder_mapping_never_sees_the_validation_fold():
    """The leakage argument the raw-frame directive rests on, pinned.

    Each CV fold clones the pipeline and fits the encoder on that fold's training
    rows only. A level that appears *only* in the held-out fold must therefore be
    absent from the learned mapping (it transforms to NaN under the default
    ``unseen="ignore"``); if the mapping had been fitted on the full frame, the
    level's mean would be there and the fold score would be leaked.
    """
    pytest.importorskip("feature_engine")
    from feature_engine.encoding.mean_encoding import MeanEncoder
    from sklearn.model_selection import KFold

    n = 40
    X = pd.DataFrame({"cat": ["a", "b"] * (n // 2), "x": np.arange(n, dtype=float)})
    y = np.array([0, 1] * (n // 2))
    X.loc[0, "cat"] = "held-out-only"

    folds = list(KFold(2).split(X))
    train_idx, val_idx = next((train, val) for train, val in folds if 0 in val)

    encoder = MeanEncoder().fit(X.iloc[train_idx], y[train_idx])
    assert "held-out-only" not in encoder.encoder_dict_["cat"]
    transformed = encoder.transform(X.iloc[val_idx])
    assert transformed.loc[0, "cat"] != transformed.loc[0, "cat"]  # NaN
