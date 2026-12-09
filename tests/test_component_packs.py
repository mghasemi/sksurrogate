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

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from SKSurrogate import AML, Categorical, Integer, Real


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
