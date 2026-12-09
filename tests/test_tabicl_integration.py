"""End-to-end smoke: the TabICL catalog FQNs are usable through :class:`AML`.

The web UI offers ``tabicl.TabICLClassifier`` and ``tabicl.TabICLRegressor`` as
ordinary catalog rows, so a user's tick-box selection reaches ``AML`` as a bare
``{"tabicl.<Class>": {}}`` config key. Nothing in the search layer special-cases
foundation models: the sequence is resolved, a pipeline is built and scored, and
the winner is refit. This module proves that path with the *real* backend.

TabICL is a standalone extra (``pip install "sksurrogate[tabicl]"``) because it
pulls torch; it is deliberately absent from the default test environment. These
tests therefore skip unless it is installed, and they monkeypatch nothing — a
skip here means the backend is missing, not that the plumbing was faked.
"""

from __future__ import annotations

import numpy as np
import pytest

from SKSurrogate import AML

N_SAMPLES = 320
N_FEATURES = 6


def _binary_frame():
    """A seeded frame with an interacting, learnable signal.

    ``logits = 1.5*x0 + 1.0*x1*x2 - 0.7*x3`` is well above chance but not
    linearly separable, so an >=0.7 accuracy floor is evidence the estimator
    really trained rather than a tautology.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(N_SAMPLES, N_FEATURES))
    logits = 1.5 * X[:, 0] + 1.0 * X[:, 1] * X[:, 2] - 0.7 * X[:, 3]
    y = (logits > 0.0).astype(int)
    return X, y, logits


def _aml(**kwargs):
    """The search settings both smoke tests share.

    ``n=320`` rather than a realistic 2K keeps each test bounded: Phase 0
    measured ~12 s for one TabICL fit at n=2K on CPU, and these two tests must
    stay inside a normal unit-test budget. The parameter config is empty because
    the catalog row exposes no tunables, so ``AML`` scores the single pipeline
    with plain cross-validation and refits it — no surrogate search is involved
    and ``max_evals``/``min_random_evals`` are inert caps.
    """
    return AML(length=1, verbose=0, max_evals=2, min_random_evals=1, n_jobs=1, cv=2,
               random_state=0, **kwargs)


def test_classifier_fqn_trains_through_aml():
    pytest.importorskip("tabicl")
    X, y, _ = _binary_frame()

    aml = _aml(config={"tabicl.TabICLClassifier": {}})
    aml.fit(X, y)

    assert aml.best_estimator_ is not None
    assert np.isfinite(aml.best_estimator_score)
    predictions = aml.best_estimator_.predict(X)
    assert predictions.shape == (N_SAMPLES,)
    assert float(np.mean(predictions == y)) >= 0.7


def test_regressor_fqn_trains_through_aml():
    pytest.importorskip("tabicl")
    X, _, logits = _binary_frame()
    rng = np.random.default_rng(1)
    y = logits + rng.normal(scale=0.1, size=logits.shape[0])

    aml = _aml(config={"tabicl.TabICLRegressor": {}},
               scoring="neg_mean_squared_error")
    aml.fit(X, y)

    assert aml.best_estimator_ is not None
    assert np.isfinite(aml.best_estimator_score)
    predictions = aml.best_estimator_.predict(X)
    assert predictions.shape == (N_SAMPLES,)
