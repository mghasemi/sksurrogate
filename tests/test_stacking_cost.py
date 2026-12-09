"""Stacking cost and capability: the multiplier is logged, SVC probs are not faked.

Two failure modes this pins down:

* ``StackingEstimator`` asked every wrapped estimator for ``predict_proba`` via
  ``hasattr``. scikit-learn's ``SVC`` always exposes the method but raises unless
  ``probability=True``, so those stacking steps failed inside every fold instead
  of degrading to the ``decision``/``res`` features they can supply.
* Enabling ``probs``/``decision``/``res`` costs ``1 + cv * kinds`` base fits per
  stacked step, all inside the outer CV. Nothing said so, and one candidate ran
  for over an hour.
"""

import logging
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
import pytest
from sklearn.svm import SVC

from SKSurrogate import AML
from SKSurrogate.aml import StackingEstimator, _supports


def _data():
    rng = np.random.RandomState(0)
    X = rng.rand(60, 4)
    y = (X[:, 0] + X[:, 1] > 1.0).astype(int)
    return X, y


def test_svc_without_probability_is_not_asked_for_probabilities():
    # Either spelling of "no probabilities" must be recognised: sklearn < 1.9
    # exposes the method and fails on call, >= 1.9 removes the attribute.
    assert _supports(SVC(kernel="linear"), "predict_proba") is False
    assert _supports(SVC(kernel="linear"), "decision_function") is True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        assert _supports(SVC(kernel="linear", probability=True), "predict_proba") is True  # type: ignore[arg-type]


class _OldStyleSVC(object):
    """Mimics sklearn < 1.9: the method exists but is unusable without probability."""

    probability = False

    def predict_proba(self):  # pragma: no cover - never called
        raise AssertionError("must not be called")

    def decision_function(self):  # pragma: no cover - never called
        return None


def test_the_boolean_probability_opt_out_is_honoured():
    assert _supports(_OldStyleSVC(), "predict_proba") is False
    assert _supports(_OldStyleSVC(), "decision_function") is True


def test_stacking_degrades_to_decision_and_res_instead_of_failing():
    X, y = _data()
    stacker = StackingEstimator(SVC(kernel="linear"), res=True, probs=True, decision=True, cv=3)
    transformed = stacker.fit_transform(X, y)

    # Original features + decision function + prediction; no probability columns.
    assert transformed.shape == (X.shape[0], X.shape[1] + 2)
    assert np.isfinite(transformed).all()
    assert stacker.transform(X[:5]).shape == (5, X.shape[1] + 2)


def test_a_wrapper_with_every_kind_off_is_a_pass_through_that_fits_nothing():
    """``StackingEstimator`` with no enabled kind must not pay a model fit.

    It still has to be a valid intermediate step (``fit`` + ``transform`` exist),
    but ``transform`` returns X unchanged, so fitting the estimator would buy
    nothing — that is exactly the cost a run pays when it forgets to turn stacking
    off, and the reason the control plane now defaults it off.
    """

    class Recorder(BaseEstimator, ClassifierMixin):
        """A classifier that only counts how often it is fitted."""

        def __init__(self):
            self.fits = 0

        def fit(self, X, y=None):
            self.fits += 1
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    X, y = _data()
    rec = Recorder()
    stacker = StackingEstimator(rec, res=False, probs=False, decision=False)
    transformed = stacker.fit_transform(X, y)
    assert rec.fits == 0
    assert np.array_equal(transformed, X)
    assert np.array_equal(stacker.transform(X[:5]), X[:5])

    # One enabled kind is enough to pay for the out-of-fold predictions.
    rec = Recorder()
    stacker = StackingEstimator(rec, res=True, probs=False, decision=False, cv=2)
    transformed = stacker.fit_transform(X, y)
    assert rec.fits == 1
    assert transformed.shape == (X.shape[0], X.shape[1] + 1)


def test_stacking_defaults_on_and_the_multiplier_is_warned_once(caplog):
    # ``stack_res``/``stack_probs``/``stack_decision`` default to True, so a plain
    # AML() already pays the multiplier: the warning must not be gated on the
    # ``stacking`` dict being present.
    model = AML(config={"sklearn.svm.SVC": {}})
    with caplog.at_level(logging.WARNING, logger="SKSurrogate.aml"):
        options = model._stacking_options()
        model._stacking_options()

    assert options["cv"] == 5 and options["probs"] is True and options["decision"] is True
    warnings = [record for record in caplog.records if "Stacking is enabled" in record.message]
    assert len(warnings) == 1
    # 1 + cv * 3 kinds, with the defaults, is the number a user needs to see.
    assert "up to 16" in warnings[0].message


def test_the_control_plane_default_passes_no_stacking_and_stays_silent(caplog):
    """``extract_stacking``'s default must reach AML as "off", not "library default".

    ``AML()`` on its own stacks (the test above pins that), so the two layers are
    joined here: what the API derives from a search space with no directive has to
    produce a model that neither stacks nor warns.
    """
    from api.training import extract_stacking

    config = {"sklearn.svm.SVC": {}}
    remaining, kwargs = extract_stacking(config)
    assert remaining == config

    model = AML(config=config, **kwargs)
    with caplog.at_level(logging.WARNING, logger="SKSurrogate.aml"):
        options = model._stacking_options()
    assert options["probs"] is False and options["decision"] is False and options["res"] is False
    assert not any("Stacking is enabled" in record.message for record in caplog.records)


def test_disabling_every_kind_says_nothing(caplog):
    model = AML(
        config={"sklearn.svm.SVC": {}},
        stacking={"res": False, "probs": False, "decision": False},
    )
    with caplog.at_level(logging.WARNING, logger="SKSurrogate.aml"):
        options = model._stacking_options()
    assert options["probs"] is False and options["res"] is False
    assert not any("Stacking is enabled" in record.message for record in caplog.records)


@pytest.mark.parametrize("cv", [1, 0, None, "auto"])
def test_a_non_integer_or_degenerate_cv_is_left_alone(caplog, cv):
    model = AML(config={"sklearn.svm.SVC": {}}, stacking={"cv": cv})
    with caplog.at_level(logging.WARNING, logger="SKSurrogate.aml"):
        model._stacking_options()
    assert not any("Stacking is enabled" in record.message for record in caplog.records)
