"""Per-candidate wall-clock caps for the surrogate search.

A candidate's cross-validation fits run in joblib workers. When the whole batch
exceeds ``fit_timeout``, joblib raises ``TimeoutError`` and terminates those
workers; the candidate is recorded as ``timed_out`` and the search continues.
This is the engine-level half of the job-control fix: process isolation stops a
runaway *job*, this stops a runaway *candidate* while keeping the run.
"""

import time

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from SKSurrogate.structsearch import SurrogateRandomCV


class SlowClassifier(BaseEstimator, ClassifierMixin):
    """A classifier that sleeps in ``fit``, standing in for a stuck SVC fold.

    The sleep happens in the joblib worker, not in the search thread, so only the
    ``Parallel(timeout=...)`` path can end it.
    """

    def __init__(self, delay=2.0):
        self.delay = delay

    def fit(self, X, y):
        time.sleep(float(self.delay))
        self.classes_ = np.unique(y)
        self.majority_ = self.classes_[0]
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_)


def _data():
    rng = np.random.RandomState(0)
    X = rng.rand(24, 3)
    y = np.array([0, 1] * 12)
    return X, y


def test_a_stuck_candidate_times_out_and_the_search_continues():
    X, y = _data()
    search = SurrogateRandomCV(
        SlowClassifier(),
        param_distributions={"delay": (2.0, 2.0)},
        cv=2,
        n_jobs=1,
        max_iter=2,
        min_evals=2,
        fit_timeout=0.3,
        refit=False,
        random_state=0,
    )

    started = time.monotonic()
    search.fit(X, y)
    elapsed = time.monotonic() - started

    assert len(search.evaluation_history_) >= 1
    for record in search.evaluation_history_:
        assert record["status"] == "timed_out", record
        assert record["score"] is None
        assert record["failure_records"][0]["type"] == "CandidateTimeout"
        assert "fit timeout" in (record["failure_records"][0]["message"] or "")

    # Two candidates at 0.3 s each, plus worker startup/teardown — not 4 s of
    # sleeping fits. The exact bound is generous because CI machines are noisy.
    assert elapsed < 6.0


def test_fit_timeout_is_part_of_the_estimator_contract():
    """``clone``/``get_params`` must round-trip the new constructor argument."""
    search = SurrogateRandomCV(
        SlowClassifier(),
        param_distributions={"delay": (0.0, 1.0)},
        cv=2,
        fit_timeout=5,
    )
    assert search.get_params()["fit_timeout"] == 5.0


def test_the_api_defaults_to_a_per_candidate_cap():
    """The safety net is on unless the caller explicitly disables it."""
    from api.routers.experiments import OptimizePipelineRequest, RunExperimentRequest

    body = RunExperimentRequest(config={"sklearn.linear_model.LogisticRegression": {}})
    assert body.fit_timeout_s == 300
    assert body.model_dump()["fit_timeout_s"] == 300  # travels in the resume request

    optimized = OptimizePipelineRequest(seq=["sklearn.linear_model.LogisticRegression"])
    assert optimized.fit_timeout_s == 300

    assert RunExperimentRequest(
        config={"sklearn.linear_model.LogisticRegression": {}}, fit_timeout_s=0
    ).fit_timeout_s == 0
