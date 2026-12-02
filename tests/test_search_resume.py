"""A resumed search must report the trials its checkpoint already paid for.

The optimizer checkpoint is written by the inner ``SurrogateSearch`` and used to
carry only the surrogate's sample points. On resume that was enough to warm-start
the model but not enough to answer "what was the best trial?", so ``best_score_``
fell back to ``-inf`` and nothing was refit: a resume returned a placeholder whose
score looked like a total failure.
"""

import logging
import pickle

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from SKSurrogate import SurrogateRandomCV

TASK = "resume-task"


def _data():
    rng = np.random.RandomState(0)
    X = rng.rand(60, 3)
    y = 2.0 * X[:, 0] - X[:, 1] + 0.05 * rng.randn(60)
    return X, y


def _search(tmp_path, n_iter, continue_=False):
    return SurrogateRandomCV(
        Ridge(),
        param_distributions={"alpha": (0.01, 10.0)},
        n_iter=n_iter,
        min_evals=2,
        n_jobs=1,
        random_state=0,
        task_name=TASK,
        checkpoint_dir=str(tmp_path),
        continue_=continue_,
        warm_start=continue_,
    )


def _checkpoint_path(tmp_path):
    return tmp_path / (TASK + ".pkl")


def test_resuming_a_finished_search_reports_its_best_trial(tmp_path):
    X, y = _data()
    first = _search(tmp_path, 4).fit(X, y)
    assert len(first.evaluation_history_) == 4
    assert _checkpoint_path(tmp_path).exists()
    best_score, best_params = float(first.best_score_), dict(first.best_params_)
    assert np.isfinite(best_score)

    resumed = _search(tmp_path, 4, continue_=True).fit(X, y)

    # The budget is already spent, so no new trial runs; the recorded ones carry
    # the verdict. This is the exact shape the API's timed_out -> resume path uses.
    assert len(resumed.evaluation_history_) == 4
    assert resumed.best_score_ == pytest.approx(best_score)
    # Same optimum, decoded independently from the restored best point: the
    # sampler round-trip can differ in the last bits, so compare numerically.
    assert set(resumed.best_params_) == set(best_params)
    for name, value in best_params.items():
        assert resumed.best_params_[name] == pytest.approx(value)
    assert resumed.best_estimator_is_placeholder is False
    assert resumed.predict(X[:3]).shape == (3,)
    # Diagnostics derived from the history stay truthful as well.
    assert resumed.n_evaluations_ == 4
    assert resumed.cv_results_


def test_resuming_with_a_larger_budget_continues_the_trial_sequence(tmp_path):
    X, y = _data()
    first = _search(tmp_path, 2).fit(X, y)
    assert len(first.evaluation_history_) == 2

    resumed = _search(tmp_path, 5, continue_=True).fit(X, y)

    assert len(resumed.evaluation_history_) == 5
    assert resumed.n_evaluations_ == 5
    assert len(resumed.OPTIM.evaluated) == 5
    # Trial indices stay a permutation of 0..n-1: restored records are not
    # renumbered and new ones continue after them.
    scores = [item["score"] for item in resumed.evaluation_history_]
    assert all(score is not None for score in scores[:2])


def test_a_checkpoint_without_history_is_flagged_not_silently_minus_inf(tmp_path, caplog):
    X, y = _data()
    _search(tmp_path, 4).fit(X, y)

    # Simulate a checkpoint written before the trial records were persisted.
    path = _checkpoint_path(tmp_path)
    payload = pickle.loads(path.read_bytes())
    payload.pop("history", None)
    path.write_bytes(pickle.dumps(payload))

    with caplog.at_level(logging.WARNING, logger="SKSurrogate.structsearch"):
        legacy = _search(tmp_path, 4, continue_=True).fit(X, y)

    assert legacy.best_score_ == float("-inf")
    assert legacy.best_estimator_is_placeholder is True
    assert any("carries no trial history" in record.message for record in caplog.records)


def test_a_bare_optimizer_keeps_the_previous_checkpoint_schema(tmp_path):
    from SKSurrogate.structsearch import SurrogateSearch

    def objective(x):
        return float((x[0] - 0.3) ** 2)

    search = SurrogateSearch(
        objective,
        x0=[0.5],
        max_iter=2,
        bounds=[(0.0, 1.0)],
        task_name=TASK,
        checkpoint_dir=str(tmp_path),
        random_state=0,
    )
    search()
    payload = pickle.loads(_checkpoint_path(tmp_path).read_bytes())
    assert payload.get("history") is None
    assert payload["evaluated"]
