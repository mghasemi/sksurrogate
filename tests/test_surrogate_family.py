"""Tests for the selectable single-surrogate families.

Pins the estimator registry, the exact inner ``RandomizedSearchCV`` grids and
budgets, the ARD GP's fit-time kernel construction, and the validation contract
of :func:`build_surrogate`, so a drift in the grids (which silently changes
search behaviour and runtime) fails here instead of showing up as a slower or
worse experiment.
"""

import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from SKSurrogate import (
    ARDGaussianProcessRegressor,
    SURROGATE_ESTIMATORS,
    SURROGATE_SAMPLERS,
    SURROGATE_TUNING,
    build_surrogate,
    gpr_param_distributions,
    krr_param_distributions,
    poly3_param_distributions,
    svr_param_distributions,
)

#: Families whose estimator carries an inner randomized hyperparameter search.
TUNED_FAMILIES = ("gpr", "krr", "svr", "poly3")


def test_registry_lists_the_supported_families():
    assert SURROGATE_ESTIMATORS == ("gpr", "krr", "svr", "gpr_ard", "poly3", "bayesridge")
    assert set(SURROGATE_TUNING) == set(SURROGATE_ESTIMATORS)
    assert set(SURROGATE_SAMPLERS) == {"BoxSample", "CompactSample", "SphereSample"}


@pytest.mark.parametrize("family", TUNED_FAMILIES)
def test_tuned_families_record_a_budget(family):
    tuning = SURROGATE_TUNING[family]
    assert isinstance(tuning, dict) and set(tuning) == {"n_iter", "cv"}
    assert tuning["n_iter"] >= 1 and tuning["cv"] >= 2


@pytest.mark.parametrize("family", ("gpr_ard", "bayesridge"))
def test_untuned_families_have_no_inner_search(family):
    assert SURROGATE_TUNING[family] is None


def test_gpr_grid_matches_the_documented_search_space():
    grid = gpr_param_distributions()

    assert set(grid) == {"alpha", "kernel"}
    alpha = grid["alpha"]
    assert len(alpha) == 30
    assert alpha[0] == pytest.approx(1e-8)
    assert alpha[-1] == pytest.approx(1e1)

    # 30 length scales x 3 Matern smoothness values x 30 noise levels.
    kernels = grid["kernel"]
    assert len(kernels) == 30 * 3 * 30
    noise = [k.k2.noise_level for k in kernels]
    assert min(noise) == pytest.approx(1e-3)
    assert max(noise) == pytest.approx(10 ** 1.5)
    # Every candidate is (ConstantKernel * Matern) + WhiteKernel.
    assert all(
        type(k).__name__ == "Sum"
        and type(k.k2).__name__ == "WhiteKernel"
        and type(k.k1).__name__ == "Product"
        and type(k.k1.k1).__name__ == "ConstantKernel"
        and type(k.k1.k2).__name__ == "Matern"
        for k in kernels
    )


def test_krr_grid_matches_the_documented_search_space():
    grid = krr_param_distributions()

    assert set(grid) == {"alpha", "kernel"}
    alpha = grid["alpha"]
    assert len(alpha) == 30
    assert alpha[0] == pytest.approx(1e-4)
    assert alpha[-1] == pytest.approx(1e1)
    # 20 periods x 20 length scales, each Matern + ExpSineSquared.
    assert len(grid["kernel"]) == 20 * 20
    assert all(
        type(k).__name__ == "Sum" and type(k.k2).__name__ == "ExpSineSquared"
        for k in grid["kernel"]
    )


def test_svr_grid_matches_the_documented_search_space():
    grid = svr_param_distributions()

    assert set(grid) == {"kernel", "gamma", "tol", "epsilon"}
    assert grid["kernel"] == ["rbf", "sigmoid"]
    for key, bounds in {"gamma": (1e-5, 1e2), "tol": (1e-6, 1e1), "epsilon": (1e-6, 1e1)}.items():
        values = grid[key]
        assert len(values) == 30, key
        assert values[0] == pytest.approx(bounds[0]), key
        assert values[-1] == pytest.approx(bounds[1]), key


def test_poly3_grid_searches_only_the_ridge_penalty():
    grid = poly3_param_distributions()

    assert set(grid) == {"ridge__alpha"}
    assert len(grid["ridge__alpha"]) == 25
    assert grid["ridge__alpha"][0] == pytest.approx(1e-6)
    assert grid["ridge__alpha"][-1] == pytest.approx(1e2)


def test_grids_are_rebuilt_per_call_so_searches_share_no_objects():
    first, second = gpr_param_distributions(), gpr_param_distributions()

    assert first["kernel"][0] is not second["kernel"][0]
    assert first["alpha"] is not second["alpha"]


@pytest.mark.parametrize(
    "estimator, cls",
    [("gpr", GaussianProcessRegressor), ("krr", KernelRidge), ("svr", SVR)],
)
def test_build_surrogate_wires_the_tuning_budget_and_sampler(estimator, cls):
    [(searcher, itrs, sampler, solver)] = build_surrogate(estimator, itrs=7, sampling="SphereSample")

    assert isinstance(searcher, RandomizedSearchCV)
    assert isinstance(searcher.estimator, cls)
    assert searcher.n_iter == SURROGATE_TUNING[estimator]["n_iter"]
    assert searcher.cv == SURROGATE_TUNING[estimator]["cv"]
    assert itrs == 7
    assert sampler is SURROGATE_SAMPLERS["SphereSample"]
    assert solver == "L-BFGS-B"


def test_gpr_normalizes_the_response():
    """A CV loss has arbitrary scale while the GP prior mean is zero."""
    [(searcher, *_)] = build_surrogate("gpr")

    assert searcher.estimator.normalize_y is True


def test_poly3_surrogate_is_a_degree_three_polynomial_ridge():
    [(searcher, *_)] = build_surrogate("poly3")

    assert isinstance(searcher, RandomizedSearchCV)
    assert isinstance(searcher.estimator, Pipeline)
    steps = dict(searcher.estimator.steps)
    assert steps["poly"].degree == 3
    assert steps["poly"].include_bias is False
    assert type(steps["ridge"]).__name__ == "Ridge"
    assert searcher.n_iter == SURROGATE_TUNING["poly3"]["n_iter"]
    assert searcher.cv == SURROGATE_TUNING["poly3"]["cv"]


def test_bayesridge_surrogate_is_the_plain_estimator():
    [(searcher, itrs, sampler, solver)] = build_surrogate("bayesridge")

    assert isinstance(searcher, BayesianRidge)
    assert itrs == 30
    assert sampler is SURROGATE_SAMPLERS["BoxSample"]
    assert solver == "L-BFGS-B"


def test_gpr_ard_builds_one_length_scale_per_feature_at_fit_time():
    regressor = ARDGaussianProcessRegressor()
    X = np.random.default_rng(0).random((20, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 3.0])

    assert regressor.kernel_ is None
    regressor.fit(X, y)

    kernel = regressor.kernel_
    assert kernel is not None
    matern = kernel.k1.k2
    assert np.asarray(matern.length_scale).shape == (4,)
    assert regressor.model_.normalize_y is True
    assert np.all(np.isfinite(regressor.predict(X)))


def test_krr_tuning_budget_is_capped():
    """The 400-combination KRR grid must not be searched more than 50 times."""
    assert SURROGATE_TUNING["krr"]["n_iter"] <= 50


def test_build_surrogate_rejects_unknown_estimator_and_sampling():
    with pytest.raises(ValueError, match="unknown surrogate estimator: random_forest"):
        build_surrogate("random_forest", 10)

    with pytest.raises(ValueError, match="unknown surrogate sampling: GridSample"):
        build_surrogate("gpr", 10, sampling="GridSample")
