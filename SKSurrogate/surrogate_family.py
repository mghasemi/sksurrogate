"""Named single-surrogate families for the pipeline search.

Reflects the Experiments workflow: *one* surrogate per experiment, applied to
every pipeline the search evaluates. :func:`build_surrogate` constructs the
one-entry surrogate list for a named estimator, together with its iteration
budget, sampling strategy and optimizer, so the library and the API share a
single source of truth for the estimator grids.

Six families are available (see :data:`SURROGATE_ESTIMATORS`):

``gpr``
    Gaussian process, response-normalized, over a Matern x WhiteKernel grid.
``krr``
    Kernel ridge over a Matern + ``ExpSineSquared`` grid.
``svr``
    Support-vector regression over RBF/sigmoid kernels.
``gpr_ard``
    Gaussian process with an ARD Matern kernel sized to the data at fit time.
``poly3``
    Degree-3 polynomial ridge — the local quadratic/cubic response surface the
    trust-region search already assumes.
``bayesridge``
    Bayesian ridge, the cheapest smooth linear-Gaussian surface.

The tuned families run an inner ``RandomizedSearchCV`` over the grid returned by
the matching ``*_param_distributions`` function; the untuned ones
(``gpr_ard``, ``bayesridge``) expose :data:`SURROGATE_TUNING` entries of
``None``. Kernels are built per call, so no estimator object (nor a fitted
search) is shared between independent searches.

All of them are *smooth* point predictors on purpose: ``SurrogateSearch`` hands
the predicted objective to ``scipy.optimize.minimize``, which differentiates by
finite differences, so piecewise-constant surfaces (tree ensembles, boosted
trees) would stall the local subproblem. Use those only for candidate-pool
ranking (see ``SKSurrogate.design``), never for the surrogate loop.
"""

from .structsearch import BoxSample, CompactSample, SphereSample

#: Estimators available for a single-surrogate search.
SURROGATE_ESTIMATORS = ("gpr", "krr", "svr", "gpr_ard", "poly3", "bayesridge")

#: Samplers the surrogate search can hand to ``SurrogateRandomCV``.
SURROGATE_SAMPLERS = {
    "BoxSample": BoxSample,
    "CompactSample": CompactSample,
    "SphereSample": SphereSample,
}


def gpr_param_distributions():
    """Kernel grid for the Gaussian-process surrogate.

    ``alpha`` spans 9 decades of jitter; the kernel is a ``ConstantKernel``
    (output scale) times a Matern, plus a WhiteKernel, swept over length scale,
    smoothness (``nu``) and noise level. The estimator is built with
    ``normalize_y=True`` so the prior mean zero does not have to absorb the
    arbitrary scale of a CV loss.
    """
    from numpy import logspace
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    return {
        "alpha": logspace(-8, 1, 30),
        "kernel": [
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=l, nu=p)
            + WhiteKernel(noise_level=q)
            for l in logspace(-3, 3, 30)
            for p in [0.5, 1.5, 2.5]
            for q in logspace(-3, 1.5, 30)
        ],
    }


def krr_param_distributions():
    """Kernel grid for the kernel-ridge surrogate.

    ``alpha`` spans 5 decades; the kernel is a Matern plus a periodic
    ``ExpSineSquared`` (``l`` the period, ``p`` the length scale), which lets
    the surrogate follow oscillatory score surfaces along a coordinate.
    """
    from numpy import logspace
    from sklearn.gaussian_process.kernels import ExpSineSquared, Matern, Sum

    return {
        "alpha": logspace(-4, 1, 30),
        "kernel": [
            Sum(Matern(), ExpSineSquared(l, p))
            for l in logspace(-2, 2, 20)
            for p in logspace(0, 2, 20)
        ],
    }


def svr_param_distributions():
    """Kernel grid for the support-vector surrogate.

    ``kernel`` selects between the RBF and sigmoid kernels; ``gamma``,
    ``tol`` and ``epsilon`` each span 7 decades.
    """
    from numpy import logspace

    return {
        "kernel": ["rbf", "sigmoid"],
        "gamma": logspace(-5, 2.0, 30),
        "tol": logspace(-6, 1.0, 30),
        "epsilon": logspace(-6, 1.0, 30),
    }


def poly3_param_distributions():
    """Regularization grid for the degree-3 polynomial ridge surrogate.

    The degree is fixed at 3 (the legacy ``HilbertRegressor(deg=3)`` surface);
    only the ridge penalty is searched. The lower end reaches far enough to be
    nearly interpolating while still solving the rank-deficient small-``n``
    system that plain least squares rejects.
    """
    from numpy import logspace

    return {"ridge__alpha": logspace(-6, 2, 25)}


class ARDGaussianProcessRegressor:
    """Gaussian process with an ARD Matern kernel sized to the data at fit time.

    ``GaussianProcessRegressor`` wants one length scale per input column, which
    is unknown when the estimator is constructed — a pipeline's hyperparameter
    count only becomes known at ``fit``. This wrapper therefore builds
    ``ConstantKernel * Matern(ard) + WhiteKernel`` against ``X.shape[1]`` inside
    ``fit``, keeps ``normalize_y=True`` (a CV loss has arbitrary scale while the
    GP prior mean is zero), and exposes the sklearn
    ``fit``/``predict``/``score`` contract that ``SurrogateSearch`` consumes.

    Anisotropic length scales matter here because pipeline hyperparameters are
    usually on different scales (a ``class_weight`` box vs ``n_estimators``) and
    an isotropic kernel over-smooths the sensitive coordinates.

    :param nu: Matern smoothness (default 2.5, twice differentiable).
    :param length_scale: initial length scale per feature (default 0.3).
    :param length_scale_bounds: bounds for each length scale.
    :param noise_level: initial WhiteKernel level.
    :param noise_level_bounds: bounds for the noise level.
    :param constant_value_bounds: bounds for the output-scale constant.
    :param alpha: numerical jitter added to the diagonal (default ``1e-10``).
    :param n_restarts_optimizer: kernel-hyperparameter restarts (default 1, with
        ``random_state`` fixed so repeated fits agree).
    :param random_state: seed for the optimizer restarts.
    """

    def __init__(
        self,
        nu=2.5,
        length_scale=0.3,
        length_scale_bounds=(1e-2, 1e2),
        noise_level=1e-3,
        noise_level_bounds=(1e-8, 1.0),
        constant_value_bounds=(1e-3, 1e3),
        alpha=1e-10,
        n_restarts_optimizer=1,
        random_state=0,
    ):
        self.nu = nu
        self.length_scale = length_scale
        self.length_scale_bounds = length_scale_bounds
        self.noise_level = noise_level
        self.noise_level_bounds = noise_level_bounds
        self.constant_value_bounds = constant_value_bounds
        self.alpha = alpha
        self.n_restarts_optimizer = n_restarts_optimizer
        self.random_state = random_state

    def _build_model(self, n_features):
        from numpy import full
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import (
            ConstantKernel,
            Matern,
            WhiteKernel,
        )

        kernel = (
            ConstantKernel(1.0, self.constant_value_bounds)
            * Matern(
                # sklearn types ``length_scale`` as float but accepts one value
                # per feature, which is how ARD is requested.
                length_scale=full(int(n_features), float(self.length_scale)),  # type: ignore[arg-type]
                length_scale_bounds=self.length_scale_bounds,
                nu=self.nu,
            )
            + WhiteKernel(
                noise_level=self.noise_level,
                noise_level_bounds=self.noise_level_bounds,
            )
        )
        return GaussianProcessRegressor(
            kernel=kernel,
            alpha=self.alpha,
            normalize_y=True,
            n_restarts_optimizer=self.n_restarts_optimizer,
            random_state=self.random_state,
        )

    def fit(self, X, y):
        import numpy as np

        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array, got shape %r" % (X.shape,))
        self.model_ = self._build_model(X.shape[1])
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        import numpy as np

        if not hasattr(self, "model_"):
            raise RuntimeError("ARDGaussianProcessRegressor must be fitted before predict")
        return self.model_.predict(np.asarray(X, dtype=float))

    def score(self, X, y):
        import numpy as np

        residual = np.asarray(y, dtype=float) - self.predict(X)
        ss_res = float(np.sum(residual ** 2))
        ss_tot = float(np.sum((np.asarray(y, dtype=float) - np.mean(y)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    @property
    def kernel_(self):
        """The fitted kernel (``None`` before ``fit``)."""
        return getattr(getattr(self, "model_", None), "kernel_", None)


def _gpr_regressor():
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.model_selection import RandomizedSearchCV

    return RandomizedSearchCV(
        GaussianProcessRegressor(normalize_y=True),
        param_distributions=gpr_param_distributions(),
        n_iter=30,
        cv=2,
    )


def _krr_regressor():
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import RandomizedSearchCV

    return RandomizedSearchCV(
        KernelRidge(),
        param_distributions=krr_param_distributions(),
        n_iter=50,
        cv=2,
    )


def _svr_regressor():
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.svm import SVR

    return RandomizedSearchCV(
        SVR(),
        param_distributions=svr_param_distributions(),
        n_iter=30,
        cv=2,
    )


def _gpr_ard_regressor():
    return ARDGaussianProcessRegressor()


def _poly3_regressor():
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures

    return RandomizedSearchCV(
        Pipeline(
            [
                ("poly", PolynomialFeatures(degree=3, include_bias=False)),
                ("ridge", Ridge()),
            ]
        ),
        param_distributions=poly3_param_distributions(),
        n_iter=15,
        cv=3,
    )


def _bayesridge_regressor():
    from sklearn.linear_model import BayesianRidge

    return BayesianRidge()


_REGRESSOR_BUILDERS = {
    "gpr": _gpr_regressor,
    "krr": _krr_regressor,
    "svr": _svr_regressor,
    "gpr_ard": _gpr_ard_regressor,
    "poly3": _poly3_regressor,
    "bayesridge": _bayesridge_regressor,
}

#: Inner ``RandomizedSearchCV(n_iter, cv)`` budget per surrogate family;
#: ``None`` for families that carry no inner search. The KRR grid holds 400
#: kernel/alpha combinations, so its budget is capped at 50 to keep one
#: surrogate fit affordable inside every pipeline evaluation.
SURROGATE_TUNING = {
    "gpr": {"n_iter": 30, "cv": 2},
    "krr": {"n_iter": 50, "cv": 2},
    "svr": {"n_iter": 30, "cv": 2},
    "gpr_ard": None,
    "poly3": {"n_iter": 15, "cv": 3},
    "bayesridge": None,
}


def build_surrogate(estimator, itrs=30, sampling="BoxSample", solver="L-BFGS-B"):
    """Build the single surrogate configured for a pipeline search.

    :param estimator: one of :data:`SURROGATE_ESTIMATORS` (``gpr``, ``krr``,
        ``svr``, ``gpr_ard``, ``poly3`` or ``bayesridge``); the tuned families
        search their own hyperparameters with an inner
        ``RandomizedSearchCV`` over their grid.
    :param itrs: number of iterations for the surrogate search (default 30).
    :param sampling: one of :data:`SURROGATE_SAMPLERS` (``BoxSample``,
        ``CompactSample`` or ``SphereSample``; default ``BoxSample``).
    :param solver: ``scipy.optimize`` solver (default ``L-BFGS-B``).
    :return: a one-entry list of ``(regressor, itrs, sampling, solver)`` tuples
        consumed by ``AML.optimize_pipeline``, which runs one
        ``SurrogateRandomCV`` pass on every evaluated pipeline.
    """
    if estimator not in SURROGATE_ESTIMATORS:
        raise ValueError(
            "unknown surrogate estimator: %s (choose from %s)"
            % (estimator, ", ".join(SURROGATE_ESTIMATORS))
        )
    if sampling not in SURROGATE_SAMPLERS:
        raise ValueError(
            "unknown surrogate sampling: %s (choose from %s)"
            % (sampling, ", ".join(SURROGATE_SAMPLERS))
        )
    return [
        (_REGRESSOR_BUILDERS[estimator](), int(itrs), SURROGATE_SAMPLERS[sampling], solver)
    ]
