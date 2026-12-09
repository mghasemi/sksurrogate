"""
Sensitivity Analysis
===========================

Sensitivity analysis of a dataset based on a fit, sklearn style.
The core functionality is provided by `SALib <https://github.com/SALib/SALib>`_ .
"""

try:
    from sklearn.base import BaseEstimator, TransformerMixin
except ModuleNotFoundError:
    BaseEstimator = type("BaseEstimator", (object,), dict())
    TransformerMixin = type("TransformerMixin", (object,), dict())

from .deps import require


class SensAprx(BaseEstimator, TransformerMixin):
    """
    Transform data to select the most secretive factors according to a regressor that fits the data.

    :param n_features_to_select: `int` number of top features to be selected
    :param regressor: a sklearn style regressor to fit the data for sensitivity analysis
    :param method: `str` the sensitivity analysis method; defalt 'sobol', other options are 'morris' and 'delta-mmnt'
    :param margin: domain margine, default: .2
    :param num_smpl: number of samples to perform the analysis, default: 512
    :param num_levels: number of levels for morris analysis, default: 6
    :param grid_jump: grid jump for morris analysis, default: 1
    :param num_resmpl: number of resamples for moment independent analysis, default: 10
    :param reduce: whether to reduce the data points to uniques and calculate the averages of the target or not,
        default: False
    :param domain: pre-calculated unique points, if none, and reduce is `True` then unique points will be found
    :param probs: pre-calculated values associated to `domain` points
    """

    def __init__(
        self,
        n_features_to_select=10,
        regressor=None,
        method="sobol",
        margin=0.2,
        num_smpl=512,
        num_levels=6,
        grid_jump=1,
        num_resmpl=8,
        reduce=False,
        domain=None,
        probs=None,
    ):
        self.n_features_to_select = n_features_to_select
        self.regressor = regressor
        self.method = method
        self.margin = margin
        self.num_smpl = num_smpl
        self.num_levels = num_levels
        self.grid_jump = grid_jump
        self.num_resmpl = num_resmpl
        self.reduce = reduce
        self.domain = domain
        self.probs = probs
        self.weights_ = None
        self.top_features_ = []
        #: Which SALib estimator produced ``weights_`` for ``delta-mmnt`` —
        #: ``delta`` on SALib <= 1.5, ``delta_balanced`` (or another variant) on
        #: >= 1.6, where that single index was split into three.
        self.delta_estimator_ = None

    def _avg_fucn(self, X, y):
        from numpy import asarray, bincount, unique

        # A pandas frame arrives from a search-space pipeline; every consumer
        # below indexes positionally (``domain[:, idx]``), so normalise once here
        # with each step (reduce or not) working on arrays.
        X = asarray(X)
        y = asarray(y)

        if self.reduce:
            self.domain, inverse = unique(X, axis=0, return_inverse=True)
            sums = bincount(inverse, weights=y)
            counts = bincount(inverse)
            self.probs = sums / counts
        else:
            self.domain = X
            self.probs = y

    def fit(self, X, y):
        """
        Fits the regressor to the data `(X, y)` and performs a sensitivity analysis on the result of the regression.

        :param X: Training data
        :param y: Target values
        :return: `self`
        """
        from numpy import argpartition

        self.n_features_to_select = min(self.n_features_to_select, X.shape[1])

        # The sensitivity analysis runs over the current feature set, so a
        # configured ``domain``/``probs`` pair is usable only when its width
        # matches X's; otherwise (or when either is absent) recompute both from
        # (X, y). This keeps the bounds walk inside the domain's columns — a
        # stale pre-set domain with fewer columns than X used to raise
        # ``IndexError: index 1 is out of bounds for axis 1 with size 1``.
        domain = getattr(self, "domain", None)
        probs = getattr(self, "probs", None)
        if (
            domain is None
            or probs is None
            or getattr(domain, "ndim", 0) != 2
            or domain.shape[1] != X.shape[1]
        ):
            self._avg_fucn(X, y)
            domain, probs = self.domain, self.probs
        N = 0 if domain is None else int(domain.shape[1])
        if N == 0:
            # Nothing to analyze: keep every (degenerate empty) feature set.
            self.top_features_ = list(range(X.shape[1]))
            return self
        if self.regressor is None:
            from sklearn.svm import SVR
            self.regressor = SVR()
        self.regressor.fit(domain, probs)
        bounds = [
            [
                min(domain[:, idx]) - self.margin,
                max(domain[:, idx]) + self.margin,
            ]
            for idx in range(N)
        ]
        problem = dict(
            num_vars=N, names=["x%d" % idx for idx in range(N)], bounds=bounds
        )
        res = []
        if self.method == "sobol":
            saltelli = require("SALib.sample.saltelli", purpose="Sobol sensitivity indices")
            sobol = require("SALib.analyze.sobol", purpose="Sobol sensitivity indices")

            param_values = saltelli.sample(problem, self.num_smpl)
            y_ = self.regressor.predict(param_values)
            res = sobol.analyze(problem, y_)["ST"]
            self.weights_ = res
        elif self.method == "morris":
            mrs = require("SALib.sample.morris", purpose="Morris sensitivity indices")
            morris = require("SALib.analyze.morris", purpose="Morris sensitivity indices")

            param_values = mrs.sample(
                problem, self.num_smpl, num_levels=self.num_levels
            )
            y_ = self.regressor.predict(param_values)
            res = morris.analyze(problem, param_values, y_, num_levels=self.num_levels)[
                "mu_star"
            ]
            self.weights_ = res
        elif self.method == "delta-mmnt":
            latin = require("SALib.sample.latin", purpose="the delta sensitivity index")
            delta = require("SALib.analyze.delta", purpose="the delta sensitivity index")

            param_values = latin.sample(problem, self.num_smpl)
            y_ = self.regressor.predict(param_values)
            res = self._delta_index(
                delta.analyze(problem, param_values, y_, num_resamples=self.num_resmpl)
            )
            self.weights_ = res
        self.top_features_ = argpartition(res, -self.n_features_to_select)[
            -self.n_features_to_select:
        ]
        return self

    #: Delta estimator keys in order of preference. SALib <= 1.5 returns a single
    #: ``delta``; SALib >= 1.6 splits it into ``delta_balanced`` (its default
    #: configuration), ``delta_raw`` and ``delta_step`` and no longer provides
    #: ``delta`` at all, so a hard-coded ``["delta"]`` raised ``KeyError``.
    _DELTA_KEYS = ("delta", "delta_balanced", "delta_raw", "delta_step")

    def _delta_index(self, analysis):
        """Return the delta index from a SALib result, across SALib versions.

        Records the estimator actually used on ``self.delta_estimator_`` so a
        result produced under one SALib version is comparable with another —
        ``balanced``, ``raw`` and ``step`` are different statistics, not aliases.
        """
        for key in self._DELTA_KEYS:
            if key in analysis:
                self.delta_estimator_ = key
                return analysis[key]
        raise RuntimeError(
            "SALib delta.analyze returned no delta index; available keys: %s"
            % ", ".join(sorted(analysis))
        )

    def transform(self, X):
        """Keep the selected features, preserving the input container.

        A pandas frame goes through ``iloc`` so the column names travel with the
        selection; a numpy array keeps positional slicing. Both selectors in this
        module used to index ``X[:, ...]`` unconditionally, which raised
        ``InvalidIndexError`` for the DataFrame a search-space pipeline feeds
        them (``api/training.py`` passes a frame when a task has no categorical
        columns).
        """
        columns = list(self.top_features_[: self.n_features_to_select])
        if hasattr(X, "iloc"):
            return X.iloc[:, columns]
        return X[:, columns]


class CorrelationThreshold(BaseEstimator, TransformerMixin):
    """
    Selects a minimal set of features based on a given (Pearson) correlation threshold.
    The transformer omits the maximum number features with a high correlation and makes sure that the remaining
    features are not correlated behind the given threshold.

    :param threshold: the threshold for selecting correlated pairs.
    """

    def __init__(self, threshold=0.7):
        self.threshold = threshold
        self.indices = []

    def _high_corr(self, crln):
        pairs = []
        nodes = set()
        n = crln.shape[0]
        for i in range(1, n):
            for j in range(i):
                if abs(crln[i, j]) >= self.threshold:
                    pairs.append((i, j))
                    nodes.add(i)
                    nodes.add(j)
        return pairs, nodes

    @staticmethod
    def _node_degrees(pairs):
        nodes = set()
        degs = {}
        for p in pairs:
            nodes.add(p[0])
            nodes.add(p[1])
            if p[0] not in degs:
                degs[p[0]] = 1
            else:
                degs[p[0]] += 1
            if p[1] not in degs:
                degs[p[1]] = 1
            else:
                degs[p[1]] += 1
        node_deg = [(k, degs[k]) for k in degs]
        node_deg.sort(key=lambda x: -x[1])
        return node_deg

    def _minimal_selection(self, crln):
        from copy import copy

        pairs = copy(crln)
        selection = []
        while pairs != []:
            temp_pairs = []
            degs = self._node_degrees(pairs)
            candid = degs[0][0]
            selection.append(candid)
            for p in pairs:
                if candid not in p:
                    temp_pairs.append(p)
            pairs = temp_pairs
        return set(selection)

    def fit(self, X, y=None):
        """
        Finds the Pearson correlation among all features, selects the pairs with absolute value of correlation above
        the given threshold and selects a minimal set of features with low correlation

        With fewer than two features there is no pair to prune: ``numpy.corrcoef``
        returns a scalar there, so the matrix walk would fail on its shape. The
        selector keeps every feature instead (an all-kept answer, not an error).

        :param X: Training data
        :param y: Target values (default: `None`)
        :return: `self`
        """

        from numpy import corrcoef

        n = X.shape[1]
        if n < 2:
            self.indices = list(range(n))
            return self
        crln = corrcoef(X.transpose())
        pairs, nodes = self._high_corr(crln)
        sel_features = self._minimal_selection(pairs)
        self.indices = list(set(range(n)).difference(nodes).union(sel_features))
        self.indices.sort()
        return self

    def transform(self, X):
        """Keep the uncorrelated features, preserving the input container."""
        columns = list(self.indices)
        if hasattr(X, "iloc"):
            return X.iloc[:, columns]
        return X[:, columns]
