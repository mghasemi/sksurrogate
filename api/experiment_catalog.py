"""Curated component catalog for the visual search-space editor.

Served by ``GET /api/experiments/components`` (see :mod:`api.routers.experiments`).
Estimators are tagged with their task type so the web UI can filter the library;
transformers and samplers carry no tag or a fixed classification tag respectively.
Parameter specs use exactly the ``ParamSpec`` shapes accepted in a search-space
config, so what the editor shows is what it submits — including pinned scalars
(plain values), which are legal entries.

Rows with ``"preselected": True`` seed the visual editor on first open for that
task (see decision D6). The RF/ExtraTrees rows deliberately reuse
:data:`SKSurrogate.aml.PRESET_PARAM_SPECS` so the visual defaults and the preset
payloads cannot drift apart.

Rows are grouped into *libraries* (``LIBRARY_BY_MODULE``): the curated core
(``sklearn``, ``sksurrogate``, ``imblearn``) plus optional packs installed
through an extra — ``lightgbm``, ``xgboost``, ``rgf``, ``tabicl``, ``lego``
(scikit-lego) and ``feature-engine``. A pack whose package is not installed is
still listed so the editor can name the exact ``pip install`` command; the
Settings page lets a user hide packs they do not use.

Parameters are included only when they materially affect performance *and* map
to a spec-convertible type (real / integer / categorical). Boolean flags
(``SVC.probability``, ``SimpleImputer.add_indicator``), string-valued objectives
(``XGB*.objective``, task-coupled) and non-spec values such as SMOTE's
``sampling_strategy="auto"`` are deliberately absent: they stay available by
pinning scalars in Raw mode.
"""

from __future__ import annotations

from SKSurrogate.aml import PRESET_PARAM_SPECS
from SKSurrogate.deps import extra_for, is_available

# Re-exported: the canonical roster lives in the core package so the engine,
# DataProcess (frame-tolerant bundles / nested CV), this catalog and the tests
# read one list. `import ... as` keeps linters from pruning it as unused.
from SKSurrogate.frame_native import FRAME_NATIVE_COMPONENTS as FRAME_NATIVE_COMPONENTS
from SKSurrogate.frame_native import is_frame_native as is_frame_native

# One row per library entry. ``task`` is set for estimators and samplers only;
# transformers appear under both problem types.
EXPERIMENT_COMPONENTS: list[dict[str, object]] = [
    # --- classification estimators --------------------------------------
    {
        "fqn": "sklearn.linear_model.LogisticRegression",
        "name": "Logistic Regression",
        "role": "estimator",
        "task": "classification",
        "description": "Linear baseline; strong on small, well-scaled data.",
        "params": {
            "C": {"type": "real", "low": 0.01, "high": 10},
            # sklearn >= 1.8 replaced the `penalty` axis with `l1_ratio`
            # (`penalty` is removed in 1.10). The solver is not searched: the
            # estimator defaults to lbfgs, which cannot run an L1 penalty, so the
            # search pins liblinear next to every l1_ratio=1 candidate instead of
            # sampling a cell that can only be recorded `invalid`.
            "l1_ratio": {"type": "categorical", "items": [0.0, 1.0]},
        },
    },
    {
        "fqn": "sklearn.svm.SVC",
        "name": "Support Vector Classifier",
        "role": "estimator",
        "task": "classification",
        "description": "Kernel classifier; O(n^2) training and very sensitive to feature scale. Presets scale automatically; a custom search space must add StandardScaler before it.",
        "requires_scaling": True,
        "params": {
            "C": {"type": "real", "low": 0.01, "high": 10},
            "kernel": {"type": "categorical", "items": ["rbf", "linear"]},
            "gamma": {"type": "categorical", "items": ["scale", "auto"]},
        },
    },
    {
        "fqn": "sklearn.tree.DecisionTreeClassifier",
        "name": "Decision Tree (clf)",
        "role": "estimator",
        "task": "classification",
        "description": "Interpretable single tree; weak alone, useful as a baseline letter.",
        "params": {
            "max_depth": {"type": "integer", "low": 2, "high": 20},
            "min_samples_leaf": {"type": "integer", "low": 1, "high": 20},
        },
    },
    {
        "fqn": "sklearn.ensemble.RandomForestClassifier",
        "name": "Random Forest (clf)",
        "role": "estimator",
        "task": "classification",
        "preselected": True,
        "description": "Bagged trees; the default workhorse for tabular classification.",
        "params": dict(PRESET_PARAM_SPECS),
    },
    {
        "fqn": "sklearn.ensemble.ExtraTreesClassifier",
        "name": "Extra Trees (clf)",
        "role": "estimator",
        "task": "classification",
        "description": "Random splits on both sides; often trades a little accuracy for speed.",
        "params": dict(PRESET_PARAM_SPECS),
    },
    {
        "fqn": "xgboost.XGBClassifier",
        "name": "XGBoost (clf)",
        "role": "estimator",
        "task": "classification",
        "preselected": True,
        "description": "Regularised gradient boosting; a top-3 tabular workhorse.",
        "params": {
            "n_estimators": {"type": "integer", "low": 50, "high": 200},
            "max_depth": {"type": "integer", "low": 2, "high": 10},
            "learning_rate": {"type": "real", "low": 0.01, "high": 0.3},
            "subsample": {"type": "real", "low": 0.6, "high": 1.0},
            "colsample_bytree": {"type": "real", "low": 0.6, "high": 1.0},
            "min_child_weight": {"type": "real", "low": 1, "high": 10},
            "gamma": {"type": "real", "low": 0, "high": 5},
            "reg_alpha": {"type": "real", "low": 0, "high": 10},
            "reg_lambda": {"type": "real", "low": 0, "high": 10},
        },
    },
    {
        "fqn": "lightgbm.LGBMClassifier",
        "name": "LightGBM (clf)",
        "role": "estimator",
        "task": "classification",
        "preselected": True,
        "description": "Leaf-wise gradient boosting; fast, strong on medium/large tables.",
        "params": {
            "n_estimators": {"type": "integer", "low": 50, "high": 200},
            "num_leaves": {"type": "integer", "low": 4, "high": 128},
            "learning_rate": {"type": "real", "low": 0.01, "high": 0.3},
            "max_depth": {"type": "integer", "low": 2, "high": 10},
            "min_child_samples": {"type": "integer", "low": 1, "high": 100},
            "subsample": {"type": "real", "low": 0.6, "high": 1.0},
            "colsample_bytree": {"type": "real", "low": 0.6, "high": 1.0},
            "reg_alpha": {"type": "real", "low": 0, "high": 10},
            "reg_lambda": {"type": "real", "low": 0, "high": 10},
            "boosting_type": {"type": "categorical", "items": ["gbdt", "dart", "goss"]},
        },
    },
    {
        "fqn": "rgf.sklearn.RGFClassifier",
        "name": "RGF (clf)",
        "role": "estimator",
        "task": "classification",
        "description": "Random Gradient Forest; competitive on structured data. `algorithm` uses the verified underscore forms.",
        "params": {
            "algorithm": {"type": "categorical", "items": ["RGF", "RGF_Opt", "RGF_Sib"]},
            "max_leaf": {"type": "categorical", "items": [8, 16, 32, 64]},
            "n_tree_search": {"type": "integer", "low": 1, "high": 10},
            "learning_rate": {"type": "real", "low": 0.05, "high": 0.3},
            "reg_depth": {"type": "integer", "low": 1, "high": 5},
        },
    },
    {
        "fqn": "tabicl.TabICLClassifier",
        "name": "TabICLv2 (clf)",
        "role": "estimator",
        "task": "classification",
        "preselected": False,
        "description": (
            "In-context tabular foundation model (TabICLv2, BSD-3-Clause); best for ~300-100K rows "
            "and <=2K features (pretrained on 300-48K rows, 2-100 cols). Needs the [tabicl] extra "
            "(installs torch); the first fit downloads weights from HF Hub."
        ),
        "params": {
            # Ensemble size: pretrained models are meant to be used as a small
            # ensemble of in-context passes, not a single deep fit.
            "n_estimators": {"type": "integer", "low": 1, "high": 16},
            "feat_shuffle_method": {"type": "categorical", "items": ["none", "shift", "random", "latin"]},
            # Single strings only: the estimator also accepts a list, which is
            # not spec-convertible and stays in Raw mode.
            "norm_methods": {
                "type": "categorical",
                "items": ["none", "power", "quantile", "quantile_rtdl", "robust"],
            },
            "outlier_threshold": {"type": "real", "low": 2.0, "high": 6.0},
            "softmax_temperature": {"type": "real", "low": 0.3, "high": 2.0},
            "class_shuffle_method": {"type": "categorical", "items": ["none", "shift", "random", "latin"]},
        },
    },
    {
        "fqn": "sklego.mixture.gmm_classifier.GMMClassifier",
        "name": "GMM Classifier",
        "role": "estimator",
        "task": "classification",
        "description": "Generative Gaussian-mixture classifier (one mixture per class); a smooth, non-linear alternative to trees.",
        "params": {"n_components": {"type": "integer", "low": 1, "high": 5}},
    },
    {
        "fqn": "sklego.naive_bayes.GaussianMixtureNB",
        "name": "Gaussian Mixture NB",
        "role": "estimator",
        "task": "classification",
        "description": "Naive-Bayes-style classifier that models each class density as a Gaussian mixture.",
        "params": {"n_components": {"type": "integer", "low": 1, "high": 5}},
    },
    {
        "fqn": "sklego.mixture.bayesian_gmm_classifier.BayesianGMMClassifier",
        "name": "Bayesian GMM (clf)",
        "role": "estimator",
        "task": "classification",
        "description": "Bayesian Gaussian mixture; the Dirichlet prior prunes unused components, so wide n_components is safe.",
        "params": {"n_components": {"type": "integer", "low": 1, "high": 5}},
    },
    {
        "fqn": "sklego.neighbors.BayesianKernelDensityClassifier",
        "name": "Bayesian KDE (clf)",
        "role": "estimator",
        "task": "classification",
        "description": "Kernel-density classifier with a Bayesian bandwidth; strong on small, low-dimensional data.",
        "params": {"bandwidth": {"type": "real", "low": 0.05, "high": 1.0}},
    },
    # --- regression estimators ------------------------------------------
    {
        "fqn": "sklearn.linear_model.Ridge",
        "name": "Ridge Regression",
        "role": "estimator",
        "task": "regression",
        "description": "Linear baseline with L2 regularisation.",
        "params": {"alpha": {"type": "real", "low": 0.01, "high": 100}},
    },
    {
        "fqn": "sklearn.svm.SVR",
        "name": "Support Vector Regressor",
        "role": "estimator",
        "task": "regression",
        "description": "Kernel regressor; O(n^2) training and very sensitive to feature scale. Presets scale automatically; a custom search space must add StandardScaler before it.",
        "requires_scaling": True,
        "params": {
            "C": {"type": "real", "low": 0.01, "high": 10},
            "kernel": {"type": "categorical", "items": ["rbf", "linear"]},
            "epsilon": {"type": "real", "low": 0, "high": 0.5},
        },
    },
    {
        "fqn": "sklearn.tree.DecisionTreeRegressor",
        "name": "Decision Tree (reg)",
        "role": "estimator",
        "task": "regression",
        "description": "Interpretable single tree; weak alone, useful as a baseline letter.",
        "params": {
            "max_depth": {"type": "integer", "low": 2, "high": 20},
            "min_samples_leaf": {"type": "integer", "low": 1, "high": 20},
        },
    },
    {
        "fqn": "sklearn.ensemble.RandomForestRegressor",
        "name": "Random Forest (reg)",
        "role": "estimator",
        "task": "regression",
        "preselected": True,
        "description": "Bagged trees; the default workhorse for tabular regression.",
        "params": dict(PRESET_PARAM_SPECS),
    },
    {
        "fqn": "sklearn.ensemble.ExtraTreesRegressor",
        "name": "Extra Trees (reg)",
        "role": "estimator",
        "task": "regression",
        "description": "Random splits on both sides; often trades a little accuracy for speed.",
        "params": dict(PRESET_PARAM_SPECS),
    },
    {
        "fqn": "xgboost.XGBRegressor",
        "name": "XGBoost (reg)",
        "role": "estimator",
        "task": "regression",
        "preselected": True,
        "description": "Regularised gradient boosting; a top-3 tabular workhorse.",
        "params": {
            "n_estimators": {"type": "integer", "low": 50, "high": 200},
            "max_depth": {"type": "integer", "low": 2, "high": 10},
            "learning_rate": {"type": "real", "low": 0.01, "high": 0.3},
            "subsample": {"type": "real", "low": 0.6, "high": 1.0},
            "colsample_bytree": {"type": "real", "low": 0.6, "high": 1.0},
            "min_child_weight": {"type": "real", "low": 1, "high": 10},
            "gamma": {"type": "real", "low": 0, "high": 5},
            "reg_alpha": {"type": "real", "low": 0, "high": 10},
            "reg_lambda": {"type": "real", "low": 0, "high": 10},
        },
    },
    {
        "fqn": "lightgbm.LGBMRegressor",
        "name": "LightGBM (reg)",
        "role": "estimator",
        "task": "regression",
        "preselected": True,
        "description": "Leaf-wise gradient boosting; fast, strong on medium/large tables.",
        "params": {
            "n_estimators": {"type": "integer", "low": 50, "high": 200},
            "num_leaves": {"type": "integer", "low": 4, "high": 128},
            "learning_rate": {"type": "real", "low": 0.01, "high": 0.3},
            "max_depth": {"type": "integer", "low": 2, "high": 10},
            "min_child_samples": {"type": "integer", "low": 1, "high": 100},
            "subsample": {"type": "real", "low": 0.6, "high": 1.0},
            "colsample_bytree": {"type": "real", "low": 0.6, "high": 1.0},
            "reg_alpha": {"type": "real", "low": 0, "high": 10},
            "reg_lambda": {"type": "real", "low": 0, "high": 10},
            "boosting_type": {"type": "categorical", "items": ["gbdt", "dart", "goss"]},
        },
    },
    {
        "fqn": "rgf.sklearn.RGFRegressor",
        "name": "RGF (reg)",
        "role": "estimator",
        "task": "regression",
        "description": "Random Gradient Forest; competitive on structured data. `algorithm` uses the verified underscore forms.",
        "params": {
            "algorithm": {"type": "categorical", "items": ["RGF", "RGF_Opt", "RGF_Sib"]},
            "max_leaf": {"type": "categorical", "items": [8, 16, 32, 64]},
            "n_tree_search": {"type": "integer", "low": 1, "high": 10},
            "learning_rate": {"type": "real", "low": 0.05, "high": 0.3},
            "reg_depth": {"type": "integer", "low": 1, "high": 5},
        },
    },
    {
        "fqn": "tabicl.TabICLRegressor",
        "name": "TabICLv2 (reg)",
        "role": "estimator",
        "task": "regression",
        "preselected": False,
        "description": (
            "In-context tabular foundation model (TabICLv2, BSD-3-Clause); best for ~300-100K rows "
            "and <=2K features (pretrained on 300-48K rows, 2-100 cols). Needs the [tabicl] extra "
            "(installs torch); the first fit downloads weights from HF Hub."
        ),
        "params": {
            "n_estimators": {"type": "integer", "low": 1, "high": 16},
            "feat_shuffle_method": {"type": "categorical", "items": ["none", "shift", "random", "latin"]},
            "norm_methods": {
                "type": "categorical",
                "items": ["none", "power", "quantile", "quantile_rtdl", "robust"],
            },
            "outlier_threshold": {"type": "real", "low": 2.0, "high": 6.0},
        },
    },
    {
        "fqn": "sklego.linear_model.LADRegression",
        "name": "LAD Regression",
        "role": "estimator",
        "task": "regression",
        "description": "Least-absolute-deviation regression; robust to outliers in the target. Regularised with alpha.",
        "params": {"alpha": {"type": "real", "low": 0.0, "high": 1.0}},
    },
    {
        "fqn": "sklego.linear_model.QuantileRegression",
        "name": "Quantile Regression",
        "role": "estimator",
        "task": "regression",
        "description": "Pinball-loss regression at a tunable quantile; predicts a conditional quantile instead of the mean.",
        "params": {
            "quantile": {"type": "real", "low": 0.35, "high": 0.65},
            "alpha": {"type": "real", "low": 0.0, "high": 1.0},
        },
    },
    {
        "fqn": "sklego.linear_model.ImbalancedLinearRegression",
        "name": "Imbalanced Linear (reg)",
        "role": "estimator",
        "task": "regression",
        "description": "Asymmetric-loss linear regression: over-prediction is punished by a tunable factor, under-prediction by alpha.",
        "params": {
            "overestimation_punishment_factor": {"type": "real", "low": 1.0, "high": 50.0},
            "alpha": {"type": "real", "low": 0.0, "high": 1.0},
        },
    },
    {
        "fqn": "sklego.linear_model.DeadZoneRegressor",
        "name": "Dead-Zone Regression",
        "role": "estimator",
        "task": "regression",
        "description": "Linear regression whose predictions are flattened to zero inside a threshold band; useful for sparse targets.",
        "params": {"threshold": {"type": "real", "low": 0.0, "high": 1.0}},
    },
    {
        "fqn": "sklego.linear_model.LowessRegression",
        "name": "LOWESS Regression",
        "role": "estimator",
        "task": "regression",
        "description": "Locally weighted least squares; non-parametric and smooth, but scales poorly with rows.",
        "params": {"sigma": {"type": "integer", "low": 1, "high": 3}},
    },
    # --- resamplers (classification only; AML places samplers first) ----
    {
        "fqn": "imblearn.over_sampling.SMOTE",
        "name": "SMOTE",
        "role": "sampler",
        "task": "classification",
        "description": "Synthesises minority samples. `sampling_strategy` is a real ratio here; the string \"auto\" stays in Raw mode.",
        "params": {
            "k_neighbors": {"type": "integer", "low": 3, "high": 15},
            "sampling_strategy": {"type": "real", "low": 0.5, "high": 1.0},
        },
    },
    {
        "fqn": "imblearn.over_sampling.ADASYN",
        "name": "ADASYN",
        "role": "sampler",
        "task": "classification",
        "description": "Synthesises minority samples, concentrated where the class boundary is hardest.",
        "params": {
            "n_neighbors": {"type": "integer", "low": 3, "high": 20},
            "sampling_strategy": {"type": "real", "low": 0.5, "high": 1.0},
        },
    },
    {
        "fqn": "imblearn.under_sampling.RandomUnderSampler",
        "name": "Random Under-Sampler",
        "role": "sampler",
        "task": "classification",
        "description": "Drops majority-class samples down to the minority count (imblearn's \"auto\"). An exact target ratio stays in Raw mode: any ratio below the dataset's own imbalance asks the sampler to *generate* majority samples, which it cannot.",
        "params": {},
    },
    # --- transformers (shared by both problem types) ---------------------
    {
        "fqn": "sklearn.preprocessing.StandardScaler",
        "name": "Standard Scaler",
        "role": "transformer",
        "description": "Zero-mean, unit-variance scaling. No searchable parameters. Presets scale numerics per fold automatically; a custom search space must add this before a scale-sensitive estimator (SVC, SVR).",
        "params": {},
    },
    {
        "fqn": "sklearn.preprocessing.RobustScaler",
        "name": "Robust Scaler",
        "role": "transformer",
        "description": "Median/IQR scaling; tolerant of outliers. No searchable parameters.",
        "params": {},
    },
    {
        "fqn": "sklearn.impute.SimpleImputer",
        "name": "Simple Imputer",
        "role": "transformer",
        "description": "Mean/median/most-frequent imputation for missing values.",
        "params": {"strategy": {"type": "categorical", "items": ["mean", "median", "most_frequent"]}},
    },
    {
        "fqn": "sklearn.decomposition.PCA",
        "name": "PCA",
        "role": "transformer",
        "description": "Variance-based dimensionality reduction. Integer component counts here; fractional targets (e.g. 0.95) via Raw mode.",
        "params": {"n_components": {"type": "integer", "low": 2, "high": 32}},
    },
    {
        "fqn": "sklearn.feature_selection.SelectKBest",
        "name": "Select K Best",
        "role": "transformer",
        "description": "Univariate feature ranking; keeps the top-k by score.",
        "params": {"k": {"type": "integer", "low": 2, "high": 50}},
    },
    {
        "fqn": "sklearn.feature_selection.VarianceThreshold",
        "name": "Variance Threshold",
        "role": "transformer",
        "description": "Drops near-constant features. The threshold is in variance units, so set it for roughly unit-scale features (scale first when the raw magnitudes are huge).",
        "params": {"threshold": {"type": "real", "low": 0.0, "high": 0.5}},
    },
    {
        "fqn": "SKSurrogate.SensAprx",
        "name": "Sensitivity Approximation (SALib)",
        "role": "transformer",
        "description": "SKSurrogate's own sensitivity-analysis selector (Sobol/Morris/Delta). Expensive per fit — not preselected.",
        "params": {
            "n_features_to_select": {"type": "integer", "low": 3, "high": 20},
            "method": {"type": "categorical", "items": ["sobol", "morris", "delta-mmnt"]},
        },
    },
    {
        "fqn": "SKSurrogate.CorrelationThreshold",
        "name": "Correlation Threshold",
        "role": "transformer",
        "description": "SKSurrogate's own Pearson-correlation pruning selector; cheap.",
        "params": {"threshold": {"type": "real", "low": 0.5, "high": 0.95}},
    },
    # --- feature-engine transformers (optional extra: [feature-engine]) ---
    # Numerical transforms only. feature-engine applies `variables=None` as "every
    # numeric column", which is what an unparameterised catalog row can offer; its
    # categorical encoders are deliberately absent because the API one-hot-encodes
    # categorical columns before the search space runs (see dev-notes/
    # component-libraries-plan.md §4.1). Row-dropping transformers
    # (DropMissingData, OutlierTrimmer) are absent too: sklearn filters y with
    # nothing, so a shrinking X breaks the fold with a length mismatch.
    {
        "fqn": "feature_engine.imputation.mean_median.MeanMedianImputer",
        "name": "Mean/Median Imputer",
        "role": "transformer",
        "description": "Fills missing values with the column mean or median; applies to every numeric feature and is fitted per fold, so no leakage.",
        "params": {"imputation_method": {"type": "categorical", "items": ["mean", "median"]}},
    },
    {
        "fqn": "feature_engine.imputation.arbitrary_number.ArbitraryNumberImputer",
        "name": "Arbitrary-Number Imputer",
        "role": "transformer",
        "description": "Fills missing values with a fixed number (e.g. -1 or 0) so 'missing' stays a distinct level for trees.",
        "params": {"arbitrary_number": {"type": "integer", "low": -1, "high": 10}},
    },
    {
        "fqn": "feature_engine.imputation.missing_indicator.AddMissingIndicator",
        "name": "Missing Indicator",
        "role": "transformer",
        "description": "Adds a 0/1 column per feature that contains missing values; a no-op when the data has none.",
        "params": {},
    },
    {
        "fqn": "feature_engine.outliers.winsorizer.Winsorizer",
        "name": "Winsorizer (capping)",
        "role": "transformer",
        "description": "Caps extreme values at gaussian/IQR/quantile fences instead of dropping rows, so no sample is lost. `fold` stays at feature-engine's own default.",
        "params": {
            # feature-engine spells the plural "quantiles"; the singular is
            # rejected at fit time (scripts/audit_component_catalog.py pins it).
            "capping_method": {"type": "categorical", "items": ["gaussian", "iqr", "quantiles"]},
            "tail": {"type": "categorical", "items": ["left", "right", "both"]},
        },
    },
    {
        "fqn": "feature_engine.discretisation.equal_frequency.EqualFrequencyDiscretiser",
        "name": "Equal-Frequency Binning",
        "role": "transformer",
        "description": "Sorts each feature into q equal-frequency bins and returns integer codes; tree-friendly, scale it for linear models.",
        "params": {"q": {"type": "integer", "low": 3, "high": 10}},
    },
    {
        "fqn": "feature_engine.discretisation.equal_width.EqualWidthDiscretiser",
        "name": "Equal-Width Binning",
        "role": "transformer",
        "description": "Sorts each feature into equal-width bins and returns integer codes.",
        "params": {"bins": {"type": "integer", "low": 3, "high": 10}},
    },
    {
        "fqn": "feature_engine.discretisation.geometric_width.GeometricWidthDiscretiser",
        "name": "Geometric-Width Binning",
        "role": "transformer",
        "description": "Geometrically spaced bins, so a long right tail keeps resolution; returns integer codes.",
        "params": {"bins": {"type": "integer", "low": 3, "high": 10}},
    },
    {
        "fqn": "feature_engine.scaling.mean_normalization.MeanNormalizationScaler",
        "name": "Mean Normalisation",
        "role": "transformer",
        "description": "Scales as (x - mean) / (max - min); keeps the shape of the distribution and is bounded near [-1, 1].",
        "params": {},
    },
    {
        "fqn": "feature_engine.transformation.yeojohnson.YeoJohnsonTransformer",
        "name": "Yeo-Johnson Transform",
        "role": "transformer",
        "description": "Fits a sign-safe power transform per feature (works with negative and zero values, unlike Box-Cox).",
        "params": {},
    },
    {
        "fqn": "feature_engine.transformation.log.LogCpTransformer",
        "name": "Log(1+|x|) Transform",
        "role": "transformer",
        "description": "Sign-preserving log of (1 + |x|); safe on columns that cross zero, where a plain LogTransformer raises.",
        "params": {},
    },
    {
        "fqn": "feature_engine.transformation.arcsinh.ArcSinhTransformer",
        "name": "ArcSinh Transform",
        "role": "transformer",
        "description": "Inverse-hyperbolic-sine transform; log-like for large magnitudes and near-linear around zero.",
        "params": {},
    },
    {
        "fqn": "feature_engine.selection.drop_constant_features.DropConstantFeatures",
        "name": "Drop Constant Features",
        "role": "transformer",
        "description": "Removes features whose values barely change (tolerance-based); cheap pre-filter before a wider pipeline.",
        "params": {},
    },
    {
        "fqn": "feature_engine.selection.drop_duplicate_features.DropDuplicateFeatures",
        "name": "Drop Duplicate Features",
        "role": "transformer",
        "description": "Removes features that are exact duplicates of another column.",
        "params": {},
    },
    {
        "fqn": "feature_engine.selection.drop_correlated_features.DropCorrelatedFeatures",
        "name": "Drop Correlated Features",
        "role": "transformer",
        "description": "Drops one feature from every pair above the correlation threshold; Pearson/Spearman/Kendall.",
        "params": {
            "threshold": {"type": "real", "low": 0.7, "high": 0.99},
            "method": {"type": "categorical", "items": ["pearson", "spearman", "kendall"]},
        },
    },
    {
        "fqn": "feature_engine.selection.smart_correlation_selection.SmartCorrelatedSelection",
        "name": "Smart Correlated Selection",
        "role": "transformer",
        "description": "From each correlated group keeps the best column by missing-value count, cardinality or variance. The model-based method is excluded because its scorer is task-coupled.",
        "params": {
            "threshold": {"type": "real", "low": 0.7, "high": 0.99},
            "selection_method": {
                "type": "categorical",
                "items": ["missing_values", "cardinality", "variance"],
            },
        },
    },
    # --- feature-engine categorical encoders (frame: raw) -----------------
    # These rows only run under the `"frame": "raw"` search-space directive: the
    # default path one-hot encodes categoricals before the user's pipeline starts,
    # so an encoder would find no categorical column left. Under the directive the
    # encoder is the pipeline's first step; `FRAME_NATIVE_COMPONENTS` is the
    # allowlist the API, the engine and the audit share.
    {
        "fqn": "feature_engine.encoding.one_hot.OneHotEncoder",
        "name": "One-Hot Encoder (FE)",
        "role": "transformer",
        "description": "feature-engine one-hot; only available under the raw-frame directive, where it is the pipeline's first step. `drop_last` stays a Raw-mode pin.",
        "params": {},
    },
    {
        "fqn": "feature_engine.encoding.count_frequency.CountFrequencyEncoder",
        "name": "Count/Frequency Encoder",
        "role": "transformer",
        "description": "Replaces each level with its count or relative frequency; frame-native — use it as the first step in a raw-frame search space.",
        "params": {"encoding_method": {"type": "categorical", "items": ["count", "frequency"]}},
    },
    {
        "fqn": "feature_engine.encoding.mean_encoding.MeanEncoder",
        "name": "Mean (Target) Encoder",
        "role": "transformer",
        "description": "Target mean per level, smoothed; fitted inside each CV fold, so the mapping never sees validation rows. Raw-frame first step only.",
        "params": {"smoothing": {"type": "real", "low": 0.0, "high": 5.0}},
    },
    {
        "fqn": "feature_engine.encoding.woe.WoEEncoder",
        "name": "Weight-of-Evidence Encoder",
        "role": "transformer",
        "description": "Weight of evidence per level; binary classification only (the target must have two classes). Raw-frame first step.",
        "params": {},
    },
    {
        "fqn": "feature_engine.encoding.rare_label.RareLabelEncoder",
        "name": "Rare Label Encoder",
        "role": "transformer",
        "description": "Groups infrequent levels under one label. Output stays categorical, so follow it with a numeric encoder in the same pipeline.",
        "params": {
            "tol": {"type": "real", "low": 0.0, "high": 0.1},
            "n_categories": {"type": "integer", "low": 2, "high": 10},
        },
    },
    {
        "fqn": "feature_engine.encoding.decision_tree.DecisionTreeEncoder",
        "name": "Decision-Tree Encoder",
        "role": "transformer",
        "description": "Encodes each level with cross-validated decision-tree predictions. `regression` is pinned to false (a one-item categorical) because the class refuses a binary target otherwise.",
        "params": {
            "cv": {"type": "integer", "low": 2, "high": 5},
            "regression": {"type": "categorical", "items": [False]},
        },
    },
    {
        "fqn": "feature_engine.encoding.ordinal.OrdinalEncoder",
        "name": "Ordinal Encoder (FE)",
        "role": "transformer",
        "description": "Maps levels to integers, either ordered by the target or arbitrarily; frame-native first step.",
        "params": {"encoding_method": {"type": "categorical", "items": ["ordered", "arbitrary"]}},
    },
    {
        "fqn": "feature_engine.encoding.similarity_encoder.StringSimilarityEncoder",
        "name": "String Similarity Encoder",
        "role": "transformer",
        "description": "Encodes a level by its character-level similarity to the frequent levels; useful for free-text columns such as surnames. Frame-native first step.",
        "params": {"top_categories": {"type": "integer", "low": 2, "high": 10}},
    },
    {
        "fqn": "feature_engine.imputation.categorical.CategoricalImputer",
        "name": "Categorical Imputer",
        "role": "transformer",
        "description": "Fills missing categorical values (a fixed label or the most frequent level). Output stays categorical, so follow it with a numeric encoder.",
        "params": {"imputation_method": {"type": "categorical", "items": ["missing", "frequent"]}},
    },
    {
        "fqn": "feature_engine.preprocessing.match_categories.MatchCategories",
        "name": "Match Categories",
        "role": "transformer",
        "description": "Restricts levels to the ones seen at fit time (unseen become NaN). Output stays categorical: use it before a numeric encoder.",
        "params": {},
    },
    # --- scikit-lego transformers (optional extra: [lego]) ---------------
    {
        "fqn": "sklego.preprocessing.columncapper.ColumnCapper",
        "name": "Column Capper",
        "role": "transformer",
        "description": "Clips every feature at a fitted quantile range (5-95% by default). `quantile_range` is a tuple, so the default is used rather than searched.",
        "params": {},
    },
    {
        "fqn": "sklego.preprocessing.monotonicspline.MonotonicSplineTransformer",
        "name": "Monotonic Spline",
        "role": "transformer",
        "description": "Monotone B-spline basis expansion per feature; adds columns, so give the pipeline a selector or a regularised model.",
        "params": {
            "n_knots": {"type": "integer", "low": 3, "high": 8},
            "degree": {"type": "integer", "low": 1, "high": 3},
        },
    },
    {
        "fqn": "sklego.preprocessing.intervalencoder.IntervalEncoder",
        "name": "Interval Encoder",
        "role": "transformer",
        "description": "Supervised binning: each feature is cut into n_chunks intervals whose levels are fitted against the target. Regression-oriented (y-aware).",
        "params": {"n_chunks": {"type": "integer", "low": 3, "high": 10}},
    },
    {
        "fqn": "sklego.preprocessing.randomadder.RandomAdder",
        "name": "Random Adder",
        "role": "transformer",
        "description": "Adds Gaussian noise to a copy of the features during fit — regularisation by augmentation. Noise scale is searched.",
        "params": {"noise": {"type": "real", "low": 0.01, "high": 0.2}},
    },
    {
        "fqn": "sklego.preprocessing.projections.OrthogonalTransformer",
        "name": "Orthogonal Transform",
        "role": "transformer",
        "description": "Decorrelates features by an orthogonal transform fitted on X; preserves distances, unlike PCA.",
        "params": {},
    },
]

#: FQN root module → the component library a row belongs to. The web UI groups
#: and filters the library panel by this label, and the Settings page stores the
#: user's enabled set against it; deriving it here (rather than repeating a
#: ``library`` key 58 times) keeps the table terse without making the browser
#: parse class names. Keep in sync with ``EXTRA_FOR_MODULE`` in
#: :mod:`SKSurrogate.deps` for the optional ones.
LIBRARY_BY_MODULE: dict[str, str] = {
    "sklearn": "sklearn",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "rgf": "rgf",
    "tabicl": "tabicl",
    "imblearn": "imblearn",
    "sklego": "lego",
    "feature_engine": "feature-engine",
    "SKSurrogate": "sksurrogate",
}


def library_for(fqn: str) -> str | None:
    """Return the library id for a row's FQN (``None`` when unmapped)."""
    return LIBRARY_BY_MODULE.get(str(fqn).split(".")[0])


def components_for_task(task: str | None) -> list[dict[str, object]]:
    """Components whose role fits ``task``; transformers always qualify."""
    out = []
    for row in EXPERIMENT_COMPONENTS:
        if row.get("role") == "transformer" or row.get("task") == task:
            out.append(row)
    return out


def annotate_availability(rows: list[dict[str, object]] | None = None) -> list[dict[str, object]]:
    """Return catalog rows annotated with whether their backend is installed.

    Estimator rows name a class by FQN (``xgboost.XGBClassifier``) and are
    resolved lazily at search-space build time. Optional backends are no longer
    hard dependencies of the package, so the UI must be able to show which rows
    the current environment can actually run — otherwise a user builds a search
    space and only learns about the missing package when the job fails.

    Each returned row is a copy carrying:

    ``library``
        The component library the row belongs to (``sklearn``, ``xgboost``,
        ``lego``, ``feature-engine``, …), so the editor can group/filter by
        library and the Settings page can enable or disable a whole pack.
    ``available``
        ``True`` when the row's top-level module can be imported.
    ``install_extra``
        The ``sksurrogate[...]`` extra that provides it (``None`` for core
        modules such as ``sklearn``), so the UI can print the exact command.
    ``frame_native``
        ``True`` when the row may be the first step of a ``"frame": "raw"``
        search space (see :data:`SKSurrogate.frame_native.FRAME_NATIVE_COMPONENTS`).
        The ``available`` annotation and this one are computed here so the UI
        never parses class names itself.

    Probing happens per request rather than at import time, so installing an
    extra takes effect without restarting the API.
    """
    source = EXPERIMENT_COMPONENTS if rows is None else rows
    out: list[dict[str, object]] = []
    cache: dict[str, bool] = {}
    for row in source:
        module = str(row["fqn"]).split(".")[0]
        if module not in cache:
            cache[module] = is_available(module)
        out.append(
            {
                **row,
                "library": library_for(str(row["fqn"])),
                "available": cache[module],
                "install_extra": extra_for(module),
                "frame_native": is_frame_native(str(row["fqn"])),
            }
        )
    return out


def validate_catalog() -> list[str]:
    """Return a list of structural problems (empty when the table is sound)."""
    problems: list[str] = []
    seen: set[str] = set()
    for row in EXPERIMENT_COMPONENTS:
        fqn = str(row["fqn"])
        if fqn in seen:
            problems.append(f"duplicate fqn {fqn}")
        seen.add(fqn)
        if library_for(fqn) is None:
            problems.append(f"{fqn}: no library mapping for module {fqn.split('.')[0]!r}")
        if not isinstance(row.get("params"), dict):
            problems.append(f"{fqn}: params must be a dict")
            continue
        for pname, spec in row["params"].items():
            stype = spec.get("type")
            if stype in ("real", "integer"):
                if not (isinstance(spec.get("low"), (int, float)) and isinstance(spec.get("high"), (int, float))):
                    problems.append(f"{fqn}.{pname}: real/integer specs need low/high")
            elif stype == "categorical":
                if not isinstance(spec.get("items"), list) or not spec["items"]:
                    problems.append(f"{fqn}.{pname}: categorical specs need non-empty items")
            else:
                problems.append(f"{fqn}.{pname}: unknown spec type {stype!r}")
    return problems
