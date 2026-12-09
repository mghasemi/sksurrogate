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
        "description": "Kernel classifier; effective on small-to-medium data.",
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
        "description": "Kernel regressor; effective on small-to-medium data.",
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
        "description": "Drops majority-class samples; cheap way to balance very skewed targets.",
        "params": {"sampling_strategy": {"type": "real", "low": 0.3, "high": 1.0}},
    },
    # --- transformers (shared by both problem types) ---------------------
    {
        "fqn": "sklearn.preprocessing.StandardScaler",
        "name": "Standard Scaler",
        "role": "transformer",
        "description": "Zero-mean, unit-variance scaling. No searchable parameters; the engine already scales numerics per fold for presets.",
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
        "description": "Drops near-constant features.",
        "params": {"threshold": {"type": "real", "low": 0.1, "high": 5.0}},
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
]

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

    ``available``
        ``True`` when the row's top-level module can be imported.
    ``install_extra``
        The ``sksurrogate[...]`` extra that provides it (``None`` for core
        modules such as ``sklearn``), so the UI can print the exact command.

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
        out.append({**row, "available": cache[module], "install_extra": extra_for(module)})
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
