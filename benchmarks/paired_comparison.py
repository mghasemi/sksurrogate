#!/usr/bin/env python3
"""Measured run for the paired-comparison launch post (B5 / #963).

Two problem families, ONE shared fold list per family, compared with
SKSurrogate's own comparison API (``SKSurrogate.compare``):

* paired deltas with percentile bootstrap CIs,
* two-sided Wilcoxon signed-rank, Holm-adjusted across the family,
* Cliff's ordinal effect size (paired form),
* the (score, complexity, cost) Pareto front.

Costs are measured here, not assumed: mean CV fit seconds, median per-row
prediction latency. Complexity is the pickled bundle size on disk.

Run from the sksurrogate repo root:
    .venv/bin/python ~/Code/Professional/Launch/00_reference/paired_comparison_run.py
"""
import json
import pickle
import time

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from SKSurrogate.compare import compare_scores, fitted_parameter_count, pareto_frontier

SEED = 42
N_SPLITS, N_REPEATS = 5, 4  # 20 shared folds per family


def measure(est, X, y, cv, scoring):
    cvres = cross_validate(est, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    est.fit(X, y)  # final fit, for cost measurement only
    latencies = []
    for _ in range(20):
        t0 = time.perf_counter()
        est.predict(X)
        latencies.append((time.perf_counter() - t0) / len(y) * 1000.0)
    return {
        "fold_scores": [float(s) for s in cvres["test_score"]],
        "score_mean": float(np.mean(cvres["test_score"])),
        "score_sd": float(np.std(cvres["test_score"], ddof=1)),
        "fit_time_s": float(np.mean(cvres["fit_time"])),
        "predict_ms_per_row": float(np.median(latencies)),
        "parameters": int(fitted_parameter_count(est)),
        "disk_bytes": int(len(pickle.dumps(est))),
    }


def run_family(label, X, y, cv, scoring, arms, control):
    results = {name: measure(est, X, y, cv, scoring) for name, est in arms.items()}
    stats = compare_scores(
        {name: r["fold_scores"] for name, r in results.items()},
        control=control,
        n_resamples=10000,
        seed=SEED,
    )
    entries = {
        name: {
            "score": r["score_mean"],
            "complexity": r["disk_bytes"],
            "cost": r["fit_time_s"] + r["predict_ms_per_row"] * len(y) / 1000.0,
        }
        for name, r in results.items()
    }
    return {"label": label, "scoring": scoring, "results": results,
            "stats": stats, "pareto": pareto_frontier(entries)}


# --- classification: breast cancer (WDBC) ---------------------------------
Xc, yc = load_breast_cancer(return_X_y=True)
cls = run_family(
    "breast_cancer (WDBC)",
    Xc, yc,
    cv=RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED),
    scoring="accuracy",
    arms={
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "rf": make_pipeline(StandardScaler(), RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
        "hgb": make_pipeline(StandardScaler(), HistGradientBoostingClassifier(
            max_iter=200, random_state=SEED)),
    },
    control="logreg",
)

# --- regression: diabetes (Efron et al.) ----------------------------------
Xr, yr = load_diabetes(return_X_y=True)
reg = run_family(
    "diabetes (Efron et al.)",
    Xr, yr,
    cv=RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED),
    scoring="r2",
    arms={
        "ols": make_pipeline(StandardScaler(), LinearRegression()),
        "rf": make_pipeline(StandardScaler(), RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
        "hgb": make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
            max_iter=200, random_state=SEED)),
    },
    control="ols",
)

print(json.dumps({"classification": cls, "regression": reg,
                  "design": {"cv_splits": N_SPLITS, "cv_repeats": N_REPEATS,
                             "seed": SEED, "n_resamples": 10000}},
                 indent=1))
