"""Audit the curated component catalog against the classes it names.

``api/experiment_catalog.py`` is a hand-written table of fully-qualified class
names and search-space specs. Three ways a row can be wrong, all of them
user-visible failures rather than cosmetic ones:

1. the FQN does not resolve (a moved module — feature-engine moved
   ``AddMissingIndicator`` between releases);
2. the class cannot be instantiated without arguments, so it cannot be a letter
   at all (``AML._new_estimator`` calls ``cls()``);
3. a ``params`` key is not a constructor parameter — the search aborts with
   ``Unknown search parameter 'x' for Pipeline`` before evaluating anything
   (``structsearch._validate_search_space``) — or a value the spec can sample is
   not one the parameter accepts (a tuple-typed parameter, a wrong enum member
   such as feature-engine's ``"quantiles"`` vs ``"quantile"``, ``degree >=
   n_knots``).

This script exercises all three against a small synthetic frame: it imports each
row, checks the constructor and the static shape of every spec, then fits the
component with the spec's **corner values** (low / mid / high for numbers, every
item for categoricals, capped at ``MAX_COMBINATIONS`` per row) inside a pipeline
shaped like the row's role.

Rows whose pack is not installed are reported as ``skip``; CI installs
``requirements-extras.txt``, so there they are all audited.

Usage::

    env -u PYTHONPATH ./.venv/bin/python scripts/audit_component_catalog.py
    env -u PYTHONPATH ./.venv/bin/python scripts/audit_component_catalog.py --json
    env -u PYTHONPATH ./.venv/bin/python scripts/audit_component_catalog.py --only sklego

Exit status is 0 when every installed row passes, 1 otherwise. The pytest
wrapper is ``tests/test_component_catalog_audit.py``.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import itertools
import json
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # allow `python scripts/...` from anywhere
    sys.path.insert(0, str(_REPO_ROOT))

from api.experiment_catalog import EXPERIMENT_COMPONENTS, is_frame_native, library_for  # noqa: E402
from SKSurrogate.deps import is_available  # noqa: E402

#: Frame-native transformers keep their input categorical (they group levels,
#: impute them or match them), so the probe follows them with a numeric encoder
#: before the model. Everything else in the roster already emits numbers.
_OBJECT_PRESERVING = frozenset(
    {
        "feature_engine.encoding.rare_label.RareLabelEncoder",
        "feature_engine.imputation.categorical.CategoricalImputer",
        "feature_engine.preprocessing.match_categories.MatchCategories",
    }
)

#: Rows are fitted at most this many parameter combinations (corner values come
#: first, so the cap only trims large cartesian products).
MAX_COMBINATIONS = 12

#: Fit budget per combination; a component slower than this on synthetic data is
#: not something a search can afford to tune anyway.
FIT_SECONDS = 25

#: Parameters whose value must not exceed the number of columns: the audit frame
#: is widened for these instead of silently failing a valid row.
COLUMN_COUNT_PARAMS = frozenset({"n_components", "k"})

#: Column cap for the synthetic frame (keeps the booby-trapped rows fast).
MAX_FEATURES = 60


# ---------------------------------------------------------------------------
# synthetic frames
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _frames(width: int) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    from sklearn.datasets import make_classification, make_regression

    Xr, yr = make_regression(
        n_samples=max(96, width), n_features=width, noise=3.0, random_state=0
    )
    # Imbalanced on purpose: resamplers (SMOTE/ADASYN's sampling_strategy is a
    # minority:majority ratio, so it refuses to act on balanced data) and tree
    # models are both exercised realistically.
    Xc, yc = make_classification(
        n_samples=max(96, width),
        n_features=width,
        n_informative=max(3, width // 2),
        n_redundant=0,
        n_classes=2,
        weights=[0.75, 0.25],
        random_state=0,
    )
    columns = pd.Index([f"x{index}" for index in range(width)], dtype=object)
    return {
        "float": (pd.DataFrame(Xr, columns=columns), pd.Series(yr, name="target")),
        "label": (pd.DataFrame(Xc, columns=columns), pd.Series(yc, name="target")),
    }


@lru_cache(maxsize=8)
def _mixed_frame(width: int) -> tuple[pd.DataFrame, pd.Series]:
    """A classification frame with three genuine *string* columns.

    The default ``_frames`` are all numeric, so a categorical encoder fails with
    feature-engine's "No categorical variables found" and the audit could never
    exercise the raw-frame rows. Levels are repeated so rare-label / frequency
    encoders see a realistic distribution.
    """
    X, y = _frames(width)["label"]
    X = X.copy()
    rng = np.random.RandomState(0)
    for column in list(X.columns)[:3]:
        X[column] = rng.choice(["alpha", "beta", "gamma"], size=len(X))
    return X, y


def _frame_width(specs: dict[str, dict]) -> int:
    """Columns needed by this row: at least 8, widened for column-count params."""
    width = 8
    for name, spec in specs.items():
        if name in COLUMN_COUNT_PARAMS and spec.get("type") in ("integer", "real"):
            high = spec.get("high")
            if isinstance(high, (int, float)):
                width = max(width, int(round(high)) + 1)
    return min(width, MAX_FEATURES)


# ---------------------------------------------------------------------------
# spec sampling
# ---------------------------------------------------------------------------
def _values_for(spec: dict) -> list[Any]:
    """Candidate values for one parameter: corners for numbers, all items for enums."""
    stype = spec.get("type")
    if stype == "categorical":
        return list(spec.get("items") or [])
    low, high = spec.get("low"), spec.get("high")
    if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
        return []
    if stype == "integer":
        low_i, high_i = int(round(low)), int(round(high))
        return sorted({low_i, (low_i + high_i) // 2, high_i})
    if stype == "real":
        return sorted({float(low), (float(low) + float(high)) / 2.0, float(high)})
    return []


def _combinations(specs: dict[str, dict]) -> list[dict[str, Any]]:
    """Corner-value combinations, bounded by ``MAX_COMBINATIONS``."""
    if not specs:
        return [{}]
    names = list(specs)
    axes = [_values_for(spec) for spec in specs.values()]
    if any(not values for values in axes):
        return []
    combos: list[dict[str, Any]] = []
    for index, picked in enumerate(itertools.product(*axes)):
        if index >= MAX_COMBINATIONS:
            break
        combos.append(dict(zip(names, picked)))
    return combos


# ---------------------------------------------------------------------------
# one row
# ---------------------------------------------------------------------------
def _signature_requires(cls) -> list[str]:
    try:
        sig = inspect.signature(cls.__init__)
    except (ValueError, TypeError):
        return []
    return [
        name
        for name, parameter in sig.parameters.items()
        if name not in ("self", "args", "kwargs")
        and parameter.default is inspect.Parameter.empty
        and parameter.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]


def _static_spec_problems(fqn: str, specs: dict[str, dict], defaults: dict[str, Any]) -> list[str]:
    """Reject only combinations that cannot work, whatever the data.

    Anything data-dependent (a string parameter whose alternative spelling is a
    float, a numeric parameter with a small discrete set of legal values) is left
    to the fit probe, which is authoritative — a static rule that guesses there
    produces false failures on rows that are in fact fine.
    """
    problems: list[str] = []
    for name, spec in specs.items():
        if name not in defaults:
            problems.append(f"{fqn}: {name!r} is not a constructor parameter")
            continue
        if not isinstance(spec, dict) or spec.get("type") not in ("real", "integer", "categorical"):
            problems.append(f"{fqn}.{name}: invalid spec {spec!r}")
            continue
        values = _values_for(spec)
        if not values:
            problems.append(f"{fqn}.{name}: spec yields no candidate values")
            continue
        default = defaults[name]
        if isinstance(default, bool):
            # A single-item categorical is a pin, not a sampled axis: it fixes a
            # boolean mode switch the class needs (DecisionTreeEncoder.regression)
            # and is exactly what the Raw editor emits for a pinned scalar. Any
            # wider spec over a boolean would sample a real into a flag.
            pinned_flag = spec.get("type") == "categorical" and len(spec.get("items") or []) == 1
            if not pinned_flag:
                problems.append(
                    f"{fqn}.{name}: boolean parameter — booleans stay in Raw mode, not the catalog"
                )
        elif isinstance(default, (tuple, list, dict)):
            problems.append(
                f"{fqn}.{name}: default is a {type(default).__name__}; "
                "a real/integer/categorical spec cannot express it"
            )
        # No type-agreement rule beyond that: sklearn parameters legitimately
        # accept unions (``max_features`` is a float *or* "sqrt"/"log2",
        # ``sampling_strategy`` is a float *or* "auto"), so the fit probe below
        # decides. A static guess there only produces false failures.
    return problems


def audit_row(row: dict[str, object]) -> list[str]:
    """Return the problems found for one catalog row (empty when it is sound)."""
    fqn = str(row.get("fqn"))
    role = str(row.get("role"))
    task = row.get("task")
    problems: list[str] = []

    if not fqn or "." not in fqn:
        return [f"{fqn!r}: not a fully-qualified class name"]
    if role not in ("estimator", "transformer", "sampler"):
        problems.append(f"{fqn}: unknown role {role!r}")
    if role == "transformer" and task is not None:
        problems.append(f"{fqn}: transformers carry no task tag (got {task!r})")
    if role != "transformer" and task not in ("classification", "regression"):
        problems.append(f"{fqn}: {role} rows need a task tag (got {task!r})")
    for key in ("name", "description"):
        if not str(row.get(key) or "").strip():
            problems.append(f"{fqn}: empty {key}")

    module_name, _, class_name = fqn.rpartition(".")
    if not is_available(module_name):
        return problems  # pack not installed: the rest is unverifiable here
    try:
        cls = getattr(importlib.import_module(module_name), class_name)
    except Exception as exc:  # noqa: BLE001 - report, do not raise
        return problems + [f"{fqn}: cannot import ({type(exc).__name__}: {exc})"]

    required = _signature_requires(cls)
    if required:
        return problems + [
            f"{fqn}: constructor requires {required}; AML instantiates `cls()` (no args)"
        ]

    specs = row.get("params")
    if not isinstance(specs, dict):
        return problems + [f"{fqn}: params must be a dict"]
    problems += _static_spec_problems(fqn, specs, cls().get_params(deep=False))
    if problems:
        return problems  # do not fit a row whose specs are already wrong

    combos = _combinations(specs)
    if not combos:
        return [f"{fqn}: params {list(specs)} produce no combination to test"]

    import signal

    def _timeout(signum, frame):  # noqa: ANN001, ARG001
        raise TimeoutError

    width = _frame_width(specs)
    task_label = task if isinstance(task, str) else None
    previous = signal.signal(signal.SIGALRM, _timeout)
    try:
        for params in combos:
            signal.setitimer(signal.ITIMER_REAL, FIT_SECONDS)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _fit_probe_width(cls, params, role, task_label, width, fqn)
            except TimeoutError:
                problems.append(f"{fqn}: fit exceeded {FIT_SECONDS}s at {params}")
                break
            except Exception as exc:  # noqa: BLE001 - report, do not raise
                problems.append(f"{fqn}: fit failed at {params} ({type(exc).__name__}: {exc})")
                break
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    return problems


def _engine_parameters(estimator, params: dict[str, Any]) -> dict[str, Any]:
    """Apply the search's own parameter repairs before fitting.

    ``SurrogateRandomCV._pin_penalty_solver`` gives an ``l1_ratio=1`` candidate a
    solver that can honour it (lbfgs cannot). Fitting the raw cell instead would
    fail a row that the real search evaluates happily, so the audit borrows the
    engine's rule rather than re-implementing it.
    """
    from types import SimpleNamespace

    from sklearn.pipeline import Pipeline

    from SKSurrogate.structsearch import SurrogateRandomCV

    pipeline = Pipeline([("model", estimator)])
    prefixed = {f"model__{name}": value for name, value in params.items()}
    pinned = SurrogateRandomCV._pin_penalty_solver(
        SimpleNamespace(estimator=pipeline), prefixed
    )
    return {name[len("model__"):]: value for name, value in pinned.items()}


def _fit_probe_width(
    cls,
    params: dict[str, Any],
    role: str,
    task: str | None,
    width: int,
    fqn: str | None = None,
) -> None:
    """Fit one configuration on a frame of ``width`` columns; raises on failure.

    A frame-native transformer is exercised in the shape the ``frame: raw``
    directive runs it: as the first step on a frame that still carries string
    columns, followed (when its output stays categorical) by a numeric encoder
    and then a model.
    """
    from sklearn.base import is_classifier, is_regressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline

    if role == "transformer" and fqn is not None and is_frame_native(fqn):
        X, y = _mixed_frame(width)
        steps: list[tuple[str, Any]] = [("component", cls().set_params(**params))]
        if fqn in _OBJECT_PRESERVING:
            from feature_engine.encoding.count_frequency import CountFrequencyEncoder

            steps.append(("numeric", CountFrequencyEncoder()))
        steps.append(("model", LogisticRegression(max_iter=400)))
        Pipeline(steps).fit(X, y)
        return

    frames = _frames(width)
    if role == "sampler":
        X, y = frames["label"]
        cls().set_params(**params).fit_resample(X, y)
        return
    if role == "transformer":
        for key in ("float", "label"):
            X, y = frames[key]
            try:
                Pipeline([("component", cls().set_params(**params)), ("model", Ridge())]).fit(X, y)
                return
            except ValueError as exc:
                if "No categorical variables" not in str(exc):
                    raise
        return
    est = cls()
    est.set_params(**_engine_parameters(est, params))
    key = "label" if (task == "classification" or is_classifier(est)) else "float"
    if not is_classifier(est) and not is_regressor(est):
        raise AssertionError("row is tagged as an estimator but the class is neither")
    X, y = frames[key]
    est.fit(X, y)
    if len(est.predict(X)) != len(X):
        raise AssertionError("predict did not return one row per input row")


def audit_catalog(rows: Iterable[dict[str, object]] | None = None) -> list[dict[str, Any]]:
    """Audit every row; returns ``[{fqn, library, status, detail}, …]``."""
    records: list[dict[str, Any]] = []
    for row in EXPERIMENT_COMPONENTS if rows is None else rows:
        fqn = str(row.get("fqn"))
        module_name = fqn.rpartition(".")[0]
        if not is_available(module_name):
            records.append(
                {
                    "fqn": fqn,
                    "library": library_for(fqn),
                    "status": "skip",
                    "detail": f"{module_name} not installed",
                }
            )
            continue
        problems = audit_row(row)
        records.append(
            {
                "fqn": fqn,
                "library": library_for(fqn),
                "status": "fail" if problems else "pass",
                "detail": "; ".join(problems),
            }
        )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--only", default="", help="substring filter on fqn or library")
    args = parser.parse_args(argv)

    records = audit_catalog()
    if args.only:
        needle = args.only.lower()
        records = [
            r for r in records if needle in str(r["fqn"]).lower() or needle in str(r["library"])
        ]

    if args.json:
        print(json.dumps(records, indent=1))
    else:
        width = max((len(str(r["fqn"])) for r in records), default=10)
        for record in records:
            print(f"{record['status']:5s} {str(record['fqn']):<{width}}  {record['detail']}")
        counts = {s: sum(r["status"] == s for r in records) for s in ("pass", "fail", "skip")}
        print(f"\npass={counts['pass']} fail={counts['fail']} skip={counts['skip']}")

    failures = [r for r in records if r["status"] == "fail"]
    if failures:
        print(
            "\nFix the catalog, not this audit: an unknown parameter name aborts the whole "
            "search for any user who picks that component.",
            file=sys.stderr,
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
