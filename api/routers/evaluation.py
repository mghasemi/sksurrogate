"""Evaluation endpoints: per-bundle learning curves across relevant metrics.

The Evaluation page compares each bundle's stored metrics side by side; this
router adds the complementary *learning curve* view — how a chosen metric
evolves as the training set grows. Curves are produced by scikit-learn's
``learning_curve`` on the bundle's own estimator and the task's stored train
partition, using the cross-validation splitter persisted for the task.

Endpoints:

- ``/metrics``          → relevant metrics for the task's problem family (cheap)
- ``/learning-curves``  → the curves themselves for one metric (expensive)
- ``/nested-cv``        → nested cross-validation evaluation as a background job
- ``/{version}/curves`` → diagnostic curves (ROC, calibration, gain, lift), computed
                          server-side without matplotlib; classification bundles only
"""

from datetime import datetime, timezone
from typing import Any, Literal

import threading
import time

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Depends
from pydantic import BaseModel, Field

from SKSurrogate import (
    BASELINE_METHODS,
    ForecastFeatureBuilder,
    build_cv,
    load_bundle,
    mltrack,
    save_bundle,
)

from ..config import settings
from ..columns import drop_ignored, read_ignored_columns
from ..partitions import resolve_optional_partition, resolve_partition
from ..safety import safe_segment
from ..deps import (
    bad_request,
    finite_or_none,
    not_found,
    open_tracker,
    resolve_bundle,
    unprocessable,
    task_access,
)
from ..jobs import job_manager
from ..training import (
    compute_learning_curve,
    get_registered_target,
    learning_curve_metric_label,
    learning_curve_metric_options,
    problem_family,
    temporal_design_inputs,
    unwrap_temporal_estimator,
)

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"], dependencies=[Depends(task_access)])

#: Cap on how many bundles are inspected when inferring the task's problem family.
_FAMILY_PROBE_LIMIT = 5


def _bundle_versions(task_name):
    """Unregistered bundle versions for a task, most recent first (matches /api/bundles)."""
    bundles_dir = settings.task_bundles_dir(task_name)
    if not bundles_dir.exists():
        return []
    entries = sorted(bundles_dir.glob("*.bundle"), key=lambda path: path.stat().st_mtime, reverse=True)
    return [path.stem for path in entries]


def _load_bundle(task_name, model_version):
    bundle_path = settings.task_bundles_dir(task_name) / (safe_segment(model_version, "model version") + ".bundle")
    if not bundle_path.exists():
        raise not_found("No bundle %r found for task %r" % (model_version, task_name))
    return load_bundle(bundle_path, strict_dependencies=False)


def _detect_family(task_name, model_version=None):
    """Infer Classification/Regression from the task's bundles, or ``None`` when unknown."""
    versions = [model_version] if model_version else _bundle_versions(task_name)[:_FAMILY_PROBE_LIMIT]
    for version in versions:
        try:
            bundle = _load_bundle(task_name, version)
        except HTTPException:
            continue
        family = problem_family(getattr(bundle, "model", None))
        if family is not None:
            return family
    return None


@router.get("/{task_name}/metrics")
def evaluation_metrics(task_name: str, model_version: str | None = None):
    """Relevant learning-curve metrics (and their default) for a task.

    Passing ``model_version`` probes just that bundle instead of scanning the
    task's bundles, which keeps the tab bar cheap to render.
    """
    family = _detect_family(task_name, model_version)
    return {"task_name": task_name, **learning_curve_metric_options(family)}


@router.get("/{task_name}/learning-curves")
def evaluation_learning_curves(
    task_name: str,
    scoring: str = "accuracy",
    pinball_alpha: float | None = None,
    train_partition: str | None = None,
    n_points: int = 5,
    model_versions: str | None = None,
):
    """One cross-validated learning curve per bundle for the requested metric.

    Bundles that cannot produce a curve for this metric (a regression metric on
    a classifier, a non-numeric feature column, too few samples for the stored
    splitter, …) are reported in ``errors`` rather than failing the request, so
    the remaining bundles still render.
    """
    if pinball_alpha is not None and not (
        np.isfinite(pinball_alpha) and 0.0 < pinball_alpha < 1.0
    ):
        raise bad_request("pinball_alpha must be between 0 and 1")
    train_partition = resolve_partition(task_name, train_partition)
    if scoring == "neg_mean_pinball_loss" and pinball_alpha is None:
        raise bad_request(
            "pinball_alpha is required when scoring is 'neg_mean_pinball_loss'"
        )
    if scoring != "neg_mean_pinball_loss" and pinball_alpha is not None:
        raise bad_request(
            "pinball_alpha is only valid when scoring is 'neg_mean_pinball_loss'"
        )

    versions = (
        [version.strip() for version in model_versions.split(",") if version.strip()]
        if model_versions
        else _bundle_versions(task_name)
    )

    series = []
    errors = []
    for version in versions:
        bundle = _load_bundle(task_name, version)
        try:
            series.append(
                compute_learning_curve(
                    bundle,
                    task_name=task_name,
                    scoring=scoring,
                    pinball_alpha=pinball_alpha,
                    train_partition=train_partition,
                    n_points=n_points,
                )
            )
        except HTTPException as exc:
            errors.append({"model_version": version, "detail": str(exc.detail)})
        except Exception as exc:  # scikit-learn failures (bad metric/estimator mix) are per-bundle
            errors.append({"model_version": version, "detail": "%s: %s" % (type(exc).__name__, exc)})

    return {
        "task_name": task_name,
        "scoring": scoring,
        "pinball_alpha": pinball_alpha,
        "scoring_label": learning_curve_metric_label(scoring, pinball_alpha),
        "train_partition": train_partition,
        "n_points": n_points,
        "series": series,
        "errors": errors,
    }


class NestedCVRequest(BaseModel):
    """Nested cross-validation evaluation parameters.

    Exactly one of ``model_version`` / ``alias`` must be provided — the bundle's
    estimator is cloned per fold, so no fitted state from a previous run leaks in.
    The call is expensive (repeats × outer × inner fits), which is why it runs as
    a background job rather than inline.
    ``inner_cv`` and ``outer_cv`` accept integer fold counts or serialized
    scikit-learn splitter specs.
    """

    model_version: str | None = None
    alias: str | None = None
    inner_cv: int | dict = 2
    outer_cv: int | dict = 2
    #: Omitted → the task's registered partition; an explicit name is used as-is.
    train_partition: str | None = None
    validation_partition: str | None = None
    scoring: str | None = None
    pinball_alpha: float | None = Field(default=None, gt=0.0, lt=1.0)
    repeats: int = Field(default=1, ge=1)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)


class BacktestRequest(BaseModel):
    """Rolling-origin backtest parameters for one bundle.

    The bundle's estimator is cloned per fit, so a pre-fitted bundle is fine: the
    backtest refits on the generated design matrix. ``features`` is forwarded to
    ``make_supervised`` (``lags``, ``rolling``, ``diffs``, ``calendar``,
    ``fourier``, ``exogenous``); it must match how the bundle's features were
    built, otherwise the estimator sees a different width.

    Runs as a background job because it fits once per origin.
    """

    model_version: str | None = None
    alias: str | None = None
    horizon: int | None = Field(default=None, ge=1)
    n_splits: int = Field(default=5, ge=1, le=50)
    step: int | None = Field(default=None, ge=1)
    min_train: int | None = Field(default=None, ge=1)
    expanding: bool = True
    refit: str = "every_fold"
    #: ``direct`` labels ``y_{t+horizon}``; ``recursive`` labels ``y_{t+1}`` and
    #: replays the horizon by feeding each prediction back (plan phases P3/P6).
    #: Omitted → the bundle's own serving strategy (an experiment bundle fitted on
    #: one-step labels is recursive); ``direct`` when the bundle is tabular.
    strategy: Literal["direct", "recursive"] | None = None
    scoring: str | None = None
    #: Omitted → the task's registered partition; an explicit name is used as-is.
    train_partition: str | None = None
    features: dict[str, object] = Field(default_factory=dict)
    seasonality: int = Field(default=1, ge=1)
    baselines: list[str] | None = None
    alpha: float = Field(default=0.1, gt=0.0, lt=1.0)
    interval_method: str = "absolute"
    min_residuals: int = Field(default=10, ge=1)
    cost_limit: int = Field(default=64, ge=1, le=512)


def _nested_cv_scorer(scoring, pinball_alpha):
    if scoring == "neg_mean_pinball_loss":
        if pinball_alpha is None:
            raise bad_request(
                "pinball_alpha is required when scoring is 'neg_mean_pinball_loss'"
            )
        from sklearn.metrics import make_scorer, mean_pinball_loss

        return make_scorer(
            mean_pinball_loss,
            alpha=pinball_alpha,
            greater_is_better=False,
        )
    if pinball_alpha is not None:
        raise bad_request(
            "pinball_alpha is only valid when scoring is 'neg_mean_pinball_loss'"
        )
    if scoring is None:
        return None
    if scoring in ("neg_smape",):
        from ..training import build_custom_scorer

        return build_custom_scorer(scoring)[0]

    from sklearn.metrics import get_scorer

    try:
        return get_scorer(scoring)
    except ValueError as exc:
        raise bad_request(str(exc))


def _temporal_cv(cv, label):
    """An order-respecting splitter for a temporal task's nested CV.

    An integer fold count means a *shuffled* ``KFold`` in the generic path, which
    would train on future rows and score past ones. On a temporal task it becomes
    ``TimeSeriesSplit``. No gap is applied: the design's labels are one step ahead
    and its features are already shifted by the declared horizon, so a training
    row's label never reaches past the test row — the gap that multi-step
    labels would need would also make small designs unsplittable.
    An explicit spec must already be order-respecting.
    """
    from sklearn.model_selection import TimeSeriesSplit

    from SKSurrogate.mltrace import cv_is_temporal_safe

    if isinstance(cv, int):
        return TimeSeriesSplit(n_splits=cv)
    if cv_is_temporal_safe(cv):
        return cv
    raise bad_request(
        "%s must be an order-respecting splitter on a temporal task "
        "(TimeSeriesSplit or RollingOriginSplit); a shuffled splitter would score "
        "future rows against past ones." % label
    )


@router.post("/{task_name}/nested-cv")
def run_nested_cv(task_name: str, body: NestedCVRequest):
    """Submit a nested-CV evaluation job for one bundle and return its id immediately.

    The job re-opens the task's tracker on its own (the request context is gone by
    then) and calls ``mltrack.nested_cv_evaluation`` with the bundle's estimator;
    the result — outer/inner scores, per-fold metrics, repeat means, confidence
    interval, and the final validation score when a validation partition exists —
    lands in the job record for the UI to poll.
    """
    if (body.model_version is None) == (body.alias is None):
        raise bad_request("Exactly one of model_version or alias must be provided")

    try:
        inner_cv = build_cv(body.inner_cv)
        outer_cv = build_cv(body.outer_cv)
    except (TypeError, ValueError) as exc:
        raise bad_request("Invalid CV splitter: %s" % exc)
    scoring_fn = _nested_cv_scorer(body.scoring, body.pinball_alpha)

    # Resolve now so a missing bundle fails fast with 404/400, not as a job error.
    bundle = resolve_bundle(
        task_name,
        model_version=body.model_version,
        alias=body.alias,
        strict_dependencies=False,
    )
    with open_tracker(task_name) as tracker:
        temporal_spec = tracker.GetTemporalSpec()
    if temporal_spec is not None:
        # A temporal task has no raw feature column, so the folds run over the
        # generated one-step design and must respect observation order.
        inner_cv = _temporal_cv(inner_cv, "inner_cv")
        outer_cv = _temporal_cv(outer_cv, "outer_cv")

    def _task():
        if temporal_spec is not None:
            estimator = unwrap_temporal_estimator(bundle)
            target, _ = get_registered_target(task_name)
            X_train, y_train = temporal_design_inputs(
                task_name, target, resolve_partition(task_name, body.train_partition)
            )
            validation_partition = resolve_optional_partition(
                task_name, body.validation_partition
            )
            if validation_partition is not None:
                X_valid, y_valid = temporal_design_inputs(
                    task_name, target, validation_partition
                )
            else:
                X_valid, y_valid = None, None
            design = (X_train, y_train, X_valid, y_valid)
        else:
            estimator = bundle.model
            design = None

        with open_tracker(task_name) as tracker:
            result = tracker.nested_cv_evaluation(
                estimator,
                inner_cv=inner_cv,
                outer_cv=outer_cv,
                train_partition=resolve_partition(task_name, body.train_partition),
                validation_partition=resolve_optional_partition(
                    task_name, body.validation_partition
                ),
                scoring=scoring_fn,
                repeats=body.repeats,
                confidence_level=body.confidence_level,
                exclude_columns=read_ignored_columns(task_name),
                design=design,
            )
            tracker_metadata = tracker.GetMetadata()

        partition_history = tracker_metadata.get("dataset_partition_history", {})

        def _clean(value: Any) -> Any:
            # JSON-safe scalars: NaN/inf become null, but strings and booleans are
            # kept as-is. Applying ``finite_or_none`` to every leaf used to null the
            # protocol's own strings (partition names, splitter types), because a
            # non-numeric string cannot be cast to float.
            if isinstance(value, dict):
                return {key: _clean(item) for key, item in value.items()}
            if isinstance(value, list):
                return [_clean(item) for item in value]
            if value is None or isinstance(value, (bool, str, bytes)):
                return value
            if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
                return int(value)
            return finite_or_none(value)

        result = _clean(result)
        result["model_version"] = bundle.model_version
        result["task_name"] = task_name
        result["scoring"] = body.scoring
        result["pinball_alpha"] = body.pinball_alpha
        evaluation_protocol = result.get("evaluation_protocol")
        if isinstance(evaluation_protocol, dict):
            evaluation_protocol["train_fingerprint"] = partition_history.get(
                resolve_partition(task_name, body.train_partition), {}
            ).get("fingerprint")
            evaluation_protocol["validation_fingerprint"] = (
                partition_history.get(
                    resolve_optional_partition(task_name, body.validation_partition), {}
                ).get("fingerprint")
                if evaluation_protocol.get("validation_used")
                else None
            )
        bundle.metadata = dict(bundle.metadata or {})
        evaluations = list(bundle.metadata.get("evaluations", []))
        evaluations.append(
            {
                "type": "nested_cv",
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "protocol": {
                    "inner_cv": body.inner_cv,
                    "outer_cv": body.outer_cv,
                    "train_partition": resolve_partition(task_name, body.train_partition),
                    "validation_partition": resolve_optional_partition(
                        task_name, body.validation_partition
                    ),
                    "scoring": body.scoring,
                    "pinball_alpha": body.pinball_alpha,
                    "repeats": body.repeats,
                    "confidence_level": body.confidence_level,
                },
                "data": {
                    "train_fingerprint": partition_history.get(
                        resolve_partition(task_name, body.train_partition), {}
                    ).get("fingerprint"),
                    "validation_fingerprint": partition_history.get(
                        resolve_optional_partition(
                            task_name, body.validation_partition
                        ), {}
                    ).get("fingerprint"),
                },
                "metrics": {
                    "mean_outer_score": result.get("mean_outer_score"),
                    "final_validation_score": result.get("final_validation_score"),
                },
                "uncertainty": {
                    "repeated_outer_scores": result.get("repeated_outer_scores", []),
                    "confidence_interval": result.get("confidence_interval"),
                    "method": "normal approximation over repeat-level mean outer scores",
                    "informative": body.repeats > 1,
                },
            }
        )
        bundle.metadata["evaluations"] = evaluations[-20:]
        local_bundle_path = (
            settings.task_bundles_dir(task_name) / (safe_segment(bundle.model_version, "model version") + ".bundle")
        )
        registry_bundle_path = (
            settings.registry_dir / task_name / (safe_segment(bundle.model_version, "model version") + ".bundle")
        )
        bundle_paths = (
            (registry_bundle_path, local_bundle_path)
            if body.alias is not None
            else (local_bundle_path, registry_bundle_path)
        )
        bundle_path = next((path for path in bundle_paths if path.exists()), None)
        if bundle_path is None:
            raise FileNotFoundError(
                "Resolved bundle %r has no persistent bundle file"
                % bundle.model_version
            )
        save_bundle(bundle, bundle_path)
        return result

    job_id = job_manager.submit(
        task_name,
        "nested-cv",
        lambda job_id: _task,
        metadata_factory=lambda job_id: {
            "request": {
                **body.model_dump(mode="json"),
                # Record what actually ran, not the unresolved request defaults.
                "train_partition": resolve_partition(task_name, body.train_partition),
                "validation_partition": resolve_optional_partition(
                    task_name, body.validation_partition
                ),
            }
        },
    )
    return {"job_id": job_id, "status": "queued"}



@router.post("/{task_name}/backtest")
def run_backtest(task_name: str, body: BacktestRequest):
    """Submit a rolling-origin backtest for one bundle and return its job id.

    The job re-opens the tracker, builds the design matrix from the registered
    partition with the requested feature configuration, and walks origins forward
    with ``mltrack.backtest``: per-origin truth/prediction records plus pooled,
    per-fold, per-series and per-horizon MAE/RMSE/bias. The result lands in the
    job record and is appended to the bundle's ``evaluations`` metadata.
    """
    if (body.model_version is None) == (body.alias is None):
        raise bad_request("Exactly one of model_version or alias must be provided")
    # A rolling-origin backtest is a *forecast* protocol: each fold trains on a strictly
    # earlier window and scores the next ``horizon`` steps, which only exists once the
    # task declares a time column. Refusing here keeps the answer at the request instead
    # of a queued job that fails after the first fit, and the Evaluation page hides the
    # panel for the same reason (``GET /api/datasets/{task}`` reports ``temporal.declared``).
    get_registered_target(task_name)  # 404 for an unregistered task, before any job
    with open_tracker(task_name) as tracker:
        declares_temporal = tracker.GetTemporalSpec() is not None
    if not declares_temporal:
        raise bad_request(
            "Backtest is a rolling-origin forecast protocol: every fold trains on a strictly "
            "earlier window and scores the next step, which needs a declared time column. "
            "Task %r declares no temporal spec — declare one on the Datasets page (time "
            "column, optional series id) to enable backtesting and multi-step forecasts, or "
            "use Nested CV and Diagnostic curves to evaluate a tabular task." % task_name
        )
    scoring_fn = _nested_cv_scorer(body.scoring, None)
    bundle = resolve_bundle(
        task_name,
        model_version=body.model_version,
        alias=body.alias,
        strict_dependencies=False,
    )

    def _task():
        # Temporal bundles wrap the feature builder inside the pipeline
        # (predict_forecast feeds it raw history). The backtest materializes the
        # design itself from ``features``, so it must refit the bare estimator —
        # fitting the builder on an already-built design fails on missing
        # time/series/target columns.
        estimator = unwrap_temporal_estimator(bundle)
        # Score the estimator on the labels it was fitted for: a one-step model
        # (experiment bundles) is recursive; a bundle without temporal geometry
        # keeps the historical direct default.
        strategy = body.strategy or ((bundle.temporal or {}).get("strategy") or "direct")
        with open_tracker(task_name) as tracker:
            result = tracker.backtest(
                estimator,
                horizon=body.horizon,
                n_splits=body.n_splits,
                step=body.step,
                min_train=body.min_train,
                expanding=body.expanding,
                refit=body.refit,
                strategy=strategy,
                scoring=scoring_fn,
                scoring_label=body.scoring,
                train_partition=resolve_partition(task_name, body.train_partition),
                exclude_columns=read_ignored_columns(task_name),
                feature_kwargs=body.features or None,
                seasonality=body.seasonality,
                baselines=body.baselines if body.baselines is not None else BASELINE_METHODS,
                alpha=body.alpha,
                interval_method=body.interval_method,
                min_residuals=body.min_residuals,
                cost_limit=body.cost_limit,
            )
        result["model_version"] = bundle.model_version
        result["task_name"] = task_name

        # P5: keep the residual calibration on the bundle so serving can emit an
        # interval without re-running the backtest. Only a usable calibration is
        # stored; an unavailable one leaves the field untouched.
        intervals = result.get("intervals") or {}
        if intervals.get("available") and intervals.get("calibration"):
            bundle.interval_calibration = dict(intervals["calibration"])

        bundle.metadata = dict(bundle.metadata or {})
        evaluations = list(bundle.metadata.get("evaluations", []))
        evaluations.append(
            {
                "type": "rolling_origin_backtest",
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "protocol": {
                    "horizon": result["config"]["horizon"],
                    "n_splits": result["config"]["n_splits"],
                    "step": result["config"]["step"],
                    "expanding": result["config"]["expanding"],
                    "refit": result["config"]["refit"],
                    "strategy": result["config"]["strategy"],
                    "scoring": body.scoring,
                    "features": body.features,
                },
                "metrics": {
                    "mean_fold_score": result.get("mean_fold_score"),
                    "pooled": result.get("pooled"),
                },
                # Plan P4.2: every temporal record carries the naive baselines
                # scored on the identical origins, so a bundle can never be read
                # without the comparison that makes its MASE interpretable.
                "baselines": result.get("baselines"),
                "intervals": {
                    "available": bool(intervals.get("available")),
                    "alpha": body.alpha,
                    "method": body.interval_method,
                    "calibration": intervals.get("calibration"),
                },
            }
        )
        bundle.metadata["evaluations"] = evaluations[-20:]
        # Plan P4.2: ``baseline_scores`` is the bundle-level summary of the naive
        # baselines measured on this backtest's origins (seasonal naive always
        # included), so a promotion decision always has the honest comparator.
        if result.get("baselines"):
            bundle.metadata["baseline_scores"] = dict(result["baselines"])
        # The pooled errors are the only honest multi-step MAE/RMSE/MASE/sMAPE a
        # bundle can carry; keeping them in the evaluation record alone left the
        # Bundle metrics table looking as if they were never computed. Persist them
        # with provenance so the table can label the scope.
        pooled = result.get("pooled") or {}
        recorded_at = datetime.now(timezone.utc).isoformat()
        provenance = dict(bundle.metadata.get("metrics_provenance") or {})
        for key in ("mae", "rmse", "mase", "smape"):
            if pooled.get(key) is None:
                continue
            bundle.metrics[key] = float(pooled[key])
            provenance[key] = {
                "source": "rolling_origin_backtest",
                "recorded_at": recorded_at,
                "horizon": result["config"]["horizon"],
                "n_splits": result["config"]["n_splits"],
                "step": result["config"]["step"],
                "strategy": result["config"]["strategy"],
                "scoring": body.scoring,
                "scope": "pooled multi-step forecasts over the walked origins",
            }
        if provenance:
            bundle.metadata["metrics_provenance"] = provenance
        local_bundle_path = (
            settings.task_bundles_dir(task_name)
            / (safe_segment(bundle.model_version, "model version") + ".bundle")
        )
        registry_bundle_path = (
            settings.registry_dir
            / task_name
            / (safe_segment(bundle.model_version, "model version") + ".bundle")
        )
        bundle_paths = (
            (registry_bundle_path, local_bundle_path)
            if body.alias is not None
            else (local_bundle_path, registry_bundle_path)
        )
        bundle_path = next((path for path in bundle_paths if path.exists()), None)
        if bundle_path is None:
            raise FileNotFoundError(
                "Resolved bundle %r has no persistent bundle file"
                % bundle.model_version
            )
        save_bundle(bundle, bundle_path)
        return result

    job_id = job_manager.submit(
        task_name,
        "backtest",
        lambda job_id: _task,
        metadata_factory=lambda job_id: {
            "request": {
                **body.model_dump(mode="json"),
                "train_partition": resolve_partition(task_name, body.train_partition),
            }
        },
    )
    return {"job_id": job_id, "status": "queued"}

def _vote_fractions(model, X_test, classes):
    """Per-class vote fractions of a hard-voting ensemble — its only per-row score.

    ``VotingClassifier(voting="hard")`` exposes neither ``predict_proba`` nor
    ``decision_function``; what it does have is the share of members voting for each
    class, and the argmax of that share *is* its prediction. With two members the scores
    are ``{0, 0.5, 1}``, so a ROC or calibration curve drawn from them is coarse — the
    caller records ``score_source="vote_fraction"`` so the panel can say so.
    """
    estimators = getattr(model, "estimators_", None)
    if not estimators or classes is None:
        return None
    labels = np.asarray(classes)
    votes = np.zeros((len(X_test), len(labels)), dtype=float)
    for estimator in estimators:
        predicted = np.asarray(estimator.predict(X_test))
        for index, label in enumerate(labels):
            votes[:, index] += predicted == label
    return votes / float(len(estimators))


def _class_scores(model, X_test, classes=None, protocol=None):
    """Per-class scores and where they came from: proba, decision function, or votes.

    Returns ``(matrix, source)``; the endpoint reports ``source`` in the evaluation
    protocol so a coarse vote-fraction curve is never read as a calibrated probability.
    """
    proba_error = None
    if hasattr(model, "predict_proba"):
        try:
            proba = np.asarray(model.predict_proba(X_test), dtype=float)
            if proba.ndim == 2 and proba.shape[1] >= 2:
                return proba, "predict_proba"
        except Exception as exc:
            # Keep the reason: a model that *has* predict_proba but failed is a
            # different story from one that exposes no scores at all.
            proba_error = exc
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X_test), dtype=float)
        span = float(scores.max() - scores.min())
        if span <= 0.0:
            raise ValueError("decision function is constant; cannot derive class probabilities")
        return np.column_stack([(scores.max() - scores) / span, (scores - scores.min()) / span]), "decision_function"
    votes = _vote_fractions(model, X_test, classes)
    if votes is not None:
        return votes, "vote_fraction"
    raise ValueError(_no_scores_message(model, proba_error))


def _positive_scores(model, X_test, classes=None):
    """Score of the positive class for ROC/calibration, plus what it came from."""
    matrix, source = _class_scores(model, X_test, classes)
    return np.asarray(matrix[:, 1], dtype=float), source


#: Why a diagnostic curve cannot be drawn, worded so the remedy is in the message.
_NO_CLASS_SCORES = (
    "%s exposes neither predict_proba nor decision_function nor member votes, so "
    "per-class scores cannot be derived from it. Use soft voting, stacking, or a member "
    "with probabilities (e.g. LogisticRegression) to draw ROC, calibration, gain and "
    "lift curves."
)


def _no_scores_message(model, proba_error):
    """The refusal for a scoreless model, including why ``predict_proba`` failed."""
    message = _NO_CLASS_SCORES % type(model).__name__
    if proba_error is not None:
        message += " Its predict_proba failed with %s: %s" % (
            type(proba_error).__name__,
            proba_error,
        )
    return message


def _binary_probabilities(model, X_test, classes=None):
    """Per-class scores of the two classes, for gain and lift.

    Gain and lift rank the test rows by score, so both classes need a per-row value.
    ``VotingClassifier(voting="hard")`` has neither probability nor decision function —
    an unguarded ``decision_function`` call here turned the whole request into a 500 —
    so its member vote fractions are used, and a model with none of the three is refused
    with a message the caller records per curve.
    """
    matrix, _source = _class_scores(model, X_test, classes)
    return np.asarray(matrix[:, 0], dtype=float), np.asarray(matrix[:, 1], dtype=float)


#: Refitting a clone costs one full fit and is the only honest option when no
#: held-out partition is registered. It is remembered per (task, bundle, pool
#: fingerprint) because the UI refetches on every calibration-bin change.
_REFIT_CACHE = {}
_REFIT_LOCK = threading.Lock()


def _bundle_feature_matrix(frame, bundle, task_name, target, model_version, partition):
    """The columns the bundle was fitted on, or a 422 naming the missing ones."""
    expected = [column for column in (bundle.schema or {}) if column in frame.columns]
    missing = [column for column in (bundle.schema or {}) if column not in frame.columns]
    if missing:
        raise unprocessable(
            "Bundle %r expects feature columns absent from partition %r: %s"
            % (model_version, partition, ", ".join(missing))
        )
    if expected:
        return frame[expected]
    return drop_ignored(frame, read_ignored_columns(task_name)).drop(columns=[target])


def _curves_evaluation(
    bundle, task_name, model_version, tracker, pool_partition, splits, target, features, y
):
    """The rows the curves are scored on, and the model that scores them.

    A registered ``validation``/``test`` partition is a genuine holdout, so the
    bundle is scored there as-is. When only the training partition exists the 25%
    slice is *not* a holdout for a bundle fitted on that whole partition: scoring
    the bundle there reported an AUC of 1.000000 on Churn while a fit on the 75%
    scored 0.864737 on the same rows. So a clone is refit on the 75% slice and
    scored on the 25%; ``in_sample_auc`` keeps the bundle's own number on those
    rows so the gap is visible rather than presented as performance.
    """
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    protocol = {
        "pool_partition": pool_partition,
        "holdout_partition": None,
        "unusable_partitions": [],
        "test_fraction": None,
        "random_state": 0,
        "model_refit": False,
        "refit_seconds": None,
        "in_sample_auc": None,
        "holdout_auc": None,
    }
    # A holdout with one class cannot carry an ROC curve, so it is not a holdout
    # for this purpose; reject it by name instead of drawing a meaningless line.
    holdout = None
    holdout_frame = None
    for name in ("validation", "test"):
        if name not in splits:
            continue
        candidate = tracker.get_dataframe(name)
        if target in candidate.columns and candidate[target].nunique() >= 2:
            holdout, holdout_frame = name, candidate
            break
        protocol["unusable_partitions"].append(name)
    if holdout is not None and holdout_frame is not None:
        model = bundle.model
        X_eval = _bundle_feature_matrix(
            holdout_frame, bundle, task_name, target, model_version, holdout
        )
        y_eval = np.asarray(holdout_frame[target])
        protocol["holdout_partition"] = holdout
        # The bundle has not seen the holdout rows, so the optimistic reference has
        # to come from the slice of the training partition it was fitted on.
        reference_x, reference_y = train_test_split(features, y, train_size=0.75, random_state=0)[1::2]
    else:
        X_train, X_eval, y_train, y_eval = train_test_split(
            features, y, train_size=0.75, random_state=0
        )
        key = (task_name, model_version, (splits.get(pool_partition) or {}).get("fingerprint"))
        with _REFIT_LOCK:
            cached = _REFIT_CACHE.get(key)
        if cached is None:
            started = time.perf_counter()
            fitted = clone(bundle.model).fit(X_train, y_train)
            cached = (fitted, time.perf_counter() - started)
            with _REFIT_LOCK:
                _REFIT_CACHE[key] = cached
        model, protocol["refit_seconds"] = cached
        protocol.update(model_refit=True, test_fraction=0.25)
        # Those rows are training rows for the bundle, so its own score on them is
        # exactly the in-sample number this endpoint used to report as the curve.
        reference_x, reference_y = X_eval, y_eval
    try:
        scores, _source = _positive_scores(bundle.model, reference_x)
        protocol["in_sample_auc"] = finite_or_none(roc_auc_score(reference_y, scores))
    except Exception:
        protocol["in_sample_auc"] = None
    return model, X_eval, np.asarray(y_eval), protocol


@router.get("/{task_name}/{model_version}/curves")
def bundle_curves(task_name: str, model_version: str, bins: int = Query(default=10, ge=2, le=50)):
    """Diagnostic curves for one classification bundle, computed without matplotlib.

    The curves are scored on data the bundle did not see. A registered
    ``validation`` or ``test`` partition is used as-is when one exists; otherwise a
    clone is refit on 75% of the pool partition and scored on the remaining 25%,
    because a bundle was fitted on that whole partition and scoring it on a slice
    of its own training rows reports an AUC of 1.0 (see ``_curves_evaluation``).
    Both numbers travel in ``evaluation_protocol`` — ``holdout_auc`` is plotted,
    ``in_sample_auc`` is the leaked one, kept so the gap is visible.

    Rows are sliced to the bundle's own feature schema. ROC and calibration work
    for any classifier; cumulative gain and lift are binary-only — when the
    evaluation rows have more than two classes they are reported in ``errors``
    rather than failing the request.
    """
    bundle = _load_bundle(task_name, model_version)
    family = problem_family(bundle.model)
    if family != "Classification":
        raise unprocessable(
            "Diagnostic curves require a classification bundle; %r is %s"
            % (model_version, family or "not a scikit-learn estimator")
        )

    with open_tracker(task_name) as tracker:
        # Curves need the same feature schema the bundle was fitted on. API
        # tasks store rows per partition and never populate the tracker's
        # X/y, so load the preferred partition here and slice it by the
        # bundle's own schema rather than by the dataset's current ignore
        # list (which may have changed after the bundle was trained).
        splits = tracker.dataset_splits()
        pool_partition = None
        for name in ("train", "validation", "test"):
            if name in splits:
                pool_partition = name
                break
        if pool_partition is None and splits:
            pool_partition = sorted(splits)[0]
        if pool_partition is None:
            raise not_found("No registered data available for task %r" % task_name)
        try:
            frame = tracker.get_dataframe(pool_partition)
        except ValueError as exc:
            raise not_found(str(exc))
        target = tracker.target if isinstance(tracker.target, str) else None
        if not target or target not in frame.columns:
            target = str(frame.columns[-1])
        features = _bundle_feature_matrix(
            frame, bundle, task_name, target, model_version, pool_partition
        )
        y = np.asarray(frame[target])
        model, X_test, y_true, protocol = _curves_evaluation(
            bundle,
            task_name,
            model_version,
            tracker,
            pool_partition,
            splits,
            target,
            features,
            y,
        )
        classes = list(np.unique(y_true))

        curves = {}
        errors = []
        # Where the per-row scores came from: probabilities, a decision function, or a
        # hard-voting ensemble's member vote fractions.
        score_source = None

        # One score vector serves ROC and calibration, so a model that cannot produce one
        # fails both with a single reason instead of two copies of the same message.
        positive = None
        try:
            positive, score_source = _positive_scores(model, X_test, classes)
        except Exception as exc:
            detail = "%s: %s" % (type(exc).__name__, exc)
            errors.append({"curve": "roc", "detail": detail})
            errors.append({"curve": "calibration", "detail": detail})

        if positive is not None:
            # ROC — any classifier with probabilities, a decision function or votes.
            try:
                from sklearn.metrics import auc, roc_curve

                fpr, tpr, _ = roc_curve(y_true, positive)
                curves["roc"] = {
                    "fpr": [finite_or_none(v) for v in fpr.tolist()],
                    "tpr": [finite_or_none(v) for v in tpr.tolist()],
                    "auc": finite_or_none(auc(fpr, tpr)),
                }
            except Exception as exc:
                errors.append({"curve": "roc", "detail": "%s: %s" % (type(exc).__name__, exc)})

            # Calibration — reliability curve plus the histogram of predicted scores.
            try:
                from sklearn.calibration import calibration_curve

                fraction_of_positives, mean_predicted_value = calibration_curve(
                    y_true, positive, n_bins=bins
                )
                counts, edges = np.histogram(positive, bins=bins, range=(0.0, 1.0))
                curves["calibration"] = {
                    "mean_predicted_value": [finite_or_none(v) for v in mean_predicted_value.tolist()],
                    "fraction_of_positives": [finite_or_none(v) for v in fraction_of_positives.tolist()],
                    "histogram_counts": [int(count) for count in counts],
                    "histogram_edges": [finite_or_none(float(edge)) for edge in edges.tolist()],
                }
            except Exception as exc:
                errors.append(
                    {"curve": "calibration", "detail": "%s: %s" % (type(exc).__name__, exc)}
                )

        # Cumulative gain and lift — binary classification only.
        if len(classes) != 2:
            errors.append(
                {
                    "curve": "cumulative_gain",
                    "detail": "Cumulative gain requires exactly 2 classes; found %d" % len(classes),
                }
            )
            errors.append(
                {
                    "curve": "lift",
                    "detail": "Lift requires exactly 2 classes; found %d" % len(classes),
                }
            )
        else:
            try:
                prob_pos0, prob_pos1 = _binary_probabilities(model, X_test, classes)
            except Exception as exc:
                detail = "%s: %s" % (type(exc).__name__, exc)
                errors.append({"curve": "cumulative_gain", "detail": detail})
                errors.append({"curve": "lift", "detail": detail})
            else:
                gain_ok = False
                percentages = gains_class0 = gains_class1 = np.asarray([])
                try:
                    percentages, gains_class0 = mltrack.cumulative_gain_curve(
                        y_true, prob_pos0, pos_label=classes[0]
                    )
                    _, gains_class1 = mltrack.cumulative_gain_curve(
                        y_true, prob_pos1, pos_label=classes[1]
                    )
                    curves["cumulative_gain"] = {
                        "percentages": [finite_or_none(v) for v in percentages.tolist()],
                        "gains_class0": [finite_or_none(v) for v in gains_class0.tolist()],
                        "gains_class1": [finite_or_none(v) for v in gains_class1.tolist()],
                        "class0": str(classes[0]),
                        "class1": str(classes[1]),
                    }
                    gain_ok = True
                except Exception as exc:
                    errors.append(
                        {"curve": "cumulative_gain", "detail": "%s: %s" % (type(exc).__name__, exc)}
                    )

                if gain_ok:
                    try:
                        lift_percentages = percentages[1:]
                        lift_class0 = gains_class0[1:] / lift_percentages
                        lift_class1 = gains_class1[1:] / lift_percentages
                        curves["lift"] = {
                            "percentages": [finite_or_none(v) for v in lift_percentages.tolist()],
                            "lifts_class0": [finite_or_none(v) for v in lift_class0.tolist()],
                            "lifts_class1": [finite_or_none(v) for v in lift_class1.tolist()],
                            "class0": str(classes[0]),
                            "class1": str(classes[1]),
                        }
                    except Exception as exc:
                        errors.append(
                            {"curve": "lift", "detail": "%s: %s" % (type(exc).__name__, exc)}
                        )

    protocol["holdout_auc"] = (curves.get("roc") or {}).get("auc")
    protocol["score_source"] = score_source
    if protocol["model_refit"]:
        reason = (
            "No usable holdout partition (%s has a single class), so "
            % ", ".join(protocol["unusable_partitions"])
            if protocol["unusable_partitions"]
            else "No validation or test partition is registered, so "
        )
        protocol["note"] = (
            reason
            + "a clone of the bundle was refit on the first three quarters of %r and the "
            "curves are scored on the remaining quarter (fit %.1f s). 'in_sample_auc' is "
            "what the bundle itself scores on those same rows; it is not held-out "
            "performance. Decision-function scores may be min-max normalized rather "
            "than calibrated probabilities."
            % (pool_partition, protocol["refit_seconds"] or 0.0)
        )
    else:
        protocol["note"] = (
            "Curves are scored on the registered %r partition, which the bundle was not "
            "fitted on. 'in_sample_auc' is the bundle's score on a slice of the training "
            "partition, kept only to show the gap. Decision-function scores may be "
            "min-max normalized rather than calibrated probabilities."
            % protocol["holdout_partition"]
        )
    return {
        "task_name": task_name,
        "model_version": model_version,
        "evaluation_protocol": {
            **protocol,
            "pool_fingerprint": (splits.get(pool_partition) or {}).get("fingerprint"),
        },
        "bins": bins,
        "n_test_samples": int(len(y_true)),
        "classes": [str(cls) for cls in classes],
        **curves,
        "errors": errors,
    }
