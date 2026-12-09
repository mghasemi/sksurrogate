"""Model bundle creation & inspection endpoints.

Phase A ships a synchronous "train baseline" convenience endpoint so bundles
can be produced end-to-end without the async AutoML job infrastructure
(Phase C, see dev-notes/ui-plan.md section 8). Fitting logic is shared with the
Experiments and Retraining routers via ``api.training``.

Phase 3 (dev-notes/ui-gap-implementation-plan.md) adds model preservation
(``PreserveModel`` / ``RecoverModel``), a best-model shortcut, MLflow export,
and raw bundle download.
"""

import json
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, UploadFile
from pydantic import BaseModel
from sklearn.base import is_classifier
from starlette.responses import FileResponse, Response

from SKSurrogate import ModelBundle, export_mlflow, load_bundle, save_bundle, verify_bundle

from .. import auth
from ..bundle_import import import_bundle as admit_bundle
from ..config import settings
from ..safety import safe_segment
from ..deps import (
    bad_request,
    bundle_summary,
    finite_or_none,
    not_found,
    open_tracker,
    require_admin,
    task_access,
)
from ..partitions import resolve_optional_partition, resolve_partition
from ..problem_type import declared_problem_type
from ..training import BASELINE_ESTIMATORS, fit_baseline_bundle, get_registered_target, load_partition
from ..uploads import read_upload

router = APIRouter(prefix="/api/bundles", tags=["bundles"], dependencies=[Depends(task_access)])


@router.post("/{task_name}/import")
async def import_bundle_route(
    task_name: str,
    file: UploadFile = File(...),
    sidecar: UploadFile | None = File(None),
    version: str = Form(""),
    adopt_task: bool = Form(False),
    dry_run: bool = Form(False),
    principal: auth.Principal = Depends(require_admin()),
):
    """Admit an uploaded ``.bundle`` into a task (administrators only).

    ``dry_run=true`` runs every check and returns the admission report without
    writing anything, which is what the Model Bundles dialog shows before the
    user confirms. A bundle is a pickle: see :mod:`api.bundle_import` for the
    containment and the policy (task mismatch, version collisions, provenance).
    """
    payload = await read_upload(file, label="model bundle")
    sidecar_bytes = None
    if sidecar is not None:
        sidecar_bytes = await read_upload(sidecar, label="bundle manifest sidecar")
    return admit_bundle(
        task_name,
        payload,
        sidecar=sidecar_bytes,
        requested_version=(version or "").strip() or None,
        adopt_task=bool(adopt_task),
        dry_run=bool(dry_run),
        source_filename=file.filename,
        actor=principal.username or principal.source,
    )


class TrainBaselineRequest(BaseModel):
    #: Omitted → the task's declared problem type picks the estimator
    #: (logistic regression for classification, linear regression otherwise).
    estimator: str | None = None
    #: Omitted → the task's registered partition ("train" when it exists, else the
    #: only/first one). An explicit name is passed through unchanged.
    train_partition: str | None = None
    #: Omitted → "validation" when that partition exists, otherwise unused.
    validation_partition: str | None = None
    owner: str | None = None
    run_id: str | None = None
    #: Temporal tasks only: the design horizon (defaults to the declared one),
    #: the ``make_supervised`` feature configuration, the strategy, and the
    #: seasonality used by the seasonal-naive baseline and the MASE scale.
    horizon: int | None = None
    features: dict | None = None
    strategy: str = "direct"
    seasonality: int = 1
    n_splits: int = 5


@router.post("/{task_name}/train-baseline")
def train_baseline(task_name: str, body: TrainBaselineRequest):
    """Fit a simple scikit-learn baseline pipeline and wrap it into a bundle.

    On a temporal task the route answers with a *forecasting* baseline bundle:
    its model is a ``Pipeline`` starting with ``ForecastFeatureBuilder``, the
    record carries the serving geometry and its ``baseline_scores`` (naive,
    seasonal naive, drift, mean on identical origins), and the same bundle can be
    served through ``POST /api/inference/{task}/forecast``.
    """
    if body.strategy not in ("direct", "recursive"):
        raise bad_request("strategy must be 'direct' or 'recursive'")
    with open_tracker(task_name) as tracker:
        declared = declared_problem_type(tracker.GetMetadata())
    estimator = body.estimator
    if estimator is None:
        estimator = "logistic_regression" if declared == "classification" else "linear_regression"
    elif declared:
        # The declared type is the source of truth: a regression baseline on a
        # classification task (or the reverse) would score a meaningless number.
        estimator_cls = BASELINE_ESTIMATORS.get(estimator)
        if estimator_cls is not None and bool(is_classifier(estimator_cls())) != (
            declared == "classification"
        ):
            raise bad_request(
                "estimator %r does not match the task's declared problem type %r; "
                "choose a %s estimator or change the declaration on the Datasets page"
                % (estimator, declared, declared)
            )
    bundle = fit_baseline_bundle(
        task_name,
        estimator=estimator,
        train_partition=resolve_partition(task_name, body.train_partition),
        validation_partition=resolve_optional_partition(task_name, body.validation_partition),
        owner=body.owner,
        run_id=body.run_id,
        horizon=body.horizon,
        features=body.features,
        strategy=body.strategy,
        seasonality=body.seasonality,
        n_splits=body.n_splits,
    )
    bundles_dir = settings.task_bundles_dir(task_name)
    bundles_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = save_bundle(bundle, bundles_dir / (safe_segment(bundle.model_version, "model version") + ".bundle"))

    return {
        "task_name": task_name,
        "model_version": bundle.model_version,
        "estimator": estimator,
        "train_partition": resolve_partition(task_name, body.train_partition),
        "metrics": bundle.metrics,
        "schema": bundle.schema,
        "bundle_path": str(bundle_path),
        "temporal": bundle.temporal,
        "baseline_scores": (bundle.metadata or {}).get("baseline_scores") or {},
    }


@router.get("/{task_name}")
def list_bundles(task_name: str):
    """List unregistered bundles produced for a task, most recent first."""
    bundles_dir = settings.task_bundles_dir(task_name)
    if not bundles_dir.exists():
        return {"task_name": task_name, "bundles": []}
    entries = sorted(bundles_dir.glob("*.bundle"), key=lambda path: path.stat().st_mtime, reverse=True)
    return {"task_name": task_name, "bundles": [path.stem for path in entries]}


# --------------------------------------------------------------------------- #
# Phase 3.1 — model preservation                                              #
# --------------------------------------------------------------------------- #

def _bundle_file(task_name: str, model_version: str):
    """Locate a task's bundle file (unregistered folder first, then registry)."""
    for candidate in (
        settings.task_bundles_dir(task_name) / (safe_segment(model_version, "model version") + ".bundle"),
        settings.registry_dir / task_name / (safe_segment(model_version, "model version") + ".bundle"),
    ):
        if candidate.exists():
            return candidate
    raise not_found("No bundle %r found for task %r" % (model_version, task_name))


@router.post("/{task_name}/{model_version}/preserve")
def preserve_bundle(task_name: str, model_version: str):
    """Pickle the bundle's fitted estimator into mltrace's ``saved`` table.

    The estimator is logged first (``LogModel``) when it has no tracking id yet,
    so the snapshot can later be recovered and traced back to a task. Each call
    loads a *fresh* estimator object from the bundle file, so the already-logged
    row is looked up by name: preserving the same model version twice appends a
    new snapshot to one model row instead of piling up duplicate model rows.

    Returns the new pickle row's id plus the model id it belongs to.
    """
    from SKSurrogate.mltrace import MLModel

    bundle_path = _bundle_file(task_name, model_version)
    bundle = load_bundle(bundle_path, strict_dependencies=False)
    with open_tracker(task_name) as tracker:
        if not hasattr(bundle.model, "mltrack_id"):
            logged = (
                MLModel.select()
                .where((MLModel.task_id == tracker.task_id) & (MLModel.name == model_version))
                .first()
            )
            if logged is None:
                tracker.LogModel(bundle.model, name=model_version)
            else:
                bundle.model.mltrack_id = logged.model_id
        tracker.PreserveModel(bundle.model)
        rows = tracker.allPreserved()
    row = rows.iloc[-1]
    return {
        "task_name": task_name,
        "model_version": model_version,
        "pickle_id": int(row["pickle_id"]),
        "model_id": int(row["model_id"]),
        "init_date": str(row["init_date"]),
    }


@router.get("/{task_name}/preserved")
def list_preserved(task_name: str):
    """List all preserved (pickled) model snapshots for a task."""
    if not settings.mltrace_db_path(task_name).exists():
        return {"task_name": task_name, "snapshots": []}
    with open_tracker(task_name) as tracker:
        rows = tracker.allPreserved()
    snapshots = [
        {
            "pickle_id": int(row["pickle_id"]),
            "model_id": int(row["model_id"]),
            "init_date": str(row["init_date"]),
        }
        for _, row in rows.iterrows()
    ]
    return {"task_name": task_name, "snapshots": snapshots}


class RecoverRequest(BaseModel):
    pickle_id: int


@router.post("/{task_name}/recover")
def recover_model(task_name: str, body: RecoverRequest):
    """Recover a preserved snapshot and re-save it as a fresh bundle version.

    ``mltrack.RecoverModel`` looks up the newest pickle **by model id**, not by
    pickle id, so the request's ``pickle_id`` is resolved to its owning model
    first — the two ids only coincide for the very first snapshot of a task, and
    a model may hold several snapshots taken at different points in time.

    The recovered estimator is scored on the task's train partition (when one
    is registered) so the response carries a smoke score; the fitted object
    itself never leaves the server — only the new ``model_version`` does.
    """
    if not settings.mltrace_db_path(task_name).exists():
        raise not_found("No dataset registered for task %r" % task_name)
    with open_tracker(task_name) as tracker:
        # ``allPreserved()`` is a plain SQL projection, so it hands back ints
        # rather than peewee's resolved foreign-key objects.
        snapshots = tracker.allPreserved()
        match = snapshots[snapshots["pickle_id"] == body.pickle_id]
        if match.empty:
            raise not_found(
                "No preserved snapshot with pickle_id %d for task %r" % (body.pickle_id, task_name)
            )
        model_id = int(match.iloc[0]["model_id"])
        try:
            model = tracker.RecoverModel(model_id)
        except IndexError:
            raise not_found(
                "Preserved snapshot %d points at missing model %d for task %r"
                % (body.pickle_id, model_id, task_name)
            )

    # Strictly best-effort: the recovery already succeeded, so a missing or
    # unscorable train partition must never turn into a failed request.
    smoke_score = None
    if settings.task_dataset_dir(task_name).exists():
        try:
            target, _ = get_registered_target(task_name)
            frame = load_partition(task_name, resolve_partition(task_name, None))
            if target in frame.columns:
                smoke_score = finite_or_none(float(model.score(frame.drop(columns=[target]), frame[target])))
        except Exception:
            smoke_score = None

    bundle = ModelBundle(
        model,
        task_name=task_name,
        metrics={"recovered_smoke_score": smoke_score} if smoke_score is not None else {},
    )
    bundles_dir = settings.task_bundles_dir(task_name)
    bundles_dir.mkdir(parents=True, exist_ok=True)
    save_bundle(bundle, bundles_dir / (safe_segment(bundle.model_version, "model version") + ".bundle"))

    return {
        "task_name": task_name,
        "pickle_id": body.pickle_id,
        "model_id": int(model_id),
        "model_type": type(model).__name__,
        "smoke_score": smoke_score,
        "model_version": bundle.model_version,
    }


# --------------------------------------------------------------------------- #
# Phase 3.2 — best-model shortcut                                             #
# --------------------------------------------------------------------------- #

#: Metric columns mltrace's Metrics table actually stores (see the peewee model).
_MLTRACE_METRIC_FIELDS = {
    "accuracy", "auc", "precision", "recall", "f1", "mcc",
    "logloss", "variance", "max_error", "mse", "mae", "r2",
}

#: Error metrics rank by the **smallest** value; everything else by the largest.
#: Without this, asking for ``mae`` would crown the worst model — the ranking used
#: to assume every metric is higher-is-better.
_LOWER_IS_BETTER = {"mae", "rmse", "mase", "smape", "mse", "logloss", "max_error", "cv_score_std"}

#: What a metric actually measures, so a winner can be labelled instead of read as
#: "the best model" when it only won an in-sample comparison.
_METRIC_SCOPE = {
    "score": "held-out validation partition",
    "train_score": "refit training rows (in-sample)",
    "cv_score": "ensemble out-of-fold folds",
    "cv_score_std": "spread of the ensemble's out-of-fold folds",
    "mae": "rolling-origin backtest (pooled multi-step)",
    "rmse": "rolling-origin backtest (pooled multi-step)",
    "mase": "rolling-origin backtest (pooled multi-step)",
    "smape": "rolling-origin backtest (pooled multi-step)",
}


def _rank_bundles_by_metric(task_name: str, metric: str):
    """Best ``(value, model_version, imported)`` among the task's bundle files, or ``(None, None, False)``.

    Bundles created through this API store their metrics on the bundle file
    itself (``score`` for baselines, ``train_score`` for experiments, pooled
    ``mae``/``rmse``/… after a backtest), so a scan over the stored files is the
    primary source. Error metrics rank by the minimum; scores by the maximum.

    An imported bundle is still rankable — it is a model this task can serve —
    but the flag travels with the winner so the caller can say that the number
    was measured somewhere else. Dropping imports instead would make a faithful
    transfer silently invisible.
    """
    bundles_dir = settings.task_bundles_dir(task_name)
    if not bundles_dir.exists():
        return None, None, False
    lower_is_better = metric in _LOWER_IS_BETTER
    candidates: list[tuple[float, str, bool]] = []
    for path in sorted(bundles_dir.glob("*.bundle")):
        try:
            bundle = load_bundle(path, strict_dependencies=False)
        except Exception:
            continue  # unreadable/corrupt file — skip rather than fail the scan
        value = finite_or_none((bundle.metrics or {}).get(metric))
        if value is not None:
            imported = bool((bundle.metadata or {}).get("import"))
            candidates.append((value, path.stem, imported))
    if not candidates:
        return None, None, False
    better = min if lower_is_better else max
    return better(candidates, key=lambda item: item[0])


def _rank_logged_models_by_metric(task_name: str, metric: str):
    """Fallback ranking over mltrace's Metrics table (logged, not bundled, models)."""
    from SKSurrogate.mltrace import MLModel, Metrics, Task

    if metric not in _MLTRACE_METRIC_FIELDS or not settings.mltrace_db_path(task_name).exists():
        return None, None
    with open_tracker(task_name) as tracker:
        column = Metrics.__dict__[metric].__dict__["field"]
        ordering = column.asc() if metric in _LOWER_IS_BETTER else column.desc()
        rows = (
            Metrics.select()
            .join(MLModel, on=Metrics.model_id == MLModel.model_id)
            .switch(Task, on=Task.task_id == MLModel.task_id)
            .where(Task.task_id == tracker.task_id)
            .order_by(ordering)
        )
        if not len(rows):
            return None, None
        row = rows[0]
        # The Metrics table has no model_version column, so the winner is
        # reported by model id.
        return finite_or_none(getattr(row, metric)), "mlmodel-%d" % int(row.model_id)


@router.get("/{task_name}/best")
def best_bundle(task_name: str, metric: str = "score"):
    """Return the task's bundle with the highest value of ``metric``.

    ``metric`` may be a comma-separated preference list (e.g.
    ``score,train_score``), in which case the first metric that ranks at least
    one bundle wins — this lets a caller cover both baseline and experiment
    bundles in a single request instead of chaining 404s.
    """
    metrics = [name.strip() for name in metric.split(",") if name.strip()]
    if not metrics:
        raise bad_request("At least one metric name must be provided")

    for name in metrics:
        best_value, best_version, imported = _rank_bundles_by_metric(task_name, name)
        if best_version is None:
            best_value, best_version = _rank_logged_models_by_metric(task_name, name)
            imported = False
        if best_version is not None:
            scope = _METRIC_SCOPE.get(name, "stored bundle metric")
            if imported:
                scope = "%s; measured when the bundle was trained elsewhere and imported" % scope
            return {
                "task_name": task_name,
                "metric": name,
                "metrics_tried": metrics,
                "model_version": best_version,
                "value": best_value,
                # Direction and the measured population, so a caller cannot read a
                # training-row winner as "the best model".
                "direction": "lower" if name in _LOWER_IS_BETTER else "higher",
                "scope": scope,
                "imported": imported,
            }

    raise not_found(
        "No bundle for task %r carries a finite %s metric to rank by"
        % (task_name, "/".join(repr(name) for name in metrics))
    )


# --------------------------------------------------------------------------- #
# Phase 3.3 — MLflow export & bundle download                                 #
# --------------------------------------------------------------------------- #

@router.post("/{task_name}/{model_version}/export-mlflow")
def export_mlflow_bundle(task_name: str, model_version: str):
    """Export a bundle in the standard MLflow directory layout and return it as a zip.

    The export lands under ``exports/{task}/{version}-<timestamp>/`` (a fresh
    directory per call — ``export_mlflow`` refuses existing destinations), is
    zipped, and served back as a download named ``{task}-{version}.mlflow.zip``.
    """
    bundle_path = _bundle_file(task_name, model_version)
    bundle = load_bundle(bundle_path, strict_dependencies=False)

    export_root = settings.root / "exports" / task_name
    export_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = export_root / ("%s-%s" % (model_version, stamp))
    try:
        exported_dir = export_mlflow(bundle, destination)
    except FileExistsError as exc:
        raise bad_request(str(exc))

    zip_path = export_root / ("%s-%s.mlflow.zip" % (task_name, model_version))
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=str(export_root), prefix=".zip-", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(exported_dir.rglob("*")):
                if file.is_file():
                    archive.write(file, arcname=file.relative_to(export_root))
        shutil.move(str(temporary_path), str(zip_path))
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return FileResponse(
        path=str(zip_path),
        media_type="application/zip",
        filename="%s-%s.mlflow.zip" % (task_name, model_version),
    )


@router.get("/{task_name}/{model_version}/download")
def download_bundle(task_name: str, model_version: str):
    """Serve the raw ``.bundle`` file for a task's model version."""
    bundle_path = _bundle_file(task_name, model_version)
    return FileResponse(
        path=str(bundle_path),
        media_type="application/octet-stream",
        filename=model_version + ".bundle",
    )


def run_configuration(task_name: str, model_version: str):
    """Return the versioned run configuration and evaluation provenance."""
    bundle = load_bundle(_bundle_file(task_name, model_version), strict_dependencies=False)
    bundle_metadata = bundle.metadata if isinstance(bundle.metadata, dict) else {}
    reproducibility = bundle_metadata.get("reproducibility") or {}
    if not isinstance(reproducibility, dict):
        reproducibility = {}
    evaluations = bundle_metadata.get("evaluations", [])
    if not isinstance(evaluations, list):
        evaluations = []
    # The schema-v2 manifest is the additive location; the legacy
    # ``metadata["reproducibility"]`` record remains the fallback for bundles
    # written before manifests existed.
    manifest_record = bundle.manifest if isinstance(bundle.manifest, dict) else None
    integrity = verify_bundle(_bundle_file(task_name, model_version))
    return {
        "schema": "sksurrogate.run-configuration.v1",
        "task_name": task_name,
        "model_version": bundle.model_version,
        "created_at": bundle.created_at,
        "run_id": bundle.run_id,
        "lineage": {
            "dataset_fingerprint": bundle.dataset_fingerprint,
            "train_partition_fingerprint": reproducibility.get("data", {}).get(
                "train_fingerprint"
            ),
        },
        "run": reproducibility,
        "manifest": manifest_record or reproducibility,
        "integrity": integrity,
        "metrics": bundle.metrics,
        "evaluations": evaluations,
        "dependencies": bundle.dependencies,
    }


@router.get("/{task_name}/{model_version}/run-config")
def export_run_configuration(task_name: str, model_version: str):
    """Export machine-readable model, dataset, training, and evaluation provenance."""
    return run_configuration(task_name, model_version)


@router.get("/{task_name}/{model_version}/pipeline")
def bundle_pipeline(task_name: str, model_version: str):
    """Render the stored estimator with scikit-learn's pipeline visualization."""
    from sklearn import config_context
    from sklearn.utils import estimator_html_repr

    bundle = load_bundle(_bundle_file(task_name, model_version), strict_dependencies=False)
    with config_context(print_changed_only=False):
        html = estimator_html_repr(bundle.model)
    return {"task_name": task_name, "model_version": bundle.model_version, "html": html}


@router.get("/{task_name}/{model_version}/report.md")
def export_run_report(task_name: str, model_version: str):
    """Export a concise Markdown summary of methodology, metrics, uncertainty, and lineage."""
    record = run_configuration(task_name, model_version)
    run = record["run"]
    data = run.get("data", {})
    protocol = run.get("evaluation_protocol", {})
    evaluations = record["evaluations"]
    task_path = quote(task_name, safe="")
    version_path = quote(model_version, safe="")

    def inline(value):
        return json.dumps(value, sort_keys=True, default=str).replace("`", "\\`")

    lines = [
        "# Run report: %s" % record["model_version"],
        "",
        "## Methodology",
        "",
        "- Run ID: %s" % inline(record["run_id"]),
        "- Training partition: %s" % inline(data.get("train_partition")),
        "- Rows used: %s" % inline(data.get("rows_used")),
        "- Target: %s" % inline(data.get("target", {}).get("column")),
        "- Evaluation protocol: %s" % inline(protocol),
        "- Configuration: %s" % inline(run.get("configuration", {})),
        "- Transformations: %s" % inline(run.get("transformations", [])),
        "- Manifest digest: %s" % inline(run.get("manifest_digest")),
        "- Artifact integrity: %s"
        % ("verified" if record.get("integrity", {}).get("verified") else "no checksum recorded"),
        "",
        "## Selection scope",
        "",
        "- Search scores are cross-validated estimates of the *search* objective and are "
        "optimistic when the same data was used to select the configuration.",
        "- Only a nested cross-validation evaluation re-selects inside every outer fold; "
        "that number is the unbiased estimate and is reported as such on the Evaluation page.",
        "- A stored bundle metric is an exploratory score unless the run record names a "
        "repeated outer-CV protocol for it.",
        "",
        "## Assumptions and scope",
        "",
        "- Target handling: %s" % inline(data.get("target", {}).get("construction", "not recorded")),
        "- Observation exclusions: %s" % inline(data.get("excluded_observations", "not recorded")),
        "- Metric scope: %s" % inline(protocol.get("metric_scope", "not recorded")),
        "- Evaluation protocol details: %s" % inline(protocol or "not recorded"),
        "",
        "## Metrics",
        "",
    ]
    if record["metrics"]:
        lines.extend(
            "- %s: %s" % (inline(name), inline(value))
            for name, value in sorted(record["metrics"].items())
        )
    else:
        lines.append("- No metrics are stored on this bundle.")
    lines.extend(["", "## Uncertainty", ""])
    if evaluations:
        for index, evaluation in enumerate(evaluations, start=1):
            uncertainty = evaluation.get("uncertainty", {})
            interval = uncertainty.get("confidence_interval")
            lines.append(
                "- Evaluation %d: %s; repeated outer scores=%s; confidence interval=%s%s"
                % (
                    index,
                    uncertainty.get("method", "uncertainty method not recorded"),
                    inline(uncertainty.get("repeated_outer_scores", [])),
                    inline(interval),
                    ""
                    if uncertainty.get("informative", True)
                    else " (not informative with one repeat)",
                )
            )
    else:
        lines.append(
            "- No repeated-CV uncertainty estimate is stored; bundle metrics are point estimates."
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
        ]
    )
    for limitation in run.get(
        "known_gaps",
        [
            "This bundle predates run-provenance snapshots; training settings may be incomplete.",
            "No uncertainty estimate is available unless repeated-CV evaluation was saved.",
        ],
    ):
        lines.append("- %s" % limitation)
    lines.extend(
        [
            "",
            "## Lineage",
            "",
            "- Dataset fingerprint: %s" % inline(record["lineage"]["dataset_fingerprint"]),
            "- Training partition fingerprint: %s"
            % inline(record["lineage"]["train_partition_fingerprint"]),
            "- Model version: %s" % inline(record["model_version"]),
            "- Created at: %s" % inline(record["created_at"]),
            "- Runtime dependencies: %s" % inline(record["dependencies"]),
            "",
            "## Source artifacts",
            "",
            "- [Registered dataset metadata](/api/datasets/%s)" % task_path,
            "- [Machine-readable run configuration](/api/bundles/%s/%s/run-config)"
            % (task_path, version_path),
            "- [Model bundle](/api/bundles/%s/%s/download)" % (task_path, version_path),
            "",
        ]
    )
    return Response(
        content="\n".join(lines),
        media_type="text/markdown",
        headers={"Content-Disposition": 'attachment; filename="run-report.md"'},
    )


# --------------------------------------------------------------------------- #
# Bundle detail (declared last)                                               #
# --------------------------------------------------------------------------- #
# FastAPI matches routes in declaration order, and this two-segment pattern is
# the most permissive one in the router: /{task}/best, /{task}/preserved and
# any future static suffix must be declared ABOVE it or they are swallowed as a
# model_version.

@router.get("/{task_name}/{model_version}")
def get_bundle(task_name: str, model_version: str):
    """Return bundle metadata (schema, metrics, dependencies, audit trail) without the model object."""
    bundle_path = settings.task_bundles_dir(task_name) / (safe_segment(model_version, "model version") + ".bundle")
    if not bundle_path.exists():
        raise not_found("No bundle %r found for task %r" % (model_version, task_name))
    bundle = load_bundle(bundle_path, strict_dependencies=False)
    return bundle_summary(bundle)
