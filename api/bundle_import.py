"""Admission pipeline for imported model bundles.

A ``.bundle`` file is a joblib pickle: loading it runs code from the file with the
privileges of the API process — in the shipped appliance that is root inside the
container with ``/data`` mounted. The ``.bundle.manifest.json`` sidecar written by
:func:`SKSurrogate.modelbundle.save_bundle` proves *integrity* (the bytes did not
change since they were written), never *authenticity* (who wrote them), so an
import is only as trustworthy as its sender.

The pipeline is therefore shaped around containment rather than trust:

1. the body is read through :func:`api.uploads.read_upload`, which caps its size;
2. it is staged under ``<api_home>/.import/<uuid>/`` — never in ``bundles/``;
3. the pickle header is sniffed before any deserialisation, so a renamed CSV is a
   clean 422 instead of a crash;
4. when a sidecar is supplied, its SHA-256 must match the payload (fail-closed);
5. the file is loaded **in a disposable child process** with a hard timeout and a
   scrubbed environment: a hostile pickle gets a process that is killed, and only
   a JSON report comes back;
6. only then is the bundle loaded in-process to stamp provenance, re-saved through
   :func:`save_bundle` (which recomputes the sidecar) and moved into the task
   folder.

Step 6 accepts risk rather than removing it: after admission every other endpoint
loads the bundle anyway. What narrows the surface is *who* may call this
(administrators only), the quarantine, and the child-process preflight.

Admission policy (this is the contract the API and UI implement):

* a bundle whose ``task_name`` differs from the route's task is refused (409)
  unless ``adopt_task`` is set — importing silently would attach foreign metrics
  to a task that never produced them;
* an existing ``model_version`` is never overwritten. A collision mints
  ``<version>-import-<UTC timestamp>`` so history stays append-only;
* ``created_at``, ``metrics``, ``dependencies`` and ``dataset_fingerprint`` are
  preserved verbatim; the import is recorded as an audit event plus an
  ``metadata["import"]`` block, never as a measurement made here.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException

from .config import settings
from .safety import safe_segment

#: Must match ``SKSurrogate.modelbundle._manifest_sidecar_path``:
#: ``model.bundle`` is paired with ``model.bundle.manifest.json``.
SIDECAR_SUFFIX = ".manifest.json"
#: How long the preflight child may spend importing the pickle before it is killed.
PREFLIGHT_TIMEOUT_S = 60


def _pickle_magics() -> tuple[bytes, ...]:
    """The byte prefixes ``joblib.load`` accepts: a raw pickle or a compressed one.

    Read from joblib's own compressor table so a bundle written with
    ``compress=3`` (zlib) or ``lz4`` is not refused as "not a bundle". This is a
    fast pre-check, not the gate: a false positive still has to survive the
    preflight, where ``joblib`` itself decides.
    """
    magics = [b"\x80"]  # pickle PROTO opcode — an uncompressed payload
    try:
        from joblib.numpy_pickle import _COMPRESSORS
    except ImportError:  # pragma: no cover - defensive across joblib versions
        return (b"\x80", b"x", b"\x1f\x8b", b"BZ", b"]\x00", b"\xfd7zXZ", b'\x04"M\x18')
    for wrapper in _COMPRESSORS.values():
        prefix = getattr(wrapper, "prefix", None)
        if isinstance(prefix, bytes) and prefix not in magics:
            magics.append(prefix)
    return tuple(magics)


_PICKLE_MAGICS = _pickle_magics()


def import_enabled() -> bool:
    """Whether the import route is allowed to do anything.

    A kill switch, not an opt-in: the route is administrator-only, and an appliance
    that has no administrators cannot reach it either. Set
    ``SKSURROGATE_ALLOW_BUNDLE_IMPORT=0`` to disable it outright.
    """
    return os.environ.get("SKSURROGATE_ALLOW_BUNDLE_IMPORT", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def staging_root() -> Path:
    """Quarantine root: ``<api_home>/.import`` (see ``Settings.import_staging_dir``)."""
    return settings.import_staging_dir


def sniff_pickle(path: Path) -> str:
    """Refuse a file that cannot be a joblib payload before anything loads it."""
    try:
        with path.open("rb") as stream:
            head = stream.read(8)
    except OSError as exc:
        raise HTTPException(status_code=422, detail="The uploaded file could not be read: %s" % exc)
    if not head:
        raise HTTPException(status_code=422, detail="The uploaded file is empty")
    if not any(head.startswith(magic) for magic in _PICKLE_MAGICS):
        raise HTTPException(
            status_code=422,
            detail=(
                "The uploaded file is not a model bundle (no pickle header). "
                "Bundles are the ``.bundle`` files produced by SKSurrogate; a CSV or "
                "an MLflow directory is imported elsewhere."
            ),
        )
    return "compressed" if head[:1] != b"\x80" else "pickle"


def verify_sidecar(payload: Path, *, supplied: bool) -> dict | None:
    """Fail closed when a supplied sidecar disagrees with the payload.

    Without a sidecar the payload is still admissible (bundles written before
    manifests existed), but under ``SKSURROGATE_STRICT_BUNDLES=1`` it is not: that
    mode exists precisely to refuse unverifiable artifacts. The sidecar, when
    supplied, has already been written beside the staged payload under the name
    :func:`verify_bundle` expects.
    """
    from SKSurrogate.modelbundle import BundleIntegrityError, verify_bundle, _strict_bundles_default

    if not supplied:
        if _strict_bundles_default():
            raise HTTPException(
                status_code=409,
                detail=(
                    "Strict bundle mode is on (SKSURROGATE_STRICT_BUNDLES=1), so an "
                    "import must carry its .bundle.manifest.json sidecar."
                ),
            )
        return {"verified": False, "reason": "no sidecar supplied"}
    try:
        return verify_bundle(payload, strict=True)
    except BundleIntegrityError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="The sidecar could not be read: %s" % exc)


def preflight(path: Path) -> dict:
    """Load the bundle in a disposable child process and return its report.

    The child gets a scrubbed environment (no API keys, no session secrets), a
    temporary working directory and a hard timeout. It is mitigation, not a
    sandbox: a pickle can still do damage inside the container — it just cannot
    outlive the process or see the API's credentials.
    """
    app_root = Path(__file__).resolve().parents[1]
    scratch = tempfile.mkdtemp(prefix="bundle-preflight-")
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONPATH": str(app_root),
        "HOME": scratch,
        "TMPDIR": scratch,
        # Keep the child offline-ish: the outbound proxies a hostile pickle could
        # use are the ones an operator configured; unset them explicitly.
        "PYTHONUNBUFFERED": "1",
    }
    for name in ("SKSURROGATE_API_KEY", "SKSURROGATE_SHARED_KEY", "SKSURROGATE_ADMIN_PASSWORD"):
        env.pop(name, None)
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "api.bundle_import", "--preflight", str(path)],
            cwd=scratch,
            env=env,
            capture_output=True,
            text=True,
            timeout=PREFLIGHT_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=422,
            detail=(
                "Loading the bundle did not finish within %d s in the preflight "
                "process; it is not admitted." % PREFLIGHT_TIMEOUT_S
            ),
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    report = None
    for line in reversed((completed.stdout or "").strip().splitlines()):
        try:
            report = json.loads(line)
            break
        except ValueError:
            continue
    if report is None:
        tail = (completed.stderr or completed.stdout or "").strip().splitlines()[-1:] or ["no output"]
        raise HTTPException(
            status_code=422,
            detail="The preflight process could not load the bundle: %s" % tail[-1][:300],
        )
    if not report.get("ok"):
        raise HTTPException(
            status_code=422,
            detail="The bundle was refused by the preflight: %s" % str(report.get("error"))[:300],
        )
    return report


def _preflight_main(path: str) -> int:
    """Child-process entry point: print one JSON report, never raise."""
    report: dict = {"ok": False}
    try:
        from SKSurrogate.modelbundle import load_bundle

        bundle = load_bundle(path, strict_dependencies=False)
        model = bundle.model
        report.update(
            {
                "ok": True,
                "format_version": getattr(bundle, "format_version", None) or 2,
                "model_version": bundle.model_version,
                "task_name": bundle.task_name,
                "created_at": bundle.created_at,
                "model_class": type(model).__name__,
                "has_predict": callable(getattr(model, "predict", None)),
                "n_features": getattr(model, "n_features_in_", None),
                "metrics": sorted((bundle.metrics or {}).keys()),
                "dependencies": bundle.dependencies or {},
                "dataset_fingerprint": bundle.dataset_fingerprint,
                "temporal": bool(bundle.temporal),
                "manifest_task": (bundle.manifest or {}).get("task_name"),
                "audit_events": len(bundle.audit_events or []),
            }
        )
        if not report["has_predict"]:
            report["ok"] = False
            report["error"] = "the bundle's model has no predict() method"
    except Exception as exc:  # noqa: BLE001 - the child reports, never escalates
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
    print(json.dumps(report))
    return 0


def _local_fingerprint(task_name: str) -> tuple[str | None, str | None]:
    """Newest locally produced bundle's ``(model_version, dataset_fingerprint)``."""
    from SKSurrogate.modelbundle import load_bundle

    directory = settings.task_bundles_dir(task_name)
    if not directory.is_dir():
        return None, None
    candidates = sorted(directory.glob("*.bundle"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            bundle = load_bundle(path, strict_dependencies=False)
        except Exception:  # noqa: BLE001 - a broken neighbour must not block an import
            continue
        return bundle.model_version, bundle.dataset_fingerprint
    return None, None


def _resolve_version(task_name: str, requested: str | None, origin: str | None) -> str:
    """Pick a version name that cannot overwrite an existing bundle."""
    base = safe_segment((requested or origin or uuid.uuid4().hex), "model version")
    directory = settings.task_bundles_dir(task_name)
    if not (directory / (base + ".bundle")).exists():
        return base
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = "%s-import-%s" % (base, stamp)
    suffix = 2
    while (directory / (candidate + ".bundle")).exists():
        candidate = "%s-import-%s-%d" % (base, stamp, suffix)
        suffix += 1
    return candidate


def stage_upload(payload: bytes, sidecar: bytes | None) -> Path:
    """Write the upload into the quarantine directory and return its path."""
    directory = staging_root() / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "incoming.bundle"
    destination.write_bytes(payload)
    if sidecar is not None:
        (directory / (destination.name + SIDECAR_SUFFIX)).write_bytes(sidecar)
    return destination


def import_bundle(
    task_name: str,
    payload: bytes,
    *,
    sidecar: bytes | None = None,
    requested_version: str | None = None,
    adopt_task: bool = False,
    dry_run: bool = False,
    source_filename: str | None = None,
    actor: str | None = None,
) -> dict:
    """Admit, stamp and store an uploaded bundle. See the module docstring."""
    from SKSurrogate.modelbundle import load_bundle, save_bundle

    if not import_enabled():
        raise HTTPException(
            status_code=403,
            detail="Bundle import is disabled (SKSURROGATE_ALLOW_BUNDLE_IMPORT=0)",
        )
    staged = stage_upload(payload, sidecar)
    try:
        sniff_pickle(staged)
        integrity = verify_sidecar(staged, supplied=sidecar is not None)
        if integrity:
            # The quarantine path is an implementation detail of this request.
            integrity = {k: v for k, v in integrity.items() if k != "path"}
        report = preflight(staged)

        origin_task = report.get("task_name")
        if origin_task and origin_task != task_name and not adopt_task:
            raise HTTPException(
                status_code=409,
                detail=(
                    "This bundle was trained for task %r, not %r. Import it into its own "
                    "task, or resend with adopt_task=true to attach it here deliberately."
                    % (origin_task, task_name)
                ),
            )
        if adopt_task and origin_task and origin_task != task_name:
            # Recorded, not silently renamed: a reader must be able to tell that
            # the metrics were measured on another task's data.
            report["adopted_from_task"] = origin_task

        version = _resolve_version(task_name, requested_version, report.get("model_version"))
        local_version, local_fingerprint = _local_fingerprint(task_name)
        warnings: list[str] = []
        if origin_task and origin_task != task_name:
            warnings.append(
                "Metrics were measured on task %r; they do not describe %r." % (origin_task, task_name)
            )
        if (
            report.get("dataset_fingerprint")
            and local_fingerprint
            and report["dataset_fingerprint"] != local_fingerprint
        ):
            warnings.append(
                "Trained on a different dataset than the newest local bundle (%s); "
                "evaluation curves computed here describe this model on this task's data, "
                "not the data behind its stored metrics." % local_version
            )
        installed = _installed_versions()
        skew = {
            name: (report["dependencies"].get(name), installed.get(name))
            for name in report.get("dependencies", {})
            if installed.get(name) != report["dependencies"].get(name)
        }
        if skew:
            warnings.append(
                "Dependency versions differ from this server (%s); predictions may drift."
                % ", ".join("%s: bundle %s vs server %s" % (n, a, b) for n, (a, b) in skew.items())
            )

        result = {
            "task_name": task_name,
            "model_version": version,
            "origin_task": origin_task,
            "origin_model_version": report.get("model_version"),
            "origin_created_at": report.get("created_at"),
            "model_class": report.get("model_class"),
            "n_features": report.get("n_features"),
            "temporal": report.get("temporal", False),
            "metrics": report.get("metrics", []),
            "dataset_fingerprint": report.get("dataset_fingerprint"),
            "integrity": integrity,
            "dependencies": report.get("dependencies", {}),
            "dependency_skew": {name: {"bundle": pair[0], "server": pair[1]} for name, pair in skew.items()},
            "warnings": warnings,
            "written": False,
            "dry_run": dry_run,
        }
        if dry_run:
            return result

        bundle = load_bundle(staged, strict_dependencies=False)
        bundle.task_name = task_name
        bundle.model_version = version
        bundle.metadata = dict(bundle.metadata or {})
        imported_at = datetime.now(timezone.utc).isoformat()
        bundle.metadata["import"] = {
            "imported_at": imported_at,
            "imported_by": actor,
            "source_filename": source_filename,
            "origin_task": origin_task,
            "origin_model_version": report.get("model_version"),
            "origin_created_at": report.get("created_at"),
            "sha256": (integrity or {}).get("sha256"),
            "warnings": warnings,
        }
        bundle.record_audit_event(
            "import",
            imported_by=actor,
            source_filename=source_filename,
            sha256=(integrity or {}).get("sha256"),
            origin_task=origin_task,
            origin_model_version=report.get("model_version"),
        )
        destination_dir = settings.task_bundles_dir(task_name)
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / (version + ".bundle")
        save_bundle(bundle, destination)
        result["written"] = True
        result["path"] = str(destination)
        result["sha256"] = (verify_sidecar_file(destination) or {}).get("sha256")
        result["imported_at"] = imported_at
        return result
    finally:
        shutil.rmtree(staged.parent, ignore_errors=True)


def verify_sidecar_file(path: Path) -> dict | None:
    from SKSurrogate.modelbundle import verify_bundle

    try:
        return verify_bundle(path, strict=True)
    except Exception:  # noqa: BLE001 - the file was just written; a failure here is reported, not raised
        return None


def _installed_versions() -> dict:
    import importlib.metadata

    versions = {}
    for package in ("numpy", "pandas", "scikit-learn", "SKSurrogate"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 2 and argv[0] == "--preflight":
        return _preflight_main(argv[1])
    print(json.dumps({"ok": False, "error": "usage: python -m api.bundle_import --preflight <path>"}))
    return 2


if __name__ == "__main__":  # pragma: no cover - exercised through subprocess
    raise SystemExit(main())
