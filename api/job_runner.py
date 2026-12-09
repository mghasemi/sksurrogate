"""Run one background job in an isolated, killable child process.

The API submits jobs to a thread pool (:mod:`api.jobs`). A Python thread cannot
be killed, so a job stuck inside a C-level fit — an ``SVC`` on a large fold, a
solver that refuses to converge — keeps a worker busy indefinitely and ignores
pause/cancel until its next checkpoint. Jobs that do heavy numeric work are
therefore run in a **child process**: the parent keeps a wall-clock deadline and
can terminate the whole process group, joblib/loky grandchildren included.

The child receives the job callable through ``cloudpickle`` (the serializer
joblib/loky already use to ship every fold fit), so a closure built in a route
handler needs no special support. Inside the child the job restores the context
the parent had — log routing to the same JSONL stream, stop control, compute
limits — so logs, pause/cancel and the CPU budget behave exactly as they do on
the thread backend.

Wire format (all paths written by :meth:`api.jobs.JobManager.submit`)::

    <home>/jobs/<job_id>.job.json     payload: home, job meta, compute, paths
    <home>/jobs/<job_id>.job.pkl      cloudpickled callable
    <home>/jobs/<job_id>.stop.json    stop request written by the parent
    <home>/jobs/<job_id>.result.json  child's verdict (atomic replace)
    <home>/jobs/<job_id>.job.log      child stdout/stderr

The child always writes a result document, even when the job failed, so the
parent can distinguish "the job raised" (status ``failed``) from "the runner
itself could not start" (no result file, non-zero exit, stderr log).
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path


def _die_with_parent():
    """Ask Linux to SIGKILL this runner if the API process that spawned it dies.

    ``run_isolated`` already kills the child in a ``finally`` block, but a hard
    API crash (SIGKILL, OOM) bypasses Python cleanup. Without this, the child —
    and the loky workers it starts — would keep consuming CPU after the parent
    that owns its stop flag is gone. No-op off Linux.
    """
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        PR_SET_PDEATHSIG = 1
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    except Exception:  # pragma: no cover - best-effort hardening
        pass


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path, payload):
    """Write ``payload`` as JSON so a reader never sees a half-written file."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, default=str), encoding="utf-8")
    temporary.replace(path)


def _read_json(path):
    """Best-effort read; ``None`` when the file is missing or still being written."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _watch_stop(stop_path, control_obj, finished):
    """Deliver a parent stop request to ``control_obj``; exits on ``finished``.

    The parent cannot set a flag in this process, so the request travels as a
    file. One-second polling is far below the heartbeat resolution the UI shows,
    and the search itself only looks at ``stop_check`` between evaluations.
    """
    while not finished.wait(1.0):
        payload = _read_json(stop_path)
        if not isinstance(payload, dict):
            continue
        control_obj.request(
            payload.get("mode") or "cancel",
            requested_by=payload.get("requested_by"),
        )
        return


def run(payload_path):
    """Entry point used by ``python -m api.job_runner <payload>``.

    Returns the process exit code: ``0`` when a verdict was written (completed,
    stopped, or failed), ``2`` when the runner crashed before it could.
    """
    _die_with_parent()
    payload = _read_json(payload_path)
    if not isinstance(payload, dict):
        print("job runner: unreadable payload at %r" % (payload_path,), file=sys.stderr)
        return 2

    # The home must be set BEFORE any api module is imported: ``api.config`` and
    # ``api.logs`` resolve their roots at import time from the environment. This
    # is also what makes the per-test temporary home work under isolation.
    os.environ["SKSURROGATE_API_HOME"] = str(payload["home"])

    from . import compute, control, logs

    job = payload["job"]
    result_path = payload["result_path"]
    stop_path = payload["stop_path"]
    blob_path = payload["blob_path"]

    verdict = {
        "status": "failed",
        "result": None,
        "error": None,
        "traceback": None,
        "stop": None,
        "pid": os.getpid(),
        "finished_at": None,
    }

    finished = threading.Event()
    token = None
    control_token = None
    try:
        try:
            limits = payload.get("compute") or {}
            if "blas_threads" in limits:
                compute.apply_limits(limits)
        except Exception:  # pragma: no cover - depends on optional BLAS libs
            print("job runner: could not apply compute limits", file=sys.stderr)

        logs.install()
        log_job = {"job_id": job["job_id"], "task_name": job.get("task_name"), "kind": job.get("kind")}
        token = logs.set_current_job(log_job)
        control_obj = control.JobControl(job["job_id"]).start()
        control_token = control.set_current(control_obj)
        logs.log_event("INFO", "Job process started (pid %d)" % os.getpid(), job=log_job)

        watcher = threading.Thread(
            target=_watch_stop,
            args=(stop_path, control_obj, finished),
            name="sksurrogate-stop-" + job["job_id"][:8],
            daemon=True,
        )
        watcher.start()

        try:
            import cloudpickle
        except ImportError:  # joblib always vendors a copy
            from joblib.externals import cloudpickle  # type: ignore[import-not-found]

        with open(blob_path, "rb") as handle:
            fn = cloudpickle.loads(handle.read())

        try:
            result = fn()
            verdict.update(status="completed", result=result)
        except Exception as exc:
            from SKSurrogate.structsearch import SearchStopped

            if isinstance(exc, SearchStopped):
                verdict.update(
                    status="stopped",
                    stop={
                        "mode": control_obj.mode or "cancel",
                        "requested_by": control_obj.requested_by,
                        "requested_at": control_obj.requested_at,
                    },
                )
                logs.log_event(
                    "INFO",
                    "Job process stopped by request (%s)" % (control_obj.mode or "cancel"),
                    job=log_job,
                )
            else:
                verdict.update(
                    status="failed",
                    error="%s: %s" % (type(exc).__name__, exc),
                    traceback=traceback.format_exc(),
                )
                logs.log_event(
                    "ERROR",
                    "Job process failed: %s: %s" % (type(exc).__name__, exc),
                    job=log_job,
                    detail=verdict["traceback"],
                )
    except BaseException:  # noqa: BLE001 - the parent must still get a verdict
        verdict.update(status="failed", error="job runner crashed", traceback=traceback.format_exc())
    finally:
        finished.set()
        verdict["finished_at"] = _now()
        try:
            _write_json_atomic(result_path, verdict)
        except OSError as exc:  # pragma: no cover - disk full / read-only home
            print("job runner: could not write %r: %s" % (result_path, exc), file=sys.stderr)
            return 2
        try:
            logs.reset_current_job(token)
            control.reset_current(control_token)
        except Exception:  # pragma: no cover - defensive cleanup only
            pass
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print("usage: python -m api.job_runner <payload.json>", file=sys.stderr)
        return 2
    return run(argv[0])


if __name__ == "__main__":  # pragma: no cover - exercised through a subprocess
    sys.exit(main())
