"""Run a background job in a child process with a wall-clock deadline.

:mod:`api.jobs` runs jobs on a thread pool, and a Python thread cannot be
killed. For work that spends its time inside C extensions — an ``SVC`` fit on a
large fold, an L-BFGS loop that will not converge — a timeout implemented as
"ask the thread to stop" only takes effect at the next checkpoint, which may be
hours away. This module provides the alternative: the job callable is shipped to
a separate process (:mod:`api.job_runner`) that the parent can terminate, and
terminating the child's *process group* also reaps the joblib/loky workers that
child created.

Contract:

* the child writes one verdict document (``completed`` / ``stopped`` /
  ``failed``); the parent never interprets a missing file as success;
* the deadline is hard: the child is asked to stop cleanly first (``stop.json``,
  which the search honours at its next evaluation boundary) and killed only if
  it is still alive after ``stop_grace_s``;
* a kill is recorded together with the deadline that caused it, so the job
  record can explain itself later;
* no temporary payload is left behind, except the small stdout/stderr log, which
  is what makes a runner crash diagnosable.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

#: Where ``api`` lives (so ``python -m api.job_runner`` resolves in the child).
PACKAGE_ROOT = Path(__file__).resolve().parent.parent

#: Seconds between liveness checks of the child.
POLL_SECONDS = 0.25

#: How long a child gets to stop at a checkpoint before it is killed.
DEFAULT_STOP_GRACE_SECONDS = 20.0

#: How long a *cancel* gets before its process group is killed. A cancel keeps
#: no checkpoint, so the long pause grace would only delay the user.
DEFAULT_CANCEL_GRACE_SECONDS = 2.0


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, default=str), encoding="utf-8")
    temporary.replace(path)


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _tail(path, limit=4000):
    """Last ``limit`` characters of a text file, or ``None`` when unreadable."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return text[-limit:]


def paths(jobs_dir, job_id):
    """The per-job scratch paths used by the parent and the child.

    Scratch lives in a ``.runner`` subdirectory of the jobs directory on purpose:
    the directory itself is globbed for ``*.json`` records, and a payload left
    behind by a job that was killed before it could clean up would then be read as
    a job record — which took the whole list endpoint down with
    ``KeyError: 'created_at'``.
    """
    base = Path(jobs_dir) / ".runner"
    return {
        "payload": base / ("%s.job.json" % job_id),
        "blob": base / ("%s.job.pkl" % job_id),
        "stop": base / ("%s.stop.json" % job_id),
        "result": base / ("%s.result.json" % job_id),
        "log": base / ("%s.job.log" % job_id),
    }


def _kill_group(process):
    """SIGKILL the child's process group (joblib/loky grandchildren included)."""
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # Fall back to the single process; the group is already gone or not ours.
        try:
            process.kill()
        except (ProcessLookupError, OSError):
            pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:  # pragma: no cover - unkillable child
        pass


def _terminate_group(process, sigterm_grace_s=1.0):
    """Ask the child's process group to exit, then SIGKILL it if it refuses.

    SIGTERM is what lets a child that is between evaluations flush its own log
    and exit; a child that is inside a C extension ignores it and is killed after
    ``sigterm_grace_s``. Both signals target the whole group, so the loky workers
    a fit created are reaped too.
    """
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            process.terminate()
        except (ProcessLookupError, OSError):
            pass
    try:
        process.wait(timeout=max(float(sigterm_grace_s), 0.0))
        return
    except subprocess.TimeoutExpired:
        pass
    _kill_group(process)


def run_isolated(
    job,
    fn,
    *,
    jobs_dir,
    home,
    compute_limits=None,
    deadline_s=None,
    stop_mode=None,
    stop_grace_s=None,
    cancel_grace_s=None,
    poll_seconds=POLL_SECONDS,
):
    """Run ``fn`` in a child process; return the verdict as a plain dict.

    ``stop_mode`` is polled for a user pause/cancel (the mode name, or ``None``).
    ``deadline_s`` is a wall-clock budget in seconds; ``None`` means "no limit".
    A ``pause`` gets ``stop_grace_s`` to reach a checkpoint; a ``cancel`` gets
    ``cancel_grace_s`` (default 2 s) because it abandons the run. After that
    grace the child's whole process group is terminated. The returned dict always
    has ``status``; ``completed`` carries ``result``, a failure carries
    ``error``/``traceback``, and both ``stopped`` and ``timed_out`` explain
    themselves under ``stop``/``deadline``.
    """
    scratch = paths(jobs_dir, job["job_id"])
    scratch["payload"].parent.mkdir(parents=True, exist_ok=True)
    grace = (
        DEFAULT_STOP_GRACE_SECONDS
        if stop_grace_s is None
        else float(stop_grace_s)
    )
    cancel_grace = (
        DEFAULT_CANCEL_GRACE_SECONDS
        if cancel_grace_s is None
        else float(cancel_grace_s)
    )
    verdict = {
        "status": "failed",
        "result": None,
        "error": None,
        "traceback": None,
        "stop": None,
        "deadline": None,
        "killed": False,
        "runner_exit": None,
        "stderr_tail": None,
    }

    try:
        import cloudpickle
    except ImportError:  # pragma: no cover - joblib always vendors a copy
        from joblib.externals import cloudpickle  # type: ignore[import-not-found]

    started = time.monotonic()
    scratch["blob"].write_bytes(cloudpickle.dumps(fn))
    _write_json(
        scratch["payload"],
        {
            "home": str(home),
            "job": {
                "job_id": job["job_id"],
                "task_name": job.get("task_name"),
                "kind": job.get("kind"),
            },
            "compute": dict(compute_limits or {}),
            "blob_path": str(scratch["blob"]),
            "result_path": str(scratch["result"]),
            "stop_path": str(scratch["stop"]),
        },
    )
    for stale in (scratch["stop"], scratch["result"]):
        if stale.exists():
            stale.unlink()

    environment = dict(os.environ)
    environment["SKSURROGATE_API_HOME"] = str(home)
    with open(scratch["log"], "ab") as log_handle:
        process = subprocess.Popen(
            [sys.executable, "-m", "api.job_runner", str(scratch["payload"])],
            cwd=str(PACKAGE_ROOT),
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # its own process group: we can kill the tree
        )

    stop_written = False
    deadline_at = None if deadline_s is None else started + float(deadline_s)
    deadline_limit = None if deadline_s is None else float(deadline_s)
    kill_at = None
    kill_mode = None
    kill_grace = grace
    try:
        while True:
            exit_code = process.poll()
            if exit_code is not None:
                break
            now = time.monotonic()
            mode = stop_mode() if stop_mode is not None else None
            if mode and not stop_written:
                _write_json(scratch["stop"], {"mode": mode, "requested_at": _now()})
                stop_written = True
                kill_grace = cancel_grace if mode == "cancel" else grace
                kill_at = now + kill_grace
                kill_mode = mode
            if deadline_at is not None and now >= deadline_at and verdict["deadline"] is None:
                # First ask for a clean stop at the next checkpoint (the search
                # keeps its checkpoint), then escalate to a kill.
                verdict["deadline"] = {
                    "limit_s": deadline_limit,
                    "hit_at": _now(),
                    "elapsed_s": round(now - started, 1),
                }
                if not stop_written:
                    _write_json(scratch["stop"], {"mode": "pause", "requested_at": _now()})
                    stop_written = True
                    kill_mode = "pause"
                kill_grace = grace
                kill_at = now + grace
            if kill_at is not None and now >= kill_at:
                verdict["killed"] = True
                _terminate_group(process)
                break
            time.sleep(poll_seconds)
    finally:
        if process.poll() is None:  # an exception in this loop must not orphan the job
            verdict["killed"] = True
            _kill_group(process)

    verdict["elapsed_s"] = round(time.monotonic() - started, 1)
    verdict["runner_exit"] = process.returncode

    child = _read_json(scratch["result"])
    if isinstance(child, dict):
        verdict.update(
            status=str(child.get("status") or "failed"),
            result=child.get("result"),
            error=child.get("error"),
            traceback=child.get("traceback"),
            stop=child.get("stop"),
        )
    elif verdict["deadline"] is not None:
        # No verdict: the child was mid-fit when its deadline expired.
        verdict.update(
            status="timed_out",
            error=(
                "Job exceeded its %.0f s wall-clock deadline and was terminated "
                "before it could checkpoint." % (deadline_limit or 0.0)
            ),
            stop={"mode": "pause", "requested_at": verdict["deadline"]["hit_at"]},
        )
    elif verdict["killed"] and kill_mode:
        # A user stop that the child ignored long enough to be killed. The
        # checkpoint state is whatever the last completed evaluation wrote.
        if kill_mode == "cancel":
            reason = "Job did not stop within %.0f s and was terminated." % kill_grace
        else:
            reason = (
                "Job did not reach a checkpoint within %.0f s and was terminated."
                % kill_grace
            )
        verdict.update(
            status="stopped",
            stop={"mode": kill_mode, "requested_at": _now()},
            error=reason,
        )
    else:
        verdict.update(
            status="failed",
            error="The job process exited with code %r without writing a result."
            % (process.returncode,),
            stderr_tail=_tail(scratch["log"]),
        )

    if verdict["status"] == "stopped":
        # A clean stop requested by the deadline is a *pause*: the checkpoint is
        # the point of the deadline, so it must survive.
        if verdict["deadline"] is not None and not verdict["stop"]:
            verdict["stop"] = {"mode": "pause", "requested_at": verdict["deadline"]["hit_at"]}
    if verdict["status"] == "failed" and not verdict["stderr_tail"]:
        verdict["stderr_tail"] = _tail(scratch["log"])

    for key in ("payload", "blob", "stop", "result"):
        try:
            scratch[key].unlink()
        except OSError:
            pass
    return verdict
