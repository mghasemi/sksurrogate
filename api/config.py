"""Storage layout configuration for the SKSurrogate API.

Everything is filesystem + SQLite based (see dev-notes/ui-plan.md, section 9):
auth is opt-in via environment variables (documented below), and no external
database or object storage is required for v1.
"""

import os
import shutil
import time
from pathlib import Path

from .safety import safe_segment


def _flag(value):
    """Parse an on/off environment variable (``1``/``true``/``yes``)."""
    return (value or "").strip().lower() in {"1", "true", "yes"}


def _int_env(name, default):
    """Read a positive integer environment variable, falling back on bad input."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def _optional_int_env(name, default):
    """Like :func:`_int_env`, but ``0`` is a valid value (meaning "unlimited")."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return parsed if parsed >= 0 else default


def _choice_env(name, default, choices):
    """Read one of ``choices`` from the environment, falling back on bad input."""
    raw = (os.environ.get(name) or "").strip().lower()
    return raw if raw in choices else default


class Settings:
    """Resolves the on-disk layout under a single configurable root directory.

    Security knobs (all optional — v1 defaults keep the API open for local use):

    - ``SKSURROGATE_API_KEY``: when set, every endpoint except ``/api/health``
      requires this key (sent as an ``X-API-Key`` header, a Bearer token, or —
      on WebSocket routes only — an ``api_key`` query parameter). It resolves
      to an admin-equivalent **break-glass** principal
      (``api.auth.STATIC_KEY``) and needs no user account.
    - ``SKSURROGATE_REQUIRE_AUTH``: ``1``/``true``/``yes`` makes the API refuse
      to start unless at least one credential exists — the shared key, an
      existing account, or bootstrap credentials below. Also switches the
      middleware from "reject a wrong key" to "require an identity": browser
      sessions, per-user API keys and the shared key are all accepted, and
      ``/api/auth/status``/``login`` are the only anonymous routes. Read in
      ``api.main`` at import time (``Settings.require_auth``) and re-read there
      at call time for the fail-fast check.
    - ``SKSURROGATE_ADMIN_USERNAME`` / ``SKSURROGATE_ADMIN_PASSWORD``: create
      that administrator on first start when no such user exists (idempotent;
      ignored once the account exists). Delete the password variable after the
      first successful start.
    - ``SKSURROGATE_API_CORS_ORIGINS``: comma-separated list of allowed CORS
      origins. When unset, only local dev origins (localhost / 127.0.0.1 on any
      port) are allowed instead of the old wildcard.
    - ``SKSURROGATE_SESSION_TTL``: lifetime in seconds of a browser session
      (default ``604800``, i.e. 7 days).
    - ``SKSURROGATE_SESSION_COOKIE_SECURE``: ``1``/``true``/``yes`` adds the
      ``Secure`` flag to the session cookie. Set it whenever the UI is served
      over HTTPS.
    - ``SKSURROGATE_MAX_UPLOAD_MB``: largest accepted dataset upload in
      megabytes (default ``256``). Enforced while streaming, so an oversized
      body is refused with 413 before it is buffered or parsed.
    - ``SKSURROGATE_RATE_LIMIT``: ``1``/``true``/``yes`` enables per-client token
      buckets for job submissions and inference. Off by default. The rates are
      ``SKSURROGATE_RATE_LIMIT_JOBS_PER_MINUTE`` (default 60) and
      ``SKSURROGATE_RATE_LIMIT_INFERENCE_PER_MINUTE`` (default 300). Buckets are
      per process, so a multi-worker deployment gets per-worker limits — put a
      real limiter in front of a public deployment.
    - ``SKSURROGATE_JOB_ISOLATION``: ``thread`` (default) or ``process``. Under
      ``process`` each experiment/pipeline-optimization job runs in a child
      process with its own process group, which is what makes a hard wall-clock
      deadline possible (see :mod:`api.isolation`).
    - ``SKSURROGATE_JOB_TIMEOUT_S``: hard deadline per job in seconds (default
      ``3600``; ``0`` disables it). Enforced only under ``process`` isolation.
    - ``SKSURROGATE_JOB_STOP_GRACE_S``: seconds a job gets to reach a checkpoint
      after the deadline fires (default ``20``) before it is killed.
    """

    def __init__(self, root=None):
        self.root = Path(root or os.environ.get("SKSURROGATE_API_HOME", "./var/sksurrogate-api")).resolve()
        self.api_key = os.environ.get("SKSURROGATE_API_KEY") or None
        self.require_auth = _flag(os.environ.get("SKSURROGATE_REQUIRE_AUTH"))
        self.session_ttl_seconds = _int_env("SKSURROGATE_SESSION_TTL", 7 * 24 * 3600)
        self.session_cookie_secure = _flag("SKSURROGATE_SESSION_COOKIE_SECURE")
        #: Largest accepted upload in megabytes. Enforced while streaming, before
        #: any parser sees the body (``api.uploads.read_upload``).
        self.max_upload_mb = _int_env("SKSURROGATE_MAX_UPLOAD_MB", 256)
        #: Token-bucket limiting for job submissions and inference (``api.ratelimit``).
        #: Off by default: the shipped deployment is single-process behind a
        #: localhost port, and a limiter there would surprise a local user.
        self.rate_limit_enabled = _flag("SKSURROGATE_RATE_LIMIT")
        self.rate_limit_jobs_per_minute = _int_env(
            "SKSURROGATE_RATE_LIMIT_JOBS_PER_MINUTE", 60
        )
        self.rate_limit_inference_per_minute = _int_env(
            "SKSURROGATE_RATE_LIMIT_INFERENCE_PER_MINUTE", 300
        )
        self.cors_origins = [o.strip() for o in os.environ.get("SKSURROGATE_API_CORS_ORIGINS", "").split(",") if o.strip()]

        # -- job runtime budget -------------------------------------------
        #: Where a job runs. ``process`` runs each heavy job in a child process
        #: so Stop and the wall-clock deadline can actually terminate a fit that
        #: is stuck inside a C extension; ``thread`` cannot be interrupted and is
        #: only appropriate for the embedded/test path, where jobs are short and
        #: monkeypatches must be visible in-process.
        #:
        #: A deployed API (``SKSURROGATE_MODE=dev|prod``) therefore defaults to
        #: ``process``: a cooperative stop is not a safe stop, and discovering
        #: that only after a 12-hour SVC fit is an unreasonable default.
        _mode = (os.environ.get("SKSURROGATE_MODE") or "").strip().lower()
        _default_isolation = "process" if _mode in {"dev", "prod"} else "thread"
        self.job_isolation = _choice_env(
            "SKSURROGATE_JOB_ISOLATION", _default_isolation, {"thread", "process"}
        )
        #: Hard wall-clock budget per job, in seconds. ``0`` disables the
        #: deadline. Only enforced under ``process`` isolation, where the job can
        #: actually be stopped.
        self.job_timeout_seconds = _optional_int_env("SKSURROGATE_JOB_TIMEOUT_S", 3600)
        #: Seconds a job gets to reach a checkpoint after its deadline is hit,
        #: before its process group is killed.
        self.job_stop_grace_seconds = float(
            _optional_int_env("SKSURROGATE_JOB_STOP_GRACE_S", 20)
        )
        #: Seconds a *cancel* gets before its process group is killed. A pause
        #: keeps ``job_stop_grace_seconds`` so the search can write a checkpoint;
        #: a cancel abandons the run, so a shorter grace only makes Stop feel
        #: immediate. ``0`` kills as soon as the request is observed.
        _cancel_grace = _optional_int_env("SKSURROGATE_JOB_CANCEL_GRACE_S", 2)
        self.job_cancel_grace_seconds = (
            2.0 if _cancel_grace is None else float(_cancel_grace)
        )

    @property
    def job_deadline(self):
        """The effective per-job deadline in seconds, or ``None`` when unlimited."""
        return None if self.job_timeout_seconds <= 0 else float(self.job_timeout_seconds)

    @property
    def auth_db_path(self):
        """SQLite database holding users, sessions and API keys."""
        return self.root / "auth" / "auth.db"

    @property
    def acl_db_path(self):
        """SQLite database holding ownership and sharing grants (see ``api.acl``)."""
        return self.root / "auth" / "acl.db"

    @property
    def auth_enforced(self):
        """Whether callers must identify themselves (see the class docstring)."""
        return self.require_auth or self.api_key is not None

    @property
    def datasets_dir(self):
        return self.root / "datasets"

    @property
    def mltrace_dir(self):
        return self.root / "mltrace"

    @property
    def bundles_dir(self):
        return self.root / "bundles"

    @property
    def registry_dir(self):
        return self.root / "registry"

    @property
    def predictions_dir(self):
        return self.root / "predictions"

    @property
    def monitoring_dir(self):
        return self.root / "monitoring"

    @property
    def jobs_dir(self):
        return self.root / "jobs"

    @property
    def logs_dir(self):
        return self.root / "logs"

    @property
    def checkpoints_dir(self):
        return self.root / "checkpoints"

    @property
    def reports_dir(self):
        return self.root / "reports"

    @property
    def projects_dir(self):
        return self.root / "projects"

    @property
    def settings_dir(self):
        return self.root / "settings"

    @property
    def serving_dir(self):
        """Serving pins: which model each task is currently serving (``api.serving``)."""
        return self.root / "serving"

    @property
    def compute_settings_path(self):
        """Persisted compute budget (see :mod:`api.compute`)."""
        return self.settings_dir / "compute.json"

    def ensure(self):
        for directory in (
            self.datasets_dir,
            self.mltrace_dir,
            self.bundles_dir,
            self.registry_dir,
            self.predictions_dir,
            self.monitoring_dir,
            self.jobs_dir,
            self.logs_dir,
            self.checkpoints_dir,
            self.reports_dir,
            self.projects_dir,
            self.settings_dir,
            self.serving_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self._prune_import_staging()
        return self

    def _prune_import_staging(self, max_age_s=86400):
        """Drop quarantined uploads left behind by a crashed import.

        ``api.bundle_import`` removes its staging directory in a ``finally``; a
        hard kill can still leave a hostile pickle on disk, so anything older
        than a day is deleted at startup. Failures are ignored — a stale staging
        file must never stop the API from starting.
        """
        staging = self.import_staging_dir
        if not staging.is_dir():
            return
        cutoff = time.time() - max_age_s
        for entry in staging.iterdir():
            try:
                if entry.stat().st_mtime < cutoff:
                    shutil.rmtree(entry, ignore_errors=True)
            except OSError:
                continue

    @property
    def import_staging_dir(self):
        """Quarantine for uploaded bundles; see :mod:`api.bundle_import`."""
        return self.root / ".import"

    def task_dataset_dir(self, task_name):
        return self.datasets_dir / safe_segment(task_name, "task name")

    def mltrace_db_path(self, task_name):
        return self.mltrace_dir / (safe_segment(task_name, "task name") + ".db")

    def task_bundles_dir(self, task_name):
        return self.bundles_dir / safe_segment(task_name, "task name")

    def task_predictions_dir(self, task_name):
        return self.predictions_dir / safe_segment(task_name, "task name")

    def monitor_log_path(self, task_name, model_version):
        return (
            self.monitoring_dir
            / safe_segment(task_name, "task name")
            / (safe_segment(model_version, "model version") + ".json")
        )

    def monitor_alerts_path(self, task_name):
        return self.monitoring_dir / safe_segment(task_name, "task name") / "alerts.jsonl"

    def job_record_path(self, job_id):
        return self.jobs_dir / (safe_segment(job_id, "job id") + ".json")

    def task_serving_path(self, task_name):
        """The serving-pin document for one task (see :mod:`api.serving`)."""
        return self.serving_dir / (safe_segment(task_name, "task name") + ".json")

    def task_checkpoint_dir(self, task_name, job_id):
        return (
            self.checkpoints_dir
            / safe_segment(task_name, "task name")
            / safe_segment(job_id, "job id")
        )

    def task_report_dir(self, task_name, job_id):
        return (
            self.reports_dir
            / safe_segment(task_name, "task name")
            / safe_segment(job_id, "job id")
        )


settings = Settings().ensure()
