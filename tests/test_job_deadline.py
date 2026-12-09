"""Hard wall-clock deadlines for background jobs (process isolation).

The point of these tests is the property a thread cannot offer: a job that never
returns is *stopped*, and the platform keeps working. They exercise the real
child process (``python -m api.job_runner``), not a mock, because the whole
mechanism lives in the process boundary.
"""

import json
import os
import time
from pathlib import Path

import pytest

from api import control, logs
from api.config import settings
from api.isolation import paths, run_isolated
from api.jobs import job_manager


def _terminal(client, job_id, timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        record = client.get("/api/jobs/" + job_id).json()
        if record["status"] not in ("queued", "running"):
            return record
        time.sleep(0.2)
    raise AssertionError("job did not reach a terminal status within %.0fs" % timeout)


class TestRunIsolated:
    def test_completes_and_returns_a_json_result(self, tmp_path):
        def job():
            return {"ok": True, "value": 42}

        verdict = run_isolated(
            {"job_id": "t-complete", "task_name": "t", "kind": "test"},
            job,
            jobs_dir=tmp_path,
            home=tmp_path,
            deadline_s=60,
        )

        assert verdict["status"] == "completed"
        assert verdict["result"] == {"ok": True, "value": 42}
        assert verdict["killed"] is False
        # The scratch payload is cleaned up; only the runner log is kept.
        left = {key: path.exists() for key, path in paths(tmp_path, "t-complete").items()}
        assert left["payload"] is False and left["blob"] is False
        assert left["result"] is False and left["stop"] is False

    def test_a_deadline_kills_a_job_that_never_returns(self, tmp_path):
        def job():
            # A genuine hang: no Python-level hook can interrupt this.
            time.sleep(3600)
            return {"ok": True}

        started = time.monotonic()
        verdict = run_isolated(
            {"job_id": "t-hang", "task_name": "t", "kind": "test"},
            job,
            jobs_dir=tmp_path,
            home=tmp_path,
            deadline_s=1.0,
            stop_grace_s=1.0,
        )
        elapsed = time.monotonic() - started

        assert verdict["status"] == "timed_out"
        assert verdict["killed"] is True
        assert verdict["deadline"]["limit_s"] == 1.0
        # Deadline + grace, with generous slack for process startup and teardown.
        assert elapsed < 20.0

    def test_a_stop_request_is_delivered_and_checkpointed(self, tmp_path):
        """A cooperative job stops cleanly (not killed) when asked."""

        def job():
            # This is what a search looks like between candidate evaluations.
            while True:
                active = control.current()
                if active is not None and active.should_stop():
                    from SKSurrogate.structsearch import SearchStopped

                    raise SearchStopped("stop requested")
                time.sleep(0.1)

        requested_at: list[float] = []

        def stop_mode():
            if not requested_at:
                requested_at.append(time.monotonic())
                return None
            return "pause" if time.monotonic() - requested_at[0] > 1.0 else None

        verdict = run_isolated(
            {"job_id": "t-stop", "task_name": "t", "kind": "test"},
            job,
            jobs_dir=tmp_path,
            home=tmp_path,
            deadline_s=60,
            stop_mode=stop_mode,
            stop_grace_s=15,
        )

        assert verdict["status"] == "stopped"
        assert verdict["killed"] is False
        assert verdict["stop"]["mode"] == "pause"

    def test_cancel_kills_a_job_that_ignores_the_stop_request(self, tmp_path):
        """Cancel must not wait for the grace that a pause needs to checkpoint.

        The job never looks at ``control`` — this is the SVC-inside-libsvm case.
        The short cancel grace is what makes Stop an action rather than a wish.
        """

        def job():
            time.sleep(3600)
            return {"never": True}

        started = time.monotonic()
        verdict = run_isolated(
            {"job_id": "t-cancel", "task_name": "t", "kind": "test"},
            job,
            jobs_dir=tmp_path,
            home=tmp_path,
            deadline_s=None,
            stop_mode=lambda: "cancel",
            stop_grace_s=30,
            cancel_grace_s=0.5,
        )
        elapsed = time.monotonic() - started

        assert verdict["status"] == "stopped"
        assert verdict["killed"] is True
        assert verdict["stop"]["mode"] == "cancel"
        assert "did not stop" in (verdict["error"] or "")
        # Cancel grace + SIGTERM grace + polling, not the 30 s pause grace.
        assert elapsed < 10.0

    def test_a_deployed_mode_defaults_to_process_isolation(self, tmp_path, monkeypatch):
        """The safe behaviour is the default; thread is the embedded/test fallback.

        A cooperative stop in a thread cannot interrupt a C extension, so a
        deployed API that silently used ``thread`` was the surprising case this
        test pins down.
        """
        from api.config import Settings

        monkeypatch.setenv("SKSURROGATE_MODE", "dev")
        monkeypatch.delenv("SKSURROGATE_JOB_ISOLATION", raising=False)
        assert Settings(root=tmp_path).job_isolation == "process"

        monkeypatch.delenv("SKSURROGATE_MODE", raising=False)
        assert Settings(root=tmp_path).job_isolation == "thread"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """A TestClient bound to a throwaway API home."""
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from api.main import app

    monkeypatch.setattr(settings, "root", tmp_path)
    settings.ensure()
    monkeypatch.setitem(settings.__dict__, "job_isolation", "process")
    return TestClient(app)


class TestJobManagerIsolation:
    def test_completed_job_round_trips_through_the_child_process(self, client):
        def factory(job_id):
            def run():
                logs.log_event("INFO", "child says hello")
                return {"echo": job_id}

            return run

        job_id = job_manager.submit("deadline-task", "experiment", factory, isolation="process", deadline_s=60)
        record = _terminal(client, job_id)

        assert record["status"] == "completed"
        assert record["isolation"] == "process"
        assert record["result"] == {"echo": job_id}
        # The child's own log line reached the parent through the JSONL file.
        messages = [entry["message"] for entry in logs.store.entries(job_id)]
        assert any("child says hello" in message for message in messages)
        assert any("Job process started" in message for message in messages)

    def test_a_hung_job_is_marked_timed_out_and_keeps_its_resume_info(self, client):
        def factory(job_id):
            def run():
                time.sleep(3600)
                return {"never": True}

            return run

        job_id = job_manager.submit(
            "deadline-task",
            "experiment",
            factory,
            isolation="process",
            deadline_s=0.5,
            metadata_factory=lambda _id: {
                "resume": {"request": {"config": {}}, "checkpoint_job_id": _id, "run_id": _id}
            },
        )
        record = _terminal(client, job_id, timeout=90)

        assert record["status"] == "timed_out"
        assert record["timeout"]["limit_s"] == 0.5
        assert record["resumable"] is True
        assert record["deadline_s"] == 0.5
        # Nothing was deleted: the checkpoint (had one been written) survives.
        assert record.get("cancelled_at") is None

    def test_cancel_from_the_api_kills_a_hung_child(self, client):
        """The user-facing path: POST /stop must end a fit that ignores the flag.

        The child never reads ``control``, so only the parent's process-group
        termination can make this job reach a terminal state before the test's
        timeout — the exact SVC-in-libsvm situation.
        """

        def factory(job_id):
            def run():
                time.sleep(3600)
                return {"never": True}

            return run

        job_id = job_manager.submit(
            "deadline-task", "experiment", factory, isolation="process", deadline_s=None
        )
        deadline = time.time() + 10
        while not job_manager.is_live(job_id) and time.time() < deadline:
            time.sleep(0.05)
        assert job_manager.is_live(job_id)
        # ``is_live`` only means the control object is registered; let the
        # runner reach the child process (and its sleep) before cancelling, or
        # the pre-start stop check answers instead of the kill path.
        time.sleep(1.0)

        response = client.post("/api/jobs/%s/stop" % job_id, json={"mode": "cancel"})
        assert response.status_code == 200, response.text

        record = _terminal(client, job_id, timeout=20)
        assert record["status"] == "cancelled"
        assert record["stop_mode"] == "cancel"
        assert record.get("stop_requested_at")


class TestScratchIsolation:
    def test_scratch_files_stay_out_of_the_record_directory(self, tmp_path):
        def job():
            return {"ok": True}

        run_isolated(
            {"job_id": "t-scratch", "task_name": "t", "kind": "test"},
            job,
            jobs_dir=tmp_path,
            home=tmp_path,
            deadline_s=60,
        )

        # The jobs directory is globbed for records; a payload left there is read
        # as one (KeyError: 'created_at' -> 500 on GET /api/jobs).
        assert list(tmp_path.glob("*.json")) == []
        assert (tmp_path / ".runner").is_dir()
        assert any((tmp_path / ".runner").iterdir())

    def test_a_foreign_json_file_does_not_break_the_job_list(self, client):
        settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        stray = settings.jobs_dir / "left-behind-by-a-killed-job.job.json"
        stray.write_text(
            json.dumps({"job": {"job_id": "nope"}, "blob_path": "/tmp/blob"}), encoding="utf-8"
        )
        try:
            response = client.get("/api/jobs")
            assert response.status_code == 200
            ids = [record["job_id"] for record in response.json()["jobs"]]
            assert "left-behind-by-a-killed-job" not in ids
            # The real records are still listed, newest first.
            created = [record["created_at"] for record in response.json()["jobs"]]
            assert created == sorted(created, reverse=True)
        finally:
            stray.unlink()
