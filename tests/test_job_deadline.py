"""Hard wall-clock deadlines for background jobs (process isolation).

The point of these tests is the property a thread cannot offer: a job that never
returns is *stopped*, and the platform keeps working. They exercise the real
child process (``python -m api.job_runner``), not a mock, because the whole
mechanism lives in the process boundary.
"""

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


class TestJobManagerIsolation:
    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        pytest.importorskip("httpx")
        from fastapi.testclient import TestClient

        from api.main import app

        monkeypatch.setattr(settings, "root", tmp_path)
        settings.ensure()
        monkeypatch.setitem(settings.__dict__, "job_isolation", "process")
        return TestClient(app)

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
