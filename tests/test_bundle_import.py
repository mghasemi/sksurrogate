"""Bundle import: admission policy, containment and provenance.

The import route is the only way a pickle enters the instance from outside, so the
tests here are about refusal as much as success: a foreign task, a tampered
sidecar, a non-bundle body, a version that already exists, strict mode without a
manifest, and the kill switch. The happy path has to prove the imported model
predicts what the original did.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

if importlib.util.find_spec("httpx") is None:
    pytest.importorskip("httpx2")
from fastapi.testclient import TestClient  # noqa: E402

from api.config import settings  # noqa: E402
from api.main import app  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "root", tmp_path)
    settings.ensure()
    return TestClient(app)


def _train(client, task, *, seed=7, rows=80):
    rng = np.random.RandomState(seed)
    a = rng.normal(size=rows)
    frame = pd.DataFrame({"a": a, "b": rng.normal(size=rows), "y": 2.0 * a + rng.normal(scale=0.1, size=rows)})
    registered = client.post(
        "/api/datasets/%s/register" % task,
        data={"target": "y", "partition": "train"},
        files={"file": ("t.csv", frame.to_csv(index=False), "text/csv")},
    )
    assert registered.status_code == 200, registered.text
    trained = client.post(
        "/api/bundles/%s/train-baseline" % task,
        json={"estimator": "linear_regression", "validation_partition": None},
    )
    assert trained.status_code == 200, trained.text
    return trained.json()["model_version"], frame


def _bundle_bytes(task, version):
    path = settings.task_bundles_dir(task) / (version + ".bundle")
    sidecar = Path(str(path) + ".manifest.json")
    return path.read_bytes(), sidecar.read_text(encoding="utf-8")


def _post_import(client, task, payload, *, sidecar=None, version="", adopt=False, dry=False, headers=None):
    files = {"file": ("model.bundle", payload, "application/octet-stream")}
    if sidecar is not None:
        files["sidecar"] = ("model.bundle.manifest.json", sidecar.encode(), "application/json")
    return client.post(
        "/api/bundles/%s/import" % task,
        data={
            "version": version,
            "adopt_task": "true" if adopt else "false",
            "dry_run": "true" if dry else "false",
        },
        files=files,
        headers=headers,
    )


def _predict(client, task, version, rows):
    return client.post(
        "/api/inference/%s/predict" % task,
        json={"model_version": version, "rows": rows},
    )


def test_dry_run_reports_without_writing_anything(client):
    task = "import-dry"
    version, _ = _train(client, task)
    payload, sidecar = _bundle_bytes(task, version)
    before = sorted(p.name for p in settings.task_bundles_dir(task).iterdir())

    response = _post_import(client, task, payload, sidecar=sidecar, dry=True)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["written"] is False and body["dry_run"] is True
    assert body["origin_task"] == task
    assert body["integrity"]["verified"] is True
    assert sorted(p.name for p in settings.task_bundles_dir(task).iterdir()) == before


def test_import_round_trips_predictions(client):
    task = "import-round-trip"
    version, frame = _train(client, task)
    payload, sidecar = _bundle_bytes(task, version)
    rows = [{"a": 0.75, "b": -0.25}, {"a": -1.5, "b": 0.5}]
    original = _predict(client, task, version, rows)
    assert original.status_code == 200, original.text

    imported = _post_import(client, task, payload, sidecar=sidecar)
    assert imported.status_code == 200, imported.text
    body = imported.json()
    assert body["written"] is True
    assert body["model_version"] != version  # never overwrite an existing version
    assert body["sha256"]

    again = _predict(client, task, body["model_version"], rows)
    assert again.status_code == 200, again.text
    assert again.json()["predictions"] == original.json()["predictions"]


def test_collision_mints_a_new_version_and_keeps_the_original(client):
    task = "import-collision"
    version, _ = _train(client, task)
    payload, sidecar = _bundle_bytes(task, version)
    original_bytes = payload

    first = _post_import(client, task, payload, sidecar=sidecar)
    second = _post_import(client, task, payload, sidecar=sidecar)
    assert first.status_code == second.status_code == 200
    assert first.json()["model_version"] != second.json()["model_version"]
    assert "-import-" in second.json()["model_version"]
    # History is append-only: the original file is byte-identical afterwards.
    assert (settings.task_bundles_dir(task) / (version + ".bundle")).read_bytes() == original_bytes


def test_tampered_sidecar_is_refused_and_nothing_is_written(client):
    task = "import-tampered"
    version, _ = _train(client, task)
    payload, sidecar = _bundle_bytes(task, version)
    record = json.loads(sidecar)
    record["artifact"]["sha256"] = "0" * 64
    before = sorted(p.name for p in settings.task_bundles_dir(task).iterdir())

    response = _post_import(client, task, payload, sidecar=json.dumps(record))
    assert response.status_code == 409, response.text
    assert "checksum" in response.json()["detail"].lower()
    assert sorted(p.name for p in settings.task_bundles_dir(task).iterdir()) == before


def test_a_foreign_task_is_refused_unless_adopted(client):
    source = "import-source"
    version, _ = _train(client, source)
    payload, sidecar = _bundle_bytes(source, version)

    refused = _post_import(client, "import-target", payload, sidecar=sidecar, dry=True)
    assert refused.status_code == 409, refused.text
    assert "trained for task" in refused.json()["detail"]

    adopted = _post_import(client, "import-target", payload, sidecar=sidecar, adopt=True, dry=True)
    assert adopted.status_code == 200, adopted.text
    body = adopted.json()
    assert body["origin_task"] == source
    assert any("measured on task" in warning for warning in body["warnings"])


def test_a_non_bundle_body_is_refused_before_it_is_loaded(client):
    response = _post_import(client, "import-garbage", b"a,b,y\n1,2,3\n")
    assert response.status_code == 422, response.text
    assert "not a model bundle" in response.json()["detail"]


def test_strict_mode_requires_the_manifest(client, monkeypatch):
    task = "import-strict"
    version, _ = _train(client, task)
    payload, _ = _bundle_bytes(task, version)
    monkeypatch.setenv("SKSURROGATE_STRICT_BUNDLES", "1")
    response = _post_import(client, task, payload)
    assert response.status_code == 409, response.text
    assert "sidecar" in response.json()["detail"]


def test_the_kill_switch_disables_import(client, monkeypatch):
    task = "import-disabled"
    version, _ = _train(client, task)
    payload, sidecar = _bundle_bytes(task, version)
    monkeypatch.setenv("SKSURROGATE_ALLOW_BUNDLE_IMPORT", "0")
    response = _post_import(client, task, payload, sidecar=sidecar)
    assert response.status_code == 403, response.text
    assert "SKSURROGATE_ALLOW_BUNDLE_IMPORT" in response.json()["detail"]


def test_an_oversized_bundle_is_refused_with_413(client, monkeypatch):
    task = "import-oversize"
    version, _ = _train(client, task)
    payload, sidecar = _bundle_bytes(task, version)
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    response = _post_import(client, task, payload, sidecar=sidecar)
    assert response.status_code == 413, response.text
    assert "SKSURROGATE_MAX_UPLOAD_MB" in response.json()["detail"]


def test_import_is_administrator_only(client, tmp_path, monkeypatch):
    """Under enforced auth an analyst cannot import, even with a valid session."""
    from api import auth

    monkeypatch.setattr(settings, "api_key", None)
    monkeypatch.setattr(settings, "require_auth", True)
    auth.reset_store()
    store = auth.store()
    store.create_user("admin", "admin-password-1", is_admin=True)
    store.create_user("analyst", "analyst-password-1", is_admin=False)
    origin = {"Origin": "http://testserver", "Host": "testserver"}
    enforced = TestClient(app)

    login = enforced.post(
        "/api/auth/login",
        json={"username": "analyst", "password": "analyst-password-1"},
        headers=origin,
    )
    assert login.status_code == 200, login.text
    refused = _post_import(enforced, "import-admin", b"\x80\x04\x95", headers=origin)  # never parsed
    assert refused.status_code == 403, refused.text
    assert "Administrator privileges required" in refused.json()["detail"]

    enforced.cookies.clear()
    login = enforced.post(
        "/api/auth/login",
        json={"username": "admin", "password": "admin-password-1"},
        headers=origin,
    )
    assert login.status_code == 200, login.text
    admitted = _post_import(enforced, "import-admin", b"\x80\x04\x95", headers=origin)
    assert admitted.status_code == 422, admitted.text  # past auth, stopped by the pickle sniff
    auth.reset_store()


def test_an_imported_winner_says_its_metric_was_measured_elsewhere(client, tmp_path):
    """Ranking accepts the import but the badge must not pass it off as a local score."""
    from sklearn.linear_model import LinearRegression
    from SKSurrogate import ModelBundle, save_bundle

    task = "import-best"
    _train(client, task)
    external = tmp_path / "external"
    external.mkdir()
    frame = np.random.RandomState(0).normal(size=(20, 2))
    bundle = ModelBundle(
        LinearRegression().fit(frame, frame[:, 0]),
        task_name="elsewhere",
        model_version="champion",
        metrics={"score": 0.9999},
    )
    bundle.metadata = {"feature_columns": ["a", "b"]}
    save_bundle(bundle, external / "champion.bundle")
    payload = (external / "champion.bundle").read_bytes()
    sidecar = (external / "champion.bundle.manifest.json").read_text(encoding="utf-8")

    imported = _post_import(client, task, payload, sidecar=sidecar, adopt=True)
    assert imported.status_code == 200, imported.text
    assert imported.json()["model_version"] == "champion"

    best = client.get("/api/bundles/%s/best?metric=score" % task)
    assert best.status_code == 200, best.text
    body = best.json()
    assert body["model_version"] == "champion"
    assert body["imported"] is True
    assert "imported" in body["scope"]


def test_a_zlib_compressed_bundle_is_still_a_bundle(client, tmp_path):
    """The sniff must not reject what joblib itself would load (compress=3)."""
    import joblib
    from SKSurrogate import load_bundle

    task = "import-compressed"
    version, _ = _train(client, task)
    bundle = load_bundle(settings.task_bundles_dir(task) / (version + ".bundle"), strict_dependencies=False)
    target = tmp_path / "compressed.bundle"
    joblib.dump(bundle.to_record(), target, compress=3)  # the payload save_bundle writes, zlib-compressed

    response = _post_import(client, task, target.read_bytes(), dry=True)
    assert response.status_code == 200, response.text
    assert response.json()["model_version"]


def test_a_stale_quarantine_directory_is_pruned_at_startup(client):
    """A crashed import must not leave a hostile pickle on disk forever."""
    import os
    import time

    staging = settings.import_staging_dir
    stale = staging / "stale"
    fresh = staging / "fresh"
    (stale / "x").mkdir(parents=True)
    fresh.mkdir(parents=True, exist_ok=True)
    old = time.time() - 3 * 86400
    os.utime(stale, (old, old))

    settings.ensure()
    assert not stale.exists()
    assert fresh.exists()


def test_the_import_is_recorded_as_provenance_not_as_a_measurement(client):
    task = "import-provenance"
    version, _ = _train(client, task)
    payload, sidecar = _bundle_bytes(task, version)
    original = client.get("/api/bundles/%s/%s" % (task, version)).json()

    imported = _post_import(client, task, payload, sidecar=sidecar, version="teamA-model")
    assert imported.status_code == 200, imported.text
    assert imported.json()["model_version"] == "teamA-model"

    detail = client.get("/api/bundles/%s/%s" % (task, "teamA-model"))
    assert detail.status_code == 200, detail.text
    record = detail.json()
    # Metrics travel with the artifact unchanged: the import did not measure anything.
    assert record["metrics"] == original["metrics"]
    audit = [event for event in record.get("audit_events", []) if event.get("event_type") == "import"]
    assert audit, record.get("audit_events")
    assert audit[-1]["details"]["origin_task"] == task
    assert audit[-1]["details"]["origin_model_version"] == version
