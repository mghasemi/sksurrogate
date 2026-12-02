"""Diagnostic curves must be scored on rows the bundle was not fitted on.

``bundle_curves`` used to split the pool partition 75/25 and score the bundle on
the 25% — rows the bundle had been fitted on, since a bundle is trained on the
whole partition. On the Churn task that reported ``AUC = 1.000000`` where a fit on
the 75% scored ``0.864737`` on the same rows. These tests pin the two honest
paths and the regression itself.
"""

import importlib.util
import io

import numpy as np
import pandas as pd
import pytest

if importlib.util.find_spec("httpx") is None:
    pytest.importorskip("httpx2")
from fastapi.testclient import TestClient  # noqa: E402

from api.config import settings  # noqa: E402
from api.main import app  # noqa: E402
from SKSurrogate import ModelBundle, save_bundle  # noqa: E402
from SKSurrogate.DataProcess import ArrayAsFrame  # noqa: E402

from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

TASK = "curves-task"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "root", tmp_path)
    settings.ensure()
    return TestClient(app)


def _frame(rows=600, seed=0):
    """Two informative columns and a noisy label — nothing separable to 1.0."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=rows)
    b = rng.normal(size=rows)
    logit = 1.2 * a - 0.8 * b
    y = (rng.random(rows) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"a": a, "b": b, "y": y})


def _register(client, frame, partition="train"):
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    response = client.post(
        f"/api/datasets/{TASK}/register",
        data={"target": "y", "partition": partition},
        files={"file": ("data.csv", buffer.getvalue().encode("utf-8"), "text/csv")},
    )
    assert response.status_code == 200, response.text


def _save_bundle(frame, version):
    """A depth-unlimited tree memorises its rows: in-sample AUC ≈ 1.0."""
    pipeline = Pipeline(
        [
            ("as_frame", ArrayAsFrame(columns=["a", "b"])),
            ("classifier", DecisionTreeClassifier(random_state=0)),
        ]
    ).fit(frame[["a", "b"]], frame["y"])
    bundle = ModelBundle(
        pipeline,
        task_name=TASK,
        model_version=version,
        schema={"a": "float64", "b": "float64"},
        dependencies={},
    )
    save_bundle(bundle, settings.task_bundles_dir(TASK) / f"{version}.bundle")


def _curves(client, version, bins=5):
    response = client.get(f"/api/evaluation/{TASK}/{version}/curves?bins={bins}")
    assert response.status_code == 200, response.text
    return response.json()


def test_train_only_task_refits_and_the_plotted_auc_is_not_the_in_sample_one(client):
    frame = _frame(seed=0)
    _register(client, frame)
    _save_bundle(frame, "memoriser-v1")

    payload = _curves(client, "memoriser-v1")
    protocol = payload["evaluation_protocol"]

    assert protocol["model_refit"] is True, protocol
    assert protocol["holdout_partition"] is None
    assert protocol["test_fraction"] == 0.25
    assert payload["n_test_samples"] == 150
    # The tree nearly memorises the quarter it was fitted on …
    assert protocol["in_sample_auc"] > 0.95, protocol
    # … while the refit-on-75% curve plotted here is honestly worse, and the
    # plotted AUC is that curve's, not the memorised number.
    assert protocol["holdout_auc"] < 0.95, protocol
    assert protocol["holdout_auc"] == pytest.approx(payload["roc"]["auc"])
    assert payload["roc"]["auc"] < protocol["in_sample_auc"]


def test_the_refit_is_reused_when_only_the_bin_count_changes(client):
    frame = _frame(seed=1)
    _register(client, frame)
    _save_bundle(frame, "memoriser-v2")

    first = _curves(client, "memoriser-v2", bins=5)["evaluation_protocol"]
    second = _curves(client, "memoriser-v2", bins=10)["evaluation_protocol"]

    assert first["model_refit"] is True and second["model_refit"] is True
    # Same split, same fit: a bin change must not pay for a second refit.
    assert first["refit_seconds"] == second["refit_seconds"]


def test_a_registered_test_partition_is_the_curve_set_and_no_refit_happens(client):
    train = _frame(seed=2)
    holdout = _frame(seed=3)
    _register(client, train, partition="train")
    _register(client, holdout, partition="test")
    _save_bundle(train, "holdout-v1")

    payload = _curves(client, "holdout-v1")
    protocol = payload["evaluation_protocol"]

    assert protocol["holdout_partition"] == "test"
    assert protocol["model_refit"] is False
    assert protocol["refit_seconds"] is None
    assert protocol["test_fraction"] is None
    assert payload["n_test_samples"] == len(holdout)
    assert payload["roc"]["auc"] == pytest.approx(protocol["holdout_auc"])
