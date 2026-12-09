"""Mixed-type partitions: experiments must search them, and serve them back.

`AML` only installs its fold-local preprocessor when it is handed a
``DataFrame``. The API used to pass ``X.values`` (an object array), so every
candidate pipeline died on the first categorical value:

    ValueError: All candidate pipelines failed to produce a finite CV score:
    pipeline preprocessing failed before evaluation:
    ValueError: could not convert string to float: 'MacDonald'

These tests pin the three parts of the fix: the frame is what reaches ``AML``,
the resulting bundle survives a save/load round trip, and the bundle keeps the
pre-existing contract that explanations and learning curves can predict from
positional arrays once it starts with a DataFrame-only preprocessor.
"""

import importlib.util
import json
import pickle

import numpy as np
import pandas as pd
import pytest

if importlib.util.find_spec("httpx") is None:
    pytest.importorskip("httpx2")
from fastapi.testclient import TestClient  # noqa: E402

from api.config import settings  # noqa: E402
from api.main import app  # noqa: E402
from SKSurrogate import load_bundle  # noqa: E402
from SKSurrogate.dtypes import TEXT_DTYPE_TOKENS  # noqa: E402
from SKSurrogate.DataProcess import (  # noqa: E402
    ArrayAsFrame,
    FoldLocalDataPreprocessor,
    frame_tolerant,
    preprocesses_frames,
)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "root", tmp_path)
    settings.ensure()
    return TestClient(app)


def _register_mixed(client, task, n=90):
    """Register a partition with one free-text column, like Churn's Surname."""
    rng = np.random.RandomState(0)
    frame = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "surname": rng.choice(["MacDonald", "Hargrave", "Smith"], size=n),
        }
    )
    frame["y"] = ((frame["a"] + 0.3 * rng.normal(size=n)) > 0).astype(int)
    response = client.post(
        "/api/datasets/%s/register" % task,
        data={"target": "y", "partition": "train"},
        files={"file": ("t.csv", frame.to_csv(index=False), "text/csv")},
    )
    assert response.status_code == 200, response.text
    return frame


def _wait(client, job_id, attempts=600):
    import time

    for _ in range(attempts):
        record = client.get("/api/jobs/" + job_id).json()
        if record["status"] in ("completed", "failed"):
            return record
        time.sleep(0.25)
    raise AssertionError("job did not finish")


# --------------------------------------------------------------------------- #
# ArrayAsFrame / frame_tolerant
# --------------------------------------------------------------------------- #


def test_array_as_frame_labels_arrays_and_passes_frames_through():
    adapter = ArrayAsFrame(["a", "b"]).fit(np.zeros((4, 2)))
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    assert adapter.transform(frame) is frame

    rebuilt = adapter.transform(np.array([[1.0, 3.0], [2.0, 4.0]]))
    assert list(rebuilt.columns) == ["a", "b"]
    assert rebuilt["b"].tolist() == [3.0, 4.0]


def test_array_as_frame_rejects_the_wrong_width():
    adapter = ArrayAsFrame(["a", "b"]).fit(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="expected 2 feature column"):
        adapter.transform(np.zeros((3, 5)))


def test_frame_tolerant_wraps_cat_cols_encoder_first_pipelines():
    """A ``cat_cols`` bundle starts with a named-column encoder, so it needs the adapter.

    ``BaggingClassifier``/``AdaBoostClassifier`` validate a DataFrame into a positional
    matrix before fitting their base estimator. A pipeline that starts with
    ``OneHotEncoder(cols=[...])`` then dies with ``X does not contain the columns listed
    in cols``; ``frame_tolerant`` must install ``ArrayAsFrame`` in front of it too, not
    only in front of ``FoldLocalDataPreprocessor``.
    """
    from category_encoders.one_hot import OneHotEncoder
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    frame = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, 4.0], "spr": ["l", "h", "l", "m"]}
    )
    encoded = Pipeline(
        [
            ("categorical_encoder", OneHotEncoder(cols=["spr"], return_df=False)),
            ("clf", LogisticRegression(max_iter=200)),
        ]
    )
    # An unfitted encoder-first pipeline cannot name its full column order: the encoder
    # only lists the *encoded* subset. The caller must supply the training order.
    with pytest.raises(ValueError, match="pass columns="):
        frame_tolerant(encoded)

    wrapped = frame_tolerant(encoded, columns=list(frame.columns))
    assert [name for name, _ in wrapped.steps] == ["as_frame", "categorical_encoder", "clf"]
    assert frame_tolerant(wrapped, columns=list(frame.columns)) is wrapped

    fitted = wrapped.fit(frame, [0, 1, 0, 1])
    on_frame = fitted.predict_proba(frame)
    on_array = fitted.predict_proba(frame.to_numpy())
    assert np.array_equal(on_frame, on_array)

    # A fitted encoder records the full input order, so the names can be recovered
    # without the caller passing them again.
    replayed = Pipeline(
        [
            ("categorical_encoder", fitted.named_steps["categorical_encoder"]),
            ("clf", LogisticRegression(max_iter=200)),
        ]
    )
    recovered = frame_tolerant(replayed)
    assert recovered.steps[0][1].columns == ["a", "spr"]


def test_frame_tolerant_refuses_columns_that_disagree_with_the_fitted_order():
    """Relabelling positionally with a different order would silently misalign columns."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    gated = Pipeline([("preprocess", FoldLocalDataPreprocessor()), ("clf", LogisticRegression())])
    gated.fit(frame, [0, 1])

    with pytest.raises(ValueError, match="disagree"):
        frame_tolerant(gated, columns=["b", "a"])
    # The same check applies to an already-wrapped pipeline, so passing a different
    # order later cannot silently relabel the adapter it already carries.
    tolerant = frame_tolerant(gated, columns=["a", "b"])
    with pytest.raises(ValueError, match="disagree"):
        frame_tolerant(tolerant, columns=["b", "a"])


def test_frame_tolerant_wraps_only_dataframe_first_pipelines():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    plain = Pipeline([("clf", LogisticRegression())])
    assert frame_tolerant(plain) is plain

    gated = Pipeline([("preprocess", FoldLocalDataPreprocessor()), ("clf", LogisticRegression())])
    wrapped = frame_tolerant(gated, columns=["a", "b"])
    assert [name for name, _ in wrapped.steps] == ["as_frame", "preprocess", "clf"]
    # Idempotent: wrapping an already tolerant pipeline changes nothing.
    assert frame_tolerant(wrapped) is wrapped
    # The wrapper must survive bundle serialization.
    assert pickle.loads(pickle.dumps(wrapped)).steps[0][0] == "as_frame"


# --------------------------------------------------------------------------- #
# Experiment search on a mixed-type partition
# --------------------------------------------------------------------------- #


def test_experiment_with_a_text_column_completes_and_serves(client):
    frame = _register_mixed(client, "mixed")
    body = {
        "preset": "classification",
        "strategy": "eoa",
        "length": 1,
        "max_generations": 1,
        "num_parents": 2,
        "scoring": "accuracy",
        "random_state": 0,
    }
    job = client.post("/api/experiments/mixed/run", json=body).json()["job_id"]
    record = _wait(client, job)
    assert record["status"] == "completed", record.get("error")
    version = record["result"]["model_version"]

    bundle = load_bundle(settings.task_bundles_dir("mixed") / (version + ".bundle"))
    steps = [name for name, _ in bundle.model.steps]
    # The frame-tolerant adapter fronts the fold-local preprocessor, which is
    # what makes the categorical column searchable at all.
    assert steps[0] == "as_frame"
    assert steps[1] == "preprocess"

    features = frame[[column for column in frame.columns if column != "y"]]
    from_frame = bundle.model.predict(features)
    from_array = bundle.model.predict(features.to_numpy())
    assert np.array_equal(from_frame, from_array)

    # Serving path: inline JSON rows carrying the same categorical values.
    response = client.post(
        "/api/inference/mixed/predict",
        json={"model_version": version, "rows": json.loads(features.head(3).to_json(orient="records"))},
    )
    assert response.status_code == 200, response.text
    assert len(response.json()["predictions"]) == 3


def test_advanced_search_space_encodes_text_columns(client):
    """An explicit config has no preset preprocessing, so AML needs cat_cols.

    This is the Advanced tab: the search space is supplied by the caller and
    AML only installs an encoder when it is told which columns are categorical.
    """
    frame = _register_mixed(client, "advanced")
    body = {
        "config": {
            "sklearn.tree.DecisionTreeClassifier": {
                "min_samples_split": {"type": "integer", "low": 2, "high": 6},
                "min_samples_leaf": {"type": "integer", "low": 1, "high": 4},
            },
            "sklearn.linear_model.LogisticRegression": {
                "C": {"type": "real", "low": 0.1, "high": 5.0},
            },
        },
        # The surrogate engine exercises the same pipeline construction as EOA
        # without EOA's per-generation Gaussian-process fits, which dominate the
        # runtime regardless of dataset size (388 s on 90 rows for one
        # generation). The contract under test is the encoding, not the search.
        "strategy": "exhaustive",
        "surrogate_estimator": "gpr",
        "surrogate_itrs": 4,
        "length": 1,
        "scoring": "accuracy",
        "random_state": 0,
    }
    job = client.post("/api/experiments/advanced/run", json=body).json()["job_id"]
    record = _wait(client, job)
    assert record["status"] == "completed", record.get("error")

    result = record["result"]
    bundle = load_bundle(settings.task_bundles_dir("advanced") / (result["model_version"] + ".bundle"))
    # The reproducibility record lives with the bundle, not in the job payload.
    record_metadata = bundle.metadata["reproducibility"]
    assert record_metadata["configuration"]["cat_cols"] == ["surname"]
    steps = [entry["class"] for entry in record_metadata["transformations"]]
    assert any(step.endswith("OneHotEncoder") for step in steps)
    features = frame[[column for column in frame.columns if column != "y"]]
    assert np.array_equal(bundle.model.predict(features), bundle.model.predict(features.to_numpy()))


def test_preprocesses_frames_detects_existing_encoding():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    plain = Pipeline([("clf", LogisticRegression())])
    scaled = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())])
    gated = Pipeline([("preprocess", FoldLocalDataPreprocessor()), ("clf", LogisticRegression())])
    tolerant = frame_tolerant(gated, columns=["a", "b"])

    assert preprocesses_frames(plain) is False
    assert preprocesses_frames(scaled) is False
    assert preprocesses_frames(gated) is True
    # The adapter sits in front, which must not hide the encoder behind it.
    assert preprocesses_frames(tolerant) is True


def test_preprocesses_frames_detects_category_encoders_first():
    """A cat_cols bundle starts with a DataFrame-first category encoder.

    ``AML``'s ``cat_cols`` path prepends ``category_encoders.one_hot.
    OneHotEncoder(cols=[...])``, which needs named columns at fit. Nested CV must
    see this as \"already preprocessing frames\"; otherwise it stacks a
    ``FoldLocalDataPreprocessor`` in front, which emits a numpy matrix and the
    inner encoder crashes with ``X does not contain the columns listed in
    cols``.
    """
    from category_encoders.one_hot import OneHotEncoder
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    encoded = Pipeline(
        [
            ("categorical_encoder", OneHotEncoder(cols=["spr_risk_level"])),
            ("clf", LogisticRegression(max_iter=400)),
        ]
    )
    assert preprocesses_frames(encoded) is True
    # A raw estimator is still not considered frame-preprocessing.
    assert preprocesses_frames(LogisticRegression()) is False


def test_nested_cv_accepts_a_bundle_that_already_encodes(client):
    """Nested CV wrapped a second encoder around preset bundles.

    ``nested_cv_evaluation`` adds its own fold-local preprocessor when the data
    is mixed-type. A preset bundle already starts with one, so the candidate
    received an encoded matrix and the inner preprocessor rejected it:

        ValueError: ArrayAsFrame expected 13 feature column(s); got shape ()
    """
    _register_mixed(client, "nestedcv")
    body = {"preset": "classification", "strategy": "exhaustive", "surrogate_estimator": "gpr",
            "surrogate_itrs": 4, "length": 1, "scoring": "accuracy", "random_state": 0}
    job = client.post("/api/experiments/nestedcv/run", json=body).json()["job_id"]
    experiment = _wait(client, job)
    assert experiment["status"] == "completed", experiment.get("error")
    version = experiment["result"]["model_version"]

    bundle = load_bundle(settings.task_bundles_dir("nestedcv") / (version + ".bundle"))
    assert [name for name, _ in bundle.model.steps][:2] == ["as_frame", "preprocess"]

    job = client.post(
        "/api/evaluation/nestedcv/nested-cv",
        json={"model_version": version, "outer_cv": 2, "inner_cv": 2, "repeats": 1},
    ).json()["job_id"]
    record = _wait(client, job, attempts=2400)
    assert record["status"] == "completed", record.get("error")
    result = record["result"]
    assert 0.0 <= result["mean_outer_score"] <= 1.0
    assert len(result["fold_metrics"]) == 2


# --------------------------------------------------------------------------- #
# frame: raw — feature-engine's categorical encoders
# --------------------------------------------------------------------------- #

_MEAN_ENCODER = "feature_engine.encoding.mean_encoding.MeanEncoder"
_LOGISTIC = "sklearn.linear_model.LogisticRegression"


def _raw_frame_body(extra=None):
    config = {
        "frame": "raw",
        _MEAN_ENCODER: {"smoothing": {"type": "real", "low": 0.0, "high": 2.0}},
        _LOGISTIC: {"C": {"type": "real", "low": 0.1, "high": 5.0}},
    }
    body = {
        "config": config,
        "strategy": "exhaustive",
        "surrogate_estimator": "gpr",
        "surrogate_itrs": 4,
        "surrogate_min_random_evals": 2,
        "length": 2,
        "scoring": "accuracy",
        "random_state": 0,
    }
    if extra:
        body.update(extra)
    return body


def test_raw_frame_search_runs_the_encoder_and_serves_the_raw_column(client):
    """The directive's full contract: search, bundle schema, serving round-trip.

    A raw-frame pipeline is only worth shipping if the resulting bundle still
    accepts the *raw* categorical column: the encoder is its first step, so a
    schema that lost the column would silently drop the model's only input.
    """
    pytest.importorskip("feature_engine")
    frame = _register_mixed(client, "rawframe")
    job = client.post("/api/experiments/rawframe/run", json=_raw_frame_body()).json()["job_id"]
    record = _wait(client, job)
    assert record["status"] == "completed", record.get("error")
    result = record["result"]
    assert result["top_pipelines"], result
    assert result["top_pipelines"][0]["pipeline"][0] == _MEAN_ENCODER
    assert result["train_score"] is not None

    bundle = load_bundle(
        settings.task_bundles_dir("rawframe") / (result["model_version"] + ".bundle")
    )
    # Serving contract: the bundle schema keeps the raw categorical column. The
    # dtype token is pandas' own spelling for a text column — ``object``/``string``
    # on pandas 2, ``str`` on pandas 3 — so assert the class, not the spelling
    # (SKSurrogate.dtypes owns the mapping).
    assert "surname" in bundle.schema
    assert bundle.schema["surname"]["dtype"] in TEXT_DTYPE_TOKENS
    record_metadata = bundle.metadata["reproducibility"]
    assert record_metadata["configuration"]["frame"] == "raw"
    assert record_metadata["configuration"]["cat_cols"] is None
    steps = [step.__class__.__name__ for _, step in bundle.model.steps]
    assert "MeanEncoder" in steps, steps

    # Both input shapes work: the frame, and the positional array through
    # ArrayAsFrame (fronted by frame_tolerant).
    features = frame[[column for column in frame.columns if column != "y"]]
    assert np.array_equal(bundle.model.predict(features), bundle.model.predict(features.to_numpy()))

    response = client.post(
        "/api/inference/rawframe/predict",
        json={
            "model_version": result["model_version"],
            "rows": json.loads(features.head(3).to_json(orient="records")),
        },
    )
    assert response.status_code == 200, response.text
    assert len(response.json()["predictions"]) == 3


def test_without_the_directive_the_same_encoder_candidate_is_invalid(client):
    """Directive off is the historical path: the automatic one-hot wins.

    This is the load-bearing contrast — not a cosmetic flag. The encoder row
    exists in both runs; only the directive makes it a legal first step.
    """
    pytest.importorskip("feature_engine")
    _register_mixed(client, "rawcontrast")
    body = _raw_frame_body()
    body["config"] = {key: value for key, value in body["config"].items() if key != "frame"}
    job = client.post("/api/experiments/rawcontrast/run", json=body).json()["job_id"]
    record = _wait(client, job)
    assert record["status"] == "completed", record.get("error")
    result = record["result"]
    assert result["top_pipelines"][0]["pipeline"] == [_LOGISTIC]

    encoder_rows = [
        row for row in result["evaluation_history"] if row["pipeline"][0] == _MEAN_ENCODER
    ]
    assert encoder_rows
    assert encoder_rows[0]["score"] is None
    # Without the directive the API one-hot encodes, so the encoder's own error
    # is feature-engine's "no categorical variables left".
    assert "No categorical variables found" in " ".join(encoder_rows[0].get("errors") or [])


def test_raw_frame_without_an_encoder_is_a_400_and_creates_no_job(client):
    _register_mixed(client, "rawbad")
    response = client.post(
        "/api/experiments/rawbad/run",
        json={"config": {"frame": "raw", _LOGISTIC: {}}, "strategy": "exhaustive"},
    )
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert "frame-native" in detail
    assert _MEAN_ENCODER in detail  # names a concrete remedy component

    jobs = [
        job
        for job in client.get("/api/jobs").json()["jobs"]
        if job["task_name"] == "rawbad"
    ]
    assert jobs == []


def test_unknown_frame_directive_value_is_rejected(client):
    _register_mixed(client, "rawtypo")
    response = client.post(
        "/api/experiments/rawtypo/run",
        json={"config": {"frame": "rw", _MEAN_ENCODER: {}, _LOGISTIC: {}}},
    )
    assert response.status_code == 400, response.text
    assert "accepts only" in response.json()["detail"]


def test_optimize_pipeline_can_reoptimize_a_raw_frame_structure(client):
    """The Top-pipelines 'optimize' action reuses the encoder-first structure."""
    pytest.importorskip("feature_engine")
    _register_mixed(client, "rawopt")
    job = (
        client.post(
            "/api/experiments/rawopt/optimize-pipeline",
            json={
                "seq": [_MEAN_ENCODER, _LOGISTIC],
                "config": {"frame": "raw"},
                "scoring": "accuracy",
            },
        )
        .json()["job_id"]
    )
    record = _wait(client, job)
    assert record["status"] == "completed", record.get("error")
    assert record["result"]["pipeline"][0] == _MEAN_ENCODER

    # A numeric-first structure under the directive is refused at submit time.
    response = client.post(
        "/api/experiments/rawopt/optimize-pipeline",
        json={"seq": [_LOGISTIC], "config": {"frame": "raw"}},
    )
    assert response.status_code == 400
    assert "frame-native" in response.json()["detail"]
