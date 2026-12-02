"""Tests for the Phase 1 UI-gap endpoints (dev-notes/ui-gap-implementation-plan.md).

Covers the four new API surfaces with one happy path and one error path each:

- ``POST /api/evaluation/{task}/nested-cv``      (background job)
- ``GET  /api/evaluation/{task}/{version}/curves``
- ``GET  /api/datasets/{task}/target-stats``
- ``GET  /api/sensitivity/{task}/top-features``

The router functions are called directly (they are plain functions) against a
temporary storage root, with the small Galaxy3 dataset under ``data/`` registered
as ``train`` / ``validation`` partitions — matching the plan's testing notes.
Matplotlib is never imported: the endpoints compute arrays, not figures.
"""

import tempfile
import time
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.linear_model import LinearRegression, LogisticRegression, QuantileRegressor
from sklearn.metrics import make_scorer, mean_pinball_loss
from sklearn.model_selection import learning_curve

from SKSurrogate import ModelBundle, load_bundle, save_bundle

from api.config import settings
from api.deps import open_tracker
from api.jobs import job_manager
from api.routers import datasets as datasets_router
from api.routers import bundles as bundles_router
from api.routers import evaluation as evaluation_router
from api.routers import projects as projects_router
from api.routers import sensitivity as sensitivity_router

#: Small binary-classification dataset shipped with the repo (1600 rows, 21 columns).
GALAXY3_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "Galaxy3-[GAMETES_Epistasis_2-Way_20atts_0.4H_EDM-1_1.tsv.gz].tabular"
)

TASK = "phase1-endpoints"
CLASSIFIER_VERSION = "classifier-v1"
REGRESSOR_VERSION = "regressor-v1"
TARGET = "target"

#: How long to wait for a background job before failing the test.
JOB_TIMEOUT_SECONDS = 120.0


def _wait_for_job(job_id, timeout=JOB_TIMEOUT_SECONDS):
    """Poll the persisted job record until it reaches a terminal state."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        record = job_manager.get(job_id)
        if record is not None and record["status"] in {"completed", "failed"}:
            return record
        time.sleep(0.25)
    raise AssertionError("job %s did not finish within %.0fs" % (job_id, timeout))


class TestPhase1Endpoints(unittest.TestCase):
    """Happy paths and error paths for the Phase 1 evaluation/dataset/sensitivity endpoints."""

    @classmethod
    def setUpClass(cls):
        cls._original_root = settings.root
        cls._frame = pd.read_csv(GALAXY3_PATH, sep="\t")

    @classmethod
    def tearDownClass(cls):
        settings.root = cls._original_root

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        settings.root = Path(self._tmp.name)
        settings.ensure()

        # Register two partitions so the split_train-based curves have data and the
        # validation partition lets nested CV report a final_validation_score.
        train = self._frame.iloc[:1200].reset_index(drop=True)
        validation = self._frame.iloc[1200:].reset_index(drop=True)
        with open_tracker(TASK) as tracker:
            tracker.RegisterData(train, TARGET, partition="train")
            tracker.RegisterData(validation, TARGET, partition="validation")
            self._train_fingerprint = tracker.dataset_splits()["train"]["fingerprint"]
            self._validation_fingerprint = tracker.dataset_splits()["validation"]["fingerprint"]

        self._save_bundle(
            LogisticRegression(max_iter=300).fit(
                train.drop(columns=[TARGET]).values, train[TARGET].values
            ),
            CLASSIFIER_VERSION,
        )
        self._save_bundle(
            LinearRegression().fit(
                train.drop(columns=[TARGET]).values, train[TARGET].values
            ),
            REGRESSOR_VERSION,
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _save_bundle(self, model, version):
        bundle = ModelBundle(
            model,
            task_name=TASK,
            model_version=version,
            schema={},
            dependencies={},
        )
        save_bundle(bundle, settings.task_bundles_dir(TASK) / (version + ".bundle"))

    def _write_weights(self, frame):
        with open_tracker(TASK) as tracker:
            frame.to_sql("weights", tracker.conn, if_exists="replace", index=False)

    # ---------------------------------------------------------------- 1.3 datasets

    def test_target_stats_summarizes_registered_target(self):
        expected = self._frame.iloc[:1200][TARGET].describe()

        stats = datasets_router.target_stats(TASK)

        self.assertEqual(stats["task_name"], TASK)
        self.assertEqual(stats["target"], TARGET)
        # ``train`` is preferred over the other registered partitions.
        self.assertEqual(stats["partition"], "train")
        self.assertEqual(stats["count"], 1200)
        for key in ("mean", "std", "min", "25%", "50%", "75%", "max"):
            self.assertAlmostEqual(stats[key], float(expected[key]), places=6, msg=key)

    def test_target_stats_falls_back_when_train_is_missing(self):
        # Leave only a ``test`` partition: ``train`` and ``validation`` are absent, so
        # the endpoint must fall back to the one partition that exists.
        with open_tracker(TASK) as tracker:
            tracker.RegisterData(self._frame, TARGET, partition="test")
        with open_tracker(TASK) as tracker:
            tracker.conn.execute("DROP TABLE data_train")
            tracker.conn.execute("DROP TABLE data_validation")
            tracker.conn.commit()

        stats = datasets_router.target_stats(TASK)

        self.assertEqual(stats["partition"], "test")
        self.assertEqual(stats["count"], len(self._frame))

    def test_target_stats_raises_for_unregistered_task(self):
        with self.assertRaises(HTTPException) as ctx:
            datasets_router.target_stats("never-registered")

        self.assertEqual(ctx.exception.status_code, 404)

    # ------------------------------------------------------------ 1.4 sensitivity

    def test_top_features_reports_unavailable_without_stored_weightings(self):
        payload = sensitivity_router.get_top_features(TASK, num=5)

        self.assertFalse(payload["available"])
        self.assertEqual(payload["features"], [])
        self.assertIn("sensitivity", payload["hint"].lower())

    def test_top_features_ranks_consensus_across_weightings(self):
        features = [column for column in self._frame.columns if column != TARGET]
        # Both weighting columns lead with features[0], so it is the only feature in
        # both top-2s and must rank first; the runners-up differ per weighting.
        self._write_weights(
            pd.DataFrame(
                {
                    "feature": features,
                    "pearson": [10.0, 9.0] + [0.0] * (len(features) - 2),
                    "variance": [10.0, 0.0, 9.0] + [0.0] * (len(features) - 3),
                }
            )
        )

        payload = sensitivity_router.get_top_features(TASK, num=2)

        self.assertTrue(payload["available"])
        self.assertEqual(payload["weightings"], 2)
        self.assertEqual(payload["num"], 2)
        self.assertEqual(payload["features"][0], [features[0], 2])

        counts = dict(payload["features"])
        # The pearson runner-up and the variance runner-up each appear once.
        self.assertEqual(counts[features[1]], 1)
        self.assertEqual(counts[features[2]], 1)
        # ``pearson`` uniquely also counts the bottom of its ranking (mltrack's
        # documented both-ends behaviour), so a tail feature is picked up too.
        self.assertIn(features[-1], counts)
        # The consensus list is sorted by descending appearance count.
        self.assertEqual([count for _, count in payload["features"]], sorted(
            [count for _, count in payload["features"]], reverse=True
        ))

    def test_top_features_raises_for_unregistered_task(self):
        with self.assertRaises(HTTPException) as ctx:
            sensitivity_router.get_top_features("never-registered", num=5)

        self.assertEqual(ctx.exception.status_code, 404)

    # ------------------------------------------------------------ 1.2 curves

    def test_bundle_curves_returns_roc_calibration_gain_and_lift(self):
        payload = evaluation_router.bundle_curves(TASK, CLASSIFIER_VERSION, bins=5)

        self.assertEqual(payload["model_version"], CLASSIFIER_VERSION)
        self.assertEqual(payload["bins"], 5)
        self.assertEqual(len(payload["classes"]), 2)
        self.assertGreater(payload["n_test_samples"], 0)
        self.assertEqual(payload["errors"], [])
        self.assertEqual(payload["evaluation_protocol"]["pool_partition"], "train")
        self.assertEqual(payload["evaluation_protocol"]["pool_fingerprint"], self._train_fingerprint)
        # The registered ``validation`` partition is one class only, so it cannot
        # carry an ROC curve: the endpoint refits a clone on 75% of ``train``
        # instead of scoring the bundle on rows it was fitted on.
        self.assertTrue(payload["evaluation_protocol"]["model_refit"])
        self.assertEqual(payload["evaluation_protocol"]["holdout_partition"], None)
        self.assertEqual(payload["evaluation_protocol"]["unusable_partitions"], ["validation"])
        self.assertIn("single class", payload["evaluation_protocol"]["note"])
        self.assertIsNotNone(payload["evaluation_protocol"]["holdout_auc"])

        roc = payload["roc"]
        self.assertGreaterEqual(roc["auc"], 0.0)
        self.assertLessEqual(roc["auc"], 1.0)
        self.assertEqual(len(roc["fpr"]), len(roc["tpr"]))
        self.assertEqual(roc["fpr"][0], 0.0)
        self.assertEqual(roc["fpr"][-1], 1.0)
        self.assertEqual(roc["tpr"][-1], 1.0)

        calibration = payload["calibration"]
        self.assertEqual(len(calibration["mean_predicted_value"]), len(calibration["fraction_of_positives"]))
        # Histogram is fixed at ``bins`` buckets over (0, 1) and counts every test row.
        self.assertEqual(len(calibration["histogram_counts"]), 5)
        self.assertEqual(sum(calibration["histogram_counts"]), payload["n_test_samples"])

        gain = payload["cumulative_gain"]
        self.assertEqual(gain["percentages"][0], 0.0)
        self.assertAlmostEqual(gain["percentages"][-1], 1.0)
        self.assertAlmostEqual(gain["gains_class0"][-1], 1.0)
        self.assertAlmostEqual(gain["gains_class1"][-1], 1.0)
        self.assertEqual(len(gain["percentages"]), len(gain["gains_class0"]))
        self.assertEqual(len(gain["percentages"]), len(gain["gains_class1"]))

        # Lift drops the leading (0, 0) point then divides gain by percentage.
        lift = payload["lift"]
        self.assertEqual(len(lift["percentages"]), len(gain["percentages"]) - 1)
        self.assertEqual(len(lift["percentages"]), len(lift["lifts_class0"]))
        self.assertEqual(len(lift["percentages"]), len(lift["lifts_class1"]))
        self.assertAlmostEqual(lift["percentages"][-1], 1.0)

    def test_bundle_curves_rejects_regression_bundle(self):
        with self.assertRaises(HTTPException) as ctx:
            evaluation_router.bundle_curves(TASK, REGRESSOR_VERSION)

        self.assertEqual(ctx.exception.status_code, 422)
        self.assertIn("classification", ctx.exception.detail)

    def test_bundle_curves_returns_404_for_unknown_bundle(self):
        with self.assertRaises(HTTPException) as ctx:
            evaluation_router.bundle_curves(TASK, "does-not-exist")

        self.assertEqual(ctx.exception.status_code, 404)

    def test_learning_curve_supports_explicit_pinball_alpha(self):
        frame = self._frame.iloc[:1200].reset_index(drop=True)
        settings.task_dataset_dir(TASK).mkdir(parents=True, exist_ok=True)
        frame.to_csv(
            settings.task_dataset_dir(TASK) / "train.csv",
            index=False,
        )
        metrics = evaluation_router.evaluation_metrics(TASK, REGRESSOR_VERSION)
        pinball_metric = next(
            metric
            for metric in metrics["metrics"]
            if metric["value"] == "neg_mean_pinball_loss"
        )
        self.assertTrue(pinball_metric["requires_alpha"])

        with self.assertRaises(HTTPException) as missing_alpha:
            evaluation_router.evaluation_learning_curves(
                TASK,
                scoring="neg_mean_pinball_loss",
                model_versions=REGRESSOR_VERSION,
            )
        self.assertEqual(missing_alpha.exception.status_code, 400)
        self.assertIn("pinball_alpha is required", missing_alpha.exception.detail)

        alpha = 0.8
        response = evaluation_router.evaluation_learning_curves(
            TASK,
            scoring="neg_mean_pinball_loss",
            pinball_alpha=alpha,
            model_versions=REGRESSOR_VERSION,
            n_points=2,
        )
        self.assertEqual(response["pinball_alpha"], alpha)
        self.assertEqual(response["scoring_label"], "Pinball loss (q=0.8)")
        self.assertEqual(len(response["series"]), 1, response["errors"])

        model = load_bundle(
            settings.task_bundles_dir(TASK) / (REGRESSOR_VERSION + ".bundle"),
            strict_dependencies=False,
        ).model
        sizes, _, validation_scores = learning_curve(
            model,
            frame.drop(columns=[TARGET]).to_numpy(),
            frame[TARGET].to_numpy(),
            cv=3,
            scoring=make_scorer(
                mean_pinball_loss,
                alpha=alpha,
                greater_is_better=False,
            ),
            train_sizes=np.linspace(0.1, 1.0, 2),
            n_jobs=1,
        )[:3]
        curve = response["series"][0]
        self.assertEqual(curve["train_sizes"], sizes.tolist())
        np.testing.assert_allclose(
            curve["validation_scores_mean"],
            -np.mean(validation_scores, axis=1),
        )

    def test_learning_curve_fits_cat_cols_bundle_from_data_frame(self):
        # Bundles from the explicit cat_cols path start with a named-column encoder
        # (see AML.optimize_pipeline), which cannot be fitted positionally: every
        # learning-curve fold must receive a DataFrame. Passing X as an ndarray
        # used to fail all folds with "X does not contain the columns listed in cols".
        from category_encoders.one_hot import OneHotEncoder
        from sklearn.pipeline import Pipeline

        frame = pd.DataFrame(
            {
                "risk": np.tile(["low", "medium", "high"], 50),
                "score_a": np.linspace(0.0, 1.0, 150) + np.arange(150) * 1e-3,
                TARGET: (np.arange(150) % 2 == 0).astype(int),
            }
        )
        settings.task_dataset_dir(TASK).mkdir(parents=True, exist_ok=True)
        frame.to_csv(settings.task_dataset_dir(TASK) / "mixed.csv", index=False)

        features = ["risk", "score_a"]
        model = Pipeline(
            [
                (
                    "categorical_encoder",
                    OneHotEncoder(cols=["risk"], return_df=False, handle_unknown="value"),
                ),
                ("clf", LogisticRegression(max_iter=300)),
            ]
        ).fit(frame[features], frame[TARGET].values)
        version = "catcols-v1"
        bundle = ModelBundle(
            model,
            task_name=TASK,
            model_version=version,
            schema={column: {"dtype": str(frame[column].dtype)} for column in features},
            dependencies={},
        )
        save_bundle(bundle, settings.task_bundles_dir(TASK) / (version + ".bundle"))

        response = evaluation_router.evaluation_learning_curves(
            TASK,
            scoring="accuracy",
            model_versions=version,
            train_partition="mixed",
            n_points=2,
        )

        self.assertEqual(response["errors"], [], msg=response["errors"])
        curve = response["series"][0]
        self.assertEqual(curve["model_version"], version)
        self.assertEqual(len(curve["train_sizes"]), 2)
        for key in ("train_scores_mean", "validation_scores_mean"):
            self.assertTrue(all(value is not None for value in curve[key]), msg=key)

    def test_learning_curve_slices_features_to_bundle_schema(self):
        # The curve fits on the bundle's own feature schema, not on whatever columns
        # the partition currently carries: a text column added after training must be
        # excluded by a numeric-only schema, and a schema column that no longer exists
        # is reported per-bundle instead of failing every fold.
        frame = pd.DataFrame(
            {
                "risk": np.tile(["low", "high"], 50),
                "score_a": np.linspace(0.0, 1.0, 100) + np.arange(100) * 1e-3,
                TARGET: (np.arange(100) % 2 == 0).astype(int),
            }
        )
        settings.task_dataset_dir(TASK).mkdir(parents=True, exist_ok=True)
        frame.to_csv(settings.task_dataset_dir(TASK) / "mixed.csv", index=False)

        def _save(model, version, schema):
            bundle = ModelBundle(
                model,
                task_name=TASK,
                model_version=version,
                schema=schema,
                dependencies={},
            )
            save_bundle(bundle, settings.task_bundles_dir(TASK) / (version + ".bundle"))

        _save(
            LogisticRegression(max_iter=300).fit(frame[["score_a"]], frame[TARGET].values),
            "schema-v1",
            {"score_a": {"dtype": str(frame["score_a"].dtype)}},
        )
        # A schema naming a column the partition no longer has.
        _save(
            LogisticRegression(max_iter=300).fit(frame[["score_a"]], frame[TARGET].values),
            "schema-missing-v1",
            {
                "score_a": {"dtype": str(frame["score_a"].dtype)},
                "ghost": {"dtype": "float64"},
            },
        )

        response = evaluation_router.evaluation_learning_curves(
            TASK,
            scoring="accuracy",
            model_versions="schema-v1,schema-missing-v1",
            train_partition="mixed",
            n_points=2,
        )

        by_version = {curve["model_version"]: curve for curve in response["series"]}
        # The numeric-only schema excludes the text column, so this bundle fits.
        self.assertIn("schema-v1", by_version)
        self.assertEqual(len(by_version["schema-v1"]["train_sizes"]), 2)

        errors = {entry["model_version"]: entry for entry in response["errors"]}
        self.assertNotIn("schema-v1", errors)
        self.assertIn("schema-missing-v1", errors)
        self.assertIn("ghost", errors["schema-missing-v1"]["detail"])

    # ------------------------------------------------------------ 1.1 nested CV

    def test_nested_cv_runs_as_background_job(self):
        submitted = evaluation_router.run_nested_cv(
            TASK,
            evaluation_router.NestedCVRequest(
                model_version=CLASSIFIER_VERSION,
                inner_cv=2,
                outer_cv=2,
                repeats=1,
                confidence_level=0.95,
            ),
        )

        self.assertEqual(submitted["status"], "queued")
        record = _wait_for_job(submitted["job_id"])
        self.assertEqual(record["status"], "completed", record["error"])
        self.assertEqual(record["kind"], "nested-cv")
        self.assertEqual(
            record["request"],
            {
                "model_version": CLASSIFIER_VERSION,
                "alias": None,
                "inner_cv": 2,
                "outer_cv": 2,
                # The recorded request holds the *resolved* partitions: the model
                # defaults are unset and the route resolves them against the task's
                # registered data (api.partitions). This task registers both.
                "train_partition": "train",
                "validation_partition": "validation",
                "scoring": None,
                "pinball_alpha": None,
                "repeats": 1,
                "confidence_level": 0.95,
            },
        )

        result = record["result"]
        self.assertEqual(result["task_name"], TASK)
        self.assertEqual(result["model_version"], CLASSIFIER_VERSION)
        self.assertEqual(result["repeat_count"], 1)
        self.assertEqual(len(result["outer_scores"]), 2)
        self.assertEqual(len(result["fold_metrics"]), 2)
        self.assertEqual(len(result["repeated_outer_scores"]), 1)
        self.assertIsNotNone(result["mean_outer_score"])
        self.assertEqual(
            result["evaluation_protocol"]["train_fingerprint"],
            self._train_fingerprint,
        )
        self.assertEqual(
            result["evaluation_protocol"]["validation_fingerprint"],
            self._validation_fingerprint,
        )

        linked_job = projects_router.ProjectArtifactReference(
            kind="job",
            task_name=TASK,
            artifact_id=submitted["job_id"],
            label="Nested-CV analysis",
        )
        project = projects_router.create_project(
            projects_router.CreateProjectRequest(
                name="Nested-CV provenance",
                artifacts=[
                    projects_router.ProjectArtifactReference(
                        kind="dataset_partition",
                        task_name=TASK,
                        artifact_id="train",
                    ),
                    linked_job,
                    projects_router.ProjectArtifactReference(
                        kind="model_bundle",
                        task_name=TASK,
                        artifact_id=CLASSIFIER_VERSION,
                    ),
                ],
            )
        )
        saved_project = projects_router.add_project_record(
            project["project_id"],
            projects_router.AddProjectRecordRequest(
                kind="analysis",
                title="Nested-CV evaluation",
                text="The linked job records the request, partition identity, and results.",
                evidence=[
                    projects_router.ProjectEvidenceReference(
                        relation="supports",
                        artifact=linked_job,
                    )
                ],
            ),
        )
        project_job_ref = saved_project["records"][0]["evidence"][0]["artifact"]
        self.assertEqual(project_job_ref["artifact_id"], submitted["job_id"])
        linked_job_record = job_manager.get(project_job_ref["artifact_id"])
        self.assertEqual(linked_job_record["request"], record["request"])
        self.assertEqual(linked_job_record["result"], result)
        project_summary = projects_router.project_summary(project["project_id"])
        linked_job_snapshot = next(
            artifact["snapshot"]
            for artifact in project_summary["artifacts"]
            if artifact["artifact_id"] == submitted["job_id"]
        )
        self.assertEqual(
            linked_job_snapshot["details"]["result_fingerprint"],
            projects_router._stable_fingerprint(result),
        )
        linked_dataset_snapshot = next(
            artifact["snapshot"]
            for artifact in project_summary["artifacts"]
            if artifact["artifact_id"] == "train"
        )
        self.assertEqual(
            linked_dataset_snapshot["details"]["fingerprint"],
            result["evaluation_protocol"]["train_fingerprint"],
        )

        interval = result["confidence_interval"]
        self.assertEqual(interval["confidence_level"], 0.95)
        self.assertLessEqual(interval["lower"], result["mean_outer_score"])
        self.assertGreaterEqual(interval["upper"], result["mean_outer_score"])

        # A validation partition was registered, so the pooled score must be present.
        self.assertIsNotNone(result["final_validation_score"])

        for fold in result["fold_metrics"]:
            self.assertEqual(len(fold["outer_predictions"]), len(fold["outer_truth"]))

        bundle = load_bundle(
            settings.task_bundles_dir(TASK)
            / (CLASSIFIER_VERSION + ".bundle"),
            strict_dependencies=False,
        )
        evaluation = bundle.metadata["evaluations"][-1]
        self.assertEqual(evaluation["type"], "nested_cv")
        self.assertEqual(evaluation["protocol"]["repeats"], 1)
        self.assertEqual(
            evaluation["data"]["train_fingerprint"], self._train_fingerprint
        )
        self.assertFalse(evaluation["uncertainty"]["informative"])
        run_config = bundles_router.run_configuration(TASK, CLASSIFIER_VERSION)
        self.assertEqual(len(run_config["evaluations"]), 1)
        self.assertIn(
            "confidence_interval",
            run_config["evaluations"][0]["uncertainty"],
        )
        report = bundles_router.export_run_report(TASK, CLASSIFIER_VERSION)
        self.assertIn("confidence interval", report.body.decode("utf-8"))

    def test_nested_cv_accepts_time_series_splitter_specs(self):
        time_series_cv = {
            "type": "TimeSeriesSplit",
            "n_splits": 2,
            "test_size": 100,
            "gap": 10,
        }
        submitted = evaluation_router.run_nested_cv(
            TASK,
            evaluation_router.NestedCVRequest(
                model_version=CLASSIFIER_VERSION,
                inner_cv=time_series_cv,
                outer_cv=time_series_cv,
            ),
        )

        record = _wait_for_job(submitted["job_id"])
        self.assertEqual(record["status"], "completed", record["error"])
        result = record["result"]
        self.assertEqual(len(result["fold_metrics"]), 2)
        self.assertEqual(len(result["outer_scores"]), 2)
        self.assertTrue(all(fold["inner_scores"] for fold in result["fold_metrics"]))

    def test_nested_cv_rejects_invalid_splitter_specs_before_queueing(self):
        with self.assertRaises(HTTPException) as ctx:
            evaluation_router.run_nested_cv(
                TASK,
                evaluation_router.NestedCVRequest(
                    model_version=CLASSIFIER_VERSION,
                    outer_cv={"type": "NotASplitter"},
                ),
            )

        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Invalid CV splitter", ctx.exception.detail)

    def test_nested_cv_supports_explicit_quantile_pinball_scoring(self):
        quantile = 0.8
        train = self._frame.iloc[:1200].reset_index(drop=True)
        validation = self._frame.iloc[1200:].reset_index(drop=True)
        features = train.drop(columns=[TARGET]).to_numpy()
        model = QuantileRegressor(quantile=quantile, alpha=0.0).fit(
            features, train[TARGET].to_numpy()
        )
        version = "quantile-v1"
        self._save_bundle(model, version)

        submitted = evaluation_router.run_nested_cv(
            TASK,
            evaluation_router.NestedCVRequest(
                model_version=version,
                inner_cv=2,
                outer_cv=2,
                scoring="neg_mean_pinball_loss",
                pinball_alpha=quantile,
            ),
        )
        record = _wait_for_job(submitted["job_id"])
        self.assertEqual(record["status"], "completed", record["error"])
        result = record["result"]
        self.assertEqual(result["scoring"], "neg_mean_pinball_loss")
        self.assertEqual(result["pinball_alpha"], quantile)

        for fold in result["fold_metrics"]:
            expected_score = -mean_pinball_loss(
                fold["outer_truth"],
                fold["outer_predictions"],
                alpha=quantile,
            )
            self.assertAlmostEqual(fold["outer_score"], expected_score)

        final_model = QuantileRegressor(quantile=quantile, alpha=0.0).fit(
            features,
            train[TARGET].to_numpy(),
        )
        expected_validation_score = -mean_pinball_loss(
            validation[TARGET].to_numpy(),
            final_model.predict(validation.drop(columns=[TARGET]).to_numpy()),
            alpha=quantile,
        )
        self.assertAlmostEqual(
            result["final_validation_score"],
            expected_validation_score,
        )
        bundle = load_bundle(
            settings.task_bundles_dir(TASK) / (version + ".bundle"),
            strict_dependencies=False,
        )
        protocol = bundle.metadata["evaluations"][-1]["protocol"]
        self.assertEqual(protocol["scoring"], "neg_mean_pinball_loss")
        self.assertEqual(protocol["pinball_alpha"], quantile)

    def test_nested_cv_requires_pinball_alpha_only_for_pinball_scoring(self):
        with self.assertRaises(HTTPException) as missing_alpha:
            evaluation_router.run_nested_cv(
                TASK,
                evaluation_router.NestedCVRequest(
                    model_version=CLASSIFIER_VERSION,
                    scoring="neg_mean_pinball_loss",
                ),
            )
        self.assertEqual(missing_alpha.exception.status_code, 400)
        self.assertIn("pinball_alpha is required", missing_alpha.exception.detail)

        with self.assertRaises(HTTPException) as unrelated_alpha:
            evaluation_router.run_nested_cv(
                TASK,
                evaluation_router.NestedCVRequest(
                    model_version=CLASSIFIER_VERSION,
                    scoring="accuracy",
                    pinball_alpha=0.8,
                ),
            )
        self.assertEqual(unrelated_alpha.exception.status_code, 400)
        self.assertIn("only valid", unrelated_alpha.exception.detail)

    def test_nested_cv_persists_evaluation_to_the_selected_registry_version(self):
        from SKSurrogate import ModelRegistry

        model = load_bundle(
            settings.task_bundles_dir(TASK)
            / (CLASSIFIER_VERSION + ".bundle"),
            strict_dependencies=False,
        )
        ModelRegistry(settings.registry_dir).register(model)

        submitted = evaluation_router.run_nested_cv(
            TASK,
            evaluation_router.NestedCVRequest(
                alias="latest",
                inner_cv=2,
                outer_cv=2,
                repeats=2,
            ),
        )
        record = _wait_for_job(submitted["job_id"])
        self.assertEqual(record["status"], "completed", record["error"])

        registered = load_bundle(
            settings.registry_dir / TASK / (CLASSIFIER_VERSION + ".bundle"),
            strict_dependencies=False,
        )
        evaluation = registered.metadata["evaluations"][-1]
        self.assertEqual(evaluation["protocol"]["repeats"], 2)
        self.assertTrue(evaluation["uncertainty"]["informative"])
        self.assertEqual(len(evaluation["uncertainty"]["repeated_outer_scores"]), 2)

    def test_nested_cv_requires_exactly_one_bundle_selector(self):
        with self.assertRaises(HTTPException) as ctx:
            evaluation_router.run_nested_cv(TASK, evaluation_router.NestedCVRequest())

        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("model_version", ctx.exception.detail)

        with self.assertRaises(HTTPException) as ctx_both:
            evaluation_router.run_nested_cv(
                TASK,
                evaluation_router.NestedCVRequest(
                    model_version=CLASSIFIER_VERSION, alias="production"
                ),
            )

        self.assertEqual(ctx_both.exception.status_code, 400)

    def test_nested_cv_returns_404_for_unknown_bundle(self):
        with self.assertRaises(HTTPException) as ctx:
            evaluation_router.run_nested_cv(
                TASK, evaluation_router.NestedCVRequest(model_version="nope")
            )

        self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
