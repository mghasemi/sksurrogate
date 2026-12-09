"""The curated component catalog must name parameters its classes actually accept.

``api/experiment_catalog.py`` is hand-written, and a wrong key in it is not a
cosmetic issue: ``SurrogateRandomCV._validate_search_space`` raises
``Unknown search parameter 'x' for Pipeline`` and the *whole* search aborts, for
every user who picks that component. A wrong enum member or a swapped tuple
parameter is quieter — those candidates are recorded ``invalid`` and the search
burns budget on a component that can never win.

``scripts/audit_component_catalog.py`` is the guard; this module runs it as a
test and pins that the guard has teeth. Rows whose optional pack is not
installed are skipped here (CI installs ``requirements-extras.txt``, so there
they are all audited).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = REPO_ROOT / "scripts" / "audit_component_catalog.py"


def _load_audit():
    """Import the audit script by path (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location("_component_catalog_audit", AUDIT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_catalog_row_passes_the_audit():
    audit = _load_audit()
    records = audit.audit_catalog()
    failures = [record for record in records if record["status"] == "fail"]
    assert not failures, "\n".join(f"{record['fqn']}: {record['detail']}" for record in failures)

    # The audit must not degenerate into "everything skipped". Stated as an
    # invariant rather than a row count, so it holds in a lean install (core only
    # => the sklearn and SKSurrogate rows) and in a full one: every row whose
    # pack *is* importable has to have been exercised.
    from SKSurrogate.deps import is_available

    skipped_but_installed = [
        record["fqn"]
        for record in records
        if record["status"] == "skip"
        and is_available(str(record["fqn"]).rpartition(".")[0])
    ]
    assert not skipped_but_installed, (
        "these rows were skipped although their pack imports: " f"{skipped_but_installed}"
    )
    assert any(record["status"] == "pass" for record in records)


def test_audit_rejects_an_unknown_parameter():
    """The exact failure the guard exists for: a parameter the class does not have."""
    audit = _load_audit()
    problems = audit.audit_row(
        {
            "fqn": "sklearn.preprocessing.StandardScaler",
            "name": "Bogus",
            "role": "transformer",
            "description": "deliberately broken",
            "params": {"with_mean_typo": {"type": "real", "low": 0.0, "high": 1.0}},
        }
    )
    assert any("not a constructor parameter" in problem for problem in problems), problems


def test_audit_rejects_a_boolean_search_axis():
    """Booleans stay in Raw mode: a real spec sampled into a bool param is a bug."""
    audit = _load_audit()
    problems = audit.audit_row(
        {
            "fqn": "sklearn.preprocessing.StandardScaler",
            "name": "Bogus",
            "role": "transformer",
            "description": "deliberately broken",
            "params": {"with_mean": {"type": "real", "low": 0.0, "high": 1.0}},
        }
    )
    assert any("boolean parameter" in problem for problem in problems), problems


def test_audit_rejects_a_constructor_that_needs_an_estimator():
    """A meta-estimator cannot be a letter: AML instantiates ``cls()``."""
    audit = _load_audit()
    problems = audit.audit_row(
        {
            "fqn": "sklego.meta.thresholder.Thresholder",
            "name": "Thresholder",
            "role": "estimator",
            "task": "classification",
            "description": "deliberately unsupported",
            "params": {},
        }
    )
    if not problems:
        pytest.skip("scikit-lego is not installed in this environment")
    assert any("constructor requires" in problem for problem in problems), problems


def test_audit_rejects_an_invalid_enum_member():
    """A wrong enum spelling fits nothing — the failure this audit caught first."""
    audit = _load_audit()
    from SKSurrogate.deps import is_available

    if not is_available("feature_engine"):
        pytest.skip("feature-engine is not installed in this environment")
    problems = audit.audit_row(
        {
            "fqn": "feature_engine.outliers.winsorizer.Winsorizer",
            "name": "Winsorizer",
            "role": "transformer",
            "description": "deliberately broken",
            "params": {
                "capping_method": {"type": "categorical", "items": ["quantiles", "not-a-method"]}
            },
        }
    )
    assert any("fit failed" in problem and "not-a-method" in problem for problem in problems), problems


def test_catalog_rows_all_name_a_known_library():
    from api.experiment_catalog import EXPERIMENT_COMPONENTS, library_for

    unmapped = [row["fqn"] for row in EXPERIMENT_COMPONENTS if library_for(str(row["fqn"])) is None]
    assert not unmapped, f"no library mapping for {unmapped}"


def test_frame_native_annotation_follows_the_shared_roster():
    """One roster drives the API, the editor annotation and the tests.

    The catalog carries the ten feature-engine encoder/imputer rows; every one of
    them must be annotated ``frame_native`` so the frontend never parses class
    names, and no estimator row may claim to be a frame-native first step.
    """
    from SKSurrogate.frame_native import FRAME_NATIVE_COMPONENTS, is_frame_native

    from api.experiment_catalog import EXPERIMENT_COMPONENTS

    rows = {str(row["fqn"]): row for row in EXPERIMENT_COMPONENTS}
    encoder_rows = {
        fqn for fqn in rows if fqn.startswith("feature_engine.") and is_frame_native(fqn)
    }
    assert len(encoder_rows) == 10, encoder_rows
    assert encoder_rows <= FRAME_NATIVE_COMPONENTS

    from api.experiment_catalog import annotate_availability

    annotated = {row["fqn"]: row for row in annotate_availability()}
    for fqn in encoder_rows:
        assert annotated[fqn]["frame_native"] is True, fqn
    assert annotated["sklearn.linear_model.LogisticRegression"]["frame_native"] is False
    assert annotated["sklearn.ensemble.RandomForestClassifier"]["frame_native"] is False
