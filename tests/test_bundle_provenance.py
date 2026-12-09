"""Bundle provenance for the optional component packs.

A search space may contain a feature-engine transformer or a scikit-lego
estimator. The fitted pipeline then needs that package to unpickle, so the
bundle has to say so: ``ModelBundle._dependencies`` records the core four
(numpy/pandas/scikit-learn/SKSurrogate) for everyone, and the component packs
only when they are installed — and ``load_bundle(strict_dependencies=True)``
compares them like the rest, refusing a bundle an image cannot actually open.

Without this, serving an extra-trained model in a lean image fails at unpickle
with a bare ``ModuleNotFoundError: feature_engine`` and no record explaining why.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from SKSurrogate import ModelBundle, load_bundle
from SKSurrogate.deps import PROVENANCE_PACKAGES, is_available


def _bundle():
    rng = np.random.RandomState(0)
    X = rng.rand(30, 3)
    y = X @ np.array([1.0, -2.0, 0.5])
    return ModelBundle(
        Ridge().fit(X, y), task_name="provenance", schema={"columns": ["a", "b", "c"]}
    )


def test_bundle_records_component_pack_versions():
    installed = {dist for module, dist in PROVENANCE_PACKAGES if is_available(module)}
    if not installed:
        pytest.skip("no component pack installed in this environment")
    dependencies = _bundle().dependencies
    for distribution in installed:
        assert distribution in dependencies, f"{distribution} missing from bundle provenance"
        assert dependencies[distribution], "a recorded version must be non-empty"
    # Absent packs are not invented.
    for module, distribution in PROVENANCE_PACKAGES:
        if not is_available(module):
            assert distribution not in dependencies


def test_strict_load_refuses_a_bundle_whose_pack_is_missing(tmp_path, monkeypatch):
    """The failure mode the provenance exists to make legible."""
    import SKSurrogate.modelbundle as modelbundle

    installed = next(
        (dist for module, dist in PROVENANCE_PACKAGES if is_available(module)), None
    )
    if installed is None:
        pytest.skip("no component pack installed in this environment")

    path = tmp_path / "v1.bundle"
    _bundle().save(path)

    real = modelbundle._dependencies
    monkeypatch.setattr(
        modelbundle,
        "_dependencies",
        lambda: {name: version for name, version in real().items() if name != installed},
    )
    with pytest.raises(ValueError) as excinfo:
        load_bundle(path, strict_dependencies=True)
    assert installed in str(excinfo.value) and "incompatible" in str(excinfo.value)

    # Non-strict loading still works: an operator can inspect the bundle, and the
    # unpickle failure (if any) happens where they can see it.
    loaded = load_bundle(path, strict_dependencies=False)
    assert loaded.model is not None
