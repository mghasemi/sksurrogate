"""A text column's dtype token must survive the pandas 2 -> 3 rename.

pandas 3 spells the default string dtype ``str``; pandas 2 spelled it ``object``
(or ``string`` for the nullable :class:`pandas.StringDtype`). A bundle records the
token at fit time and validates the served frame against it, so the two versions
must agree on text columns — while a genuine change (``int64`` -> ``float64``,
or a nullable ``Int64``) must still be reported. ``SKSurrogate.dtypes`` owns that
rule; these tests pin it at the three places that compare tokens: batch serving,
dataset compatibility and drift detection.
"""

from types import SimpleNamespace

import pandas as pd
import pytest

from SKSurrogate import monitoring
from SKSurrogate.dtypes import TEXT_DTYPE_TOKENS, dtypes_agree
from SKSurrogate.inference import SchemaValidationError, _validate_input


def test_text_spellings_are_one_class():
    for left, right in [
        ("object", "str"),
        ("str", "object"),
        ("string", "str"),
        ("str", "string"),
        ("object", "string"),
        ("object", "object"),
    ]:
        assert dtypes_agree(left, right), (left, right)


def test_everything_else_stays_strict():
    for left, right in [
        ("int64", "Int64"),
        ("float64", "int64"),
        ("int32", "int64"),
        ("str", "category"),
        ("bool", "boolean"),
    ]:
        assert not dtypes_agree(left, right), (left, right)


@pytest.mark.parametrize("recorded", sorted(TEXT_DTYPE_TOKENS))
def test_a_text_column_serves_whatever_pandas_spelled_it(recorded):
    frame = pd.DataFrame({"surname": ["a", "b"], "y": [0, 1]})
    bundle = SimpleNamespace(
        schema={"surname": {"dtype": recorded}, "y": {"dtype": "int64"}},
        temporal=None,
    )
    out = _validate_input(bundle, frame)
    assert list(out.columns) == ["surname", "y"]


def test_a_real_dtype_change_is_still_rejected():
    bundle = SimpleNamespace(schema={"n": {"dtype": "int64"}}, temporal=None)
    with pytest.raises(SchemaValidationError):
        _validate_input(bundle, pd.DataFrame({"n": [1.5, 2.5]}))


def test_drift_does_not_report_the_text_rename(monkeypatch):
    frame = pd.DataFrame({"surname": ["a", "b"]})
    tokens = iter([{"surname": {"dtype": "object"}}, {"surname": {"dtype": "str"}}])
    monkeypatch.setattr(monitoring, "_schema", lambda _frame: next(tokens))

    report = monitoring.drift_report(frame, frame.copy())

    assert report["schema_changes"]["dtype_changes"] == {}
