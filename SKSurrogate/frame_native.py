"""Frame-native transformers: components that consume the *raw* feature frame.

An explicit search space in the control plane is normally run with
``AML(cat_cols=...)``: the engine prepends an automatic one-hot encoder and
hands the selected pipeline a numeric matrix. That is what makes a mixed-type
partition searchable without user configuration, and it is also why a
feature-engine categorical encoder can never run — by the time the user's
pipeline starts, no categorical column is left.

The ``"frame": "raw"`` search-space directive suppresses that automatic step and
requires the *first* pipeline step to be one of the components listed here
instead. The roster lives in the core package (not in ``api/``) so the engine,
:mod:`SKSurrogate.DataProcess` (frame-tolerant bundles and nested CV),
``api.experiment_catalog`` and the tests all read one list.

The roster is deliberately curated, not heuristic ("does it accept object
dtype" cannot be decided statically): a first step outside it fails every fold
with a dtype error that reads like a bug. See
``dev-notes/component-libraries-next-plan.md`` §3.
"""

from __future__ import annotations

#: feature-engine's eight public encoders (``feature_engine.encoding`` in
#: 1.9.4), the categorical imputer and the category matcher — the ten rows the
#: component catalog exposes as frame-native. The two object-preserving rows
#: (``CategoricalImputer``, ``MatchCategories``) are legal first steps only in
#: front of a numeric encoder; the search records the invalid orders itself.
FRAME_NATIVE_COMPONENTS: frozenset[str] = frozenset(
    {
        "feature_engine.encoding.one_hot.OneHotEncoder",
        "feature_engine.encoding.count_frequency.CountFrequencyEncoder",
        "feature_engine.encoding.mean_encoding.MeanEncoder",
        "feature_engine.encoding.woe.WoEEncoder",
        "feature_engine.encoding.rare_label.RareLabelEncoder",
        "feature_engine.encoding.decision_tree.DecisionTreeEncoder",
        "feature_engine.encoding.ordinal.OrdinalEncoder",
        "feature_engine.encoding.similarity_encoder.StringSimilarityEncoder",
        "feature_engine.imputation.categorical.CategoricalImputer",
        "feature_engine.preprocessing.match_categories.MatchCategories",
        # A *configured* ColumnTransformer is frame-native by definition; a bare
        # one is a pass-through, which the search simply never selects.
        "sklearn.compose.ColumnTransformer",
    }
)

#: Package prefixes accepted wholesale. ``category_encoders`` classes are
#: frame-native by construction (they select columns by name); listing the
#: package instead of every class keeps the roster from going stale when a user
#: pins an encoder that is not in the curated catalog.
FRAME_NATIVE_MODULE_PREFIXES: tuple[str, ...] = ("category_encoders.",)


def is_frame_native(fqn: str) -> bool:
    """Whether ``fqn`` may be the first step of a ``frame: raw`` search."""
    name = str(fqn)
    if name in FRAME_NATIVE_COMPONENTS:
        return True
    return name.startswith(FRAME_NATIVE_MODULE_PREFIXES)
