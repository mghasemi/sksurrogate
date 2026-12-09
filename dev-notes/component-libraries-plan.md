# Component libraries for the visual search-space editor — scoping and implementation plan

**Status:** landed — P1–P5 implemented on `feat/component-libraries`; engine
untouched, two pre-existing transformer bugs fixed on the way (§10).
**Branch / HEAD at writing:** `feat/tfm-foundation-models` @ `e88186f`; work lands on
`feat/component-libraries` (branched from that head).
**Question:** which estimators/transformers from **scikit-lego**, **mlxtend** and
**feature-engine** belong in the SKSurrogate web UI's pipeline design surface
(the curated component library), kept optional so they can be enabled or
disabled in settings — without changing core behaviour.

---

## 0. Verdict in one paragraph

All three libraries already work in **Raw** search-space mode today (the engine
resolves any FQN through `importlib`; §2.3), so this plan adds **no core pipeline
behaviour**. What it adds is a curated, availability-annotated catalog plus
packaging and a UI toggle. Measured against the engine's actual contract,
**feature-engine is the clear win** (15 numeric imputation/transform/selection
rows, all verified end-to-end), **scikit-lego is a solid second** (5 transformers
+ 9 estimators, verified), and **mlxtend has no suitable pipeline component in
v1** — four independent blockers, each measured (§4.3). feature-engine's
headline feature for tabular work — target/WoE/rare-label encoders — is **not
reachable without a core change**, because the API pre-one-hots categorical
columns before the user's search space runs (§4.1); that is the one place this
plan asks for a decision rather than a recommendation.

---

## 1. Scope

**In scope**

- A curated set of feature-engine and scikit-lego components added to
  `api/experiment_catalog.py`, each annotated with its library, install extra and
  availability, selectable in the existing Visual editor.
- Packaging: two opt-in extras (`[feature-engine]`, `[lego]`), their
  `EXTRA_FOR_MODULE` mapping, and an umbrella `[components]` extra.
- A per-library enable/disable control in **Settings** (browser-local, matching
  the existing "API connection" preference), and library grouping/filtering in
  the editor's library panel.
- A **maintainer audition harness** (`scripts/audit_component_catalog.py`) plus a
  pytest that fails when a catalog row names a parameter the class does not
  accept. This is not optional polish: `structsearch._validate_search_space`
  raises on an unknown parameter name and aborts the whole search (§2.4), so a
  typo in the catalog is a user-visible job failure.
- Provenance: record the new libraries in bundle dependency metadata when a
  fitted pipeline actually uses them.
- Docs: `docs/ui-manual.rst` (library packs + Settings), `CHANGELOG.rst`.

**Out of scope (explicit)**

- Any change to `AML`, `EOA`, `SurrogateRandomCV`, `Pipeline` construction,
  stacking, scoring or CV semantics.
- mlxtend components (justified in §4.3), and the deferred rows listed per
  library.
- Non-pipeline surfaces: scikit-lego **metrics** (custom scorers), scikit-lego
  `GroupTimeSeriesSplit` / mlxtend splitters (CV spec), mlxtend plotting /
  frequent-patterns / evaluation helpers.
- Making feature-engine's categorical **encoders** usable (that needs the
  `frame: raw` directive of §4.1 — a core change, gated on D4).

---

## 2. How the surface works today (grounded)

### 2.1 One catalog, three roles

`api/experiment_catalog.py:30` holds `EXPERIMENT_COMPONENTS`, one row per class:
`fqn`, `name`, `role` (`estimator|transformer|sampler`), optional `task`,
`description`, `params` (ready-to-submit search-space specs), optional
`preselected`. Served read-only by `GET /api/experiments/components`
(`api/routers/experiments.py:172`), annotated per request with `available` /
`install_extra` by `annotate_availability` (`api/experiment_catalog.py:393`).

Current inventory: **29 rows** — 9 classifiers, 9 regressors, 3 resamplers,
8 transformers (verified by enumeration on HEAD).

### 2.2 The editor and the availability contract

`webui/src/components/SearchSpaceEditor.tsx:126-153` renders the library filtered
by role and the task; a row with `available === false` is greyed, shows
`pip install "sksurrogate[<install_extra>]"` and gets a disabled **Unavailable**
button. This is the mechanism the new libraries must reuse — no new availability
machinery is needed.

### 2.3 Raw mode already accepts these FQNs

`api/training.py:1500-1533` passes config keys straight through as FQNs;
`AML._get_class` (`SKSurrogate/aml.py:973-985`) splits the dotted path and
`require()`s the module. Nothing whitelists modules. Verified: an `AML(config=…)`
run with `feature_engine.*` and `sklego.*` keys fits and predicts (§3.2).

Consequence: **user-written code and Raw mode need no change at all.** The
deliverable is the curated surface.

### 2.4 Three engine contracts a catalog row must satisfy

1. **No-arg constructible.** `AML._new_estimator` calls `estimator_class()`
   (`SKSurrogate/aml.py:987-996`); hyperparameters arrive later via `set_params`.
   A class with a required constructor argument cannot be a letter at all.
2. **Every catalog parameter must be a real constructor parameter.** The search
   space is validated against `get_params(deep=True)` and raises
   `Unknown search parameter '<name>' for Pipeline`
   (`SKSurrogate/structsearch.py:1399-1411`) — this aborts the whole job, not one
   candidate. Measured: an invented `RandomAdder(n_est=…)` key did exactly that.
3. **Spec value must be accepted by the parameter's Python type.** A
   `real`/`integer` spec feeds a number; a tuple-valued parameter (e.g.
   `ColumnCapper.quantile_range`) or a string-enum parameter (e.g.
   `Winsorizer.fold == "auto"`) cannot be searched that way — it must be left at
   its default or pinned to a legal scalar.

Additionally, role is inferred by `is_classifier` / `is_regressor` / tag
inspection at `SKSurrogate/aml.py:776-803`.

### 2.5 Determinism

`_new_estimator` seeds **`random_state` only** (`SKSurrogate/aml.py:992-995`).
A component that exposes `random_seed`, `seed`, … is not seeded and makes the
search non-reproducible.

### 2.6 Serve-time dependency recording

`ModelBundle._dependencies()` records exactly
`numpy, pandas, scikit-learn, SKSurrogate` (`SKSurrogate/modelbundle.py:69-76`);
`SKSurrogate/manifest.py:50` records an optional tuple
(`xgboost, lightgbm, optuna, scikit-optimize, dask`). A bundle trained with a
feature-engine/sklego step therefore does **not** record their versions, and
unpickling in a serving image without the extra fails at load, not at bundle
validation. Small additive fix proposed in P4.

---

## 3. Evidence base

### 3.1 Method

- Installed the three libraries **out of tree** (`--no-deps --target` scratch) so
  the project venv and repo were untouched:
  `scikit-lego 0.9.10`, `mlxtend 0.25.0`, `feature-engine 1.9.4`.
- Environment: Python 3.13.13, scikit-learn **1.9.1**, numpy 2.5.3, pandas 2.3.3,
  scipy 1.18.1, statsmodels 0.15.0.
- Enumerated **185 public classes** across the three packages (import-walk, tests
  excluded) and probed each for: no-arg construction; sklearn role; `fit` /
  `fit_transform` on a dense **numpy** `X`, a **numeric DataFrame** `X`, and a
  **mixed numeric+categorical DataFrame** (20 s alarm per probe).
- Then validated the *proposed* catalog rows the way the API builds them
  (`api.training.build_search_param` → `set_params` → fit inside a
  `Pipeline([... , Ridge()])`, or fit directly for estimators).
- Finally ran the proposed mixes **through `AML` itself** (not just sklearn
  `Pipeline`) with `cv=2`, small budgets, fixed `random_state`.

Raw artifacts: `.hermes/reports/2026-12-08_component-libraries-audition/`
(`README.md`, `audition2.json`, `matrix.json`, `out4.txt`, `out5.txt`, plus the
re-runnable probes).

### 3.2 Measured results

| Measurement | Result |
|---|---|
| Public classes enumerated | 185 |
| No-arg constructible | 119 |
| Role-resolvable, probe-passing candidates | 39 |
| **Proposed rows validated exactly as the API builds them** | **26/27 pass**, 1 fixed FQN (`AddMissingIndicator` moved module) → 27/27 |
| feature-engine transformer + selector inside `AML` | pass; winning pipeline `('…DropCorrelatedFeatures', 'Ridge')`, score 4.6423 |
| scikit-lego transformer + estimator inside `AML` | pass; `RandomAdder` was selected inside the winning sequence; `LADRegression` 4.7294, `QuantileRegression` 4.6808, `GMMClassifier` 0.8667 acc |
| feature-engine step after the automatic one-hot | pass (numeric transformers operate on the ndarray) |
| **feature-engine `MeanEncoder` after the automatic one-hot** | **every candidate invalid**: `TypeError: No categorical variables found in this dataframe.` |
| **mlxtend `PrincipalComponentAnalysis` as a letter** | **fatal**: `AttributeError: 'PrincipalComponentAnalysis' object has no attribute '__sklearn_tags__'` |
| **feature-engine `DropMissingData`** | fatal in CV: `Found input variables with inconsistent numbers of samples: [54, 60]` |
| pickle round-trip (feature-engine, scikit-lego pipelines) | max &#124;Δprediction&#124; = 0.0 |

---

## 4. Per-library assessment

### 4.1 feature-engine — adopt the numeric/selection half now

Works end-to-end today (probe §3.2). Two structural limits, both measured:

**(a) Categorical encoders are unreachable in the API path.** An explicit search
space with categorical columns makes `api/training.py:1517-1522` set `cat_cols`,
and `AML` prepends
`category_encoders.one_hot.OneHotEncoder(return_df=False, handle_unknown="value")`
(`SKSurrogate/aml.py:1515-1529`). By the time a user step runs there are **no
categorical columns left**, so every feature-engine encoder raises, is recorded
`invalid`, and the search burns budget on a component that can never win
(measured: the MeanEncoder candidate scored `inf` with that error). Affected:
`OneHotEncoder`, `CountFrequencyEncoder`, `MeanEncoder`, `WoEEncoder`,
`RareLabelEncoder`, `DecisionTreeEncoder`, `OrdinalEncoder`,
`StringSimilarityEncoder`, `CategoricalImputer`, `MatchCategories`.

**(b) Row-dropping transformers break y alignment.** `sklearn.pipeline` filters
neither `y` nor the rest of the pipeline; `DropMissingData` and `OutlierTrimmer`
shrink `X` only → `inconsistent numbers of samples`. `OutlierTrimmer` is
*conditionally* fatal (silent until a point exceeds the fold), which is worse.

Also rejected here: `LogTransformer`/`BoxCoxTransformer`/`ArcsinTransformer`
(raise on non-positive columns — a search over them fails on typical data);
`ReciprocalTransformer` (same class of failure: it divides by the column, so a
search over data with a zero-crossing produces `inf`);
`DropHighPSIFeatures` (needs a reference split, returns 0 columns);
`MatchVariables` (needs a reference schema); `LagFeatures` /
`WindowFeatures` / `ExpandingWindowFeatures` (time-series; row order and grouping
are not part of the tabular search space — using them would leak);
`CyclicalFeatures` (applies to *every* numeric column at `variables=None`, so it
would triple columns it was not meant for — needs column selection first);
`PowerTransformer` (1.9 has no `exponent` constructor parameter — nothing to
tune, and defaults emit NaN); all `variables-required` creation/text/geo
transformers; all recursive/probe/`MRMR` selectors (constructor requires an
`estimator` instance → fails contract 2.4.1).

**Adopted (15 rows).** All numeric, `variables=None` (all columns), verified:

| Component | Params |
|---|---|
| `feature_engine.imputation.mean_median.MeanMedianImputer` | `imputation_method` cat `mean, median` |
| `feature_engine.imputation.arbitrary_number.ArbitraryNumberImputer` | `arbitrary_number` int −1…10 |
| `feature_engine.imputation.missing_indicator.AddMissingIndicator` | — |
| `feature_engine.outliers.winsorizer.Winsorizer` | `capping_method` cat `gaussian, iqr, quantile`; `tail` cat `left, right, both` (`fold` stays `"auto"`) |
| `feature_engine.discretisation.equal_frequency.EqualFrequencyDiscretiser` | `q` int 3…10 |
| `feature_engine.discretisation.equal_width.EqualWidthDiscretiser` | `bins` int 3…10 |
| `feature_engine.discretisation.geometric_width.GeometricWidthDiscretiser` | `bins` int 3…10 |
| `feature_engine.scaling.mean_normalization.MeanNormalizationScaler` | — |
| `feature_engine.transformation.yeojohnson.YeoJohnsonTransformer` | — |
| `feature_engine.transformation.log.LogCpTransformer` | — (sign-safe) |
| `feature_engine.transformation.arcsinh.ArcSinhTransformer` | — |
| `feature_engine.selection.drop_constant_features.DropConstantFeatures` | — |
| `feature_engine.selection.drop_duplicate_features.DropDuplicateFeatures` | — |
| `feature_engine.selection.drop_correlated_features.DropCorrelatedFeatures` | `threshold` real 0.70…0.99; `method` cat `pearson, spearman, kendall` |
| `feature_engine.selection.smart_correlation_selection.SmartCorrelatedSelection` | `threshold` real 0.70…0.99; `selection_method` cat `missing_values, cardinality, variance` (`scoring`/`cv` untouched — task-coupled) |

Descriptions must say **“applies to all numeric features”** and, for the
discretisers, that they return integer codes (feed a tree, not a linear model
unless scaled).

### 4.2 scikit-lego — adopt 5 transformers + 9 estimators

Compatibility is good: 0.9.10 declares `scikit-learn>=1.4.2` and resolves role
correctly under 1.9.1; a fitted pipeline pickles to a bit-identical prediction.

**Adopted transformers (5).**

| Component | Params | Note |
|---|---|---|
| `sklego.preprocessing.columncapper.ColumnCapper` | — | `quantile_range` is a tuple → not searchable; defaults only |
| `sklego.preprocessing.monotonicspline.MonotonicSplineTransformer` | `n_knots` int 3…8; `degree` int 1…3 | expands columns (4 → 20 at defaults) |
| `sklego.preprocessing.intervalencoder.IntervalEncoder` | `n_chunks` int 3…10 | y-aware (regression-oriented) |
| `sklego.preprocessing.randomadder.RandomAdder` | `noise` real 0.01…0.2 | y-aware noise injection — a regulariser |
| `sklego.preprocessing.projections.OrthogonalTransformer` | — | |

**Adopted estimators (5 regression / 4 classification).**

| Component | Task | Params |
|---|---|---|
| `sklego.linear_model.LADRegression` | reg | `alpha` real 0…1 |
| `sklego.linear_model.QuantileRegression` | reg | `quantile` real 0.35…0.65; `alpha` real 0…1 |
| `sklego.linear_model.ImbalancedLinearRegression` | reg | `overestimation_punishment_factor` real 1…50; `alpha` real 0…1 |
| `sklego.linear_model.DeadZoneRegressor` | reg | `threshold` real 0…1 |
| `sklego.linear_model.LowessRegression` | reg | `sigma` int 1…3 |
| `sklego.mixture.gmm_classifier.GMMClassifier` | clf | `n_components` int 1…5 |
| `sklego.naive_bayes.GaussianMixtureNB` | clf | `n_components` int 1…5 |
| `sklego.mixture.bayesian_gmm_classifier.BayesianGMMClassifier` | clf | `n_components` int 1…5 |
| `sklego.neighbors.BayesianKernelDensityClassifier` | clf | `bandwidth` real 0.05…1.0 |

Deferred: `RepeatingBasisFunction` (single-column basis selected by
**positional** index — meaningless for arbitrary datasets), `IdentityTransformer`
(no-op), `RandomRegressor` (null baseline; pollutes a search), `LowessRegression.span`
(None default is fine but a fraction is a second, redundant knob).
Rejected: every meta estimator (`Thresholder`, `EstimatorTransformer`,
`Grouped*`, `Hierarchical*`, `OrdinalClassifier`, `ZeroInflatedRegressor`,
`ConfusionBalancer`, `DecayEstimator`, `OutlierClassifier`,
`RegressionOutlierDetector`, `SubjectiveClassifier`) — each takes an estimator /
model / prior in its constructor (contract 2.4.1); `ColumnDropper` /
`ColumnSelector` / `InformationFilter` / `DictMapper` (required `columns` /
`mapper`); `PandasTypeSelector`/`TypeSelector` (requires `include`/`exclude`
lists — not spec-convertible); `FormulaicTransformer` (formula string, needs the
`[formulaic]` extra); `DemographicParityClassifier` /
`EqualOpportunityClassifier` (required `covariance_threshold` /
`positive_target`); `ProbWeightRegression` (needs `cvxpy`); the decomposition /
mixture **outlier detectors** (no `predict` role the engine understands).

### 4.3 mlxtend — nothing suitable in v1 (and why that is not laziness)

Four independent blockers, each measured:

1. **Fatal tag incompatibility on scikit-learn 1.9.** mlxtend 0.25.0's own base
   classes (`_BaseModel`, `_BasePCA`, `_Regressor`, …) do not implement
   `__sklearn_tags__`. `AML._set_types` calls `is_classifier` at
   (`SKSurrogate/aml.py:786`), which **raises** — aborting the entire search, not
   one candidate. Measured on `PrincipalComponentAnalysis`,
   `LinearDiscriminantAnalysis`, `RBFKernelPCA`, `regressor.LinearRegression`,
   `preprocessing.MeanCenterer`.
2. **Everything ensemble-shaped needs estimator instances.** `EnsembleVoteClassifier`,
   `StackingClassifier`, `StackingCVClassifier`, `StackingRegressor`,
   `StackingCVRegressor`, `SequentialFeatureSelector`,
   `ExhaustiveFeatureSelector` all take `clfs`/`estimators`/`estimator` in the
   constructor → not no-arg constructible. Voting/stacking are already covered by
   sklearn + SKSurrogate's own `stacking` directive.
3. **No seeding hook.** The five constructible classifiers (`Adaline`,
   `Perceptron`, `LogisticRegression`, `MultiLayerPerceptron`,
   `SoftmaxRegression`) expose **`random_seed`**, not `random_state`, so
   `_new_estimator` does not seed them → non-reproducible searches. They are also
   redundant with sklearn's own implementations.
4. **Wrong data model.** The rest is plotting, frequent-pattern mining, model
   evaluation helpers, or `TransactionEncoder` (basket data).

Packaging note: mlxtend 0.25.0 requires `numpy>=2.3.5`, `pandas>=2.3.3`,
`scipy>=1.16.3`, `scikit-learn>=1.8` — far above SKSurrogate's core floors
(`numpy>=1.22`, `scikit-learn>=1.5`). Shipping an extra that *installs* a library
with zero usable components would be pure cost.

**Recommendation:** do not add mlxtend. Record the blockers in
`docs/ui-manual.rst` so the question does not get re-litigated. If the owner
wants mlxtend anyway, the only honest v1 form is a `[mlxtend]` extra used from
**user code / Raw mode** (already possible) plus a docs note — not catalog rows.

---

## 5. Proposed catalog shape after v1

| | now | after v1 |
|---|---|---|
| classifiers | 9 | 13 |
| regressors | 9 | 14 |
| resamplers | 3 | 3 |
| transformers | 8 | 28 |
| **total rows** | **29** | **58** |

`preselected` set is unchanged (no new row is a default); `test_preselected_sets`
must stay green untouched.

New per-row field:

```python
"library": "sklearn" | "xgboost" | "lightgbm" | "rgf" | "tabicl" | "imblearn"
         | "sklego" | "feature-engine" | "sksurrogate"
```

(derivable from the FQN root, but written explicitly so the UI never parses
names; `annotate_availability` keeps `available`/`install_extra` as-is.)

---

## 6. Phases

Each phase is independently shippable and testable; P1 alone already gives users
the components.

### P1 — Catalog rows + availability + extras

**Files:** `api/experiment_catalog.py` (29 rows + `library` field),
`SKSurrogate/deps.py` (`EXTRA_FOR_MODULE`: `sklego→lego`,
`feature_engine→feature-engine`; `_EXTRAS_IN_ALL` if D3 says `[all]`),
`setup.py` (`[lego] = scikit-lego>=0.9.10`, `[feature-engine] = feature-engine>=1.9.4`,
`[components]` umbrella), `requirements-extras.txt` (+ both, with the same
“dev-side equivalent of one extra” comment style).

**Tests:** `tests/test_api_experiments.py` — update the allowed-key set
(`test_components_endpoint_shape` asserts `set(row) <= {...}`, so `library` must be
added there), the two count pins (`len(clf) == 16`, `len(reg) == 14`), and add:
- a row-presence test for the 29 new FQNs with their `library` / `role` / `task`;
- an availability test that `is_available` is monkeypatched-off for
  `sklego`/`feature_engine` and the rows flip to `available: false` with the right
  `install_extra`;
- `test_optional_deps.py` parity (`EXTRA_FOR_MODULE` values ⊆ declared extras;
  `_EXTRAS_IN_ALL` consistency) — it will fail until the extras exist, which is the
  point.

**Acceptance:** `env -u PYTHONPATH ./.venv/bin/python -m pytest
tests/test_api_experiments.py tests/test_optional_deps.py -q` green;
`GET /api/experiments/components` returns 58 rows, the new rows carry
`available: true` in an environment with the extras and `available: false` +
`install_extra` without them.

### P2 — Catalog audit harness (the safeguard that makes P1 maintainable)

**Files (new):** `scripts/audit_component_catalog.py`,
`tests/test_component_catalog_audit.py`.

The script walks `EXPERIMENT_COMPONENTS` for rows whose library is not installed
and skips them; for the rest it (a) imports the FQN, (b) asserts no required
constructor argument, (c) asserts every `params` key ∈ `get_params(deep=False)`,
(d) asserts the spec type fits the parameter's default Python type
(`float/real`, `int/integer`, `str→categorical`) — refusing tuple/list/None-typed
parameters, (e) samples the spec midpoint / first category, applies it with
`set_params`, and (f) fits the component in a `Pipeline` on a synthetic frame
(task-shaped for estimators, numeric + mixed for transformers), printing a
`fqn / role / pass-fail / reason` table.

The pytest runs the same checks for **installed** libraries only and is marked
`skipif` for missing extras, so CI (which installs `requirements.txt` →
`requirements-extras.txt`, `.github/workflows/ci.yml:160`) is strict and a lean
local environment is not falsely red.

**Acceptance:** harness reports `58/58 pass` (or `29 new pass, 0 fail`);
deliberately corrupting one param name makes the test fail with the exact
`Unknown search parameter` diagnosis.

**Why this phase exists:** contract 2.4.2 — a bad catalog row is a *whole-job*
failure for the user, and this catalog is about to triple in size.

### P3 — UI: library field, grouping/filter, Settings toggles

**Files:** `webui/src/api/client.ts` (`CatalogComponent.library`),
`webui/src/components/SearchSpaceEditor.tsx` (badge + library filter/grouping,
disabled libraries hidden but still round-tripping),
`webui/src/pages/Settings.tsx` (new “Component libraries” card),
`webui/src/lib/componentLibraries.ts` (new: defaults + `localStorage` read/write,
mirroring the `sksurrogate_api_base` pattern in `webui/src/api/client.ts:21-57`).

**Invariants (must be pinned in the component, not just documented):**
- Settings only filter the **library panel**. A search space that already
  contains a disabled library's component still parses, renders its card,
  round-trips byte-for-byte (`spaceToModel`/`modelToSpace` parity) and submits.
- Defaults: core libraries (`sklearn`, `sksurrogate`, `imblearn`) always on;
  optional ones on when installed, visible-but-greyed when not; mlxtend absent.
- A hidden library never removes a preselected row (§5).

**Acceptance:** served SPA driven live (per the repo's webui-verification rule):
toggle feature-engine off in Settings → its rows disappear from the panel, an
existing search space containing `DropCorrelatedFeatures` still shows its card
and submits, and `modeToSpace` output is unchanged; toggle back on → rows return
without a reload. Screenshot attached.

### P4 — Provenance: record what a bundle was built with

**Files:** `SKSurrogate/manifest.py` (`OPTIONAL_PACKAGES` + `scikit-lego`,
`feature-engine`), `SKSurrogate/modelbundle.py` (`_dependencies()` — extend the
tuple, or derive roots from the fitted pipeline's step classes).

**Acceptance:** fit a bundle whose pipeline contains a feature-engine step;
`saved["dependencies"]` contains `feature-engine` with a version; a run without
the extra still records only installed packages (no exception introduced).

*Risk being mitigated:* serving an extra-trained bundle in an image without the
extra currently fails at unpickle with `ModuleNotFoundError`, and the bundle
metadata does not say why.

### P5 — Docs + changelog

**Files:** `docs/ui-manual.rst` (library-packs paragraph next to the TabICL
“foundation-model components” block at ~L573, Settings section, and the
“Feature-to-library reference” table at ~L1492), `CHANGELOG.rst` (`[Unreleased]`
subsection), plus the `mlxtend` rejection note.

**Acceptance:** Sphinx HTML build succeeds and the rendered page contains
`feature-engine`, `scikit-lego`, the two install commands and the mlxtend
rationale; `CHANGELOG` heading order `Changelog → [Unreleased] → new subsection`.

---

## 7. Decisions (resolved 2026-12-08)

Owner instructed work to begin; the recommendations below are adopted as written
(D1 components-only, D2 browser-local state, D3 per-library extras in `[all]` and
in `requirements-extras.txt`, D4 encoders deferred, D5 mlxtend rejected,
D6 provenance in scope, D7 pins updated with a row-presence test). Any deviation
stated later supersedes this block and is recorded here.

| # | Decision | Resolution |
|---|---|---|
| **D1** | Scope: pipeline components only, or also metrics/CV surfaces (scikit-lego `metrics.*`, `GroupTimeSeriesSplit`, mlxtend splitters)? | **Components only.** Metrics/CV are separate UI surfaces with their own validation (metric direction, task family); bundling them here doubles the surface. Park as a follow-up plan. |
| **D2** | Where the enable/disable state lives: browser-local preference (like the API-base card) vs server-side admin setting with audit. | **Browser-local.** `Settings` already has this precedent (`localStorage`), it needs no ACL/audit route and no `api/config.py` change, and “which library rows my editor shows” is a per-user view, not a deployment policy. Server-side later if the owner wants it enforced. |
| **D3** | Extras: per-library (`[lego]`, `[feature-engine]`, `[components]` umbrella) and do they join `[all]`? | **Per-library + umbrella, and yes, join `[all]`.** CI and the Docker image do not install `[all]`: they install `requirements.txt` → `requirements-extras.txt` (`.github/workflows/ci.yml:160`, `Dockerfile:46`), so the packages must be listed **there** for P2's audit to execute rather than skip. Joining `[all]` is then the user-facing equivalent of that manifest. Cost: `feature-engine` pulls `statsmodels` (already in the dev venv) and `scikit-lego` pulls `narwhals` + `sklearn-compat` — modest, torch-free. |
| **D4** | feature-engine **encoders** are unreachable because the API pre-one-hots categoricals (§4.1). | **Defer to a second decision round.** Forcing it means a new search-space directive (e.g. `"frame": "raw"`) that suppresses `cat_cols` and tells users the encoders must be the first step — core behaviour, needs its own spike and leakage review. v1 ships the 15 numeric rows, which are already the majority of feature-engine's value on tabular data. |
| **D5** | mlxtend: reject, or ship as an extra for Raw/user-code only? | **Reject from the catalog; document why.** Blockers are measured (§4.3), the constructible classifiers are unseedable, and mlxtend 0.25 raises the package's numpy/scipy/sklearn floors. (Raw mode already lets anyone use it.) |
| **D6** | Provenance work (P4) in scope? | **Yes.** Cheap, additive, and without it any extra-trained bundle is silently unservable — the worst kind of failure to debug. |
| **D7** | Catalog counts are pinned by tests (`len(clf)==12`, `len(reg)==9`). Accept updating those pins? | **Yes**, with the new counts stated in the test comment (16 / 14) and a row-presence test asserting *which* 29 FQNs were added, so the pin can never silently drift again. |

**Approval format:** “take your leans” approves D1–D7 as recommended. Any
deviation (e.g. “D3: keep out of `[all]`”, “D4: do the raw-frame directive
first”) is enough — I will record the resolution in this document before writing
code.

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| A bad catalog param aborts every job using that component (§2.4.2) | P2 harness + pytest, run in CI through `requirements-extras.txt` |
| Searches burn budget on a component that can never be valid (encoders, row-droppers) | Excluded in §4.1; audit harness's fit probe would catch a regression |
| Users build a good model with an extra, then cannot serve it | P4 provenance + docs note that the API image needs the same extras |
| Library version drift breaks sklearn-1.9 tag compatibility (mlxtend today) | Catalog tests are minimal-version-bounded (`scikit-lego>=0.9.10`, `feature-engine>=1.9.4`); audit harness fails loudly if a future release regresses |
| `feature-engine` pulls `statsmodels` into the image | Accepted in D3; it is already a dev-venv package and is pure-python/wheel-friendly. |
| Visual surface gets crowded (+29 rows) | Library filter + Settings toggles (P3); role sections stay as they are |
| Determinism | All adopted rows either have no randomness or expose `random_state` (seeded by `_new_estimator`); `RandomSampleImputer` was **excluded** for being a row-bootstrap rather than a feature map |

---

## 9. What was not verified (honesty boundary)

- The SPA was **not** driven live yet (P3 acceptance requires it).
- The probes ran on synthetic 90–120-row frames, not on the project's datasets;
  no claim is made about accuracy gains from any new component.
- `statsmodels`' actual import cost inside the API image was not measured.
- feature-engine 1.9.4 was probed on sklearn 1.9.1 only; its declared floor is
  1.4.0, and older/newer combinations were not tested.
- mlxtend was judged on 0.25.0; an older release might not raise the numpy floor,
  but that does not fix blockers 1–4.

---

## 10. Implementation notes (2026-12-08)

Progress: P1–P5 landed on `feat/component-libraries`
(`git log --oneline e88186f..feat/component-libraries`).

### Deliberate deviations from the pre-implementation text

| Planned | Shipped | Why |
|---|---|---|
| a literal `library` key on each of the 58 rows | derived server-side from `LIBRARY_BY_MODULE` and emitted by `annotate_availability` | identical guarantee for the browser (it never parses class names) with one source of truth; `validate_catalog` fails if a row's module is unmapped, so a new row cannot silently omit it |
| `Winsorizer(capping_method=[gaussian, iqr, quantile])` | `[…, "quantiles"]` | feature-engine spells the plural; the singular is rejected at fit time. Found by the audit on its first run |
| `VarianceThreshold(threshold=0.1…5.0)` | `0.0…0.5` + scale note in the description | at 5.0 on unit-variance features every feature is removed ("No feature in X meets the variance threshold"), so most sampled cells were dead trials |
| `RandomUnderSampler(sampling_strategy=0.3…1.0)` | no searched parameter; imblearn's `"auto"` | any ratio below the dataset's own imbalance asks the sampler to *generate* majority samples, which it cannot; the ratio stays a Raw-mode knob |
| audit checks spec type against the parameter default | static check only for the impossible cases (bool axis, tuple/list/dict default, non-constructor key); everything else by fit | scikit-learn parameters legitimately accept unions (`max_features` float *or* `"sqrt"`, `sampling_strategy` float *or* `"auto"`), so a static rule there produced false failures on rows that are fine |

### Added beyond the plan text

- The audit applies the engine's own `SurrogateRandomCV._pin_penalty_solver`
  before fitting, so `LogisticRegression(l1_ratio=1)` is evaluated the way the
  search evaluates it instead of being reported as a catalog bug.
- The audit's frames are imbalanced (75/25) on purpose: SMOTE/ADASYN's
  `sampling_strategy` is a minority:majority ratio and refuses to act on balanced
  data, so a balanced probe would have validated nothing.

### Pre-existing bugs the audit exposed (fixed, own commit)

`SensAprx.transform` and `CorrelationThreshold.transform` indexed `X[:, …]`
unconditionally, so both catalog rows raised `InvalidIndexError` for every
config-based experiment whose dataset has no categorical column
(`api/training.py` hands the frame straight through in that case). They now
preserve the input container; `SensAprx._avg_fucn` also normalises to arrays
before its positional indexing.

### Progress log

- **P1** — 29 rows added (15 feature-engine, 14 scikit-lego), `LIBRARY_BY_MODULE`
  + `library` in the response, `[lego]`/`[feature-engine]`/`[components]` extras,
  `EXTRA_FOR_MODULE`, `_EXTRAS_IN_ALL`, dev manifest. Catalog 29 → 58 rows.
- **P2** — `scripts/audit_component_catalog.py` + `tests/test_component_catalog_audit.py`;
  it found the Winsorizer enum, the VarianceThreshold range and the under-sampler
  ratio before any of them reached a user.
- **P3** — `library` on `CatalogComponent`, pack selector + pack-prefixed
  descriptions in the editor, **Settings / Audit → Component libraries** card
  (`localStorage`, hidden-set semantics so a new pack appears by default).
  `npm run build` (tsc + vite) green.
- **P4** — `PROVENANCE_PACKAGES` in `deps.py`, recorded by
  `ModelBundle._dependencies` and `manifest.OPTIONAL_PACKAGES`;
  `tests/test_bundle_provenance.py` pins the strict-load refusal.
- **P5** — `docs/ui-manual.rst` (packs, controls, deliberate absences),
  `docs/changelog/0.9.0.rst`, this document.

### Remaining

Nothing in this document's scope. The four items this work left open — the
raw-frame directive for feature-engine's categorical encoders, constructor
arguments in the catalog, the metrics/splitter surfaces, and the 0.9.0 release
mechanics — are planned in `dev-notes/component-libraries-next-plan.md`, which
also carries the structural-change register and the decisions they are gated on.

### Live UI verification (2026-12-08)

Built SPA + API served from a scratch root on `127.0.0.1:8019`
(`SKSURROGATE_WEBUI_DIST=$PWD/webui/dist`), with a 120-row demo dataset
registered so the Experiments page had a task:

- **Settings / Audit → Component libraries** renders all nine packs with counts
  (`feature-engine 15`, `scikit-lego 14`, `scikit-learn 16`, …), "always on" on
  the three core packs and a *not installed* badge on TabICL.
- Unchecking feature-engine writes `["feature-engine"]` to
  `localStorage['sksurrogate_hidden_libraries']` and the toggle re-renders
  immediately.
- In **Experiments → Advanced → Visual** the pack selector lists exactly the
  visible packs (no `feature-engine` option while hidden) and the panel drops
  its 15 rows.
- **Hiding is a view, verified:** with the pack hidden, a search space pasted into
  the Raw tab that names `feature_engine.imputation.mean_median.MeanMedianImputer`
  still renders its card beside `Ridge Regression`, and the Raw tab still emits
  the same `feature_engine...` block — nothing was stripped or migrated.
- A layout defect was found and fixed on the way: the pack rows used `.row`,
  whose `> * { flex: 1; min-width: 130px }` wrapped "always on" onto a second
  line and doubled the row height; they now use the existing `.radio-row` group
  style (all children on one line, 23 px rows).

Screenshot: `.hermes/reports/2026-12-08_component-libraries-audition/settings-component-libraries.png`
(local-only evidence; the docs figure in `ui-manual.rst` stays as it is).

### Gate at HEAD

- `pytest tests -q` — **1624 passed, 2 skipped, 32 subtests passed** in 557.8 s.
- `scripts/audit_component_catalog.py` — **56 pass, 0 fail, 2 skip** (TabICL absent).
- `webui`: `npm run build` (`tsc -b` + vite) and `npm run lint` clean for the touched
  files (the remaining warnings are pre-existing, in other pages).
- Sphinx HTML build green; the rendered `ui-manual`, `intro` and `changelog/0.9.0`
  pages contain the new prose.
