# Component libraries — remaining work (post-0.9.0)

**Status:** in progress — **P1, P2 and P4 landed** on
`feat/tfm-foundation-models` (raw-frame directive, ten encoder rows, audit raw
probe, confusion-rate scorers; docs + changelog in the same commits). **P3 spike complete** — `dev-notes/constructor-args-adr.md` records the owner's
decision: **GO, scoped to `Thresholder`**; implementation is the next phase.
**P5 (release cut) and P6 (tracker sync) open**; the owner chose to keep P5 —
no version bump or tag was made, P5 needs the owner's Docker Hub/PyPI tokens.
**Base:** `feat/tfm-foundation-models` @ `c9bf815` (draft PR #39 is the merge
vehicle and stays in draft).
**Parent document:** `dev-notes/component-libraries-plan.md` — P1–P5 landed
(PR #38, merge commit `8989c7f`). This document owns only what that one left open.

`feat/component-libraries` was purged on 2026-12-09 after `git merge-base
--is-ancestor origin/feat/component-libraries origin/feat/tfm-foundation-models`
passed and `git rev-list --count` showed **0** commits unique to it. Its tip was
`160641d`; `git branch feat/component-libraries 160641d` restores it locally if
ever needed.

**Tracker:** Vikunja project 40, parent task **#66** ("Component libraries —
shipped packs + the four follow-ups"), subtasks #67–#75 map to the phases below
(P0.1 = shipped work, closed; P1 = #67, P2 = #68, P3 = #69, P4 = #70, P4b = #71,
P4c = #72, P5 = #73, P6 = #74).

---

## 1. What is left, and how big it is

| # | Item | Kind | Structural? | Est. |
|---|---|---|---|---|
| 1 | A **raw-frame mode** so feature-engine's categorical encoders can run | core directive + API + UI contract | **Yes — core engine** | 1 phase + leakage note |
| 2 | **Constructor arguments** in the catalog (meta estimators, sub-estimator selectors, mlxtend ensembles) | core construction path + catalog schema + UI | **Yes — core engine** | 1 spike + 1–2 phases |
| 3a | scikit-lego **metrics** as scoring options | new scoring surface | No (additive endpoint) | **landed** — scikit-lego 0.9.10 no longer ships the plain rates, so the four are project-defined |
| 3b | **Group-aware splitters** (`GroupTimeSeriesSplit`, group CV) | data contract (group column) | Medium | decision-gated |
| 3c | feature-engine **time-series transformers** (`LagFeatures`, `WindowFeatures`, `ExpandingWindowFeatures`) | temporal surface | Yes — different feature surface | deferred |
| 4 | **Release mechanics** for 0.9.0 | version/changelog/tag/PyPI/Docker/Pages | No | hours |

Item 2 also quietly covers the mlxtend ensembles, so item 2 is the only path by
which mlxtend could ever enter the catalog — and even then it would need seeding
support (`random_seed`), which is a separate, small engine change.

---

## 2. Structural-change register (the flag requested)

| Change | Touches | Why it is structural | Reversible? |
|---|---|---|---|
| `"frame": "raw"` directive | `SKSurrogate/aml.py`, `api/training.py`, `webui` Raw contract, docs | it removes a step the engine *always* inserts today (`SKSurrogate/aml.py:1517`), so every config run's pipeline shape becomes conditional; the validation "first step must be frame-native" is new policy | yes — directive defaults off, old behaviour unchanged |
| `"construct": {fqn: {...}}` | `SKSurrogate/aml.py:987` (`_new_estimator`), `api/training.py`, catalog schema, `webui/lib/searchspace.ts:203` | AML currently instantiates `cls()` and nothing else; a constructor-argument channel is a new public contract for the library, not just the API. It also needs a recursive object-spec language (instances, lists, column names) and bundle-time resolution | yes if built as an additive directive, but the spec language is hard to remove later |
| scoring options | `api/routers/experiments.py:188` | additive; no engine change | trivial |
| group splitters | `SKSurrogate/mltrace.py:58`, `api/routers/datasets.py:248`, dataset schema | needs a declared group column, i.e. a data-contract addition, not just an option list | yes |
| time-series transformers | `SKSurrogate/temporal.py:850` | they need row order + series keys; the tabular search space has neither | n/a — different surface |

**Rule for this plan:** every structural item ships **behind a default-off
directive or a new additive surface**, with the old path byte-identical when the
new key is absent. That is what makes it safe to land on a branch that is being
prepared for release.

---

## 3. Item 1 — raw-frame mode (`"frame": "raw"`)

### Blocked by

`api/training.py:1517` sets `cat_cols` for any config run whose dataset has
non-numeric features, and `SKSurrogate/aml.py:1517` then prepends
`category_encoders.one_hot.OneHotEncoder(return_df=False)`. By the time a
feature-engine encoder runs there is no categorical column left, so all ten
encoder rows are permanently invalid candidates (measured in
`component-libraries-plan.md` §3.2).

### Design

**Landed (P1/P2).** The roster is `SKSurrogate/frame_native.py`
(`FRAME_NATIVE_COMPONENTS` + `is_frame_native`, re-exported by
`api/experiment_catalog.py`); it lives in the core package because
`SKSurrogate/DataProcess.py` needs it too (frame-tolerant bundles and nested CV),
and the layer test forbids a core→api import. Two intentional deviations from the
sketch below: (a) `AML(frame_native=...)` accepts a predicate as well as a
collection, so the two `category_encoders.*` names are not a frozen list; (b) the
API entry point is `split_frame_directive` in `api/training.py`, called in the
router *before* the job exists and again inside both fit functions. The
single-pipeline path reuses it (`require_frame_native=False`, first step checked
from `seq` via `validate_frame_pipeline`), because the Experiments page
re-optimizes encoder-first pipelines and a raw-frame bundle must stay
re-optimizable.

1. Reserved key in the search-space document, parsed exactly like `stacking`
   (`api/training.py:1211-1273`): `extract_frame_directive(config)` returns
   `(config, {"frame": "raw"})`; unknown values → 400, not a silent default.
2. When `frame == "raw"`: `cat_cols=None` is passed to `AML` and the request is
   validated to contain **only** frame-native transformers as possible first
   steps. Without that validation every sequence starting with a numeric step
   dies on an object column with a dtype error that reads like a bug.
3. New AML parameter `frame_native: set[str] | None` plus a check in
   `_validate_sequence` (`SKSurrogate/aml.py:805`): if set, `seq[0]` must be in
   the set. Rejection reason is recorded per candidate (`_last_candidate_rule_rejected_`
   style), so the UI's "Top pipelines" table explains itself.
4. The allowlist is a module constant next to the catalog
   (`FRAME_NATIVE_COMPONENTS`) so the API, the UI (`available` annotation) and
   the tests read one list: the **eight** feature-engine encoders, plus
   `CategoricalImputer` and `MatchCategories` — **ten rows** — plus
   `category_encoders.*` and any future `sklearn.compose.ColumnTransformer` row.
   (Verified against feature-engine 1.9.4: `feature_engine.encoding` exports
   eight public transformers; the imputer and the category matcher live in other
   modules.)

UI scope: P1 exposes the directive in **Raw** mode only, following the
`stacking` directive's precedent (it had a Raw contract before it got a
checkbox). A Visual toggle is optional and belongs to P6 — shipping the
directive without it does not block a single acceptance criterion below.

### Leakage argument (must be written before merging)

Target-based encoders (`MeanEncoder`, `WoEEncoder`, `DecisionTreeEncoder`,
`RareLabelEncoder` with target) are fitted **inside each CV fold** — the pipeline
is cloned and fitted per fold, and `StackingEstimator` uses out-of-fold
predictions — so the mapping never sees the validation rows. The one real hazard
is a user pinning an encoder *after* a row-changing step; the first-step rule in
(3) removes that class entirely.

### Acceptance

- Mixed frame (numeric + 3-level string column), regression target:
  `{"frame": "raw", "feature_engine.encoding.mean_encoding.MeanEncoder": {},
  "sklearn.linear_model.LogisticRegression": {"C": …}}` → at least one finite
  fold score and a `predict` of the right length.
- The **same** document without `"frame": "raw"` still records the MeanEncoder
  candidates as invalid with `No categorical variables found` — i.e. the
  directive is load-bearing, not cosmetic.
- A raw-frame document whose only estimator is numeric fails **at validation**
  with a message naming the missing encoder, and no job is created.
- **Serving round-trip (the contract this directive changes beyond search):** a
  raw-frame pipeline saves to a bundle whose `schema` still carries the raw
  categorical column, `load_bundle` + `predict_batch` accepts a frame with that
  column as a string, and `POST /api/inference/{task}/predict` does the same
  through the preflight in `api/inference_service.py:51` (which projects onto
  `bundle.schema` — a schema that lost the categorical column would silently
  drop the encoder's input). Without this, a searchable model would be
  unservable, which is worse than not shipping the directive.
- `frozen` check: a control run without the directive produces byte-identical
  scores to `c9bf815` (no accidental default change).
  **Verified 2026-12-09:** a detached worktree at `c9bf815` and HEAD ran the same
  mixed-frame control config (`cat_cols`, exhaustive, fixed seed) and produced an
  identical `evaluation_history`, best score (`-0.8833333333333333`) and best
  sequence. The suite also pins the substitute: an omitted and an explicit
  `frame_native=None` select the same structure and score.

---

## 4. Item 2 — constructor arguments (meta estimators)

### Blocked by

`SKSurrogate/aml.py:987` — `_new_estimator` calls `estimator_class()` and then
`set_params` for the search axes. A catalogue row cannot express "construct me
with a logistic regression inside" (`Thresholder(model=…)`), a column list
(`ColumnDropper(columns=…)`), or a fairness threshold.

### Two designs, pick one in a spike (P3)

**(A) `"construct"` directive** — a sibling of `stacking`:

```json
"construct": {
  "sklego.meta.thresholder.Thresholder": {
    "model": {"fqn": "sklearn.linear_model.LogisticRegression", "params": {"C": 1.0}},
    "threshold": 0.5
  }
}
```

Needs a recursive resolver (`fqn` → instance, nested `construct` blocks, lists,
scalars), an AML-side `constructor_kwargs: dict[str, dict]` consumed by
`_new_estimator`, and a rule that constructor keys are **not** searchable axes
(they are pinned). Cost: high; the spec language is public API forever.

**(B) Wrapper components shipped in `SKSurrogate.compat`** — one small class per
*shape* (e.g. `ThresholdedClassifier(estimator=…, threshold=…)` is still
constructor-arg’d, so this only works when the inner object has a sensible
default), or a generic `SubEstimatorAdapter(factory="sklearn…")`. Cost: medium,
but each wrapper is a bundle-format commitment and the catalog grows by wrapper
FQNs, not by library names.

**Recommendation:** spike (A) for 2 days against exactly one family
(`Thresholder`, because it is genuinely useful — a tuned decision threshold is a
common request), and decide from the measured diff. If the resolver exceeds ~150
lines or needs UI work beyond a read-only block, fall back to "documented, not
catalogued" for the whole family and close item 2 as *won't do*.

### Acceptance (if it proceeds)

`Thresholder` row selectable, its inner model pinned through the directive,
`threshold` searchable, the scaffold validator (`scripts/audit_component_catalog.py`)
extended to resolve constructor blocks, and a bundle round-trip that unpickles
with the nested estimator intact.

---

## 5. Item 3 — the non-pipeline surfaces

### 3a. scikit-lego metrics as scorers (landed, re-scoped)

**Measured before implementing:** scikit-lego 0.9.10 does **not** ship
`false_positive_rate`, `false_negative_rate`, `true_negative_rate` or
`true_positive_rate`; its `sklego.metrics` module now only contains
`correlation_score`, `p_percent_score`, `equal_opportunity_score` and
`subset_score`. The plan's "add the plain two-argument metrics" therefore had no
source. The four rates were implemented in `SKSurrogate/scoring.py` and exposed
through the same `make_scorer` contract (`build_custom_scorer`), with
`higher_is_better` on every dropdown option and a direction-aware
`scoring_display`. `fit_experiment_bundle`/`fit_pipeline_bundle` resolve the name
to the scorer object before handing it to `AML` (a bare custom name is not in
`get_scorer_names()`); the payload keeps the name. Binary targets only: a
multi-class target raises a named error rather than reporting one class's rate.

*(Original text, for the record:)* `api/routers/experiments.py:188` already serves a curated scorer list. Add only the **plain two-argument** metrics (`false_positive_rate`, `false_negative_rate`,
`true_negative_rate`, `true_positive_rate`, …) via `make_scorer(...,
greater_is_better=False)`, with the direction recorded in the payload — the
score-orientation rules in `sksurrogate-plan-execution` (`references/metric-surfaces.md`)
apply: a metric is only usable if the search is told which way it runs.

**Not in this step:** scikit-lego's *fairness* metrics (`equalized_odds`,
`demographic_parity_difference`) take a `sensitive_feature` array. Making them
scorers means a per-task sensitive-column declaration that flows into every CV
fold — a data-contract change, not a dropdown entry. Flagged, decision-gated
(D4), and it is the honest reason "just add the metrics" is not a small task.

### 3b. Group-aware splitters (decision-gated)

`GroupTimeSeriesSplit` and `GroupKFold` need `groups`; `mltrack.register_data`
has no group column concept. Two shapes: (i) a task-level `group_column` in the
dataset metadata, threaded into `build_cv`; or (ii) reject and document. (i) is
medium work and touches the CV contract for every model; recommend (ii) until a
real request names the dataset.

### 3c. feature-engine time-series transformers (deferred, different surface)

`LagFeatures`/`WindowFeatures`/`ExpandingWindowFeatures` need row order and
series keys. The temporal path already builds its own design
(`SKSurrogate/temporal.py:850`), and mixing the two would produce
silently-leaking features. Out of scope here; if wanted, it belongs in a
forecasting plan with a leakage test per transformer.

---

## 6. Item 4 — release mechanics for 0.9.0 (no structural change)

Follow `dev-notes/release-cut.md` and `docs/release.rst`; the sequence that bites
if reordered:

1. `SKSurrogate/__init__.py:155` → `0.9.0`; `docs/changelog/0.9.0.rst` heading
   loses "— unreleased"; `docs/changelog/index.rst` row gets the date.
2. Rebuild + re-run the gate locally (`pytest tests -q`, audit script, `npm run
   build`, Sphinx) — the tag must not be the first time the tree is built.
3. Tag `v0.9.0`, push tag, build sdist+wheel, `twine check`, upload PyPI, then
   Docker Hub (`mghasemi/sksurrogate:0.9.0` + `latest`), then the GH Pages
   mirror. PyPI cannot overwrite a version: a typo means 0.9.1.
4. Draft PR #39 → ready → merge (`--merge`, matching this repo's history), then
   verify the **post-merge `master` run**, not the PR run.
5. Regenerate `docs/images/experiments-visual-searchspace.png` so the manual’s
   figure shows the pack selector (today it predates it).

**Credentials:** the Docker Hub and PyPI tokens live in the `coder` profile’s
secrets; this step cannot be done unattended without them.

---

## 7. Phases

| Phase | Deliverable | Files | Acceptance |
|---|---|---|---|
| **P1** | `frame: raw` plumbing, first-step validation, allowlist | `api/training.py`, `SKSurrogate/aml.py`, `SKSurrogate/frame_native.py`, `api/experiment_catalog.py`, `SKSurrogate/DataProcess.py` | **Landed.** Directive-on run finite with the encoder first; directive-off run selects the numeric pipeline and records the encoder invalid; a numeric-only raw space is a 400 with no job (`tests/test_mixed_type_experiments.py`, `tests/test_component_packs.py`) |
| **P2** | The ten encoder rows + `CategoricalImputer`/`MatchCategories` | `api/experiment_catalog.py`, `tests/test_api_experiments.py`, `tests/test_component_catalog_audit.py`, audit raw probe | **Landed.** All ten rows pass the audit under a new raw-frame probe (string frame, numeric encoder after object-preserving rows); catalog 58 → 68 rows; `frame_native` annotation pinned |
| **P3** | Constructor-args spike: ADR + one prototype (`Thresholder`) | `dev-notes/constructor-args-adr.md`, throwaway script | **Spike landed; GO accepted 2026-12-09.** Resolver 19 executable lines, Thresholder CV `[0.910, 0.910, 0.924]`; implementation scoped to `Thresholder` is the next phase |
| **P4** | scikit-lego plain metrics as scorers | `SKSurrogate/scoring.py`, `api/training.py`, tests | **Landed, re-scoped.** scikit-lego 0.9.10 removed the plain rate helpers; four project-defined confusion rates with `higher_is_better`, a finite run and a direction test |
| **P5** | Release cut | version, changelog, `docs/images/…png` | **Open — owner's tokens.** Post-merge `master` CI green; `pip install sksurrogate==0.9.0` in a clean venv imports and the catalog reports **68** rows (58 before P2) |
| **P6** | Docs + tracker sync | `docs/ui-manual.rst`, `readme.rst`, Vikunja | rendered page grep; tracker rows point back here |

P1 and P2 are one shippable increment (the rows are useless without the
directive). P3 is time-boxed and may legitimately end as "won't do". P4 is
independent and can ship on its own. P5 depends on the owner, not on code.

---

## 8. Decisions for the owner

| # | Decision | Recommendation |
|---|---|---|
| **D1** | Raw-frame directive: build it, or leave encoders documented-only? | **Decided: build it** (landed P1). |
| **D2** | First-step rule: curated allowlist vs "any DataFrame-native class" | **Decided: allowlist** (landed; `SKSurrogate/frame_native.py`). |
| **D3** | Constructor args: directive (A), wrappers (B), or won't-do | **Decided 2026-12-09: GO, scoped to `Thresholder`** (owner sign-off; `dev-notes/constructor-args-adr.md`). Implementation is the next phase. |
| **D4** | Fairness metrics with `sensitive_feature` | **Deferred.** The plain four rates shipped (P4); the fairness family still needs a per-task sensitive-column declaration threaded through CV. |
| **D5** | Group splitters | **Defer** until a named dataset needs them; document the limitation now. |
| **D6** | Release: do the cut here, or hand the branch over? | Owner’s call — P5 needs the Docker Hub/PyPI tokens. |

---

## 9. Non-goals

- Any change to the component pack rows already shipped (they are green).
- Making mlxtend selectable: even with item 2 it would need `random_seed`
  seeding, and its tag protocol is still broken on sklearn 1.9.
- Feature-engine’s row-dropping imputer/trimmer — sklearn does not filter `y`
  alongside a shrinking matrix; that is not fixable in the catalog.
- A new component-library *mechanism* (plugins, entry points, dynamic
  discovery): the curated table is the contract and stays so.

## 10. Risks

| Risk | Mitigation |
|---|---|
| Raw-frame mode silently changes existing runs | directive is default-off; `test_frame_native_defaults_to_none_so_old_scores_do_not_move` pins the historical path's structure and score, and the API contrast test records the encoder as invalid without the directive |
| Target-encoding leakage claims are wrong | `test_target_encoder_mapping_never_sees_the_validation_fold` fits the encoder on one fold's complement and asserts a level that exists only in validation is absent from the learned mapping |
| Constructor spec language grows unbounded | the P3 ADR has a hard line budget and one-family scope; otherwise close as won’t-do |
| Release cut on a branch that also carries TabICL | the changelog page is shared; run the full gate first, and cut only after PR #39’s CI is green |
| Docs drift while the plan is open | P6 is part of the increment, not follow-up: `ui-manual.rst` gains a raw-frame subsection in the same commit as P1 |

---

## 11. Progress log

### 2026-12-09 — P1, P2, P4 landed; P3 spike complete

Landed on `feat/tfm-foundation-models`:

- **P1/P2 — raw-frame mode.** `SKSurrogate/frame_native.py` is the single roster
  (ten feature-engine rows + `category_encoders.*` + a configured
  `ColumnTransformer`). `AML(frame_native=...)` rejects a non-frame-native first
  step before any fold and records the reason per candidate; `split_frame_directive`
  / `validate_frame_pipeline` in `api/training.py` return a named 400 *before* a job
  exists. `DataProcess` treats frame-native first steps as frame-first, so bundles
  stay array-tolerant and nested CV does not stack a second encoder. Ten catalog
  rows + a `frame_native` annotation; the audit grew a raw-frame fit probe
  (string frame; a numeric encoder follows the object-preserving rows).
- **P4 — confusion-rate scorers.** scikit-lego 0.9.10 no longer ships the plain
  rates, so the four are project-defined in `SKSurrogate/scoring.py`; the
  scoring-options payload carries `higher_is_better` for every option,
  `scoring_display` knows the direction, and both fit paths resolve the custom
  name to a `make_scorer` object before `AML` sees it.
- **Docs.** `docs/ui-manual.rst` (raw-frame subsection, encoder rows, scoring
  note), `docs/controlplane.rst` (API contract), `docs/changelog/0.9.0.rst`.

Verified (UTC):

- `pytest tests/test_component_packs.py tests/test_mixed_type_experiments.py
  tests/test_api_experiments.py tests/test_component_catalog_audit.py
  tests/test_layer_boundaries.py tests/test_repo_layout.py -q` → **76 passed**.
- Full gate: `pytest tests -q` → **1639 passed, 2 skipped, 32 subtests passed**
  (554.85 s).
- Catalog audit: all ten new rows pass under the raw-frame probe; catalog
  **58 → 68 rows**, `frame_native` on exactly the ten encoder/imputer rows, and
  the endpoint test pins the total at 68 so a dropped row fails by count.
- Frozen-score check: a detached worktree at `c9bf815` and HEAD, same control
  config → identical history, score and best sequence.
- `npm run build` (`tsc -b && vite build`) passes; an executable Node check of
  `spaceToModel`/`modelToSpace` round-trips `"frame": "raw"` (key order moves,
  semantics preserved).
- Sphinx HTML build exits 0; rendered `ui-manual.html` carries the raw-frame
  section and `changelog/0.9.0.html` the confusion-rate section.
- P3 spike: resolver 19 executable lines, `Thresholder` CV
  `[0.910, 0.910, 0.924]`; recommendation GO scoped to `Thresholder`
  (`dev-notes/constructor-args-adr.md`).

Open: **P3 implementation** (GO accepted 2026-12-09, scoped to `Thresholder`);
**P5 release cut** (owner-gated: version bump, changelog finalization, tag, PyPI,
Docker Hub, Pages); **P6 close-out** (tracker tasks #67–#70/#74 after owner
sign-off and the release figure). Deferred by decision, not actionable without a
trigger: D4 fairness metrics, D5 group splitters (3b), 3c time-series
transformers.
