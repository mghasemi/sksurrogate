# Component libraries — remaining work (post-0.9.0)

**Status:** proposed — no code written; every item below is decision-gated.
**Base:** `feat/tfm-foundation-models` @ `c9bf815` (28 commits ahead of `master`, 0
behind; draft PR #39 is the merge vehicle and stays in draft).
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
| 3a | scikit-lego **metrics** as scoring options | new scoring surface | No (additive endpoint) | 1 phase, narrow scope |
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

### 3a. scikit-lego metrics as scorers (recommended first, narrow)

`api/routers/experiments.py:188` already serves a curated scorer list. Add only
the **plain two-argument** metrics (`false_positive_rate`, `false_negative_rate`,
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
| **P1** | `frame: raw` plumbing, first-step validation, allowlist | `api/training.py`, `SKSurrogate/aml.py`, `SKSurrogate/structsearch.py`, `api/experiment_catalog.py` | §3 acceptance: directive-on run finite; directive-off run identical to `c9bf815`; validation 400 without an encoder |
| **P2** | The ten encoder rows + `CategoricalImputer`/`MatchCategories` | `api/experiment_catalog.py`, `tests/test_api_experiments.py`, audit allowlist | audit passes with the new rows **under the raw-frame probe** (the audit grows a second fit mode); catalog counts pinned again |
| **P3** | Constructor-args spike: ADR + one prototype (`Thresholder`) | `dev-notes/constructor-args-adr.md`, throwaway branch | go/no-go recorded; if go, the resolver’s diff and its test plan are in the ADR |
| **P4** | scikit-lego plain metrics as scorers | `api/routers/experiments.py`, `webui/src/pages/Experiments.tsx`, `api/training.py` | metric appears in the dropdown, direction recorded, a run using it scores finitely; a regression test for the direction |
| **P5** | Release cut | version, changelog, `docs/images/…png` | post-merge `master` CI green; `pip install sksurrogate==0.9.0` in a clean venv imports and the catalog reports 58 rows |
| **P6** | Docs + tracker sync | `docs/ui-manual.rst`, `readme.rst`, Vikunja | rendered page grep; tracker rows point back here |

P1 and P2 are one shippable increment (the rows are useless without the
directive). P3 is time-boxed and may legitimately end as "won't do". P4 is
independent and can ship on its own. P5 depends on the owner, not on code.

---

## 8. Decisions for the owner

| # | Decision | Recommendation |
|---|---|---|
| **D1** | Raw-frame directive: build it, or leave encoders documented-only? | **Build it** — it is the only item here with clear user value, and it is contained behind a default-off key. |
| **D2** | First-step rule: curated allowlist vs "any DataFrame-native class" | **Allowlist.** A heuristic ("does it accept object dtype") cannot be decided statically and produces the exact cryptic dtype errors this rule exists to prevent. |
| **D3** | Constructor args: directive (A), wrappers (B), or won't-do | **Spike (A) against `Thresholder` only**, with a hard stop at 150 lines / no UI beyond read-only. |
| **D4** | Fairness metrics with `sensitive_feature` | **Defer.** They need a per-task sensitive-column declaration threaded through CV; that is a data-contract plan, not a scorer entry. |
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
| Raw-frame mode silently changes existing runs | directive is default-off; a “frozen score” test compares a control run against `c9bf815` |
| Target-encoding leakage claims are wrong | fold-local fit is asserted by a test that trains on one fold’s mapping and checks the validation transform does not see it |
| Constructor spec language grows unbounded | the P3 ADR has a hard line budget and one-family scope; otherwise close as won’t-do |
| Release cut on a branch that also carries TabICL | the changelog page is shared; run the full gate first, and cut only after PR #39’s CI is green |
| Docs drift while the plan is open | P6 is part of the increment, not follow-up: `ui-manual.rst` gains a raw-frame subsection in the same commit as P1 |
