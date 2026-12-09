# Constructor arguments in the component catalog — ADR (P3 spike)

**Status:** accepted — **GO, scoped to `Thresholder`** (owner sign-off
2026-12-09). Implementation is the next phase; the spike itself changed no
production code.
**Branch / HEAD at writing:** `feat/tfm-foundation-models` (pre-P1 HEAD `06efc0b`;
P1/P2 landed in the same branch after this spike).
**Question:** can a curated component row be constructed with arguments
(`Thresholder(model=…)`, a column list, a fairness threshold) without turning the
search-space document into an unmaintainable object-spec language?

---

## 1. Why it is blocked today

`SKSurrogate/aml.py` instantiates every config key with `estimator_class()` and
then applies the sampled search axes via `set_params`. `sklego.meta.thresholder.Thresholder`
requires `model` and `threshold`; a bare `Thresholder()` raises, so the row cannot
be a letter. The catalog audit already records this as a hard failure
(`constructor requires ['model', 'threshold']; AML instantiates cls()`), and
`tests/test_component_catalog_audit.py::test_audit_rejects_a_constructor_that_needs_an_estimator`
pins it.

The engine has no channel for "construct me with a logistic regression inside and
pin that inner model; search only the threshold".

## 2. Prototype (time-boxed, throwaway)

A throwaway script (not committed; reproduced under
`/home/mehdi/.hermes/profiles/coder/cache/scratch/proto_construct.py`) implemented
the smallest resolver that covers the proposed grammar:

```json
"construct": {
  "sklego.meta.thresholder.Thresholder": {
    "model": {"fqn": "sklearn.linear_model.LogisticRegression",
              "params": {"C": 1.0, "max_iter": 400}}
  }
}
```

Grammar: a value is an object spec (`{"fqn": …, "params": {…}}`, recursively
resolved), a list of values, or a scalar. Measured:

| Measurement | Result |
|---|---|
| Resolver source (executable lines, no comments) | **19** |
| `Thresholder(model=LogisticRegression(C=1, max_iter=400), threshold=0.7)` constructed | yes |
| `is_classifier(...)` | **True** (so AML's final-estimator rule already accepts it) |
| 3-fold CV `accuracy` on `make_classification(200×6)` | `[0.910, 0.910, 0.924]` |
| `predict` after refit | one prediction per row |
| Nested level exercised | one level (meta-estimator → estimator); lists/scalars resolved |

The resolver is small; the cost is not the resolver but the **public spec
language** and the surfaces that must preserve it. The full diff was estimated
from the call sites:

| Surface | Change | Est. production lines |
|---|---|---|
| `SKSurrogate/aml.py` | `constructor_kwargs` parameter, resolver helper, pass the FQN into `_new_estimator` (6 call sites), reject a constructor key that is also a search axis | ~45 |
| `api/training.py` | `"construct"` directive extraction, validation (known FQNs, no overlap with `params`), run-record copy | ~40 |
| `api/routers/experiments.py` | one reserved-key arm in `SearchSpace` / `_dump_config` | ~5 |
| `webui/src/lib/searchspace.ts` | preserve the block verbatim + a read-only display (like an unknown FQN); no editor widgets | ~20 |
| `scripts/audit_component_catalog.py` | resolve the row's constructor template before the fit probe | ~30 |
| tests | resolver unit tests, one AML search, catalog row, bundle round-trip | ~120 (test code) |
| **Production total** | | **~140** |

That sits just under the plan's 150-line stop line **for the resolver plus
integration**, with the UI deliberately at read-only. It is a go only if the
scope stays one family.

## 3. Decision

**GO — one family (`Thresholder`), grammar limited to
`{fqn, params}` / list / scalar, constructor keys pinned, no column-name
resolution in v1.**

Constraints, in order of importance:

1. **Constructor keys are pinned, never searchable.** A key that appears in both
   `"construct".<fqn>` and `"params".<the same parameter>` is a 400: sampling a
   parameter that also configures the inner object yields a pipeline whose
   identity depends on a hyperparameter draw, which the bundle's lineage cannot
   describe.
2. **No UI editing surface.** Visual mode renders the block read-only (a small
   `<pre>` like the unknown-FQN card); Raw mode edits it. The plan's stop line
   is "no UI beyond a read-only block" and adding per-key widgets would blow it.
3. **No column-name values in v1.** `Thresholder` does not need them. A family
   that needs `columns=[…]` (e.g. `ColumnDropper`) is a separate decision: column
   names must be validated against the task schema, which is a data-contract
   question, not a parser feature.
4. **One more family is not free.** Adding the next constructor-arg family
   re-opens the audit template, the catalog row and the docs. Treat each as its
   own phase, not as "the directive now supports it".

If the owner does not want to carry `"construct"` as public API forever, the
fallback is the plan's option B or "won't do": document `Thresholder` (and every
constructor-arg component) as *not catalogued, use Raw JSON / your own code*.
The measured evidence says that would leave a genuinely useful, common request
(a tuned decision threshold) without a curated row; it is a defensible choice if
the spec language is the objection.

## 4. Implementation sketch (next phase, if GO)

1. `AML.__init__(..., constructor_kwargs: dict[str, dict] | None = None)`;
   `_new_estimator(estimator_class, fqn=None)` looks up `constructor_kwargs[fqn]`,
   resolves it with the 19-line resolver, and calls `cls(**resolved)`. Seeding
   (`random_state`) still applies to the outer object only; the inner model's
   seed is the user's pin.
2. `split_construct_directive(config)` in `api/training.py` mirrors
   `split_frame_directive`: unknown values/FQNs and parameter overlaps are 400
   before a job is created; the directive is echoed into the run record.
3. Catalog: a `Thresholder` estimator row with `params={"threshold": {real,
   0.05…0.95}}` and a `constructor_template` (used by the audit, not sent to the
   browser — or sent as documentation only). The row's `description` states that
   the inner model must be pinned in `"construct"`.
4. Audit: `audit_row` resolves `constructor_template` before instantiating; a row
   whose template is absent and whose constructor requires arguments still fails.
5. Tests: resolver nesting/list/scalar, 400 on overlap, an AML search whose best
   pipeline starts with `Thresholder` and whose `threshold` moved, and a
   save/load round-trip that unpickles the nested estimator and predicts.

## 5. Exit criteria

- `Thresholder` selectable in the catalog, inner model pinned through
  `"construct"`, `threshold` searchable, and a finite fold score on a binary
  target.
- `scripts/audit_component_catalog.py` passes the row with its constructor block
  resolved (not skipped), and the unknown-parameter/boolean guards still fire.
- A saved bundle reloads with the nested estimator intact and predicts through
  the normal `predict_batch` path.
- No `"construct"` key means no behaviour change (the frozen default path).

## 6. What this ADR deliberately does not decide

- mlxtend ensembles: they need constructor args **and** `random_seed` seeding;
  this ADR only unblocks the construction half. The seeding half is a separate
  engine change, so mlxtend stays out of the catalog either way.
- Fairness thresholds / sensitive columns (D4): a data-contract change.
- Group splitters (D5) and time-series transformers (3c): different surfaces.
