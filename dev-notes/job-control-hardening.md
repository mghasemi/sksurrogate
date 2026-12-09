# Job control hardening — safe Stop and per-candidate timeouts

**Status:** implemented on `feat/tfm-foundation-models` (2026-12-09).
**Scope:** P1 (process isolation + cancel grace), P2 (per-candidate fit
timeout), P3 (scale-sensitivity guard). The release cut and tracker sync remain
in `component-libraries-next-plan.md`.

## 1. Symptom

A `galaxy3` experiment (`RandomForest → PCA → SVC`, 10,000 rows × 10 usable
features) ran for **12 h** on one CPU. The job record said `running`, the
heartbeat was fresh, and clicking Stop changed `stop_requested_at` but the job
did not exit. A second job was in the same state.

## 2. Root cause

Two independent facts:

1. **The candidate was numerically pathological.** The custom search space had
   no scaler. `Balance` and `EstimatedSalary` span \(10^5\), so
   `SVC(gamma="scale")` gets \(\gamma \approx 1/(n\cdot\operatorname{Var}(X))
   \approx 10^{-10}\): an almost constant kernel and an ill-conditioned QP. The
   measured contrast on the same file:

   | pipeline | result |
   |---|---|
   | `StandardScaler → SVC(C=5, gamma="scale")` | **0.50 s** |
   | `SVC(C=5, gamma="scale")`, raw features, `max_iter=1000` | 0.20 s, **non-convergent** (`ConvergenceWarning`) |
   | same, default `max_iter=-1` | 12 h, no return |

   Presets prepend `FoldLocalDataPreprocessor(scale_numeric=True)`
   (`SKSurrogate/aml.py:1654`); a *custom* search space does not.

2. **Stop was cooperative and the job ran in a thread.** A Python thread cannot
   be interrupted inside a C extension. `stop_check` is only observed between
   candidate evaluations (`SKSurrogate/structsearch.py:972`), so the job stayed
   inside `BaseLibSVM._dense_fit` (confirmed with `py-spy`) and ignored the
   request. The 1 h `deadline_s` was also advisory: it is enforced only under
   `SKSURROGATE_JOB_ISOLATION=process`, and the dev container used the
   `thread` default.

## 3. Fix

### P1 — process isolation is the deployed default

* `api/config.py`: `process` when `SKSURROGATE_MODE` is `dev` or `prod`;
  `thread` remains the embedded/test fallback. `SKSURROGATE_JOB_ISOLATION`
  still overrides.
* `docker-compose.yml` dev service spells out `process` and
  `SKSURROGATE_JOB_CANCEL_GRACE_S=2` for reviewability.
* `api/isolation.py`: `cancel_grace_s` is separate from the pause/deadline
  grace. At expiry the parent sends `SIGTERM` to the child's process group,
  waits one second, then `SIGKILL`s it; the joblib/loky workers are in that
  group and die with it.
* `api/job_runner.py`: `prctl(PR_SET_PDEATHSIG, SIGKILL)` on Linux so an API
  crash cannot orphan the child.
* Job records already carry `isolation`; a thread-isolated job is now an
  explicit, visible fallback rather than the deployed default.

Verification: `run_isolated` with a job that sleeps 600 s and ignores the
control object, `stop_mode="cancel"`, `cancel_grace_s=0.5` → `status=stopped`,
`killed=True`, `runner_exit=-9`, **1.01 s**. The API path
(`POST /api/jobs/{id}/stop`, `{"mode":"cancel"}`) kills a hung child and records
`cancelled` in about `cancel_grace + poll + 1 s`.

### P2 — per-candidate fit timeout

* `SurrogateRandomCV(fit_timeout=...)` passes `timeout=` to the `Parallel`
  batch of CV fits (`SKSurrogate/structsearch.py:1988`). On expiry joblib
  raises `TimeoutError`, terminates its workers, the candidate is recorded as
  `timed_out` with `failure_type="CandidateTimeout"`, and the search continues.
* The cap is `min(fit_timeout, remaining search budget)` when a `time_limit` is
  set. The job-level deadline remains the backstop.
* `AML(fit_timeout=...)` and both `fit_experiment_bundle` /
  `fit_pipeline_bundle` plumb it through. The API requests default
  `fit_timeout_s=300`; `0`/`None` disables it; the field travels in
  `resume.request` so a resumed run keeps the cap.
* If the effective CPU count is 1, the engine uses two workers when a cap is
  active: joblib's sequential backend silently ignores `timeout`.

Verification: `tests/test_fit_timeout.py` uses a classifier that sleeps 2 s per
fold with `fit_timeout=0.3`; two candidates time out, the search returns with
`status="timed_out"` records and no orphan workers.

### P3 — make the pathological candidate visible

* `requires_scaling: true` on `sklearn.svm.SVC` and `sklearn.svm.SVR` in
  `api/experiment_catalog.py`; descriptions name the custom-space gap.
* `webui/src/components/SearchSpaceEditor.tsx` warns on the card when a
  scale-sensitive estimator has no scaler before it.
* `StandardScaler`'s description states that presets scale per fold and custom
  spaces must add it explicitly.

## 4. Configuration

| Variable / field | Default | Meaning |
|---|---|---|
| `SKSURROGATE_JOB_ISOLATION` | `process` (mode `dev`/`prod`), `thread` otherwise | child-process execution; required for a hard kill |
| `SKSURROGATE_JOB_CANCEL_GRACE_S` | `2` | seconds before a cancelled child's process group is killed |
| `SKSURROGATE_JOB_STOP_GRACE_S` | `20` | seconds a pause/deadline gets to checkpoint |
| `SKSURROGATE_JOB_TIMEOUT_S` | `3600` | hard job deadline (process mode) |
| `fit_timeout_s` (request) | `300` | per-candidate CV batch cap; `0` disables |

## 5. Open / follow-up

* The Experiments → Run settings form now exposes **Per-fit timeout (s)** next to
  **Time budget (s) — whole run**; the API still defaults `fit_timeout_s=300`
  for clients that omit it, and `0`/blank disables the cap.
* The interrupt still cannot reach inside a single C call; the process boundary
  is the mechanism. A future per-fit sandbox could let the search keep more of
  the job, but the current cap (P2) already bounds the wasted work.
* Performance expectation: on this dataset the scaled SVC is 0.5 s; a custom
  space that takes minutes per candidate is a sign of missing preprocessing,
  not of a need for a larger timeout.
