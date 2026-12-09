=====================================
Step-by-Step Web UI User Manual
=====================================

For a complete worked example on a real dataset, with screenshots and the
matching REST and Python calls for every step, see :doc:`walkthrough`.

This manual walks through a typical SKSurrogate workflow in the web UI:
register data, inspect features, search and evaluate models, package and
approve a model, run inference, and monitor its behavior. Each screen is tied
to the corresponding SKSurrogate library feature so you can move between the
UI and Python/API workflows.

The screenshots use a disposable ``manual-demo`` task and the sample CSV files
linked below. They illustrate the interface; your task names, model versions,
metrics, and available actions will differ.

.. contents:: In this manual
   :local:
   :depth: 2

Before you start
================

The control-plane API and web UI are optional applications run from a source
checkout. They are separate from using ``SKSurrogate`` as a Python library.
Follow :doc:`controlplane` for dependency installation, service startup, API
keys, CORS, and storage configuration. In brief:

* **Signing in.** When the server enforces authentication
  (``SKSURROGATE_REQUIRE_AUTH`` and an account, or a shared
  ``SKSURROGATE_API_KEY``), the UI shows a sign-in screen instead of the app and
  no page loads until you authenticate. The first administrator is created with
  ``python -m api.auth_cli create-admin --username <you>`` or the one-shot
  ``SKSURROGATE_ADMIN_USERNAME``/``SKSURROGATE_ADMIN_PASSWORD`` variables. With
  neither switch set the deployment is open and single-user, and no sign-in is
  asked for. Accounts, roles and sharing are described in
  :doc:`auth-and-sharing`.

1. From the repository root, install the API dependencies and start the API:

   .. code-block:: console

      python -m pip install -r requirements.txt
      uvicorn api.main:app --reload --host 127.0.0.1 --port 8013

2. In another terminal, start the web UI:

   .. code-block:: console

      cd webui
      npm ci
      npm run dev

3. Open the local URL printed by Vite. The UI's development server proxies
   ``/api`` requests and job WebSockets to port ``8013`` by default.

Alternatively, run everything with Docker (see :doc:`controlplane`):

.. code-block:: console

   docker compose --profile prod up --build -d   # UI and API on http://localhost:8013
   docker compose --profile dev up --build       # hot reload; UI on http://localhost:5174

The production image serves the built UI and the API from one port, runs as a
non-root user, reports health at ``/api/health``, and keeps data in the named
volume ``sksurrogate-data`` (``/data``). Set ``SKSURROGATE_API_KEY`` for any
non-local deployment. Optional Python packages can be added at build time with
``--build-arg EXTRAS="pkg1 pkg2"`` (for example ``EXTRAS="httpx mcp"`` to make
the ``sksurrogate-mcp`` console script usable inside the image, or
``EXTRAS="tabicl"`` to add the foundation-model rows — a multi-GB ``torch``
install).

.. note::

   The API serves the **built** single-page app from ``webui/dist`` (override
   with ``SKSURROGATE_WEBUI_DIST``), not the TypeScript sources. If you run the
   API process directly and change anything under ``webui/src``, rebuild the
   bundle first — ``cd webui && npm run build`` — then hard-refresh the browser;
   otherwise the page keeps rendering the previous build. The ``dev`` compose
   profile runs Vite instead, which compiles the sources on the fly and needs
   no build step.

For a local walkthrough, download the
:download:`training CSV <ui-manual-example.csv>` and the separate
:download:`validation CSV <ui-manual-validation.csv>`. They are small,
synthetic examples for interface practice, not meaningful model benchmarks.

.. warning::

   The API is open when ``SKSURROGATE_API_KEY`` is unset — the server logs a
   startup warning whenever it starts that way. Do not expose a keyless service
   to an untrusted network; for deployments whose port may be published, set
   ``SKSURROGATE_REQUIRE_AUTH`` so the API refuses to start without a key. If
   you enable a key, enter it on **Settings / Audit**, which reports when the
   server requires one and when a stored key is rejected. The UI stores the
   API base URL and key in this browser's local storage; use a trusted browser
   profile.

The workflow at a glance
========================

The UI is organized around a task, which groups data, runs, bundles, registry
history, inference records, and monitoring. The usual flow is:

``Task → Datasets → Data Preprocessing → Feature Analysis → Experiments →
Ensembles → Evaluation → Explain → Model Bundles → Quality Gates → Registry &
Deployment → Inference → Monitoring → Retraining``

The sidebar groups pages by stage (Data, Model, Release, Operate). **Projects**
groups the datasets, bundles and jobs of one investigation and shows which
stages are done; **Experiment Design** plans physical or simulated experiments
before any data exists. A "Getting started" card on the Dashboard walks a first
run.

You can also train a baseline directly under **Model Bundles**, skip optional
feature analysis, or use the API and Python package independently of the UI.
Long-running sensitivity, experiment, nested-CV, and retraining operations
appear in **Jobs**.

**Time-series tasks.** A task whose dataset declares a temporal structure
(:doc:`forecasting`) gains four UI surfaces, all opt-in: the **Temporal
structure** card under Datasets (declaration, validation report and a
splitter picker restricted to order-respecting splitters), a
**Rolling-origin backtest** card under Evaluation (per-horizon errors, naive
baselines scored on the same origins, and a forecast-vs-actual fan chart),
a temporal summary in Experiments' run settings, and a **Forecast console**
under Inference that serves multi-step forecasts from pasted history. Nothing
changes for tabular tasks, except that Evaluation states where the backtest
card would be that a backtest needs a declared time column — a tabular task is
evaluated with Nested CV and Diagnostic curves instead (the API answers the
same request with 400).

1. Open the Dashboard and select a task
---------------------------------------

The **Dashboard** summarizes API health, background jobs, monitoring alerts,
and links to the main pipeline stages. Use the **Task** picker in the top bar
to select an existing task or choose **+ Add new task…** and enter a short,
stable name such as ``customer-churn``. The new name is held in the browser
until you create task data or run a task operation. The top bar also carries
the live indicators: a job pill while searches or jobs are queued/running, a
``Serving <version> · <task>`` pill while the system is serving a model (see
step 9), and the API connection state.

.. figure:: images/ui-dashboard.png
   :alt: SKSurrogate Dashboard with task selector and pipeline stage links
   :width: 100%

   Dashboard overview. The task picker is shared across task-specific pages.

The task name is the common identifier used by ``mltrack``, model bundles,
registry aliases, and monitoring records. Choose the right task before
uploading data or launching work; use a different task when the data or model
lifecycle should be kept separate.

2. Register and validate datasets
---------------------------------

Open **Datasets**. For each CSV partition:

1. Set **Partition** to ``train``, ``validation``, or ``test`` (or another
   descriptive partition name).
2. Drop the CSV into the upload area or click it to browse. Uploads above
   ``SKSURROGATE_MAX_UPLOAD_MB`` (default 256 MB) are refused with 413 while
   streaming, before the file is buffered or parsed; raise the variable on the
   API process for a larger dataset.
3. Click **Inspect CSV**. This previews the row count, columns, inferred data
   types, possible target columns, and a bounded PII-like value-pattern and
   sensitive-column scan. The scan reports pattern counts only; it does not
   expose matched cell contents. Inspection does not commit the file.
4. Choose the **Target column**. Review the detected type of every column and
   change any incorrect type before committing. If a column must not participate
   in modeling — an identifier, a leaky field, a free-text note — set its type to
   **ignore (exclude from work)**. The column is still stored (so it can be
   restored later) but is dropped from every downstream experiment and analysis.
   The target column cannot be ignored. If appropriate, enable
   **Binarize / ordinal-encode target labels** to encode target categories.

   A date column read from a CSV is **text**. Unless you type it as
   ``datetime64`` (or ignore it), a tabular model treats it as a category and
   one-hot encodes it — one column per distinct timestamp, which is noise. Typing
   it ``datetime64`` stores the declaration with the dataset (the CSV itself cannot
   carry a dtype) and the column is cast back to a datetime dtype whenever the
   partition is loaded; the model then receives **seconds since the first training
   observation**, not raw seconds since 1970. The centring matters: an uncentred
   epoch-seconds feature makes ``[1, x]`` ill-conditioned (condition number around
   :math:`10^{11}`), inflates coefficient variance, and leaves L2 penalties applied
   to a :math:`10^{-6}`-scale slope effectively inert. For a forecasting task the time column
   is handled by the temporal contract instead (it becomes an axis and the inputs
   are generated lag/rolling/calendar features).
5. Click **Commit dataset**. The API registers the partition and schema,
   calculates a dataset fingerprint, and stores the CSV under the task.

Once registered, the target column is not locked. The **Task definition** card
shows the three axes of the task together:

* **Target** — what you predict, with a **Change** control: re-point which column
  downstream analysis predicts (experiments, feature analysis, correlations, EDA,
  target statistics) without re-uploading the CSV. The stored partitions, schema
  and fingerprint are untouched — the change is metadata-only and reversible —
  and the Pearson/variance feature weights are reseeded against the new target.
  The new target must be an existing column and cannot currently be ignored.
  Re-pointing the target also re-derives the problem type (an override does not
  survive a target change).
* **Learning problem** — ``regression`` or ``classification``. It is inferred from
  the target (boolean, non-numeric, or an integer 0/1 column → classification;
  other numeric columns → regression), stored with the task, and then read by
  every screen instead of being re-guessed: Quick start defaults its preset from
  it, the baseline route picks a matching estimator and refuses a mismatched one,
  and delayed-label monitoring uses the matching metrics. **Change** overrides the
  inference (the card then says “set by you”); **Reset to inferred** drops the
  override. A temporal task is pinned to regression — a forecast is scored with
  MAE/RMSE/MASE, never with accuracy.

  **There is deliberately no “time series” option here.** Time structure is a
  second axis, not a third learning problem: a forecasting task is a regression
  problem whose rows are *not* independent. The card therefore shows the two
  together — for a temporal task, the badge reads ``regression`` with a
  ``temporal`` chip, and the note states that it is scored by a rolling-origin
  backtest; for a tabular task it says time structure is a separate axis and
  offers **Declare time structure**, which jumps to the temporal card.
* **Time structure** — ``none`` for an i.i.d. task, or ``temporal`` once a time
  column is declared in the **Temporal structure** card below (see
  :doc:`forecasting`). Time structure is a separate axis, not a third problem
  type. The temporal card also takes **Time format** (a ``strptime`` pattern, for
  day-first or otherwise ambiguous text) and **Start date** — the timestamp of the
  first row — for period labels such as ``1-Jan`` that carry no year; the Start date
  requires a Frequency, and the axis is then built from it instead of from the
  labels.

Before this declaration existed, the problem type was never stored: the Quick
start preset defaulted to classification, and other screens inferred a family
from whichever estimator happened to be fitted. A regression task's first
experiment could therefore be a classification search. The declaration removes
that ambiguity; tasks registered earlier fall back to the inferred value.

Use the same target and compatible feature columns across partitions. For the
tutorial, register the training file as ``train`` and the second file as
``validation``. In a real workflow, keep validation data separate from
training data; do not use a copy of the training rows as a holdout.

If the task already has a registered schema, **Validate upload** checks a new
CSV against it before you commit. The Python tracking layer is
``SKSurrogate.mltrace.mltrack``: ``register_data`` records dataset metadata,
``validate_data`` checks training data, and ``validate_prediction_data``
checks inference inputs. The checks catch column, order, dtype, and category
differences; use the explicit compatibility options in the Python API only
when a relaxed contract is intended.

.. figure:: images/ui-datasets.png
   :alt: Dataset page with CSV upload and saved cross-validation settings
   :width: 100%

   Dataset registration and the task-level cross-validation settings.

After registration, review **Registered metadata** for the target, effective
feature count, ignored columns, fingerprint, and partitions. An **ignore** choice
made at upload is listed there and can be changed at any time from **Column
generation types** in the **Synthetic data** card: choosing **ignore (exclude
from experiments)** persists a dataset-level exclusion, and choosing a real type
restores the column. Excluded columns are dropped from experiments, pipeline
optimization, baselines, sensitivity and correlation analysis, dataset profiles,
nested CV, diagnostic curves, monitoring drift and synthetic generation; existing
model bundles keep the schema they were trained with, so retrain after changing
the ignore list. Use **Target statistics** to inspect the target distribution.
The optional **Synthetic data** card can generate a downloadable sample from a
registered partition; choose the row count, source partition, marginal or joint
distribution, and a generation type for each column. Synthetic output is a
generated file, not a replacement for the registered source dataset.

.. figure:: images/ui-ignored-columns.png
   :alt: Column generation types with one column marked ignore
   :width: 100%

   Marking a column ignored in the Column generation types table. The choice is
   stored with the dataset and applied to every downstream analysis.

Choose **Cross-validation partitioning** deliberately. The selected splitter
and its parameters are stored for the task and reused by downstream
cross-validation. For classification, use a stratified splitter when class
balance matters; for grouped or time-ordered observations, select a splitter
that preserves that structure rather than randomly mixing related or future
observations across folds.

Data page: profile, diagnostics and transformations
---------------------------------------------------

Open **Data Preprocessing** and choose the stored partition. A task-context
banner sits above the tabs and states the task's problem type and time
structure: for a temporal task it explains that the stored partition is only the
time axis and the label and that the model's inputs (lags, rolling windows,
calendar fields) are *generated*, so the cards below describe the raw history
rather than the design matrix. The page is organised in six tabs, and the active
tab is kept in the URL (``?tab=quality``), so a view survives a reload and can
be linked. Only the active tab's cards are loaded, so the partition-drift
comparison runs when that tab is opened rather than on every visit.

**Overview** — the partition picker, the per-column missing-data table (detected
and implied types, missing counts and percentages, complete-row share, numeric
quantiles or top categories), a data-quality card (duplicate rows/features,
constant and all-missing columns, observed missingness patterns) and the row
preview with missing cells rendered as “—”.

.. figure:: images/ui-preprocessing.png
   :alt: Data Preprocessing page with the six-tab bar and the Overview tab
   :width: 100%

   The tab bar with **Overview** active: missing-data profile, data-quality flags
   and the row preview. Transformations live under **Transform**.

**Distributions** — one row per active feature. Numeric columns get a rail
spanning min → q25 → median → q75 → max with the IQR outlier count; categorical
columns get their most frequent levels as bars. The card states when the profile
was computed on a row sample. **Target analysis** reports exact class counts over
the full partition with the minority share, imbalance ratio and the fold count
stratified k-fold can actually reach (a class that occurs once blocks
stratification); regression targets show shape statistics (skewness, excess
kurtosis, IQR outlier rate) and a two-valued 0/1 column is labelled
classification-shaped rather than treated as a regression target.

.. figure:: images/preprocessing-eda.png
   :alt: Distributions, target analysis, association heatmap and collinearity cards
   :width: 100%

   Distribution rails, exact target composition, association heatmap and VIF
   table for a registered partition; every card states its sampling scope.

**Relationships** — **Associations** ranks the target association of each
feature, naming its statistic (Pearson, correlation ratio or Cramér's V), and
draws a Pearson-only heatmap of numeric feature pairs plus a collapsible
Spearman/Kendall table. **Collinearity** adds variance inflation factors and the
design-matrix condition number with a reading per row. **Effect sizes between
groups** compares the largest target classes with Cohen's *d* and Cliff's δ and
percentile bootstrap intervals, labelled as uncorrected per-comparison intervals;
a numeric target says so instead of inventing classes. These are descriptive
diagnostics: the page never removes a column automatically.

**Quality & missingness** — **Data-quality flags** list identifier-like columns
(high distinct ratio or an id/name hint; continuous measurements are not
flagged), high-cardinality text columns, quasi-constant columns, near-duplicate
features (identical, equal after rounding, or ``|r| ≥ 0.999``), leakage hints
(near-perfect target association, a feature constant inside a class, disjoint
class ranges) and duplicate feature rows carrying conflicting labels, plus IQR
and MAD outlier counts per numeric column. **Missing-data mechanism** shows
missing-versus-observed mean shifts and missingness-indicator correlations with
**Little's MCAR test** (statistic, degrees of freedom, p-value); when the test is
not identifiable the card says why (no missing values, fewer than two columns
with missingness, too few rows) instead of printing a number. **Type audit**
reports numeric-looking text, mixed-type columns, boolean and date-like text,
whitespace and case-only level variants with example values.
**Formal tests (Anderson–Darling)** print the statistic, the tabulated critical
value at α = 0.05, the verdict and the caveat that a rejection at large *n* can be
trivial; the p-value is omitted on this path because SciPy's interpolated p is
capped at 0.15 and would read as a real number.

.. figure:: images/preprocessing-flags.png
   :alt: Data-quality flags, missing-data mechanism and type audit cards
   :width: 100%

   Flags, Little's MCAR statistic and dtype/value mismatches; every entry names
   its column and no flag removes anything automatically.

**Stability & drift** — **Summary stability** recomputes each summary on two
disjoint random halves and expresses the difference as a fraction of the
column's IQR, with the effective sample size; **Download EDA report (Markdown)**
renders the whole page as a reproducible file whose sections repeat their
sampling scope. **Partition drift** compares this partition with another stored
partition: two-sample KS and PSI per numeric feature (PSI ≥ 0.2 is badged),
chi-square homogeneity, Cramér's V and total variation per categorical feature;
columns with more than 50 levels skip the test.

.. figure:: images/preprocessing-tier3.png
   :alt: Formal tests, effect sizes, partition drift and summary stability
   :width: 100%

   Anderson–Darling verdicts, bootstrap effect sizes by target class, KS/PSI
   drift against a holdout partition, and IQR-scaled half-sample stability.

In **Stability & drift**, the summary stability card can download the selected
partition's EDA report as Markdown, a branded PDF, or a ZIP containing the
LaTeX source, vector figures and style assets. The PDF uses formatted tables,
formulas and plots of missingness, target classes and numeric feature quantiles
when available. Missingness and class counts cover the full partition; numeric
profiles use the bounded sample. Figure captions identify display limits. The
associations section includes separate feature-target heatmaps by statistic
and a Pearson feature-correlation heatmap when available; these describe
association, not importance or sensitivity. It also includes the latest
completed sensitivity heatmap for the same partition, dataset fingerprint and
active features, with job and sampling provenance. Run sensitivity on the
**Feature analysis** page first; if no matching job exists, the report says so
rather than starting a new analysis. Sensitivity describes a surrogate's
response to generated inputs and is not causal. The report retains the
Markdown table limits and sampling caveats; it does not
include the separate partition-drift comparison. Each download recomputes the
report. PDF generation requires LuaLaTeX and the style's fonts and packages;
the Docker images include these. The source ZIP includes build instructions.
The Docker font set substitutes Fira Code and Latin Modern Math when Fira Mono
and Libertinus Math are unavailable.
PDF text extraction may split words in headings set in Inter Display, although
the rendered headings are unaffected.
Downloaded reports may contain dataset-derived information.

**Transform** — the write paths. Pick an imputation method — drop rows, mean,
median, most frequent, constant, K-nearest neighbours or iterative/MICE — and the
columns to fill (the target is never imputed, and ignored columns are not
offered). Use **Preview imputation** to compare before/after missing counts,
distribution shift and the number of imputed cells without writing anything.
**Save as new partition** writes the result under a new partition name (for
example ``train_imputed``), records the imputation recipe in the task metadata
and registers the CSV as a lineage artifact. The source partition is never
modified, and a name that already exists is rejected. **Duplicate rows** counts
exact duplicate feature rows, flags groups whose target values disagree
(contradictory labels or cross-split leakage), and states the consequences before
removal: sample size change, target balance shift, numeric mean shifts and the
optimistic cross-validation risk when identical rows straddle folds. **Preview
removal** recomputes the impact; **Save deduplicated partition** writes a new
partition with first/last-occurrence choice. **Categorical encoding preview**
shows the exact matrix the model pipeline builds: numeric passthrough with median
imputation, one-hot categories with an explicit “__MISSING__” level and
unseen-category tolerance, datetime → epoch seconds, and per-column TF-IDF for
declared text columns; it reports each column's detected kind, cardinality,
output feature count and encoded names, plus the first encoded rows. The encoding
is learned per training fold during cross-validation, so vocabularies can differ
between folds. **Outlier clipping / winsorizing** offers IQR fences (Tukey
multiplier), quantile winsorizing and z-score clipping: select numeric columns,
preview the bounds, how many values each tail moves, and the before/after mean
and standard deviation, then save a new partition. The target and ignored columns
are refused, and non-numeric selections are rejected.

Materialized imputation is a deliberate transformation of the data: experiments
and cross-validation continue to use fold-local imputation on the original
partition, so evaluate models on the original data unless you intentionally
select the derived partition afterwards.

Experiment Design (external experiments)
----------------------------------------

**Experiment Design** is for design of experiments, not model selection. Use it
when a run is expensive or slow (a physical experiment, an instrument
calibration, a simulation sweep) and you must decide which input combination to
measure next. Model and hyperparameter search on a registered dataset belongs to
**Experiments** instead.

The page walks through three steps:

1. **Variables** — list the continuous inputs you control with their safe
   ``low``/``high`` bounds. With a task selected, the *Use ranges from the
   current dataset* card lists its numeric feature columns (target and ignored
   columns excluded, constant columns omitted) with observed minima/maxima;
   select columns and import them as variables. Observed ranges describe the
   data you already have — widen or tighten them using domain knowledge before
   extrapolating.
2. **Initial plan** — generate a space-filling Latin-hypercube design of the
   requested size, download it as CSV, and run those points.
3. **Suggest the next experiment** — paste one row per completed run as
   ``input1, …, measured_result``. The surrogate proposes the point with the
   lowest lower confidence bound, so the result is **minimized**: negate metrics
   where larger is better. At least two runs are required; repeat after each
   measurement.

The page only proposes points — it does not execute experiments or read
results from the dataset automatically. It supports finite continuous boxes and
a single scalar objective; categorical factors, constraints, noise models and
multi-objective goals are not yet supported, and you remain responsible for
physical, ethical and operational constraints.

3. Inspect and reduce features (optional)
-----------------------------------------

Open **Feature Analysis** after registering a training partition.

* **Input sensitivity** measures how the fitted surrogate responds over
  generated independent feature ranges using Sobol, Morris, or delta-moment
  methods. Choose the method, number of top features, and training partition,
  then click **Run sensitivity analysis**. This runs as a background job.
  Correlated and categorical inputs may produce unrealistic perturbations;
  these indices are not observed feature associations or causal effects.
* **Correlation pruning** applies a threshold to the absolute pairwise
  correlation between features. It reports which features would be kept or
  dropped; it does not silently rewrite the registered CSV.
* **Heatmaps** show sensitivity ranking, Pearson correlation, or feature
  weights. Weight values can come from stored ``mltrack.feature_weights`` data
  or be computed from target correlation and feature variance when appropriate.
* **Consensus top features** summarizes how often each feature appears in the
  top-ranked sets stored for the task.

These views complement **Explain**, which reports permutation importance,
partial-dependence profiles, accumulated local effects, and exact row-level
explanations for a selected fitted bundle. Pearson feature
correlation describes observed pairwise association; target correlation is a
marginal data association; input-sensitivity indices describe a fitted
surrogate over generated ranges; permutation importance measures score change
under feature shuffling. The methods have different targets, perturbations,
reference data, and scales, so they need not agree and their raw values should
not be treated as one combined ranking. Use the links between Feature Analysis
and Explain to review their interpretations together.

These correspond to ``SKSurrogate.sensapprx.SensAprx``,
``CorrelationThreshold``, and the feature-analysis methods on
``SKSurrogate.mltrace.mltrack`` (including ``heatmap`` and ``top_features``).
Use these analyses to guide a smaller experiment search space or domain
review. Correlations describe observed feature association; sensitivity
indices describe surrogate responses to generated inputs. Neither is causal
evidence.

.. figure:: images/ui-features.png
   :alt: Feature Analysis page showing sensitivity and correlation controls
   :width: 100%

   Feature ranking and correlation tools for the selected task.

4. Search model pipelines
-------------------------

Open **Experiments**. The **Quick start** tab needs no search space: choose
*Classification* or *Regression*, a budget (Fast, Balanced, Thorough), and a
scoring metric (a sensible default is preselected), then click **Find best
model**. It runs a bounded random-forest / extra-trees search through
``AML(preset=...)`` with the surrogate strategy. Use the **Advanced** tab for
full control, described next.

A **Pre-flight checks** card sits above the tabs and lists what is about to
distort the run: identifier-like columns that are still modeled, duplicate
feature rows carrying conflicting labels, class imbalance, heavily missing
columns, strong skew, and a small complete-case sample. The card is **advisory
only** — the submit buttons stay enabled and the experiment runs; it exists so a
score is never read without its data caveats. Its findings come from the same
``GET /api/datasets/{task}/preflight`` route that the Data page diagnostics use,
and it names the columns it is talking about.

.. figure:: images/experiments-preflight.png
   :alt: Experiments page with the advisory pre-flight checks card
   :width: 100%

   Pre-flight warnings for the selected task; warnings and hints are listed in
   severity order and the run is never blocked.

In **Advanced**, the search space is edited visually — no hand-written JSON
required. An untouched editor opens on the task's workhorses for its problem
type (Random Forest, XGBoost and LightGBM, marked ★ in the library), and any
edit customises it from there; “Reset to <problem type> defaults” re-applies
the server's classic Random Forest → Extra Trees preset at any time. The card
has two sub-tabs:

* **Visual** — a component library beside one card per chosen component. The
  library is server-curated and filtered by the declared problem type: its
  estimators, resamplers (classification only), and transformers shared by
  both; each row's Add button flips to *Added ✓*. On a component card, numeric
  hyperparameters get low/high range inputs, categorical ones get toggleable
  value chips, and every parameter has a **range ⇄ pinned** switch that fixes
  it to a single value instead of a range. Below the cards, **Forbidden rules**
  rows list the ``[parameter, value]`` pairs the search must avoid (**Add
  forbidden rule** adds one), and the **Stacking (out-of-fold StackingEstimator
  wrappers)** checkbox inserts the stacking directive — a configuration
  directive, not a pipeline step. Stacking is **off unless the directive says
  otherwise**: a search space without it fits every pipeline step independently.
  Tick the box to wrap intermediate estimators in out-of-fold res/probs/decision
  features; the hint under it prints the multiplier (``1 + cv × enabled kinds``,
  up to 16× a plain fit per stacked step). A summary line counts components, free
  parameters and pins; the maximum number of components per generated pipeline
  is set in Run settings → Max pipeline length. If the underlying JSON has
  errors, the Visual tab says so and points to the Raw tab. Scale-sensitive
  estimators (``SVC``, ``SVR``) are flagged: if no ``StandardScaler`` (or
  another scaler) precedes one, its card warns that a custom search space does
  not scale numerics automatically and that an unscaled SVC can run for hours.
  Presets add the fold-local scaler themselves.
* **Raw** — the same document as editable JSON: keys are fully-qualified
  estimator class names and values map hyperparameters to real / integer /
  categorical specs (the card's subtitle states this contract). It is where
  power users keep control — top-level ``forbidden`` rules, conditional
  parameters with per-param ``depends_on`` (preserved verbatim through Visual
  round-trips; edit them here), pinned scalars, FQNs outside the curated
  library, which render read-only in Visual mode, and the reserved ``stacking``
  and ``frame`` directives. Switching sub-tabs is lossless in both directions.

**Foundation-model components (TabICL).** With the ``[tabicl]`` extra installed,
the library carries two more estimators: ``tabicl.TabICLClassifier``
(classification) and ``tabicl.TabICLRegressor`` (regression). Both are
in-context foundation models — they predict a new table in one forward pass
rather than fitting parameters — and both are unstarred, so no preset and no
first-open editor selects them. Treat them as a deliberate choice for
small-to-medium tables: the vendor's guidance is best from ~300 to 100,000
training rows and up to 2,000 features, pretrained on 300–48K rows and 2–100
columns, with quality degrading much below 300 rows and much beyond ~100
features. The first fit downloads checkpoints from the Hugging Face repo
``jingang/TabICL``, so it needs network access once (or an explicit
``model_path``); a CPU fit takes about 12 s at 2,000 rows × 10 features, and the
CV folds multiply it. Seeded refits are bitwise identical on CPU.

Without the extra the two rows still appear in the library, greyed and marked
*needs install*, with the exact command — ``pip install "sksurrogate[tabicl]"``
— and a disabled button labelled **Unavailable**. Install it into the API's
environment and reload the page; the rows become selectable without restarting
the process.

**Optional component packs (feature-engine, scikit-lego).** Two more packs extend
the library without changing the default install:
``pip install "sksurrogate[components]"`` installs both, or pick one with
``sksurrogate[feature-engine]`` / ``sksurrogate[lego]``. feature-engine
contributes 15 numeric transformers — mean/median, arbitrary-number and
missing-indicator imputers, winsorising, equal-width / equal-frequency /
geometric binning, mean normalisation, Yeo-Johnson and log(1+|x|) transforms, and
constant / duplicate / correlated-feature selectors — plus ten **categorical
encoders** that run under the raw-frame directive described below. scikit-lego
contributes five transformers (column capping, monotone splines, interval
encoding, noise injection, orthogonal projection) and nine estimators (LAD,
quantile, asymmetric-loss, dead-zone and LOWESS regression; Gaussian-mixture,
Bayesian mixture and kernel-density classification). Rows from a pack whose
package is missing are greyed exactly like the TabICL rows.

Two controls keep a longer catalog navigable. The **pack selector** above the
component search box limits the panel to one library, and each row's description
is prefixed with its pack name. **Settings / Audit → Component libraries** hides
a pack from the panel for this browser (the preference is stored locally, like
the API base). Hiding is a view only: a search space that already names a
component from a hidden pack still renders its card, round-trips unchanged and
submits — hiding never edits a saved space.

**Categorical encoders and the raw-frame directive (``"frame": "raw"``).** An
explicit search space normally runs on a frame the API has already one-hot
encoded: categorical columns are detected and a fold-local encoder is prepended,
which is what makes a mixed-type task searchable without configuration. The
consequence used to be that feature-engine's categorical encoders could never
run — by the time the user's pipeline started, no categorical column was left.
Add the reserved directive to the Raw document to opt out of that automatic step:

.. code-block:: json

    {
      "frame": "raw",
      "feature_engine.encoding.mean_encoding.MeanEncoder": {"smoothing": {"type": "real", "low": 0, "high": 5}},
      "sklearn.linear_model.LogisticRegression": {"C": {"type": "real", "low": 0.1, "high": 5}}
    }

Under ``"frame": "raw"``:

* the automatic one-hot encoder is not installed, so the search space itself must
  encode the frame. The first component of every candidate pipeline must be a
  *frame-native* transformer: one of the ten feature-engine encoder, imputer or
  category-matcher rows (the library marks them with a ``frame_native`` flag), or
  any ``category_encoders`` class. Candidates that start with a numeric step are
  rejected before a fold runs, and the job's ``evaluation_history`` records the
  reason;
* a space that names no frame-native component is refused at submit time with a
  ``400`` naming components that would work — no job is created;
* the fitted bundle keeps the raw categorical column in its schema, so
  ``predict_batch`` and ``POST /api/inference/{task}/predict`` accept the
  unencoded frame (the encoder is the pipeline's own first step);
* target-based encoders (``MeanEncoder``, ``WoEEncoder``,
  ``DecisionTreeEncoder``, ``RareLabelEncoder``) are fitted inside each CV fold
  and the pipeline is cloned per fold, so the mapping never sees validation
  rows. The first-step rule also rules out the one order that could leak —
  encode, change the row set, then encode again;
* ``CategoricalImputer``, ``MatchCategories`` and ``RareLabelEncoder`` keep
  their output categorical: follow them with a numeric encoder in the same
  pipeline. The search explores the orders and records the invalid ones.

The directive is edited in the **Raw** tab; Visual mode preserves it untouched
when present and offers no checkbox for it yet (a Visual toggle is follow-up
work). Presets and temporal tasks already own numeric preprocessing, so the
directive is refused for them.

Two families remain deliberately absent, for reasons that would otherwise look
like an oversight: feature-engine's **row-dropping** imputer and outlier
trimmer (scikit-learn does not filter the target alongside a shrinking feature
matrix, so the fold fails with a length mismatch), and **mlxtend** entirely (its
transformers do not implement scikit-learn 1.9's estimator-tag protocol — using
one aborts the whole search — its ensembles and selectors need estimator
instances in the constructor, and its classifiers cannot be seeded by the
search). Both remain usable from your own code; the categorical encoders are
available from the Raw tab through the directive above, and every other
component remains available from Raw JSON.

.. figure:: images/experiments-visual-searchspace.png
   :alt: Experiments page: visual search space with component library, Random Forest / Extra Trees preset cards, and Top pipelines from a classification run and a regression run
   :width: 100%

   The visual search space and its component library (left panels), the Random
   Forest / Extra Trees preset after “Reset to defaults”, and Top pipelines
   from completed classification and regression runs.

Then configure the run:

1. Set the maximum pipeline length, maximum generation, number of parents, and
   training partition. The pipeline length bounds how many components a
   generated pipeline may chain; it is not a trial count. Keep an experiment
   small for an initial smoke test.
2. Choose a scoring metric that matches the task and the business objective.
   The selected scorer is the objective the search optimizes. Besides
   scikit-learn's scorers, the classification list offers four binary
   confusion rates with their direction stated in the option label: false
   positive rate and false negative rate (**lower is better**), true positive
   rate (recall) and true negative rate (specificity) (**higher is better**).
   They need a binary target; the search stores scikit-learn's
   higher-is-better form and the result panel converts it back, so a table of
   FPR values reads as FPR, never as its negation.
3. Choose a **Search strategy**. **Evolutionary (EOA)** optimizes over the
   space of all possible pipelines with genetic operators instead of
   exhaustively enumerating the whole space; **Exhaustive search** evaluates
   every admissible pipeline. EOA honours **Max generation** and **Num
   parents**; exhaustive ignores them.
4. Configure the **Surrogate**. One estimator is chosen per experiment from the
   dropdown, which mirrors ``SKSurrogate.SURROGATE_ESTIMATORS``:

   * **GPR** (``gpr``) — Gaussian process with a response-normalized prior and a
     kernel searched over Matern smoothness, length scale and noise (default);
   * **KRR** (``krr``) — kernel ridge over a Matern + periodic
     (``ExpSineSquared``) kernel;
   * **SVR** (``svr``) — support-vector regression over RBF/sigmoid kernels;
   * **GPR (ARD)** (``gpr_ard``) — Gaussian process with one Matern length scale
     per hyperparameter, built at fit time; the safest choice when the pipeline
     mixes hyperparameters on different scales;
   * **Poly-3 ridge** (``poly3``) — degree-3 polynomial ridge: the cheapest
     smooth surface, and the closest to the legacy ``HilbertRegressor(deg=3)``;
   * **Bayesian ridge** (``bayesridge``) — linear-Gaussian baseline.

   Alongside it, ``itrs`` (default 30), ``sampling`` (default ``BoxSample``;
   ``CompactSample`` and ``SphereSample`` are also available), and
   ``min_random_evals`` (default 10 — the number of random initial
   hyperparameter samples before the surrogate is exploited). The chosen
   surrogate tunes the hyperparameters of *every* pipeline the search
   evaluates. Exact grids, inner-search budgets and selection advice are in
   :doc:`surrogate`.
5. **Execution backend** chooses **Local** (thread pool in the API process) or
   **Dask**. The API image ships ``dask[distributed]``; a Dask job runs on a
   local cluster sized by the compute budget and tears it down afterwards. The
   option stays disabled when a source install lacks the package.
6. Click **Start experiment**, then follow progress on the page or in **Jobs**.

The **wall-clock ceiling** next to the run settings bounds the whole run, in seconds.
Leave it blank to use the server's default deadline. A finite value is passed as
``time_limit_s``: the search stops itself between evaluations at that limit and keeps its
best result and checkpoint, while the job process is terminated at **twice** the limit so
a single fit that cannot be interrupted — an RBF ``SVC`` on a large fold, a solver that
never converges — still has a horizon. A run stopped this way is ``timed_out``, not
``failed``, and can be resumed with a larger ceiling; the doubling and the two budgets are
described under *Runtime budgets* in :doc:`controlplane`.

The two limits are separate fields in Run settings. **Time budget (s) — whole run**
is the ceiling for the entire search (blank = server default). **Per-fit timeout (s)**
(default ``300``) is the cap for one candidate's cross-validation batch: an overrun is
recorded as ``timed_out``, the candidate's workers are terminated, and the search
continues with the next candidate, so one pathological model does not consume the run.
Set it to ``0`` or leave it blank to disable the cap for unusually slow but legitimate
fits.

While a run is in flight the page is no longer silent:

* a banner above the fold names the state (``Experiment running`` /
  ``Experiment queued``), counts elapsed time and links to the live tracker and
  the captured logs;
* the top bar shows a pulsing **N jobs active** badge on every page, linking to
  **Jobs**, and prefixes the browser tab title with the active job count;
* the page pins its job card in view, which shows a pulsing status dot, elapsed
  time, the number of trials evaluated, the latest sampling phase
  (``init``/``explore``) and the best objective value so far;
* the card's activity feed tails the captured log entries — one line per trial
  with its status, score and the hyperparameters that were evaluated — so it is
  visible what the search is currently trying. Errors and warnings are counted
  next to the feed.

Progress is shown as an indeterminate stripe, not a percentage: the search does
not know in advance how many candidate pipelines it will evaluate. When a
caller-supplied trial budget exists, ``JobTracker`` renders a determinate bar
instead.

The API builds an ``SKSurrogate.aml.AML`` search and uses
``SKSurrogate.eoa.EOA`` for evolutionary optimization; the surrogate path can
also use ``SurrogateRandomCV``. The optional ``stacking`` directive configures
``StackingEstimator`` wrappers that generate out-of-fold intermediate
features; without it the control plane fits the steps independently (an empty
directive means the same as an absent one, and a directive that names only
``cv`` does not switch the feature kinds on). Direct ``AML`` callers keep the
library's own constructor defaults. Conditional parameters and forbidden
combinations constrain incompatible choices.

A running search can be **paused** (checkpoint kept) or **stopped** — both from
the job card on this page, from **Jobs**, or from the tracker that follows the
run. Pausing freezes the elapsed clock and leaves the job ``paused``; **Resume**
then submits a new job that continues from the saved checkpoint and returns its
id. Only experiment and pipeline-optimization jobs can be paused, because only
they carry a resumable checkpoint; other kinds can be cancelled but not resumed.
A job that is only marked running because the API process died is shown as
``interrupted`` and offers **Resume** when a checkpoint survived.

When the job completes, inspect the score history, top pipelines, and
score-versus-duration Pareto frontier. The **Score** column is labelled with the
metric and its direction, e.g. *Score · RMSE (lower is better)*. Scores are stored
in scikit-learn's higher-is-better form — an error metric such as
``neg_root_mean_squared_error`` is kept as ``-RMSE`` — so the page converts them
back and prints the error itself, and the *largest* stored value is the smallest
error. Use **Optimize this structure** to tune one of the returned component
sequences; the run uses the page's outgoing scorer (the task's problem type decides
it when none is picked), so a regression structure is scored by negative RMSE
rather than by a classification metric no fold can compute. A completed search
creates a bundle that appears in **Model Bundles**; its result panel also shows a
**Leakage checks** card. The card reports duplicate rows shared by the training
and validation partitions, single columns that predict the target almost
perfectly inside training (a candidate for a target-derived or identifier
field), and monotone datetime columns that call for a temporal split. These are
advisory: they qualify the score, they never remove data, and the split remains
the analyst's decision. A score from a tuned search is exploratory — the
unbiased estimate is the nested cross-validation on the Evaluation page — and
the run report states that distinction in its header.
Use **Jobs** to inspect job status and details; failed experiment jobs may offer a
resume action when a checkpoint allows it.

Give a run a name in **Experiment name (optional)** before starting it. The
name replaces the machine job id in the run banner, the job tracker, the Jobs
table and the Logs page, and it is stored on the produced bundle as well. Leaving
it empty keeps the generated name (``experiment · <task> · <date time>``). The
job id stays visible next to the name and remains the identity used by links,
checkpoints and project artifacts. Rename or clear the name later with
**Rename** on any job tracker.

Combine models into an ensemble
-------------------------------

Open **Ensembles** to combine the task's trained models with scikit-learn's own
meta-estimators. The **Members** table lists every stored bundle and registered
version — including ensembles you have already built, which then appear as
``ensemble · <method>`` — with its family, stored score and source. Tick the models
to combine; the ``#`` column records the selection order, because weights are
applied positionally.

In **Combination**, choose the method (**Voting**, **Averaging**, **Stacking**,
**Bagging**, **Boosting**), the metric the comparison is scored by, and — from the
schema the server publishes for that method — its parameters: voting mode and
weights, the stacking meta-learner and fold count, bagging resamples and sample
fraction, boosting rounds and learning rate. **Register as candidate** additionally
puts the result into the model registry as a candidate version; without it the
ensemble is stored as an unregistered bundle, exactly like an experiment's output.

**Fit ensemble** submits a background job (``kind: ensemble``) and the tracker
reports it live. When it finishes, the **Ensembles** table shows the combination
with its method, member count, out-of-fold CV score, the honest nested score when
one was requested, and the refinements it carries as badges (``calibrated``,
``weighted``); **Details** opens the member-versus-ensemble comparison, computed on
the same folds for every row, together with the fitted weights and the
calibration before/after table.

**Refinements** holds three optional stages, each of which is stored with the
model. Each stage is its own block: tick it to enable the settings beneath it,
and an unticked stage keeps its settings visible but disabled, so the cost of
switching it on is never hidden.

* **Calibrate each member** wraps every member's scores in a probability map
  (sigmoid or isotonic) before the merge, with the number of folds used to fit the
  calibrator. It applies to classification tasks only. **Details** then shows each
  member's Brier score and log loss before and after calibration on the same
  folds — the evidence, rather than a claim.
* **Optimize member weights** fits the weights on the members' out-of-fold output:
  *least squares* (convex, needs no metric), *random simplex search* over the
  selected metric, or *greedy* forward selection, which produces integer weights
  and shows a dropped member as a zero. It is unavailable for **Stacking** (the
  meta-learner already learns the combination) and while a weight vector is typed
  in the parameters above.
* **Honest nested estimate** refits the members, their calibration and the weight
  search inside every outer fold and reports the score of that procedure. It costs
  roughly ``outer folds × (members + weight search)`` fits, which is why it is off
  by default; when it is on, **Details** shows the gap between it and the
  optimistic in-fold score.

Read the score note above that table before interpreting it: the members were
fitted and tuned on this same data, so their CV scores and the ensemble's are
jointly optimistic, and the nested-CV evaluation below is the estimate that
accounts for the selection. A weight search adds a second layer of optimism —
the fitted vector was chosen on the same folds the score is computed on — which
is what the honest estimate prices. A rejection — a member selected twice, mixed
families, soft voting with a member that cannot predict probabilities,
classification boosting with a member that cannot take sample weights, more than
twelve members, weight optimization against stacking or together with typed
weights, calibration on a regression task — is reported in the page and no job is
started.

.. figure:: images/ui-ensembles-form.png
   :alt: The Combination card with method, scoring, name and the method's own parameters, a Fit ensemble button with Register as candidate beside it, and the Refinements card holding three separate blocks — calibrate each member, optimize member weights, honest nested estimate — each with its settings below its toggle
   :width: 100%

   **Combination** carries the method's own parameters (voting weights and a
   hard/soft vote here) and submits with **Fit ensemble**; **Register as
   candidate** describes the run being submitted, so it sits with the button
   rather than among the form fields. Each stage in **Refinements** is one block:
   the toggle, and the settings it governs. A ticked stage enables them; an
   unticked one keeps them visible but disabled.

.. figure:: images/ui-ensembles-scores.png
   :alt: The Ensembles table with per-row CV score, honest nested score and refinement badges, above the member-versus-ensemble comparison that Details opens: each member's out-of-fold score and fitted weight next to the ensemble's own, the per-fold weight vectors, and the nested-estimate sentence
   :width: 100%

   The stored combinations with their out-of-fold CV score, their honest nested
   score (a dash means it was not requested) and the ``calibrated``/``weighted``
   badges; then the comparison **Details** opens — each member's out-of-fold score
   next to the ensemble's own, the fitted weight vector (a member the search
   dropped would show a zero), the weight vector per outer fold, and the
   nested-estimate sentence that prices the weight search against the in-fold
   number.

Evaluate a combination exactly like any other model: select its version on the
**Evaluation** page for learning curves and classification diagnostics, or run
**Nested CV** on it for an estimate that accounts for member selection.

5. Evaluate candidate models
----------------------------

Open **Evaluation** to compare the metrics recorded on each bundle. The
overview compares the bundles side by side; metric tabs compute learning
curves across training sizes using the task's saved splitter. Classification
bundles also provide ROC, calibration, cumulative-gain, and lift diagnostics.

The **Bundle metrics** table only shows what each producer wrote into the
bundle's own ``metrics`` field, so a blank cell is a producer decision rather
than a failed computation:

.. list-table::
   :header-rows: 1

   * - Metric
     - Recorded by
     - Meaning
   * - ``train_score``
     - experiments, pipeline optimization, ensembles, tabular baselines
     - refit training score in the estimator's own units (accuracy, R²)
   * - ``score``
     - tabular baselines trained with a validation partition
     - estimator score on that partition
   * - ``cv_score``, ``cv_score_std``
     - ensembles
     - out-of-fold CV score of the combination and its fold spread
   * - ``mae``, ``rmse``, ``mase``, ``smape``
     - forecasting baselines
     - pooled rolling-origin backtest over the declared horizon

The **Paired model comparison** card answers a different question from the
Bundle metrics table: rather than subtracting aggregates computed on different
folds, it refits every selected bundle on **one shared fold list** and reports
the paired mean delta with a percentile bootstrap interval, the Holm-adjusted
Wilcoxon p-value, the win/tie/loss split and Cliff's ordinal effect size. Pick
two to eight bundles, a metric, a fold count and an optional control, then click
**Compare models**. The card also shows each model's fit time, fitted-parameter
count, bundle size, classifier calibration (Brier / ECE) and rank stability, plus
the Pareto front over score, parameters and cost and the simplest model within δ
of the best. *Distinguishable* requires both an interval excluding zero and an
adjusted p-value below 0.05; with fewer than six usable pairs the card says a
verdict is unreachable by construction. The comparison is exploratory — the
bundles were selected on this task's data — and the warning above the table says
so. See :doc:`model-comparison` for the full contract.

Any other bundle can be measured on demand: **Nested CV** reports the honest
outer score (mean and interval) for the model, and — for a task that declares a
temporal spec — the **Rolling-origin backtest** reports MAE/RMSE/bias/sMAPE/MASE
per model and per horizon together
with the naive baselines on identical origins. A backtest's pooled errors are
written onto the bundle's ``metrics`` (with provenance — horizon, origins,
strategy, timestamp — shown in the cell tooltip), so they survive a reload and
appear in this table; the full per-origin record stays in the bundle's
``evaluations`` metadata. Nested CV keeps its outer score on that evaluation
record only, because a fold-wise score is not the bundle's training metric.

Bundles that have a named alias (set with **Model aliases** on the Registry &
Deployment page) are shown by those names in the Bundle metrics table and used
as the series labels of the Metric comparison charts; the bundle selectors in
**Nested CV** and **Diagnostic curves** list each aliased bundle as *alias-version*
(several aliases joined with ", "), so an alias never hides which exact version
a run will use. Versions without an alias keep their full version hash everywhere.

For a more rigorous estimate, choose a bundle in **Nested CV**, set inner and
outer fold counts and repeats, and click **Run nested CV**. The inner loop
selects/tunes the estimator; the outer loop estimates generalization. This is
a background job and can be expensive. Keep an untouched validation or test
partition for a final check after tuning.

Evaluation uses scikit-learn scorers and cross-validation through the
control-plane evaluation routes and the tracking/evaluation helpers. Learning
curves and diagnostic curves are distinct from nested CV: inspect the
displayed partition, splitter, and curve description before comparing results.
If a metric is unavailable for a bundle, the page reports the per-bundle
failure rather than treating it as a score. Diagnostic curves need per-class
scores: a hard-voting ensemble exposes neither probabilities nor a decision
function, so its ROC / calibration / gain / lift are drawn from the members' vote
fractions and the card says those scores are coarse and not calibrated
probabilities (soft voting or stacking gives probability curves instead). A
model with no per-row score at all is listed as skipped with the reason rather
than failing the request.

Diagnostic curves are scored on rows the bundle was not fitted on. When a
``validation`` or ``test`` partition is registered and contains both classes, the
curves are computed on it unchanged; otherwise the page refits a clone of the
bundle on the first three quarters of the training partition and scores it on the
rest, and says so under the card title together with the fit time. The card also
reports the AUC the bundle itself reaches on its own training rows, because
scoring a bundle on a slice of the partition it was fitted on reports a
worthless 1.0 -- the gap between the two numbers is the leakage, not a score.
A single-class holdout cannot carry an ROC curve, so it is named in the protocol
as unusable instead of silently producing a flat line.

.. figure:: images/ui-evaluation.png
   :alt: Evaluation page for comparing bundles and running nested cross-validation
   :width: 100%

   Evaluation controls and metric comparison. Charts appear after at least one
   bundle has been created.

Explain a model
---------------

Open **Explain**, choose a bundle, and click **Explain model** for global model
attribution by permutation importance (the score drop when a feature is
shuffled) and fitted-model response profiles from partial-dependence curves.
The former measures model-score sensitivity, not feature-target association;
the latter can evaluate implausible combinations when features are dependent.
Neither estimates causal effects. The explanation response reports its
reference partition, source and used row counts, whether the rows were
subsampled, and the row cap, permutation-repeat count, and seed. The seed
controls both row subsampling (when needed) and permutation-repeat generation;
this metadata aids repeatability. Optionally select 3 or 5 reference samples
and a row cap to inspect descriptive variation in permutation importance
across subsamples; the UI reports per-feature sample standard deviation and
top-rank frequency. This is not a confidence interval or a guarantee of
robustness, and it requires more source rows than the selected row cap. With
the default of one sample, no cross-sample stability summary is estimated.
Each explanation is requested with three disjoint row slices, and the card
reports **importance stability across row slices**: permutation importance is
recomputed on each slice with the same stored estimator (no refit), and a feature
whose score-drop direction flips in more than 25% of the slices is badged
*unstable*. Numeric features with ``|r|`` ≥ 0.9 are also clustered and permuted
together, so a near-duplicate pair does not split its joint credit arbitrarily;
the joint drops appear in a **Correlated feature groups** block. Both are
descriptive checks, not confidence statements.

.. figure:: images/ui-explain-guarantees.png
   :alt: Importance stability across row slices and correlated feature groups on the Explain page

   The stability block marks ``flow`` unstable (66.67% sign agreement across three
   slices) and the grouped block attributes the near-duplicate ``temperature`` +
   ``flow`` pair jointly (max ``|r|`` 0.9793).

The Explain page shows the reference row counts, sampling status, seed when
sampling occurs, and permutation-repeat count. With 3 or 5 reference samples
selected, the partial-dependence charts also gain dashed mean ± sample-standard-
deviation lines computed over the same grid for each distinct subset; like the
importance summary, this describes reference-sample sensitivity and is not a
confidence band.

**Generate report for all models** starts a background job for every local
bundle available when the job is submitted. It runs permutation importance and
partial dependence, ALE, the selected row explanation, and prediction
intervals with the page's current settings on the train partition. The report
also includes the Evaluation page's stored bundle metrics and metric comparison,
cross-validated learning curves for available metrics (five training sizes;
pinball quantile 0.5), and classification ROC, calibration and score histogram,
gain, and lift curves where available. Learning curves fit estimator clones on
the full train partition with the saved task splitter or the default three-fold
splitter, so generating a report may take substantially longer for large
datasets or many models. The classification curves use a deterministic 25%
slice of the preferred registered partition and the already-fitted model; that
slice can overlap training data and is not guaranteed to be an independent
holdout. Normalized decision scores are not necessarily probabilities.
The latest completed nested-CV job for each model and completed task-level
experiment history are included when available; nested CV is not started by
report generation. Historical data fingerprints and settings should be
checked before comparing these results with current models or data. Stored
bundle metrics may also have different evaluation provenance.
The report
records each method's settings, results, limitations, and any per-feature skips
or errors. If fewer distinct row-feature orders exist than requested, the
report uses all available orders and records the adjustment. Methods that are
not applicable or cannot be computed are marked
unavailable with their reason (for example, prediction intervals for a
classifier); an unexpected job failure is shown instead of producing a
success-shaped report. The resulting PDF and LaTeX source ZIP can be downloaded
from the card after the job finishes. For each model the PDF includes available
permutation sensitivity, partial dependence, ALE, row-contribution and
finite-interval preview plots, alongside tables, formulas, assumptions and
diagnostic details. The detailed appendix groups diagnostic fields and indexed
values into tables and highlights limitations; arrays in the same table are
aligned by index only, with absent entries distinguished from null values.
To keep PDF generation practical, collections longer than 50 entries show
their first and last 25 entries in the appendix with their original indices
and an explicit truncation notice. The source ZIP's ``results.json`` and
``report.md`` retain all returned values.
Figures are bounded and models are not mixed on a shared
score scale; unbounded interval points are excluded from the preview plot.
The ZIP contains the figures and the complete machine-readable results in
``results.json``.

The generated reports can include row values, baseline values, and prediction
previews; treat them as sensitive. Completed reports are stored under the API
data directory and remain available after restart. Resetting the owning task
deletes them. Stop requests are honored between diagnostics and after PDF
compilation, not while a single calculation is running.

The **Accumulated local effects (ALE)** card supplements partial dependence
when features are dependent: choose 10, 20 or 30 quantile bins and click
**Compute ALE**. ALE accumulates model-response differences between adjacent
observed bins, so each curve reports its bin boundaries, the reference rows per
bin, and any excluded non-finite rows instead of averaging over feature
combinations that never occur. The response label names the scalar being
explained — ``predict`` for regression, the positive-class probability for
binary classifiers — through the ``explained_quantity`` field, and nominal
categorical features are listed as skipped
because they have no canonical ordering. ALE still describes the fitted model,
not a causal effect, and correlated features can make one feature's local
differences reflect another's distribution.

The **Row-level explanation** card explains one stored row against a stated
baseline: enter a 0-based row index and choose 1, 5 or 10 feature orders, then
click **Explain row**. Contributions are ordered-occlusion steps — each feature
is credited with the model-response change observed when it is restored from the
baseline in that order — so their sum plus the baseline prediction reconstructs
the explained prediction exactly; the residual and its tolerance are shown. The
per-feature spread across orders is displayed as sample standard deviation and
is order-dependence, not a confidence interval. The card also shows the
**reconstruction status** (``exact``, or ``unreliable`` with the residual when it
does not add up) and an **out-of-distribution** badge: the row's robust
Mahalanobis distance against the reference sample's own distance distribution. A
flagged row means the explanation extrapolates beyond the reference rows — not
that the prediction is wrong. A single row's contributions are a model
attribution, not feature importance or a causal effect.

.. figure:: images/ui-explain-explanations.png
   :alt: Accumulated local effects and row-level explanation cards on the Explain page

   ALE curves report bin boundaries and reference rows per bin; the row-level
   card reconstructs one prediction exactly from its ordered contributions and
   shows the spread across feature orders.

For regression bundles, **Compute intervals**
produces split-conformal prediction intervals at 80/90/95% target coverage and
reports observed coverage with a Wilson interval, mean and median width, and
mean interval score on held-out rows. It identifies the fit, calibration, and
holdout rows/partitions. The conformal guarantee is marginal and assumes
exchangeable calibration and future data; the Wilson interval separately
assumes independent held-out coverage indicators. Neither should be read as
evidence of conditional coverage or protection against distribution shift.
Optionally enter a feature column to inspect bounded subgroup coverage; these
small-group estimates are diagnostic and do not imply conditional coverage.

6. Create and inspect model bundles
------------------------------------

You can create a bundle either by completing an experiment or by fitting one
baseline in **Model Bundles**. For a baseline, select an estimator, training
partition, and optional validation partition, then click **Train baseline**.
Available baselines include linear/logistic regression and random-forest
regressors/classifiers. A validation partition adds a ``score`` metric; leave
it empty only when you intentionally do not have a holdout.

Select a model version and click **Inspect** to review its metrics, feature
schema, dataset fingerprint, dependencies, audit events, and lineage. A
**Trained pipeline** diagram shows the stored estimator using scikit-learn's
visualization, including nested components where supported. Expand a block to
inspect its parameters; a custom estimator may appear as a single block. The
diagram is isolated from the application, so its documentation links and copy
controls are disabled.

``ModelBundle`` packages the fitted estimator and its metadata; the bundle is
saved as a versioned ``.bundle`` file. You can also:

* click **Jump to best** to select the bundle with the best rankable metric. By
  default the ranking takes a held-out ``score`` first, then ``train_score``, and
  the badge names the metric **and** the population it was measured on — e.g.
  ``Best by train_score = 0.9325 … (refit training rows (in-sample); higher is
  better)``. That label matters: an in-sample winner is not necessarily the best
  forecaster, since a different bundle can have a much lower backtest MAE. Use the
  **Rank by** selector to rank on a held-out score, an ensemble CV score, or a
  persisted backtest error (``mae``/``rmse``/``mase``/``smape``, ranked by the
  smallest value). Only bundles that actually carry the chosen metric take part, so
  ranking by ``mae`` compares backtested bundles only;
* use **Preserve snapshot** for a legacy tracking snapshot, or recover an
  existing snapshot into a new bundle version;
* click **Import bundle** to bring a model produced on another instance into the
  current task (administrators only). Choose the ``.bundle`` file and, when you
  have it, the matching ``.bundle.manifest.json`` sidecar; then click
  **Inspect**. The dialog shows the admission report — origin task and version,
  creation time, the estimator class and feature count, whether the checksum
  verified, which metrics the artifact carries, any dependency-version skew, and
  warnings — and only then does **Import** write anything. A bundle trained for
  a different task is refused unless you tick **Adopt**; an existing version is
  never overwritten (a collision becomes
  ``<version>-import-<timestamp>``); the import is recorded in the audit trail as
  *imported*, and the metrics it carries stay labelled as measured elsewhere.
  A bundle is a pickle, so import only files from an instance you trust — the
  server runs an isolated preflight, but that is containment, not a sandbox;
* download the bundle or export it to an MLflow-compatible model directory.

Bundles with a named alias (set with **Model aliases** on the Registry &
Deployment page) show that alias in an **Alias** column next to the model
version in the Bundles list (several aliases joined by ", "); versions
without an alias keep their full version hash there.

Bundle persistence and loading correspond to ``ModelBundle``, ``save_bundle``,
``load_bundle``, and ``export_mlflow`` in ``SKSurrogate.modelbundle``.
Serialized models should only be loaded from trusted sources.

.. figure:: images/ui-bundles.png
   :alt: Model Bundles page showing a trained baseline and its version
   :width: 100%

   A bundle's generated model version and validation score.

7. Run quality gates before release
------------------------------------

In **Quality Gates**, select the bundle version. Bundles that have a named
alias (set with **Model aliases** on the Registry & Deployment page) are listed
in the **Bundle (model version)** picker as *alias-version*; bundles without
one keep their plain version, and the check still runs against the exact
version id. Optionally set a maximum
bundle file size and define numeric metric minimums as a JSON object, for
example:

.. code-block:: json

   {"score": 0.75}

Click **Run quality gate** and review each check and any failures. The
underlying ``SKSurrogate.ci.check_bundle_quality`` helper checks that the
bundle can be loaded and evaluates the configured metric thresholds and
optional file-size limit. For an application-specific schema contract, also
validate the relevant dataset or inference input; a metric threshold alone
does not establish that a model is suitable for deployment.

.. figure:: images/ui-quality-gates.png
   :alt: Quality Gates page with bundle metric threshold controls
   :width: 100%

   Select the metrics recorded in a bundle to add a minimum threshold.

.. important::

   The **Promote** form independently reruns the default bundle check, which
   verifies that the registered bundle can be loaded. It does not carry
   forward the custom metric thresholds or bundle-size limit from this page.
   The promotion endpoint recomputes its default report; a report submitted
   with the request is not used to enforce those custom thresholds. Enforce
   any required metric or size policy separately in your release process
   before promotion.

8. Register, approve, and promote a model
-----------------------------------------

Open **Registry & Deployment**:

1. In **Register a bundle**, select the version from Model Bundles and click
   **Register**. The registry records it as a ``candidate`` and makes it
   available through the ``latest`` alias.
2. In **Promote**, select that version, choose a lifecycle state such as
   ``validated`` or ``production``, enter approver names, and set the number
   of required unique names.
3. Promote through your organization's review stages. The page displays the
   aliases, lifecycle history, approval events, audit log, and lineage.
4. If a production alias needs to point to another version, use **Rollback**
   to select the target model version and lifecycle alias.
5. Use **Model aliases** to give a version a stable, human-chosen name such as
   ``baseline`` or ``credit-card-v2``. A name must be a lowercase slug — letters
   and digits plus '.', '_' or '-' after the first character, at most 64 long —
   and the lifecycle pointer names (``latest``, ``candidate``, ...) are reserved;
   the form checks both before submitting. Unlike lifecycle aliases, a named
   alias is not rewritten by promotion; it always points at the version you
   chose, is resolvable by the API and the Python registry, and can be deleted
   without touching the version. Every set/delete appears in the history and
   audit log. Only **registered** versions can carry an alias: unregistered ones
   appear greyed out as "*— register first*" in the selector, so run step 1
   before naming a freshly trained bundle. The **Model Bundles** page shows the
   alias in its **Alias** column and carries an **Assign alias…** shortcut to
   this card.
6. Use **Use in Inference** to open the selected registry alias in the
   Inference page.

The version selectors in **Register a bundle**, **Promote**, **Rollback**, and
**Artifact cleanup** list each bundle as *alias-version* when it has a named
alias (several joined with ", "), so an operator can tell versions apart
without reading full hashes; the selected value is still the exact version id.
The **Audit log** table — on this page and under **Settings / Audit** — shows
those aliases in an **Alias** column next to the model version.

This workflow uses ``ModelRegistry`` and ``DeploymentApprovalGate`` from
``SKSurrogate.modelbundle`` and ``SKSurrogate.deployment``. Lifecycle states
include candidate, validated, staging, production, and archived.

.. figure:: images/ui-registry.png
   :alt: Registry lifecycle with validated and production aliases
   :width: 100%

   Model version lifecycle, current aliases, lineage, and registry actions.

.. warning::

   Approver names in this UI are free-text entries, not verified user
   identities. Accounts and task-level roles (``viewer``/``editor``/``owner``,
   see :doc:`auth-and-sharing`) govern *who may promote at all*, but the
   approval strings themselves are still typed by the caller and are not checked
   against the signed-in account. Do not treat them as signed approvals.

9. Run online or batch inference
--------------------------------

The card at the top of **Inference** is the **Serving** declaration: the one
place that says *which model this task serves*, as opposed to which model a
single request should use. Pick a model version or a registry alias and click
**Serve this model**. While a model is served the top bar shows a
``Serving <version> · <task>`` pill on every page, and the card shows the
resolved version, the resolve mode, when and by whom it was pinned, the pin
history, and the **reachable serving endpoint** — the absolute
``POST /api/serving/{task}/predict`` URL a deployment client points at.
**Replace served model** changes the pin; **Stop serving** ends the
declaration (the history keeps the record, so nothing is silently forgotten).

Which mode is in force is stated on the card, and it decides what a later
promotion does:

* **Model version** freezes that exact version — later registry promotions
  leave the served model alone.
* **Registry alias** follows the pointer — a later promotion or rollback of
  that alias changes the model the serving endpoint uses. The card shows the
  version the alias currently resolves to, not just the alias name.

**Score through the served model** exercises the deployment endpoint
``POST /api/serving/{task}/predict``: the payload contains no model id at all,
which is exactly what a deployment client sends, and the answer names the model
that replied. The button stays disabled while nothing is served — a client must
never be quietly scored by a different model.

.. figure:: images/ui-serving.png
   :alt: Serving card with an alias pin, its resolved version and pin history
   :width: 100%

   The Serving card declares the model this task serves; the top bar repeats
   the declaration on every page.

The cards below it resolve a model *per request*: for a single call, explicitly
resolve a model by version or registry alias.
For a quick request, choose a stored partition or enter JSON rows and click
**Run prediction**. Turn on **Validate before run** to check the input
against the model bundle's feature schema before prediction. Review the
returned predictions, model version, request ID, latency, row count, and
ignored columns; batch runs are additionally registered in registry lineage.

In each card's **Model version** dropdown, bundles that have a named alias (set
with **Model aliases** on the Registry & Deployment page) are listed as
*alias-version* (several aliases joined with ", "); bundles without one keep
their plain version, and the selected value is still the exact version id. The
same alias-aware labels are used wherever the page names a model — the Serving
badge, the frozen-at / follows-alias hint, the model-version details, the
prediction and batch results, and the pin history — so a version is always
recognizable without reading the full hash.

For stored partitions, the API projects the data onto the bundle's feature
schema, which removes the target label and normalizes feature order. Inline
rows are treated as the serving payload and must match the bundle schema.
Schema failures are shown as errors rather than silently coercing unknown
features.

Use **Batch run** to score the selected input in bulk. The output is saved as
a CSV artifact under the task's predictions directory and can be linked to
monitoring and registry lineage. The result note offers a **Download CSV** link,
which streams that file back from the server through
``GET /api/inference/{task}/predictions/{version}/{file}`` — no shell access is
needed to retrieve an artifact. These actions wrap
``SKSurrogate.inference.predict_batch`` and its schema validation.

.. figure:: images/ui-inference.png
   :alt: Inference page with model and stored-partition selectors
   :width: 100%

   Choose an exact model version or registry alias before scoring.

10. Monitor serving quality and data drift
------------------------------------------

Open **Monitoring** after scoring data:

* **Serving summary** reports request count, rows, mean latency, throughput,
  and error rate for the selected model version.
* **Drift check** compares a reference partition with a current partition.
  Review schema changes, missingness, numeric population stability index
  (PSI), categorical distribution distance, range drift, and threshold
  alerts.
* **Prediction distribution drift** compares two prediction series from
  partitions, persisted batch artifacts, or inline values.
* **Subgroup performance** compares a selected metric across groups.
* **PII & sensitive columns** scans names and up to 1,000 rows per column for
  common email, formatted US SSN, and formatted US phone patterns. It reports
  counts only and never includes matched cell contents; pattern matches may
  be false positives and are not identity validation.
* **Fairness** compares group-level selection rates and true-positive rates.
  Supply correctly aligned ``y_true``, ``y_pred``, and group arrays.
* **Delayed-label performance** compares saved predictions with labels that
  arrive later; choose the task type and model version.

The model-version selectors on every Monitoring card list an aliased bundle as
*alias-version* (several aliases joined with ", "), the same convention used
elsewhere in the UI, so an alias never hides which exact version a report
covers; versions without an alias keep their full version hash.

Inference requests are logged automatically. The reports correspond to
``drift_report``, ``prediction_distribution_report``,
``subgroup_performance_report``, ``sensitive_feature_report``,
``fairness_report``, ``delayed_label_performance``, and ``InferenceMonitor``
in ``SKSurrogate.monitoring``. These are decision-support signals: review
alerts and subgroup definitions in context rather than treating thresholds
as universal fairness or drift guarantees.

.. figure:: images/ui-monitoring.png
   :alt: Monitoring page with serving summary and drift comparison controls
   :width: 100%

   Monitoring offers separate views for serving health, feature drift,
   prediction drift, fairness, and delayed outcomes.

11. Configure a retraining run
------------------------------

Open **Retraining** when you need a new model version:

1. Choose **Baseline** for one estimator or **Experiment (AML)** to search a
   JSON-defined parameter space.
2. Select the training partition, scorer when searching, and an available
   execution backend.
3. Set a trigger: ``always`` runs now; ``scheduled`` and ``on_data`` evaluate
   the corresponding **due** or **has new data** boolean.
4. Optionally choose a registry promotion state. The completed retraining job
   creates a new model version and can register it in that state.
5. Click **Start retraining** and follow the job in the page or in **Jobs**.

The Python workflow maps to ``SKSurrogate.retraining.RetrainingJob`` and the
execution backends. The trigger choices are evaluated by a submitted run;
they do not install a recurring scheduler or continuously watch for new data.
For automated delivery, an external scheduler or ingestion watcher can call
``POST /api/retraining/{task_name}/trigger`` with a fresh event ID and
timestamp. Data-trigger events must reference the registered training
partition and its current fingerprint; repeated delivery of the same
partition/fingerprint is deduplicated. Automated promotion requires metric
thresholds and is limited to **staging**; use the approval workflow for
production. See ``dev-notes/phase9.rst`` for the event contract and operational limits.

.. figure:: images/ui-retraining.png
   :alt: Retraining page with trainer and trigger controls
   :width: 100%

   Choose a one-off retraining run and its optional trigger/promotion settings.

12. Follow jobs and audit activity
----------------------------------

Use **Jobs** to filter background work by kind and status, inspect progress,
and review results or errors. Sensitivity analysis, experiments, nested CV,
and retraining can run in the background; their job records remain visible
after navigation. A failed experiment can expose a resume action when its
checkpoint is usable.

The **Name** column shows each job's human name rather than its id: the custom
label submitted with an experiment, or a generated ``<kind> · <task> · <date
time>`` name. Click a row and use **Rename** in the tracker to give any job a
friendly name or clear it back to the generated one; the short job id stays
visible beside the name because it remains the identity used by links,
checkpoints and project artifacts. The same names appear in the run banner, the
Experiments tracker and the Logs page job selector.

The tracker shown for a selected job subscribes to the live status stream and
tails the job's captured log entries. Its header carries **Pause**/**Stop**
while the job runs and **Resume** once it is paused, interrupted or failed with
a checkpoint; a live job whose heartbeat is older than 30 s is flagged as
possibly stalled. Jobs whose API process died are marked ``interrupted`` at
start-up, so the activity badge and the list only show work that is actually
running. While the job runs, the tracker lists the most
recent entries (trial index, phase, score and the evaluated hyperparameters)
and counts warnings and errors. It also links to the full log view. The top-bar
**N jobs active** badge is backed by ``GET /api/jobs/active``, a summaries-only
endpoint that returns no results or resume payloads — keeping the four-second
poll small regardless of how large the finished experiment results are.

Use **Settings / Audit** to manage your identity and sharing, configure the API
base URL and which component packs the editor lists for this browser, and review
task registry audit events. Connection and visibility settings are
browser-local; everything else is server state.

* **Account** — your username and role, plus a password change. Changing the
  password signs out your other sessions; the current one continues.
* **API keys** — create a key for scripts and CI. The secret is displayed once
  and never again: later listings show only its prefix, creation time and last
  use. Revoking a key takes effect on the next request.
* **Sharing** — the share list of the task selected in the top bar. Add a
  username with ``viewer`` (read), ``editor`` (register, train, promote) or
  ``owner`` (also sharing), or remove a grant. The last owner cannot be removed.
  An administrator also sees **Adopt unowned tasks as me**, which assigns
  material that predates accounts (idempotent).
* **Users** (administrators only) — create accounts, disable them (which revokes
  their sessions immediately), promote/demote and reset passwords. The last
  active administrator cannot be disabled or demoted.
* **API connection** — the API base URL and an optional shared key for
  non-browser clients. The card reports the server's declared posture: whether
  authentication is enforced, and whether a key is stored in this browser.
* **Component libraries** — one checkbox per pack the Experiments editor can
  list (scikit-learn, SKSurrogate, imbalanced-learn, LightGBM, XGBoost, RGF,
  TabICL, scikit-lego, feature-engine), each with its component count and, when
  the package is absent from the server, a *not installed* badge. scikit-learn,
  SKSurrogate and imbalanced-learn are always on. The preference is stored in
  this browser and only filters the editor's library panel: a search space that
  already names a hidden pack's component still renders, round-trips and
  submits — hiding never edits a saved space. The same filtering is available
  ad hoc through the pack selector above the component search box.
* **Compute budget** — concurrent jobs, the total CV-fold worker pool, BLAS
  threads per job, and the size of the local Dask cluster. The card shows the
  server's core count and the arithmetic of the current budget; a combination
  that exceeds the cores cannot be saved, and the API rejects it with 422 even
  if the form is bypassed. Saved values apply to jobs submitted afterwards (a
  running job keeps the limits it started with) and are recorded on each job
  record, so a slow or fast run can always be traced back to its budget. Only an
  administrator can change these values once authentication is enforced.
* **Danger zone — reset my data** — permanently deletes every task and research
  project you own, including datasets, bundles, registry versions, predictions,
  monitoring records, checkpoints, jobs and their logs. The button stays
  disabled until you type the confirmation phrase shown on the card
  (``reset <username>``; ``reset everything`` on a server without
  authentication). Resources shared with other users are kept by default; tick
  **Also delete resources I own that are shared with other users** to include
  them. A live job on one of your tasks blocks the reset (stop it first), and
  accounts, sessions and API keys are never removed. Until you click
  **Reload application**, cached pages may still show the old data.

Only when the server runs without authentication do the identity cards show a
note instead of controls. The contract behind them — endpoints, roles, the
``404``-for-strangers rule, the audit file — is :doc:`auth-and-sharing`.

Use **Logs** to read what a job actually did. The page lists captured entries
newest first with time, severity badge, job, logger and message. Severity chips
filter by level — each chip toggles one level and shows its current count, with
**Warnings & above** and **All levels** shortcuts; a minimum severity is available
through the API (``level=WARNING``). Job, **dataset/task**, **project**, kind,
free-text and row-count filters narrow the list further; a project scope is
resolved through the jobs linked as that project's artifacts, so it covers runs
attached to the project at any time. Clicking a row opens the entry detail, including the
trial/phase of per-trial telemetry and the full traceback of a failure.

Selecting a job (or pressing **Logs** on a job row) scopes the page to that job
and follows it live while it runs; entries persist as JSONL under the API home,
so they remain available after a restart. Loggers are the ``SKSurrogate``
package loggers plus ``sksurrogate.api`` for job lifecycle and trial events; the
contract is documented in :doc:`controlplane` and the level mapping in
:doc:`telemetry`.

A trial line carries its verdict, so a search that rejects candidates does not
read as a silent loss of trials: a line for an ``invalid`` or ``failed`` trial ends
with the reason recorded on the trial (``: Solver lbfgs supports only 'l2' or None
penalties, got l1 penalty.``), truncated to keep one line readable. The same reason
is on the trial record itself, which the entry detail shows in full.

.. figure:: images/ui-jobs.png
   :alt: Jobs page with kind and status filters
   :width: 100%

   Filter and inspect asynchronous work from across tasks.

.. figure:: images/ui-logs.png
   :alt: Logs page filtered to warnings with an entry detail card
   :width: 100%

   Filter captured job logs by severity, job, kind and text, then open an entry
   for its trial metadata or failure traceback.

.. figure:: images/auth-settings.png
   :alt: Settings page with Account, API keys, Sharing and Users cards
   :width: 100%

   Signed in as an administrator: password change, one API key, the current
   task shared read-only with another account, and account management.

.. figure:: images/ui-settings.png
   :alt: Settings page showing API connection and audit log
   :width: 100%

   Configure this browser's API connection and inspect registry audit events.

13. Work in research projects
=============================

Open **Projects** to group one investigation: create a project with a name, a
short description, and optional research questions, then link existing dataset
partitions, model bundles, and jobs. The project page shows a checklist from
question to conclusion, research records with append-only evidence, and a Notes
list. Project records and notes reference existing artifacts; they do not copy
datasets, bundles, or job payloads. See :doc:`research-projects` for the API
contract, including evidence-snapshot statuses (``current``, ``changed``,
``missing``, ``unverified``).

Projects also offer an optional **Draft synthesis** card. It is enabled only
when the API process has an OpenAI-compatible model endpoint configured
(``SKSURROGATE_LLM_BASE_URL`` and ``SKSURROGATE_LLM_MODEL``; see
:doc:`controlplane`). The card sends only aggregated computed facts — dataset
profile summaries, job configuration and scalar metrics, bundle metadata,
explanation summaries, and optional stored monitoring alerts — never raw dataset
rows or credentials. The generated draft is labelled **Generated
interpretation**, must cite its sources (``[S1]``…), and is shown next to the
exact computed facts that were sent. Nothing is saved until you click **Add as
note**; generated notes then carry a ``generated`` badge, their citations, the
provider model id, and collapsible computed facts. Treat the prose as
model-generated interpretation that can be wrong, and verify it against the
computed facts.

The **Linked artifacts** card also accepts external citations: enter an
``http(s)`` URL plus optional title, DOI, and label in **Add external reference**.
The API never fetches the URL, so the reference's snapshot status is always
``unverified``; it can then be attached as evidence to a finding or conclusion.

.. figure:: images/ui-project-synthesis.png
   :alt: Projects page showing a generated cited note and the Draft synthesis card

   A cited generated note with its provenance (top) and the Draft synthesis
   card with the computed-facts table (bottom).

Feature-to-library reference
============================

The table summarizes where the UI workflow meets the package API. For
additional Python examples, see :doc:`code`, :doc:`mltrace`,
:doc:`modelbundles`, :doc:`inference`, and :doc:`monitoring`.

+----------------------+------------------------------------------------------+
| UI area              | Main SKSurrogate feature                             |
+======================+======================================================+
| Datasets             | ``mltrack.register_data``, schema validation, CV     |
+----------------------+------------------------------------------------------+
| Feature Analysis     | ``SensAprx``, ``CorrelationThreshold``, ``mltrack``  |
+----------------------+------------------------------------------------------+
| Experiments          | ``AML``, ``EOA``, ``SurrogateRandomCV``, stacking    |
+----------------------+------------------------------------------------------+
| Evaluation           | Nested CV, learning curves, sklearn scorers          |
+----------------------+------------------------------------------------------+
| Model Bundles        | ``ModelBundle``, ``save_bundle``, ``load_bundle``    |
+----------------------+------------------------------------------------------+
| Quality Gates        | ``check_bundle_quality``, ``assert_bundle_quality``  |
+----------------------+------------------------------------------------------+
| Registry & Deployment| ``ModelRegistry``, ``DeploymentApprovalGate``        |
+----------------------+------------------------------------------------------+
| Inference            | ``predict_batch``, ``SchemaValidationError``         |
+----------------------+------------------------------------------------------+
| Monitoring           | Drift, fairness, subgroup, delayed-label reports     |
+----------------------+------------------------------------------------------+
| Retraining           | ``RetrainingJob``, execution backends                |
+----------------------+------------------------------------------------------+
| Projects             | Research metadata, evidence snapshots, cited notes   |
+----------------------+------------------------------------------------------+

API users can browse the live request and response schemas at
``http://127.0.0.1:8013/docs`` while the service is running. To use SKSurrogate
without the web application, import the same library features directly from
Python as documented in :doc:`code`.
