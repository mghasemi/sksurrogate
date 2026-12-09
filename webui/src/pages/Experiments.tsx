import { useCallback, useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  addProjectArtifact,
  DEFAULT_EXPERIMENT_CONFIG,
  DEFAULT_REGRESSION_EXPERIMENT_CONFIG,
  ApiError,
  getDatasetMetadata,
  getDatasetTemporal,
  getExperimentComponents,
  getProject,
  getPresets,
  getPreflight,
  getScoringOptions,
  optimizePipeline,
  runExperiment,
} from "../api/client";
import type { ExperimentResult, JobRecord, ParamSpec, RunExperimentRequest, SearchSpace } from "../api/client";
import { Badge, Card, ErrorNote, Table, Tabs, fmtNum } from "../components/ui";
import SearchSpaceEditor from "../components/SearchSpaceEditor";
import { JobTracker } from "../components/JobTracker";
import { ScoringSelect } from "../components/ScoringSelect";
import { fmtElapsed, useElapsed } from "../lib/hooks";
import { defaultPartition } from "../lib/partition";
import { modelToSpace, preselectedConfigJson, spaceToModel } from "../lib/searchspace";
import type { SpaceModel } from "../lib/searchspace";
import { useTask } from "../lib/task-context";

function defaultConfigJson(): string {
  return JSON.stringify(DEFAULT_EXPERIMENT_CONFIG, null, 2);
}

interface ParsedSpace {
  config: SearchSpace;
  /** Top-level "forbidden" rules, e.g. [["penalty", "l1"]] or [["max_depth", 1]]. */
  forbidden: Array<[string, unknown]> | null;
  /** Union of every parameter name declared in the space. */
  knownParams: Set<string>;
  /** Per-estimator parameter names (for depends_on validation). */
  paramsByEstimator: Record<string, string[]>;
}

function shortName(estimator: string): string {
  const parts = estimator.split(".");
  return parts[parts.length - 1];
}

/** Reserved search-space key for the stacking directive (see `STACKING_COMPONENT`). */
const STACKING_KEY = "stacking";

/** Reserved search-space key for the frame directive (`"frame": "raw"`). */
const FRAME_KEY = "frame";

/** Top-level key holding forbidden parameter combinations inside the JSON editor. */
const FORBIDDEN_KEY = "forbidden";

/** Parse the search-space JSON and collect the parameter references used for live hints. */
function parseSpace(json: string): ParsedSpace | { error: string } {
  let raw: unknown;
  try {
    raw = JSON.parse(json);
  } catch (e) {
    return { error: `Invalid search-space JSON: ${e instanceof Error ? e.message : String(e)}` };
  }
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    return { error: "Search space must be a JSON object mapping estimator names to parameter specs." };
  }
  const document = { ...(raw as Record<string, unknown>) };
  // "forbidden" is a request field rather than a pipeline component, so it is
  // kept in the same JSON document for editability and split out here.
  const forbiddenRaw = document[FORBIDDEN_KEY];
  delete document[FORBIDDEN_KEY];
  let forbidden: Array<[string, unknown]> | null = null;
  if (forbiddenRaw !== undefined && forbiddenRaw !== null) {
    if (!Array.isArray(forbiddenRaw) || forbiddenRaw.some((p) => !Array.isArray(p) || p.length !== 2)) {
      return { error: '"forbidden" must be an array of [parameter, value] pairs.' };
    }
    forbidden = forbiddenRaw as Array<[string, unknown]>;
  }

  const config = document as SearchSpace;
  const knownParams = new Set<string>();
  const paramsByEstimator: Record<string, string[]> = {};
  for (const [estimator, params] of Object.entries(config)) {
    if (estimator === STACKING_KEY || estimator === FRAME_KEY) continue; // directive, not a pipeline component
    if (typeof params !== "object" || params === null) continue;
    paramsByEstimator[estimator] = Object.keys(params);
    for (const name of Object.keys(params)) knownParams.add(name);
  }
  return { config, forbidden, knownParams, paramsByEstimator };
}

/** Live validation hints: unknown parameter references in forbidden rules and depends_on entries. */
function spaceWarnings(space: ParsedSpace, forbidden: Array<[string, unknown]> | null): string[] {
  const warnings: string[] = [];
  for (const [estimator, params] of Object.entries(space.config)) {
    if (typeof params !== "object" || params === null) continue; // reserved directive
    for (const [name, spec] of Object.entries(params)) {
      if (!spec || typeof spec !== "object") continue;
      const dependsOn = (spec as ParamSpec).depends_on;
      if (!dependsOn) continue;
      const siblings = space.paramsByEstimator[estimator] ?? [];
      for (const other of Object.keys(dependsOn)) {
        if (!siblings.includes(other)) {
          warnings.push(`“${name}” in ${shortName(estimator)} depends on unknown parameter “${other}”`);
        }
      }
    }
  }
  for (const pair of forbidden ?? []) {
    if (!Array.isArray(pair) || pair.length !== 2) {
      warnings.push("Each forbidden rule must be a [parameter, value] pair");
      continue;
    }
    const param = String(pair[0]);
    if (!space.knownParams.has(param)) {
      warnings.push(`Forbidden rule references unknown parameter “${param}”`);
    }
  }
  return warnings;
}

interface PipelineJob {
  jobId: string;
  seq: string[];
  taskName: string;
}

/** Job statuses that mean "an experiment is still occupying a worker". */
const ACTIVE_JOB_STATUSES = new Set(["queued", "running"]);

export default function ExperimentsPage() {
  const { task } = useTask();
  const qc = useQueryClient();
  const [searchParams] = useSearchParams();
  const projectId = searchParams.get("project_id");
  const projectQ = useQuery({
    queryKey: ["project", projectId],
    queryFn: () => {
      if (!projectId) throw new Error("Project id is required.");
      return getProject(projectId);
    },
    enabled: Boolean(projectId),
  });

  const [mode, setMode] = useState<"quick" | "advanced">("quick");
  const [presetChoice, setPresetChoice] = useState<"classification" | "regression">("classification");
  const [quickScoring, setQuickScoring] = useState("");
  const [budget, setBudget] = useState(1);
  const [configJson, setConfigJson] = useState(defaultConfigJson);
  // True once the user has typed into (or extended) the search space. Until then
  // the pre-fill follows the effective problem type; after that it never clobbers.
  const [configTouched, setConfigTouched] = useState(false);
  // Visual | Raw sub-tabs on the search-space card; the editor model is derived state.
  const [spaceEditorMode, setSpaceEditorMode] = useState<"visual" | "raw">("visual");
  const [spaceModel, setSpaceModel] = useState<SpaceModel | null>(null);
  const [length, setLength] = useState(2);
  const [maxGeneration, setMaxGeneration] = useState(3);
  const [numParents, setNumParents] = useState(4);
  /** Empty string means "use the server's default deadline". */
  const [timeBudget, setTimeBudget] = useState<string>("");
  // Per-candidate cap; separate from the whole-run ``timeBudget``. Empty means
  // no cap (the API default is 300 when the field is omitted; the UI sends null
  // only when the user deliberately blanks it).
  const [fitTimeout, setFitTimeout] = useState<string>("300");
  const [trainPartition, setTrainPartition] = useState("");
  const [scoring, setScoring] = useState("");
  const [backend, setBackend] = useState<"local" | "dask">("local");
  const [strategy, setStrategy] = useState<"eoa" | "exhaustive">("eoa");
  const [surrogateEstimator, setSurrogateEstimator] = useState("gpr");
  const [surrogateItrs, setSurrogateItrs] = useState(30);
  const [surrogateSampling, setSurrogateSampling] = useState("BoxSample");
  const [surrogateMinRandomEvals, setSurrogateMinRandomEvals] = useState(10);
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobTask, setJobTask] = useState<string | null>(null);
  const [experimentLabel, setExperimentLabel] = useState("");
  const [submittedName, setSubmittedName] = useState<string | null>(null);
  const [result, setResult] = useState<ExperimentResult | null>(null);
  const [pipelineJobs, setPipelineJobs] = useState<PipelineJob[]>([]);

  const [configError, setConfigError] = useState<string | null>(null);

  /**
   * Minimal snapshot of the experiment job so the banner above the fold can
   * show it. Kept as plain strings (not the whole record) and only replaced on
   * a real change, so the 1.5 s job poll does not re-render this whole page.
   */
  const [activeJob, setActiveJob] = useState<{
    status: string;
    displayName?: string;
    createdAt: string;
    updatedAt: string;
  } | null>(null);
  const experimentActive = Boolean(activeJob && ACTIVE_JOB_STATUSES.has(activeJob.status));
  const activeElapsed = useElapsed(
    activeJob?.createdAt,
    activeJob && !experimentActive ? activeJob.updatedAt : null,
  );
  const handleJobStatus = useCallback((job: JobRecord) => {
    setActiveJob((previous) => {
      if (
        previous &&
        previous.status === job.status &&
        previous.displayName === job.display_name &&
        previous.createdAt === job.created_at &&
        previous.updatedAt === job.updated_at
      ) {
        return previous;
      }
      return {
        status: job.status,
        displayName: job.display_name,
        createdAt: job.created_at,
        updatedAt: job.updated_at,
      };
    });
  }, []);
  /** Bring the live tracker into view right after a submission. */
  const scrollToTracker = () => {
    document.getElementById("experiment-job")?.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  // Fire after the tracker has actually mounted (a state update plus paint), so
  // the anchor exists; tying this to `jobId` beats a timer inside onSuccess.
  useEffect(() => {
    if (!jobId) return;
    const timer = window.setTimeout(scrollToTracker, 250);
    return () => window.clearTimeout(timer);
  }, [jobId]);
  const linkProjectJobMut = useMutation({
    mutationFn: ({
      completedJobId,
      label,
      taskName,
    }: {
      completedJobId: string;
      label: string;
      taskName: string;
    }) => {
      if (!projectId) throw new Error("Project context is missing.");
      return addProjectArtifact(projectId, {
        kind: "job",
        task_name: taskName,
        artifact_id: completedJobId,
        label,
      });
    },
    onSuccess: (project) => {
      qc.setQueryData(["project", project.project_id], project);
      qc.invalidateQueries({ queryKey: ["projects"] });
      qc.invalidateQueries({ queryKey: ["project-summary", project.project_id] });
    },
  });
  const linkProjectBundleMut = useMutation({
    mutationFn: ({ taskName, modelVersion }: { taskName: string; modelVersion: string }) => {
      if (!projectId) throw new Error("Project context is missing.");
      return addProjectArtifact(projectId, {
        kind: "model_bundle",
        task_name: taskName,
        artifact_id: modelVersion,
      });
    },
    onSuccess: (project) => {
      qc.setQueryData(["project", project.project_id], project);
      qc.invalidateQueries({ queryKey: ["projects"] });
      qc.invalidateQueries({ queryKey: ["project-summary", project.project_id] });
    },
  });
  const linkResultBundle = (taskName: string, result: Record<string, unknown>) => {
    if (typeof result.model_version !== "string" || !result.model_version) return;
    linkProjectBundleMut.mutate({ taskName, modelVersion: result.model_version });
  };

  const backendOptionsQ = useQuery({
    queryKey: ["scoring-options"],
    queryFn: getScoringOptions,
  });
  const availableBackends = backendOptionsQ.data?.backends ?? ["local"];

  const presetsQ = useQuery({ queryKey: ["experiment-presets"], queryFn: getPresets, staleTime: Infinity });
  const componentsQ = useQuery({ queryKey: ["experiment-components"], queryFn: getExperimentComponents, staleTime: Infinity });
  /** Catalog rows for the visual editor's library panel; null while the query is in flight. */
  const catalog = componentsQ.data?.components ?? null;
  // The declared problem type is the default for Quick start: a regression task
  // must not open on a classification search just because that was the hard-coded
  // initial state. A user choice is preserved once made.
  const metaQ = useQuery({
    queryKey: ["dataset-meta-experiments", task],
    queryFn: async () => {
      try {
        return await getDatasetMetadata(task);
      } catch (err) {
        if (err instanceof ApiError && err.status === 404) return null;
        throw err;
      }
    },
    enabled: !!task,
    retry: false,
  });
  const declaredPreset =
    metaQ.data?.problem_type === "classification" || metaQ.data?.problem_type === "regression"
      ? metaQ.data.problem_type
      : null;
  // The partition the task's data actually lives in: `train` when it exists, else the
  // first registered name. Sent only once known — an empty name is omitted from the
  // request so the server's own resolution applies (api/partitions.py).
  const defaultTrainPartition = defaultPartition(metaQ.data?.partitions);
  const effectiveTrainPartition = trainPartition || defaultTrainPartition;
  const [presetTouched, setPresetTouched] = useState(false);
  // Derived, not state: until the user picks a type, the declared one wins. No
  // effect, so there is no render cascade when the dataset query resolves.
  const preset = presetTouched ? presetChoice : declaredPreset ?? presetChoice;

  /** Advanced editor pre-fill for a preset: server-served default, local fallback otherwise. */
  const configJsonForPreset = useCallback(
    (p: "classification" | "regression") => {
      const fromApi = presetsQ.data?.presets.find((x) => x.value === p)?.default_config;
      const space =
        fromApi ?? (p === "regression" ? DEFAULT_REGRESSION_EXPERIMENT_CONFIG : DEFAULT_EXPERIMENT_CONFIG);
      return JSON.stringify(space, null, 2);
    },
    [presetsQ.data],
  );

  // The pre-filled search space follows the effective problem type — declared on
  // Datasets or picked in Quick start (regression opens on the library preset's
  // regressor space instead of classifiers). Once the component catalog has loaded,
  // an untouched editor seeds to the workhorse estimators (★ rows) for that task;
  // while it is still in flight we keep today's server-preset fallback so nothing
  // flashes empty. Re-applied until the user edits anything — but NOT on a mere
  // configTouched transition: "Reset to … defaults" deliberately keeps the editor
  // untouched, and re-running here (configTouched back in the deps) would clobber
  // the freshly applied server preset within one commit. Live verification caught
  // exactly that: reset rendered the workhorse seed instead of RF/ExtraTrees.
  useEffect(() => {
    if (configTouched) return;
    setConfigJson(
      componentsQ.data ? preselectedConfigJson(componentsQ.data.components, preset) : configJsonForPreset(preset),
    );
  }, [preset, componentsQ.data, configJsonForPreset]);

  // Rebuild the editor model when entering visual mode, when the catalog first
  // loads, or whenever configJson changes. The configJson key is required — not
  // optional: the pre-fill effect writes the new document one commit AFTER the
  // catalog resolves (its setConfigJson lands in a later render), so without it
  // this derivation parses the stale document and Visual renders cards that do
  // not match what Raw shows. Re-deriving on every visual edit is cheap (one
  // parse) and loop-free: handleVisualChange sets model + configJson together,
  // so the follow-up parse sees an unchanged string and no further commit fires;
  // raw-mode edits hit the guard below and return before parsing.
  useEffect(() => {
    if (spaceEditorMode !== "visual") return;
    const res = spaceToModel(configJson, componentsQ.data?.components ?? []);
    if (!("error" in res)) setSpaceModel(res);
  }, [spaceEditorMode, configJson, componentsQ.data]);

  /** Visual edits write back to configJson immediately — the single source of truth. */
  const handleVisualChange = (next: SpaceModel) => {
    setSpaceModel(next);
    const out = modelToSpace(next);
    if (typeof out === "string") {
      setConfigJson(out);
      setConfigTouched(true);
      setConfigError(null);
    } else {
      setConfigError(out.error); // e.g. invalid range or empty category selection — the raw tab shows the same error on submit
    }
  };

  /** Reset applies the *server* preset: deliberately a different document from the untouched workhorse seed. */
  const resetToPreset = () => {
    const json = configJsonForPreset(preset);
    setConfigJson(json);
    setConfigTouched(false);
    // Re-derive synchronously so the visual pane reflects the reset without a tab flip.
    const res = spaceToModel(json, componentsQ.data?.components ?? []);
    if (!("error" in res)) setSpaceModel(res);
  };
  // The typed partition belongs to the task it was typed for.
  useEffect(() => {
    setTrainPartition("");
    setScoring("");
  }, [task]);
  // quickScoring stays empty by default, so the form falls back to the preset's
  // own default scoring — switching the preset therefore switches the scorer too.
  // Temporal declaration (P7.3): changes what "score" means for this task —
  // the search itself still evaluates one-step predictions.
  const temporalQ = useQuery({
    queryKey: ["dataset-temporal", task],
    queryFn: async () => {
      try {
        return await getDatasetTemporal(task);
      } catch (err) {
        if (err instanceof ApiError && err.status === 404) return null;
        throw err;
      }
    },
    enabled: !!task,
    retry: false,
  });
  const preflightQ = useQuery({
    queryKey: ["preflight", task, effectiveTrainPartition],
    queryFn: () => getPreflight(task, effectiveTrainPartition || undefined),
    enabled: !!task,
    retry: false,
    staleTime: 60_000,
  });
  const presetInfo = presetsQ.data?.presets.find((p) => p.value === preset);
  // Advanced scoring follows the effective problem type until the user picks one:
  // a regression-declared task must not open on `accuracy` (scikit-learn refuses
  // a continuous target), so an empty state means "the preset's own default".
  const advancedScoring = scoring || presetInfo?.default_scoring || "accuracy";
  const parsed = useMemo(() => parseSpace(configJson), [configJson]);
  const warnings = useMemo(
    () => ("error" in parsed ? [] : spaceWarnings(parsed, parsed.forbidden)),
    [parsed],
  );

  const runMut = useMutation({
    mutationFn: async () => {
      if ("error" in parsed) throw new Error(parsed.error);
      const body: RunExperimentRequest = {
        config: parsed.config,
        length,
        max_generations: maxGeneration,
        num_parents: numParents,
        train_partition: effectiveTrainPartition || undefined,
        scoring: advancedScoring,
        surrogate_estimator: surrogateEstimator,
        surrogate_itrs: surrogateItrs,
        surrogate_sampling: surrogateSampling,
        surrogate_min_random_evals: surrogateMinRandomEvals,
        forbidden: parsed.forbidden,
        backend,
        strategy,
        label: experimentLabel.trim() || null,
        time_limit_s: timeBudget.trim() ? Number(timeBudget) : null,
        fit_timeout_s:
          fitTimeout.trim() && Number.isFinite(Number(fitTimeout))
            ? Number(fitTimeout)
            : null,
      };
      return { ...(await runExperiment(task, body)), taskName: task };
    },
    onSuccess: (res) => {
      setJobId(res.job_id);
      setJobTask(res.taskName);
      setSubmittedName(res.display_name ?? null);
      setResult(null);
      qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const quickMut = useMutation({
    mutationFn: async () => ({
      ...(await runExperiment(task, {
        preset,
        strategy: "exhaustive",
        length: budget,
        scoring: quickScoring || presetInfo?.default_scoring,
        random_state: 0,
        label: experimentLabel.trim() || null,
      })),
      taskName: task,
    }),
    onSuccess: (res) => {
      setJobId(res.job_id);
      setJobTask(res.taskName);
      setSubmittedName(res.display_name ?? null);
      setResult(null);
      qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const optimizeMut = useMutation({
    mutationFn: async ({ seq }: { seq: string[] }) => ({
      ...(await optimizePipeline(task, {
        seq,
        // The page's scorer follows the task's problem type; omitting it left the
        // server on its historical "accuracy" default, which no regression fold
        // can score.
        scoring: advancedScoring,
        label: experimentLabel.trim() || null,
      })),
      taskName: task,
    }),
    onSuccess: (res, vars) => {
      setPipelineJobs((prev) => [
        ...prev,
        { jobId: res.job_id, seq: vars.seq, taskName: res.taskName },
      ]);
      qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const onSubmit = () => {
    if ("error" in parsed) {
      setConfigError(parsed.error);
      return;
    }
    setConfigError(null);
    runMut.mutate();
  };

  const scoreMetric = result?.score_metric ?? null;
  /** Stored scores follow scikit-learn's higher-is-better convention (-RMSE); print RMSE. */
  const toNatural = (value: number | null | undefined) =>
    value == null ? value : scoreMetric?.negated ? -value : value;
  const metricLabel = scoreMetric?.label ?? "Score";
  const direction = (scoreMetric?.higher_is_better ?? true) ? "higher" : "lower";
  const scoreHeader = scoreMetric ? `Score · ${metricLabel} (${direction} is better)` : "Score";
  const paretoPoints = (result?.pareto ?? []).map((row) => ({ ...row, score: toNatural(row.score) }));

  const historyPoints = (result?.evaluation_history ?? [])
    .filter((row) => typeof row.duration === "number" && typeof row.score === "number")
    .map((row) => ({
      pipeline: row.pipeline,
      score: toNatural(row.score) as number,
      duration: row.duration as number,
    }));

  return (
    <div className="stack">
      <div className="page-head">
        <h1>Experiments</h1>
        <span className="desc">Find the best model for task “{task || "…"}” — runs as a background job</span>
      </div>

      {experimentActive && (
        <div className="run-banner" role="status" aria-live="polite">
          <span className={`pulse${activeJob?.status === "queued" ? " queued" : ""}`} />
          <strong>{activeJob?.status === "queued" ? "Experiment queued" : "Experiment running"}</strong>
          {(submittedName ?? activeJob?.displayName) && (
            <span className="muted">“{submittedName ?? activeJob?.displayName}”</span>
          )}
          <span className="muted">
            {fmtElapsed(activeElapsed)} elapsed{jobId ? ` · job ${jobId.slice(0, 8)}…` : ""}
          </span>
          <span className="spacer" />
          <button className="btn" type="button" onClick={scrollToTracker}>
            Live progress
          </button>
          {jobId && (
            <Link className="btn" to={`/logs?job=${jobId}`}>
              Logs
            </Link>
          )}
        </div>
      )}

      {projectId && (
        <Card title="Research project">
          {projectQ.isLoading && <p className="muted">Loading project…</p>}
          {projectQ.isError && <ErrorNote error={projectQ.error} />}
          {projectQ.data && (
            <p className="muted">
              Completed jobs and produced model bundles will be linked to “{projectQ.data.name}”.
            </p>
          )}
          {linkProjectJobMut.isError && <ErrorNote error={linkProjectJobMut.error} />}
          {linkProjectBundleMut.isError && <ErrorNote error={linkProjectBundleMut.error} />}
        </Card>
      )}

      {!task && <div className="error-note">Pick a task name in the top bar first.</div>}

      <div className="field" style={{ maxWidth: 420 }}>
        <label>Experiment name (optional)</label>
        <input
          value={experimentLabel}
          onChange={(e) => setExperimentLabel(e.target.value)}
          placeholder={task ? `${task} experiment` : "e.g. baseline EOA"}
          maxLength={80}
          spellCheck={false}
        />
        <span className="hint">
          Shown instead of the job id in the tracker, the Jobs page and Logs. The produced model
          bundle stores the same name.
        </span>
      </div>

      {task && preflightQ.data && preflightQ.data.messages.length > 0 && (
        <Card
          title="Pre-flight checks"
          sub="Advisory only — the experiment still runs. Findings echo the Data page diagnostics and name the columns they concern."
        >
          {preflightQ.data.messages.map((message) => (
            <div
              key={message.code}
              className={message.severity === "warn" ? "warn-note" : "hint"}
              style={{ marginBottom: 8 }}
            >
              <Badge tone={message.severity === "warn" ? "warn" : message.severity === "err" ? "err" : "info"}>
                {message.severity}
              </Badge>{" "}
              {message.message}
              {message.columns.length > 0 && (
                <span className="mono"> — {message.columns.join(", ")}</span>
              )}
            </div>
          ))}
          <p className="hint">
            {fmtNum(preflightQ.data.effective_rows)} complete rows across{" "}
            {fmtNum(preflightQ.data.active_features)} active feature(s). {preflightQ.data.scope}
          </p>
        </Card>
      )}

      <Tabs
        tabs={[
          { id: "quick", label: "Quick start" },
          { id: "advanced", label: "Advanced" },
        ]}
        active={mode}
        onChange={(id) => setMode(id as "quick" | "advanced")}
      />

      {mode === "quick" && (
        <Card title="Quick start" sub="Pick the kind of problem and a time budget. No search space to write — a bounded, safe search is used.">
          <div className="row top">
            <div className="field">
              <label>Problem type</label>
              <select
                value={preset}
                onChange={(e) => {
                  setPresetTouched(true);
                  setPresetChoice(e.target.value as "classification" | "regression");
                }}
              >
                {(presetsQ.data?.presets ?? []).map((p) => (
                  <option key={p.value} value={p.value}>{p.label}</option>
                ))}
              </select>
              {presetInfo && <span className="hint">{presetInfo.description}</span>}
              {declaredPreset && preset !== declaredPreset && (
                <span className="hint warning">
                  This task is declared <b>{declaredPreset}</b> on the Datasets page; you are
                  running a <b>{preset}</b> search. That is allowed, but the reported score will
                  not match the task's evaluation.
                </span>
              )}
              {!declaredPreset && (
                <span className="hint">
                  No problem type declared for this task yet — set one on the Datasets page to
                  make this the default.
                </span>
              )}
            </div>
            <div className="field">
              <label>Budget</label>
              <select value={budget} onChange={(e) => setBudget(Number(e.target.value))}>
                <option value={1}>Fast (1 pipeline stage)</option>
                <option value={2}>Balanced (up to 2 stages)</option>
                <option value={3}>Thorough (up to 3 stages)</option>
              </select>
            </div>
            <ScoringSelect
              value={quickScoring || presetInfo?.default_scoring || "accuracy"}
              onChange={setQuickScoring}
              disabled={!task}
            />
          </div>
          {quickMut.isError && <ErrorNote error={quickMut.error} />}
          <button
            className="btn primary"
            disabled={!task || quickMut.isPending || experimentActive}
            onClick={() => quickMut.mutate()}
          >
            {quickMut.isPending ? "Submitting…" : experimentActive ? "Experiment running…" : "Find best model"}
          </button>
          <p className="muted">
            Need your own search space, stacking or forbidden rules? Switch to the <b>Advanced</b> tab.
          </p>
        </Card>
      )}

      {mode === "advanced" && (<>
      <Card title="Search space" sub="Keys are fully-qualified estimator class names; values map hyperparameters to real / integer / categorical specs. Optional per-param “depends_on” and top-level “forbidden” rules shape the search.">
        <div className="card-head">
          <Tabs
            tabs={[{ id: "visual", label: "Visual" }, { id: "raw", label: "Raw" }]}
            active={spaceEditorMode}
            onChange={(id) => setSpaceEditorMode(id as "visual" | "raw")}
          />
          <span className="spacer" />
          <button className="btn" onClick={resetToPreset}>
            Reset to {preset} defaults
          </button>
        </div>
        {!configTouched && (
          <p className="hint">
            Pre-filled with the <b>{preset}</b> workhorses — Random Forest, XGBoost and LightGBM (★ in the library).
            Editing customises it; “Reset to {preset} defaults” re-applies the server preset.
          </p>
        )}
        {spaceEditorMode === "visual" ? (
          spaceModel ? (
            <SearchSpaceEditor model={spaceModel} catalog={catalog} activeTask={preset} onChange={handleVisualChange} />
          ) : (
            <span className="hint">The search-space JSON has errors — fix them in the Raw tab first.</span>
          )
        ) : (
          <textarea
            className="mono"
            rows={16}
            value={configJson}
            onChange={(e) => {
              setConfigJson(e.target.value);
              if (!configTouched) setConfigTouched(true);
            }}
            spellCheck={false}
          />
        )}
        {warnings.length > 0 && (
          <div style={{ marginTop: 8 }}>
            {warnings.map((w) => (
              <div key={w} className="hint">
                ⚠ {w}
              </div>
            ))}
          </div>
        )}
        {configError && (
          <div className="error-note" style={{ marginTop: 8 }}>
            {configError}
          </div>
        )}
      </Card>

      <Card
        title="Run settings"
        sub="Each field is one column of the row; the scoring metric becomes the objective the AML/EOA search maximizes."
      >
        <div className="row top">
          <div className="field">
            <label>Max pipeline length</label>
            <input type="number" min={1} value={length} onChange={(e) => setLength(Number(e.target.value))} />
            <span className="hint">Maximum number of components in a generated pipeline — not a trial count.</span>
          </div>
          <div className="field">
            <label>Max generation</label>
            <input type="number" min={1} value={maxGeneration} onChange={(e) => setMaxGeneration(Number(e.target.value))} />
          </div>
          <div className="field">
            <label>Num parents</label>
            <input type="number" min={2} value={numParents} onChange={(e) => setNumParents(Number(e.target.value))} />
          </div>
          <div className="field">
            <label>Time budget (s) — whole run</label>
            <input
              type="number"
              min={1}
              placeholder="server default"
              value={timeBudget}
              onChange={(e) => setTimeBudget(e.target.value)}
            />
            <span className="hint">
              Whole-run ceiling: the search stops at this limit and keeps its best result; the job is terminated at
              twice the limit. This is not a per-fit limit — see the next field. Blank uses the server default.
            </span>
          </div>
          <div className="field">
            <label>Per-fit timeout (s)</label>
            <input
              type="number"
              min={0}
              placeholder="300"
              value={fitTimeout}
              onChange={(e) => setFitTimeout(e.target.value)}
            />
            <span className="hint">
              Cap for one candidate's cross-validation batch: an overrun is recorded as <code>timed_out</code> and the
              search moves on. <code>0</code> or blank disables it; the default is 300 s. Separate from the whole-run
              budget.
            </span>
          </div>
          <div className="field">
            <label>Train partition</label>
            <input value={effectiveTrainPartition} onChange={(e) => setTrainPartition(e.target.value)} spellCheck={false} />
          </div>
          <ScoringSelect value={advancedScoring} onChange={setScoring} disabled={!task} />
          <div className="field">
            <label>Execution backend</label>
            <select value={backend} onChange={(e) => setBackend(e.target.value as "local" | "dask")}>
              <option value="local">Local</option>
              <option value="dask" disabled={!availableBackends.includes("dask")}>Dask</option>
            </select>
            {backendOptionsQ.isError && (
              <span className="hint">Could not load backend availability; local execution remains available.</span>
            )}
            {backendOptionsQ.data && !availableBackends.includes("dask") && (
              <span className="hint">Dask is unavailable on this server; install dask[distributed] to enable it.</span>
            )}
          </div>
        </div>

        <div className="row top" style={{ marginTop: 12 }}>
          <div className="field" style={{ flex: "1 1 320px" }}>
            <label>Search strategy</label>
            <span className="radio-row">
              <input type="radio" name="strategy" checked={strategy === "eoa"} onChange={() => setStrategy("eoa")} />
              <span>Evolutionary (EOA)</span>
              <input type="radio" name="strategy" checked={strategy === "exhaustive"} onChange={() => setStrategy("exhaustive")} />
              <span>Exhaustive search</span>
            </span>
            {strategy === "exhaustive" && <span className="hint">Generation and parent settings are ignored.</span>}
          </div>
          <div className="field">
            <label>Surrogate estimator</label>
            <select value={surrogateEstimator} onChange={(e) => setSurrogateEstimator(e.target.value)}>
              <option value="gpr">GPR</option>
              <option value="krr">KRR</option>
              <option value="svr">SVR</option>
              <option value="gpr_ard">GPR (ARD)</option>
              <option value="poly3">Poly-3 ridge</option>
              <option value="bayesridge">Bayesian ridge</option>
            </select>
          </div>
          <div className="field">
            <label>itrs</label>
            <input type="number" min={1} value={surrogateItrs} onChange={(e) => setSurrogateItrs(Number(e.target.value))} />
          </div>
          <div className="field">
            <label>Sampling</label>
            <select value={surrogateSampling} onChange={(e) => setSurrogateSampling(e.target.value)}>
              {["BoxSample", "CompactSample", "SphereSample"].map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </div>
          <div className="field">
            <label>min_random_evals</label>
            <input type="number" min={1} value={surrogateMinRandomEvals} onChange={(e) => setSurrogateMinRandomEvals(Number(e.target.value))} />
          </div>
          <span className="hint">
            The chosen surrogate tunes the hyperparameters of every pipeline the search evaluates; min_random_evals
            is how many random initial points are sampled before the surrogate is exploited.
          </span>
        </div>

        {temporalQ.data?.spec && (
          <div className="muted" style={{ marginTop: 12 }}>
            <strong>Temporal task.</strong> Horizon {temporalQ.data.spec.horizon ?? 1} step(s)
            {temporalQ.data.spec.freq ? `, frequency ${temporalQ.data.spec.freq}` : ""}
            {temporalQ.data.spec.series_id ? `, panel by “${temporalQ.data.spec.series_id}”` : ""}. The
            search scores one-step predictions with order-respecting splitters; multi-step (h ={" "}
            {temporalQ.data.spec.horizon ?? 1}) scores come from the{" "}
            <Link to="/evaluation">Rolling-origin backtest</Link> on the Evaluation page (direct
            strategy) — the forecast metrics in the Scoring list apply there, not to the search.
          </div>
        )}

        {runMut.isError && <ErrorNote error={runMut.error} />}

        <button className="btn primary" disabled={!task || runMut.isPending || experimentActive} onClick={onSubmit}>
          {runMut.isPending ? "Submitting…" : experimentActive ? "Experiment running…" : "Start experiment"}
        </button>
      </Card>
      </>)}

      {jobId && (
        <div id="experiment-job">
          <JobTracker
            jobId={jobId}
            onStatus={handleJobStatus}
            onResume={(resumedId) => {
              // Resume submits a new job that continues from the old
              // checkpoint; follow that job rather than the paused record.
              setJobId(resumedId);
              setResult(null);
              setActiveJob(null);
            }}
            onResult={(r) => {
              setResult(r as unknown as ExperimentResult);
              if (projectId && jobTask) {
                linkProjectJobMut.mutate({
                  completedJobId: jobId,
                  taskName: jobTask,
                  label: "experiment",
                });
                linkResultBundle(jobTask, r);
              }
            }}
          />
          <p className="muted">
            On completion the job result contains <code>model_version</code>, <code>train_score</code>,{" "}
            <code>top_pipelines</code>, <code>pareto</code> and the full <code>evaluation_history</code>. The new
            bundle appears under Model Bundles.
          </p>
        </div>
      )}

      {result && (
        <>
          {result.leakage_warnings && (
            <Card
              title="Leakage checks"
              sub={
                result.leakage_warnings.checked
                  ? "Advisory diagnostics for this split — findings qualify the score, they do not invalidate the fit."
                  : `Leakage diagnostics unavailable: ${result.leakage_warnings.reason ?? "unknown reason"}`
              }
            >
              {result.leakage_warnings.checked && (() => {
                const warnings = result.leakage_warnings!;
                const duplicates = warnings.duplicate_rows?.duplicate_rows ?? 0;
                const leakyColumns = warnings.target_leakage?.candidates ?? [];
                const temporalColumns = warnings.temporal_split?.columns ?? [];
                const findings = (duplicates > 0 ? 1 : 0) + leakyColumns.length + temporalColumns.length;
                return (
                  <>
                    <p className={findings > 0 ? "warn" : "muted"}>
                      {findings > 0
                        ? `${findings} advisory finding(s) — inspect them before treating the score as evidence.`
                        : "No duplicate rows across partitions, single-column target leaks or monotone-datetime splits were found."}
                    </p>
                    <ul className="muted">
                      <li>
                        {warnings.duplicate_rows?.checked
                          ? `Duplicate rows across train/validation: ${duplicates} of ${warnings.duplicate_rows.validation_rows ?? "?"} validation rows.`
                          : "Cross-split duplicates: not checked (no validation partition is registered)."}
                      </li>
                      {leakyColumns.length > 0 && (
                        <li>
                          Target-leakage candidates:{" "}
                          {leakyColumns
                            .map((c) => `${c.column} (${c.statistic} ${c.value})`)
                            .join(", ")}
                          .
                        </li>
                      )}
                      {temporalColumns.length > 0 && (
                        <li>
                          Monotone datetime column(s): {temporalColumns.join(", ")} — a random split
                          scores the model on observations outside its training period.
                        </li>
                      )}
                    </ul>
                    {warnings.caveats && warnings.caveats.length > 0 && (
                      <p className="muted">{warnings.caveats[0]}</p>
                    )}
                  </>
                );
              })()}
            </Card>
          )}

          <Card title="Top pipelines" sub="Best stored pipeline structures from this search — optimize any one of them in place.">
            <Table
              columns={["Pipeline", scoreHeader, ""]}
              rows={result.top_pipelines ?? []}
              keyOf={(row, i) => `${i}-${row.pipeline.join(",")}`}
              render={(row) => [
                <td key="p" className="mono">
                  {row.pipeline.map(shortName).join(" → ")}
                </td>,
                <td key="s">{fmtNum(toNatural(row.score))}</td>,
                <td key="a">
                  <button
                    className="btn"
                    disabled={optimizeMut.isPending}
                    onClick={() => optimizeMut.mutate({ seq: row.pipeline })}
                  >
                    Optimize this structure
                  </button>
                </td>,
              ]}
            />
            {optimizeMut.isError && <ErrorNote error={optimizeMut.error} />}
          </Card>

          {pipelineJobs.map((pj) => (
            <JobTracker
              key={pj.jobId}
              jobId={pj.jobId}
              onResult={(pipelineResult) => {
                if (projectId) {
                  linkProjectJobMut.mutate({
                    completedJobId: pj.jobId,
                    taskName: pj.taskName,
                    label: "optimize_pipeline",
                  });
                  linkResultBundle(pj.taskName, pipelineResult);
                }
              }}
            />
          ))}

          {historyPoints.length > 0 && (
            <Card
              title="Pareto frontier"
              sub={`${metricLabel} vs. per-candidate duration (${direction} is better); highlighted points are non-dominated (best ${metricLabel} for their cost).`}
            >
              <div style={{ height: 280 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 16, bottom: 8, left: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      type="number"
                      dataKey="duration"
                      name="Duration (s)"
                      domain={["auto", "auto"]}
                      tickFormatter={(v: number) => Number(v).toFixed(1)}
                    />
                    <YAxis type="number" dataKey="score" name={metricLabel} domain={["auto", "auto"]} width={64} />
                    <Tooltip cursor={{ strokeDasharray: "3 3" }} formatter={(value) => Number(value).toFixed(4)} />
                    <Scatter name="Candidates" data={historyPoints} fill="#9ca3af" opacity={0.55} />
                    {paretoPoints.length > 0 && (
                      <Scatter name="Frontier" data={paretoPoints} fill="#4f8cff" />
                    )}
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
              {paretoPoints.length > 0 && (
                <Table
                  columns={["Pipeline", scoreHeader, "Duration (s)"]}
                  rows={paretoPoints}
                  keyOf={(row, i) => `${i}-${row.pipeline.join(",")}`}
                  render={(row) => [
                    <td key="p" className="mono">
                      {row.pipeline.map(shortName).join(" → ")}
                    </td>,
                    <td key="s">{fmtNum(row.score)}</td>,
                    <td key="d">{fmtNum(row.duration)}</td>,
                  ]}
                />
              )}
            </Card>
          )}
        </>
      )}
    </div>
  );
}
