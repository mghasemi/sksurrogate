/**
 * Typed client for the SKSurrogate control-plane API.
 *
 * Requests default to a *same-origin* base ("") so the Vite dev server's
 * ``/api`` proxy (see vite.config.ts) forwards them to the backend. That keeps
 * the UI working wherever it is served from — http://localhost:5174, the
 * container's or host's LAN IP, or a forwarded/tunnel URL — and sidesteps both
 * CORS and mixed-content failures, because the browser only ever talks to its
 * own origin.
 *
 * Point at an absolute API URL instead by setting VITE_API_BASE_URL, or with a
 * runtime override saved from the Settings page (see setApiBase).
 */

/** Same-origin by default: the dev server proxies /api to the backend. */
const DEFAULT_BASE = "";

/** Explicitly configured base, or "" for same-origin. */
function configuredBase(): string {
  const env = import.meta.env.VITE_API_BASE_URL as string | undefined;
  return (localStorage.getItem("sksurrogate_api_base") || env || DEFAULT_BASE).replace(/\/+$/, "");
}

/** Base used to build request URLs ("" means same-origin). */
function base(): string {
  return configuredBase();
}

/** The configured API base; an empty string means "this page's own origin". */
export function getApiBase(): string {
  return configuredBase();
}

/**
 * Absolute API base (never empty), for URLs that need a scheme — WebSocket
 * handshakes and read-only display. Falls back to the page's own origin, which
 * is what the dev-server proxy answers on.
 */
export function getEffectiveApiBase(): string {
  return configuredBase() || window.location.origin;
}

/** Save an absolute API base; an empty value clears the override (back to same-origin). */
export function setApiBase(url: string): void {
  const trimmed = url.replace(/\/+$/, "");
  if (trimmed) localStorage.setItem("sksurrogate_api_base", trimmed);
  else localStorage.removeItem("sksurrogate_api_base");
}

/** Shared API key, sent as an X-API-Key header (and WS query param) when the server requires one. */
export function getApiKey(): string {
  return localStorage.getItem("sksurrogate_api_key") || "";
}

export function setApiKey(key: string): void {
  if (key.trim()) localStorage.setItem("sksurrogate_api_key", key.trim());
  else localStorage.removeItem("sksurrogate_api_key");
}

function authHeaders(): Record<string, string> {
  const key = getApiKey();
  return key ? { "X-API-Key": key } : {};
}

export class ApiError extends Error {
  status: number;
  /** Machine-readable reason code from the server's ``X-Reason`` header, if sent. */
  reason?: string;
  constructor(status: number, message: string, reason?: string) {
    super(message);
    this.status = status;
    if (reason) this.reason = reason;
  }
}

/**
 * Retry predicate for queries where a 404 means "nothing registered yet"
 * rather than a real failure — retry everything except not-found responses.
 * TanStack Query v5 invokes this as (failureCount, error), so the error is
 * the SECOND argument; treating the first arg as the error would make every
 * 404 retry forever and leave queries stuck in isLoading.
 */
export const retryUnlessNotFound = (_failureCount: number, err: unknown): boolean =>
  !(err instanceof ApiError && err.status === 404);

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers = authHeaders();
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const res = await fetch(`${base()}${path}`, {
    method,
    // The browser session is an HttpOnly cookie; same-origin calls attach it by
    // default, and "include" also covers an explicitly configured API base.
    credentials: "include",
    headers: Object.keys(headers).length ? headers : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = (await res.json()) as { detail?: unknown };
      if (typeof data.detail === "string") {
        detail = data.detail;
      } else if (Array.isArray(data.detail)) {
        // FastAPI/pydantic validation errors arrive as a list of
        // {loc, msg, type}; JSON-dumping that into an error note is unreadable
        // and hides which field was wrong, so render "field: message" pairs.
        detail = data.detail
          .map((item) => {
            const entry = item as { loc?: unknown[]; msg?: string };
            const field = Array.isArray(entry.loc)
              ? entry.loc.filter((part) => part !== "body").join(".")
              : "";
            return `${field || "request"}: ${entry.msg ?? JSON.stringify(item)}`;
          })
          .join("; ");
      } else if (data.detail !== undefined) {
        detail = JSON.stringify(data.detail);
      }
    } catch {
      /* non-JSON error body */
    }
    // Machine-readable refusal code for UIs to branch on (e.g. prediction
    // intervals requested against a classification bundle).
    const reason = res.headers.get("X-Reason") ?? undefined;
    throw new ApiError(res.status, `${method} ${path} -> ${res.status}: ${detail}`, reason);
  }
  return (await res.json()) as T;
}

const get = <T>(path: string) => request<T>("GET", path);
const post = <T>(path: string, body?: unknown) => request<T>("POST", path, body ?? {});
const put = <T>(path: string, body?: unknown) => request<T>("PUT", path, body ?? {});
const patch = <T>(path: string, body?: unknown) => request<T>("PATCH", path, body ?? {});
const del = <T>(path: string) => request<T>("DELETE", path);

/**
 * `multipart/form-data` POST with the same error contract as `request`.
 *
 * The `Content-Type` header is deliberately NOT set: the browser has to add the
 * boundary itself, and setting it by hand makes FastAPI see a body it cannot
 * parse. Cookie auth still applies, so `credentials: "include"` stays.
 */
async function requestForm<T>(path: string, form: FormData): Promise<T> {
  const res = await fetch(`${base()}${path}`, {
    method: "POST",
    credentials: "include",
    headers: Object.keys(authHeaders()).length ? authHeaders() : undefined,
    body: form,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = (await res.json()) as { detail?: unknown };
      if (typeof data.detail === "string") detail = data.detail;
      else if (data.detail !== undefined) detail = JSON.stringify(data.detail);
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, `POST ${path} -> ${res.status}: ${detail}`, res.headers.get("X-Reason") ?? undefined);
  }
  return (await res.json()) as T;
}

/* ------------------------------------------------------------------ */
/* Shared shapes                                                       */
/* ------------------------------------------------------------------ */

export type JobStatus =
  | "queued"
  | "running"
  | "paused"
  | "cancelled"
  | "interrupted"
  | "timed_out"
  | "completed"
  | "failed";

export interface JobRecord {
  job_id: string;
  task_name: string;
  /** Human name: the user's custom `label`, or the API's auto-generated fallback. */
  display_name?: string;
  /** User-chosen name; null means the auto name is used. */
  label?: string | null;
  /** Set when the job was renamed after submission. */
  aliased_at?: string | null;
  aliased_by?: string | null;
  kind: "sensitivity" | "experiment" | "retraining" | string;
  backend?: "local" | "dask";
  status: JobStatus;
  created_at: string;
  updated_at: string;
  /** Refreshed every ~10 s while a job is live; stale means the worker stalled. */
  heartbeat_at?: string | null;
  result: Record<string, unknown> | null;
  error: string | null;
  /** Present when the job can be resumed (saved request + checkpoint). */
  resumable?: boolean;
  /**
   * Whether the ``*.eoa`` checkpoint a resume needs is on disk. ``null`` means the
   * job is still running (it may yet write one); ``false`` means resume can only
   * answer 409, so the UI does not offer it.
   */
  checkpoint_ready?: boolean | null;
  /** Set while a stop request is pending / once it was honoured. */
  stop?: { mode: "pause" | "cancel"; requested_by?: string | null; requested_at?: string | null; stopped_at?: string | null };
  stop_requested_at?: string | null;
  stop_mode?: "pause" | "cancel" | null;
  stop_requested_by?: string | null;
  paused_at?: string | null;
  cancelled_at?: string | null;
  interrupted_at?: string | null;
  /** Present when the job was stopped by its wall-clock budget. */
  timeout?: { limit_s?: number | null; hit_at?: string; elapsed_s?: number } | null;
  /** Set on process-isolated jobs: how long they may run before being killed. */
  deadline_s?: number | null;
  isolation?: "thread" | "process" | string;
  elapsed_seconds?: number | null;
}

export interface MetricProvenance {
  source: string;
  recorded_at?: string;
  horizon?: number;
  n_splits?: number;
  step?: number;
  strategy?: string;
  scoring?: string | null;
  scope?: string;
}

export interface BundleSummary {
  task_name: string;
  model_version: string;
  /** Optional human name stored with the bundle at training time. */
  label?: string | null;
  created_at: string;
  schema: Record<string, { dtype: string }>;
  metrics: Record<string, number>;
  /** Where each non-training metric came from (e.g. a rolling-origin backtest). */
  metrics_provenance?: Record<string, MetricProvenance>;
  dependencies: unknown[];
  dataset_fingerprint: string | null;
  owner: string | null;
  run_id: string | null;
  audit_events: Array<Record<string, unknown>>;
}

export interface PartitionInfo {
  source_uri?: string | null;
  ingestion_timestamp: string;
  fingerprint: string;
  rows: number;
  columns: string[];
  target?: string;
  feature_count?: number;
}

/* ------------------------------------------------------------------ */
/* Health                                                              */
/* ------------------------------------------------------------------ */

export const health = () => get<{ status: string; version?: string }>("/api/health");

/* ------------------------------------------------------------------ */
/* Tasks                                                               */
/* ------------------------------------------------------------------ */

/** Known task names discovered across the API storage layout. */
export const listTasks = () => get<{ tasks: string[] }>("/api/tasks");

/**
 * Probe whether the server enforces the shared API key. `/api/health` is never
 * gated, so a cheap protected endpoint (`GET /api/tasks`) stands in for it:
 * 401 means a key is required, any other success means open. Connection errors
 * are rethrown — we do not guess the auth state of an unreachable server (the
 * Settings page's health card already surfaces that failure).
 */
export async function probeAuthMode(): Promise<"open" | "required"> {
  try {
    await listTasks();
    return "open";
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) return "required";
    throw err;
  }
}

/* ------------------------------------------------------------------ */
/* Datasets                                                            */
/* ------------------------------------------------------------------ */

export interface RegisterDatasetResponse {
  task_name: string;
  partition: string;
  target: string;
  rows: number;
  columns: string[];
  dataset_fingerprint: string | null;
  dataset_schema: Record<string, unknown> | null;
  dataset_deduced_types?: Record<string, string>;
  deduced_types: Record<string, string>;
  /** Columns marked ignored at registration time. */
  ignored_columns?: string[];
  /** Name-based PII / sensitive-column scan of the uploaded frame (Phase 2.4). */
  sensitive_scan?: SensitiveScanReport;
}

export interface DatasetMetadata {
  task_name: string;
  target_name: string | null;
  /**
   * Declared problem type. Null for a task registered before the declaration
   * existed; `problem_type_inferred` still shows what the data suggests.
   */
  problem_type?: "regression" | "classification" | null;
  problem_type_source?: "inferred" | "user" | null;
  problem_type_reason?: string | null;
  problem_type_inferred?: "regression" | "classification" | null;
  /** Time structure is a separate axis: declared, with its spec, or not. */
  temporal?: { declared: boolean; spec: Record<string, unknown> | null };
  dataset_fingerprint: string | null;
  dataset_columns: string[] | null;
  dataset_schema: Record<string, unknown> | null;
  dataset_deduced_types?: Record<string, string> | null;
  dataset_feature_count: number | null;
  /** Columns excluded from experiments, analyses and other modeling paths. */
  ignored_columns?: string[] | null;
  /** `dataset_feature_count` minus the ignored feature columns. */
  effective_feature_count?: number | null;
  partitions: Record<string, PartitionInfo>;
}

export interface IgnoredColumnsResponse {
  task_name: string;
  target: string | null;
  ignored_columns: string[];
  effective_features: string[];
  effective_feature_count: number;
}

/**
 * Replace the task's ignored-column list. Ignored columns stay in the stored
 * CSV but are dropped by experiments, analyses, profiles and synthetic data.
 */
export const setIgnoredColumns = (task: string, columns: string[]) =>
  put<IgnoredColumnsResponse>(
    `/api/datasets/${encodeURIComponent(task)}/ignored-columns`,
    { columns },
  );

export interface DatasetPreview {
  task_name: string;
  partition: string;
  rows: Array<Record<string, unknown>>;
}

/** Phase 5.1: schema preview of an uploaded CSV, without persisting anything. */
export interface DatasetInspectResponse {
  task_name: string;
  rows: number;
  columns: string[];
  deduced_types: Record<string, string>;
  target_candidates: string[];
  sensitive_scan?: SensitiveScanReport;
}

/** Phase 5.2: pre-flight validation result for an upload or stored partition. */
export interface DatasetValidationResponse {
  task_name: string;
  source: string;
  valid: boolean;
}

/** Phase 5.3: one generated synthetic sample file. */
export interface SyntheticFileEntry {
  name: string;
  path: string;
  rows: number;
}

export interface GenerateSyntheticResponse {
  task_name: string;
  path: string;
  partition: string;
  rows: number;
  columns: string[];
  preview: Array<Record<string, unknown>>;
}

export interface SyntheticListResponse {
  task_name: string;
  files: SyntheticFileEntry[];
  preview: { file: string; columns: string[]; rows: Array<Record<string, unknown>> } | null;
}

async function uploadDataset(
  path: string,
  form: FormData,
): Promise<unknown> {
  const res = await fetch(`${base()}${path}`, { method: "POST", headers: authHeaders(), body: form });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = (await res.json()) as { detail?: string };
      if (data.detail) detail = data.detail;
    } catch {
      /* ignore */
    }
    throw new ApiError(res.status, `POST ${path} -> ${res.status}: ${detail}`);
  }
  return res.json();
}

export async function inspectDataset(
  taskName: string,
  file: File,
): Promise<DatasetInspectResponse> {
  const form = new FormData();
  form.append("file", file);
  return (await uploadDataset(
    `/api/datasets/${encodeURIComponent(taskName)}/inspect`,
    form,
  )) as DatasetInspectResponse;
}

export async function validateDataset(
  taskName: string,
  body: { file?: File; partition?: string },
): Promise<DatasetValidationResponse> {
  const form = new FormData();
  if (body.file) form.append("file", body.file);
  if (body.partition) form.append("partition", body.partition);
  return (await uploadDataset(
    `/api/datasets/${encodeURIComponent(taskName)}/validate`,
    form,
  )) as DatasetValidationResponse;
}

export async function registerDataset(
  taskName: string,
  target: string,
  partition: string,
  file: File,
  options?: {
    type_overrides?: Record<string, string>;
    binarize_label?: boolean;
    /** Feature columns excluded from every modeling path for this task. */
    ignored_columns?: string[];
  },
): Promise<RegisterDatasetResponse> {
  const form = new FormData();
  form.append("target", target);
  form.append("partition", partition);
  form.append("file", file);
  if (options?.type_overrides && Object.keys(options.type_overrides).length) {
    form.append("type_overrides", JSON.stringify(options.type_overrides));
  }
  if (options?.ignored_columns?.length) {
    form.append("ignored_columns", JSON.stringify(options.ignored_columns));
  }
  if (options?.binarize_label) form.append("binarize_label", "true");
  return (await uploadDataset(
    `/api/datasets/${encodeURIComponent(taskName)}/register`,
    form,
  )) as RegisterDatasetResponse;
}

export const getDatasetMetadata = (task: string) =>
  get<DatasetMetadata>(`/api/datasets/${encodeURIComponent(task)}`);

/* ------------------------------------------------------------------ */
/* Data preprocessing                                                  */
/* ------------------------------------------------------------------ */

export interface PreprocessingColumn {
  column: string;
  dtype: string;
  deduced_type?: string | null;
  ignored: boolean;
  is_target: boolean;
  missing: number;
  missing_pct: number;
  unique: number;
  constant: boolean;
  all_missing: boolean;
  numeric_summary: {
    count: number;
    mean: number | null;
    std: number | null;
    min: number | null;
    q25: number | null;
    q50: number | null;
    q75: number | null;
    max: number | null;
  } | null;
  top_values: Array<{ value: string; count: number; share: number }> | null;
}

export interface ImputationMethod {
  name: string;
  label: string;
  numeric_only: boolean;
  params: Array<{
    name: string;
    kind: "string" | "int";
    required?: boolean;
    default?: unknown;
    min?: number;
    max?: number;
    help?: string;
  }>;
}

export interface PreprocessingOverview {
  task_name: string;
  partition: string;
  target: string;
  /** Task axes: the page describes stored columns, but the model may see generated ones. */
  problem_type?: "regression" | "classification" | null;
  problem_type_source?: "inferred" | "user" | null;
  temporal?: { declared: boolean; spec: Record<string, unknown> | null };
  rows: number;
  columns: string[];
  ignored_columns: string[];
  deduced_types: Record<string, string>;
  missing: {
    rows: number;
    columns: PreprocessingColumn[];
    total_cells: number;
    missing_cells: number;
    missing_pct: number;
    rows_with_any_missing: number;
    rows_with_any_missing_pct: number;
    complete_rows: number;
    complete_pct: number;
    target_missing: number;
  };
  quality: {
    duplicate_rows: { count: number; rate: number; scope: string };
    constant_features: string[];
    all_missing_features: string[];
    duplicate_features: Array<{ feature: string; duplicate_of: string }>;
    scope: string;
  } | null;
  missingness_patterns: {
    method: string;
    pattern_limit: number;
    patterns: Array<{ missing_features: string[]; count: number; proportion: number }>;
    other_count: number;
    scope: string;
  } | null;
  target_profile: Record<string, unknown> | null;
  row_sampling: Record<string, unknown> | null;
  profile_features_truncated: number;
  /* EDA blocks forwarded from SKSurrogate.dataset_profile (Tier 1). */
  column_profiles: EdaColumn[];
  feature_count: number | null;
  feature_limit: number | null;
  target_associations: AssociationEntry[];
  feature_associations: FeatureAssociationEntry[];
  feature_associations_truncated: number;
  association_limit: number;
  rank_associations: RankAssociations | null;
  multicollinearity: Multicollinearity | null;
  group_comparisons: Record<string, unknown> | null;
  target_composition: TargetComposition | null;
  quality_flags: QualityFlags;
  missing_mechanism: MissingMechanism;
  type_audit: TypeAudit;
  formal_tests: FormalTests;
  effect_sizes: EffectSizes;
  stability: StabilityReport;
  preview: Array<Record<string, unknown>>;
  methods: ImputationMethod[];
  clip_methods: ClipMethod[];
}

/** Anderson-Darling normality tests (``api/eda.py::formal_tests``). */
export interface FormalTests {
  rows: number;
  sampled: boolean;
  alpha: number;
  method: string;
  scope: string;
  caveat: string;
  columns: Array<{
    column: string;
    n: number;
    statistic: number | null;
    p_value: number | null;
    critical_value: number | null;
    significance_level?: number;
    rejects_normality: boolean | null;
    reason: string | null;
  }>;
}

/** Standardized effect sizes with bootstrap intervals. */
export interface EffectSizes {
  grouping: string | null;
  rows?: number;
  sampled?: boolean;
  groups?: Array<{ label: string; rows: number }>;
  bootstrap?: number;
  subsample?: number;
  scope?: string;
  interpretation: string;
  reason?: string | null;
  comparisons: Array<{
    feature: string;
    group_a: string;
    group_b: string;
    n_a?: number;
    n_b?: number;
    cohens_d: number | null;
    cohens_d_ci: [number, number] | null;
    cliffs_delta: number | null;
    cliffs_delta_ci: [number, number] | null;
    median_difference?: number;
    direction: string | null;
  }>;
}

/** Summary-statistic stability between two random halves. */
export interface StabilityReport {
  rows: number;
  sampled?: boolean;
  half_rows?: number;
  effective_rows: number;
  reason?: string;
  scope?: string;
  interpretation: string;
  max_relative_difference: number | null;
  columns: Array<{
    column: string;
    kind: string;
    scale?: number;
    max_share_difference?: number;
    relative_differences?: Record<string, number>;
    max_relative_difference: number;
  }>;
}

/** Advisory pre-flight report for a pending experiment submission. */
export interface PreflightMessage {
  code: string;
  severity: "info" | "warn" | "err";
  message: string;
  columns: string[];
}

export interface PreflightReport {
  task_name: string;
  partition: string;
  rows: number;
  sampled: boolean;
  target: string;
  active_features: number;
  effective_rows: number;
  complete_rows: number;
  messages: PreflightMessage[];
  warnings: PreflightMessage[];
  hints: PreflightMessage[];
  has_warnings: boolean;
  blocking: false;
  scope: string;
  thresholds: Record<string, number>;
  interpretation: string;
}

/** Partition-to-partition drift report. */
export interface PartitionDrift {
  task_name: string;
  partition: string;
  reference: string;
  target: string | null;
  reference_rows: number;
  current_rows: number;
  sampled: boolean;
  scope: string;
  caveats: string[];
  numeric: Array<{
    column: string;
    n_reference?: number;
    n_current?: number;
    ks_statistic?: number;
    ks_p_value?: number;
    psi?: number;
    mean_reference?: number;
    mean_current?: number;
    shift_in_pooled_sd?: number;
    reason: string | null;
  }>;
  categorical: Array<{
    column: string;
    chi2?: number;
    p_value?: number;
    cramers_v?: number | null;
    total_variation?: number;
    levels?: number;
    reason: string | null;
  }>;
}

/** Tier-2 data-quality diagnostics (``api/eda.py::quality_flags``). */
export interface QualityFlag {
  kind: string;
  severity: "info" | "warn" | "err";
  column: string | null;
  detail: string;
}

export interface OutlierRow {
  column: string;
  count: number;
  median: number | null;
  iqr_count: number;
  iqr_rate: number;
  iqr_lower_fence: number | null;
  iqr_upper_fence: number | null;
  mad: number;
  mad_bound: number;
  mad_count: number;
  mad_rate: number;
}

export interface QualityFlags {
  rows: number;
  sampled: boolean;
  scope: string;
  feature_count: number;
  identifier_columns: Array<{
    column: string;
    unique_ratio: number;
    distinct: number;
    reason: string;
  }>;
  high_cardinality: Array<{ column: string; unique_ratio: number; levels: number }>;
  quasi_constant: Array<{ column: string; top_value: string; top_share: number }>;
  date_like_columns: Array<{ column: string; unique_ratio: number }>;
  numeric_text_columns: Array<{ column: string; unique_ratio: number }>;
  near_duplicate_columns: Array<{
    feature: string;
    duplicate_of: string;
    method: string;
    value?: number;
  }>;
  leakage: QualityFlag[];
  outliers: OutlierRow[];
  duplicates: {
    exact_rows: number;
    feature_duplicates: number;
    conflicting_label_groups: number;
    conflicting_label_rows: number;
  };
  flags: QualityFlag[];
  thresholds: Record<string, number>;
  interpretation: string;
}

/** Missingness structure plus Little's MCAR test (``api/eda.py``). */
export interface MissingMechanism {
  rows: number;
  sampled: boolean;
  columns: string[];
  complete_rows: number;
  scope: string;
  shifts: Array<{
    missing_column: string;
    numeric_column: string;
    mean_observed: number;
    mean_missing: number;
    standardized_difference: number;
    rows_missing: number;
  }>;
  shifts_truncated: number;
  pattern_correlations: Array<{ feature_a: string; feature_b: string; phi: number }>;
  pattern_correlations_truncated: number;
  mcar: {
    statistic: number | null;
    df: number | null;
    p_value: number | null;
    reason: string | null;
    patterns?: number;
    rows?: number;
    columns?: number;
    method?: string;
  } | null;
  interpretation: string;
}

/** Dtype/value mismatches (``api/eda.py::semantic_audit``). */
export interface TypeAudit {
  rows: number;
  sampled: boolean;
  scope: string;
  issues: Array<{
    column: string;
    issue: string;
    detail: string;
    examples: string[];
    severity: string;
  }>;
  interpretation: string;
}

/** Numeric distribution block returned by ``dataset_profile``. */
export interface EdaNumericDistribution {
  count: number;
  non_finite_count: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  q25: number | null;
  median: number | null;
  q75: number | null;
  max: number | null;
  median_absolute_deviation: number | null;
  skewness: number | null;
  excess_kurtosis: number | null;
  iqr_outlier_count: number;
  iqr_outlier_rate: number | null;
  iqr_lower_fence: number | null;
  iqr_upper_fence: number | null;
}

export interface EdaCategoricalDistribution {
  count: number;
  unique: number;
  top: Array<{ value: string; count: number; proportion: number }>;
  other_count: number;
}

/** One profiled feature column, as returned by ``dataset_profile``. */
export interface EdaColumn {
  column: string;
  dtype: string;
  kind: "numeric" | "categorical";
  missing_count: number;
  missing_rate: number;
  unique_count: number;
  constant: boolean;
  all_missing: boolean;
  distribution: EdaNumericDistribution | EdaCategoricalDistribution;
}

export interface AssociationEntry {
  feature: string;
  method: string;
  value: number | null;
}

export interface FeatureAssociationEntry {
  feature_a: string;
  feature_b: string;
  method: string;
  value: number | null;
}

export interface RankAssociations {
  target: Array<{ feature: string; method: string; value: number; n: number }>;
  features: Array<{
    feature_a: string;
    feature_b: string;
    method: string;
    value: number;
    n: number;
  }>;
  interpretation: string;
}

export interface Multicollinearity {
  numeric_features: string[];
  complete_case_rows: number;
  condition_number: number | null;
  condition_number_reason?: string;
  vif: Array<{
    feature: string;
    value: number | null;
    r_squared: number;
    reason?: string;
  }>;
  scope: string;
  interpretation: string;
}

/**
 * Exact target composition. ``categorical`` carries class counts and the fold
 * count stratified k-fold can actually reach; ``numeric`` carries shape
 * statistics only (``binary_like`` flags a 0/1 float column).
 */
export type TargetComposition =
  | {
      kind: "categorical";
      rows: number;
      missing: number;
      distinct_classes: number;
      classes: Array<{ label: string; count: number; share: number }>;
      classes_truncated: number;
      min_class_count?: number;
      max_class_count?: number;
      minority_share?: number;
      imbalance_ratio?: number | null;
      recommended_folds?: number | null;
      stratification_feasible?: boolean;
      scope: string;
      interpretation: string;
    }
  | {
      kind: "numeric";
      rows: number;
      missing: number;
      distinct_values: number;
      binary_like: boolean;
      distribution: EdaNumericDistribution | null;
      scope: string;
      interpretation: string;
    };

export interface ClipMethod {
  name: string;
  label: string;
  params: Array<{
    name: string;
    kind: "float";
    default?: number;
    min?: number;
    max?: number;
    help?: string;
  }>;
}

export interface EncodingColumn {
  column: string;
  dtype: string;
  /** ``generated`` marks a temporal-design column (numeric by construction). */
  kind: "numeric" | "categorical" | "datetime" | "text" | "generated";
  encoding: string;
  /** Builder provenance for a generated column (``lag``, ``roll_mean``, ``calendar``). */
  op?: string | null;
  shift?: number | null;
  cardinality: number;
  missing: number;
  output_feature_count: number;
  output_columns: string[];
  output_columns_truncated: number;
  high_cardinality: boolean;
}

export interface EncodingPreview {
  input_features: string[];
  input_feature_count: number;
  output_features: string[];
  output_feature_count: number;
  shown_output_features: string[];
  preview: Array<Record<string, unknown>>;
  /** One label per preview row (the forecast origin) when the rows have an identity. */
  preview_labels?: string[];
  preview_label_name?: string | null;
  per_column: EncodingColumn[];
  sampled: boolean;
  sample_rows: number;
  notes: string[];
  /** ``temporal_design`` when the matrix is generated from a temporal spec. */
  feature_source?: string;
  temporal?: {
    temporal_spec?: Record<string, unknown>;
    feature_specs?: Array<Record<string, unknown>>;
  } | null;
  rows_dropped?: number;
}

export interface ClipColumnReport {
  lower: number | null;
  upper: number | null;
  clipped_low: number;
  clipped_high: number;
  clipped: number;
  clipped_pct: number;
  before: PreprocessingColumn["numeric_summary"];
  after: PreprocessingColumn["numeric_summary"];
}

export interface ClipReport {
  task_name?: string;
  partition?: string;
  output_partition?: string;
  written?: boolean;
  method: string;
  params: Record<string, unknown>;
  columns: string[];
  rows: number;
  cells_clipped: number;
  columns_report: Record<string, ClipColumnReport>;
  dataset_fingerprint?: string | null;
}

export interface DuplicateTargetDistribution {
  kind: "categorical" | "numeric";
  values?: Array<{ value: string; count: number; share: number }>;
  summary?: PreprocessingColumn["numeric_summary"];
}

export interface DuplicateAnalysis {
  task_name?: string;
  partition?: string;
  /** Columns that define a duplicate. */
  features: string[];
  /** ``temporal_identity`` when the key is (series, time) rather than feature columns. */
  key_kind?: "features" | "temporal_identity";
  temporal_columns?: string[];
  keep: "first" | "last";
  target: string;
  sampled: boolean;
  rows_before: number;
  rows_after: number;
  rows_removed: number;
  rows_removed_pct: number;
  duplicate_rows: number;
  duplicate_groups: number;
  removable_rows: number;
  full_duplicate_rows: number;
  conflicting_label_groups: number;
  conflicting_label_rows: number;
  target_before: DuplicateTargetDistribution;
  target_after: DuplicateTargetDistribution;
  target_shift: {
    value: string | null;
    share_before: number;
    share_after: number;
    delta: number;
  } | null;
  numeric_shift: Record<
    string,
    {
      before: PreprocessingColumn["numeric_summary"];
      after: PreprocessingColumn["numeric_summary"];
      mean_delta: number | null;
      mean_delta_pct: number | null;
    }
  >;
  warnings: string[];
  written?: boolean;
  output_partition?: string;
  dataset_fingerprint?: string | null;
}

export interface ImputationReport {
  task_name: string;
  partition: string;
  output_partition: string;
  written: boolean;
  method: string;
  columns: string[];
  rows_before: number;
  rows_after: number;
  rows_dropped: number;
  missing_before: Record<string, number>;
  missing_after: Record<string, number>;
  cells_imputed: number;
  target_missing_before: number;
  target_missing_after: number;
  numeric_shift: Record<
    string,
    { before: PreprocessingColumn["numeric_summary"]; after: PreprocessingColumn["numeric_summary"] }
  >;
  categorical_shift: Record<
    string,
    {
      before: Array<{ value: string; count: number; share: number }>;
      after: Array<{ value: string; count: number; share: number }>;
    }
  >;
  dataset_fingerprint?: string | null;
  csv_path?: string;
}

export const getPreprocessing = (task: string, partition: string) =>
  get<PreprocessingOverview>(
    `/api/datasets/${encodeURIComponent(task)}/${encodeURIComponent(partition)}/preprocessing`,
  );

/** Feature-level shift between a partition and a reference partition. */
export const getPartitionDrift = (task: string, partition: string, reference: string) =>
  get<PartitionDrift>(
    `/api/datasets/${encodeURIComponent(task)}/${encodeURIComponent(partition)}/partition-drift` +
      `?reference=${encodeURIComponent(reference)}`,
  );

/** Self-contained Markdown EDA report (rendered server-side). */
export const getEdaReport = (task: string, partition: string) =>
  get<{ task_name: string; partition: string; generated_at: string; markdown: string }>(
    `/api/datasets/${encodeURIComponent(task)}/${encodeURIComponent(partition)}/eda-report`,
  );

/** Compile and download the selected partition's EDA PDF or LaTeX sources. */
export async function downloadEdaLatex(task: string, partition: string, format: "pdf" | "zip"): Promise<void> {
  const path = `/api/datasets/${encodeURIComponent(task)}/${encodeURIComponent(partition)}/eda-report/${format}`;
  return downloadReport(path, `eda-${task}-${partition}.${format}`);
}

async function downloadReport(path: string, filename: string): Promise<void> {
  const res = await fetch(`${base()}${path}`, { credentials: "include", headers: authHeaders() });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = (await res.json()) as { detail?: unknown };
      if (typeof data.detail === "string") detail = data.detail;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, `GET ${path} -> ${res.status}: ${detail}`);
  }
  const url = URL.createObjectURL(await res.blob());
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export const runExplainReport = (task: string, settings: {
  max_rows: number;
  stability_samples: number;
  ale_bins: number;
  row_index: number;
  row_orders: number;
  alpha: number;
  group_by: string | null;
}) => post<{ job_id: string; status: string }>(
  `/api/reports/${encodeURIComponent(task)}/explain`, settings,
);

export function downloadExplainReport(task: string, jobId: string, format: "pdf" | "zip"): Promise<void> {
  const path = `/api/reports/${encodeURIComponent(task)}/${encodeURIComponent(jobId)}/${format}`;
  return downloadReport(path, `explainability-${task}.${format}`);
}

/** Advisory pre-flight warnings/hints for a pending experiment run. */
export const getPreflight = (task: string, partition?: string) =>
  get<PreflightReport>(
    `/api/datasets/${encodeURIComponent(task)}/preflight${partition ? `?partition=${encodeURIComponent(partition)}` : ""}`,
  );

export interface ImputeRequest {
  partition: string;
  method: string;
  columns?: string[] | null;
  params?: Record<string, unknown>;
  output_partition?: string | null;
  preview_only?: boolean;
  drop_missing_target?: boolean;
}

/** Compute an imputed copy (preview_only) or write it as a NEW partition. */
export const imputeDataset = (task: string, body: ImputeRequest) =>
  post<ImputationReport>(`/api/datasets/${encodeURIComponent(task)}/impute`, body);

export const getEncodingPreview = (
  task: string,
  partition: string,
  sampleRows = 1000,
  maxOutputs = 40,
  /** Temporal tasks only: ``make_supervised`` builder kwargs to reproduce the model's design. */
  features?: Record<string, unknown>,
) => {
  const design = features ? `&features=${encodeURIComponent(JSON.stringify(features))}` : "";
  return get<EncodingPreview>(
    `/api/datasets/${encodeURIComponent(task)}/${encodeURIComponent(partition)}/encoding-preview?sample_rows=${sampleRows}&max_outputs=${maxOutputs}${design}`,
  );
};

export interface ClipRequest {
  partition: string;
  method: string;
  columns?: string[] | null;
  params?: Record<string, unknown>;
  output_partition?: string | null;
  preview_only?: boolean;
}

/** Winsorize numeric features; preview_only computes the report without writing. */
export const clipDataset = (task: string, body: ClipRequest) =>
  post<ClipReport>(`/api/datasets/${encodeURIComponent(task)}/clip`, body);

export const getDuplicates = (task: string, partition: string, maxRows = 20000) =>
  get<DuplicateAnalysis>(
    `/api/datasets/${encodeURIComponent(task)}/${encodeURIComponent(partition)}/duplicates?max_rows=${maxRows}`,
  );

export interface DeduplicateRequest {
  partition: string;
  columns?: string[] | null;
  keep?: "first" | "last";
  output_partition?: string | null;
  preview_only?: boolean;
}

/** Drop exact feature-duplicate rows; always returns the impact report. */
export const deduplicateDataset = (task: string, body: DeduplicateRequest) =>
  post<DuplicateAnalysis>(`/api/datasets/${encodeURIComponent(task)}/deduplicate`, body);

export const previewDataset = (task: string, partition: string, limit = 20) =>
  get<DatasetPreview>(
    `/api/datasets/${encodeURIComponent(task)}/${encodeURIComponent(partition)}/preview?limit=${limit}`,
  );

/** Phase 5.3: generate a synthetic sample from a registered partition. */
export const generateSynthetic = (task: string, body: {
  num?: number;
  partition?: string | null;
  distribution_type?: "marginal" | "joint";
  default_rv?: string;
  type_overrides?: Record<string, string> | null;
}) => post<GenerateSyntheticResponse>(
  `/api/datasets/${encodeURIComponent(task)}/synthetic`,
  { num: 100, distribution_type: "marginal", default_rv: "uniform", ...body },
);

export const listSynthetic = (task: string, limit = 50) =>
  get<SyntheticListResponse>(
    `/api/datasets/${encodeURIComponent(task)}/synthetic?limit=${limit}`,
  );

export async function downloadSynthetic(task: string, filename: string): Promise<void> {
  const path = `/api/datasets/${encodeURIComponent(task)}/synthetic/${encodeURIComponent(filename)}`;
  const res = await fetch(`${base()}${path}`, { headers: authHeaders() });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = (await res.json()) as { detail?: unknown };
      if (typeof data.detail === "string") detail = data.detail;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, `GET ${path} -> ${res.status}: ${detail}`);
  }
  const objectUrl = URL.createObjectURL(await res.blob());
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = filename;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

/** A scikit-learn cross-validation splitter spec (see SKSurrogate.mltrace.cv_to_spec). */
export type CVSpec = { type: string; [param: string]: unknown } | number;

/** One editable constructor parameter of a CV splitter. */
export interface CVParamDef {
  name: string;
  kind: "int" | "float" | "bool";
  default: unknown;
}

export interface CVOptionsResponse {
  task_name: string;
  options: string[];
  /** Order-respecting splitters only; the legal set once a temporal spec is declared. */
  temporal_options?: string[];
  /** Constructor parameters per splitter, for rendering editable fields. */
  param_defs?: Record<string, CVParamDef[]>;
  current: CVSpec;
  stored: boolean;
}

export const getDatasetCV = (task: string) =>
  get<CVOptionsResponse>(`/api/datasets/${encodeURIComponent(task)}/cv`);

export const setDatasetCV = (task: string, spec: CVSpec, params?: Record<string, unknown>) =>
  request<{ task_name: string; cv: CVSpec }>("PUT", `/api/datasets/${encodeURIComponent(task)}/cv`, {
    spec,
    ...(params ? { params } : {}),
  });

/* ------------------------------------------------------------------ */
/* Temporal (forecasting) declarations                                 */
/* ------------------------------------------------------------------ */

/** Temporal structure declaration, mirroring SKSurrogate.TemporalSpec. */
export interface TemporalSpecState {
  time_column: string;
  series_id?: string | null;
  freq?: string | null;
  horizon?: number;
  order?: "increasing" | "decreasing";
  gap_tolerance?: number;
  /** strptime format for ambiguous timestamp text (e.g. day-first input). */
  time_format?: string | null;
  /**
   * ISO timestamp of each series' first row, for period labels ("1-Jan", "Q1")
   * that carry no year. Requires `freq`; the column values are not parsed.
   */
  period_start?: string | null;
}

/** One series' summary inside a per-partition validation report. */
export interface TemporalSeriesReport {
  series: string | number | null;
  rows: number;
  inferred_freq?: string | null;
  inferred_step?: number | null;
  regular?: boolean;
  missing_periods?: number;
  [key: string]: unknown;
}

/**
 * Structured report from ``SKSurrogate.temporal.validate_temporal_frame``.
 *
 * Returned per partition by the temporal endpoints; ``ok`` is the gate the
 * write path enforces (422 with this report when a partition violates the
 * declaration).
 */
export interface TemporalValidationReport {
  ok: boolean;
  time_column?: string;
  series_id?: string | null;
  horizon?: number;
  order?: string;
  declared_freq?: string | null;
  gap_tolerance?: number;
  time_kind?: string;
  rows?: number;
  series_count?: number;
  inferred_freq?: string | null;
  missing_periods?: number;
  time_range?: { start?: string | number; end?: string | number };
  series?: TemporalSeriesReport[];
  warnings?: string[];
  errors?: string[];
  [key: string]: unknown;
}

/** Read-side payload of GET/PUT/DELETE /api/datasets/{task}/temporal. */
export interface TemporalState {
  task_name: string;
  spec: TemporalSpecState | null;
  /** Per-partition validation reports, keyed by partition name. */
  validation: Record<string, TemporalValidationReport>;
  partitions: string[];
  columns: string[];
  /** Columns excluded from every feature matrix by this declaration. */
  temporal_columns: string[];
  ignored_columns: string[];
  cv: CVSpec;
  /** Order-respecting splitters only, once temporal is declared (decision D2). */
  temporal_splitters: string[];
  cv_temporal_safe: boolean | null;
}

export const getDatasetTemporal = (task: string) =>
  get<TemporalState>(`/api/datasets/${encodeURIComponent(task)}/temporal`);

export const setDatasetTemporal = (task: string, body: TemporalSpecState) =>
  request<TemporalState>("PUT", `/api/datasets/${encodeURIComponent(task)}/temporal`, body);

export const clearDatasetTemporal = (task: string) =>
  del<TemporalState>(`/api/datasets/${encodeURIComponent(task)}/temporal`);

/** Descriptive statistics of the registered target column (pandas describe()). */
export interface TargetStats {
  task_name: string;
  /** Partition the stats were computed from (train preferred). */
  partition: string;
  target: string;
  count: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  "25%": number | null;
  "50%": number | null;
  "75%": number | null;
  max: number | null;
}

export const getTargetStats = (task: string) =>
  get<TargetStats>(`/api/datasets/${encodeURIComponent(task)}/target-stats`);

/** Response of re-pointing a registered dataset's target column. */
export interface SetTargetResponse {
  task_name: string;
  target: string;
  previous_target: string | null;
  dataset_feature_count: number;
  effective_features: string[];
  effective_feature_count: number;
  weights_stored: string[];
}

/** Re-point which registered column downstream analysis predicts. */
export const setDatasetTarget = (task: string, target: string) =>
  put<SetTargetResponse>(`/api/datasets/${encodeURIComponent(task)}/target`, { target });

export interface ProblemTypeResponse {
  task_name: string;
  problem_type: "regression" | "classification";
  problem_type_source: "inferred" | "user";
  problem_type_reason: string;
  problem_type_inferred?: "regression" | "classification";
  temporal?: boolean;
}

/** Declare the task's problem type; every screen reads this instead of guessing. */
export const setDatasetProblemType = (
  task: string,
  problem_type: "regression" | "classification",
) =>
  put<ProblemTypeResponse>(
    `/api/datasets/${encodeURIComponent(task)}/problem-type`,
    { problem_type },
  );

/** Drop a user override and return to the inferred problem type. */
export const clearDatasetProblemType = (task: string) =>
  del<ProblemTypeResponse>(`/api/datasets/${encodeURIComponent(task)}/problem-type`);

/* ------------------------------------------------------------------ */
/* Bundles                                                             */
/* ------------------------------------------------------------------ */

export interface TrainBaselineRequest {
  estimator: string;
  train_partition?: string;
  validation_partition?: string | null;
  owner?: string | null;
  run_id?: string | null;
}

export interface TrainBaselineResponse {
  task_name: string;
  model_version: string;
  estimator: string;
  metrics: Record<string, number>;
  schema: Record<string, { dtype: string }>;
  bundle_path: string;
}

export const BASELINE_ESTIMATORS = [
  "linear_regression",
  "logistic_regression",
  "random_forest_classifier",
  "random_forest_regressor",
] as const;

export const trainBaseline = (task: string, body: TrainBaselineRequest) =>
  post<TrainBaselineResponse>(`/api/bundles/${encodeURIComponent(task)}/train-baseline`, body);

export interface BundleList {
  task_name: string;
  bundles: string[];
}

export const listBundles = (task: string) => get<BundleList>(`/api/bundles/${encodeURIComponent(task)}`);

export const getBundle = (task: string, modelVersion: string) =>
  get<BundleSummary>(`/api/bundles/${encodeURIComponent(task)}/${encodeURIComponent(modelVersion)}`);

export const getBundlePipeline = (task: string, modelVersion: string) =>
  get<{ task_name: string; model_version: string; html: string }>(
    `/api/bundles/${encodeURIComponent(task)}/${encodeURIComponent(modelVersion)}/pipeline`,
  );

/* --- Phase 3.1 model preservation --------------------------------- */

export interface PreservedSnapshot {
  pickle_id: number;
  model_id: number;
  init_date: string;
}

export const preserveBundle = (task: string, modelVersion: string) =>
  post<PreservedSnapshot & { task_name: string; model_version: string }>(
    `/api/bundles/${encodeURIComponent(task)}/${encodeURIComponent(modelVersion)}/preserve`,
  );

export const listPreservedModels = (task: string) =>
  get<{ task_name: string; snapshots: PreservedSnapshot[] }>(
    `/api/bundles/${encodeURIComponent(task)}/preserved`,
  );

export interface RecoverModelResponse {
  task_name: string;
  pickle_id: number;
  model_type: string;
  smoke_score: number | null;
  model_version: string;
}

export const recoverModel = (task: string, pickleId: number) =>
  post<RecoverModelResponse>(`/api/bundles/${encodeURIComponent(task)}/recover`, {
    pickle_id: pickleId,
  });

/* --- Phase 3.2 best model ----------------------------------------- */

export interface BestBundle {
  task_name: string;
  /** The metric that won the ranking. */
  metric: string;
  /** The candidate metrics that were tried, in order. */
  metrics_tried: string[];
  model_version: string;
  value: number | null;
  /** `lower` for error metrics (mae/rmse/mase/smape), `higher` for scores. */
  direction?: "higher" | "lower";
  /** What the metric measured, e.g. "refit training rows (in-sample)". */
  scope?: string;
}

/**
 * Metric names to rank by, in order of preference. A task's bundles come from
 * different producers — baselines record `score`, AML experiments record
 * `train_score` — so the endpoint picks the first metric that ranks anything.
 */
export const BEST_METRIC_PREFERENCE = ["score", "train_score"] as const;

/** The bundle with the highest value of `metric`, or of the first of several that ranks anything. */
export const getBestBundle = (task: string, metric: string = BEST_METRIC_PREFERENCE.join(",")) =>
  get<BestBundle>(
    `/api/bundles/${encodeURIComponent(task)}/best?metric=${encodeURIComponent(metric)}`,
  );

/** Best bundle across {@link BEST_METRIC_PREFERENCE}, or `null` when nothing is rankable yet. */
export async function findBestBundle(
  task: string,
  metrics: readonly string[] = BEST_METRIC_PREFERENCE,
): Promise<BestBundle | null> {
  try {
    return await getBestBundle(task, metrics.join(","));
  } catch (err) {
    // 404 = "no bundle carries any of these metrics yet" — a normal empty state.
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  }
}

/* --- Phase 3.3 export & download ---------------------------------- */

/**
 * Admission report for an uploaded bundle (``POST /api/bundles/{task}/import``).
 *
 * ``written`` is false for a dry run; ``warnings`` carries the human-readable
 * caveats (foreign task, dataset mismatch, dependency skew) that the dialog shows
 * before the user confirms.
 */
export interface BundleImportReport {
  task_name: string;
  model_version: string;
  origin_task: string | null;
  origin_model_version: string | null;
  origin_created_at: string | null;
  model_class: string | null;
  n_features: number | null;
  temporal: boolean;
  metrics: string[];
  dataset_fingerprint: string | null;
  integrity: { verified: boolean; sha256?: string; reason?: string } | null;
  dependencies: Record<string, string>;
  dependency_skew: Record<string, { bundle: string | null; server: string | null }>;
  warnings: string[];
  written: boolean;
  dry_run: boolean;
  path?: string;
  sha256?: string;
  imported_at?: string;
}

/**
 * Upload a `.bundle` (+ optional manifest sidecar) into a task.
 *
 * A bundle is a pickle, so the server runs a preflight in a child process and
 * enforces the admission policy; callers should first call this with
 * `dryRun: true` to show the report, then again to commit.
 */
export const importBundle = (
  task: string,
  options: { file: File; sidecar?: File | null; version?: string; adoptTask?: boolean; dryRun?: boolean },
) => {
  const form = new FormData();
  form.set("file", options.file);
  if (options.sidecar) form.set("sidecar", options.sidecar);
  form.set("version", options.version ?? "");
  form.set("adopt_task", options.adoptTask ? "true" : "false");
  form.set("dry_run", options.dryRun ? "true" : "false");
  return requestForm<BundleImportReport>(`/api/bundles/${encodeURIComponent(task)}/import`, form);
};

/**
 * Absolute URL that streams the bundle as an MLflow-layout zip.
 *
 * Anchor downloads cannot carry the `X-API-Key` header, so the key is appended
 * as a query parameter — the same escape hatch the WebSocket job stream uses.
 */
export function exportMlflowUrl(task: string, modelVersion: string): string {
  const key = getApiKey();
  const base = getEffectiveApiBase();
  return `${base}/api/bundles/${encodeURIComponent(task)}/${encodeURIComponent(modelVersion)}/export-mlflow${key ? `?api_key=${encodeURIComponent(key)}` : ""}`;
}

/** Absolute URL that streams the raw `.bundle` file (API key as query param, see above). */
export function bundleDownloadUrl(task: string, modelVersion: string): string {
  const key = getApiKey();
  const base = getEffectiveApiBase();
  return `${base}/api/bundles/${encodeURIComponent(task)}/${encodeURIComponent(modelVersion)}/download${key ? `?api_key=${encodeURIComponent(key)}` : ""}`;
}

/** Absolute URL that streams a persisted batch-prediction CSV (API key as query param, see above). */
export function predictionDownloadUrl(task: string, modelVersion: string, filename: string): string {
  const key = getApiKey();
  const base = getEffectiveApiBase();
  return `${base}/api/inference/${encodeURIComponent(task)}/predictions/${encodeURIComponent(modelVersion)}/${encodeURIComponent(filename)}${key ? `?api_key=${encodeURIComponent(key)}` : ""}`;
}

/* ------------------------------------------------------------------ */
/* Quality gates                                                       */
/* ------------------------------------------------------------------ */

export interface QualityGateRequest {
  metric_thresholds?: Record<string, number>;
  max_bundle_size_bytes?: number | null;
}

export interface QualityCheck {
  name: string;
  passed: boolean;
  error?: string;
  metric?: string;
  minimum?: number;
  maximum?: number;
  value?: number | null;
}

export interface QualityGateReport {
  task_name: string;
  model_version: string;
  passed: boolean;
  checks: QualityCheck[];
  failures: QualityCheck[];
}

export const checkQuality = (task: string, modelVersion: string, body: QualityGateRequest) =>
  post<QualityGateReport>(
    `/api/quality-gates/${encodeURIComponent(task)}/${encodeURIComponent(modelVersion)}/check`,
    body,
  );

/* ------------------------------------------------------------------ */
/* Registry                                                            */
/* ------------------------------------------------------------------ */

export const REGISTRY_STATES = ["candidate", "validated", "staging", "production", "archived"] as const;
export type RegistryState = (typeof REGISTRY_STATES)[number];

export interface PromoteRequest {
  model_version: string;
  state: string;
  approvers: string[];
  quality_report?: Record<string, unknown> | null;
  required_approvals?: number;
}

export const registerBundle = (task: string, modelVersion: string) =>
  post<{ task_name: string; model_version: string; state: string }>(
    `/api/registry/${encodeURIComponent(task)}/register`,
    { model_version: modelVersion },
  );

export const promoteBundle = (task: string, body: PromoteRequest) =>
  post<Record<string, unknown>>(`/api/registry/${encodeURIComponent(task)}/promote`, body);

export interface RollbackResult {
  status: string;
  task_name: string;
  state: string;
  model_version: string | null;
}

export const rollbackBundle = (task: string, state: string, modelVersion?: string) =>
  post<RollbackResult>(`/api/registry/${encodeURIComponent(task)}/rollback`, {
    state,
    model_version: modelVersion ?? null,
  });

export interface RegistryHistoryEntry {
  event_type: string;
  action: "promote" | "rollback";
  from?: string | null;
  to: string;
  model_version?: string;
  state?: string;
  timestamp: string;
}

export interface RegistryAliasEntry {
  model_version: string;
  created_at: string;
  created_by?: string | null;
}

export interface RegistrySummary {
  task_name: string;
  /** Lifecycle pointers rewritten by promote/rollback (candidate, production, latest…). */
  aliases: Record<string, string>;
  /** User-chosen names pointing at immutable versions. */
  named_aliases: Record<string, RegistryAliasEntry>;
  versions: Record<string, string>;
}

export const registrySummary = (task: string) =>
  get<RegistrySummary>(`/api/registry/${encodeURIComponent(task)}/summary`);

export interface RegistryAliasesResponse {
  task_name: string;
  aliases: Record<string, RegistryAliasEntry>;
}

export const listRegistryAliases = (task: string) =>
  get<RegistryAliasesResponse>(`/api/registry/${encodeURIComponent(task)}/aliases`);

export const setRegistryAlias = (task: string, name: string, modelVersion: string) =>
  post<{ task_name: string; name: string } & RegistryAliasEntry>(
    `/api/registry/${encodeURIComponent(task)}/aliases`,
    { name, model_version: modelVersion },
  );

export const deleteRegistryAlias = (task: string, name: string) =>
  del<{ task_name: string; name: string; model_version: string }>(
    `/api/registry/${encodeURIComponent(task)}/aliases/${encodeURIComponent(name)}`,
  );

export const registryHistory = (task: string) =>
  get<{ task_name: string; history: RegistryHistoryEntry[] }>(`/api/registry/${encodeURIComponent(task)}/history`);

export interface AuditEvent {
  event_type: string;
  action?: string;
  model_version?: string;
  timestamp: string;
  details?: Record<string, unknown>;
  [key: string]: unknown;
}

export const registryAudit = (task: string) =>
  get<{ task_name: string; audit: AuditEvent[] }>(`/api/registry/${encodeURIComponent(task)}/audit`);

export interface RegisteredBundleView extends BundleSummary {
  alias: string;
}

export const loadRegisteredBundle = (task: string, alias = "production") =>
  get<RegisteredBundleView>(`/api/registry/${encodeURIComponent(task)}/load?alias=${encodeURIComponent(alias)}`);

/* --- Phase 3.4 artifact lineage & cleanup -------------------------- */

export interface RegistryArtifact {
  kind: "dataset" | "prediction";
  path: string;
  exists: boolean;
  size_bytes: number;
  registered_at?: string;
  metadata: Record<string, unknown>;
  /** Datasets only. */
  dataset_fingerprint?: string;
  source_path?: string;
  /** Predictions only. */
  model_version?: string;
  prediction_id?: string;
}

export interface RegistryArtifacts {
  task_name: string;
  datasets: RegistryArtifact[];
  predictions: RegistryArtifact[];
  dataset_count: number;
  prediction_count: number;
  total_bytes: number;
}

export const getRegistryArtifacts = (task: string) =>
  get<RegistryArtifacts>(`/api/registry/${encodeURIComponent(task)}/artifacts`);

/** Selectors for a cleanup; at least one must be set (the server returns 422 otherwise). */
export interface DeleteArtifactsRequest {
  model_version?: string | null;
  dataset_fingerprint?: string | null;
}

export interface DeleteArtifactsResponse {
  task_name: string;
  model_version: string | null;
  dataset_fingerprint: string | null;
  deleted: { datasets: number; predictions: number };
}

export const deleteArtifacts = (task: string, body: DeleteArtifactsRequest) => {
  const params = new URLSearchParams();
  if (body.model_version) params.set("model_version", body.model_version);
  if (body.dataset_fingerprint) params.set("dataset_fingerprint", body.dataset_fingerprint);
  const query = params.toString();
  return request<DeleteArtifactsResponse>(
    "DELETE",
    `/api/registry/${encodeURIComponent(task)}/artifacts${query ? `?${query}` : ""}`,
  );
};

/* ------------------------------------------------------------------ */
/* Inference                                                           */
/* ------------------------------------------------------------------ */

export interface PredictRequest {
  model_version?: string | null;
  alias?: string | null;
  partition?: string | null;
  rows?: Array<Record<string, unknown>> | null;
  request_id?: string | null;
  /** Phase 5.2: run validate_prediction_data before predicting (400 on mismatch). */
  preflight?: boolean;
}

export interface InferenceMetrics {
  latency_ms: number;
  rows: number;
  [key: string]: number;
}

export interface PredictResponse {
  task_name: string;
  model_version: string;
  request_id: string;
  predictions: Array<number | string>;
  metrics: InferenceMetrics;
  /** Columns present in the input but not in the bundle schema (e.g. the target label). */
  ignored_columns: string[];
}

export const predict = (task: string, body: PredictRequest) =>
  post<PredictResponse>(`/api/inference/${encodeURIComponent(task)}/predict`, body);

export interface PredictBatchResponse {
  task_name: string;
  model_version: string;
  request_id: string;
  rows: number;
  metrics: InferenceMetrics;
  output_path: string;
  /** Columns present in the input but not in the bundle schema (e.g. the target label). */
  ignored_columns: string[];
}

export const predictBatch = (task: string, body: PredictRequest) =>
  post<PredictBatchResponse>(`/api/inference/${encodeURIComponent(task)}/predict-batch`, body);

/* ------------------------------------------------------------------ */
/* Serving (which model a task serves)                                 */
/* ------------------------------------------------------------------ */

/** ``version`` freezes an exact model; ``alias`` follows the registry pointer. */
export type ServingResolveMode = "version" | "alias";

export interface ServingEvent {
  event: "start" | "replace" | "stop";
  resolve_mode: ServingResolveMode;
  /** What the operator pinned: a version id or an alias name. */
  requested: string;
  model_version: string | null;
  note: string | null;
  actor: string | null;
  at: string;
}

/**
 * The serving pin for one task.
 *
 * ``requested`` is the operator's choice, ``model_version`` the model it
 * resolves to *now* — for an alias pin these differ, and a promotion changes
 * the latter without touching the pin.
 */
export interface ServingPin {
  task_name: string;
  active: boolean;
  resolve_mode: ServingResolveMode | null;
  requested: string | null;
  model_version: string | null;
  note: string | null;
  started_at: string | null;
  started_by: string | null;
  updated_at: string | null;
  /** Set when an active pin no longer resolves (e.g. the alias lost its target). */
  resolve_error: string | null;
  history: ServingEvent[];
}

export interface ServingListResponse {
  serving: ServingPin[];
  count: number;
}

export interface StartServingRequest {
  /** Exactly one of ``model_version`` / ``alias`` — the API answers 400 otherwise. */
  model_version?: string | null;
  alias?: string | null;
  note?: string | null;
}

export interface ServedPredictRequest {
  partition?: string | null;
  rows?: Array<Record<string, unknown>> | null;
  request_id?: string | null;
  preflight?: boolean;
}

export interface ServedPredictResponse {
  task_name: string;
  model_version: string;
  resolve_mode: ServingResolveMode | null;
  requested: string | null;
  request_id: string;
  predictions: Array<number | string>;
  metrics: InferenceMetrics;
  ignored_columns: string[];
}

/** Active servings across tasks — summaries only; backs the top-bar indicator. */
export const listServing = () => get<ServingListResponse>("/api/serving");

export const getServing = (task: string) =>
  get<ServingPin>(`/api/serving/${encodeURIComponent(task)}`);

export const startServing = (task: string, body: StartServingRequest) =>
  post<ServingPin>(`/api/serving/${encodeURIComponent(task)}`, body);

export const stopServing = (task: string) =>
  del<ServingPin>(`/api/serving/${encodeURIComponent(task)}`);

/** Score through the served model: the caller sends no model id (409 when idle). */
export const predictServed = (task: string, body: ServedPredictRequest) =>
  post<ServedPredictResponse>(`/api/serving/${encodeURIComponent(task)}/predict`, body);

/* ------------------------------------------------------------------ */
/* Forecasting (rolling-origin backtests + multi-step forecasts, P6/P7) */
/* ------------------------------------------------------------------ */

/** One history row for a forecast request: the raw observed columns. */
export type ForecastHistoryRow = Record<string, unknown>;

export interface ForecastRequest {
  /** Exactly one of ``model_version`` / ``alias`` — the API answers 400 otherwise. */
  model_version?: string | null;
  alias?: string | null;
  /** One series of past observations (the stored design validates it). */
  history: ForecastHistoryRow[];
  future_exogenous?: ForecastHistoryRow[] | null;
  horizon?: number | null;
  request_id?: string | null;
}

export interface ServedForecastRequest {
  history: ForecastHistoryRow[];
  future_exogenous?: ForecastHistoryRow[] | null;
  horizon?: number | null;
  request_id?: string | null;
}

/**
 * Response of POST /api/inference/{task}/forecast and its serving twin.
 *
 * Parallel arrays over forecast steps: ``times[i]``, ``predictions[i]`` and,
 * when the bundle carries a P5 calibration, ``lower_bounds[i]`` /
 * ``upper_bounds[i]`` (both null when uncalibrated).
 */
export interface ForecastResponse {
  task_name: string;
  model_version: string;
  request_id: string;
  /** ``direct`` (per-horizon estimator) or ``recursive`` (state feedback). */
  strategy: string;
  horizon: number;
  times: string[];
  predictions: Array<number | null>;
  lower_bounds: Array<number | null> | null;
  upper_bounds: Array<number | null> | null;
  interval_note?: string | null;
  metrics: InferenceMetrics;
  /** Serving route only: which pin resolved the model. */
  resolve_mode?: ServingResolveMode | null;
  requested?: string | null;
}

export const forecast = (task: string, body: ForecastRequest) =>
  post<ForecastResponse>(`/api/inference/${encodeURIComponent(task)}/forecast`, body);

/** Forecast through the pinned model: no model id; 409 when nothing is served. */
export const forecastServed = (task: string, body: ServedForecastRequest) =>
  post<ForecastResponse>(`/api/serving/${encodeURIComponent(task)}/forecast`, body);

export interface BacktestRequest {
  model_version?: string | null;
  alias?: string | null;
  horizon?: number | null;
  n_splits?: number;
  step?: number | null;
  min_train?: number | null;
  expanding?: boolean;
  /** ``every_fold`` | ``first`` | ``every:k`` */
  refit?: string;
  /** ``direct`` labels y_{t+horizon}; ``recursive`` replays the horizon one step at a time. */
  strategy?: "direct" | "recursive";
  scoring?: string | null;
  train_partition?: string;
  /** make_supervised kwargs (lags/rolling/diffs/calendar/fourier/exogenous). */
  features?: Record<string, unknown>;
  seasonality?: number;
  baselines?: string[] | null;
  alpha?: number;
  interval_method?: string;
  min_residuals?: number;
  cost_limit?: number | null;
}

/** One origin's truth/prediction record from the rolling-origin backtest. */
export interface BacktestOriginRecord {
  /** Panel member this record belongs to (``None``/absent for a single series). */
  series?: string | number | null;
  series_id?: string | number | null;
  origin_time?: string | number | null;
  target_time?: string | number | null;
  target_step?: number | null;
  y_true?: number | null;
  y_pred?: number | null;
  score?: number | null;
  refitted?: boolean;
  mase_scale?: number | null;
  baselines?: Record<string, number | null>;
  [key: string]: unknown;
}

/** Forecast-error metrics block (nulls where undefined, e.g. MASE without scale). */
export type ForecastMetricsBlock = Record<string, number | null | undefined>;

/** Result document of ``mltrack.backtest``, as stored on the job record. */
export interface BacktestResult {
  task_name?: string;
  model_version?: string;
  config: Record<string, unknown>;
  origins: BacktestOriginRecord[];
  pooled: ForecastMetricsBlock;
  /** Metric block per naive baseline, scored on the identical origins. */
  baselines: Record<string, ForecastMetricsBlock>;
  per_series: Record<string, Record<string, ForecastMetricsBlock>>;
  per_horizon: Record<string, ForecastMetricsBlock>;
  skipped_series?: Array<string | number>;
  ranking?: unknown;
  intervals?: {
    available: boolean;
    calibration: Record<string, unknown> | null;
    diagnostics?: unknown;
  };
  mean_fold_score?: number | null;
}

/** Submit a rolling-origin backtest; the result arrives on the job record. */
export const runBacktest = (task: string, body: BacktestRequest) =>
  post<{ job_id: string; status: string }>(
    `/api/evaluation/${encodeURIComponent(task)}/backtest`,
    body,
  );

/* ------------------------------------------------------------------ */
/* Monitoring                                                          */
/* ------------------------------------------------------------------ */

export interface DriftRequest {
  reference_partition: string;
  current_partition: string;
  model_version?: string | null;
  psi_threshold?: number;
  categorical_threshold?: number;
  missingness_threshold?: number;
  range_threshold?: number;
}

export interface DriftAlert {
  type: "missingness" | "numeric_drift" | "categorical_drift" | "range_drift";
  column: string;
  value: number;
}

export interface DriftReport {
  model_version: string | null;
  schema_changes: {
    missing_columns: string[];
    extra_columns: string[];
    reordered: boolean;
    dtype_changes: Record<string, { reference: string; current: string }>;
  };
  data_quality: {
    reference_rows: number;
    current_rows: number;
    missingness: Record<string, { reference: number; current: number; delta: number }>;
  };
  drift: {
    numeric: Record<string, { method: string; value: number | null; bins?: number[] }>;
    categorical: Record<
      string,
      { metric: string; value: number; reference_distribution: Record<string, number>; current_distribution: Record<string, number> }
    >;
    range: Record<
      string,
      { reference_min: number | null; reference_max: number | null; current_min: number | null; current_max: number | null; out_of_range_rate: number }
    >;
  };
  thresholds: { psi: number; categorical: number; missingness: number; range: number };
  alerts: DriftAlert[];
}

export const checkDrift = (task: string, body: DriftRequest) =>
  post<DriftReport>(`/api/monitoring/${encodeURIComponent(task)}/drift`, body);

export interface FairnessRequest {
  y_true: Array<number | string>;
  y_pred: Array<number | string>;
  groups: Array<number | string>;
  positive_label?: number;
}

export interface GroupStats {
  count: number;
  selection_rate: number;
  true_positive_rate: number;
  accuracy: number;
}

export interface FairnessReport {
  groups: Record<string, GroupStats>;
  fairness: { demographic_parity_gap: number; equal_opportunity_gap: number };
}

export const checkFairness = (task: string, body: FairnessRequest) =>
  post<FairnessReport>(`/api/monitoring/${encodeURIComponent(task)}/fairness`, body);

export interface DelayedLabelRequest {
  predictions: Array<number | string>;
  labels: Array<number | string>;
  model_version?: string | null;
  task_type?: "classification" | "regression";
}

export const checkDelayedLabels = (task: string, body: DelayedLabelRequest) =>
  post<{ model_version: string | null; rows: number; metrics: Record<string, number> }>(
    `/api/monitoring/${encodeURIComponent(task)}/delayed-label-performance`,
    body,
  );

export interface MonitorSummary {
  model_version: string;
  requests: number;
  rows: number;
  error_rate: number;
  mean_latency_ms: number;
  throughput_rows_per_second: number;
}

export interface MonitoringAlert {
  timestamp: string;
  task: string;
  version: string | null;
  type: string;
  severity: "warning" | "error";
  detail: string;
}

export const getMonitoringAlerts = (task?: string, limit = 20) => {
  const params = new URLSearchParams({ limit: String(limit) });
  if (task) params.set("task", task);
  return get<{ alerts: MonitoringAlert[] }>(`/api/monitoring/alerts?${params.toString()}`);
};

export const monitorSummary = (task: string, modelVersion: string) =>
  get<MonitorSummary>(`/api/monitoring/${encodeURIComponent(task)}/${encodeURIComponent(modelVersion)}/summary`);

/** Where a prediction series comes from — exactly one field must be set. */
export interface PredictionSource {
  /** Stored dataset partition; its registered target column is used as the series by default. */
  partition?: string | null;
  /** Persisted inference artifact id (from predict-batch). */
  request_id?: string | null;
  /** Inline values for ad-hoc checks (numbers, or labels for groups). */
  values?: Array<number | string> | null;
  /** Column override: any stored column of the partition/artifact (e.g. a demographic attribute for groups). */
  column?: string | null;
}

export interface PredictionDriftRequest {
  reference_source: PredictionSource;
  current_source: PredictionSource;
  threshold?: number;
  bins?: number;
}

/** Same shape as DriftReport (single "prediction" column) plus the marker field. */
export type PredictionDriftReport = DriftReport & { prediction_column: string };

export const checkPredictionDrift = (task: string, modelVersion: string, body: PredictionDriftRequest) =>
  post<PredictionDriftReport>(
    `/api/monitoring/${encodeURIComponent(task)}/${encodeURIComponent(modelVersion)}/prediction-drift`,
    body,
  );

export type SubgroupMetric = "accuracy" | "precision" | "recall" | "f1" | "loss";

export interface SubgroupPerformanceRequest {
  y_true_source: PredictionSource;
  y_pred_source: PredictionSource;
  groups_source?: PredictionSource | null;
  inline_groups?: Array<string | number> | null;
  metric?: SubgroupMetric;
  positive_label?: number;
}

export interface SubgroupPerformanceReport {
  groups: Record<string, { [metric in SubgroupMetric]?: number } & { count: number }>;
  metric: SubgroupMetric;
  fairness_gap: number;
}

export const checkSubgroupPerformance = (task: string, modelVersion: string, body: SubgroupPerformanceRequest) =>
  post<SubgroupPerformanceReport>(
    `/api/monitoring/${encodeURIComponent(task)}/${encodeURIComponent(modelVersion)}/subgroup-performance`,
    body,
  );

export interface SensitiveScanRequest {
  partition?: string | null;
  columns?: string[] | null;
  sensitive_features?: string[] | null;
}

export interface SensitiveScanReport {
  pii_columns: string[];
  sensitive_columns: string[];
  warnings: string[];
}

export const scanSensitiveFeatures = (task: string, body: SensitiveScanRequest) =>
  post<SensitiveScanReport>(`/api/monitoring/${encodeURIComponent(task)}/sensitive-scan`, body);

/* ------------------------------------------------------------------ */
/* Sensitivity                                                         */
/* ------------------------------------------------------------------ */

export interface SensitivityRequest {
  method?: "sobol" | "morris" | "delta-mmnt";
  n_features_to_select?: number;
  train_partition?: string;
}

export const runSensitivity = (task: string, body: SensitivityRequest) =>
  post<{ job_id: string; status: string }>(`/api/sensitivity/${encodeURIComponent(task)}/run`, body);

/** Result payload of a completed sensitivity job (see api/routers/sensitivity.py). */
export interface SensitivityJobResult {
  method: string;
  n_features_to_select: number;
  feature_columns: string[];
  top_feature_indices: number[];
  top_feature_names: string[];
  /** One weight per entry of `feature_columns`; null where the value was not finite. */
  weights: Array<number | null>;
  /** Which SALib estimator produced the weights (delta-mmnt only). */
  estimator?: string | null;
  /** Column this run was persisted under in the task's ``weights`` table. */
  weights_column?: string;
  /** False when the run's weights could not be stored (analysis still valid). */
  weights_stored?: boolean;
  storage_error?: string | null;
  evaluation_protocol?: {
    train_partition: string;
    train_fingerprint: string | null;
    row_count: number;
    feature_columns: string[];
    /** ``partition_columns`` or ``temporal_design`` (generated lag/rolling/calendar features). */
    feature_source?: string;
    /** Present for a temporal design: the spec and each generated column's provenance. */
    temporal?: {
      temporal_spec?: Record<string, unknown>;
      feature_specs?: Array<Record<string, unknown>>;
    } | null;
    /** Non-numeric columns excluded from the analysis. */
    excluded_columns?: Array<{ column: string; dtype: string }>;
    rows_dropped?: number;
  };
  interpretation?: {
    category: "input_sensitivity";
    measure: string;
    train_partition: string;
    causal_effect: false;
    limitations: string[];
  };
}

/** Narrow an unknown job result to a sensitivity result, or return null. */
export function asSensitivityResult(result: unknown): SensitivityJobResult | null {
  if (!result || typeof result !== "object") return null;
  const r = result as Partial<SensitivityJobResult>;
  if (!Array.isArray(r.feature_columns) || !Array.isArray(r.weights) || typeof r.method !== "string") return null;
  return {
    method: r.method,
    n_features_to_select: r.n_features_to_select ?? 0,
    feature_columns: r.feature_columns,
    top_feature_indices: r.top_feature_indices ?? [],
    top_feature_names: r.top_feature_names ?? [],
    weights: r.weights,
    interpretation: r.interpretation,
    estimator: r.estimator ?? null,
    weights_column: r.weights_column,
    weights_stored: r.weights_stored,
    storage_error: r.storage_error ?? null,
    evaluation_protocol: r.evaluation_protocol,
  };
}

export interface CorrelationThresholdResult {
  threshold: number;
  feature_columns: string[];
  kept_feature_names: string[];
  dropped_feature_names: string[];
  /** Non-numeric columns: Pearson correlation is undefined for them. */
  excluded_feature_names?: string[];
  rows_dropped?: number;
  /** ``partition_columns`` or ``temporal_design`` (generated features). */
  feature_source?: string;
}

/** Query string for the sensitivity endpoints; an unnamed partition is omitted. */
function partitionQuery(trainPartition?: string, extra?: Record<string, string | number>): string {
  const params = new URLSearchParams();
  if (trainPartition) params.set("train_partition", trainPartition);
  for (const [name, value] of Object.entries(extra ?? {})) params.set(name, String(value));
  const query = params.toString();
  return query ? `?${query}` : "";
}

export const runCorrelationThreshold = (task: string, threshold = 0.7, trainPartition?: string) =>
  post<CorrelationThresholdResult>(
    `/api/sensitivity/${encodeURIComponent(task)}/correlation-threshold${partitionQuery(trainPartition, { threshold })}`,
  );

/** Square feature-by-feature matrix as consumed by the heatmap renderer (mirrors mltrack.heatmap). */
export interface HeatmapData {
  labels: string[];
  columns: string[];
  values: Array<Array<number | null>>;
}

export interface CorrelationMatrixResult extends HeatmapData {
  task_name: string;
  partition: string;
  kind: "correlation";
  interpretation: {
    category: "descriptive_association";
    measure: "Pearson correlation";
    causal_effect: false;
  };
}

export const getCorrelationMatrix = (task: string, trainPartition?: string, maxFeatures = 60) =>
  get<CorrelationMatrixResult>(
    `/api/sensitivity/${encodeURIComponent(task)}/correlation-matrix${partitionQuery(trainPartition, { max_features: maxFeatures })}`,
  );

export interface WeightsHeatmapResult extends HeatmapData {
  task_name: string;
  kind: "weights";
  available: boolean;
  /** "stored" = read from the mltrack weights table; "computed" = pearson/variance on demand. */
  source: "stored" | "computed";
}

export const getWeightsHeatmap = (task: string, trainPartition?: string, maxFeatures = 60) =>
  get<WeightsHeatmapResult>(
    `/api/sensitivity/${encodeURIComponent(task)}/weights-heatmap${partitionQuery(trainPartition, { max_features: maxFeatures })}`,
  );

/** Consensus top features across the stored weightings (mltrack.TopFeatures). */
export interface TopFeaturesResponse {
  task_name: string;
  /** False when no weights table exists yet — render a disabled card with `hint`. */
  available: boolean;
  hint?: string;
  num?: number;
  /** Number of weighting columns the consensus was computed over. */
  weightings?: number;
  /** Names of those weighting columns (e.g. ``sobol``, ``pearson``). */
  weight_columns?: string[];
  /** [feature, appearances] pairs, most frequent first. Empty when unavailable. */
  features: Array<[string, number]>;
}

/** Recompute and store the dataset-level weightings (Pearson, variance). */
export const computeBaseWeights = (task: string, trainPartition?: string) =>
  post<{
    task_name: string;
    partition: string;
    weights_columns: string[];
    feature_count: number;
    row_count: number;
    excluded_columns: Array<{ column: string; dtype: string }>;
    rows_dropped: number;
  }>(
    `/api/sensitivity/${encodeURIComponent(task)}/base-weights${partitionQuery(trainPartition)}`,
  );

export const getTopFeatures = (task: string, num = 10) =>
  get<TopFeaturesResponse>(
    `/api/sensitivity/${encodeURIComponent(task)}/top-features?num=${Math.max(1, Math.floor(num))}`,
  );

/* ------------------------------------------------------------------ */
/* Evaluation — learning curves                                        */
/* ------------------------------------------------------------------ */

/** One curated metric offered as a learning-curve tab (see api/training.py). */
export interface LearningCurveMetric {
  /** Scikit-learn scorer name passed to the API as `scoring`. */
  value: string;
  label: string;
  /** False for error metrics such as RMSE — the curve then decreases with more data. */
  higher_is_better: boolean;
  /** The metric requires an explicit quantile level. */
  requires_alpha?: boolean;
}

export interface LearningCurveMetricsResponse {
  task_name: string;
  /** "Classification" | "Regression" | null when no bundle could be inspected. */
  family: string | null;
  metrics: LearningCurveMetric[];
  default: string | null;
}

export interface LearningCurveSeries {
  model_version: string;
  /** Absolute number of training samples at each point of the curve. */
  train_sizes: number[];
  /** The same sizes as a fraction of the dataset (0–1). */
  train_sizes_fraction: number[];
  /** Null where a fold could not be scored (rendered as a gap). */
  train_scores_mean: Array<number | null>;
  train_scores_std: Array<number | null>;
  validation_scores_mean: Array<number | null>;
  validation_scores_std: Array<number | null>;
}

export interface LearningCurvesResponse {
  task_name: string;
  scoring: string;
  pinball_alpha: number | null;
  scoring_label: string;
  train_partition: string;
  n_points: number;
  series: LearningCurveSeries[];
  /** Bundles that could not be scored for this metric. */
  errors: Array<{ model_version: string; detail: string }>;
}

/** Relevant learning-curve metrics for the task, inferred from its bundles' problem family. */
export const getLearningCurveMetrics = (task: string, modelVersion?: string) =>
  get<LearningCurveMetricsResponse>(
    `/api/evaluation/${encodeURIComponent(task)}/metrics${modelVersion ? `?model_version=${encodeURIComponent(modelVersion)}` : ""}`,
  );

/** Cross-validated learning curves for every (or the given) bundle under one metric. */
export function getLearningCurves(
  task: string,
  opts: {
    scoring: string;
    pinballAlpha?: number;
    trainPartition?: string;
    nPoints?: number;
    modelVersions?: string[];
  },
): Promise<LearningCurvesResponse> {
  const params = new URLSearchParams({ scoring: opts.scoring });
  if (opts.pinballAlpha !== undefined) params.set("pinball_alpha", String(opts.pinballAlpha));
  if (opts.trainPartition) params.set("train_partition", opts.trainPartition);
  if (opts.nPoints) params.set("n_points", String(opts.nPoints));
  if (opts.modelVersions?.length) params.set("model_versions", opts.modelVersions.join(","));
  return get<LearningCurvesResponse>(`/api/evaluation/${encodeURIComponent(task)}/learning-curves?${params}`);
}

/* ------------------------------------------------------------------ */
/* Evaluation — nested CV (background job)                             */
/* ------------------------------------------------------------------ */

export interface NestedCVRequest {
  /** Exactly one of model_version / alias must be set. */
  model_version?: string | null;
  alias?: string | null;
  inner_cv?: number;
  outer_cv?: number;
  train_partition?: string;
  validation_partition?: string;
  scoring?: string | null;
  repeats?: number;
  confidence_level?: number;
}

/** Submit a nested-CV evaluation job; poll the returned id for the result. */
export const runNestedCV = (task: string, body: NestedCVRequest) =>
  post<{ job_id: string; status: string }>(`/api/evaluation/${encodeURIComponent(task)}/nested-cv`, body);

/** Result payload of a completed nested-CV job (see api/routers/evaluation.py). */
export interface NestedCVJobResult {
  task_name: string;
  model_version: string;
  outer_scores: number[];
  inner_scores: number[];
  mean_outer_score: number | null;
  fold_metrics: Array<{
    outer_fold: number;
    inner_scores: number[];
    outer_predictions: unknown[];
    outer_truth: unknown[];
    outer_score: number | null;
    inner_score_mean: number | null;
  }>;
  repeat_count: number;
  repeated_outer_scores: number[];
  confidence_interval: { confidence_level: number; lower: number | null; upper: number | null };
  final_validation_score?: number | null;
}

/** Narrow an unknown job result to a nested-CV result, or return null. */
export function asNestedCVResult(result: unknown): NestedCVJobResult | null {
  if (!result || typeof result !== "object") return null;
  const r = result as Partial<NestedCVJobResult>;
  if (!Array.isArray(r.outer_scores) || !r.confidence_interval) return null;
  return r as NestedCVJobResult;
}

/* ------------------------------------------------------------------ */
/* Evaluation — diagnostic curves                                      */
/* ------------------------------------------------------------------ */

export interface BundleCurvesResponse {
  task_name: string;
  model_version: string;
  bins: number;
  n_test_samples: number;
  classes: string[];
  roc?: { fpr: Array<number | null>; tpr: Array<number | null>; auc: number | null };
  calibration?: {
    mean_predicted_value: Array<number | null>;
    fraction_of_positives: Array<number | null>;
    histogram_counts: number[];
    histogram_edges: Array<number | null>;
  };
  cumulative_gain?: {
    percentages: Array<number | null>;
    gains_class0: Array<number | null>;
    gains_class1: Array<number | null>;
    class0: string;
    class1: string;
  };
  lift?: {
    percentages: Array<number | null>;
    lifts_class0: Array<number | null>;
    lifts_class1: Array<number | null>;
    class0: string;
    class1: string;
  };
  /** Per-curve failures (e.g. gain/lift on a multi-class target) — not fatal. */
  errors: Array<{ curve: string; detail: string }>;
  /** How the scores behind the curves were obtained, and on which rows. */
  evaluation_protocol?: {
    pool_partition?: string;
    pool_fingerprint?: string | null;
    /** Registered holdout the curves were scored on (`validation`/`test`), if any. */
    holdout_partition?: string | null;
    test_fraction?: number | null;
    random_state?: number;
    /** `predict_proba`, `decision_function` (min-max normalized) or `vote_fraction`. */
    score_source?: string | null;
    /** True when no holdout partition exists and a clone was refit on 75% of the pool. */
    model_refit?: boolean;
    refit_seconds?: number | null;
    /** The bundle scored on its own training rows — the leaked number, for the gap. */
    in_sample_auc?: number | null;
    /** The AUC of the plotted curve: held-out rows only. */
    holdout_auc?: number | null;
    note?: string;
  };
}

/** Diagnostic curves for one classification bundle (422 for regression bundles). */
export const getBundleCurves = (task: string, modelVersion: string, bins = 10) =>
  get<BundleCurvesResponse>(
    `/api/evaluation/${encodeURIComponent(task)}/${encodeURIComponent(modelVersion)}/curves?bins=${Math.max(2, Math.min(50, bins))}`,
  );

/* ------------------------------------------------------------------ */
/* Experiments                                                         */
/* ------------------------------------------------------------------ */

export interface ParamSpec {
  type: "real" | "integer" | "categorical";
  low?: number;
  high?: number;
  items?: unknown[];
  /** Conditional rule: {other_param: [allowed values]} — the param is dropped when the rule does not match. */
  depends_on?: Record<string, unknown[]>;
}

/** A search-space entry: a range spec, or a scalar under a reserved directive. */
export type ParamValue = ParamSpec | boolean | number | null;

/**
 * A search-space document. Estimator FQNs map to parameter specs; the reserved
 * `"stacking"` and `"frame"` directives are configuration switches, so their
 * values are not parameter maps (`"frame": "raw"`).
 */
export type SearchSpace = Record<string, Record<string, ParamValue> | string>;

/**
 * Reserved search-space key configuring the automatic ``StackingEstimator``
 * wrappers (out-of-fold stacking of intermediate estimators). It is a
 * directive, not a pipeline component, so it never becomes a step.
 */
export const STACKING_COMPONENT = {
  stacking: {
    res: true,
    probs: true,
    decision: true,
    cv: 5,
    n_jobs: null as number | null,
  },
};

export interface RunExperimentRequest {
  /** Omit when `preset` is given. */
  config?: SearchSpace;
  /** Quick-start preset (bounded search space); mutually exclusive with `config`. */
  preset?: "classification" | "regression";
  /** Structural search strategy: `eoa` (evolutionary, default) or `exhaustive`. */
  strategy?: "eoa" | "exhaustive";
  length?: number;
  max_generations?: number;
  num_parents?: number;
  train_partition?: string;
  scoring?: string;
  random_state?: number | null;
  owner?: string | null;
  run_id?: string | null;
  /** Single surrogate estimator applied to every candidate pipeline:
   *  gpr|krr|svr|gpr_ard|poly3|bayesridge. */
  surrogate_estimator?: string;
  /** Surrogate-search iterations (default 30). */
  surrogate_itrs?: number;
  /** Surrogate sampling strategy: BoxSample | CompactSample | SphereSample. */
  surrogate_sampling?: string;
  /** Random initial hyperparameter samples before surrogate exploitation (default 10). */
  surrogate_min_random_evals?: number;
  /** Disallowed parameter combinations, e.g. [["penalty", "l1"]] or [["max_depth", 1]]. */
  forbidden?: Array<[string, unknown]> | null;
  backend?: "local" | "dask";
  /** Optional human name for the job and the produced bundle. */
  label?: string | null;
  /** Wall-clock budget for the run in seconds: the search stops itself at this
   *  limit and keeps its best result, and the job is terminated at twice the
   *  limit. Empty/omitted means the server default. This is the *whole run*,
   *  not one fit. */
  time_limit_s?: number | null;
  /** Per-candidate wall-clock cap in seconds for the cross-validation batch.
   *  A candidate that exceeds it is recorded as `timed_out` and the search
   *  continues. `0`/`null` disables; the API default is 300. */
  fit_timeout_s?: number | null;
}

export interface ExperimentTopPipeline {
  pipeline: string[];
  /** In the scorer's own units; null for candidates that could not be evaluated. */
  score: number | null;
}

/** One non-dominated candidate of the search (score maximized, duration minimized). */
export interface ParetoPoint {
  pipeline: string[];
  score: number | null;
  duration: number | null;
}

export interface ScoreMetric {
  /** Scorer name the search optimized, e.g. `neg_root_mean_squared_error`. */
  scoring: string | null;
  /** Human label in natural units, e.g. `RMSE`. */
  label: string;
  /** True when the stored score is the negated (scikit-learn) form: `-RMSE`. */
  negated: boolean;
  higher_is_better: boolean;
}

export interface LeakageWarnings {
  checked: boolean;
  reason?: string;
  train_partition?: string;
  validation_partition?: string | null;
  duplicate_rows?: {
    checked: boolean;
    reason?: string;
    train_rows?: number;
    validation_rows?: number | null;
    duplicate_rows?: number | null;
    duplicate_fraction_of_validation?: number;
  };
  target_leakage?: {
    checked: boolean;
    method?: string;
    scanned_columns?: number;
    candidates?: Array<{
      column: string;
      statistic: string;
      value: number;
      direction: string;
      threshold: number;
    }>;
  };
  temporal_split?: { checked: boolean; columns: string[]; suspected: boolean };
  caveats?: string[];
}

export interface ExperimentResult {
  model_version: string;
  bundle_path: string;
  train_score: number | null;
  evaluation_history: Array<{ pipeline: string[]; score: number | null; duration?: number }>;
  top_pipelines: ExperimentTopPipeline[];
  /** Null when the search produced no candidates with both a score and a duration. */
  pareto: ParetoPoint[] | null;
  /** How to read the scores above; absent on results recorded before this block existed. */
  scoring?: string | null;
  score_metric?: ScoreMetric | null;
  /** Advisory split/column leakage diagnostics; absent on older results. */
  leakage_warnings?: LeakageWarnings | null;
  /** SHA-256 of the run manifest, for correlating a result with its sidecar. */
  manifest_digest?: string | null;
}

export const runExperiment = (task: string, body: RunExperimentRequest) =>
  post<{ job_id: string; display_name?: string; status: string }>(
    `/api/experiments/${encodeURIComponent(task)}/run`,
    body,
  );

/** Optimize one explicit pipeline structure (no search over structures). */
export interface OptimizePipelineRequest {
  seq: string[];
  config?: SearchSpace | null;
  train_partition?: string;
  scoring?: string;
  random_state?: number | null;
  owner?: string | null;
  run_id?: string | null;
  /** Optional human name for the job and the produced bundle. */
  label?: string | null;
}

export interface OptimizePipelineResult {
  model_version: string;
  bundle_path: string;
  train_score: number | null;
  pipeline: string[];
}

export const optimizePipeline = (task: string, body: OptimizePipelineRequest) =>
  post<{ job_id: string; display_name?: string; status: string }>(
    `/api/experiments/${encodeURIComponent(task)}/optimize-pipeline`,
    body,
  );

/** A small, safe default search space (subset of the library's default_config). */
export const DEFAULT_EXPERIMENT_CONFIG: SearchSpace = {
  "sklearn.linear_model.LogisticRegression": {
    C: { type: "real", low: 1e-6, high: 10 },
    l1_ratio: { type: "categorical", items: [0.0] },
  },
  "sklearn.tree.DecisionTreeClassifier": {
    criterion: { type: "categorical", items: ["gini", "entropy"] },
    min_samples_split: { type: "integer", low: 2, high: 10 },
    min_samples_leaf: { type: "integer", low: 1, high: 10 },
  },
  "sklearn.ensemble.RandomForestClassifier": {
    n_estimators: { type: "integer", low: 10, high: 200 },
    criterion: { type: "categorical", items: ["gini", "entropy"] },
    min_samples_split: { type: "integer", low: 2, high: 10 },
  },
};

/**
 * Fallback for the regression pre-fill when `/api/experiments/presets` is
 * unavailable. Mirrors the server's `default_config` for the regression preset,
 * which itself derives from `SKSurrogate.aml.PRESET_PARAM_SPECS`.
 */
export const DEFAULT_REGRESSION_EXPERIMENT_CONFIG: SearchSpace = {
  "sklearn.ensemble.RandomForestRegressor": {
    n_estimators: { type: "integer", low: 50, high: 150 },
    min_samples_leaf: { type: "integer", low: 1, high: 10 },
    max_features: { type: "categorical", items: ["sqrt", "log2", null] },
  },
  "sklearn.ensemble.ExtraTreesRegressor": {
    n_estimators: { type: "integer", low: 50, high: 150 },
    min_samples_leaf: { type: "integer", low: 1, high: 10 },
    max_features: { type: "categorical", items: ["sqrt", "log2", null] },
  },
};

/* ------------------------------------------------------------------ */
/* Scoring (AML/EOA objective)                                         */
/* ------------------------------------------------------------------ */

export interface ScoringOption {
  /** Scikit-learn scorer name passed straight to AML as `scoring`. */
  value: string;
  /** Human-readable label (e.g. "Mean squared error (negated)"). */
  label: string;
}

export interface ScoringGroup {
  label: string;
  options: ScoringOption[];
}

export interface ScoringOptionsResponse {
  groups: ScoringGroup[];
  default: string;
  backends: Array<"local" | "dask">;
}

/**
 * The standard scikit-learn scorers that can drive the AML/EOA search. The
 * selected value becomes the objective the search maximizes; `neg_*` metrics
 * are already sign-flipped by scikit-learn, so "higher score" always means a
 * better model regardless of whether the raw metric is an error or a score.
 */
export const getScoringOptions = () => get<ScoringOptionsResponse>("/api/experiments/scoring-options");

/* ------------------------------------------------------------------ */
/* Jobs                                                                */
/* ------------------------------------------------------------------ */

export const listJobs = (task?: string) =>
  get<{ jobs: JobRecord[] }>(`/api/jobs${task ? `?task_name=${encodeURIComponent(task)}` : ""}`);

export const getJob = (jobId: string) => get<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`);

/**
 * Slim job descriptor for the always-on activity indicator. The full
 * `/api/jobs` payload carries results (and their evaluation histories), which
 * is far too heavy to poll from the top bar.
 */
export interface ActiveJobSummary {
  job_id: string;
  task_name: string;
  display_name?: string;
  kind: string;
  backend?: string | null;
  status: "queued" | "running";
  created_at: string;
  updated_at: string;
  log_counts?: Partial<LogCounts> | null;
}

/** Queued/running jobs visible to the caller (newest first). */
export const listActiveJobs = (task?: string) =>
  get<{ jobs: ActiveJobSummary[]; count: number }>(
    `/api/jobs/active${task ? `?task_name=${encodeURIComponent(task)}` : ""}`,
  );

/* ------------------------------------------------------------------ */
/* Compute budget                                                      */
/* ------------------------------------------------------------------ */

/**
 * Server-side limit on how much CPU background jobs may use. Every value is
 * capped by `cores`, which the server reads from its own CPU affinity.
 */
export interface ComputeSettingsValues {
  /** Concurrent background jobs. */
  job_workers: number;
  /** Total fold-worker processes, shared by all jobs (joblib pool width). */
  job_threads: number;
  /** BLAS/OpenMP threads per job thread. */
  blas_threads: number;
  /** Processes in the local Dask cluster. */
  dask_workers: number;
  /** Threads per Dask worker. */
  dask_threads: number;
}

export interface ComputeSettingsSnapshot {
  cores: number;
  values: ComputeSettingsValues;
  defaults: ComputeSettingsValues;
  budget: {
    used: number;
    available: number;
    reserved_blas: number;
    fold_workers: number;
    summary: string;
    dask_summary: string;
  };
}

export const getComputeSettings = () => get<ComputeSettingsSnapshot>("/api/settings/compute");

export const updateComputeSettings = (values: ComputeSettingsValues) =>
  put<ComputeSettingsSnapshot>("/api/settings/compute", values);

/** Result of a destructive per-user reset (files/jobs/bytes removed). */
export interface ResetResult {
  tasks: string[];
  projects: string[];
  jobs: number;
  log_files: number;
  files: number;
  bytes: number;
  skipped_shared: { tasks: string[]; projects: string[] };
  open_mode: boolean;
}

/**
 * Erase every task/project this account owns, with all derived artifacts.
 * `confirm` must be `reset <username>` (or `reset everything` on an open
 * single-user server); the API checks it before deleting anything.
 */
export const resetMyData = (confirm: string, includeShared = false) =>
  post<ResetResult>("/api/settings/reset", {
    confirm,
    include_shared: includeShared,
  });

export const resumeJob = (jobId: string) =>
  post<{ job_id: string; status: string }>(`/api/jobs/${encodeURIComponent(jobId)}/resume`);

/**
 * Give a job a human-readable label, or clear it with `null` to fall back to
 * the API's auto name. The `job_id` remains the identity for every route.
 */
export const renameJob = (jobId: string, label: string | null) =>
  patch<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`, { label });

/**
 * Ask a live job to stop at its next candidate boundary. `pause` keeps the
 * checkpoint so it can be resumed later; `cancel` abandons the run.
 */
export const stopJob = (jobId: string, mode: "pause" | "cancel") =>
  post<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}/stop`, { mode });

/** Subscribe to a job's WebSocket progress stream. Returns an unsubscribe fn. */
export function subscribeToJob(
  jobId: string,
  onStatus: (record: JobRecord) => void,
): () => void {
  // WebSocket URLs need an explicit scheme, so resolve the (possibly empty)
  // same-origin base to an absolute one: http->ws, https->wss.
  const url = getEffectiveApiBase().replace(/^http/, "ws");
  // Browsers cannot set custom headers on a WebSocket handshake, so the key is
  // passed as a query parameter (the server accepts it there when auth is on).
  const key = getApiKey();
  const ws = new WebSocket(
    `${url}/api/jobs/${encodeURIComponent(jobId)}/stream${key ? `?api_key=${encodeURIComponent(key)}` : ""}`,
  );
  ws.onmessage = (event) => {
    try {
      onStatus(JSON.parse(event.data as string) as JobRecord);
    } catch {
      /* ignore malformed frames */
    }
  };
  return () => ws.close();
}

/* ------------------------------------------------------------------ */
/* Logs                                                                */
/* ------------------------------------------------------------------ */

/** Severity vocabulary, matching the standard library's ordering. */
export const LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] as const;
export type LogLevel = (typeof LOG_LEVELS)[number];

export interface LogEntry {
  seq: number;
  ts: string;
  level: LogLevel;
  logger: string;
  message: string;
  job_id: string;
  task_name?: string | null;
  kind?: string | null;
  /** Zero-based trial index, present on per-trial telemetry entries. */
  trial?: number | null;
  /** Sampling phase of the trial: init | explore | surrogate_exploit. */
  phase?: string | null;
  status?: string | null;
  /** Objective value of the trial, when the core reported one. */
  score?: number | null;
  /** Hyperparameters the trial evaluated (search-space names → values). */
  params?: Record<string, unknown> | null;
  /** Full traceback, present on error entries raised from a job. */
  detail?: string;
}

export interface LogCounts {
  DEBUG: number;
  INFO: number;
  WARNING: number;
  ERROR: number;
  CRITICAL: number;
}

export interface LogQueryResponse {
  entries: LogEntry[];
  counts: LogCounts;
  total: number;
  levels?: LogLevel[];
  job_id?: string;
  /** Present when the query was scoped to a research project. */
  project_id?: string;
  /** Number of project-linked jobs the query scanned. */
  job_count?: number;
}

export interface LogQuery {
  job_id?: string;
  /** Minimum severity; `WARNING` means WARNING and above. */
  level?: LogLevel;
  /** Explicit subset of severities (wins over `level`). */
  levels?: LogLevel[];
  kind?: string;
  /** Restrict to one dataset/task. */
  task_name?: string;
  /** Restrict to the jobs linked as artifacts of this research project. */
  project_id?: string;
  q?: string;
  limit?: number;
  since_seq?: number;
}

function logQueryString(query: LogQuery): string {
  const params = new URLSearchParams();
  if (query.job_id) params.set("job_id", query.job_id);
  if (query.level) params.set("level", query.level);
  if (query.levels && query.levels.length) params.set("levels", query.levels.join(","));
  if (query.kind) params.set("kind", query.kind);
  if (query.task_name) params.set("task_name", query.task_name);
  if (query.project_id) params.set("project_id", query.project_id);
  if (query.q) params.set("q", query.q);
  if (query.limit) params.set("limit", String(query.limit));
  if (query.since_seq !== undefined) params.set("since_seq", String(query.since_seq));
  const text = params.toString();
  return text ? `?${text}` : "";
}

/** Browse captured log entries across jobs. */
export function listLogs(query: LogQuery = {}): Promise<LogQueryResponse> {
  return get<LogQueryResponse>(`/api/logs${logQueryString(query)}`);
}

/** Tail one job's captured entries. */
export function jobLogs(jobId: string, query: LogQuery = {}): Promise<LogQueryResponse> {
  return get<LogQueryResponse>(`/api/logs/${encodeURIComponent(jobId)}${logQueryString(query)}`);
}

/**
 * Subscribe to a job's log stream. Frames look like
 * `{entries: LogEntry[], since_seq: number, status: "running"}`; `done` fires
 * once the job reached a terminal state and no further entries arrive.
 */
export function subscribeToJobLogs(
  jobId: string,
  options: { level?: LogLevel; levels?: LogLevel[]; since_seq?: number },
  onBatch: (frame: { entries: LogEntry[]; since_seq: number; status?: string }) => void,
  onDone?: () => void,
): () => void {
  const wsBase = getEffectiveApiBase().replace(/^http/, "ws");
  const params = new URLSearchParams();
  if (options.level) params.set("level", options.level);
  if (options.levels && options.levels.length) params.set("levels", options.levels.join(","));
  if (options.since_seq) params.set("since_seq", String(options.since_seq));
  const key = getApiKey();
  if (key) params.set("api_key", key);
  const suffix = params.toString() ? `?${params.toString()}` : "";
  const ws = new WebSocket(
    `${wsBase}/api/logs/${encodeURIComponent(jobId)}/stream${suffix}`,
  );
  ws.onmessage = (event) => {
    try {
      const frame = JSON.parse(event.data as string) as {
        entries?: LogEntry[];
        since_seq?: number;
        status?: string;
        error?: string;
      };
      if (frame.error) return;
      onBatch({
        entries: frame.entries ?? [],
        since_seq: frame.since_seq ?? options.since_seq ?? 0,
        status: frame.status,
      });
    } catch {
      /* ignore malformed frames */
    }
  };
  ws.onclose = () => onDone?.();
  return () => ws.close();
}

/* ------------------------------------------------------------------ */
/* Retraining                                                          */
/* ------------------------------------------------------------------ */

export interface BaselineTrainerConfig {
  kind: "baseline";
  estimator?: string;
  train_partition?: string;
  validation_partition?: string | null;
}

export interface ExperimentTrainerConfig {
  kind: "experiment";
  config: SearchSpace;
  length?: number;
  max_generations?: number;
  num_parents?: number;
  train_partition?: string;
  scoring?: string;
  random_state?: number | null;
}

export type TrainerConfig = BaselineTrainerConfig | ExperimentTrainerConfig;

export interface RunRetrainingRequest {
  trainer: TrainerConfig;
  trigger?: "always" | "scheduled" | "on_data";
  due?: boolean;
  promotion_state?: string | null;
  context?: Record<string, unknown>;
  owner?: string | null;
  run_id?: string | null;
  backend?: "local" | "dask";
}

export const runRetraining = (task: string, body: RunRetrainingRequest) =>
  post<{ job_id: string; status: string }>(`/api/retraining/${encodeURIComponent(task)}/run`, body);

/* ------------------------------------------------------------------ */
/* Lineage                                                             */
/* ------------------------------------------------------------------ */

export interface LineageDataset {
  dataset_fingerprint: string | null;
  target_name: string | null;
  partitions: Record<string, PartitionInfo>;
}

export interface LineageRegistry {
  state: string | null;
  history: AuditEvent[];
}

export interface LineageMonitoring {
  requests: number;
  rows: number;
  error_rate: number;
}

export interface LineageRecord {
  task_name: string;
  model_version: string;
  bundle: BundleSummary;
  dataset: LineageDataset | null;
  registry: LineageRegistry | null;
  monitoring: LineageMonitoring | null;
}

export const getLineage = (task: string, modelVersion: string) =>
  get<LineageRecord>(`/api/lineage/${encodeURIComponent(task)}/${encodeURIComponent(modelVersion)}`);

/* ------------------------------------------------------------------ */
/* Quick-start presets                                                 */
/* ------------------------------------------------------------------ */

export interface ExperimentPreset {
  value: "classification" | "regression";
  label: string;
  description: string;
  default_scoring: string;
  /** Search space pre-filled in the Advanced tab for this preset (server-served). */
  default_config?: SearchSpace;
}

export const getPresets = () => get<{ presets: ExperimentPreset[] }>("/api/experiments/presets");

/** One entry of the curated component catalog served by /api/experiments/components. */
export interface CatalogComponent {
  /** Fully-qualified class name, e.g. "sklearn.linear_model.LogisticRegression". */
  fqn: string;
  name: string;
  role: "estimator" | "transformer" | "sampler";
  /** Set for estimators and samplers — the web UI filters the library by it (samplers are classification-only). */
  task?: "classification" | "regression";
  description: string;
  /** Default per-hyperparameter specs, exactly as accepted in a search-space config. */
  params: Record<string, ParamSpec>;
  /** Rows seeding the editor on first open for their task (D6). */
  preselected?: boolean;
  /**
   * Pack the row belongs to (`sklearn`, `xgboost`, `lego`, `feature-engine`, …).
   * The editor groups/filters by it and the Settings page stores the hidden set;
   * the browser never derives it from the class name.
   */
  library?: string;
  /**
   * False when the row's optional backend (xgboost, lightgbm, rgf, ...) is not
   * installed in this environment; the editor disables "Add" for such rows.
   */
  available?: boolean;
  /** The `pip install "sksurrogate[…]"` extra that provides the row, if any. */
  install_extra?: string | null;
  /** True for estimators whose distance/kernel is meaningless on raw scales. */
  requires_scaling?: boolean;
}

export interface ComponentsResponse {
  components: CatalogComponent[];
}

/** Curated component catalog for the visual search-space editor. */
export const getExperimentComponents = () => get<ComponentsResponse>("/api/experiments/components");

/* ------------------------------------------------------------------ */
/* Explanations and prediction intervals                               */
/* ------------------------------------------------------------------ */

export interface CurveStability {
  feature: string;
  grid: Array<number | null>;
  mean: Array<number | null>;
  sample_std: Array<number | null>;
  min: Array<number | null>;
  max: Array<number | null>;
  sample_means: Array<number | null>;
}

export interface PdpStability {
  sample_count?: number;
  sample_size?: number;
  sampling?: "random_without_replacement";
  grid_source?: "primary_curve_grid";
  response?: { family: string; output: string; causal_effect: false };
  curves?: CurveStability[];
  skipped_reason?: string;
  note?: string;
}

/** Which stored model an explanation describes (Stage D4 provenance block). */
export interface ExplanationProvenance {
  model_version: string | null;
  dataset_fingerprint: string | null;
  bundle_created_at: string | null;
  manifest_digest: string | null;
  git_revision: string | null;
  method: string;
  partition: string;
  settings: Record<string, unknown>;
  note: string;
}

export type ExplainedQuantity = "prediction" | "probability" | "decision_score";

export interface GroupedImportance {
  correlation_threshold: number;
  groups: Array<{ features: string[]; max_abs_correlation: number | null; grouped: boolean }>;
  importances: Array<{
    features: string[];
    grouped: boolean;
    max_abs_correlation: number | null;
    mean: number;
    std: number;
    n_repeats: number;
    baseline_score: number;
  }>;
  skipped_reason: string | null;
}

export interface FoldImportanceFeature {
  feature: string;
  mean: number | null;
  positive_fits: number;
  negative_fits: number;
  zero_fits: number;
  n_fits: number;
  sign_consistency: number | null;
  unstable: boolean;
}

export interface FoldImportanceStability {
  available: boolean;
  n_folds: number;
  splitter?: string;
  refit_per_fold?: boolean;
  features?: FoldImportanceFeature[];
  unstable_features?: string[];
  note?: string;
  reason?: string;
}

export interface ExplainResult {
  model_version: string;
  partition: string;
  feature_source?: string;
  rows: number;
  reference_sample: {
    partition: string;
    source_rows: number;
    used_rows: number;
    sampling: "all_rows" | "random_without_replacement";
  };
  settings: {
    max_rows: number;
    n_repeats: number;
    top_k: number;
    stability_samples: number;
    stability_folds?: number;
    random_state: number;
  };
  importance: Array<{ feature: string; mean: number | null; std: number | null }>;
  grouped_importance?: GroupedImportance;
  fold_importance_stability?: FoldImportanceStability | null;
  provenance?: ExplanationProvenance;
  reference_sample_stability: {
    sample_count: number;
    sample_size: number;
    permutation_repeats_per_sample: number;
    sampling: "random_without_replacement";
    summary: Array<{
      feature: string;
      mean_importance: number | null;
      sample_std: number | null;
      top_rank_frequency: number;
    }>;
  } | null;
  partial_dependence: Array<{ feature: string; grid: Array<number | null>; average: Array<number | null> }>;
  partial_dependence_stability: PdpStability | null;
  errors: Array<{ feature: string; detail: string }>;
  interpretation: {
    importance: {
      category: "model_attribution";
      method: string;
      score: string;
      causal_effect: false;
    };
    partial_dependence: {
      category: "fitted_model_response_profile";
      reference_partition: string;
      causal_effect: false;
    };
    limitations: string[];
  };
}

export const explainBundle = (
  task: string,
  version: string,
  body: {
    partition?: string;
    max_rows?: number;
    n_repeats?: number;
    top_k?: number;
    stability_samples?: number;
    stability_folds?: number;
  } = {},
) =>
  post<ExplainResult>(
    `/api/evaluation/${encodeURIComponent(task)}/${encodeURIComponent(version)}/explain`,
    body,
  );

export interface AleCurve {
  feature: string;
  kind: "numeric";
  grid: Array<number | null>;
  accumulated: Array<number | null>;
  counts: number[];
  excluded_rows: number;
  min_bin_fraction: number;
  stability?: {
    sample_count: number;
    sample_size: number;
    sampling: "random_without_replacement";
    mean: Array<number | null>;
    sample_std: Array<number | null>;
    min: Array<number | null>;
    max: Array<number | null>;
    note: string;
  };
}

export interface AleResult {
  model_version: string;
  partition: string;
  explained_quantity?: ExplainedQuantity | null;
  provenance?: ExplanationProvenance;
  response: {
    family: "Regression" | "Classification";
    output: string;
    positive_class?: number | string;
    causal_effect: false;
  };
  reference_sample: {
    partition: string;
    source_rows: number;
    used_rows: number;
    sampling: "all_rows" | "random_without_replacement";
  };
  feature_selection: "explicit" | "permutation_importance_top_k";
  settings: {
    max_rows: number;
    n_bins: number;
    top_k: number;
    features: string[] | null;
    stability_samples: number;
    random_state: number;
    min_bin_fraction: number;
  };
  curves: AleCurve[];
  skipped: Array<{ feature: string; reason: string; detail: string }>;
  errors: Array<{ feature: string; detail: string }>;
  interpretation: {
    accumulated_local_effects: {
      category: "fitted_model_response_profile";
      method: string;
      reference_partition: string;
      response_output: string;
      causal_effect: false;
    };
    limitations: string[];
  };
}

export const computeAle = (
  task: string,
  version: string,
  body: {
    partition?: string;
    max_rows?: number;
    n_bins?: number;
    top_k?: number;
    features?: string[];
    stability_samples?: number;
    random_state?: number;
  } = {},
) =>
  post<AleResult>(
    `/api/evaluation/${encodeURIComponent(task)}/${encodeURIComponent(version)}/ale`,
    body,
  );

export interface RowContribution {
  feature: string;
  mean: number | null;
  sample_std: number | null;
  min: number | null;
  max: number | null;
}

export interface RowExplainResult {
  model_version: string;
  partition: string;
  row_index: number;
  row_count: number;
  response: {
    family: "Regression" | "Classification";
    output: string;
    positive_class?: number | string;
    causal_effect: false;
  };
  reference_sample: {
    partition: string;
    source_rows: number;
    used_rows: number;
    sampling: "all_rows" | "random_without_replacement" | "explicit_row";
  };
  baseline: {
    mode: "reference_mean" | "row";
    partition: string;
    row_index: number | null;
    prediction: number | null;
    values: Record<string, number | string | null>;
    value_sources: Record<string, string>;
  };
  prediction: number | null;
  explained_prediction: number | null;
  explained_quantity?: ExplainedQuantity | null;
  out_of_distribution?: {
    available: boolean;
    row_distance?: number;
    row_flagged?: boolean;
    method?: string;
    threshold?: number;
    percentile?: number;
    reference_rows?: number;
    features_used?: number;
    imputed_cells?: number;
    threshold_note?: string;
    note?: string;
    reason?: string;
  };
  provenance?: ExplanationProvenance;
  explanation_scope: "full_row" | "subset_hybrid";
  explained_features: string[];
  settings: { orders: number; reference_max_rows: number; random_state: number };
  orders: { count: number; distinct: boolean; note: string };
  contributions: RowContribution[];
  reconstruction: {
    baseline_prediction: number | null;
    explained_prediction: number | null;
    sum_contributions: number | null;
    target_change: number | null;
    max_abs_residual: number | null;
    tolerance: number | null;
    exact_by_construction: true;
    status?: "exact" | "unreliable";
    reliable?: boolean;
    note?: string;
  };
  interpretation: {
    category: "model_attribution";
    method: "ordered_occlusion_chain";
    causal_effect: false;
    baseline_mode: string;
    limitations: string[];
  };
}

export const explainRow = (
  task: string,
  version: string,
  body: {
    partition?: string;
    row_index?: number;
    features?: string[];
    baseline?: "reference_mean" | "row";
    baseline_partition?: string;
    baseline_row_index?: number;
    orders?: number;
    reference_max_rows?: number;
    random_state?: number;
  } = {},
) =>
  post<RowExplainResult>(
    `/api/evaluation/${encodeURIComponent(task)}/${encodeURIComponent(version)}/explain/row`,
    body,
  );

export interface IntervalResult {
  model_version: string;
  method: string;
  coverage_assumption: string;
  alpha: number;
  nominal_coverage: number;
  half_width: number | null;
  calibration_size: number;
  training_partition: string;
  fit_rows: number;
  calibration_source_partition: string;
  holdout_partition: string;
  random_state: number;
  holdout_rows: number;
  empirical_coverage: number | null;
  coverage_interval: {
    method: string;
    confidence_level: number;
    lower: number;
    upper: number;
  };
  mean_interval_width: number | null;
  median_interval_width: number | null;
  finite_interval_count: number;
  unbounded_interval_count: number;
  mean_interval_score: number | null;
  interval_score_method: string;
  diagnostic_assumption: string;
  group_by: string | null;
  subgroup_coverage: {
    group_limit: number;
    missing_group_count: number;
    other_group_count: number;
    groups: Array<{
      group: string;
      row_count: number;
      sample_size: number;
      covered_count: number;
      empirical_coverage: number;
      coverage_interval: { method: string; confidence_level: number; lower: number; upper: number };
    }>;
    interpretation: string;
  } | null;
  points: Array<{ actual: number | null; prediction: number | null; lower: number | null; upper: number | null }>;
}

export const getIntervals = (
  task: string,
  version: string,
  body: {
    alpha?: number;
    train_partition?: string;
    holdout_partition?: string | null;
    group_by?: string;
    max_groups?: number;
  } = {},
) =>
  post<IntervalResult>(
    `/api/evaluation/${encodeURIComponent(task)}/${encodeURIComponent(version)}/intervals`,
    body,
  );

/* ------------------------------------------------------------------ */
/* Experiment design                                                   */
/* ------------------------------------------------------------------ */

export interface DesignVariable {
  name: string;
  low: number;
  high: number;
}

export const latinHypercube = (body: { variables: DesignVariable[]; n_samples: number; random_state?: number }) =>
  post<{ columns: string[]; points: number[][] }>("/api/design/latin-hypercube", body);

export const suggestNextPoint = (body: {
  variables: DesignVariable[];
  samples: number[][];
  values: number[];
  n_candidates?: number;
  beta?: number;
}) => post<{ columns: string[]; result: Record<string, unknown> }>("/api/design/suggest-next", body);

/* ------------------------------------------------------------------ */
/* Research projects                                                   */
/* ------------------------------------------------------------------ */

export interface ProjectArtifact {
  kind: "dataset_partition" | "model_bundle" | "job" | "reference";
  task_name?: string | null;
  artifact_id?: string | null;
  url?: string | null;
  title?: string | null;
  doi?: string | null;
  label?: string | null;
  snapshot?: {
    schema: string;
    captured_at: string;
    fingerprint: string;
    identity: { kind: string; task_name?: string; artifact_id?: string; url?: string };
    details: Record<string, unknown>;
  };
}

export interface ProjectResearchRecord {
  record_id: string;
  kind: "hypothesis" | "analysis" | "finding" | "conclusion";
  title: string;
  text: string;
  research_question?: string;
  status?: "proposed" | "under_investigation" | "supported" | "contradicted" | "inconclusive";
  status_history?: Array<{
    status: "proposed" | "under_investigation" | "supported" | "contradicted" | "inconclusive";
    changed_at: string;
  }>;
  evidence: Array<{
    relation: "supports" | "contradicts";
    artifact: ProjectArtifact;
  }>;
  created_at: string;
}

export interface SynthesisSource {
  id: string;
  kind: string;
  label: string;
}

export interface SynthesisFact extends SynthesisSource {
  data: Record<string, unknown>;
}

export interface ProjectNote {
  note_id: string;
  text: string;
  created_at: string;
  source?: "human" | "generated";
  model?: string | null;
  citations?: string[];
  sources?: SynthesisSource[];
  computed_facts?: SynthesisFact[];
  synthesis_job_id?: string | null;
}

export interface Project {
  project_id: string;
  name: string;
  description: string;
  research_questions: string[];
  artifacts: ProjectArtifact[];
  records: ProjectResearchRecord[];
  notes: ProjectNote[];
  created_at: string;
  updated_at: string;
}

export interface ProjectSummary {
  project_id: string;
  artifacts: Array<
    ProjectArtifact & {
      exists: boolean;
      status: string | null;
      snapshot_status: "current" | "changed" | "missing" | "unverified";
    }
  >;
  stages: Array<{ stage: string; label: string; done: boolean }>;
}

export interface SynthesisStatus {
  enabled: boolean;
  provider: {
    configured: boolean;
    model: string | null;
    host: string | null;
    timeout_seconds: number;
    max_tokens: number;
    protocol: string;
  };
  instructions: Record<string, string>;
}

/** Evidence label contract for generated drafts (Stage D4). */
export type EvidenceLabel = "observed" | "inferred" | "hypothesized";

export interface EvidenceSegment {
  index: number;
  label: EvidenceLabel;
  text: string;
  citations: string[];
}

export interface EvidenceContract {
  labels: EvidenceLabel[];
  definitions: Record<string, string>;
  rules: string[];
}

export interface SynthesisDraft {
  text: string;
  labelled_text?: string;
  citations: string[];
  word_count: number;
  segments?: EvidenceSegment[];
  label_counts?: Record<EvidenceLabel, number>;
  evidence_contract?: EvidenceContract;
}

export interface SynthesisResult {
  project_id: string;
  task_name: string;
  model_version: string | null;
  source_job_id: string | null;
  draft: SynthesisDraft;
  evidence_contract?: EvidenceContract;
  sources: SynthesisSource[];
  computed_facts: SynthesisFact[];
  provider: SynthesisStatus["provider"];
  interpretation: {
    category: "generated_interpretation";
    generated_by: string;
    causal_effect: false;
    limitations: string[];
  };
}

export const getSynthesisStatus = () => get<SynthesisStatus>("/api/synthesis/status");

export const submitSynthesis = (
  projectId: string,
  body: {
    task_name: string;
    model_version?: string | null;
    job_id?: string | null;
    partition?: string;
    include_explanations?: boolean;
    include_drift?: boolean;
    instruction?: string | null;
  },
) =>
  post<{ job_id: string; status: string; provider: SynthesisStatus["provider"] }>(
    `/api/synthesis/projects/${encodeURIComponent(projectId)}`,
    body,
  );

export const addGeneratedProjectNote = (
  projectId: string,
  body: {
    text: string;
    model: string;
    citations: string[];
    sources: SynthesisSource[];
    computed_facts: SynthesisFact[];
    synthesis_job_id?: string | null;
  },
) =>
  post<Project>(`/api/projects/${encodeURIComponent(projectId)}/notes`, {
    ...body,
    source: "generated",
  });

export const listProjects = () => get<{ projects: Project[] }>("/api/projects");
export const getProject = (id: string) => get<Project>(`/api/projects/${encodeURIComponent(id)}`);
export const getProjectSummary = (id: string) => get<ProjectSummary>(`/api/projects/${encodeURIComponent(id)}/summary`);
export const addProjectArtifact = (id: string, artifact: ProjectArtifact) =>
  post<Project>(`/api/projects/${encodeURIComponent(id)}/artifacts`, artifact);
export const createProject = (body: {
  name: string;
  description?: string;
  research_questions?: string[];
  artifacts?: ProjectArtifact[];
}) => post<Project>("/api/projects", body);

export const updateProject = (
  id: string,
  body: { name: string; description?: string; research_questions?: string[]; artifacts?: ProjectArtifact[] },
) => request<Project>("PUT", `/api/projects/${encodeURIComponent(id)}`, body);

export const addProjectNote = (id: string, text: string) =>
  post<Project>(`/api/projects/${encodeURIComponent(id)}/notes`, { text });

export const addProjectRecord = (
  id: string,
  body: Omit<ProjectResearchRecord, "record_id" | "created_at">,
) => post<Project>(`/api/projects/${encodeURIComponent(id)}/records`, body);

export const addProjectRecordEvidence = (
  projectId: string,
  recordId: string,
  evidence: ProjectResearchRecord["evidence"][number],
) =>
  post<Project>(
    `/api/projects/${encodeURIComponent(projectId)}/records/${encodeURIComponent(recordId)}/evidence`,
    evidence,
  );

export const updateProjectHypothesisStatus = (
  projectId: string,
  recordId: string,
  status: NonNullable<ProjectResearchRecord["status"]>,
) =>
  post<Project>(
    `/api/projects/${encodeURIComponent(projectId)}/records/${encodeURIComponent(recordId)}/status`,
    { status },
  );

/* ------------------------------------------------------------------ */
/* Identity, ownership and sharing                                     */
/* ------------------------------------------------------------------ */

export interface AuthStatus {
  auth_enforced: boolean;
  login_available: boolean;
  bootstrap_required: boolean;
  session_ttl_seconds: number;
}

export interface AuthUser {
  user_id: number;
  username: string;
  is_admin: boolean;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

/** How the current request authenticated; `anonymous` means auth is not enforced. */
export interface Principal {
  user_id: number | null;
  username: string;
  is_admin: boolean;
  source: "session" | "api_key" | "static" | "anonymous";
  user: AuthUser | null;
  auth_enforced: boolean;
}

export type AclRole = "viewer" | "editor" | "owner";

export interface ApiKeyRecord {
  id: number;
  user_id: number;
  name: string;
  prefix: string;
  created_at: string;
  last_used_at: string | null;
  revoked_at: string | null;
}

export interface ShareEntry {
  user_id: number;
  username: string | null;
  is_active: boolean;
  role: AclRole;
  granted_by: number | null;
  created_at: string;
}

export interface SharesPayload {
  kind: string;
  resource_id: string;
  shares: ShareEntry[];
  role?: AclRole;
}

const enc = encodeURIComponent;

export const authStatus = () => get<AuthStatus>("/api/auth/status");
export const currentPrincipal = () => get<Principal>("/api/auth/me");

export const login = (username: string, password: string) =>
  post<{ user: AuthUser; expires_in: number }>("/api/auth/login", { username, password });

export const logout = () => post<{ ok: boolean }>("/api/auth/logout");

export const changePassword = (currentPassword: string, newPassword: string) =>
  post<{ ok: boolean }>("/api/auth/password", {
    current_password: currentPassword,
    new_password: newPassword,
  });

/** The caller's API keys. The secret itself is only ever returned by createApiKey. */
export const listApiKeys = async (): Promise<ApiKeyRecord[]> =>
  (await get<{ keys: ApiKeyRecord[] }>("/api/auth/keys")).keys;

export const createApiKey = (name: string) =>
  post<{ key: string; record: ApiKeyRecord }>("/api/auth/keys", { name });

export const revokeApiKey = (keyId: number) =>
  request<{ revoked: ApiKeyRecord }>("DELETE", `/api/auth/keys/${keyId}`);

export const listUsers = async (): Promise<AuthUser[]> =>
  (await get<{ users: AuthUser[] }>("/api/auth/users")).users;

export const createUser = (username: string, password: string, isAdmin = false) =>
  post<{ user: AuthUser }>("/api/auth/users", { username, password, is_admin: isAdmin });

export const updateUser = (
  userId: number,
  patch: { is_active?: boolean; is_admin?: boolean; password?: string },
) => request<{ user: AuthUser }>("PATCH", `/api/auth/users/${userId}`, patch);

/** Tasks the caller can see, with their role — empty when auth is not enforced. */
export const myTasks = () =>
  get<{ tasks: Array<{ task_name: string; role: AclRole }>; auth_enforced: boolean }>(
    "/api/access/tasks",
  );

export const myProjects = () =>
  get<{ projects: Array<{ project_id: string; role: AclRole }>; auth_enforced: boolean }>(
    "/api/access/projects",
  );

export const taskShares = (taskName: string) =>
  get<SharesPayload>(`/api/access/tasks/${enc(taskName)}`);

export const shareTask = (taskName: string, username: string, role: AclRole) =>
  post<SharesPayload>(`/api/access/tasks/${enc(taskName)}/shares`, { username, role });

export const unshareTask = (taskName: string, userId: number) =>
  request<SharesPayload>(
    "DELETE",
    `/api/access/tasks/${enc(taskName)}/shares/${userId}`,
  );

export const projectShares = (projectId: string) =>
  get<SharesPayload>(`/api/access/projects/${enc(projectId)}`);

export const shareProject = (projectId: string, username: string, role: AclRole) =>
  post<SharesPayload>(`/api/access/projects/${enc(projectId)}/shares`, { username, role });

export const unshareProject = (projectId: string, userId: number) =>
  request<SharesPayload>(
    "DELETE",
    `/api/access/projects/${enc(projectId)}/shares/${userId}`,
  );

/** Admin: give one account ownership of every unowned task/project. */
export const adoptOrphans = (kind: "task" | "project", userId?: number) =>
  post<{ kind: string; username: string; adopted: string[]; count: number }>(
    "/api/access/adopt",
    { kind, user_id: userId },
  );

/* ------------------------------------------------------------------ */
/* Ensembles: combining the task's trained models                      */
/* ------------------------------------------------------------------ */

/** One parameter of a combiner, as the server describes it. */
export interface EnsembleParameterSpec {
  name: string;
  type: "floats" | "choice" | "integer" | "float" | "boolean" | "string";
  default: unknown;
  label?: string;
  help?: string;
  min?: number;
  max?: number;
  choices?: string[];
}

export interface EnsembleMethod {
  value: string;
  label: string;
  description: string;
  aggregation: string;
  minimum_members: number;
  parameters: EnsembleParameterSpec[];
  available: boolean;
  /** Weights apply where members are merged by a weighted vote/average, not to stacking. */
  accepts_weights: boolean;
}

/** One calibration choice (sigmoid/isotonic), as the server describes it. */
export interface EnsembleCalibrationMethod {
  value: string;
  label: string;
  help: string;
}

/** The per-member calibration block of the methods payload. */
export interface EnsembleCalibrationOptions {
  available: boolean;
  methods: EnsembleCalibrationMethod[];
  parameters: EnsembleParameterSpec[];
  note: string;
}

/** One weight-optimization strategy, as the server describes it. */
export interface EnsembleWeightStrategy {
  value: string;
  label: string;
  help: string;
}

/** The weight-optimization block of the methods payload. */
export interface EnsembleWeightOptions {
  available: boolean;
  strategies: EnsembleWeightStrategy[];
  parameters: EnsembleParameterSpec[];
  note: string;
}

export interface EnsembleMethodsResponse {
  task_name: string;
  family: "Classification" | "Regression" | null;
  max_members: number;
  methods: EnsembleMethod[];
  calibration: EnsembleCalibrationOptions;
  weight_optimization: EnsembleWeightOptions;
  /** The selection-bias caveat that qualifies every score this page shows. */
  caveats: string[];
}

export interface EnsembleCandidate {
  model_version: string;
  label: string | null;
  family: "Classification" | "Regression" | null;
  metrics: Record<string, number | null> | null;
  created_at: string;
  is_ensemble: boolean;
  source: "bundle" | "registry";
  ensemble?: {
    method: string | null;
    family: string | null;
    aggregation: string | null;
    member_count: number;
    scores: Record<string, unknown> | null;
    calibrated: boolean;
    weighted: boolean;
    nested_score: number | null;
  } | null;
}

export interface EnsembleMemberScore {
  model_version: string;
  label: string | null;
  source: string;
  family: string | null;
  metrics: Record<string, number | null> | null;
  cv_mean: number | null;
  cv_std: number | null;
  cv_folds: (number | null)[] | null;
  error: string | null;
  /** True when this member entered the merge as a calibrated member. */
  calibrated: boolean;
  /** The member's weight in the merge, or null when the merge is unweighted. */
  weight: number | null;
}

/** Brier score and log loss for one member, before and after calibration. */
export interface EnsembleCalibrationMember {
  member: string;
  method: string;
  cv: number;
  brier_before: number | null;
  brier_after: number | null;
  log_loss_before: number | null;
  log_loss_after: number | null;
  error?: string | null;
}

export interface EnsembleCalibrationReport {
  method: string;
  cv: number;
  ensemble: string;
  members: EnsembleCalibrationMember[];
}

/** The weight vector that was fitted, with the budget the search spent. */
export interface EnsembleWeightReport {
  weights: number[];
  strategy: string;
  /** Null when a degenerate search left no usable objective (never a non-finite number). */
  objective: number | null;
  objective_name: string;
  folds: number | null;
  /** True when the splitter repeats its folds and only the first pass was scored. */
  repeated_folds_collapsed?: boolean;
  budget: Record<string, number> | null;
  dropped: string[];
}

/** The honest nested estimate: the procedure refitted inside every outer fold. */
export interface EnsembleNestedReport {
  scoring: string;
  outer_cv: number | string;
  inner_cv: number | string;
  folds: (number | null)[];
  mean: number | null;
  std: number | null;
  errors: Array<{ fold: number; detail: string }>;
  /** The weight vector each outer fold's search produced, or null without one. */
  per_fold_weights: Array<{ fold: number; weights: number[] }> | null;
}

export interface EnsembleRecord {
  model_version: string;
  label: string | null;
  created_at: string;
  metrics: Record<string, number | null> | null;
  source: string;
  method: string | null;
  family: string | null;
  aggregation: string | null;
  member_count: number;
  scores: Record<string, unknown> | null;
  calibrated: boolean;
  weighted: boolean;
  nested_score: number | null;
}

export interface EnsembleDetail {
  task_name: string;
  model_version: string;
  label: string | null;
  created_at: string;
  schema: Record<string, { dtype: string }>;
  metrics: Record<string, number | null>;
  ensemble: {
    schema: string;
    method: string;
    family: string;
    parameters: Record<string, unknown>;
    aggregation: string;
    members: EnsembleMemberScore[];
    scoring: string;
    cv: Record<string, unknown>;
    calibration: EnsembleCalibrationReport | null;
    weight_optimization: EnsembleWeightReport | null;
    scores: {
      train_score: number | null;
      cv_score: number | null;
      cv_score_std: number | null;
      cv_folds: (number | null)[];
      cv_error: string | null;
      nested: EnsembleNestedReport | null;
    };
    caveats: string[];
  };
}

export interface FitEnsembleRequest {
  members: string[];
  method: string;
  params?: Record<string, unknown>;
  train_partition?: string;
  scoring?: string | null;
  random_state?: number | null;
  label?: string | null;
  register?: boolean;
  /** Per-member calibration; classification members only. */
  calibration?: { method: string; cv: number; ensemble: string } | null;
  /** Fitted member weights; mutually exclusive with an explicit ``weights`` parameter. */
  weight_optimization?: {
    strategy: string;
    samples?: number;
    rounds?: number;
  } | null;
  /** The honest estimate: refit members, calibration and weights inside each outer fold. */
  honest_cv?: { folds: number; inner_folds: number } | null;
}

export const getEnsembleMethods = (task: string) =>
  get<EnsembleMethodsResponse>(`/api/ensembles/${encodeURIComponent(task)}/methods`);

export const getEnsembleCandidates = (task: string) =>
  get<{ task_name: string; candidates: EnsembleCandidate[] }>(
    `/api/ensembles/${encodeURIComponent(task)}/candidates`,
  );

export const listEnsembles = (task: string) =>
  get<{ task_name: string; ensembles: EnsembleRecord[] }>(
    `/api/ensembles/${encodeURIComponent(task)}`,
  );

export const getEnsemble = (task: string, modelVersion: string) =>
  get<EnsembleDetail>(
    `/api/ensembles/${encodeURIComponent(task)}/${encodeURIComponent(modelVersion)}`,
  );

export const fitEnsemble = (task: string, body: FitEnsembleRequest) =>
  post<{ job_id: string; display_name?: string | null; status: string }>(
    `/api/ensembles/${encodeURIComponent(task)}/fit`,
    body,
  );


/* ------------------------------------------------------------------ */
/* Paired model comparison                                             */
/* ------------------------------------------------------------------ */

export interface ComparisonModelRank {
  mean_rank: number;
  rank_std: number;
  best_folds: number;
  modal_rank: number;
  rank_consistency: number;
  unstable: boolean;
}

export interface ComparisonCalibration {
  available: boolean;
  brier_score?: number | null;
  expected_calibration_error?: number | null;
  reason?: string;
  note?: string;
  labels?: string[];
}

export interface ComparisonModel {
  model_version: string;
  resolved_version: string | null;
  family: string;
  fold_scores: Array<number | null>;
  score_mean: number | null;
  score_std: number | null;
  scored_folds: number;
  fit_time_s: number | null;
  predict_time_ms: number | null;
  parameters: number;
  disk_bytes: number | null;
  integrity: { verified?: boolean; digest?: string | null; error?: string } | null;
  calibration?: ComparisonCalibration;
  rank?: ComparisonModelRank | null;
}

export interface ComparisonRow {
  treatment: string;
  control: string;
  mean_delta: number;
  ci_low: number;
  ci_high: number;
  confidence: number;
  wins: number;
  ties: number;
  losses: number;
  n_pairs: number;
  wilcoxon_statistic: number;
  wilcoxon_p: number;
  p_adjusted: number;
  cliffs_delta: number;
  cliffs_magnitude: "negligible" | "small" | "medium" | "large";
  distinguishable: boolean;
}

export interface ComparisonResult {
  task_name: string;
  partition: string;
  feature_source: string;
  rows: number;
  scoring: string;
  scoring_label: string;
  higher_is_better: boolean;
  family: string;
  cv: {
    splitter: string;
    n_splits: number;
    repeats: number;
    random_state: number;
    folds: number;
    temporal: boolean;
  };
  settings: Record<string, number | null>;
  score_provenance: {
    basis: string;
    exploratory: boolean;
    selected_on_same_data: boolean;
    note: string;
  };
  models: ComparisonModel[];
  statistics: {
    metric_direction: string;
    control: string;
    alpha: number;
    n_resamples: number;
    models: Record<string, { mean: number | null; std: number | null; min: number | null; max: number | null; n: number }>;
    comparisons: ComparisonRow[];
  };
  stability: { n_folds: number; models: Record<string, ComparisonModelRank> };
  trade_off: {
    objectives: Record<string, string>;
    pareto_frontier: string[];
    dominated: Record<string, string>;
    incomplete: string[];
    simpler_within_tolerance: {
      best: string | null;
      best_score?: number | null;
      simpler: string | null;
      simpler_score?: number;
      simpler_complexity?: number;
      tolerance: number;
    };
  };
  n_pairs: number;
  warnings: string[];
}

export const compareBundles = (
  task: string,
  body: {
    model_versions: string[];
    control?: string;
    scoring?: string;
    partition?: string;
    n_splits?: number;
    repeats?: number;
    random_state?: number;
    max_rows?: number | null;
    include_calibration?: boolean;
    n_resamples?: number;
    confidence?: number;
    alpha?: number;
    simpler_tolerance?: number;
  },
) => post<ComparisonResult>(`/api/comparison/${encodeURIComponent(task)}`, body);
