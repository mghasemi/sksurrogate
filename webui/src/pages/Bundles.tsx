import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, Package, Upload } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";

import {
  BASELINE_ESTIMATORS,
  BEST_METRIC_PREFERENCE,
  bundleDownloadUrl,
  exportMlflowUrl,
  findBestBundle,
  getBundle,
  getBundlePipeline,
  listBundles,
  listPreservedModels,
  preserveBundle,
  recoverModel,
  registrySummary,
  retryUnlessNotFound,
  trainBaseline,
} from "../api/client";
import type { BundleSummary, PreservedSnapshot, TrainBaselineResponse } from "../api/client";
import { BundleImportDialog } from "../components/BundleImport";
import { LineageRail } from "../components/LineageRail";
import { Badge, Card, ErrorNote, JsonView, Loading, Table, fmtNum } from "../components/ui";
import { useDefaultPartition } from "../lib/partition";
import { useTask } from "../lib/task-context";

export default function BundlesPage() {
  const { task } = useTask();
  const qc = useQueryClient();

  const [estimator, setEstimator] = useState<string>(BASELINE_ESTIMATORS[0]);
  const defaultTrainPartition = useDefaultPartition(task);
  const [trainPartition, setTrainPartition] = useState("");
  const [validationPartition, setValidationPartition] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  /** "" = the default preference (held-out score, then training score). */
  const [rankMetric, setRankMetric] = useState<string>("");
  const [importOpen, setImportOpen] = useState(false);
  const effectiveTrainPartition = trainPartition || defaultTrainPartition;
  // A typed partition belongs to the task it was typed for.
  useEffect(() => {
    setTrainPartition("");
  }, [task]);

  const listQ = useQuery({ queryKey: ["bundles-list", task], queryFn: () => listBundles(task), enabled: !!task });

  const detailQ = useQuery<BundleSummary>({
    queryKey: ["bundle-detail", task, selected],
    queryFn: () => getBundle(task, selected!),
    enabled: !!task && !!selected,
  });

  // A 404 here means "no bundle carries that metric yet" — not an error worth showing.
  const bestQ = useQuery({
    queryKey: ["bundle-best", task, rankMetric],
    queryFn: () =>
      findBestBundle(task, rankMetric ? [rankMetric] : BEST_METRIC_PREFERENCE),
    enabled: !!task,
    retry: retryUnlessNotFound,
  });
  const bestVersion = bestQ.data?.model_version ?? null;

  const preservedQ = useQuery({
    queryKey: ["bundle-preserved", task],
    queryFn: () => listPreservedModels(task),
    enabled: !!task,
  });

  const trainMut = useMutation({
    mutationFn: () =>
      trainBaseline(task, {
        estimator,
        train_partition: effectiveTrainPartition || undefined,
        validation_partition: validationPartition || null,
      }),
    onSuccess: (res) => {
      qc.invalidateQueries({ queryKey: ["bundles-list", task] });
      qc.invalidateQueries({ queryKey: ["bundle-best", task] });
      setSelected(res.model_version);
    },
  });

  const preserveMut = useMutation({
    mutationFn: (version: string) => preserveBundle(task, version),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["bundle-preserved", task] }),
  });

  const recoverMut = useMutation({
    mutationFn: (pickleId: number) => recoverModel(task, pickleId),
    onSuccess: (res) => {
      qc.invalidateQueries({ queryKey: ["bundles-list", task] });
      qc.invalidateQueries({ queryKey: ["bundle-preserved", task] });
      setSelected(res.model_version);
    },
  });

  const bundles = listQ.data?.bundles ?? [];

  // Named registry aliases give bundles human labels in this table; the Registry page owns
  // the cache entry under the same key, and a 404 just means "no registry state yet".
  const aliasQ = useQuery({
    queryKey: ["registry-summary", task],
    queryFn: () => registrySummary(task),
    enabled: !!task,
    retry: retryUnlessNotFound,
  });

  /** Sorted named aliases pointing at each model version (empty when none has been set). */
  const aliasByVersion = useMemo(() => {
    const map = new Map<string, string[]>();
    for (const [name, entry] of Object.entries(aliasQ.data?.named_aliases ?? {})) {
      const names = map.get(entry.model_version) ?? [];
      names.push(name);
      map.set(entry.model_version, names);
    }
    for (const names of map.values()) names.sort();
    return map;
  }, [aliasQ.data]);

  return (
    <div className="stack">
      <div className="page-head">
        <h1>Model Bundles</h1>
        <span className="desc">Train baselines and inspect schema, metrics & audit trail for task “{task || "…"}”</span>
      </div>

      {!task && <div className="error-note">Pick a task name in the top bar first.</div>}

      <Card title="Train a baseline" sub="Fits one estimator on a registered partition and saves a .bundle under var/sksurrogate-api/bundles/{task}/">
        <div className="row">
          <div className="field fixed" style={{ flex: "0 1 240px", minWidth: 180 }}>
            <label>Estimator</label>
            <select value={estimator} onChange={(e) => setEstimator(e.target.value)}>
              {BASELINE_ESTIMATORS.map((e) => (
                <option key={e}>{e}</option>
              ))}
            </select>
          </div>
          <div className="field fixed" style={{ flex: "0 1 150px", minWidth: 120 }}>
            <label>Train partition</label>
            <input value={effectiveTrainPartition} onChange={(e) => setTrainPartition(e.target.value)} spellCheck={false} />
          </div>
          <div className="field fixed" style={{ flex: "0 1 170px", minWidth: 130 }}>
            <label>Validation partition (optional)</label>
            <input value={validationPartition} onChange={(e) => setValidationPartition(e.target.value)} placeholder="leave empty to skip" spellCheck={false} />
          </div>
        </div>

        {trainMut.isError && <ErrorNote error={trainMut.error} />}
        {trainMut.isSuccess && (
          <div className="success-note">
            Trained <code>{(trainMut.data as TrainBaselineResponse).model_version}</code> —{" "}
            {Object.entries((trainMut.data as TrainBaselineResponse).metrics)
              .map(([k, v]) => `${k}=${fmtNum(v)}`)
              .join(", ")}
          </div>
        )}

        <button className="btn primary" disabled={!task || trainMut.isPending} onClick={() => trainMut.mutate()}>
          {trainMut.isPending ? "Training…" : "Train baseline"}
        </button>
      </Card>

      <Card
        title={`Bundles (${fmtNum(bundles.length)})`}
        sub={
          bestQ.data
            ? `Best by ${bestQ.data.metric} = ${fmtNum(bestQ.data.value)} on ${bestQ.data.model_version}` +
              ` (${bestQ.data.scope ?? "stored metric"}; ${bestQ.data.direction === "lower" ? "lower" : "higher"} is better)` +
              " · aliases are assigned on Registry & Deployment → Model aliases"
            : "No bundle carries a rankable score metric yet · aliases are assigned on Registry & Deployment → Model aliases"
        }
        actions={
          <>
            <div className="field" style={{ minWidth: 190 }}>
              <label>Rank by</label>
              <select value={rankMetric} onChange={(e) => setRankMetric(e.target.value)}>
                <option value="">default (held-out, then training score)</option>
                <option value="score">validation score</option>
                <option value="train_score">training score</option>
                <option value="cv_score">ensemble CV score</option>
                <option value="mae">MAE (backtest)</option>
                <option value="rmse">RMSE (backtest)</option>
                <option value="mase">MASE (backtest)</option>
                <option value="smape">sMAPE (backtest)</option>
              </select>
            </div>
            <button
              className="btn"
              disabled={!bestVersion}
              title={bestVersion ? `Select ${bestVersion}` : "No bundle carries a rankable score metric"}
              onClick={() => bestVersion && setSelected(bestVersion)}
            >
              ★ Jump to best
            </button>
            {/* Aliases are edited on Registry & Deployment; this is the shortcut there. */}
            <Link className="btn" to="/registry" title="Assign or change a named alias on Registry & Deployment">
              Assign alias…
            </Link>
            <button
              className="btn"
              disabled={!task}
              title="Import a .bundle produced on another instance (administrators only)"
              onClick={() => setImportOpen(true)}
            >
              <Upload size={15} /> Import bundle
            </button>
          </>
        }
      >
        {listQ.isLoading && task && <Loading />}
        {listQ.isError && <ErrorNote error={listQ.error} />}
        {bundles.length === 0 && !listQ.isLoading && (
          <p className="muted">No bundles yet — train a baseline above or run an experiment.</p>
        )}
        {bundles.length > 0 && (
          <Table<string>
            columns={["Model version", "Alias", "", "Selected"]}
            rows={[...bundles].reverse()}
            keyOf={(v) => v}
            render={(v) => {
              const aliases = aliasByVersion.get(v);
              return [
                <td key="v" className="mono">{v}</td>,
                <td key="a">{aliases && aliases.length > 0 ? aliases.join(", ") : <span className="muted">—</span>}</td>,
                <td key="b">{v === bestVersion && <Badge tone="ok">★ best</Badge>}</td>,
                <td key="s">
                  <button className={`btn${selected === v ? " primary" : ""}`} onClick={() => setSelected(v)}>
                    Inspect
                  </button>
                </td>,
              ];
            }}
          />
        )}
      </Card>

      <PreservedCard
        task={task}
        snapshots={preservedQ.data?.snapshots ?? []}
        loading={preservedQ.isLoading}
        error={preservedQ.error}
        recovering={recoverMut.isPending}
        recovered={recoverMut.data}
        onRecover={(pickleId) => {
          if (window.confirm(`Recover snapshot #${pickleId} as a new bundle version?`)) recoverMut.mutate(pickleId);
        }}
        recoverError={recoverMut.isError ? recoverMut.error : null}
      />

      {selected && (
        <>
          <LineageRail task={task} modelVersion={selected} />
          <PipelineVisualization task={task} modelVersion={selected} />
          <Card
            title={
              <>
                Bundle {selected} {selected === bestVersion && <Badge tone="ok">★ best</Badge>}
              </>
            }
            sub={
              detailQ.data?.label
                ? `${detailQ.data.label} · ${detailQ.data.created_at}`
                : detailQ.data?.created_at
            }
            actions={
              <>
                <button
                  className="btn"
                  disabled={preserveMut.isPending}
                  onClick={() => preserveMut.mutate(selected)}
                >
                  <Package size={15} /> {preserveMut.isPending ? "Preserving…" : "Preserve snapshot"}
                </button>
                <a className="btn" href={exportMlflowUrl(task, selected)}>
                  <Download size={15} /> Export MLflow
                </a>
                <a className="btn" href={bundleDownloadUrl(task, selected)}>
                  <Download size={15} /> Download bundle
                </a>
              </>
            }
          >
            {detailQ.isLoading && <Loading />}
            {detailQ.isError && <ErrorNote error={detailQ.error} />}
            {preserveMut.isError && <ErrorNote error={preserveMut.error} />}
            {preserveMut.isSuccess && (
              <div className="success-note">
                Preserved snapshot <code>#{preserveMut.data.pickle_id}</code> (model {preserveMut.data.model_id}).
              </div>
            )}
          {detailQ.data && (
            <>
              <div className="grid cols-2">
                <div>
                  <h3 style={{ marginTop: 0 }}>Metrics</h3>
                  <dl className="kv">
                    {Object.entries(detailQ.data.metrics).map(([k, v]) => (
                      <MetricRow key={k} k={k} v={v} />
                    ))}
                  </dl>

                  <h3 style={{ marginTop: 16 }}>Schema</h3>
                  <div className="chips">
                    {Object.entries(detailQ.data.schema).map(([col, s]) => (
                      <span key={col} className="chip" title={s.dtype}>
                        {col}: {s.dtype}
                      </span>
                    ))}
                  </div>

                  <h3 style={{ marginTop: 16 }}>Lineage</h3>
                  <dl className="kv">
                    <dt>Dataset fingerprint</dt>
                    <dd className="mono">{detailQ.data.dataset_fingerprint ?? "—"}</dd>
                    <dt>Run id</dt>
                    <dd className="mono">{detailQ.data.run_id ?? "—"}</dd>
                    <dt>Owner</dt>
                    <dd>{detailQ.data.owner ?? "—"}</dd>
                  </dl>
                </div>

                <div>
                  <h3 style={{ marginTop: 0 }}>Dependencies</h3>
                  <JsonView data={detailQ.data.dependencies} />
                  <h3 style={{ marginTop: 16 }}>Audit events</h3>
                  <JsonView data={detailQ.data.audit_events} />
                </div>
              </div>
            </>
          )}
          </Card>
        </>
      )}

      {importOpen && task && (
        <BundleImportDialog
          task={task}
          onClose={() => setImportOpen(false)}
          onImported={(version) => {
            qc.invalidateQueries({ queryKey: ["bundles-list", task] });
            qc.invalidateQueries({ queryKey: ["bundle-best", task] });
            setSelected(version);
          }}
        />
      )}
    </div>
  );
}

function PipelineVisualization({ task, modelVersion }: { task: string; modelVersion: string }) {
  const pipelineQ = useQuery({
    queryKey: ["bundle-pipeline", task, modelVersion],
    queryFn: () => getBundlePipeline(task, modelVersion),
    enabled: !!task && !!modelVersion,
  });
  const document = pipelineQ.data && `<!doctype html><html><head>
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
    <style>
      html { color-scheme: dark; }
      body { margin: 16px; background: #10141d; color: #e6ebf4; font-family: sans-serif; }
      .sk-top-container.sk-global {
        --sklearn-color-text: #e6ebf4;
        --sklearn-color-text-muted: #aab6cb;
        --sklearn-color-text-on-default-background: #aab6cb;
        --sklearn-color-background: #10141d;
        --sklearn-color-border-box: #607da7;
        --sklearn-color-line: #607da7;
        --sklearn-color-icon: #aab6cb;
        --sklearn-color-unfitted-level-0: #182032;
        --sklearn-color-unfitted-level-1: #60a5fa;
        --sklearn-color-unfitted-level-2: #263958;
        --sklearn-color-unfitted-level-3: #60a5fa;
        --sklearn-color-fitted-level-0: #182032;
        --sklearn-color-fitted-level-1: #60a5fa;
        --sklearn-color-fitted-level-2: #263958;
        --sklearn-color-fitted-level-3: #60a5fa;
      }
      .sk-top-container .estimator-table .parameters-table tr:nth-child(odd) { background: #182032; }
      .sk-top-container .estimator-table .parameters-table tr:nth-child(even) { background: #202c42; }
      .sk-top-container .estimator-table .parameters-table tr:hover td { background: #263958; }
      .sk-top-container .estimator-table .default td,
      .sk-top-container .estimator-table th { color: #e6ebf4; }
      .sk-top-container .estimator-table .user-set td { color: #93c5fd; }
      .sk-top-container .estimator-table .user-set td i,
      .sk-top-container .estimator-table .default td i { color: inherit; }
      .copy-paste-icon { display: none !important; }
      a { pointer-events: none; cursor: default; }
    </style>
    </head>${pipelineQ.data.html}</html>`;

  return (
    <Card title="Trained pipeline" sub="Scikit-learn's diagram shows the stored estimator and its nested components. Expand blocks to inspect parameters; custom estimators may appear as a single block.">
      {pipelineQ.isLoading && <Loading label="Loading pipeline…" />}
      {pipelineQ.isError && <ErrorNote error={pipelineQ.error} />}
      {document && (
        <>
          <iframe
            title={`Pipeline for ${modelVersion}`}
            sandbox=""
            srcDoc={document}
            className="pipeline-frame"
          />
          <p className="hint">Documentation links and copy controls are disabled in this isolated view.</p>
        </>
      )}
    </Card>
  );
}

function MetricRow({ k, v }: { k: string; v: number }) {
  return (
    <>
      <dt>{k}</dt>
      <dd>{fmtNum(v)}</dd>
    </>
  );
}

/**
 * Preserved (pickled) snapshots for the task, from mltrace's `saved` table.
 *
 * Recovery re-materializes the fitted estimator server-side and re-saves it as
 * a brand-new bundle version, so the list stays append-only — recovering never
 * overwrites the snapshot it came from.
 */
function PreservedCard({
  task,
  snapshots,
  loading,
  error,
  recovering,
  recovered,
  recoverError,
  onRecover,
}: {
  task: string;
  snapshots: PreservedSnapshot[];
  loading: boolean;
  error: unknown;
  recovering: boolean;
  recovered?: { pickle_id: number; model_type: string; smoke_score: number | null; model_version: string };
  recoverError: unknown;
  onRecover: (pickleId: number) => void;
}) {
  return (
    <Card
      title={`Preserved snapshots (${fmtNum(snapshots.length)})`}
      sub="Point-in-time pickles of fitted estimators kept inside the task's mltrace database."
    >
      {loading && <Loading />}
      {error ? <ErrorNote error={error} /> : null}
      {!task && <p className="muted">Pick a task to see its preserved snapshots.</p>}
      {task && !loading && snapshots.length === 0 && (
        <p className="muted">Nothing preserved yet — use “Preserve snapshot” on a bundle above.</p>
      )}
      {recoverError ? <ErrorNote error={recoverError} /> : null}
      {recovered && (
        <div className="success-note">
          Recovered #{recovered.pickle_id} ({recovered.model_type}) as{" "}
          <code>{recovered.model_version}</code>
          {recovered.smoke_score !== null && <> — train score {fmtNum(recovered.smoke_score)}</>}
        </div>
      )}
      {snapshots.length > 0 && (
        <Table<PreservedSnapshot>
          columns={["Pickle id", "Mlmodel id", "Preserved at", ""]}
          rows={snapshots}
          keyOf={(s) => s.pickle_id}
          render={(s) => [
            <td key="p" className="mono">#{s.pickle_id}</td>,
            <td key="m" className="mono">{s.model_id}</td>,
            <td key="t" className="mono">{s.init_date}</td>,
            <td key="a">
              <button className="btn" disabled={recovering} onClick={() => onRecover(s.pickle_id)}>
                {recovering ? "Recovering…" : "Recover as new version"}
              </button>
            </td>,
          ]}
        />
      )}
    </Card>
  );
}
