/**
 * Import a `.bundle` from another instance into the current task.
 *
 * A bundle is a pickle, so the server treats it as hostile until admitted: the
 * file is staged in a quarantine directory, its manifest checksum is enforced
 * when supplied, and it is loaded once in a disposable child process before
 * anything reaches `bundles/`. This dialog mirrors that two-step shape — Inspect
 * runs the full admission pass (`dry_run=true`) and shows the report, Import
 * commits. Nothing is written before the second click.
 *
 * The report is where the honest caveats live: a bundle trained on another task,
 * on a different dataset, or against different library versions predicts fine and
 * still misleads, so those warnings are rendered, never swallowed.
 */

import { useMutation } from "@tanstack/react-query";
import { Upload } from "lucide-react";
import { useState } from "react";

import { importBundle } from "../api/client";
import type { BundleImportReport } from "../api/client";
import { Badge, ErrorNote } from "./ui";

export function BundleImportDialog({
  task,
  onClose,
  onImported,
}: {
  task: string;
  onClose: () => void;
  onImported?: (version: string) => void;
}) {
  // Mounted only while the dialog is open (the page conditionally renders it), so
  // the state below is the dialog's whole lifetime — no reset effect needed.
  const [file, setFile] = useState<File | null>(null);
  const [sidecar, setSidecar] = useState<File | null>(null);
  const [version, setVersion] = useState("");
  const [adopt, setAdopt] = useState(false);
  const [report, setReport] = useState<BundleImportReport | null>(null);

  const inspect = useMutation({
    mutationFn: () =>
      importBundle(task, {
        file: file as File,
        sidecar,
        version,
        adoptTask: adopt,
        dryRun: true,
      }),
    onSuccess: (data) => setReport(data),
  });

  const commit = useMutation({
    mutationFn: () =>
      importBundle(task, { file: file as File, sidecar, version, adoptTask: adopt, dryRun: false }),
    onSuccess: (data) => {
      setReport(data);
      onImported?.(data.model_version);
    },
  });

  const written = Boolean(report?.written);
  const busy = inspect.isPending || commit.isPending;

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="bundle-import-title">
      <div className="modal">
        <h3 id="bundle-import-title">
          Import a model bundle into <code>{task}</code>
        </h3>
        <p className="muted" style={{ marginTop: 0 }}>
          A <code>.bundle</code> is a Python pickle: importing one runs code from the file on this
          server. Only import bundles from an instance you trust. The file is staged in quarantine
          and loaded once in a throwaway process before it is admitted, and the import is recorded
          in the bundle&apos;s audit trail as <em>imported</em> — never as a measurement made here.
        </p>

        <div className="row">
          <div className="field" style={{ flex: "1 1 320px" }}>
            <label>Bundle file</label>
            <input
              type="file"
              accept=".bundle,application/octet-stream"
              disabled={busy || written}
              onChange={(event) => {
                setFile(event.target.files?.[0] ?? null);
                setReport(null);
              }}
            />
          </div>
          <div className="field" style={{ flex: "1 1 320px" }}>
            <label>Manifest sidecar (optional, recommended)</label>
            <input
              type="file"
              accept=".json,application/json"
              disabled={busy || written}
              onChange={(event) => {
                setSidecar(event.target.files?.[0] ?? null);
                setReport(null);
              }}
            />
          </div>
        </div>

        <div className="row">
          <div className="field" style={{ flex: "0 1 280px", minWidth: 220 }}>
            <label>Version name (optional)</label>
            <input
              value={version}
              disabled={busy || written}
              placeholder="keep the bundle's own version"
              spellCheck={false}
              onChange={(event) => setVersion(event.target.value)}
            />
            <p className="muted" style={{ margin: "4px 0 0" }}>
              An existing version is never overwritten — a collision becomes{" "}
              <code>&lt;version&gt;-import-&lt;timestamp&gt;</code>.
            </p>
          </div>
          <label className="field" style={{ flex: "0 0 auto", alignSelf: "flex-end", gap: 6 }}>
            <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <input
                type="checkbox"
                checked={adopt}
                disabled={busy || written}
                onChange={(event) => {
                  setAdopt(event.target.checked);
                  setReport(null);
                }}
              />
              Adopt a bundle trained for another task
            </span>
          </label>
        </div>

        {inspect.isError && <ErrorNote error={inspect.error} />}
        {commit.isError && <ErrorNote error={commit.error} />}

        {report && <ImportReport report={report} />}

        <div className="row" style={{ marginTop: 14, justifyContent: "flex-end" }}>
          <button className="btn" onClick={onClose} disabled={busy}>
            {written ? "Close" : "Cancel"}
          </button>
          {!written && (
            <>
              <button
                className="btn"
                disabled={!file || busy}
                title={file ? "Run every admission check without writing" : "Choose a bundle first"}
                onClick={() => inspect.mutate()}
              >
                {inspect.isPending ? "Inspecting…" : "Inspect"}
              </button>
              <button
                className="btn primary"
                disabled={!file || !report || busy || report.written}
                title={
                  report
                    ? "Write the bundle into this task"
                    : "Inspect the bundle first — the report is the admission decision"
                }
                onClick={() => commit.mutate()}
              >
                <Upload size={15} /> {commit.isPending ? "Importing…" : "Import"}
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function ImportReport({ report }: { report: BundleImportReport }) {
  const skew = Object.entries(report.dependency_skew ?? {});
  return (
    <div style={{ marginTop: 12 }}>
      <div className="success-note" style={report.written ? undefined : { background: "var(--panel-2)" }}>
        {report.written ? (
          <>
            Imported as <code>{report.model_version}</code>
            {report.imported_at ? ` at ${report.imported_at}` : ""}.
          </>
        ) : (
          <>
            Nothing written yet — the bundle passes admission and would be stored as{" "}
            <code>{report.model_version}</code>.
          </>
        )}
      </div>

      <dl className="kv" style={{ marginTop: 10 }}>
        <dt>Origin task</dt>
        <dd>
          {report.origin_task ?? "—"}
          {report.origin_task && report.origin_task !== report.task_name ? (
            <Badge tone="warn">adopted</Badge>
          ) : null}
        </dd>
        <dt>Origin version</dt>
        <dd className="mono">{report.origin_model_version ?? "—"}</dd>
        <dt>Created</dt>
        <dd>{report.origin_created_at ?? "—"}</dd>
        <dt>Model</dt>
        <dd>
          {report.model_class ?? "—"}
          {report.n_features !== null ? ` · ${report.n_features} features` : ""}
          {report.temporal ? " · temporal" : ""}
        </dd>
        <dt>Integrity</dt>
        <dd>
          {report.integrity?.verified ? (
            <Badge tone="ok">checksum verified</Badge>
          ) : (
            <Badge tone="warn">no sidecar — integrity unverified</Badge>
          )}
        </dd>
        <dt>Metrics carried</dt>
        <dd>{report.metrics.length ? report.metrics.join(", ") : "none"}</dd>
      </dl>

      {skew.length > 0 && (
        <>
          <h4 style={{ marginBottom: 4 }}>Dependency skew</h4>
          <p className="muted" style={{ marginTop: 0 }}>
            The bundle was written against different library versions; predictions may drift.
          </p>
          <table className="table">
            <thead>
              <tr>
                <th>Package</th>
                <th>Bundle</th>
                <th>This server</th>
              </tr>
            </thead>
            <tbody>
              {skew.map(([name, pair]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td className="mono">{pair.bundle ?? "—"}</td>
                  <td className="mono">{pair.server ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}

      {report.warnings.length > 0 && (
        <>
          <h4 style={{ marginBottom: 4 }}>Warnings</h4>
          <ul style={{ marginTop: 0 }}>
            {report.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}
