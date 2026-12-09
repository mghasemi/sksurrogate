/**
 * Which component packs the visual editor's library panel shows.
 *
 * This is a *browser preference*, like the API base URL: it filters the panel,
 * never the search-space document. A card that already names a component from a
 * hidden pack keeps rendering, still round-trips byte-for-byte through
 * `modelToSpace`, and submits unchanged — hiding is a view, not a migration, and
 * silently stripping components from a saved space would be data loss.
 *
 * The stored value is the **hidden** set (not the visible set) so a pack added in
 * a later release appears by default instead of needing a migration.
 */

import { useSyncExternalStore } from "react";

/** Packs the editor cannot hide: without them the panel has no estimator. */
export const ALWAYS_ON_LIBRARIES: ReadonlySet<string> = new Set(["sklearn", "sksurrogate", "imblearn"]);

/** Display names for the library ids the API's component catalog emits. */
export const LIBRARY_LABELS: Record<string, string> = {
  sklearn: "scikit-learn",
  sksurrogate: "SKSurrogate",
  imblearn: "imbalanced-learn",
  xgboost: "XGBoost",
  lightgbm: "LightGBM",
  rgf: "RGF",
  tabicl: "TabICL",
  lego: "scikit-lego",
  "feature-engine": "feature-engine",
};

const STORAGE_KEY = "sksurrogate_hidden_libraries";

export function libraryLabel(library: string): string {
  return LIBRARY_LABELS[library] ?? library;
}

function read(): Set<string> {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return new Set();
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return new Set();
    return new Set(parsed.filter((value): value is string => typeof value === "string"));
  } catch {
    // A corrupt preference must not break the editor: fall back to "nothing hidden".
    return new Set();
  }
}

let snapshot: Set<string> = typeof localStorage === "undefined" ? new Set() : read();
const listeners = new Set<() => void>();

function emit(): void {
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** The hidden packs for this browser (a new Set on every change, never mutated). */
export function getHiddenLibraries(): Set<string> {
  return snapshot;
}

/** Replace the hidden set; always-on packs are dropped from the request. */
export function setHiddenLibraries(next: Iterable<string>): void {
  const hidden = new Set([...next].filter((library) => !ALWAYS_ON_LIBRARIES.has(library)));
  snapshot = hidden;
  try {
    if (hidden.size === 0) localStorage.removeItem(STORAGE_KEY);
    else localStorage.setItem(STORAGE_KEY, JSON.stringify([...hidden].sort()));
  } catch {
    // Private mode / storage disabled: the in-memory preference still applies.
  }
  emit();
}

export function isLibraryHidden(library: string, hidden: ReadonlySet<string>): boolean {
  return !ALWAYS_ON_LIBRARIES.has(library) && hidden.has(library);
}

/** Live view of the hidden set; re-renders on every change in this tab. */
export function useHiddenLibraries(): ReadonlySet<string> {
  return useSyncExternalStore(subscribe, getHiddenLibraries, getHiddenLibraries);
}
