import type { ExperimentalXgXa } from "./types";

export type EnabledXgXa = Extract<ExperimentalXgXa, { status: "experimental" }>;

/** The section is shown only when the backend computed the estimates. */
export function isXgEnabled(data: ExperimentalXgXa | undefined): data is EnabledXgXa {
  return !!data && data.status === "experimental";
}

export function formatXg(value: number): string {
  return value.toFixed(2);
}
