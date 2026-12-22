export const DEFAULT_PAGE_SIZE = 10;

export function pageCount(total: number, pageSize: number): number {
  return Math.max(1, Math.ceil(total / pageSize));
}

/** Keeps a 1-based page number inside the valid range for the given total. */
export function clampPage(page: number, total: number, pageSize: number): number {
  return Math.min(Math.max(1, page), pageCount(total, pageSize));
}

/** Rows of one page (page is 1-based and clamped). */
export function pageSlice<T>(rows: T[], page: number, pageSize: number): T[] {
  const current = clampPage(page, rows.length, pageSize);
  const start = (current - 1) * pageSize;
  return rows.slice(start, start + pageSize);
}

/** "Mostrando 1–10 de 42" for the pager caption; empty list gives "0 de 0". */
export function rangeLabel(total: number, page: number, pageSize: number): string {
  if (total === 0) return "0 de 0";
  const current = clampPage(page, total, pageSize);
  const from = (current - 1) * pageSize + 1;
  const to = Math.min(total, current * pageSize);
  return `${from}–${to} de ${total}`;
}

/** Filters rows by a free-text query matched against the given fields (case-insensitive). */
export function filterRows<T>(rows: T[], query: string, fields: (row: T) => string[]): T[] {
  const q = query.trim().toLowerCase().replace(/^#/, "");
  if (!q) return rows;
  return rows.filter((row) => fields(row).some((f) => f.toLowerCase().includes(q)));
}
