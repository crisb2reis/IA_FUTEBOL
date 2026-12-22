"use client";

import { rangeLabel, clampPage, pageCount } from "@/lib/paging";
import styles from "./Pager.module.css";

interface PagerProps {
  total: number;
  page: number;
  pageSize: number;
  onPageChange: (page: number) => void;
}

/** Previous/next controls and a caption for a paginated table. Hidden when everything fits on one page. */
export function Pager({ total, page, pageSize, onPageChange }: PagerProps) {
  if (total <= pageSize) return null;
  const current = clampPage(page, total, pageSize);
  const last = pageCount(total, pageSize);

  return (
    <nav className={styles.pager} aria-label="Paginação da tabela">
      <span className={styles.caption}>{rangeLabel(total, current, pageSize)}</span>
      <div className={styles.controls}>
        <button
          type="button"
          className={styles.button}
          onClick={() => onPageChange(current - 1)}
          disabled={current <= 1}
        >
          Anterior
        </button>
        <span className={styles.caption}>
          Página {current} de {last}
        </span>
        <button
          type="button"
          className={styles.button}
          onClick={() => onPageChange(current + 1)}
          disabled={current >= last}
        >
          Próxima
        </button>
      </div>
    </nav>
  );
}
