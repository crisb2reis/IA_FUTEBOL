"use client";

import { useRef, type KeyboardEvent } from "react";
import styles from "./ResultTabs.module.css";

export interface ResultTab<T extends string> {
  id: T;
  label: string;
}

interface ResultTabsProps<T extends string> {
  idPrefix: string;
  tabs: ResultTab<T>[];
  active: T;
  onChange: (id: T) => void;
}

/** Accessible tablist (WAI-ARIA pattern): arrow keys move focus, Home/End jump to the ends. */
export function ResultTabs<T extends string>({ idPrefix, tabs, active, onChange }: ResultTabsProps<T>) {
  const buttonRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  const focusTab = (index: number) => {
    const next = tabs[(index + tabs.length) % tabs.length];
    onChange(next.id);
    buttonRefs.current[next.id]?.focus();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    if (event.key === "ArrowRight") {
      event.preventDefault();
      focusTab(index + 1);
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      focusTab(index - 1);
    } else if (event.key === "Home") {
      event.preventDefault();
      focusTab(0);
    } else if (event.key === "End") {
      event.preventDefault();
      focusTab(tabs.length - 1);
    }
  };

  return (
    <div role="tablist" aria-label="Seções do resultado" className={styles.tablist}>
      {tabs.map((tab, index) => {
        const selected = tab.id === active;
        return (
          <button
            key={tab.id}
            ref={(el) => {
              buttonRefs.current[tab.id] = el;
            }}
            type="button"
            role="tab"
            id={`${idPrefix}-tab-${tab.id}`}
            aria-selected={selected}
            aria-controls={`${idPrefix}-panel`}
            tabIndex={selected ? 0 : -1}
            className={`${styles.tab} ${selected ? styles.tabActive : ""}`}
            onClick={() => onChange(tab.id)}
            onKeyDown={(event) => handleKeyDown(event, index)}
          >
            {tab.label}
          </button>
        );
      })}
    </div>
  );
}
