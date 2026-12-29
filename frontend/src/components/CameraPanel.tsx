"use client";

import { coverageLabel } from "@/lib/calibration";
import { framingLabel, gateStatus, resolutionLabel } from "@/lib/camera";
import type { CalibrationCoverage, CameraGateSummary } from "@/lib/types";
import styles from "./CameraPanel.module.css";

interface CameraPanelProps {
  gate: CameraGateSummary | undefined;
  coverage?: CalibrationCoverage;
}

export function CameraPanel({ gate, coverage }: CameraPanelProps) {
  if (!gate && !coverage) return null;
  const status = gate ? gateStatus(gate) : null;
  const toneClass = status
    ? status.tone === "ok" ? styles.ok : status.tone === "warn" ? styles.warn : styles.error
    : "";

  return (
    <section className={styles.section} aria-labelledby="camera-heading">
      <h3 id="camera-heading" className={styles.heading}>Câmera e enquadramento</h3>
      {gate ? (
        <dl className={styles.grid}>
          <div><dt>Resolução</dt><dd>{resolutionLabel(gate.width, gate.height)}</dd></div>
          <div><dt>FPS</dt><dd>{gate.fps.toFixed(1)}</dd></div>
          <div>
            <dt>Escala estimada</dt>
            <dd>
              {gate.estimated_px_per_m !== undefined ? `${gate.estimated_px_per_m.toFixed(1)} px/m` : "não informado"}
            </dd>
          </div>
          <div><dt>Enquadramento</dt><dd>{framingLabel(gate.framing_type)}</dd></div>
          <div><dt>Modo do gate</dt><dd>{gate.mode === "strict" ? "Estrito" : "Aviso"}</dd></div>
          <div><dt>Resultado</dt><dd><span className={`${styles.status} ${toneClass}`}>{status?.text}</span></dd></div>
          <div><dt>Cobertura de calibração</dt><dd>{coverageLabel(coverage)}</dd></div>
        </dl>
      ) : (
        <dl className={styles.grid}>
          <div><dt>Cobertura de calibração</dt><dd>{coverageLabel(coverage)}</dd></div>
        </dl>
      )}
      {gate && gate.warnings.length > 0 ? (
        <p className={styles.note}>
          {gate.warnings.length} aviso(s) de qualidade ou enquadramento aparecem acima.
        </p>
      ) : null}
    </section>
  );
}
