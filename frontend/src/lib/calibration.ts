import type { CalibrationCoverage } from "./types";

/**
 * Text for the calibration coverage (share of frames with a valid homography).
 * No data is "sem dados", never 0%: a missing value means the pipeline did not measure it.
 */
export function coverageLabel(coverage: CalibrationCoverage | undefined): string {
  const value = coverage?.total.coverage;
  if (value === null || value === undefined) return "sem dados";
  return `${(value * 100).toFixed(1)}%`;
}

/** True only when there is data and it is below the configured warning threshold. */
export function isLowCoverage(coverage: CalibrationCoverage | undefined): boolean {
  return coverage !== undefined && coverage.total.coverage !== null && coverage.low;
}
