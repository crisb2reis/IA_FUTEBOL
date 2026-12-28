import type { PositionPoint } from "./types";

export interface PositionFrame {
  frameId: number;
  timestampS: number;
  points: PositionPoint[];
}

export interface FrameSnapshot {
  frameId: number;
  timestampS: number;
  players: PositionPoint[];
  ball: PositionPoint | null;
}

const FALLBACK_FRAME_INTERVAL_S = 0.04;
// A frame is accepted only if it is within this many frame intervals of the video time.
const MAX_FRAME_DISTANCE_INTERVALS = 1.5;

/** Groups per-track points by frame, sorted by timestamp. */
export function groupFrames(points: PositionPoint[]): PositionFrame[] {
  const byFrame = new Map<number, PositionFrame>();
  for (const p of points) {
    let frame = byFrame.get(p.frame_id);
    if (!frame) {
      frame = { frameId: p.frame_id, timestampS: p.timestamp_s, points: [] };
      byFrame.set(p.frame_id, frame);
    }
    frame.points.push(p);
  }
  return [...byFrame.values()].sort((a, b) => a.timestampS - b.timestampS);
}

/** Median gap between consecutive frames, derived from the data (no fps needed). */
export function frameIntervalS(frames: PositionFrame[]): number {
  const gaps: number[] = [];
  for (let i = 1; i < frames.length; i++) {
    const gap = frames[i].timestampS - frames[i - 1].timestampS;
    if (gap > 0) gaps.push(gap);
  }
  if (gaps.length === 0) return FALLBACK_FRAME_INTERVAL_S;
  gaps.sort((a, b) => a - b);
  return gaps[Math.floor(gaps.length / 2)];
}

/**
 * Returns the frame closest to `timeS`, or null when no frame is close enough
 * (for example, a stretch without homography). Ball absence is reported as
 * `ball: null`, not as a missing frame.
 */
export function snapshotAt(
  frames: PositionFrame[],
  timeS: number,
  intervalS: number = frameIntervalS(frames),
): FrameSnapshot | null {
  if (frames.length === 0) return null;

  let lo = 0;
  let hi = frames.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].timestampS < timeS) lo = mid + 1;
    else hi = mid;
  }

  let best: PositionFrame | null = null;
  for (const idx of [lo - 1, lo]) {
    if (idx < 0 || idx >= frames.length) continue;
    const candidate = frames[idx];
    if (
      best === null ||
      Math.abs(candidate.timestampS - timeS) < Math.abs(best.timestampS - timeS)
    ) {
      best = candidate;
    }
  }
  if (best === null) return null;
  if (Math.abs(best.timestampS - timeS) > MAX_FRAME_DISTANCE_INTERVALS * intervalS) return null;

  const ball = best.points.find((p) => p.role === "ball") ?? null;
  const players = best.points.filter((p) => p.role !== "ball");
  return { frameId: best.frameId, timestampS: best.timestampS, players, ball };
}
