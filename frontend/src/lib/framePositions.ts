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
// Minimum playback-time change before the UI re-renders. Must not exceed one frame at 25 fps
// (0.04 s): a larger value lets the published time lag more than one frame behind the video.
export const TIME_PUBLISH_THRESHOLD_S = 0.04;

/**
 * Decides whether a new video time should be published to React state.
 * During playback, publish only after the time moved by the threshold; while paused or seeking,
 * publish any change so the last position is never left stale.
 */
export function shouldPublishTime(
  published: number,
  current: number,
  paused: boolean,
  seeking: boolean,
  thresholdS: number = TIME_PUBLISH_THRESHOLD_S,
): boolean {
  if (Number.isNaN(published)) return true;
  if (current === published) return false;
  if (paused || seeking) return true;
  return Math.abs(current - published) >= thresholdS;
}

export interface HeldSnapshot {
  jobId: string;
  snapshot: FrameSnapshot | null;
}

/** True when `b` would not change what `a` holds (same job, same frame or same null). */
export function isSameHeld(a: HeldSnapshot | null, b: HeldSnapshot): boolean {
  if (a === null || a.jobId !== b.jobId) return false;
  if (a.snapshot === null || b.snapshot === null) return a.snapshot === b.snapshot;
  return a.snapshot.frameId === b.snapshot.frameId;
}

/**
 * Snapshot to keep showing while a new window loads: only the last one from the same job.
 * Returns null for another job, so positions never leak across jobs.
 */
export function heldSnapshotFor(held: HeldSnapshot | null, jobId: string | null): FrameSnapshot | null {
  if (held === null || jobId === null || held.jobId !== jobId) return null;
  return held.snapshot;
}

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
