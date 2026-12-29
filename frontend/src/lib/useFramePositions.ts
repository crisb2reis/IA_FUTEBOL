"use client";

import { useEffect, useMemo, useRef, useState, type RefObject } from "react";
import { fetchJobPositions } from "./api";
import {
  frameIntervalS,
  groupFrames,
  heldSnapshotFor,
  isSameHeld,
  shouldPublishTime,
  snapshotAt,
  type FrameSnapshot,
  type HeldSnapshot,
  type PositionFrame,
} from "./framePositions";

// Positions are fetched in a window around the playhead, one frame at a time (stride 1),
// so the minimap can match the video frame exactly.
const WINDOW_HALF_S = 10;
// Fetch a new window when the playhead gets this close to the window edge.
const EDGE_MARGIN_S = 2;
// After a failed fetch, retry automatically up to this many times (wait grows each time).
const MAX_RETRIES = 3;
const RETRY_BASE_MS = 2000;

interface PositionWindow {
  jobId: string;
  start: number;
  end: number;
  frames: PositionFrame[];
}

interface FetchFailure {
  jobId: string;
  message: string;
  attempts: number;
}

export type FramePositionsState =
  | { status: "disabled" }
  | { status: "loading"; snapshot: FrameSnapshot | null }
  | { status: "error"; message: string }
  | { status: "ready"; snapshot: FrameSnapshot | null };

/**
 * Current playback time of a <video>, read every animation frame. Re-renders are limited by
 * shouldPublishTime (every 0.04 s during playback, any change while paused or seeking).
 */
export function useVideoTime(videoRef: RefObject<HTMLVideoElement | null>): number {
  const [time, setTime] = useState(0);

  useEffect(() => {
    let frameId = 0;
    let published = Number.NaN;
    const tick = () => {
      const video = videoRef.current;
      const current = video?.currentTime ?? 0;
      if (shouldPublishTime(published, current, video?.paused ?? true, video?.seeking ?? false)) {
        published = current;
        setTime(current);
      }
      frameId = requestAnimationFrame(tick);
    };
    frameId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frameId);
  }, [videoRef]);

  return time;
}

/** Per-frame positions around `time`, fetched from /positions in a sliding window. */
export function useFramePositions(
  jobId: string | null,
  time: number,
  enabled: boolean,
): FramePositionsState {
  const [win, setWin] = useState<PositionWindow | null>(null);
  const [failure, setFailure] = useState<FetchFailure | null>(null);
  // Bumped by the retry timer; makes the fetch effect run again after a failure.
  const [retryTick, setRetryTick] = useState(0);
  const timeRef = useRef(time);
  // Last snapshot produced by a ready window, shown while the next window loads.
  const [held, setHeld] = useState<HeldSnapshot | null>(null);

  useEffect(() => {
    timeRef.current = time;
  });

  const active = enabled && jobId !== null;
  const covered = win !== null && win.jobId === jobId && time >= win.start && time <= win.end;
  const nearEdge =
    win !== null &&
    win.jobId === jobId &&
    ((win.start > 0 && time < win.start + EDGE_MARGIN_S) || time > win.end - EDGE_MARGIN_S);
  const needsFetch = active && (!covered || nearEdge);
  // Changing 10 s block (for example, after dragging the video) also triggers a fetch attempt.
  const timeBlock = Math.floor(time / WINDOW_HALF_S);
  const winFrames = win?.frames;
  // Computed once per window (it sorts the gaps), not on every render.
  const intervalS = useMemo(() => frameIntervalS(winFrames ?? []), [winFrames]);

  useEffect(() => {
    if (!needsFetch || jobId === null) return;

    const center = timeRef.current;
    const start = Math.max(0, center - WINDOW_HALF_S);
    const end = center + WINDOW_HALF_S;
    let cancelled = false;

    fetchJobPositions(jobId, { startS: start, endS: end, stride: 1 })
      .then((res) => {
        if (cancelled) return;
        setFailure(null);
        setWin({ jobId, start, end, frames: groupFrames(res.points) });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setFailure((prev) => ({
          jobId,
          message: err instanceof Error ? err.message : "Erro ao carregar posições por quadro.",
          attempts: (prev?.jobId === jobId ? prev.attempts : 0) + 1,
        }));
      });

    return () => {
      cancelled = true;
    };
    // `win` makes a window that does not yet cover the playhead refetch; `retryTick` and
    // `timeBlock` make a failed fetch try again.
  }, [needsFetch, jobId, win, retryTick, timeBlock]);

  // Schedule an automatic retry after a failure, with a growing wait, up to MAX_RETRIES.
  useEffect(() => {
    if (!failure || failure.jobId !== jobId || failure.attempts >= MAX_RETRIES) return;
    const timer = setTimeout(() => setRetryTick((n) => n + 1), RETRY_BASE_MS * failure.attempts);
    return () => clearTimeout(timer);
  }, [failure, jobId]);

  const readySnapshot = covered && win ? snapshotAt(win.frames, time, intervalS) : null;
  // Derived-state pattern: store the new ready frame during render (only when it changed).
  if (covered && win && !isSameHeld(held, { jobId: win.jobId, snapshot: readySnapshot })) {
    setHeld({ jobId: win.jobId, snapshot: readySnapshot });
  }

  if (!active) return { status: "disabled" };
  if (covered && win) {
    return { status: "ready", snapshot: readySnapshot };
  }
  if (failure && failure.jobId === jobId) {
    return { status: "error", message: failure.message };
  }
  return { status: "loading", snapshot: heldSnapshotFor(held, jobId) };
}
