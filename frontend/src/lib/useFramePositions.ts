"use client";

import { useEffect, useRef, useState, type RefObject } from "react";
import { fetchJobPositions } from "./api";
import { groupFrames, snapshotAt, type FrameSnapshot, type PositionFrame } from "./framePositions";

// Positions are fetched in a window around the playhead, one frame at a time (stride 1),
// so the minimap can match the video frame exactly.
const WINDOW_HALF_S = 10;
// Fetch a new window when the playhead gets this close to the window edge.
const EDGE_MARGIN_S = 2;

interface PositionWindow {
  jobId: string;
  start: number;
  end: number;
  frames: PositionFrame[];
}

export type FramePositionsState =
  | { status: "disabled" }
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; snapshot: FrameSnapshot | null };

/** Current playback time of a <video>, read every animation frame (play, pause and drag). */
export function useVideoTime(videoRef: RefObject<HTMLVideoElement | null>): number {
  const [time, setTime] = useState(0);

  useEffect(() => {
    let frameId = 0;
    let last = Number.NaN;
    const tick = () => {
      const current = videoRef.current?.currentTime ?? 0;
      if (current !== last) {
        last = current;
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
  const [failure, setFailure] = useState<{ jobId: string; message: string } | null>(null);
  const timeRef = useRef(time);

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
        setFailure({
          jobId,
          message: err instanceof Error ? err.message : "Erro ao carregar posições por quadro.",
        });
      });

    return () => {
      cancelled = true;
    };
    // `win` is included so that a window that does not yet cover the playhead is refetched.
  }, [needsFetch, jobId, win]);

  if (!active) return { status: "disabled" };
  if (covered && win) {
    return { status: "ready", snapshot: snapshotAt(win.frames, time) };
  }
  if (failure && failure.jobId === jobId) {
    return { status: "error", message: failure.message };
  }
  return { status: "loading" };
}
