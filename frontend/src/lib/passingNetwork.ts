import type { PassingNetworkEdge, PassingNetworkNode, PassingNetworkTeam } from "./types";

export const PITCH_LENGTH_M = 105;
export const PITCH_WIDTH_M = 68;

export interface NodePoint {
  track_id: number;
  x: number;
  y: number;
  radius: number;
  passesSent: number;
  passesReceived: number;
}

export interface EdgeSegment {
  from_track_id: number;
  to_track_id: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  count: number;
  strokeWidth: number;
}

/** Radius from 1.4 to 3.4 pitch-units, proportional to passes sent (plus received). */
export function nodeRadius(touches: number, maxTouches: number): number {
  if (maxTouches <= 0) return 1.4;
  return 1.4 + 2 * Math.min(1, touches / maxTouches);
}

/** Stroke from 0.4 to 2.8, proportional to how many passes went along the edge. */
export function edgeStrokeWidth(count: number, maxCount: number): number {
  if (maxCount <= 0) return 0.4;
  return 0.4 + 2.4 * Math.min(1, count / maxCount);
}

export function teamHasPasses(team: PassingNetworkTeam | undefined): boolean {
  return !!team && team.total_passes > 0 && team.nodes.length > 0;
}

export function buildNodes(nodes: PassingNetworkNode[]): NodePoint[] {
  const maxTouches = Math.max(0, ...nodes.map((n) => n.passes_sent + n.passes_received));
  return nodes.map((n) => ({
    track_id: n.track_id,
    x: Math.min(PITCH_LENGTH_M, Math.max(0, n.avg_x_m)),
    y: Math.min(PITCH_WIDTH_M, Math.max(0, n.avg_y_m)),
    radius: nodeRadius(n.passes_sent + n.passes_received, maxTouches),
    passesSent: n.passes_sent,
    passesReceived: n.passes_received,
  }));
}

/**
 * Edges between players that both appear as nodes. An edge whose endpoint has no
 * node is dropped rather than drawn to an invented position.
 */
export function buildEdges(nodes: NodePoint[], edges: PassingNetworkEdge[]): EdgeSegment[] {
  const byId = new Map(nodes.map((n) => [n.track_id, n]));
  // Only edges that will be drawn count towards the scale, so a dropped edge cannot shrink the others.
  const drawable = edges.filter(
    (e) => byId.has(e.from_track_id) && byId.has(e.to_track_id),
  );
  const maxCount = Math.max(0, ...drawable.map((e) => e.count));
  const segments: EdgeSegment[] = [];
  for (const edge of drawable) {
    const from = byId.get(edge.from_track_id)!;
    const to = byId.get(edge.to_track_id)!;
    segments.push({
      from_track_id: edge.from_track_id,
      to_track_id: edge.to_track_id,
      x1: from.x,
      y1: from.y,
      x2: to.x,
      y2: to.y,
      count: edge.count,
      strokeWidth: edgeStrokeWidth(edge.count, maxCount),
    });
  }
  return segments;
}
