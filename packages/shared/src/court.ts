/**
 * Badminton court model in meters. Port of cv/court_model.py: keep the two in step
 * (test/fixtures/python.json is generated from the Python side and checked here).
 *
 * Coordinates:
 *   x across the court, 0 to 6.10 (x = 0 is the left sideline seen from the camera)
 *   y along the court, 0 to 13.40 (y = 0 is the baseline nearer the camera)
 *   the net is at y = 6.70
 * All values are meters.
 *
 * Dimensions follow the BWF Laws of Badminton, measured to the outer edges of the
 * boundary lines. For calibration each line is a zero-width line at its nominal position.
 */

// Overall court (doubles)
export const COURT_LENGTH = 13.4;
export const COURT_WIDTH = 6.1;
export const NET_Y = COURT_LENGTH / 2; // 6.70

// Offsets
export const SINGLES_SIDELINE_INSET = 0.46; // singles court is 5.18 m wide
export const SHORT_SERVICE_FROM_NET = 1.98;
export const DOUBLES_LONG_SERVICE_FROM_BASELINE = 0.76;

export const LINE_WIDTH = 0.04;
export const NET_HEIGHT_CENTER = 1.524;
export const NET_HEIGHT_POSTS = 1.55;
export const NET_TAPE_WIDTH = 0.075; // white tape folded over the top cord

export const CENTER_X = COURT_WIDTH / 2; // 3.05

/** Height of the net top at x: 1.55 m at the posts (on the doubles sidelines),
 * sagging linearly to 1.524 m in the middle. */
export function netHeight(x: number): number {
  const sag = 1 - Math.abs(x - COURT_WIDTH / 2) / (COURT_WIDTH / 2);
  const clipped = Math.min(Math.max(sag, 0), 1);
  return NET_HEIGHT_POSTS + (NET_HEIGHT_CENTER - NET_HEIGHT_POSTS) * clipped;
}

export type Side = 'near' | 'far';

/** Lines running across the court (constant y), near to far. */
export const CROSS_LINES = {
  near_baseline: 0.0,
  near_long_service: DOUBLES_LONG_SERVICE_FROM_BASELINE,
  near_short_service: NET_Y - SHORT_SERVICE_FROM_NET,
  far_short_service: NET_Y + SHORT_SERVICE_FROM_NET,
  far_long_service: COURT_LENGTH - DOUBLES_LONG_SERVICE_FROM_BASELINE,
  far_baseline: COURT_LENGTH,
} as const;
export type CrossLine = keyof typeof CROSS_LINES;

/** Lines running along the court (constant x), left to right. */
export const SIDE_LINES = {
  left_doubles: 0.0,
  left_singles: SINGLES_SIDELINE_INSET,
  right_singles: COURT_WIDTH - SINGLES_SIDELINE_INSET,
  right_doubles: COURT_WIDTH,
} as const;
export type SideLine = keyof typeof SIDE_LINES;

export type KeypointName = `${CrossLine}__${SideLine | 'center'}`;

export interface Keypoint {
  name: KeypointName;
  x: number;
  y: number;
}

function buildKeypoints(): Record<KeypointName, Keypoint> {
  const points = {} as Record<KeypointName, Keypoint>;
  // Every cross line meets all four side lines.
  for (const cname of Object.keys(CROSS_LINES) as CrossLine[]) {
    for (const sname of Object.keys(SIDE_LINES) as SideLine[]) {
      const name: KeypointName = `${cname}__${sname}`;
      points[name] = { name, x: SIDE_LINES[sname], y: CROSS_LINES[cname] };
    }
  }
  // The center line meets the short service, long service and baseline on each half.
  for (const cname of Object.keys(CROSS_LINES) as CrossLine[]) {
    const name: KeypointName = `${cname}__center`;
    points[name] = { name, x: CENTER_X, y: CROSS_LINES[cname] };
  }
  return points;
}

export const KEYPOINTS: Readonly<Record<KeypointName, Keypoint>> = buildKeypoints();

export function isKeypointName(s: string): s is KeypointName {
  return Object.prototype.hasOwnProperty.call(KEYPOINTS, s);
}

/** The four outer corners, the default points to click when calibrating. */
export const OUTER_CORNERS: readonly KeypointName[] = [
  'near_baseline__left_doubles',
  'near_baseline__right_doubles',
  'far_baseline__right_doubles',
  'far_baseline__left_doubles',
];

/** A painted line segment, for drawing the court model back on a frame. */
export interface Segment {
  name: string;
  start: [number, number];
  end: [number, number];
}

function buildSegments(): Segment[] {
  const segs: Segment[] = [];
  for (const cname of Object.keys(CROSS_LINES) as CrossLine[]) {
    const y = CROSS_LINES[cname];
    segs.push({ name: cname, start: [0, y], end: [COURT_WIDTH, y] });
  }
  for (const sname of Object.keys(SIDE_LINES) as SideLine[]) {
    const x = SIDE_LINES[sname];
    segs.push({ name: sname, start: [x, 0], end: [x, COURT_LENGTH] });
  }
  segs.push({
    name: 'near_center',
    start: [CENTER_X, 0],
    end: [CENTER_X, CROSS_LINES.near_short_service],
  });
  segs.push({
    name: 'far_center',
    start: [CENTER_X, CROSS_LINES.far_short_service],
    end: [CENTER_X, COURT_LENGTH],
  });
  return segs;
}

export const SEGMENTS: readonly Segment[] = buildSegments();

/** The net is not a painted floor line, but drawing it helps the visual check. */
export const NET_SEGMENT: Segment = { name: 'net', start: [0, NET_Y], end: [COURT_WIDTH, NET_Y] };

/** Which half of the court a point at court y belongs to. */
export function sideOfNet(y: number): Side {
  return y < NET_Y ? 'near' : 'far';
}

/** True if (x, y) lies inside the doubles court grown by `margin` meters on every side. */
export function inCourt(x: number, y: number, margin = 0): boolean {
  return -margin <= x && x <= COURT_WIDTH + margin && -margin <= y && y <= COURT_LENGTH + margin;
}
