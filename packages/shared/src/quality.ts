/**
 * Camera-setup quality: from the floor homography of the 4 dragged court corners, estimate
 * what output quality to expect and what single change would help most. Pure functions, no
 * I/O, so the phone app, the web app and the server can all use it.
 */
import { COURT_LENGTH, COURT_WIDTH, CENTER_X, NET_Y } from './court';
import { cameraFromHomography, project3d, type Camera } from './camera';
import { projectFloorPolygon, projectW, type Mat3, type Point } from './geometry';

/** Where the camera stands: behind the middle of a baseline, behind a corner, or beside the net. */
export type Setup = 'behind' | 'corner' | 'beside';
export type Rating = 'good' | 'fair' | 'poor';
export type Lens = 'main' | 'ultra-wide' | 'unknown';
export type MetricKey =
  | 'courtInFrame'
  | 'cameraHeight'
  | 'centering'
  | 'farResolution'
  | 'shuttleSize'
  | 'headroom'
  | 'courtFill'
  | 'lens'
  | 'fps';
export type OutputKey = 'rallies' | 'players' | 'shuttle';

export interface SetupInput {
  H: Mat3;
  size: [number, number];
  setup: Setup;
  fps: number | null;
  lens: Lens;
  distortionCorrected: boolean | null;
  /** The user chose to leave the near end out of the picture (markers on the near service line). */
  nearCutOff?: boolean;
}
export interface Metric {
  key: MetricKey;
  label: string;
  value: number | null;
  unit: string;
  rating: Rating;
}
export interface OutputRating {
  key: OutputKey;
  label: string;
  rating: Rating;
  limitedBy: MetricKey[];
}
export interface Suggestion {
  key: MetricKey;
  text: string;
}
export interface SetupQuality {
  camera: { height: number; position: [number, number]; focalPx: number } | null;
  metrics: Metric[];
  outputs: OutputRating[];
  overall: Rating;
  suggestions: Suggestion[];
}

/** First estimates from the saved examples (docs/history/PLAN.md); tune on recorded footage. */
export const QUALITY_THRESHOLDS = {
  /** Play area: court grown by these margins (m). */
  playMarginBehindBaseline: 1.0,
  playMarginBesideSideline: 0.5,
  playEdgeSamples: 50,
  courtInFrame: { good: 0.98, fair: 0.9 },
  /** With the near end cut off on purpose: share of the play-area edge in the picture. Never better than fair. */
  courtInFrameCutOff: { fair: 0.55 },
  /** Camera height (m), higher is better. */
  cameraHeight: { good: 2.0, fair: 1.3 },
  /** Distance of the camera from its ideal line (m), lower is better. */
  centeringBehind: { good: 0.75, fair: 2.0 },
  centeringBeside: { good: 1.5, fair: 3.0 },
  /** Worst ground size of a pixel (cm), lower is better. */
  farResolution: { good: 10, fair: 20 },
  /** Shuttle (0.07 m long, at 1 m height) at the farthest corner, px, higher is better. */
  shuttleSize: { good: 5, fair: 3.5 },
  shuttleLengthM: 0.07,
  shuttleHeightM: 1.0,
  /** Highest shot (m) still in the picture above the net centre, higher is better. Shots
   * above the picture are still placed from the 3D camera, so the bar is modest. */
  headroom: { good: 4, fair: 2.5 },
  headroomMax: 10,
  headroomStep: 0.25,
  /** Share of the frame covered by the court, higher is better. */
  courtFill: { good: 0.2, fair: 0.08 },
  /** Frames per second, higher is better. */
  fps: { good: 50, fair: 30 },
} as const;

const T = QUALITY_THRESHOLDS;
const RANK: Record<Rating, number> = { good: 0, fair: 1, poor: 2 };
const worst = (rs: Rating[]): Rating => rs.reduce<Rating>((a, b) => (RANK[b] > RANK[a] ? b : a), 'good');

function high(v: number, t: { good: number; fair: number }): Rating {
  return v >= t.good ? 'good' : v >= t.fair ? 'fair' : 'poor';
}
function low(v: number, t: { good: number; fair: number }): Rating {
  return v <= t.good ? 'good' : v <= t.fair ? 'fair' : 'poor';
}

function inFrame(p: Point, size: readonly [number, number]): boolean {
  return p[0] >= 0 && p[0] <= size[0] && p[1] >= 0 && p[1] <= size[1];
}

const OUTER: Point[] = [
  [0, 0],
  [COURT_WIDTH, 0],
  [COURT_WIDTH, COURT_LENGTH],
  [0, COURT_LENGTH],
];

function courtInFrame(H: Mat3, size: readonly [number, number]): { value: number; cornersOk: boolean } {
  const x0 = -T.playMarginBesideSideline;
  const x1 = COURT_WIDTH + T.playMarginBesideSideline;
  const y0 = -T.playMarginBehindBaseline;
  const y1 = COURT_LENGTH + T.playMarginBehindBaseline;
  const corners: Point[] = [
    [x0, y0],
    [x1, y0],
    [x1, y1],
    [x0, y1],
  ];
  const pts: Point[] = [];
  const n = T.playEdgeSamples;
  for (let e = 0; e < 4; e++) {
    const a = corners[e] as Point;
    const b = corners[(e + 1) % 4] as Point;
    for (let i = 0; i < n; i++) {
      const s = i / n;
      pts.push([a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s]);
    }
  }
  const { uv, w } = projectW(H, pts);
  let ok = 0;
  uv.forEach((p, i) => {
    if ((w[i] as number) > 0 && inFrame(p, size)) ok++;
  });
  const c = projectW(H, OUTER);
  const cornersOk = c.uv.every((p, i) => (c.w[i] as number) > 0 && inFrame(p, size));
  return { value: ok / pts.length, cornersOk };
}

/** Worst ground size of one pixel (cm) over the corners and line midpoints; null if a point
 * is behind the camera. */
function farResolution(H: Mat3): number | null {
  const mids: Point[] = [
    [COURT_WIDTH / 2, 0],
    [COURT_WIDTH, COURT_LENGTH / 2],
    [COURT_WIDTH / 2, COURT_LENGTH],
    [0, COURT_LENGTH / 2],
  ];
  const h = (i: number, j: number): number => (H[i] as number[])[j] as number;
  let worstCm = 0;
  for (const [x, y] of [...OUTER, ...mids]) {
    const w = h(2, 0) * x + h(2, 1) * y + h(2, 2);
    if (!(w > 0)) return null;
    const n1 = h(0, 0) * x + h(0, 1) * y + h(0, 2);
    const n2 = h(1, 0) * x + h(1, 1) * y + h(1, 2);
    const a = (h(0, 0) * w - n1 * h(2, 0)) / (w * w);
    const b = (h(0, 1) * w - n1 * h(2, 1)) / (w * w);
    const c = (h(1, 0) * w - n2 * h(2, 0)) / (w * w);
    const d = (h(1, 1) * w - n2 * h(2, 1)) / (w * w);
    const S = a * a + b * b + c * c + d * d;
    const det = a * d - b * c;
    const s2 = (S - Math.sqrt(Math.max(S * S - 4 * det * det, 0))) / 2;
    const smin = Math.sqrt(Math.max(s2, 0));
    if (!(smin > 0)) return null;
    worstCm = Math.max(worstCm, 100 / smin);
  }
  return worstCm;
}

/** Sutherland-Hodgman clip of a polygon to the rectangle [0,W]x[0,H]. */
function clipToFrame(poly: Point[], size: readonly [number, number]): Point[] {
  const edges: { inside: (p: Point) => boolean; cut: (a: Point, b: Point) => Point }[] = [
    { inside: (p) => p[0] >= 0, cut: (a, b) => [0, a[1] + ((b[1] - a[1]) * (0 - a[0])) / (b[0] - a[0])] },
    { inside: (p) => p[0] <= size[0], cut: (a, b) => [size[0], a[1] + ((b[1] - a[1]) * (size[0] - a[0])) / (b[0] - a[0])] },
    { inside: (p) => p[1] >= 0, cut: (a, b) => [a[0] + ((b[0] - a[0]) * (0 - a[1])) / (b[1] - a[1]), 0] },
    { inside: (p) => p[1] <= size[1], cut: (a, b) => [a[0] + ((b[0] - a[0]) * (size[1] - a[1])) / (b[1] - a[1]), size[1]] },
  ];
  let out = poly;
  for (const e of edges) {
    const inp = out;
    out = [];
    for (let i = 0; i < inp.length; i++) {
      const a = inp[i] as Point;
      const b = inp[(i + 1) % inp.length] as Point;
      if (e.inside(a)) {
        out.push(a);
        if (!e.inside(b)) out.push(e.cut(a, b));
      } else if (e.inside(b)) {
        out.push(e.cut(a, b));
      }
    }
    if (out.length === 0) break;
  }
  return out;
}

function courtFill(H: Mat3, size: readonly [number, number]): number {
  const poly = clipToFrame(projectFloorPolygon(H, OUTER), size);
  if (poly.length < 3) return 0;
  let area = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i] as Point;
    const b = poly[(i + 1) % poly.length] as Point;
    area += a[0] * b[1] - b[0] * a[1];
  }
  return Math.abs(area) / 2 / (size[0] * size[1]);
}

function shuttleSize(cam: Camera): number {
  const c = cam.center;
  let far = 0;
  for (const [x, y] of OUTER)
    far = Math.max(far, Math.hypot(x - c[0], y - c[1], T.shuttleHeightM - c[2]));
  return (cam.f * T.shuttleLengthM) / far;
}

function headroom(cam: Camera): number {
  let best = 0;
  for (let z = 0; z <= T.headroomMax + 1e-9; z += T.headroomStep) {
    const p = project3d(cam, [[CENTER_X, NET_Y, z]])[0];
    if (p && p[1] >= 0 && p[1] <= cam.size[1]) best = z;
  }
  return best;
}

const LABELS: Record<MetricKey, string> = {
  courtInFrame: 'Court in the picture',
  cameraHeight: 'Camera height',
  centering: 'Camera position',
  farResolution: 'Far-court detail',
  shuttleSize: 'Shuttle size at the far end',
  headroom: 'Room for high shots',
  courtFill: 'Court fills the picture',
  lens: 'Lens',
  fps: 'Frame rate',
};

const OUTPUTS: { key: OutputKey; label: string; from: MetricKey[] }[] = [
  { key: 'rallies', label: 'Rallies, hits & score', from: ['courtInFrame', 'shuttleSize', 'headroom', 'fps'] },
  { key: 'players', label: 'Player positions & distance', from: ['courtInFrame', 'farResolution', 'cameraHeight', 'lens'] },
  { key: 'shuttle', label: 'Shuttle speed & height', from: ['shuttleSize', 'fps', 'lens', 'cameraHeight'] },
];

/** Suggestion order among metrics of the same rating. */
const PRIORITY: MetricKey[] = [
  'courtInFrame',
  'cameraHeight',
  'centering',
  'shuttleSize',
  'courtFill',
  'headroom',
  'farResolution',
  'lens',
  'fps',
];

const round1 = (v: number): string => v.toFixed(1);
const roundHalf = (v: number): string => (Math.round(v * 2) / 2).toFixed(1);

export function assessSetup(input: SetupInput): SetupQuality {
  const { H, size, setup } = input;
  let cam: Camera | null = null;
  try {
    cam = cameraFromHomography(H, size);
    if (!cam.center.every(Number.isFinite)) cam = null;
  } catch {
    cam = null;
  }

  const metrics: Metric[] = [];
  const add = (key: MetricKey, value: number | null, unit: string, rating: Rating): void => {
    metrics.push({ key, label: LABELS[key], value, unit, rating });
  };

  const cif = courtInFrame(H, size);
  const cifRating: Rating = input.nearCutOff
    ? cif.value >= T.courtInFrameCutOff.fair
      ? 'fair'
      : 'poor'
    : cif.cornersOk
      ? high(cif.value, T.courtInFrame)
      : 'poor';
  add('courtInFrame', cif.value, '%', cifRating);

  add('cameraHeight', cam ? cam.center[2] : null, 'm', cam ? high(cam.center[2], T.cameraHeight) : 'fair');

  // Corner setups are off-centre by design (most players record from a corner), so
  // centering is not rated there; the other metrics still show what the corner view costs.
  let centerDist: number | null = null;
  if (cam && setup !== 'corner')
    centerDist = setup === 'behind' ? Math.abs(cam.center[0] - CENTER_X) : Math.abs(cam.center[1] - NET_Y);
  add(
    'centering',
    centerDist,
    'm',
    setup === 'corner'
      ? 'good'
      : centerDist === null
        ? 'fair'
        : low(centerDist, setup === 'behind' ? T.centeringBehind : T.centeringBeside),
  );

  const res = farResolution(H);
  add('farResolution', res, 'cm/px', res === null ? 'poor' : low(res, T.farResolution));

  const shuttle = cam ? shuttleSize(cam) : null;
  add('shuttleSize', shuttle, 'px', shuttle === null ? 'fair' : high(shuttle, T.shuttleSize));

  const head = cam ? headroom(cam) : null;
  add('headroom', head, 'm', head === null ? 'fair' : high(head, T.headroom));

  const fill = courtFill(H, size);
  add('courtFill', fill, '%', high(fill, T.courtFill));

  add(
    'lens',
    null,
    '',
    input.lens === 'main' || (input.lens === 'ultra-wide' && input.distortionCorrected === true) ? 'good' : 'fair',
  );

  add('fps', input.fps, 'fps', input.fps === null ? 'fair' : high(input.fps, T.fps));

  const rating = (k: MetricKey): Rating => (metrics.find((m) => m.key === k) as Metric).rating;

  const outputs: OutputRating[] = OUTPUTS.map((o) => {
    const limitedBy = o.from.filter((k) => rating(k) !== 'good');
    return { key: o.key, label: o.label, rating: worst(limitedBy.map(rating)), limitedBy };
  });
  const overall = worst(outputs.map((o) => o.rating));

  // Suggestions: poor before fair, then by priority. courtFill and shuttleSize ask to zoom
  // in, which conflicts with a court that does not fit, so both are skipped then.
  const cifOk = rating('courtInFrame') === 'good';
  const text = (k: MetricKey): string | null => {
    switch (k) {
      case 'courtInFrame':
        if (input.nearCutOff)
          return 'The near end is cut off: the near player is lost when they go deep. Move back or zoom out if you can';
        return setup === 'beside'
          ? 'Part of the court is out of the picture: move away from the court or zoom out'
          : 'Part of the court is out of the picture: move back or zoom out';
      case 'cameraHeight':
        return cam ? `Raise the camera: now about ${round1(cam.center[2])} m, 2 m or more is best` : null;
      case 'centering':
        if (!cam || centerDist === null) return null;
        return setup === 'behind'
          ? `Move about ${roundHalf(centerDist)} m to the ${cam.center[0] < CENTER_X ? 'right' : 'left'}, behind the middle of the court`
          : `Move about ${roundHalf(centerDist)} m along the court, level with the net`;
      case 'shuttleSize':
        return 'The far end is small in the picture: zoom in or move closer';
      case 'courtFill':
        return 'Zoom in until the court and a little space around it fill the picture';
      case 'headroom':
        return 'High shots will leave the picture: tilt the camera up a little or move back';
      case 'farResolution':
        return 'Far-court depth is coarse: a higher camera helps most';
      case 'lens':
        return 'The ultra-wide lens bends lines near the edges: use 1x if the court fits';
      case 'fps':
        return 'Record at 60 fps so fast shots are not lost';
    }
  };
  const suggestions: Suggestion[] = [];
  const candidates = metrics
    .filter((m) => m.rating !== 'good' && !((m.key === 'courtFill' || m.key === 'shuttleSize') && !cifOk))
    .sort((a, b) => RANK[b.rating] - RANK[a.rating] || PRIORITY.indexOf(a.key) - PRIORITY.indexOf(b.key));
  for (const m of candidates) {
    const s = text(m.key);
    if (s !== null && suggestions.length < 3) suggestions.push({ key: m.key, text: s });
  }

  return {
    camera: cam ? { height: cam.center[2], position: [cam.center[0], cam.center[1]], focalPx: cam.f } : null,
    metrics,
    outputs,
    overall,
    suggestions,
  };
}
