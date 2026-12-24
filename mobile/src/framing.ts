import {
  KEYPOINTS,
  NET_SEGMENT,
  OUTER_CORNERS,
  type KeypointName,
  SEGMENTS,
  fitHomography,
  project,
  type Mat3,
  type Lens,
  type Point,
  type Setup,
} from '@shuttle-stats/shared';

/**
 * Where the 4 outer court corners should appear in the frame, normalised (0..1) in a 16:9
 * landscape video frame. Order of OUTER_CORNERS: near_baseline__left_doubles,
 * near_baseline__right_doubles, far_baseline__right_doubles, far_baseline__left_doubles.
 * Each ghost is what a realistic camera sees (cameraLookingAt in @shuttle-stats/shared), so
 * matching it is achievable and assessSetup rates it without "court out of the picture".
 * Behind: tier 1 view, camera 2.5 m high, 4 m behind the middle of the near baseline,
 * looking at (3.05, 5.5, 0), f 1030 px at 1080p (~0.7x on a Pixel 6). Rates "fair".
 */
export const GHOST_CORNERS_BEHIND: readonly Point[] = [
  [0.137, 0.796],
  [0.863, 0.796],
  [0.594, 0.39],
  [0.406, 0.39],
];

/**
 * Camera beside the court on the right_doubles side (x > 6.10), level with the net: near
 * baseline on the left of the picture, the net vertical in the middle (see docs/history/REVIEW.md
 * decision 6). Camera 2.5 m high, 8 m from the near sideline, looking at (3.05, 6.7, 0),
 * f 990 px (0.67x on a Pixel 6): the whole court only fits from about that far away.
 */
export const GHOST_CORNERS_BESIDE: readonly Point[] = [
  [0.258, 0.457],
  [0.086, 0.574],
  [0.914, 0.574],
  [0.742, 0.457],
];

/**
 * Close behind the near-left corner, where most players put the phone (a tripod at the
 * corner, between courts): camera 1.5 m high, 1.5 m behind the near baseline and 1.5 m
 * outside the left sideline, looking at (3, 3, 0), f 990 px (0.67x on a Pixel 6). From this
 * close the court never fits at 1x (the near corner leaves the picture); the app picks the
 * widest zoom for this setup by itself. Rates "fair": the strip behind the near baseline is
 * partly below the picture and the far court is small.
 */
export const GHOST_CORNERS_CORNER: readonly Point[] = [
  [0.5, 0.87],
  [0.837, 0.498],
  [0.332, 0.373],
  [0.08, 0.405],
];

const GHOSTS: Record<Setup, readonly Point[]> = {
  behind: GHOST_CORNERS_BEHIND,
  corner: GHOST_CORNERS_CORNER,
  beside: GHOST_CORNERS_BESIDE,
};

/**
 * Near end cut off, corner setup: camera 1.5 m high, 1.5 m behind the near baseline, 1.5 m
 * outside the left sideline, looking at (2, 3.5, 0), f 1478 px (1x on a Pixel 6). These are the
 * 4 OUTER corners; the near ones lie outside the picture. The line-up markers sit on
 * the near service line ends and far corners: about (0.207,0.508) (0.715,0.385) (0.391,0.292)
 * (0.068,0.326).
 */
export const GHOST_CORNERS_CORNER_CUTOFF: readonly Point[] = [
  [0.619, 1.049],
  [1.214, 0.529],
  [0.391, 0.292],
  [0.068, 0.326],
];

/**
 * Near end cut off, behind setup: camera 1.5 m high, 1.5 m behind the middle of the near
 * baseline, looking at (3.05, 8, 0), f 1478 px (1x on a Pixel 6). Aimed at mid-court rather
 * than near it, so shots up to about 3 m above the net stay in the picture. The 4 OUTER corners; the near
 * ones lie outside the picture.
 */
export const GHOST_CORNERS_BEHIND_CUTOFF: readonly Point[] = [
  [-0.869, 1.495],
  [1.869, 1.495],
  [0.657, 0.423],
  [0.343, 0.423],
];

const GHOSTS_CUTOFF: Partial<Record<Setup, readonly Point[]>> = {
  behind: GHOST_CORNERS_BEHIND_CUTOFF,
  corner: GHOST_CORNERS_CORNER_CUTOFF,
};

/** Points the 4 line-up markers go on (near-left, near-right, far-right, far-left shape). */
export const MARKER_POINTS: Record<'corners' | 'cutoff', readonly KeypointName[]> = {
  corners: OUTER_CORNERS,
  cutoff: [
    'near_short_service__left_doubles',
    'near_short_service__right_doubles',
    'far_baseline__right_doubles',
    'far_baseline__left_doubles',
  ],
};
export type MarkerSet = keyof typeof MARKER_POINTS;
export const markerSet = (nearCutOff: boolean): MarkerSet => (nearCutOff ? 'cutoff' : 'corners');

/** Setups where "near end cut off" is offered. */
export const CUTOFF_SETUPS: readonly Setup[] = ['corner', 'behind'];

export function ghostCorners(setup: Setup, nearCutOff = false): readonly Point[] {
  return (nearCutOff && GHOSTS_CUTOFF[setup]) || GHOSTS[setup];
}

/** Setups in the order the app offers them, most common first, with their button names. */
export const SETUPS: readonly { key: Setup; label: string }[] = [
  { key: 'corner', label: 'Corner' },
  { key: 'behind', label: 'Behind' },
  { key: 'beside', label: 'Beside' },
];

/** Marker names for the 4 corners (OUTER_CORNERS order), per setup. */
export const CORNER_LABELS: Record<Setup, readonly string[]> = {
  behind: ['Near left', 'Near right', 'Far right', 'Far left'],
  corner: ['Near left', 'Near right', 'Far right', 'Far left'],
  beside: ['Left end, far side', 'Left end, near side', 'Right end, near side', 'Right end, far side'],
};

const courtOuter = (): Point[] => OUTER_CORNERS.map((n) => [KEYPOINTS[n].x, KEYPOINTS[n].y] as Point);
const courtXY = (names: readonly KeypointName[]): Point[] =>
  names.map((n) => [KEYPOINTS[n].x, KEYPOINTS[n].y] as Point);

export function ghostHomography(setup: Setup, nearCutOff: boolean, width: number, height: number): Mat3 {
  const img = ghostCorners(setup, nearCutOff).map(([u, v]) => [u * width, v * height] as Point);
  return fitHomography(courtOuter(), img);
}

/** The line-up markers' ghost positions (preview pixels) for the marker set in use. */
export function ghostMarkers(setup: Setup, nearCutOff: boolean, width: number, height: number): Point[] {
  const cut = nearCutOff && CUTOFF_SETUPS.includes(setup);
  const H = ghostHomography(setup, cut, width, height);
  return project(H, courtXY(MARKER_POINTS[markerSet(cut)])) as Point[];
}

/** Homography from the marker set's court points to the given image points. */
export function markersHomography(set: MarkerSet, imagePoints: readonly Point[]): Mat3 {
  return fitHomography(courtXY(MARKER_POINTS[set]), imagePoints);
}

/** Homography from the 4 outer court corners to the given image points (OUTER_CORNERS order). */
export function cornersHomography(imagePoints: readonly Point[]): Mat3 {
  return markersHomography('corners', imagePoints);
}

/** Marker names for the line-up screen. */
export function markerLabels(setup: Setup, nearCutOff: boolean): readonly string[] {
  return nearCutOff && CUTOFF_SETUPS.includes(setup)
    ? ['Service line left', 'Service line right', 'Far right', 'Far left']
    : CORNER_LABELS[setup];
}

export interface GhostLine {
  name: string;
  from: Point;
  to: Point;
}

/** Every painted line plus the net, projected through the court-to-image homography H. */
export function courtLinesFromHomography(H: Mat3): GhostLine[] {
  return [...SEGMENTS, NET_SEGMENT].map((s) => {
    const [from, to] = project(H, [s.start, s.end]) as [Point, Point];
    return { name: s.name, from, to };
  });
}

/** The ghost court's lines in a width x height frame. */
export function ghostLines(setup: Setup, nearCutOff: boolean, width: number, height: number): GhostLine[] {
  return courtLinesFromHomography(ghostHomography(setup, nearCutOff, width, height));
}

// --- Lens and zoom ----------------------------------------------------------------------

export interface PhysicalLensInput {
  isVirtualDevice: boolean;
  deviceType: string;
  zoom: number;
  switchFactors: readonly number[];
  minZoom: number;
}

/** Which physical lens is in use at this zoom. */
export function physicalLens(i: PhysicalLensInput): Lens {
  if (!i.isVirtualDevice) {
    if (i.deviceType === 'wide-angle') return 'main';
    if (i.deviceType === 'ultra-wide-angle') return 'ultra-wide';
    return 'unknown';
  }
  if (i.switchFactors.length > 0) return i.zoom < (i.switchFactors[0] as number) ? 'ultra-wide' : 'main';
  // Assumption: Android does not report switch points; on a virtual camera whose minimum zoom
  // is below 1 (e.g. Pixel 6, 0.67x), zoom below 1 is the ultra-wide sensor.
  if (i.minZoom < 1) return i.zoom < 1 ? 'ultra-wide' : 'main';
  return 'unknown';
}

/**
 * Quick-pick zoom values: the minimum, 1x, and lens switch points up to 2x. The minimum is
 * kept exact (Pixel 6: 0.6704): rounded to 0.67 it is below the camera's range and rejected.
 */
export function zoomStops(i: { minZoom: number; maxZoom: number; switchFactors: readonly number[] }): number[] {
  const cap = Math.min(i.maxZoom, 2);
  const all = [i.minZoom, 1, ...i.switchFactors.filter((f) => f <= 2)].filter(
    (z) => z >= i.minZoom && z <= cap,
  );
  return [...new Set(all)].sort((a, b) => a - b);
}

/** z rounded to 0.01, then kept inside [minZoom, maxZoom] (the camera rejects values outside). */
export function clampZoom(z: number, minZoom: number, maxZoom: number): number {
  return Math.min(maxZoom, Math.max(minZoom, Math.round(z * 100) / 100));
}

// --- Tilt -------------------------------------------------------------------------------

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

const RAD_TO_DEG = 180 / Math.PI;

/** Sign of the roll hint direction. To be confirmed on a device; flips the hint only. */
export const ROLL_SIGN = 1;
export const MAX_ROLL_DEG = 2;
export const PITCH_MIN_DEG = 3;
export const PITCH_MAX_DEG = 35;

/**
 * `up` is the accelerometer vector including gravity, flipped so that at rest it points away
 * from the floor, in device axes (x right, y up, z out of the screen, as in portrait).
 * Positive when the screen faces up, i.e. the back camera aims down. Orientation-independent.
 */
export function pitchDownDeg(u: Vec3): number {
  return Math.atan2(u.z, Math.hypot(u.x, u.y)) * RAD_TO_DEG;
}

/** 0 when the phone is level in landscape (either landscape orientation). */
export function rollDeg(u: Vec3): number {
  const s = u.x < 0 ? -1 : 1;
  return ROLL_SIGN * Math.atan2(u.y * s, Math.abs(u.x)) * RAD_TO_DEG;
}

// --- Hints ------------------------------------------------------------------------------

export interface FramingState {
  steady: boolean;
  gyroAvailable: boolean;
  rollDeg: number;
  pitchDownDeg: number;
  motionAvailable: boolean;
  /** True once the user has lined the court up (markers placed). */
  courtConfirmed: boolean;
}

export interface Hint {
  key: 'steady' | 'level' | 'angle' | 'court' | 'ready';
  text: string;
  ok: boolean;
}

export interface Check {
  key: 'steady' | 'level' | 'angle' | 'court';
  label: string;
  ok: boolean;
}

const steadyOk = (s: FramingState) => !s.gyroAvailable || s.steady;
const levelOk = (s: FramingState) => !s.motionAvailable || Math.abs(s.rollDeg) <= MAX_ROLL_DEG;
const angleOk = (s: FramingState) =>
  !s.motionAvailable || (s.pitchDownDeg >= PITCH_MIN_DEG && s.pitchDownDeg <= PITCH_MAX_DEG);

/** The checks that apply (a check whose sensor is unavailable is skipped). */
export function checks(s: FramingState): Check[] {
  const list: Check[] = [];
  if (s.gyroAvailable) list.push({ key: 'steady', label: 'Steady', ok: s.steady });
  if (s.motionAvailable) {
    list.push({ key: 'level', label: 'Level', ok: levelOk(s) });
    list.push({ key: 'angle', label: 'Camera angle', ok: angleOk(s) });
  }
  list.push({ key: 'court', label: 'Court lined up', ok: s.courtConfirmed });
  return list;
}

/** One hint at a time: the first failing check, in order. */
export function nextHint(s: FramingState): Hint {
  if (!steadyOk(s))
    return { key: 'steady', text: 'Hold the phone still, or put it on a stand', ok: false };
  if (!levelOk(s))
    return {
      key: 'level',
      text:
        s.rollDeg > 0
          ? 'Level the phone: turn it slightly counterclockwise'
          : 'Level the phone: turn it slightly clockwise',
      ok: false,
    };
  if (!angleOk(s))
    return {
      key: 'angle',
      text: s.pitchDownDeg < PITCH_MIN_DEG ? 'Aim the camera a little lower' : 'Aim the camera a little higher',
      ok: false,
    };
  if (!s.courtConfirmed)
    return { key: 'court', text: 'Tap Line up court, then drag the markers onto the court corners', ok: false };
  return { key: 'ready', text: 'Ready to record', ok: true };
}
