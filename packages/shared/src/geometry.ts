/**
 * Homography helpers between court meters and image pixels. Port of the parts of
 * cv/geometry.py the apps need.
 *
 * H maps court (x, y) in meters to image (u, v) in pixels for one frame size.
 * Court coordinates: see court.ts.
 */

import { inv3, jacobiEigen, matMul } from './linalg';

export type Point = readonly [number, number];
/** 3x3, row-major nested arrays (same layout as numpy's H.tolist()). */
export type Mat3 = number[][];

function collinear(a: Point, b: Point, c: Point, tol: number): boolean {
  const cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  return Math.abs(cross) <= tol;
}

/** True if some 4 of the points have no 3 on a line (needed for a homography). */
export function hasGeneralPositionQuad(courtPts: readonly Point[], tol = 1e-6): boolean {
  const n = courtPts.length;
  const p = (i: number): Point => courtPts[i] as Point;
  for (let a = 0; a < n; a++)
    for (let b = a + 1; b < n; b++)
      for (let c = b + 1; c < n; c++)
        for (let d = c + 1; d < n; d++) {
          const q = [p(a), p(b), p(c), p(d)] as const;
          if (
            !collinear(q[0], q[1], q[2], tol) &&
            !collinear(q[0], q[1], q[3], tol) &&
            !collinear(q[0], q[2], q[3], tol) &&
            !collinear(q[1], q[2], q[3], tol)
          )
            return true;
        }
  return false;
}

/** Hartley normalisation: centroid to origin, mean distance sqrt(2). Returns T and points. */
function normalisePoints(pts: readonly Point[]): { T: Mat3; pts: [number, number][] } {
  const n = pts.length;
  let cx = 0;
  let cy = 0;
  for (const p of pts) {
    cx += p[0];
    cy += p[1];
  }
  cx /= n;
  cy /= n;
  let md = 0;
  for (const p of pts) md += Math.hypot(p[0] - cx, p[1] - cy);
  md /= n;
  const s = md > 0 ? Math.SQRT2 / md : 1;
  const T: Mat3 = [
    [s, 0, -s * cx],
    [0, s, -s * cy],
    [0, 0, 1],
  ];
  return { T, pts: pts.map((p) => [s * (p[0] - cx), s * (p[1] - cy)] as [number, number]) };
}

/** Least-squares homography from >= 4 correspondences (court m -> image px), H[2][2] = 1.
 * Normalised DLT. Python's cv2.findHomography also refines with Levenberg-Marquardt, so
 * for noisy inputs the two differ slightly; for exact correspondences they agree. */
export function fitHomography(courtPts: readonly Point[], imagePts: readonly Point[]): Mat3 {
  if (courtPts.length !== imagePts.length) throw new Error('court and image point counts differ');
  if (courtPts.length < 4) throw new Error('need at least 4 points');
  if (!hasGeneralPositionQuad(courtPts))
    throw new Error('need 4 points with no three on one court line');
  const nc = normalisePoints(courtPts);
  const ni = normalisePoints(imagePts);
  // AtA of the 2N x 9 DLT matrix, accumulated row by row.
  const AtA = Array.from({ length: 9 }, () => new Array<number>(9).fill(0));
  const addRow = (r: number[]): void => {
    for (let i = 0; i < 9; i++)
      for (let j = 0; j < 9; j++) (AtA[i] as number[])[j]! += r[i]! * r[j]!;
  };
  nc.pts.forEach((c, k) => {
    const [x, y] = c;
    const [u, v] = ni.pts[k] as [number, number];
    addRow([-x, -y, -1, 0, 0, 0, u * x, u * y, u]);
    addRow([0, 0, 0, -x, -y, -1, v * x, v * y, v]);
  });
  const { values, V } = jacobiEigen(AtA);
  let imin = 0;
  values.forEach((val, i) => {
    if (val < (values[imin] as number)) imin = i;
  });
  const h = V.map((row) => row[imin] as number);
  const Hn: Mat3 = [
    [h[0]!, h[1]!, h[2]!],
    [h[3]!, h[4]!, h[5]!],
    [h[6]!, h[7]!, h[8]!],
  ];
  // Denormalise: H = Ti^-1 Hn Tc
  const H = matMul(matMul(inv3(ni.T), Hn), nc.T);
  const h33 = (H[2] as number[])[2] as number;
  if (!Number.isFinite(h33) || Math.abs(h33) < 1e-12) throw new Error('homography fit failed');
  const out = H.map((r) => r.map((x) => x / h33));
  if (!out.every((r) => r.every(Number.isFinite))) throw new Error('homography fit failed');
  return out;
}

/** Project court points; w <= 0 means behind the camera. */
export function projectW(H: Mat3, pts: readonly Point[]): { uv: Point[]; w: number[] } {
  const r0 = H[0] as number[];
  const r1 = H[1] as number[];
  const r2 = H[2] as number[];
  const uv: Point[] = [];
  const w: number[] = [];
  for (const [x, y] of pts) {
    const ww = r2[0]! * x + r2[1]! * y + r2[2]!;
    uv.push([(r0[0]! * x + r0[1]! * y + r0[2]!) / ww, (r1[0]! * x + r1[1]! * y + r1[2]!) / ww]);
    w.push(ww);
  }
  return { uv, w };
}

export function project(H: Mat3, pts: readonly Point[]): Point[] {
  return projectW(H, pts).uv;
}

/** Image pixels -> court meters (points assumed on the floor plane). */
export function unproject(H: Mat3, uv: readonly Point[]): Point[] {
  return project(inv3(H), uv);
}

export function reprojectionErrors(
  H: Mat3,
  courtPts: readonly Point[],
  imagePts: readonly Point[],
): number[] {
  const p = project(H, courtPts);
  return p.map((q, i) => {
    const t = imagePts[i] as Point;
    return Math.hypot(q[0] - t[0], q[1] - t[1]);
  });
}

/** Re-express H for a resized frame. Sizes are [width, height]. */
export function scaleHomography(
  H: Mat3,
  fromSize: readonly [number, number],
  toSize: readonly [number, number],
): Mat3 {
  const sx = toSize[0] / fromSize[0];
  const sy = toSize[1] / fromSize[1];
  return [
    (H[0] as number[]).map((x) => sx * x),
    (H[1] as number[]).map((x) => sy * x),
    (H[2] as number[]).slice(),
  ];
}

/** Project a floor polygon (court m) into the image, keeping only the part in front of the
 * camera: the polygon is first cut (Sutherland-Hodgman) at w = nearFrac x (w at its own
 * centroid), so a corner behind the camera does not flip it. Empty if nothing is left. */
export function projectFloorPolygon(H: Mat3, poly: readonly Point[], nearFrac = 0.05): Point[] {
  const r2 = H[2] as number[];
  const wOf = (q: Point): number => r2[0]! * q[0] + r2[1]! * q[1] + r2[2]!;
  const n = poly.length;
  if (n === 0) return [];
  let mx = 0;
  let my = 0;
  for (const p of poly) {
    mx += p[0];
    my += p[1];
  }
  const centroid: Point = [mx / n, my / n];
  const sign = wOf(centroid) >= 0 ? 1 : -1;
  const wc = Math.max(Math.abs(wOf(centroid)), 1e-12);
  const lim = nearFrac * wc;
  const out: Point[] = [];
  for (let i = 0; i < n; i++) {
    const a = poly[i] as Point;
    const b = poly[(i + 1) % n] as Point;
    const wa = sign * wOf(a) - lim;
    const wb = sign * wOf(b) - lim;
    if (wa >= 0) out.push(a);
    if (wa >= 0 !== wb >= 0) {
      const s = wa / (wa - wb);
      out.push([a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s]);
    }
  }
  if (out.length < 3) return [];
  return project(H, out);
}

/** Pixels -> 0..1 of the frame. */
export function toNormalized(uv: Point, width: number, height: number): Point {
  return [uv[0] / width, uv[1] / height];
}

/** 0..1 of the frame -> pixels. */
export function fromNormalized(uvNorm: Point, width: number, height: number): Point {
  return [uvNorm[0] * width, uvNorm[1] * height];
}
