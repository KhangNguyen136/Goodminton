/**
 * 3D camera recovered from a floor homography. Port of Camera, focal_from_homography and
 * camera_from_homography in cv/geometry.py (test/fixtures/python.json holds the parity cases).
 *
 * Court meters, z up (z = 0 on the floor). Square pixels, principal point at the frame centre.
 * x_cam = R X + t; pixel = K x_cam / z_cam.
 */
import { inv3, jacobiEigen, matMul } from './linalg';
import type { Mat3, Point } from './geometry';

export type Vec3 = [number, number, number];

export interface Camera {
  K: Mat3;
  R: Mat3;
  t: Vec3;
  /** [width, height] in pixels. */
  size: [number, number];
  /** Focal length in pixels. */
  f: number;
  /** Camera position in court meters (z = height above the floor): -Rᵀ t. */
  center: Vec3;
  /** Floor homography K [r1 r2 t] normalised to H[2][2] = 1. */
  H: Mat3;
}

const at = (M: number[][], i: number, j: number): number => (M[i] as number[])[j] as number;

function transpose(M: Mat3): Mat3 {
  return [0, 1, 2].map((i) => [0, 1, 2].map((j) => at(M, j, i)));
}

function det3(M: Mat3): number {
  return (
    at(M, 0, 0) * (at(M, 1, 1) * at(M, 2, 2) - at(M, 1, 2) * at(M, 2, 1)) -
    at(M, 0, 1) * (at(M, 1, 0) * at(M, 2, 2) - at(M, 1, 2) * at(M, 2, 0)) +
    at(M, 0, 2) * (at(M, 1, 0) * at(M, 2, 1) - at(M, 1, 1) * at(M, 2, 0))
  );
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

const norm3 = (a: readonly number[]): number => Math.hypot(a[0] as number, a[1] as number, a[2] as number);

/** Focal length in pixels implied by a floor homography (null if inconsistent). */
export function focalFromHomography(H: Mat3, size: readonly [number, number]): number | null {
  const cx = size[0] / 2;
  const cy = size[1] / 2;
  // Hc = [[1,0,-cx],[0,1,-cy],[0,0,1]] H
  const col = (j: number): Vec3 => [
    at(H, 0, j) - cx * at(H, 2, j),
    at(H, 1, j) - cy * at(H, 2, j),
    at(H, 2, j),
  ];
  const a = col(0);
  const b = col(1);
  // w = 1/f^2:  w (a0 b0 + a1 b1) + a2 b2 = 0  and  w (|a01|^2 - |b01|^2) + a2^2 - b2^2 = 0
  const A0 = a[0] * b[0] + a[1] * b[1];
  const A1 = a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2;
  const B0 = a[2] * b[2];
  const B1 = a[2] ** 2 - b[2] ** 2;
  if (Math.hypot(A0, A1) === 0) return null;
  const w = -(A0 * B0 + A1 * B1) / (A0 * A0 + A1 * A1);
  if (!Number.isFinite(w) || w <= 0) return null;
  return 1 / Math.sqrt(w);
}

/** Nearest rotation (U Vᵀ of the SVD) by the Higham polar iteration. If det < 0, flips the
 * singular direction with the smallest singular value, as Python's U diag(1,1,-1) Vᵀ does. */
function nearestRotation(R0: Mat3): Mat3 {
  let Q = R0.map((r) => r.slice());
  for (let k = 0; k < 50; k++) {
    const IT = transpose(inv3(Q));
    const next = Q.map((r, i) => r.map((v, j) => (v + at(IT, i, j)) / 2));
    let diff = 0;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) diff = Math.max(diff, Math.abs(at(next, i, j) - at(Q, i, j)));
    Q = next;
    if (diff < 1e-15) break;
  }
  if (det3(Q) < 0) {
    // Q = U Vᵀ, so Q v3 = u3: U diag(1,1,-1) Vᵀ = Q (I - 2 v3 v3ᵀ), v3 = smallest eigenvector of R0ᵀR0.
    const { values, V } = jacobiEigen(matMul(transpose(R0), R0));
    let imin = 0;
    values.forEach((v, i) => {
      if (v < (values[imin] as number)) imin = i;
    });
    const v3 = V.map((r) => r[imin] as number);
    const Hh = [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? 1 : 0) - 2 * v3[i]! * v3[j]!));
    Q = matMul(Q, Hh);
  }
  return Q;
}

function build(K: Mat3, R: Mat3, t: Vec3, size: [number, number]): Camera {
  const center: Vec3 = [0, 1, 2].map(
    (i) => -(at(R, 0, i) * t[0] + at(R, 1, i) * t[1] + at(R, 2, i) * t[2]),
  ) as Vec3;
  const H = matMul(K, [
    [at(R, 0, 0), at(R, 0, 1), t[0]],
    [at(R, 1, 0), at(R, 1, 1), t[1]],
    [at(R, 2, 0), at(R, 2, 1), t[2]],
  ]);
  const h33 = at(H, 2, 2);
  return { K, R, t, size, f: at(K, 0, 0), center, H: H.map((r) => r.map((v) => v / h33)) };
}

function intrinsics(f: number, size: readonly [number, number]): Mat3 {
  return [
    [f, 0, size[0] / 2],
    [0, f, size[1] / 2],
    [0, 0, 1],
  ];
}

/** Pose for focal length f (default: the one implied by H). The floor projection of the result
 * matches H closely for any reasonable f; f only changes heights. */
export function cameraFromHomography(H: Mat3, size: readonly [number, number], f?: number): Camera {
  let focal = f;
  if (focal === undefined) {
    const got = focalFromHomography(H, size);
    if (got === null) throw new Error('homography does not imply a valid focal length');
    focal = got;
  }
  const K = intrinsics(focal, size);
  let M = matMul(inv3(K), H);
  const col = (j: number): Vec3 => [at(M, 0, j), at(M, 1, j), at(M, 2, j)];
  const lam = (norm3(col(0)) + norm3(col(1))) / 2;
  M = M.map((r) => r.map((v) => v / lam));
  if (at(M, 2, 2) < 0) M = M.map((r) => r.map((v) => -v)); // the court origin must be in front
  const r1 = col(0);
  const r2 = col(1);
  const t = col(2);
  const r3 = cross(r1, r2);
  const Rraw: Mat3 = [0, 1, 2].map((i) => [r1[i]!, r2[i]!, r3[i]!]);
  return build(K, nearestRotation(Rraw), t, [size[0], size[1]]);
}

/** Court points (x, y, z) in meters -> pixels; null for points behind the camera. */
export function project3d(cam: Camera, pts: readonly (readonly [number, number, number])[]): (Point | null)[] {
  return pts.map((p) => {
    const c = [0, 1, 2].map(
      (i) => at(cam.R, i, 0) * p[0] + at(cam.R, i, 1) * p[1] + at(cam.R, i, 2) * p[2] + cam.t[i]!,
    );
    const z = c[2] as number;
    if (!(z > 0)) return null;
    return [(cam.f * (c[0] as number)) / z + at(cam.K, 0, 2), (cam.f * (c[1] as number)) / z + at(cam.K, 1, 2)] as Point;
  });
}

/** Camera with no roll (z up) at `position` looking at `target`. */
export function cameraLookingAt(opts: {
  position: readonly [number, number, number];
  target: readonly [number, number, number];
  f: number;
  size: readonly [number, number];
}): Camera {
  const { position: p, target: g, f, size } = opts;
  const d: Vec3 = [g[0] - p[0], g[1] - p[1], g[2] - p[2]];
  const dn = norm3(d);
  if (dn === 0) throw new Error('position and target are the same point');
  const fwd: Vec3 = [d[0] / dn, d[1] / dn, d[2] / dn];
  const rr = cross(fwd, [0, 0, 1]);
  const rn = norm3(rr);
  if (rn < 1e-12) throw new Error('camera looks straight up or down');
  const right: Vec3 = [rr[0] / rn, rr[1] / rn, rr[2] / rn];
  const down = cross(fwd, right);
  const R: Mat3 = [right, down, fwd].map((r) => r.slice());
  const t: Vec3 = [0, 1, 2].map((i) => -(at(R, i, 0) * p[0] + at(R, i, 1) * p[1] + at(R, i, 2) * p[2])) as Vec3;
  return build(intrinsics(f, size), R, t, [size[0], size[1]]);
}
