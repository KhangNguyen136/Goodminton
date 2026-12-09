import { describe, expect, it } from 'vitest';
import {
  fitHomography,
  fromNormalized,
  project,
  projectFloorPolygon,
  projectW,
  reprojectionErrors,
  scaleHomography,
  toNormalized,
  unproject,
  type Mat3,
  type Point,
} from '../src/geometry';
import fixtures from './fixtures/python.json';

const pts = (a: number[][]): Point[] => a.map((p) => [p[0]!, p[1]!] as Point);

describe('parity with Python', () => {
  for (const c of fixtures.homographies) {
    it(c.name, () => {
      const H = fitHomography(pts(c.court_pts), pts(c.image_pts));
      if (c.exact) {
        c.H.forEach((row, i) =>
          row.forEach((v, j) => {
            const got = H[i]![j]!;
            expect(Math.abs(got - v)).toBeLessThanOrEqual(1e-4 * Math.abs(v) + 1e-8);
          }),
        );
      }
      for (const e of reprojectionErrors(H, pts(c.court_pts), pts(c.image_pts)))
        if (c.exact) expect(e).toBeLessThan(1e-6);
      const got = project(H, pts(c.probe_court));
      const want = pts(c.probe_image);
      // cv2.findHomography leaves ~1e-5 px of error even on exact data (see README)
      const tol = c.exact ? 1e-3 : 0.5;
      got.forEach((g, i) => {
        expect(Math.hypot(g[0] - want[i]![0], g[1] - want[i]![1])).toBeLessThan(tol);
      });
    });
  }

  it('projectFloorPolygon', () => {
    const f = fixtures.floor_polygon;
    const got = projectFloorPolygon(f.H, pts(f.poly), f.near_frac);
    const want = pts(f.result);
    expect(got.length).toBe(want.length);
    got.forEach((g, i) => {
      expect(Math.abs(g[0] - want[i]![0])).toBeLessThan(1e-8 * Math.abs(want[i]![0]) + 1e-8);
      expect(Math.abs(g[1] - want[i]![1])).toBeLessThan(1e-8 * Math.abs(want[i]![1]) + 1e-8);
    });
  });
});

describe('geometry', () => {
  const c = fixtures.homographies[0]!;
  const H = c.H as Mat3;

  it('unproject(project(p)) round trip', () => {
    const p = pts([[1, 2], [5, 12], [3.05, 6.7]]);
    unproject(H, project(H, p)).forEach((q, i) => {
      expect(q[0]).toBeCloseTo(p[i]![0], 8);
      expect(q[1]).toBeCloseTo(p[i]![1], 8);
    });
  });

  it('reprojection errors are ~0 for exact fits', () => {
    const fit = fitHomography(pts(c.court_pts), pts(c.image_pts));
    for (const e of reprojectionErrors(fit, pts(c.court_pts), pts(c.image_pts)))
      expect(e).toBeLessThan(1e-6);
  });

  it('projectW flags points behind the camera', () => {
    const { w } = projectW(fixtures.floor_polygon.H, [[3, -2]]);
    expect(w[0]!).toBeLessThanOrEqual(0);
  });

  it('error messages', () => {
    const four: Point[] = [[0, 0], [1, 0], [1, 1], [0, 1]];
    expect(() => fitHomography(four, four.slice(0, 3))).toThrow('court and image point counts differ');
    expect(() => fitHomography(four.slice(0, 3), four.slice(0, 3))).toThrow('need at least 4 points');
    const line: Point[] = [[0, 0], [1, 0], [2, 0], [3, 0]];
    expect(() => fitHomography(line, four)).toThrow('need 4 points with no three on one court line');
  });

  it('scaleHomography halves pixel coordinates', () => {
    const half = scaleHomography(H, [1920, 1080], [960, 540]);
    const p = pts([[2, 3]]);
    const a = project(H, p)[0]!;
    const b = project(half, p)[0]!;
    expect(b[0]).toBeCloseTo(a[0] / 2, 9);
    expect(b[1]).toBeCloseTo(a[1] / 2, 9);
  });

  it('toNormalized / fromNormalized round trip', () => {
    const n = toNormalized([480, 270], 1920, 1080);
    expect(n).toEqual([0.25, 0.25]);
    expect(fromNormalized(n, 1920, 1080)).toEqual([480, 270]);
  });
});
