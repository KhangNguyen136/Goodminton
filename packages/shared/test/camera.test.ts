import { describe, expect, it } from 'vitest';
import { cameraFromHomography, cameraLookingAt, focalFromHomography, project3d } from '../src/camera';
import type { Mat3 } from '../src/geometry';
import fixtures from './fixtures/python.json';

describe('parity with Python', () => {
  for (const c of fixtures.cameras) {
    it(c.name, () => {
      const size: [number, number] = [c.size[0]!, c.size[1]!];
      const H = c.H as Mat3;
      const near = (got: number, want: number, rel = 1e-7, abs = 1e-9): void => {
        expect(Math.abs(got - want)).toBeLessThanOrEqual(rel * Math.abs(want) + abs);
      };
      near(focalFromHomography(H, size)!, c.f);
      const cam = cameraFromHomography(H, size);
      near(cam.f, c.f);
      c.center.forEach((v, i) => near(cam.center[i]!, v));
      c.R.forEach((row, i) => row.forEach((v, j) => near(cam.R[i]![j]!, v)));
      const img = project3d(cam, c.probe3d as [number, number, number][]);
      expect(img.length).toBe(c.probe3d_image.length);
      c.probe3d_image.forEach((want, i) => {
        const got = img[i]!;
        if (want === null) expect(got).toBeNull();
        else {
          expect(got).not.toBeNull();
          expect(Math.hypot(got![0] - want[0]!, got![1] - want[1]!)).toBeLessThan(1e-6);
        }
      });
    });
  }
  it('has a point behind the camera in the data', () => {
    expect(fixtures.cameras.some((c) => c.probe3d_image.some((p) => p === null))).toBe(true);
  });
});

describe('cameraLookingAt', () => {
  it('round trips through the floor homography', () => {
    const size: [number, number] = [1920, 1080];
    const cam = cameraLookingAt({ position: [2.0, -4.0, 3.5], target: [3.05, 7.5, 0], f: 1478, size });
    const back = cameraFromHomography(cam.H, size);
    cam.center.forEach((v, i) => expect(Math.abs(back.center[i]! - v)).toBeLessThan(1e-3));
    expect(Math.abs(back.f - 1478) / 1478).toBeLessThan(1e-4);
  });

  it('looks at the target', () => {
    const cam = cameraLookingAt({ position: [3.05, -3, 3], target: [3.05, 7.5, 0], f: 1478, size: [1920, 1080] });
    const p = project3d(cam, [[3.05, 7.5, 0]])[0]!;
    expect(p[0]).toBeCloseTo(960, 6);
    expect(p[1]).toBeCloseTo(540, 6);
  });

  it('gives null behind the camera', () => {
    const cam = cameraLookingAt({ position: [3.05, -3, 3], target: [3.05, 7.5, 0], f: 1478, size: [1920, 1080] });
    expect(project3d(cam, [[3.05, -10, 1]])[0]).toBeNull();
  });
});
