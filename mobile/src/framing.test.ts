import { KEYPOINTS, assessSetup, project, type Point } from '@shuttle-stats/shared';
import { describe, expect, it } from 'vitest';
import {
  GHOST_CORNERS_BEHIND,
  GHOST_CORNERS_BESIDE,
  GHOST_CORNERS_CORNER,
  MAX_ROLL_DEG,
  PITCH_MAX_DEG,
  PITCH_MIN_DEG,
  checks,
  ghostCorners,
  ghostHomography,
  ghostMarkers,
  markersHomography,
  MARKER_POINTS,
  GHOST_CORNERS_BEHIND_CUTOFF,
  GHOST_CORNERS_CORNER_CUTOFF,
  ghostLines,
  physicalLens,
  zoomStops,
  clampZoom,
  nextHint,
  pitchDownDeg,
  rollDeg,
  type FramingState,
} from './framing';

const W = 1920;
const H = 1080;
const G = 9.8;
const rad = (d: number) => (d * Math.PI) / 180;
const line = (name: string, setup: 'behind' | 'corner' | 'beside' = 'behind') => {
  const l = ghostLines(setup, false, W, H).find((x) => x.name === name);
  if (!l) throw new Error(name);
  return l;
};

describe('ghostLines', () => {
  it('puts the outer corners at GHOST_CORNERS_BEHIND', () => {
    const nb = line('near_baseline');
    const fb = line('far_baseline');
    const got = [nb.from, nb.to, fb.to, fb.from];
    got.forEach((p, i) => {
      expect(p[0]).toBeCloseTo(GHOST_CORNERS_BEHIND[i]![0] * W, 6);
      expect(p[1]).toBeCloseTo(GHOST_CORNERS_BEHIND[i]![1] * H, 6);
    });
  });
  it('near baseline is wider than the far baseline', () => {
    const w = (n: string) => Math.abs(line(n).to[0] - line(n).from[0]);
    expect(w('near_baseline')).toBeGreaterThan(w('far_baseline'));
  });
  it('net lies between the baselines', () => {
    const v = line('net').from[1];
    expect(v).toBeLessThan(line('near_baseline').from[1]);
    expect(v).toBeGreaterThan(line('far_baseline').from[1]);
  });
});

describe('corner ghost', () => {
  it('puts the outer corners at GHOST_CORNERS_CORNER, near-left corner closest (lowest)', () => {
    const nb = line('near_baseline', 'corner');
    const fb = line('far_baseline', 'corner');
    const got = [nb.from, nb.to, fb.to, fb.from];
    got.forEach((p, i) => {
      expect(p[0]).toBeCloseTo(GHOST_CORNERS_CORNER[i]![0] * W, 6);
      expect(p[1]).toBeCloseTo(GHOST_CORNERS_CORNER[i]![1] * H, 6);
    });
    expect(Math.max(...got.map((p) => p[1]))).toBe(got[0]![1]);
  });
});

describe('beside ghost', () => {
  it('puts the outer corners at GHOST_CORNERS_BESIDE', () => {
    const nb = line('near_baseline', 'beside');
    const fb = line('far_baseline', 'beside');
    [nb.from, nb.to, fb.to, fb.from].forEach((p, i) => {
      expect(p[0]).toBeCloseTo(GHOST_CORNERS_BESIDE[i]![0] * W, 6);
      expect(p[1]).toBeCloseTo(GHOST_CORNERS_BESIDE[i]![1] * H, 6);
    });
  });
  it('net is roughly vertical in the middle of the picture', () => {
    const net = line('net', 'beside');
    expect(Math.abs(net.from[0] / W - 0.5)).toBeLessThan(0.05);
    expect(Math.abs(net.to[0] / W - 0.5)).toBeLessThan(0.05);
  });
});

describe('physicalLens', () => {
  const base = { isVirtualDevice: false, deviceType: 'wide-angle', zoom: 1, switchFactors: [] as number[], minZoom: 1 };
  it('non-virtual follows the device type', () => {
    expect(physicalLens(base)).toBe('main');
    expect(physicalLens({ ...base, deviceType: 'ultra-wide-angle' })).toBe('ultra-wide');
    expect(physicalLens({ ...base, deviceType: 'telephoto' })).toBe('unknown');
  });
  it('virtual with switch factors', () => {
    const v = { ...base, isVirtualDevice: true, switchFactors: [2, 6], minZoom: 1 };
    expect(physicalLens({ ...v, zoom: 1.5 })).toBe('ultra-wide');
    expect(physicalLens({ ...v, zoom: 2 })).toBe('main');
  });
  it('virtual without switch factors (Android)', () => {
    const v = { ...base, isVirtualDevice: true, minZoom: 0.67 };
    expect(physicalLens({ ...v, zoom: 0.8 })).toBe('ultra-wide');
    expect(physicalLens({ ...v, zoom: 1 })).toBe('main');
    expect(physicalLens({ ...v, minZoom: 1, zoom: 1 })).toBe('unknown');
  });
});

describe('zoomStops', () => {
  it('min, 1 and switch factors up to 2', () => {
    expect(zoomStops({ minZoom: 0.6704, maxZoom: 7, switchFactors: [] })).toEqual([0.6704, 1]);
    expect(zoomStops({ minZoom: 0.5, maxZoom: 10, switchFactors: [1, 2, 6] })).toEqual([0.5, 1, 2]);
  });
  it('capped at the max zoom and de-duplicated', () => {
    expect(zoomStops({ minZoom: 1, maxZoom: 1.5, switchFactors: [2] })).toEqual([1]);
  });
});

describe('clampZoom', () => {
  it('never goes below the exact minimum (Pixel 6: 0.6704)', () => {
    expect(clampZoom(0.7 - 0.05, 0.6704, 2)).toBe(0.6704);
    expect(clampZoom(0.6704 + 0.05, 0.6704, 2)).toBe(0.72);
    expect(clampZoom(2.04, 0.6704, 2)).toBe(2);
  });
});

describe('tilt', () => {
  it('level upright landscape', () => {
    for (const x of [G, -G]) {
      const u = { x, y: 0, z: 0 };
      expect(rollDeg(u)).toBeCloseTo(0, 6);
      expect(pitchDownDeg(u)).toBeCloseTo(0, 6);
    }
  });
  it('screen tilted up 20 deg', () => {
    const u = { x: G * Math.cos(rad(20)), y: 0, z: G * Math.sin(rad(20)) };
    expect(pitchDownDeg(u)).toBeCloseTo(20, 6);
    expect(rollDeg(u)).toBeCloseTo(0, 6);
  });
  it('rolled 5 deg', () => {
    for (const x of [G, -G]) {
      const u = { x: x * Math.cos(rad(5)), y: G * Math.sin(rad(5)), z: 0 };
      expect(Math.abs(rollDeg(u))).toBeCloseTo(5, 6);
    }
  });
});

describe('nextHint', () => {
  const good: FramingState = {
    steady: true,
    gyroAvailable: true,
    rollDeg: 0,
    pitchDownDeg: 15,
    motionAvailable: true,
    courtConfirmed: true,
  };
  it('all ok is ready', () => {
    expect(nextHint(good)).toEqual({ key: 'ready', text: 'Ready to record', ok: true });
    expect(checks(good).every((c) => c.ok)).toBe(true);
  });
  it('priority: steady, level, angle, court', () => {
    const bad: FramingState = {
      steady: false,
      gyroAvailable: true,
      rollDeg: MAX_ROLL_DEG + 1,
      pitchDownDeg: PITCH_MIN_DEG - 1,
      motionAvailable: true,
      courtConfirmed: false,
    };
    expect(nextHint(bad).key).toBe('steady');
    expect(nextHint({ ...bad, steady: true }).key).toBe('level');
    expect(nextHint({ ...bad, steady: true, rollDeg: 0 }).text).toMatch(/lower/);
    expect(nextHint({ ...bad, steady: true, rollDeg: 0, pitchDownDeg: PITCH_MAX_DEG + 1 }).text).toMatch(/higher/);
    expect(nextHint({ ...good, courtConfirmed: false }).key).toBe('court');
  });
  it('level hint direction follows the roll sign', () => {
    expect(nextHint({ ...good, rollDeg: 5 }).text).not.toBe(nextHint({ ...good, rollDeg: -5 }).text);
  });
  it('skips checks whose sensor is unavailable', () => {
    const s = { ...good, steady: false, gyroAvailable: false, rollDeg: 40, motionAvailable: false };
    expect(nextHint(s).key).toBe('ready');
    expect(checks(s).map((c) => c.key)).toEqual(['court']);
  });
});

describe('ghosts are achievable setups', () => {
  it('corner ghost (close to the court) keeps the 4 corners and most of the play area in the picture', () => {
    const q = assessSetup({ H: ghostHomography('corner', false, 1920, 1080), size: [1920, 1080], setup: 'corner', fps: 60, lens: 'main', distortionCorrected: null });
    expect(q.metrics.find((m) => m.key === 'courtInFrame')?.value).toBeGreaterThan(0.93);
    expect(q.overall).not.toBe('poor');
  });
  it.each(['behind', 'beside'] as const)('%s ghost keeps the whole play area in the picture', (setup) => {
    const q = assessSetup({ H: ghostHomography(setup, false, 1920, 1080), size: [1920, 1080], setup, fps: 60, lens: 'main', distortionCorrected: null });
    expect(q.metrics.find((m) => m.key === 'courtInFrame')?.rating).toBe('good');
    expect(q.overall).not.toBe('poor');
  });
});

describe('near end cut off', () => {
  for (const setup of ['corner', 'behind'] as const) {
    it(`${setup}: markers inside the frame, outer corners not`, () => {
      const m = ghostMarkers(setup, true, W, H);
      for (const [x, y] of m) {
        expect(x).toBeGreaterThan(W * 0.05);
        expect(x).toBeLessThan(W * 0.95);
        expect(y).toBeGreaterThan(H * 0.05);
        expect(y).toBeLessThan(H * 0.95);
      }
      const outer = project(ghostHomography(setup, true, W, H), [
        [0, 0],
        [6.1, 0],
        [6.1, 13.4],
        [0, 13.4],
      ]) as Point[];
      expect(outer.some(([x, y]) => x < 0 || x > W || y < 0 || y > H)).toBe(true);
    });
    it(`${setup}: normal markers are the scaled ghost corners`, () => {
      const m = ghostMarkers(setup, false, W, H);
      ghostCorners(setup).forEach(([u, v], i) => {
        expect(m[i]![0]).toBeCloseTo(u * W, 6);
        expect(m[i]![1]).toBeCloseTo(v * H, 6);
      });
    });
    it(`${setup}: the cut-off ghost is rated fair, not poor`, () => {
      const q = assessSetup({
        H: ghostHomography(setup, true, W, H),
        size: [W, H],
        setup,
        fps: 60,
        lens: 'main',
        distortionCorrected: null,
        nearCutOff: true,
      });
      expect(q.metrics.find((x) => x.key === 'courtInFrame')!.rating).toBe('fair');
      expect(q.overall).not.toBe('poor');
    });
  }
  it('markersHomography maps the cutoff court points back onto the markers', () => {
    const m = ghostMarkers('corner', true, W, H);
    const Hm = markersHomography('cutoff', m);
    const pts = MARKER_POINTS.cutoff.map((n) => [KEYPOINTS[n].x, KEYPOINTS[n].y] as Point);
    (project(Hm, pts) as Point[]).forEach(([x, y], i) => {
      expect(x).toBeCloseTo(m[i]![0], 3);
      expect(y).toBeCloseTo(m[i]![1], 3);
    });
  });
  it('exports the cut-off ghost corners', () => {
    expect(GHOST_CORNERS_CORNER_CUTOFF).toHaveLength(4);
    expect(GHOST_CORNERS_BEHIND_CUTOFF).toHaveLength(4);
  });
});
