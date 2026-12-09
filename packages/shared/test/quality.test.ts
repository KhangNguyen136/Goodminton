import { describe, expect, it } from 'vitest';
import { cameraLookingAt } from '../src/camera';
import { QUALITY_THRESHOLDS, assessSetup, type Lens, type MetricKey, type Setup } from '../src/quality';

const size: [number, number] = [1920, 1080];
const F_1X = 1478;

function assess(
  position: [number, number, number],
  target: [number, number, number],
  o: { f?: number; setup?: Setup; fps?: number | null; lens?: Lens; corrected?: boolean | null; nearCutOff?: boolean } = {},
) {
  const cam = cameraLookingAt({ position, target, f: o.f ?? F_1X, size });
  return assessSetup({
    H: cam.H,
    size,
    setup: o.setup ?? 'behind',
    fps: o.fps === undefined ? 60 : o.fps,
    lens: o.lens ?? 'main',
    distortionCorrected: o.corrected === undefined ? null : o.corrected,
    nearCutOff: o.nearCutOff,
  });
}
const metric = (q: ReturnType<typeof assess>, k: MetricKey) => q.metrics.find((m) => m.key === k)!;

describe('assessSetup', () => {
  it('ideal camera behind the court', () => {
    // (3.05, -3, 3) with f = 1478 cuts off the near court (66% in frame), so the camera is
    // 3 m further back.
    const q = assess([3.05, -6, 3], [3.05, 7.5, 0]);
    expect(metric(q, 'courtInFrame').rating).toBe('good');
    expect(metric(q, 'cameraHeight').rating).toBe('good');
    expect(metric(q, 'centering').rating).toBe('good');
    expect(q.suggestions.some((s) => s.key === 'courtInFrame')).toBe(false);
    expect(q.camera!.height).toBeCloseTo(3, 3);
    expect(q.camera!.position[0]).toBeCloseTo(3.05, 3);
    expect(q.camera!.focalPx).toBeCloseTo(F_1X, 0);
  });

  it('low camera: raise it', () => {
    const q = assess([3.05, -8, 1.0], [3.05, 6.7, 0]);
    expect(metric(q, 'cameraHeight').rating).toBe('poor');
    expect(q.suggestions[0]!.key).toBe('cameraHeight');
    expect(q.suggestions[0]!.text).toContain('1.0 m');
    expect(q.suggestions[0]!.text).toMatch(/^Raise the camera/);
  });

  it('camera left of centre: move right', () => {
    const q = assess([1.55, -8, 3], [3.05, 6.7, 0]);
    expect(metric(q, 'centering').value).toBeCloseTo(1.5, 3);
    expect(metric(q, 'centering').rating).toBe('fair');
    const s = q.suggestions.find((x) => x.key === 'centering')!;
    expect(s.text).toContain('right');
    expect(s.text).toContain('1.5 m');
  });

  it('camera right of centre: move left', () => {
    const q = assess([4.55, -8, 3], [3.05, 6.7, 0]);
    expect(q.suggestions.find((x) => x.key === 'centering')!.text).toContain('left');
  });

  it('camera too close: court out of frame comes first', () => {
    const q = assess([3.05, -1, 3], [3.05, 7.5, 0]);
    expect(metric(q, 'courtInFrame').rating).toBe('poor');
    expect(q.suggestions[0]!.key).toBe('courtInFrame');
    expect(q.suggestions.some((s) => s.key === 'courtFill')).toBe(false);
    expect(q.overall).toBe('poor');
  });

  it('corner: centering is not rated, the rest is', () => {
    const q = assess([-2.5, -3, 2.0], [4.0, 5.5, 0], { f: 990, setup: 'corner' });
    const c = q.metrics.find((m) => m.key === 'centering');
    expect(c?.value).toBeNull();
    expect(c?.rating).toBe('good');
    expect(q.suggestions.map((x) => x.key)).not.toContain('centering');
    expect(q.metrics.find((m) => m.key === 'courtInFrame')?.rating).toBe('good');
  });
  it('beside the court, level with the net', () => {
    const q = assess([9.0, 6.7, 2.0], [3.05, 6.7, 0], { f: 990, setup: 'beside' });
    expect(metric(q, 'centering').rating).toBe('good');
    expect(metric(q, 'centering').value!).toBeLessThan(0.01);
    const off = assess([9.0, 10.7, 2.0], [3.05, 6.7, 0], { f: 990, setup: 'beside' });
    expect(metric(off, 'centering').value!).toBeCloseTo(4, 2);
    expect(metric(off, 'centering').rating).toBe('poor');
    expect(off.suggestions.find((s) => s.key === 'centering')!.text).toContain('along the court');
  });

  it('ultra-wide lens limits players and shuttle', () => {
    const base = [3.05, -6, 3] as [number, number, number];
    const raw = assess(base, [3.05, 7.5, 0], { lens: 'ultra-wide', corrected: false });
    expect(raw.outputs.find((o) => o.key === 'players')!.limitedBy).toContain('lens');
    expect(raw.outputs.find((o) => o.key === 'shuttle')!.limitedBy).toContain('lens');
    expect(raw.outputs.find((o) => o.key === 'rallies')!.limitedBy).not.toContain('lens');
    const fixed = assess(base, [3.05, 7.5, 0], { lens: 'ultra-wide', corrected: true });
    expect(metric(fixed, 'lens').rating).toBe('good');
    expect(metric(assess(base, [3.05, 7.5, 0], { lens: 'unknown' }), 'lens').rating).toBe('fair');
  });

  it('fps ratings', () => {
    const at = (fps: number | null) => metric(assess([3.05, -6, 3], [3.05, 7.5, 0], { fps }), 'fps').rating;
    expect(at(30)).toBe('fair');
    expect(at(60)).toBe('good');
    expect(at(24)).toBe('poor');
    expect(at(null)).toBe('fair');
  });

  it('gives at most 3 suggestions and overall is the worst output', () => {
    const q = assess([1.55, -8, 1.0], [3.05, 6.7, 0], { fps: 24, lens: 'ultra-wide', corrected: false });
    expect(q.suggestions.length).toBe(3);
    const rank = { good: 0, fair: 1, poor: 2 } as const;
    const worst = Math.max(...q.outputs.map((o) => rank[o.rating]));
    expect(rank[q.overall]).toBe(worst);
    for (const o of q.outputs) {
      if (o.limitedBy.length === 0) expect(o.rating).toBe('good');
    }
  });

  it('survives a homography with no valid focal length', () => {
    // a pure scale: no perspective, so no camera
    const H = [
      [200, 0, 500],
      [0, -200, 900],
      [0, 0, 1],
    ];
    const q = assessSetup({ H, size, setup: 'behind', fps: 60, lens: 'main', distortionCorrected: null });
    expect(q.camera).toBeNull();
    expect(metric(q, 'cameraHeight').value).toBeNull();
    expect(metric(q, 'cameraHeight').rating).toBe('fair');
  });

  it('exports its thresholds', () => {
    expect(QUALITY_THRESHOLDS.cameraHeight.good).toBe(2.0);
  });
});

describe('assessSetup: near end cut off', () => {
  it('is fair at best, and never poor overall, when chosen on purpose', () => {
    const pos: [number, number, number] = [-1.5, -1.5, 1.5];
    const target: [number, number, number] = [2, 3.5, 0];
    const opts = { f: 1478, setup: 'corner' as Setup };
    expect(metric(assess(pos, target, opts), 'courtInFrame').rating).toBe('poor');
    const q = assess(pos, target, { ...opts, nearCutOff: true });
    expect(metric(q, 'courtInFrame').rating).toBe('fair');
    expect(q.overall).not.toBe('poor');
    const s = q.suggestions.find((x) => x.key === 'courtInFrame');
    if (s) expect(s.text.startsWith('The near end is cut off')).toBe(true);
  });
});

describe('assessSetup: realistic good setup', () => {
  it('rates a camera 3 m high, 6 m behind the middle of the baseline, 1x, 60 fps as good', () => {
    const cam = cameraLookingAt({ position: [3.05, -6, 3], target: [3.05, 7.5, 0], f: 1478, size: [1920, 1080] });
    const q = assessSetup({ H: cam.H, size: [1920, 1080], setup: 'behind', fps: 60, lens: 'main', distortionCorrected: null });
    expect(q.overall).toBe('good');
    expect(q.suggestions).toEqual([]);
  });
});
