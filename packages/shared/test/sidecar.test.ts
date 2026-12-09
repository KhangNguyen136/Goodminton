import { describe, expect, it } from 'vitest';
import { validateCalibrationPoints } from '../src/sidecar';

const good = {
  near_baseline__left_doubles: [0.1, 0.9],
  near_baseline__right_doubles: [0.9, 0.9],
  far_baseline__right_doubles: [0.7, 0.2],
  far_baseline__left_doubles: [0.3, 0.2],
} as const;

describe('validateCalibrationPoints', () => {
  it('accepts four corners', () => {
    expect(validateCalibrationPoints({ ...good })).toEqual([]);
  });
  it('rejects unknown names', () => {
    const p = validateCalibrationPoints({ ...good, bogus: [0.5, 0.5] });
    expect(p.some((m) => m.includes('unknown court points: bogus'))).toBe(true);
  });
  it('rejects fewer than 4 points', () => {
    const p = validateCalibrationPoints({ near_baseline__left_doubles: [0.1, 0.9] });
    expect(p).toContain('need at least 4 court points');
  });
  it('rejects 4 points on one line', () => {
    const p = validateCalibrationPoints({
      near_baseline__left_doubles: [0.1, 0.9],
      near_baseline__left_singles: [0.2, 0.9],
      near_baseline__center: [0.5, 0.9],
      near_baseline__right_doubles: [0.9, 0.9],
    });
    expect(p.some((m) => m.includes('no 3 on one line'))).toBe(true);
  });
  it('rejects coordinates outside 0..1', () => {
    const p = validateCalibrationPoints({ ...good, far_baseline__left_doubles: [1.2, 0.2] });
    expect(p.some((m) => m.includes('between 0 and 1'))).toBe(true);
  });
});
