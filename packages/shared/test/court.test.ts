import { describe, expect, it } from 'vitest';
import {
  CROSS_LINES,
  KEYPOINTS,
  NET_SEGMENT,
  NET_Y,
  OUTER_CORNERS,
  SEGMENTS,
  inCourt,
  isKeypointName,
  netHeight,
  sideOfNet,
} from '../src/court';
import fixtures from './fixtures/python.json';

describe('court parity with Python', () => {
  it('keypoints: names, order, coordinates', () => {
    const py = Object.entries(fixtures.keypoints);
    expect(Object.keys(KEYPOINTS)).toEqual(py.map(([n]) => n));
    for (const [name, [x, y]] of py) {
      const k = (KEYPOINTS as Record<string, { x: number; y: number }>)[name]!;
      expect(k.x).toBeCloseTo(x as number, 9);
      expect(k.y).toBeCloseTo(y as number, 9);
    }
  });

  it('outer corners and segments', () => {
    expect([...OUTER_CORNERS]).toEqual(fixtures.outer_corners);
    expect(SEGMENTS.map((s) => s.name)).toEqual(fixtures.segments.map((s) => s.name));
    SEGMENTS.forEach((s, i) => {
      const f = fixtures.segments[i]!;
      s.start.forEach((v, j) => expect(v).toBeCloseTo(f.start[j]!, 9));
      s.end.forEach((v, j) => expect(v).toBeCloseTo(f.end[j]!, 9));
    });
    expect(NET_SEGMENT.start[1]).toBe(NET_Y);
  });

  it('net height samples', () => {
    for (const { x, h } of fixtures.net_height) expect(netHeight(x)).toBeCloseTo(h, 9);
  });
});

describe('court helpers', () => {
  it('cross lines are near to far', () => {
    const ys = Object.values(CROSS_LINES);
    expect([...ys].sort((a, b) => a - b)).toEqual(ys);
  });
  it('isKeypointName', () => {
    expect(isKeypointName('near_baseline__center')).toBe(true);
    expect(isKeypointName('nope')).toBe(false);
    expect(isKeypointName('toString')).toBe(false);
  });
  it('sideOfNet and inCourt', () => {
    expect(sideOfNet(3)).toBe('near');
    expect(sideOfNet(NET_Y)).toBe('far');
    expect(inCourt(3, 5)).toBe(true);
    expect(inCourt(-0.5, 5)).toBe(false);
    expect(inCourt(-0.5, 5, 1)).toBe(true);
  });
});
