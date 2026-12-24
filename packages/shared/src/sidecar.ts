/**
 * DRAFT v1 of the JSON sidecar the phone uploads with a recording (docs/history/PLAN.md, "Mobile
 * recording app", Upload). This schema is a DRAFT until the backend reads it: expect changes,
 * and bump `version` when they happen.
 */
import { KEYPOINTS, isKeypointName, type KeypointName } from './court';
import { hasGeneralPositionQuad, type Point } from './geometry';
import type { Lens, MetricKey, OutputKey, Rating, Setup } from './quality';

export interface RecordingSidecar {
  version: 1;
  frame: {
    width: number;
    height: number;
    orientation: 'landscape-left' | 'landscape-right' | 'portrait' | 'portrait-upside-down';
  };
  calibration?: {
    /** Seconds into the video of the frame used. */
    t: number;
    /** Court points clicked, normalised 0..1 to the recorded frame. */
    points: Partial<Record<KeypointName, Point>>;
  };
  match?: {
    format: 'singles' | 'doubles';
    startScore?: [number, number];
    players?: string[];
  };
  /** Where the camera stands relative to the court. */
  setup?: Setup;
  /** True when the near end of the court was left out of the picture on purpose (line-up on the near service line). */
  nearCutOff?: boolean;
  /** Lens in use when recording. */
  lens?: {
    /** Zoom factor of the camera (1 = main lens). */
    zoom: number;
    physical: Lens;
    switchFactors?: number[];
    distortionCorrection: boolean | null;
    device?: string;
  };
  /** Setup quality shown to the user (see quality.ts). */
  quality?: {
    overall: Rating;
    outputs: { key: OutputKey; rating: Rating }[];
    metrics: { key: MetricKey; value: number | null; rating: Rating }[];
  };
  /** Time ranges (seconds) where the camera moved. */
  cameraMoved?: { start: number; end: number }[];
  capture?: {
    fps?: number;
    codec?: string;
    lens?: string;
    stabilization?: string;
    device?: string;
    os?: string;
    app?: string;
  };
}

/** Problems with a set of calibration points (normalised 0..1); empty array means OK.
 * Mirrors the checks of POST /api/matches/{id}/calibration in api/app.py. */
export function validateCalibrationPoints(points: Record<string, Point>): string[] {
  const problems: string[] = [];
  const names = Object.keys(points);
  const unknown = names.filter((n) => !isKeypointName(n));
  if (unknown.length > 0) problems.push(`unknown court points: ${unknown.join(', ')}`);
  for (const n of names) {
    const p = points[n] as Point;
    const ok =
      Array.isArray(p) && p.length === 2 && p.every((c) => Number.isFinite(c) && c >= 0 && c <= 1);
    if (!ok) problems.push(`point ${n} must be two numbers between 0 and 1`);
  }
  if (names.length < 4) {
    problems.push('need at least 4 court points');
  } else if (unknown.length === 0) {
    const court = names.map((n) => {
      const k = KEYPOINTS[n as KeypointName];
      return [k.x, k.y] as Point;
    });
    if (!hasGeneralPositionQuad(court))
      problems.push('need 4 court points with no 3 on one line: add a point on another line');
  }
  return problems;
}
