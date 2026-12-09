import { useEffect, useRef, useState } from 'react';
import { Gyroscope } from 'expo-sensors';

/** Steady when the largest rotation rate over the last second is below this. */
export const STEADY_MAX_DEG_PER_S = 2;
const WINDOW_MS = 1000;
const UPDATE_MS = 50;
const RAD_TO_DEG = 180 / Math.PI;

export type GyroState = {
  available: boolean | null;
  /** Latest rotation rate magnitude, deg/s. */
  rate: number;
  /** Largest rate over the last second, deg/s. */
  windowMax: number;
  steady: boolean;
};

/**
 * Live gyroscope rotation rate. `recordingMaxRef` holds the largest rate seen
 * since `resetRecordingMax()` was called (use it for the recording report).
 */
export function useGyro() {
  const [state, setState] = useState<GyroState>({
    available: null,
    rate: 0,
    windowMax: 0,
    steady: false,
  });
  const samples = useRef<{ t: number; v: number }[]>([]);
  const recordingMaxRef = useRef(0);
  const trackMaxRef = useRef(false);

  useEffect(() => {
    let sub: { remove: () => void } | undefined;
    let cancelled = false;
    Gyroscope.isAvailableAsync().then((available) => {
      if (cancelled) return;
      if (!available) {
        setState((s) => ({ ...s, available: false }));
        return;
      }
      Gyroscope.setUpdateInterval(UPDATE_MS);
      sub = Gyroscope.addListener(({ x, y, z }) => {
        const v = Math.sqrt(x * x + y * y + z * z) * RAD_TO_DEG;
        const now = Date.now();
        const list = samples.current;
        list.push({ t: now, v });
        while (list.length > 0 && now - list[0].t > WINDOW_MS) list.shift();
        const windowMax = list.reduce((m, s) => Math.max(m, s.v), 0);
        if (trackMaxRef.current) recordingMaxRef.current = Math.max(recordingMaxRef.current, v);
        setState({
          available: true,
          rate: v,
          windowMax,
          steady: windowMax < STEADY_MAX_DEG_PER_S,
        });
      });
    });
    return () => {
      cancelled = true;
      sub?.remove();
    };
  }, []);

  const resetRecordingMax = () => {
    recordingMaxRef.current = 0;
    trackMaxRef.current = true;
  };
  const stopTrackingMax = () => {
    trackMaxRef.current = false;
    return recordingMaxRef.current;
  };

  return { ...state, resetRecordingMax, stopTrackingMax };
}
