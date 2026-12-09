import { useEffect, useState } from 'react';
import { DeviceMotion } from 'expo-sensors';
import { pitchDownDeg, rollDeg, type Vec3 } from './framing';

const UPDATE_MS = 100; // ~10 Hz
const ALPHA = 0.2; // exponential low-pass

export type TiltState = {
  available: boolean | null;
  /** Filtered "up" vector in device axes, m/s^2 (points away from the floor at rest). */
  up: Vec3;
  rollDeg: number;
  pitchDownDeg: number;
};

const INITIAL: TiltState = { available: null, up: { x: 0, y: 0, z: 0 }, rollDeg: 0, pitchDownDeg: 0 };

/**
 * expo-sensors DeviceMotion `accelerationIncludingGravity` is in m/s^2 and, on both platforms,
 * points TOWARD the floor at rest (screen up reads z = -9.8). The "up" vector is its negation.
 */
export function useTilt(): TiltState {
  const [state, setState] = useState<TiltState>(INITIAL);

  useEffect(() => {
    let sub: { remove: () => void } | undefined;
    let cancelled = false;
    let filtered: Vec3 | undefined;
    DeviceMotion.isAvailableAsync()
      .then((available) => {
        if (cancelled) return;
        if (!available) {
          setState((s) => ({ ...s, available: false }));
          return;
        }
        DeviceMotion.setUpdateInterval(UPDATE_MS);
        sub = DeviceMotion.addListener(({ accelerationIncludingGravity: a }) => {
          if (!a) return;
          const raw: Vec3 = { x: -a.x, y: -a.y, z: -a.z };
          filtered = filtered
            ? {
                x: filtered.x + ALPHA * (raw.x - filtered.x),
                y: filtered.y + ALPHA * (raw.y - filtered.y),
                z: filtered.z + ALPHA * (raw.z - filtered.z),
              }
            : raw;
          setState({
            available: true,
            up: filtered,
            rollDeg: rollDeg(filtered),
            pitchDownDeg: pitchDownDeg(filtered),
          });
        });
      })
      .catch(() => {
        if (!cancelled) setState((s) => ({ ...s, available: false }));
      });
    return () => {
      cancelled = true;
      sub?.remove();
    };
  }, []);

  return state;
}
