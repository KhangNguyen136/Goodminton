import type { CameraDevice, Size } from 'react-native-vision-camera';

export const TARGET_LONG_SIDE = 1920;
export const TARGET_SHORT_SIDE = 1080;
export const TARGET_FPS = 60;

/** Orientation-independent size: [long side, short side]. */
const sides = (s: Size): [number, number] => [Math.max(s.width, s.height), Math.min(s.width, s.height)];

/**
 * The back "1x main" camera: a physical (non-virtual) wide-angle device. Virtual
 * multi-camera devices can switch lenses, and ultra-wide bends lines. Many Android phones
 * list only a virtual back camera; then that one is used at zoom 1x (the main lens) with
 * `fallback: true`, so the spike can still test every other setting and report it.
 */
export function pickMainDevice(
  devices: CameraDevice[],
): { device: CameraDevice; fallback: boolean } | undefined {
  const back = devices.filter((d) => d.position === 'back');
  const physical = back.find((d) => d.type === 'wide-angle' && !d.isVirtualDevice);
  if (physical) return { device: physical, fallback: false };
  // Android (e.g. Pixel 6) may list only "Back Dual Camera" without its physical lenses.
  const withMain =
    back.find((d) => d.isVirtualDevice && d.physicalDevices.some((p) => p.type === 'wide-angle')) ??
    back[0];
  return withMain ? { device: withMain, fallback: true } : undefined;
}

/** Video resolution closest to 1920x1080 (by distance of both sides), ties go to the larger. */
export function pickVideoResolution(resolutions: Size[]): Size | undefined {
  let best: Size | undefined;
  let bestScore = Infinity;
  for (const r of resolutions) {
    const [l, s] = sides(r);
    const score = Math.abs(l - TARGET_LONG_SIDE) + Math.abs(s - TARGET_SHORT_SIDE);
    if (score < bestScore || (score === bestScore && best && l > sides(best)[0])) {
      best = r;
      bestScore = score;
    }
  }
  return best;
}

/** The highest fps the device supports, capped at the target (60). */
export function pickFps(device: CameraDevice): number {
  if (device.supportsFPS(TARGET_FPS)) return TARGET_FPS;
  const maxes = device.supportedFPSRanges.map((r) => r.max).filter((m) => m < TARGET_FPS);
  return maxes.length > 0 ? Math.max(...maxes) : 30;
}

export function isFullHd(s: Size | undefined): boolean {
  if (!s) return false;
  const [l, sh] = sides(s);
  return l === TARGET_LONG_SIDE && sh === TARGET_SHORT_SIDE;
}

export const formatSize = (s: Size | undefined) => (s ? `${s.width}x${s.height}` : 'unknown');
