import { StyleSheet } from 'react-native';
import { Canvas, Circle, Line } from '@shopify/react-native-skia';
import type { Point } from '@shuttle-stats/shared';
import type { GhostLine } from './framing';

const OUTER = new Set(['near_baseline', 'far_baseline', 'left_doubles', 'right_doubles', 'net']);

type Props = {
  width: number;
  height: number;
  visible: boolean;
  /** Court lines in preview pixels (the ghost, or the court fitted to the user's markers). */
  lines: readonly GhostLine[];
  /** Line colour. */
  color?: string;
  /** Dots at the 4 outer corners, in preview pixels. */
  corners?: readonly Point[];
};

/** Court outline drawn over the preview: the ghost to line up with, or the lined-up court. */
export function CourtGuide({ width, height, visible, lines, color = 'rgba(255,255,255,0.7)', corners }: Props) {
  if (!visible || width <= 0 || height <= 0) return null;
  const scale = Math.max(height / 720, 0.6);
  return (
    <Canvas style={[StyleSheet.absoluteFill, { width, height }]} pointerEvents="none">
      {lines.map((l) => {
        const thick = OUTER.has(l.name);
        const w = (thick ? 3 : 1.5) * scale;
        return (
          <Line
            key={`${l.name}-shadow`}
            p1={{ x: l.from[0], y: l.from[1] }}
            p2={{ x: l.to[0], y: l.to[1] }}
            color="rgba(0,0,0,0.5)"
            style="stroke"
            strokeWidth={w + 2 * scale}
          />
        );
      })}
      {lines.map((l) => {
        const thick = OUTER.has(l.name);
        return (
          <Line
            key={l.name}
            p1={{ x: l.from[0], y: l.from[1] }}
            p2={{ x: l.to[0], y: l.to[1] }}
            color={color}
            style="stroke"
            strokeWidth={(thick ? 3 : 1.5) * scale}
          />
        );
      })}
      {corners?.map(([x, y], i) => (
        <Circle key={i} cx={x} cy={y} r={7 * scale} color={color} />
      ))}
    </Canvas>
  );
}
