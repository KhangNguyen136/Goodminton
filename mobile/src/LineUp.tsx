import { useRef } from 'react';
import { PanResponder, Pressable, StyleSheet, Text, View } from 'react-native';
import type { Point, Rating, SetupQuality } from '@shuttle-stats/shared';

const RING = 28;
const HIT = 52;

export const RATING_COLOR: Record<Rating, string> = { good: '#6f6', fair: '#fb4', poor: '#f64' };
export const RATING_WORD: Record<Rating, string> = { good: 'Good', fair: 'Fair', poor: 'Poor' };

type MarkerProps = {
  index: number;
  label: string;
  point: Point;
  width: number;
  height: number;
  onMove: (index: number, p: Point) => void;
  onEnd: () => void;
};

function Marker({ index, label, point, width, height, onMove, onEnd }: MarkerProps) {
  const start = useRef<Point>([0, 0]);
  // The responder is created once: read the latest props through a ref.
  const latest = useRef({ point, width, height, onMove, onEnd });
  latest.current = { point, width, height, onMove, onEnd };
  const responder = useRef(
    PanResponder.create({
      onStartShouldSetPanResponder: () => true,
      onMoveShouldSetPanResponder: () => true,
      onPanResponderTerminationRequest: () => false,
      onPanResponderGrant: () => {
        start.current = latest.current.point;
      },
      onPanResponderMove: (_e, g) => {
        const { width: w, height: h } = latest.current;
        const x = Math.min(w, Math.max(0, start.current[0] + g.dx));
        const y = Math.min(h, Math.max(0, start.current[1] + g.dy));
        latest.current.onMove(index, [x, y]);
      },
      onPanResponderRelease: () => latest.current.onEnd(),
      onPanResponderTerminate: () => latest.current.onEnd(),
    }),
  ).current;
  // Label on the side with more room.
  const labelRight = point[0] < width / 2;
  return (
    <View
      style={[styles.hit, { left: point[0] - HIT / 2, top: point[1] - HIT / 2 }]}
      {...responder.panHandlers}
    >
      <View style={styles.ring} pointerEvents="none" />
      {/* A wide holder, so the label sizes to its text instead of wrapping at the marker's width. */}
      <View
        pointerEvents="none"
        style={[
          styles.labelBox,
          labelRight
            ? { left: HIT / 2 + RING / 2 + 2, justifyContent: 'flex-start' }
            : { right: HIT / 2 + RING / 2 + 2, justifyContent: 'flex-end' },
        ]}
      >
        <Text style={styles.label} numberOfLines={1}>
          {label}
        </Text>
      </View>
    </View>
  );
}

type MarkersProps = {
  width: number;
  height: number;
  labels: readonly string[];
  points: readonly Point[];
  onMove: (index: number, p: Point) => void;
  onEnd: () => void;
};

/** 4 draggable markers over the preview (absolute Views; render above the focus Pressable). */
export function LineUpMarkers({ width, height, labels, points, onMove, onEnd }: MarkersProps) {
  return (
    <>
      {points.map((p, i) => (
        <Marker
          key={i}
          index={i}
          label={labels[i] ?? ''}
          point={p}
          width={width}
          height={height}
          onMove={onMove}
          onEnd={onEnd}
        />
      ))}
    </>
  );
}

type PanelProps = {
  quality: SetupQuality | null;
  /** Shown instead of the quality when the fit failed. */
  fitError: string | null;
  onDone: () => void;
  onReset: () => void;
};

/** Side column in line-up mode: overall rating, 3 outputs, suggestions, Done / Reset. */
export function QualityPanel({ quality, fitError, onDone, onReset }: PanelProps) {
  return (
    <View>
      {fitError ? (
        <Text style={styles.err}>{fitError}</Text>
      ) : quality ? (
        <>
          <Text style={[styles.overall, { color: RATING_COLOR[quality.overall] }]}>
            {RATING_WORD[quality.overall]}
          </Text>
          {quality.outputs.map((o) => (
            <Text key={o.key} style={styles.row}>
              {o.label}: <Text style={{ color: RATING_COLOR[o.rating], fontWeight: '700' }}>{RATING_WORD[o.rating]}</Text>
            </Text>
          ))}
          {quality.suggestions.length > 0 && <Text style={styles.sub}>To improve</Text>}
          {quality.suggestions.map((s, i) => (
            <Text key={s.key} style={styles.row}>
              {i + 1}. {s.text}
            </Text>
          ))}
        </>
      ) : (
        <Text style={styles.row}>Drag each marker onto the court point named on it.</Text>
      )}
      <View style={styles.btns}>
        <Pressable style={[styles.btn, styles.done]} onPress={onDone}>
          <Text style={styles.btnText}>Done</Text>
        </Pressable>
        <Pressable style={styles.btn} onPress={onReset}>
          <Text style={styles.btnText}>Reset</Text>
        </Pressable>
      </View>
    </View>
  );
}

/** Full metric list for the Details panel. */
export function QualityDetails({ quality }: { quality: SetupQuality }) {
  return (
    <>
      <Text style={styles.h}>Setup quality</Text>
      {quality.metrics.map((m) => (
        <Text key={m.key} style={styles.row}>
          {m.label}: {m.value === null ? '' : `${Math.round(m.value * 100) / 100} ${m.unit} `}
          <Text style={{ color: RATING_COLOR[m.rating] }}>{m.rating}</Text>
        </Text>
      ))}
    </>
  );
}

const styles = StyleSheet.create({
  hit: { position: 'absolute', width: HIT, height: HIT, alignItems: 'center', justifyContent: 'center' },
  ring: { width: RING, height: RING, borderRadius: RING / 2, borderWidth: 3, borderColor: '#0ff', backgroundColor: 'rgba(0,255,255,0.15)' },
  labelBox: { position: 'absolute', top: HIT / 2 - 10, width: 200, flexDirection: 'row' },
  label: {
    color: '#0ff',
    fontSize: 12,
    fontWeight: '700',
    backgroundColor: 'rgba(0,0,0,0.6)',
    paddingHorizontal: 4,
    borderRadius: 3,
    overflow: 'hidden',
  },
  overall: { fontSize: 32, fontWeight: '800', marginBottom: 4 },
  row: { color: '#eee', fontSize: 13, marginVertical: 2 },
  sub: { color: '#9cf', fontSize: 13, fontWeight: '700', marginTop: 8 },
  err: { color: '#fb4', fontSize: 14, fontWeight: '700' },
  h: { color: '#9cf', fontWeight: '700', marginTop: 12, marginBottom: 2 },
  btns: { flexDirection: 'row', gap: 6, marginTop: 10 },
  btn: { flex: 1, backgroundColor: '#444', paddingVertical: 8, borderRadius: 6, alignItems: 'center' },
  done: { backgroundColor: '#2a6' },
  btnText: { color: '#fff', fontSize: 14, fontWeight: '700' },
});
