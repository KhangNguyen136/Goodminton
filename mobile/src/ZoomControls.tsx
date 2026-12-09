import { Pressable, StyleSheet, Text, View } from 'react-native';
import { clampZoom, zoomStops } from './framing';

export const ZOOM_STEP = 0.05;

type Props = {
  zoom: number;
  minZoom: number;
  maxZoom: number;
  switchFactors: readonly number[];
  /** "ultra-wide", "main" or "unknown". */
  lensName: string;
  disabled: boolean;
  onChange: (zoom: number) => void;
};

const fmt = (z: number) => `${(Math.round(z * 100) / 100).toString()}×`;

/** Zoom quick-picks and fine steps. Disabled while recording (zoom is locked then). */
export function ZoomControls({ zoom, minZoom, maxZoom, switchFactors, lensName, disabled, onChange }: Props) {
  const lo = minZoom;
  const hi = Math.min(maxZoom, 2);
  const stops = zoomStops({ minZoom, maxZoom, switchFactors });
  const step = (d: number) => onChange(clampZoom(zoom + d, lo, hi));
  return (
    <View style={disabled && styles.disabled}>
      <Text style={styles.label}>
        Zoom {zoom.toFixed(2)}× · {lensName}
        {disabled ? ' (locked)' : ''}
      </Text>
      <View style={styles.row}>
        {stops.map((z) => (
          <Pressable
            key={z}
            disabled={disabled}
            style={[styles.btn, Math.abs(zoom - z) < 0.005 && styles.on]}
            onPress={() => onChange(z)}
          >
            <Text style={styles.text}>{fmt(z)}</Text>
          </Pressable>
        ))}
      </View>
      <View style={styles.row}>
        <Pressable disabled={disabled || zoom <= lo + 0.001} style={styles.btn} onPress={() => step(-ZOOM_STEP)}>
          <Text style={styles.text}>−</Text>
        </Pressable>
        <Pressable disabled={disabled || zoom >= hi - 0.001} style={styles.btn} onPress={() => step(ZOOM_STEP)}>
          <Text style={styles.text}>+</Text>
        </Pressable>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  disabled: { opacity: 0.5 },
  label: { color: '#eee', fontSize: 13, marginTop: 6, marginBottom: 4 },
  row: { flexDirection: 'row', gap: 6, marginBottom: 4 },
  btn: { flex: 1, backgroundColor: '#444', paddingVertical: 8, borderRadius: 6, alignItems: 'center' },
  on: { backgroundColor: '#2a6' },
  text: { color: '#fff', fontSize: 14, fontWeight: '700' },
});
