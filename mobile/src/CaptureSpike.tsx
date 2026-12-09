import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Platform,
  Pressable,
  ScrollView,
  Share,
  StyleSheet,
  Text,
  View,
  useWindowDimensions,
  type GestureResponderEvent,
} from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { activateKeepAwakeAsync, deactivateKeepAwake } from 'expo-keep-awake';
import { Album, Asset, requestPermissionsAsync } from 'expo-media-library';
import { File } from 'expo-file-system';
import Constants from 'expo-constants';
import {
  Camera,
  CommonResolutions,
  useCameraDevices,
  useCameraPermission,
  useMicrophonePermission,
  useVideoOutput,
  type CameraRef,
  type CameraSessionConfig,
  type Constraint,
  type Recorder,
  type StabilizationMode,
  type VideoCodec,
} from 'react-native-vision-camera';
import {
  COURT_LENGTH,
  COURT_WIDTH,
  assessSetup,
  type KeypointName,
  type Mat3,
  type Point,
  type RecordingSidecar,
  type Setup,
  type SetupQuality,
} from '@shuttle-stats/shared';
import {
  TARGET_FPS,
  formatSize,
  isFullHd,
  pickFps,
  pickMainDevice,
  pickVideoResolution,
} from './cameraSelection';
import { STEADY_MAX_DEG_PER_S, useGyro } from './useGyro';
import { useTilt } from './useTilt';
import { CourtGuide } from './CourtGuide';
import {
  CUTOFF_SETUPS,
  MARKER_POINTS,
  checks,
  markersHomography,
  markerLabels,
  markerSet,
  courtLinesFromHomography,
  ghostMarkers,
  SETUPS,
  ghostLines,
  nextHint,
  type GhostLine,
  physicalLens,
} from './framing';
import { LineUpMarkers, QualityDetails, QualityPanel } from './LineUp';
import { ZoomControls } from './ZoomControls';

const ALBUM = 'shuttle-stats';
const STABILIZATION_MODES: StabilizationMode[] = [
  'standard',
  'cinematic',
  'cinematic-extended',
  'preview-optimized',
  'cinematic-extended-enhanced',
  'low-latency',
];

type LockStatus = string;
const NOT_TESTED: LockStatus = 'not tried yet (tap the preview)';

const toUri = (p: string) => (p.startsWith('file://') ? p : `file://${p}`);

export function CaptureSpike() {
  const camPerm = useCameraPermission();
  const micPerm = useMicrophonePermission();
  const allowed = camPerm.hasPermission && micPerm.hasPermission;

  // Ask once, camera then microphone: overlapping prompts can be dropped on iOS.
  const asked = useRef(false);
  useEffect(() => {
    if (asked.current) return;
    asked.current = true;
    (async () => {
      if (!camPerm.hasPermission && camPerm.canRequestPermission) await camPerm.requestPermission();
      if (!micPerm.hasPermission && micPerm.canRequestPermission) await micPerm.requestPermission();
    })();
  }, [camPerm, micPerm]);

  if (!allowed) {
    const pending = camPerm.canRequestPermission || micPerm.canRequestPermission;
    return (
      <View style={styles.center}>
        <Text style={styles.text}>
          {pending
            ? 'Asking for camera and microphone access...'
            : `Camera and microphone access are needed to record. Camera: ${camPerm.status}, microphone: ${micPerm.status}. Enable both in the system Settings for this app, then come back.`}
        </Text>
      </View>
    );
  }
  return <Capture />;
}

/** Zoom each setup's ghost was drawn for: 1x behind, the widest lens for corner and beside. */
const defaultZoom = (setup: Setup, minZoom: number) => (setup === 'behind' ? 1 : Math.min(1, minZoom));

function Capture() {
  const devices = useCameraDevices();
  const picked = useMemo(() => pickMainDevice(devices), [devices]);
  const device = picked?.device;
  const camera = useRef<CameraRef>(null);
  // The default setup (corner) is drawn for the widest zoom: start there once the camera is known.
  const zoomInitialised = useRef(false);
  useEffect(() => {
    if (!device || zoomInitialised.current) return;
    zoomInitialised.current = true;
    // No ultra-wide lens: the court cannot fit from a corner, so start with the near end cut off at 1x.
    if (device.minZoom >= 1) {
      setNearCutOff(true);
      setZoom(Math.max(device.minZoom, Math.min(device.maxZoom, 1)));
    } else {
      setZoom(defaultZoom('corner', device.minZoom));
    }
  }, [device]);
  const recorder = useRef<Recorder | null>(null);
  const gyro = useGyro();
  const tilt = useTilt();
  const { width: winW, height: winH } = useWindowDimensions();
  const [setup, setSetup] = useState<Setup>('corner');
  const [nearCutOff, setNearCutOff] = useState(false);
  const [zoom, setZoom] = useState(1);
  // Line-up: the 4 markers in preview pixels (null = no court lined up), and whether the
  // user is dragging them right now.
  const [markers, setMarkers] = useState<Point[] | null>(null);
  const [lineUp, setLineUp] = useState(false);
  const [quality, setQuality] = useState<SetupQuality | null>(null);
  const markersRef = useRef<Point[] | null>(null);
  const zoomRef = useRef(1);
  zoomRef.current = zoom;
  const zoomAtStart = useRef(1);
  const [guideOn, setGuideOn] = useState(true);
  const [detailsOn, setDetailsOn] = useState(false);
  const tiltRef = useRef({ rollDeg: 0, pitchDownDeg: 0 });
  tiltRef.current = { rollDeg: tilt.rollDeg, pitchDownDeg: tilt.pitchDownDeg };

  const resolution = useMemo(
    () => (device ? pickVideoResolution(device.getSupportedResolutions('video')) : undefined),
    [device],
  );
  const fps = device ? pickFps(device) : TARGET_FPS;
  const videoOutput = useVideoOutput({
    targetResolution: resolution ?? CommonResolutions.FHD_16_9,
    enableAudio: true,
  });
  const constraints = useMemo<Constraint[]>(
    () => [
      { fps },
      { videoStabilizationMode: 'off' },
      { previewStabilizationMode: 'off' },
      { resolutionBias: videoOutput },
    ],
    [fps, videoOutput],
  );

  const [session, setSession] = useState<CameraSessionConfig>();
  const [codec, setCodec] = useState<string>('not chosen yet');
  const [outputSize, setOutputSize] = useState<string>('unknown');
  const [focusStatus, setFocusStatus] = useState<LockStatus>(NOT_TESTED);
  const [exposureStatus, setExposureStatus] = useState<LockStatus>(NOT_TESTED);
  const [recording, setRecording] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [report, setReport] = useState<string>();
  const [error, setError] = useState<string>();
  const startedAt = useRef(0);
  const timer = useRef<ReturnType<typeof setInterval> | undefined>(undefined);

  // After the session is configured: pick the codec (H.265 if offered, else H.264).
  const started = useRef(false);
  // VisionCamera 5 calls setZoom as soon as the controller exists, before the session runs,
  // and reports "Camera is not active". Ignore that until the session has started, then
  // apply the chosen zoom explicitly.
  const onCameraError = useCallback((e: Error) => {
    if (!started.current && String(e).includes('Camera is not active')) return;
    setError(String(e));
  }, []);
  const onStarted = useCallback(() => {
    started.current = true;
    // An error from before the session ran (e.g. "Camera is disabled" while the phone was
    // locked) is stale once the camera is running.
    setError(undefined);
    const z = zoomRef.current;
    camera.current?.controller?.setZoom(z).catch((e: unknown) => setError(`setZoom(${z}): ${String(e)}`));
  }, []);

  const onConfigured = useCallback(async () => {
    setOutputSize(formatSize(videoOutput.currentResolution));
    let codecs: VideoCodec[] = [];
    try {
      codecs = videoOutput.getSupportedVideoCodecs();
    } catch {
      /* not available */
    }
    if (codecs.length === 0) {
      setCodec(
        Platform.OS === 'android'
          ? 'not controllable (VisionCamera 5 on Android: CameraX picks the codec)'
          : 'unknown (no codec list)',
      );
      return;
    }
    const wanted: VideoCodec = codecs.includes('h265') ? 'h265' : 'h264';
    try {
      await videoOutput.setOutputSettings({ codec: wanted });
      setCodec(`${wanted} (requested; supported: ${codecs.join(', ')})`);
    } catch (e) {
      setCodec(`setOutputSettings failed: ${String(e)}`);
    }
  }, [videoOutput]);

  const focusAndLock = useCallback(
    async (x: number, y: number) => {
      const controller = camera.current?.controller;
      if (!controller || !device) return;
      setFocusStatus('trying...');
      setExposureStatus('trying...');
      // Metering at the point, locked until resetFocus(). Works on iOS and Android.
      const modes: ('AF' | 'AE')[] = [];
      if (device.supportsFocusMetering) modes.push('AF');
      if (device.supportsExposureMetering) modes.push('AE');
      try {
        if (modes.length > 0) {
          await camera.current?.focusTo(
            { x, y },
            { modes, adaptiveness: 'locked', responsiveness: 'snappy', autoResetAfter: null },
          );
        }
        // iOS only in VisionCamera 5: freeze lens position / exposure at the current values.
        if (Platform.OS === 'ios') {
          if (device.supportsFocusLocking) await controller.lockCurrentFocus();
          if (device.supportsExposureLocking) await controller.lockCurrentExposure();
        }
      } catch (e) {
        setError(`focus/exposure lock error: ${String(e)}`);
      }
      // Read back what the controller reports, do not assume.
      const describe = (supportedByDevice: boolean, mode: string, locked: string) =>
        !supportedByDevice
          ? 'not supported by this device'
          : mode === locked
            ? `applied (mode: ${mode})`
            : `NOT applied (mode: ${mode})`;
      setFocusStatus(
        device.supportsFocusMetering || device.supportsFocusLocking
          ? describe(true, controller.focusMode, 'locked')
          : 'not supported by this device',
      );
      setExposureStatus(
        device.supportsExposureMetering || device.supportsExposureLocking
          ? describe(true, controller.exposureMode, 'locked')
          : 'not supported by this device',
      );
    },
    [device],
  );

  const onTap = (e: GestureResponderEvent) => {
    focusAndLock(e.nativeEvent.locationX, e.nativeEvent.locationY);
  };

  const cutOff = nearCutOff && CUTOFF_SETUPS.includes(setup);
  const previewH = Math.min(winH, (winW * 9) / 16);
  const previewW = Math.min(winW, (previewH * 16) / 9);
  // Video size in landscape order; 1920x1080 until the output reports its size.
  const res = videoOutput.currentResolution;
  const videoW = res ? Math.max(res.width, res.height) : 1920;
  const videoH = res ? Math.min(res.width, res.height) : 1080;
  // Markers (preview px) -> court drawing (preview px) and the fit in VIDEO pixels.
  const buildReport = useCallback(
    (filePath: string, durationS: number, maxGyro: number) => {
      const controller = camera.current?.controller;
      const zoomStop = controller?.zoom ?? zoomRef.current;
      const reportWarnings: string[] = [];
      if (Math.abs(zoomStop - zoomAtStart.current) > 0.01)
        reportWarnings.push(
          `zoom changed during recording: ${zoomAtStart.current.toFixed(2)} at start, ${zoomStop.toFixed(2)} at stop`,
        );
      const lensNow = device
        ? physicalLens({
            isVirtualDevice: device.isVirtualDevice,
            deviceType: device.type,
            zoom: zoomStop,
            switchFactors: device.zoomLensSwitchFactors,
            minZoom: controller?.minZoom ?? device.minZoom,
          })
        : 'unknown';
      let distortion: boolean | null = null;
      if (Platform.OS === 'ios') {
        try {
          distortion = controller?.isDistortionCorrectionEnabled ?? null;
        } catch {
          distortion = null;
        }
      }
      const lensInfo: RecordingSidecar['lens'] = {
        zoom: Number(zoomStop.toFixed(3)),
        physical: lensNow,
        switchFactors: device ? [...device.zoomLensSwitchFactors] : [],
        distortionCorrection: distortion,
        device: device ? (device.modelID ?? device.localizedName) : undefined,
      };
      // t = 0 because the camera is fixed before recording starts.
      let calibration: RecordingSidecar['calibration'];
      if (markersRef.current && !lineUp) {
        const points: Partial<Record<KeypointName, Point>> = {};
        MARKER_POINTS[markerSet(cutOff)].forEach((name, i) => {
          const [x, y] = markersRef.current![i] as Point;
          points[name] = [x / previewW, y / previewH];
        });
        calibration = { t: 0, points };
      }
      const qualityInfo: RecordingSidecar['quality'] =
        calibration && quality
          ? {
              overall: quality.overall,
              outputs: quality.outputs.map((o) => ({ key: o.key, rating: o.rating })),
              metrics: quality.metrics.map((m) => ({ key: m.key, value: m.value, rating: m.rating })),
            }
          : undefined;
      const out = {
        timestamp: new Date().toISOString(),
        platform: { os: Platform.OS, version: String(Platform.Version) },
        appVersion: Constants.expoConfig?.version ?? 'unknown',
        requested: {
          lens: 'back, physical wide-angle 1x only',
          video: '1920x1080',
          fps: TARGET_FPS,
          stabilization: 'off',
          codec: 'h265 if available, else h264',
          audio: true,
          zoom: 'neutral (1x)',
          focusExposure: 'locked after tap',
        },
        actual: {
          device: device && {
            id: device.id,
            name: device.localizedName,
            modelID: device.modelID,
            type: device.type,
            isVirtualDevice: device.isVirtualDevice,
            fallbackToVirtual: picked?.fallback ?? false,
            physicalDeviceTypes: device.isVirtualDevice
              ? device.physicalDevices.map((d) => d.type)
              : [device.type],
            focalLength35mm: device.focalLength,
          },
          videoSize: formatSize(videoOutput.currentResolution),
          pickedResolution: formatSize(resolution),
          fps: session?.selectedFPS ?? null,
          videoStabilization: session?.selectedVideoStabilizationMode ?? null,
          previewStabilization: session?.selectedPreviewStabilizationMode ?? null,
          codec,
          zoom: controller?.zoom ?? null,
          zoomRange: controller ? [controller.minZoom, controller.maxZoom] : null,
          focus: { status: focusStatus, mode: controller?.focusMode ?? null, lensPosition: controller?.lensPosition ?? null },
          exposure: {
            status: exposureStatus,
            mode: controller?.exposureMode ?? null,
            iso: controller?.iso ?? null,
            durationS: controller?.exposureDuration ?? null,
          },
        },
        video: { filePath, durationS, maxGyroDegPerS: Number(maxGyro.toFixed(2)), steadyLimitDegPerS: STEADY_MAX_DEG_PER_S },
        setup,
        nearCutOff: cutOff,
        lens: lensInfo,
        calibration,
        quality: qualityInfo,
        warnings: reportWarnings,
        tilt: {
          rollDeg: Number(tiltRef.current.rollDeg.toFixed(2)),
          pitchDownDeg: Number(tiltRef.current.pitchDownDeg.toFixed(2)),
        },
      };
      return JSON.stringify(out, null, 2);
    },
    [device, picked, videoOutput, resolution, session, codec, focusStatus, exposureStatus, setup, cutOff, lineUp, quality, previewW, previewH],
  );

  const saveToLibrary = async (filePath: string) => {
    const perm = await requestPermissionsAsync(true);
    if (!perm.granted) throw new Error('media library permission denied');
    const existing = await Album.get(ALBUM);
    if (existing) {
      await Asset.create(toUri(filePath), existing);
    } else {
      const asset = await Asset.create(toUri(filePath));
      await Album.create(ALBUM, [asset]);
    }
  };

  const onFinished = useCallback(
    async (filePath: string, durationS: number) => {
      const maxGyro = gyro.stopTrackingMax();
      let json = buildReport(filePath, durationS, maxGyro);
      const notes: string[] = [];
      try {
        await saveToLibrary(filePath);
        notes.push(`saved to album "${ALBUM}"`);
      } catch (e) {
        notes.push(`media library save failed: ${String(e)}`);
      }
      try {
        new File(`${toUri(filePath).replace(/\.[^./]+$/, '')}.json`).write(json);
        notes.push('sidecar JSON written next to the video file');
      } catch (e) {
        notes.push(`sidecar write failed: ${String(e)}`);
      }
      json = JSON.stringify({ ...JSON.parse(json), notes }, null, 2);
      setReport(json);
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [buildReport, gyro.stopTrackingMax],
  );

  const start = async () => {
    setError(undefined);
    setReport(undefined);
    try {
      const rec = await videoOutput.createRecorder({});
      recorder.current = rec;
      gyro.resetRecordingMax();
      zoomAtStart.current = camera.current?.controller?.zoom ?? zoomRef.current;
      startedAt.current = Date.now();
      await rec.startRecording(
        (filePath) => {
          const durationS = (Date.now() - startedAt.current) / 1000;
          onFinished(filePath, Number(durationS.toFixed(2)));
        },
        (e) => setError(`recording error: ${String(e)}`),
      );
      await activateKeepAwakeAsync('recording');
      setRecording(true);
      setElapsed(0);
      timer.current = setInterval(() => setElapsed((Date.now() - startedAt.current) / 1000), 250);
    } catch (e) {
      setError(`could not start: ${String(e)}`);
    }
  };

  const stop = async () => {
    clearInterval(timer.current);
    setRecording(false);
    deactivateKeepAwake('recording');
    try {
      await recorder.current?.stopRecording();
    } catch (e) {
      setError(`could not stop: ${String(e)}`);
    }
  };

  useEffect(
    () => () => {
      clearInterval(timer.current);
      deactivateKeepAwake('recording');
    },
    [],
  );

  type Fit = { lines: GhostLine[]; Hvideo: Mat3; error?: undefined } | { error: string; lines?: undefined };
  const fit = useMemo<Fit | null>(() => {
    if (!markers) return null;
    try {
      const set = markerSet(cutOff);
      const Hpreview = markersHomography(set, markers);
      const Hvideo = markersHomography(
        set,
        markers.map(([x, y]) => [x * (videoW / previewW), y * (videoH / previewH)] as Point),
      );
      return { lines: courtLinesFromHomography(Hpreview), Hvideo };
    } catch {
      return { error: 'Markers cross: drag them onto the 4 points named on them' };
    }
  }, [markers, cutOff, videoW, videoH, previewW, previewH]);
  const ghost = useMemo(() => ghostLines(setup, cutOff, previewW, previewH), [setup, cutOff, previewW, previewH]);

  if (!device) {
    return (
      <View style={styles.center}>
        <Text style={styles.text}>
          No back wide-angle (1x) physical camera found among: {devices.map((d) => `${d.localizedName} [${d.type}${d.isVirtualDevice ? ', virtual' : ''}]`).join('; ') || 'none'}
        </Text>
      </View>
    );
  }

  const warnings: string[] = [];
  if (picked?.fallback)
    warnings.push('no separate physical 1x camera listed: using the virtual back camera at zoom 1x (it may switch lenses)');
  if (session && (session.selectedFPS ?? 0) < TARGET_FPS) warnings.push(`60 fps not available (got ${session.selectedFPS ?? 'unknown'} fps)`);
  if (!session && fps < TARGET_FPS) warnings.push(`60 fps not supported by this device (best ${fps})`);
  if (outputSize !== 'unknown' ? !isFullHd(videoOutput.currentResolution) : !isFullHd(resolution)) warnings.push(`1080p not available (got ${outputSize !== 'unknown' ? outputSize : formatSize(resolution)})`);
  if (session && session.selectedVideoStabilizationMode && session.selectedVideoStabilizationMode !== 'off') warnings.push(`stabilization is ${session.selectedVideoStabilizationMode}, not off`);

  const controller = camera.current?.controller;
  const physical = device.isVirtualDevice ? device.physicalDevices.map((d) => d.type).join(', ') : device.type;
  const supportedStab = STABILIZATION_MODES.filter((m) => device.supportsVideoStabilizationMode(m));

  const minZoom = controller?.minZoom ?? device.minZoom;
  const maxZoom = controller?.maxZoom ?? device.maxZoom;
  const switchFactors = device.zoomLensSwitchFactors;
  const lens = physicalLens({
    isVirtualDevice: device.isVirtualDevice,
    deviceType: device.type,
    zoom,
    switchFactors,
    minZoom,
  });
  const lensName = lens === 'ultra-wide' ? 'ultra-wide' : lens === 'main' ? 'main' : 'lens unknown';
  // iOS only: undistort the ultra-wide view. Android has no such control (null in the report).
  const distortionSupported = Platform.OS === 'ios' && device.supportsDistortionCorrection;
  const distortionProp = distortionSupported && lens === 'ultra-wide' ? true : undefined;
  const readDistortion = (): boolean | null => {
    if (Platform.OS !== 'ios') return null;
    try {
      return camera.current?.controller?.isDistortionCorrectionEnabled ?? null;
    } catch {
      return null;
    }
  };
  const fitError = fit?.error ?? null;
  const hasCourt = markers !== null && !lineUp && !fitError;

  const computeQuality = (pts: Point[]) => {
    try {
      const H = markersHomography(markerSet(cutOff), pts.map(([x, y]) => [x * (videoW / previewW), y * (videoH / previewH)] as Point));
      setQuality(
        assessSetup({
          H,
          size: [videoW, videoH],
          setup,
          fps: session?.selectedFPS ?? null,
          lens,
          distortionCorrected: readDistortion(),
          nearCutOff: cutOff,
        }),
      );
    } catch {
      setQuality(null);
    }
  };
  const ghostPx = () => ghostMarkers(setup, cutOff, previewW, previewH);
  const setPts = (pts: Point[] | null) => {
    markersRef.current = pts;
    setMarkers(pts);
  };
  const clearCourt = () => {
    setPts(null);
    setLineUp(false);
    setQuality(null);
  };
  const enterLineUp = () => {
    const pts = markersRef.current ?? ghostPx();
    setPts(pts);
    setLineUp(true);
    computeQuality(pts);
  };
  const resetMarkers = () => {
    const pts = ghostPx();
    setPts(pts);
    computeQuality(pts);
  };
  const moveMarker = (i: number, p: Point) => {
    const cur = markersRef.current;
    if (!cur) return;
    setPts(cur.map((q, j) => (j === i ? p : q)));
  };
  const endDrag = () => {
    if (markersRef.current) computeQuality(markersRef.current);
  };
  const chooseSetup = (next: Setup) => {
    if (next === setup) return;
    setSetup(next);
    // Cut-off ghosts are drawn for 1x.
    setZoom(nearCutOff && CUTOFF_SETUPS.includes(next) ? Math.max(minZoom, Math.min(maxZoom, 1)) : defaultZoom(next, minZoom));
    clearCourt();
  };
  const toggleCutOff = () => {
    const on = !nearCutOff;
    setNearCutOff(on);
    clearCourt();
    setZoom(on ? Math.max(minZoom, Math.min(maxZoom, 1)) : defaultZoom(setup, minZoom));
  };
  const chooseZoom = (z: number) => {
    setZoom(Math.min(maxZoom, Math.max(minZoom, z)));
    clearCourt();
  };
  const framing = {
    steady: gyro.steady,
    gyroAvailable: gyro.available === true,
    rollDeg: tilt.rollDeg,
    pitchDownDeg: tilt.pitchDownDeg,
    motionAvailable: tilt.available === true,
    courtConfirmed: hasCourt,
  };
  const hint = nextHint(framing);
  const checkList = checks(framing);

  return (
    <View style={styles.root}>
      <StatusBar hidden />
      <View style={[styles.previewBox, { width: previewW, height: previewH }]}>
        <Camera
          style={StyleSheet.absoluteFill}
          pointerEvents="none"
          device={device}
          isActive
          outputs={[videoOutput]}
          constraints={constraints}
          zoom={zoom}
          enableDistortionCorrection={distortionProp}
          ref={camera}
          onConfigured={onConfigured}
          onStarted={onStarted}
          onSessionConfigSelected={setSession}
          onError={onCameraError}
        />
        {fit && 'lines' in fit && fit.lines ? (
          <CourtGuide
            width={previewW}
            height={previewH}
            visible
            lines={fit.lines}
            color="#0ff"
            corners={lineUp ? undefined : markers ?? undefined}
          />
        ) : (
          !lineUp && <CourtGuide width={previewW} height={previewH} visible={guideOn} lines={ghost} corners={ghostMarkers(setup, cutOff, previewW, previewH)} />
        )}
        <Pressable style={StyleSheet.absoluteFill} onPress={onTap} />
        {lineUp && markers && (
          <LineUpMarkers
            width={previewW}
            height={previewH}
            labels={markerLabels(setup, cutOff)}
            points={markers}
            onMove={moveMarker}
            onEnd={endDrag}
          />
        )}
        {recording && (
          <Text style={styles.recBadge} pointerEvents="none">
            REC {elapsed.toFixed(1)} s
          </Text>
        )}
      </View>

      <View style={styles.side}>
        <ScrollView style={styles.sideScroll} contentContainerStyle={styles.sideContent}>
          <View style={styles.seg}>
            {SETUPS.map(({ key: k, label }) => (
              <Pressable
                key={k}
                disabled={recording}
                style={[styles.segBtn, setup === k && styles.toggleOn, recording && styles.dim]}
                onPress={() => chooseSetup(k)}
              >
                <Text style={styles.segText} numberOfLines={1} adjustsFontSizeToFit>
                  {label}
                </Text>
              </Pressable>
            ))}
          </View>
          {CUTOFF_SETUPS.includes(setup) && (
            <Pressable
              disabled={recording}
              style={[styles.segBtn, styles.cutOffBtn, nearCutOff && styles.toggleOn, recording && styles.dim]}
              onPress={toggleCutOff}
            >
              <Text style={styles.segText} numberOfLines={1} adjustsFontSizeToFit>
                Near end cut off
              </Text>
            </Pressable>
          )}
          <ZoomControls
            zoom={zoom}
            minZoom={minZoom}
            maxZoom={maxZoom}
            switchFactors={switchFactors}
            lensName={lensName}
            disabled={recording}
            onChange={chooseZoom}
          />
          {error && !detailsOn && <Text style={styles.warn}>{error}</Text>}
          {lineUp ? (
            <QualityPanel
              quality={fitError ? null : quality}
              fitError={fitError}
              onDone={() => !fitError && setLineUp(false)}
              onReset={resetMarkers}
            />
          ) : (
            <>
              <Text style={[styles.hint, hint.ok ? styles.ok : styles.amber]}>{hint.text}</Text>
              {checkList.map((c) => (
                <Text key={c.key} style={[styles.check, c.ok ? styles.ok : styles.amber]}>
                  {c.ok ? '\u2713' : '\u2717'} {c.label}
                </Text>
              ))}
            </>
          )}
          <View style={styles.btnRow}>
            {!lineUp && (
              <Pressable
                disabled={recording}
                style={[styles.toggle, hasCourt && styles.toggleOn, recording && styles.dim]}
                onPress={enterLineUp}
              >
                <Text style={styles.recText}>Line up court</Text>
              </Pressable>
            )}
            <Pressable style={[styles.toggle, guideOn && styles.toggleOn]} onPress={() => setGuideOn((v) => !v)}>
              <Text style={styles.recText}>Guide {guideOn ? 'on' : 'off'}</Text>
            </Pressable>
            <Pressable style={[styles.toggle, detailsOn && styles.toggleOn]} onPress={() => setDetailsOn((v) => !v)}>
              <Text style={styles.recText}>Details</Text>
            </Pressable>
          </View>
        {detailsOn && (
          <View style={styles.panel}>
          <Text style={styles.text}>court model {COURT_WIDTH} × {COURT_LENGTH} m (from @shuttle-stats/shared)</Text>
          {warnings.map((w) => (
            <Text key={w} style={styles.warn}>WARNING: {w}</Text>
          ))}
          {error && <Text style={styles.warn}>{error}</Text>}

          <Text style={styles.h}>Device</Text>
          <Text style={styles.text}>{device.localizedName} (id {device.id})</Text>
          <Text style={styles.text}>type {device.type}, physical: {physical}</Text>
          <Text style={styles.text}>virtual multi-camera: {device.isVirtualDevice ? 'YES' : 'no'}</Text>
          <Text style={styles.text}>zoom min/neutral/max: {(controller?.minZoom ?? device.minZoom).toFixed(2)} / {(controller?.zoom ?? 1).toFixed(2)} / {(controller?.maxZoom ?? device.maxZoom).toFixed(2)}</Text>

          <Text style={styles.text}>lens: {lens}, switch factors [{switchFactors.join(', ')}], distortion correction {Platform.OS === 'ios' ? String(readDistortion()) : 'not available (Android)'}</Text>
          {quality && !fitError && <QualityDetails quality={quality} />}

          <Text style={styles.h}>Format</Text>
          <Text style={styles.text}>video size: {outputSize} (asked {formatSize(resolution)})</Text>
          <Text style={styles.text}>fps: {session?.selectedFPS ?? '...'} (device ranges {device.supportedFPSRanges.map((r) => `${r.min}-${r.max}`).join(', ')})</Text>
          <Text style={styles.text}>stabilization: {session?.selectedVideoStabilizationMode ?? '...'} (device supports: off, {supportedStab.join(', ') || 'no other modes'})</Text>
          <Text style={styles.text}>codec: {codec}</Text>

          <Text style={styles.h}>Locks (tap the preview)</Text>
          <Text style={styles.text}>focus: {focusStatus}</Text>
          <Text style={styles.text}>exposure: {exposureStatus}</Text>

          <Text style={styles.h}>Gyroscope</Text>
          {gyro.available === false ? (
            <Text style={styles.text}>gyroscope not available on this device</Text>
          ) : (
            <Text style={[styles.text, gyro.steady ? styles.ok : styles.warn]}>
              {gyro.rate.toFixed(1)} deg/s, 1 s max {gyro.windowMax.toFixed(1)}: {gyro.steady ? 'STEADY' : 'moving'} (limit {STEADY_MAX_DEG_PER_S} deg/s)
            </Text>
          )}

          <Text style={styles.h}>Tilt</Text>
          {tilt.available === false ? (
            <Text style={styles.text}>motion sensor not available on this device</Text>
          ) : (
            <>
              <Text style={styles.text}>roll {tilt.rollDeg.toFixed(1)} deg, pitch down {tilt.pitchDownDeg.toFixed(1)} deg</Text>
              <Text style={styles.text}>up x {tilt.up.x.toFixed(2)}, y {tilt.up.y.toFixed(2)}, z {tilt.up.z.toFixed(2)} m/s2</Text>
            </>
          )}

          {report && (
            <>
              <Text style={styles.h}>Report</Text>
              <Pressable style={styles.shareBtn} onPress={() => Share.share({ message: report })}>
                <Text style={styles.recText}>Share JSON</Text>
              </Pressable>
              <Text selectable style={styles.mono}>{report}</Text>
            </>
          )}
          </View>
        )}
        </ScrollView>
        <View style={styles.recRow}>
          <Text style={styles.timer}>{recording ? `REC ${elapsed.toFixed(1)} s` : 'ready'}</Text>
          <Pressable style={[styles.recBtn, recording && styles.recBtnOn]} onPress={recording ? stop : start}>
            <Text style={styles.recText}>{recording ? 'Stop' : 'Record'}</Text>
          </Pressable>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, flexDirection: 'row', backgroundColor: '#000' },
  center: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: 24, backgroundColor: '#000' },
  previewBox: { backgroundColor: '#111', overflow: 'hidden' },
  side: { flex: 1, backgroundColor: '#161616', padding: 10 },
  sideScroll: { flex: 1 },
  sideContent: { paddingBottom: 8 },
  seg: { flexDirection: 'row', gap: 6, marginBottom: 2 },
  segBtn: { flex: 1, backgroundColor: '#444', paddingVertical: 8, paddingHorizontal: 2, borderRadius: 6, alignItems: 'center' },
  cutOffBtn: { flex: 0, alignSelf: 'stretch', marginBottom: 2 },
  dim: { opacity: 0.5 },
  hint: { fontSize: 16, fontWeight: '700', marginBottom: 8 },
  amber: { color: '#fb4' },
  check: { fontSize: 14, marginVertical: 1 },
  btnRow: { marginTop: 8, gap: 6 },
  toggle: { backgroundColor: '#444', paddingHorizontal: 12, paddingVertical: 8, borderRadius: 6 },
  toggleOn: { backgroundColor: '#2a6' },
  panel: { marginTop: 8, backgroundColor: '#161616', paddingBottom: 40 },
  h: { color: '#9cf', fontWeight: '700', marginTop: 12, marginBottom: 2 },
  text: { color: '#eee', fontSize: 13, marginVertical: 1 },
  ok: { color: '#6f6' },
  warn: { color: '#fb4', fontSize: 13, marginVertical: 1 },
  mono: { color: '#ccc', fontFamily: Platform.select({ ios: 'Menlo', default: 'monospace' }), fontSize: 11, marginTop: 6 },
  // Record lives in the side column so nothing covers the guide's near baseline.
  recRow: { paddingTop: 8, alignItems: 'center' },
  recBadge: { position: 'absolute', top: 10, left: 10, color: '#fff', backgroundColor: '#c22', paddingHorizontal: 8, paddingVertical: 2, borderRadius: 4, fontWeight: '700' },
  timer: { color: '#fff', marginBottom: 6 },
  recBtn: { backgroundColor: '#c22', paddingHorizontal: 28, paddingVertical: 12, borderRadius: 30 },
  recBtnOn: { backgroundColor: '#555' },
  recText: { color: '#fff', fontWeight: '700' },
  segText: { color: '#fff', fontWeight: '700', fontSize: 13 },
  shareBtn: { backgroundColor: '#2a6', alignSelf: 'flex-start', paddingHorizontal: 16, paddingVertical: 8, borderRadius: 6, marginVertical: 6 },
});
