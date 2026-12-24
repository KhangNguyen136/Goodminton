# mobile

Phone recording app for shuttle-stats (Expo dev build, React Native). Right now it is one screen: a **capture spike**. It applies the capture settings the CV pipeline depends on, records a clip, and reports what the phone actually did. See docs/history/PLAN.md, "Mobile recording app".

## What the spike checks

- Back camera, main 1x wide-angle lens only (never ultra-wide, never a virtual multi-camera device that can switch lenses).
- Zoom at neutral (1x).
- 1920x1080 at 60 fps; a warning shows when the phone gives less.
- Video stabilization off.
- H.265 if the phone offers it, else H.264. VisionCamera 5 can only choose the codec on iOS; on Android the screen says so.
- Tap the preview: focus and exposure are metered there and locked. Each setting shows one of: applied, NOT applied (with the mode read back), or not supported by this device. Nothing is faked: the status is read back from the camera.
- Gyroscope: live rotation rate and a steady flag (steady = max over the last second below `STEADY_MAX_DEG_PER_S`, 2 deg/s, in `src/useGyro.ts`). The max during recording goes into the report.
- Record with audio, screen kept awake, saved to the "shuttle-stats" album, JSON report on screen (Share button, and `<video name>.json` next to the video file).
- `@shuttle-stats/shared` resolves in Metro (the court model line).

## Frame the court

The screen is the court framing guide on top of the spike. The preview is cropped to exactly the 16:9 of the recorded video, so the overlay matches the recorded frame. The side column (scrolls; Record stays pinned at the bottom) has:

- **Setup**: "Behind" (default, zoom 1x) or "Beside" (camera beside the court on the right_doubles side, level with the net; zoom goes to the minimum). The white ghost court (`src/framing.ts`, `GHOST_CORNERS_BEHIND` / `GHOST_CORNERS_BESIDE`) follows the setup. Switching setup clears a lined-up court.
- **Zoom**: quick buttons (minimum zoom, 1x, lens switch points up to 2x) and "-" / "+" in steps of 0.05, from the phone's minimum (0.67x on a Pixel 6) to 1x (up to 2x allowed). The label shows the zoom and the physical lens (`physicalLens`; on Android the ultra-wide below 1x is an assumption, as Android reports no switch points). Zoom and setup are locked while recording; a change of zoom clears a lined-up court. On iOS, distortion correction is turned on when the ultra-wide lens is in use and the device supports it (`enableDistortionCorrection` on the Camera, read back from `controller.isDistortionCorrectionEnabled`); on Android it is not available (`null` in the report).
- One hint at a time (the first failing check) and a checklist: Steady (gyroscope max over the last second below `STEADY_MAX_DEG_PER_S`, 2 deg/s), Level (roll within `MAX_ROLL_DEG`, 2 deg), Camera angle (pitch down between `PITCH_MIN_DEG` 3 and `PITCH_MAX_DEG` 35 degrees), Court lined up (a court exists from "Line up court"). A check whose sensor is missing is skipped.
- **Line up court**: four cyan markers start on the ghost corners (labels per setup, `CORNER_LABELS`). Drag each onto the matching real court corner. The full court model is drawn back from the markers in cyan (homography fitted to the markers, converted to video pixels by `x * videoW / previewW`). If the markers cross, the screen says so and shows no quality. When a drag ends, `assessSetup` rates the setup: an overall word (Good / Fair / Poor), the three outputs (rallies, hits & score; player positions & distance; shuttle speed & height) and up to 3 numbered suggestions. "Done" keeps the court (shown in cyan instead of the ghost); "Reset" puts the markers back on the ghost. "Details" lists every metric under "Setup quality". The thresholds are first estimates (`QUALITY_THRESHOLDS` in `packages/shared/src/quality.ts`), to be tuned on recorded footage.
- "Guide on/off" hides the ghost; "Details" shows the capture diagnostics, including a Tilt section (roll, pitch, raw up vector). Roll and pitch come from `expo-sensors` DeviceMotion (`useTilt.ts`). `ROLL_SIGN` in `src/framing.ts` must be confirmed on a device: it only flips whether the hint says clockwise or counterclockwise.

At record stop the report (and the `<video>.json` sidecar) also gets `setup`, `lens` (zoom, physical lens, switch factors, distortion correction, device), `calibration` (the 4 corners normalised 0..1 to the video frame, `t: 0`, only when lined up), `quality` (overall, outputs, metrics) and `warnings` (e.g. zoom changed during recording), typed as `RecordingSidecar` in `packages/shared`. Tilt at record stop is written as `tilt`. Tests: `npm test` (`src/framing.test.ts`).

## Run on a real device

The iOS simulator has no camera. Use a phone. From the repo root run `npm install` once, then in `mobile/`:

- Android: enable USB debugging, then `npx expo run:android --device`. Needs `ANDROID_HOME=$HOME/Library/Android/sdk` and a JDK 17 to 21 for Gradle (Android Studio's bundled JDK works).
- iOS: needs Xcode 16.1 or newer (React Native 0.88). Run `npx expo prebuild`, open `ios/*.xcworkspace` once and pick a signing team under Signing & Capabilities, then `npx expo run:ios --device`.

`android/` and `ios/` are generated (Continuous Native Generation) and git-ignored. Change native settings in `app.json`, then `npx expo prebuild --clean`.

Other commands: `npm run typecheck`, `npx expo-doctor`.

## What to look at in the report

- `actual.device`: `isVirtualDevice` should be false and `physicalDeviceTypes` `["wide-angle"]`. If `fallbackToVirtual` is true, the phone lists no separate 1x camera (common on Android): the spike used the virtual back camera at zoom 1x, which may switch lenses. Then we need a native module to pin the physical lens.
- `actual.videoSize`, `actual.fps`: 1920x1080 (or 1080x1920 style order) at 60.
- `actual.videoStabilization`: `off`.
- `actual.codec`, `actual.focus`, `actual.exposure`: compare with `requested`.
- `video.maxGyroDegPerS`: how much the phone moved while recording (on a tripod it should stay near 0).

## Check the clip on the computer

Get the video off the phone (AirDrop or Photos on iOS, USB or Google Photos on Android), then:

```
ffprobe -v error -show_entries stream=codec_name,width,height,avg_frame_rate,r_frame_rate -of compact VIDEO
```

and from `cv/`:

```
uv run python -m cli m1 VIDEO --t 5
```

ffprobe is the truth for codec, size and frame rate; the report is what the app asked for and what the camera API said.

## CI

- Every push and PR runs `.github/workflows/ci.yml` (typecheck, vitest, expo-doctor, Python parity test, ruff).
- The "Mobile build" workflow builds an Android APK (arm64 only). Find it under Actions -> Mobile build -> the run -> Artifacts -> `shuttle-stats-android-apk` (kept 14 days).
- Install: unzip, then `adb install -r app-release.apk`, or open the file on the phone with "install unknown apps" allowed.
- It is a release build signed with the debug key: fine for testing, never for the store.
- iOS compile check (no signing, simulator SDK) runs only on demand: Actions -> Mobile build -> Run workflow -> tick `ios`.
