// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/**
 * @fileoverview Shared 3D stage video-framing and render-session helpers used
 * by both COrigami Studio (`docs/js/stage.js`) and Editor
 * (`docs/editor/js/stage.js`).
 */

import {DEFAULT_BASE_COMPLETE_T, smootherstep} from './schedule.js';

/** Fallback flat bounding radius when no model is loaded. */
const DEFAULT_FLAT_RADIUS = 0.72;
/** Fallback folded bounding radius when no model is loaded. */
const DEFAULT_FOLDED_RADIUS = 0.42;
/** Lower clamp for flat sheet bounding radius. */
const MIN_FLAT_RADIUS = 0.25;
/** Lower clamp for final 3D framing radius. */
const MIN_FINAL_FRAME_RADIUS = 0.16;
/** Lower clamp for camera distance in video frames. */
const MIN_CAMERA_DISTANCE = 0.15;

/** Heroic 16:9 margins for the final 360-degree turntable pose. */
const FINAL_VERT_MARGIN = 1.42;
const FINAL_HORIZ_ASPECT_DIVISOR = 1.56;
const FINAL_HORIZ_MARGIN = 1.34;
const FINAL_R3D_SCALE = 0.74;

/** Framing scales across the flat-sheet and collapsed-base milestones. */
const FLAT_FRAME_SCALE = 0.90;
const BASE_FINAL_MARGIN = 1.05;
const BASE_R3D_MARGIN = 1.28;
const BASE_MIN_FLAT_SCALE = 0.58;

/** Safety margins for mid-shaping gestures along the sampled envelope. */
const LIVE_VERT_MARGIN = 1.32;
const LIVE_HORIZ_ASPECT_DIVISOR = 1.58;
const LIVE_HORIZ_MARGIN = 1.28;

/** Number of envelope samples and 3-tap smoothing passes across [0, 1]. */
const ENVELOPE_SAMPLES = 24;
const ENVELOPE_SMOOTH_PASSES = 3;
const ENVELOPE_SETTLE_T = 0.96;

/** Fallback GPU texture/renderbuffer limit when WebGL parameters are absent. */
const FALLBACK_MAX_TEXTURE_DIM = 4096;

/**
 * Computes a smooth 16:9 widescreen bounding-radius envelope across the fold
 * so video export frames the flat sheet, collapsed base, mid-shaping limbs,
 * and 360-degree turntable spin cleanly without camera pumping.
 *
 * @param {{
 *   three: !Object,
 *   folder: ?Object,
 *   hero: {azimuth: number, elevation: number},
 *   flatPose: !Object,
 *   foldedPose: !Object,
 *   savedProgress: number,
 *   baseCompleteT: (number|undefined),
 * }} stageCtx
 * @param {boolean} staged
 * @return {{
 *   flatRadius: number,
 *   foldedRadius: number,
 *   radiusAt: function(number, boolean=): number,
 * }}
 */
export function computeStageVideoEnvelope(stageCtx, staged) {
  const {
    three: THREE,
    folder,
    hero,
    flatPose,
    foldedPose,
    savedProgress,
    baseCompleteT = DEFAULT_BASE_COMPLETE_T,
  } = stageCtx;

  if (!folder) {
    return {
      flatRadius: DEFAULT_FLAT_RADIUS,
      foldedRadius: DEFAULT_FOLDED_RADIUS,
      radiusAt: () => DEFAULT_FLAT_RADIUS,
    };
  }

  const box = new THREE.Box3();
  const point = new THREE.Vector3();
  const pose = new THREE.Quaternion();
  const elevRad = THREE.MathUtils.degToRad(Math.abs(hero.elevation));
  const cosE = Math.cos(elevRad);
  const sinE = Math.sin(elevRad);

  const measureAt = (p) => {
    const positions = folder.positionsAt(p, staged);
    const ease = folder.standupProgress(p, staged);
    pose.slerpQuaternions(flatPose, foldedPose, ease);
    box.makeEmpty();
    for (let i = 0; i < positions.length; i += 3) {
      box.expandByPoint(point.fromArray(positions, i).applyQuaternion(pose));
    }
    const center = box.getCenter(new THREE.Vector3());
    let r3d = 0;
    let rXZ = 0;
    for (let i = 0; i < positions.length; i += 3) {
      point.fromArray(positions, i).applyQuaternion(pose);
      r3d = Math.max(r3d, point.distanceTo(center));
      rXZ = Math.max(rXZ, Math.hypot(point.x - center.x, point.z - center.z));
    }
    const halfH = 0.5 * (box.max.y - box.min.y);
    return {r3d, rXZ, halfH};
  };

  const flat = measureAt(0);
  const flatRadius = Math.max(MIN_FLAT_RADIUS, flat.r3d);
  const baseT = staged ? baseCompleteT : 0.5;
  const base = measureAt(baseT);
  const finalM = measureAt(1);

  const finalHalfV = finalM.halfH * cosE + finalM.rXZ * sinE;
  const finalFrameRadius = Math.max(
      MIN_FINAL_FRAME_RADIUS,
      finalHalfV * FINAL_VERT_MARGIN,
      (finalM.rXZ / FINAL_HORIZ_ASPECT_DIVISOR) * FINAL_HORIZ_MARGIN,
      finalM.r3d * FINAL_R3D_SCALE);

  const flatFrameRadius = flatRadius * FLAT_FRAME_SCALE;
  const baseFrameRadius = Math.max(
      finalFrameRadius * BASE_FINAL_MARGIN,
      base.r3d * BASE_R3D_MARGIN,
      flatRadius * BASE_MIN_FLAT_SCALE);

  const stageRadii = new Float64Array(ENVELOPE_SAMPLES + 1);
  for (let k = 0; k <= ENVELOPE_SAMPLES; k++) {
    const p = k / ENVELOPE_SAMPLES;
    const m = measureAt(p);
    const s1 = smootherstep(p / Math.max(0.05, baseT));
    const s2 = p <= baseT ? 0 : smootherstep((p - baseT) / Math.max(0.05, 1 - baseT));
    const baseCurve = p <= baseT ?
        (1 - s1) * flatFrameRadius + s1 * baseFrameRadius :
        (1 - s2) * baseFrameRadius + s2 * finalFrameRadius;
    const liveSafe = Math.max(
        (m.halfH * cosE + m.rXZ * sinE) * LIVE_VERT_MARGIN,
        (m.rXZ / LIVE_HORIZ_ASPECT_DIVISOR) * LIVE_HORIZ_MARGIN);
    stageRadii[k] = p >= ENVELOPE_SETTLE_T ?
        finalFrameRadius :
        Math.max(baseCurve, liveSafe);
  }
  for (let pass = 0; pass < ENVELOPE_SMOOTH_PASSES; pass++) {
    const prev = Float64Array.from(stageRadii);
    for (let k = 1; k < ENVELOPE_SAMPLES; k++) {
      stageRadii[k] = 0.25 * prev[k - 1] + 0.5 * prev[k] + 0.25 * prev[k + 1];
    }
    stageRadii[ENVELOPE_SAMPLES] = finalFrameRadius;
  }

  folder.positionsAt(savedProgress, staged);

  return {
    flatRadius,
    foldedRadius: finalFrameRadius,
    radiusAt(progress, isSpin = false) {
      if (isSpin || progress >= 0.999) return finalFrameRadius;
      const x = Math.max(0, Math.min(1, progress)) * ENVELOPE_SAMPLES;
      const idx = Math.min(ENVELOPE_SAMPLES - 1, Math.floor(x));
      const frac = x - idx;
      return stageRadii[idx] * (1 - frac) + stageRadii[idx + 1] * frac;
    },
  };
}

/**
 * Switches a Three.js stage into fixed-resolution video render mode, capping
 * the backing WebGL framebuffer if `width` or `height` exceeds the GPU's
 * renderbuffer or texture size limits while preserving output aspect ratio.
 *
 * @param {{
 *   renderer: !Object,
 *   camera: !Object,
 *   controls: !Object,
 *   width: number,
 *   height: number,
 * }} params
 */
export function beginStageVideoSession({
  renderer,
  camera,
  controls,
  width,
  height,
}) {
  controls.enabled = false;
  renderer.domElement.parentElement?.classList.add('recording');
  const gl = renderer.getContext?.();
  const maxDim = Math.min(
      gl?.getParameter?.(gl.MAX_RENDERBUFFER_SIZE) || FALLBACK_MAX_TEXTURE_DIM,
      gl?.getParameter?.(gl.MAX_TEXTURE_SIZE) || FALLBACK_MAX_TEXTURE_DIM);
  const scale = Math.min(1, maxDim / Math.max(1, width, height));
  const renderW = Math.max(1, Math.round(width * scale));
  const renderH = Math.max(1, Math.round(height * scale));
  renderer.setPixelRatio(1);
  renderer.setSize(renderW, renderH, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}

/**
 * Renders a single video frame at `(progress, azimuth, elevation, radius)`.
 *
 * @param {{
 *   three: !Object,
 *   renderer: !Object,
 *   scene: !Object,
 *   camera: !Object,
 *   controls: !Object,
 *   fieldOfViewDeg: number,
 *   setFold: function(number, boolean): ?Object,
 *   placePins: function(): void,
 * }} stageCtx
 * @param {{
 *   progress: number,
 *   staged: boolean,
 *   azimuthDeg: number,
 *   elevationDeg: number,
 *   radius: number,
 *   verticalOffsetFrac: (number|undefined),
 * }} frameParams
 * @return {{canvas: !HTMLCanvasElement, state: ?Object}}
 */
export function renderStageVideoFrame(stageCtx, frameParams) {
  const {
    three: THREE,
    renderer,
    scene,
    camera,
    controls,
    fieldOfViewDeg,
    setFold,
    placePins,
  } = stageCtx;
  const {
    progress,
    staged,
    azimuthDeg,
    elevationDeg,
    radius,
    verticalOffsetFrac = 0,
  } = frameParams;

  const state = setFold(progress, staged);
  const azimuth = THREE.MathUtils.degToRad(azimuthDeg);
  const elevation = THREE.MathUtils.degToRad(elevationDeg);
  const halfAngle = THREE.MathUtils.degToRad(fieldOfViewDeg / 2);
  const narrowHalfAngle =
      Math.atan(Math.tan(halfAngle) * Math.min(1, camera.aspect));
  const distance =
      Math.max(MIN_CAMERA_DISTANCE, radius / Math.sin(narrowHalfAngle));
  const lookTarget = controls.target.clone();
  if (verticalOffsetFrac) {
    // Shift lookAt slightly down so the model sits centered above the bottom
    // caption pill.
    const frustumHeight = 2 * distance * Math.tan(halfAngle);
    lookTarget.y -= verticalOffsetFrac * frustumHeight;
  }
  camera.position
      .set(
          Math.cos(elevation) * Math.sin(azimuth),
          Math.sin(elevation),
          Math.cos(elevation) * Math.cos(azimuth))
      .multiplyScalar(distance)
      .add(lookTarget);
  camera.lookAt(lookTarget);
  renderer.render(scene, camera);
  placePins();
  return {canvas: renderer.domElement, state};
}

/**
 * Exits video render mode and restores the interactive viewport state.
 *
 * @param {{
 *   renderer: !Object,
 *   camera: !Object,
 *   controls: !Object,
 *   setFold: function(number, boolean): ?Object,
 *   resize: function(): void,
 * }} stageCtx
 * @param {?Object} savedState State captured by `captureState()`.
 */
export function endStageVideoSession(stageCtx, savedState) {
  const {renderer, camera, controls, setFold, resize} = stageCtx;
  controls.enabled = true;
  renderer.domElement.parentElement?.classList.remove('recording');
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  resize();
  if (savedState) {
    setFold(savedState.progress, true);
    controls.target.copy(savedState.target);
    camera.position.copy(savedState.position);
    controls.autoRotate = savedState.autoRotate;
    controls.update();
  }
}
