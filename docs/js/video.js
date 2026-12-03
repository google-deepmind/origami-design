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
 * @fileoverview Client-side high-resolution (720p / 1080p / 1440p / 4K)
 * deterministic folding & 360-degree turntable video exporter.
 *
 * Uses WebCodecs `VideoEncoder` (High Profile H.264 + `AvcMp4Muxer`) to render
 * and encode exact 60 fps constant-frame-rate fast-start `.mp4` movies without
 * real-time frame drops, bitrate ramp-up blur, or H.264 Level 3.0 baseline
 * artifacts. Falls back cleanly to high-bitrate High-Profile/VP9 `MediaRecorder`
 * on browsers without WebCodecs.
 */

import {AvcMp4Muxer} from './mp4_muxer.js';
import {DEFAULT_BASE_COMPLETE_T, DEFAULT_SHAPING_START_T, DEFAULT_STANDUP_START_T, smootherstep, unwarpFoldingTime, warpFoldingTime, warpScheduleProgress} from './schedule.js';

/** Default export resolution ID when none is chosen or saved. */
export const DEFAULT_VIDEO_RESOLUTION_ID = '1080p';

/**
 * Output resolution profiles selectable in the Studio and Editor UIs.
 *
 * Uses native WebGL MSAA at each target resolution for fast, crisp 60 fps
 * deterministic WebCodecs encoding.
 */
export const VIDEO_RESOLUTIONS = [
  {
    id: '720p',
    label: '720p HD (60 fps)',
    shortLabel: '720p',
    width: 1280,
    height: 720,
    fps: 60,
    bitrate: 12_000_000,
    codecs: ['avc1.640020', 'avc1.4D4020', 'avc1.42E020'],
  },
  {
    id: '1080p',
    label: '1080p Full HD (60 fps)',
    shortLabel: '1080p',
    width: 1920,
    height: 1080,
    fps: 60,
    bitrate: 24_000_000,
    codecs: ['avc1.64002A', 'avc1.4D402A', 'avc1.42E02A'],
  },
  {
    id: '1440p',
    label: '1440p QHD (60 fps)',
    shortLabel: '1440p',
    width: 2560,
    height: 1440,
    fps: 60,
    bitrate: 40_000_000,
    codecs: ['avc1.640033', 'avc1.4D4033', 'avc1.42E033'],
  },
  {
    id: '4k',
    label: '4K UHD (60 fps)',
    shortLabel: '4K',
    width: 3840,
    height: 2160,
    fps: 60,
    bitrate: 60_000_000,
    codecs: [
      'avc1.640034', 'avc1.640033', 'avc1.4D4034', 'avc1.4D4033',
      'avc1.42E034', 'avc1.42E033',
    ],
  },
];

/**
 * Ordered `MediaRecorder` fallback candidates (used only when WebCodecs
 * `VideoEncoder` is unavailable). Prefers High/Main Profile Level 4.2+ MP4 and
 * VP9 WebM before legacy Baseline profiles.
 */
const MIME_CANDIDATES = [
  {mimeType: 'video/mp4;codecs=avc1.64002A', ext: 'mp4'},
  {mimeType: 'video/mp4;codecs=avc1.4D402A', ext: 'mp4'},
  {mimeType: 'video/mp4;codecs=avc1.42E02A', ext: 'mp4'},
  {mimeType: 'video/webm;codecs=vp9', ext: 'webm'},
  {mimeType: 'video/mp4;codecs=avc1', ext: 'mp4'},
  {mimeType: 'video/mp4', ext: 'mp4'},
  {mimeType: 'video/webm;codecs=vp8', ext: 'webm'},
  {mimeType: 'video/webm', ext: 'webm'},
];

/** Act badge colors matching `style.css`. */
const ACT_COLORS = {
  I: '#2563eb',
  II: '#0d9488',
  III: '#d97706',
  IV: '#9333ea',
  SPIN: '#b83a2d',
};

/** Available camera & folding presets for exported videos. */
export const VIDEO_PRESETS = [
  {
    id: 'guided',
    label: 'Guided fold + 360°',
    description:
        'Tabletop view for flat-base collapse, smooth glide into hero angle for 3D shaping, then one 360° showcase rotation.',
  },
  {
    id: 'hero',
    label: 'Hero fold + 360°',
    description:
        'One full fold in the fixed hero camera angle followed by one 360° showcase rotation.',
  },
  {
    id: 'fold',
    label: 'Fold only',
    description:
        'Multi-stage fold from flat crease pattern to finished 3D pose without turntable.',
  },
  {
    id: 'spin',
    label: '360° spin only',
    description: 'Seamless 360° showcase rotation at the current fold state.',
  },
];

/**
 * Looks up a resolution profile by ID (defaulting to `1080p`).
 *
 * @param {string=} resolutionId
 * @return {!Object}
 */
export function getVideoResolution(resolutionId = DEFAULT_VIDEO_RESOLUTION_ID) {
  return VIDEO_RESOLUTIONS.find((r) => r.id === resolutionId) ??
      VIDEO_RESOLUTIONS.find((r) => r.id === DEFAULT_VIDEO_RESOLUTION_ID) ??
      VIDEO_RESOLUTIONS[0];
}

/**
 * Picks the best supported video export backend / format in the current
 * browser (`webcodecs` MP4 when supported, otherwise `MediaRecorder`).
 *
 * @return {?{mimeType: string, ext: string, engine: (string|undefined)}}
 */
export function pickSupportedVideoFormat() {
  if (typeof VideoEncoder !== 'undefined' &&
      typeof VideoFrame !== 'undefined') {
    return {
      mimeType: 'video/mp4;codecs=avc1.64002A',
      ext: 'mp4',
      engine: 'webcodecs',
    };
  }
  if (typeof MediaRecorder === 'undefined') return null;
  for (const candidate of MIME_CANDIDATES) {
    if (MediaRecorder.isTypeSupported(candidate.mimeType)) {
      return {...candidate, engine: 'mediarecorder'};
    }
  }
  return {mimeType: '', ext: 'webm', engine: 'mediarecorder'};
}

/**
 * Picks the best `MediaRecorder` MIME type supported by the current browser.
 *
 * @return {?{mimeType: string, ext: string}}
 */
function pickMediaRecorderFormat() {
  if (typeof MediaRecorder === 'undefined') return null;
  for (const candidate of MIME_CANDIDATES) {
    if (MediaRecorder.isTypeSupported(candidate.mimeType)) {
      return candidate;
    }
  }
  return {mimeType: '', ext: 'webm'};
}

/**
 * Evaluates normalized fold progress, camera orbit, and HUD caption at
 * `elapsedSec` for the chosen preset.
 *
 * @param {string} presetId One of `'guided'`, `'hero'`, `'fold'`, `'spin'`.
 * @param {number} elapsedSec Elapsed video time in seconds.
 * @param {{
 *   staged: boolean,
 *   baseCompleteT: number,
 *   shapingStartT: number,
 *   standupStartT: number,
 *   s2TimeMap: (?Float64Array|?Array<number>|undefined),
 *   heroAzimuth: number,
 *   heroElevation: number,
 *   initialFold: number,
 * }} cfg Choreography parameters.
 * @return {{
 *   done: boolean,
 *   totalSec: number,
 *   fold: number,
 *   azimuth: number,
 *   elevation: number,
 *   isSpin: boolean,
 *   spinDeg: number,
 *   spinFrac: number,
 * }}
 */
export function evaluateVideoTimeline(presetId, elapsedSec, cfg) {
  const {
    staged,
    baseCompleteT,
    shapingStartT,
    standupStartT,
    s2TimeMap = null,
    heroAzimuth,
    heroElevation,
    initialFold,
  } = cfg;

  if (presetId === 'spin') {
    const totalSec = 6.5;
    const u = Math.max(0, Math.min(1, elapsedSec / totalSec));
    const eased = smootherstep(u);
    return {
      done: elapsedSec >= totalSec,
      totalSec,
      fold: initialFold,
      azimuth: heroAzimuth + 360 * eased,
      elevation: heroElevation + 5 * Math.sin(Math.PI * eased),
      isSpin: true,
      spinDeg: Math.round(360 * eased),
      spinFrac: eased,
    };
  }

  const holdFlatSec = 0.7;
  const foldTotalSec = staged ? 13.0 : 6.4;
  const hasBaseDwell = staged && baseCompleteT > 0.05 && baseCompleteT < 0.92;
  const uAtBase = hasBaseDwell ?
      unwarpFoldingTime(baseCompleteT, baseCompleteT, shapingStartT) :
      0;
  const s1Sec = hasBaseDwell ? foldTotalSec * uAtBase : foldTotalSec;
  const holdBaseSec = hasBaseDwell ? 0.75 : 0;
  const s2Sec = hasBaseDwell ? foldTotalSec * (1 - uAtBase) : 0;
  const holdHeroSec = presetId === 'fold' ? 1.0 : 0.7;
  const spinSec = presetId === 'fold' ? 0 : 6.0;
  const holdEndSec = presetId === 'fold' ? 0 : 0.5;

  const t1 = holdFlatSec;
  const t2 = t1 + s1Sec;
  const t3 = t2 + holdBaseSec;
  const t4 = t3 + s2Sec;
  const t5 = t4 + holdHeroSec;
  const t6 = t5 + spinSec;
  const totalSec = t6 + holdEndSec;

  const t = Math.max(0, Math.min(totalSec, elapsedSec));
  let fold = 1;
  let isSpin = false;
  let spinDeg = 0;
  let spinFrac = 0;

  const mapClockToFold = (uClock) => staged ?
      warpFoldingTime(uClock, baseCompleteT, shapingStartT) :
      0.5 - 0.5 * Math.cos(Math.PI * Math.max(0, Math.min(1, uClock)));

  if (t < t1) {
    fold = 0;
  } else if (t < t2) {
    const frac = (t - t1) / Math.max(s1Sec, 1e-6);
    const uClock = hasBaseDwell ? frac * uAtBase : frac;
    fold = mapClockToFold(uClock);
  } else if (t < t3) {
    fold = baseCompleteT;
  } else if (t < t4) {
    const frac = (t - t3) / Math.max(s2Sec, 1e-6);
    const uClock = uAtBase + frac * (1 - uAtBase);
    fold = mapClockToFold(uClock);
  } else {
    fold = 1;
  }

  let azimuth = heroAzimuth;
  let elevation = heroElevation;

  if (presetId !== 'hero') {
    // Tabletop overview during flat-sheet & Act-I/II base collapse so creases
    // are clearly visible rather than viewed edge-on, gliding smoothly into the
    // exact hero camera as the model stands upright in 3D.
    const tableElev = Math.max(44, heroElevation + 24);
    const midBaseElev = Math.max(28, heroElevation + 10);
    const pivotT = Math.max(shapingStartT, standupStartT || shapingStartT);
    const warpedFold = (staged && s2TimeMap) ?
        warpScheduleProgress({baseCompleteT, shapingStartT, s2TimeMap}, fold) :
        fold;
    if (warpedFold <= pivotT) {
      const e1 = smootherstep(warpedFold / Math.max(pivotT, 1e-4));
      azimuth = (heroAzimuth - 16) * (1 - e1) + (heroAzimuth - 5) * e1;
      elevation = tableElev * (1 - e1) + midBaseElev * e1;
    } else if (t < t4) {
      const settleEnd = Math.min(0.95, pivotT + 0.65 * (1 - pivotT));
      const e2 = smootherstep(
          (warpedFold - pivotT) / Math.max(settleEnd - pivotT, 1e-4));
      azimuth = (heroAzimuth - 5) * (1 - e2) + heroAzimuth * e2;
      elevation = midBaseElev * (1 - e2) + heroElevation * e2;
    }
  }

  if (spinSec > 0 && t >= t5 && t < t6) {
    const uSpin = (t - t5) / spinSec;
    const easedSpin = smootherstep(uSpin);
    azimuth = heroAzimuth + 360 * easedSpin;
    elevation = heroElevation + 5 * Math.sin(Math.PI * easedSpin);
    isSpin = true;
    spinDeg = Math.round(360 * easedSpin);
    spinFrac = easedSpin;
  }

  return {
    done: elapsedSec >= totalSec,
    totalSec,
    fold,
    azimuth,
    elevation,
    isSpin,
    spinDeg,
    spinFrac,
  };
}

/**
 * Draws a rounded rectangle path on `ctx`.
 *
 * @param {!CanvasRenderingContext2D} ctx
 * @param {number} x
 * @param {number} y
 * @param {number} w
 * @param {number} h
 * @param {number} r
 */
function roundRectPath(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

/**
 * Renders a pre-baked, subtly dithered studio radial backdrop canvas so smooth
 * 8-bit gradients remain completely free of concentric H.264 banding rings.
 *
 * @param {number} width
 * @param {number} height
 * @param {boolean} dark
 * @return {!HTMLCanvasElement}
 */
export function buildStudioBackdropCanvas(width, height, dark) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', {alpha: false});

  // Slightly richer warm gallery linen gradient in light mode gives crisp
  // separation for light/cream washi paper at t=0% while preserving the studio
  // aesthetic.
  const grad = ctx.createRadialGradient(
      width * 0.5, height * 0.36, Math.round(width * 0.03),
      width * 0.5, height * 0.52, width * 0.72);
  if (dark) {
    grad.addColorStop(0, '#292e38');
    grad.addColorStop(0.55, '#1d2129');
    grad.addColorStop(1, '#121419');
  } else {
    grad.addColorStop(0, '#f5f1e8');
    grad.addColorStop(0.55, '#ebe5d8');
    grad.addColorStop(1, '#dad1c2');
  }
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Subtle +/- 0.5 LSB deterministic triangular-like dithering breaks up
  // 8-bit radial gradient contour bands without adding visible grain.
  const img = ctx.getImageData(0, 0, width, height);
  const data = img.data;
  let state = 0x9e3779b9;
  for (let i = 0; i < data.length; i += 4) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const d = ((state >>> 24) / 255) - 0.5;
    const delta = d > 0.25 ? 1 : (d < -0.25 ? -1 : 0);
    if (delta !== 0) {
      data[i] = Math.max(0, Math.min(255, data[i] + delta));
      data[i + 1] = Math.max(0, Math.min(255, data[i + 1] + delta));
      data[i + 2] = Math.max(0, Math.min(255, data[i + 2] + delta));
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

/**
 * Infers a consistent Act badge key and label even across brief inter-phase
 * transition gaps so the HUD pill never flashes back to a generic blue badge.
 *
 * @param {?Object} schedule
 * @param {?Object} lastState
 * @param {!Object} step
 * @return {{badgeKey: string, badgeText: string, stageLabel: string}}
 */
function resolveHudStageInfo(schedule, lastState, step) {
  if (step.isSpin) {
    return {
      badgeKey: 'SPIN',
      badgeText: '360°',
      stageLabel: `Showcase Turntable · ${step.spinDeg}°`,
    };
  }
  let badgeKey = 'I';
  let badgeText = 'FOLD';
  let stageLabel = lastState?.label ?? 'Sculpted 3D Origami';
  if (schedule && lastState) {
    const idx = lastState.activePhaseIndex ?? -1;
    const ph = idx >= 0 ? schedule.phases[idx] : null;
    const warpedFold = lastState.warpedT ?? step.fold;
    if (ph?.act) {
      badgeKey = ph.act;
      badgeText = `Act ${ph.act}`;
    } else if (warpedFold <= 0.002) {
      badgeKey = 'I';
      badgeText = 'Flat';
    } else if (
        schedule.baseCompleteT < 0.95 &&
        Math.abs(warpedFold - schedule.baseCompleteT) <= 0.02) {
      badgeKey = 'I';
      badgeText = 'Base';
    } else if (warpedFold >= 0.996) {
      badgeKey = 'IV';
      badgeText = '3D';
    } else if (schedule.phases?.length) {
      // Find the nearest preceding or surrounding phase so inter-phase gaps
      // stay anchored to their actual Act color and title.
      let nearest = null;
      let bestDist = Infinity;
      for (const cand of schedule.phases) {
        const dist = warpedFold < cand.tStart ?
            cand.tStart - warpedFold :
            (warpedFold > cand.tEnd ? warpedFold - cand.tEnd : 0);
        if (dist < bestDist) {
          bestDist = dist;
          nearest = cand;
        }
      }
      if (nearest?.act) {
        badgeKey = nearest.act;
        badgeText = `Act ${nearest.act}`;
        if (stageLabel.startsWith('Acts II–IV') && nearest.label) {
          stageLabel = nearest.label;
        }
      }
    }
    stageLabel = stageLabel.replace(/^Act\s+[IVX]+(?:\.\d+)?\s*·\s*/i, '');
  }
  return {badgeKey, badgeText, stageLabel};
}

/**
 * Composites the rendered WebGL frame onto the output video canvas with the
 * pre-baked studio backdrop and resolution-scaled stage-caption HUD.
 *
 * @param {!CanvasRenderingContext2D} ctx
 * @param {!HTMLCanvasElement} backdropCanvas
 * @param {!HTMLCanvasElement} webglCanvas
 * @param {{
 *   width: number,
 *   height: number,
 *   dark: boolean,
 *   includeCaptions: boolean,
 *   title: string,
 *   subtitle: string,
 *   schedule: ?Object,
 *   lastState: ?Object,
 *   step: !Object,
 * }} hud
 */
export function compositeVideoFrame(ctx, backdropCanvas, webglCanvas, hud) {
  const {
    width: w,
    height: h,
    dark,
    includeCaptions,
    title,
    subtitle,
    schedule,
    lastState,
    step,
  } = hud;
  const s = h / 1080;

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(backdropCanvas, 0, 0, w, h);
  ctx.drawImage(webglCanvas, 0, 0, w, h);

  if (!includeCaptions) return;

  const textMain = dark ? '#f2f4f7' : '#1f2328';
  const textMuted = dark ? '#98a2b3' : '#5f6775';
  const cardBg = dark ? 'rgba(20, 22, 26, 0.84)' : 'rgba(255, 255, 255, 0.88)';
  const cardLine = dark ? 'rgba(255, 255, 255, 0.14)' : 'rgba(31, 35, 40, 0.12)';

  ctx.save();
  ctx.font = `700 ${Math.round(34 * s)}px system-ui, -apple-system, sans-serif`;
  ctx.fillStyle = textMain;
  ctx.textBaseline = 'alphabetic';
  ctx.fillText(title, 48 * s, 64 * s);
  if (subtitle) {
    ctx.font = `400 ${Math.round(20 * s)}px system-ui, -apple-system, sans-serif`;
    ctx.fillStyle = textMuted;
    ctx.fillText(subtitle, 48 * s, 94 * s);
  }

  const {badgeKey, badgeText, stageLabel} =
      resolveHudStageInfo(schedule, lastState, step);

  const pctText = step.isSpin ? '100%' : `${Math.round(100 * step.fold)}%`;
  const pillW = Math.min(880 * s, w - 96 * s);
  const pillH = 60 * s;
  const pillX = (w - pillW) / 2;
  const pillY = h - pillH - 32 * s;

  ctx.shadowColor = dark ? 'rgba(0, 0, 0, 0.35)' : 'rgba(31, 35, 40, 0.08)';
  ctx.shadowBlur = 18 * s;
  ctx.shadowOffsetY = 4 * s;
  roundRectPath(ctx, pillX, pillY, pillW, pillH, 15 * s);
  ctx.fillStyle = cardBg;
  ctx.fill();
  ctx.shadowColor = 'transparent';
  ctx.shadowBlur = 0;
  ctx.shadowOffsetY = 0;
  ctx.lineWidth = Math.max(1, 1.5 * s);
  ctx.strokeStyle = cardLine;
  ctx.stroke();

  // Act badge.
  ctx.font = `700 ${Math.round(16 * s)}px system-ui, -apple-system, sans-serif`;
  const badgePadX = 12 * s;
  const badgeTextW = ctx.measureText(badgeText).width;
  const badgeW = Math.max(60 * s, badgeTextW + 2 * badgePadX);
  const badgeH = 28 * s;
  const badgeX = pillX + 16 * s;
  const badgeY = pillY + 11 * s;
  roundRectPath(ctx, badgeX, badgeY, badgeW, badgeH, 7 * s);
  ctx.fillStyle = ACT_COLORS[badgeKey] ?? ACT_COLORS.I;
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.textBaseline = 'middle';
  ctx.fillText(
      badgeText, badgeX + (badgeW - badgeTextW) / 2, badgeY + badgeH / 2 + 0.5 * s);

  // Stage label & right-aligned percentage.
  ctx.font = `600 ${Math.round(19 * s)}px system-ui, -apple-system, sans-serif`;
  ctx.fillStyle = textMain;
  const labelX = badgeX + badgeW + 14 * s;
  ctx.fillText(stageLabel, labelX, badgeY + badgeH / 2 + 0.5 * s);

  ctx.font = `600 ${Math.round(18 * s)}px system-ui, -apple-system, sans-serif`;
  ctx.fillStyle = textMuted;
  const pctW = ctx.measureText(pctText).width;
  ctx.fillText(pctText, pillX + pillW - 18 * s - pctW, badgeY + badgeH / 2 + 0.5 * s);

  // Thin segmented progress bar along bottom inside pill.
  const barX = pillX + 16 * s;
  const barY = pillY + pillH - 9 * s;
  const barW = pillW - 32 * s;
  const barH = 4 * s;
  roundRectPath(ctx, barX, barY, barW, barH, 2 * s);
  ctx.fillStyle = dark ? 'rgba(255, 255, 255, 0.12)' : 'rgba(0, 0, 0, 0.09)';
  ctx.fill();

  const fillFrac = step.isSpin ? 1 : Math.max(0, Math.min(1, step.fold));
  if (fillFrac > 0.002) {
    roundRectPath(ctx, barX, barY, Math.max(6 * s, barW * fillFrac), barH, 2 * s);
    ctx.fillStyle = ACT_COLORS[badgeKey] ?? '#b83a2d';
    ctx.fill();
  }
  ctx.restore();
}

/**
 * Collects supported WebCodecs H.264 `VideoEncoderConfig` candidates for
 * `resolution` in fallback order (hardware-preferred first, then browser
 * default and software-preferred) so runtime hardware-encoder failures retry
 * cleanly without aborting export.
 *
 * @param {!Object} resolution Entry from `VIDEO_RESOLUTIONS`.
 * @return {!Promise<!Array<!Object>>}
 */
async function pickWebCodecsConfigs(resolution) {
  if (typeof VideoEncoder === 'undefined' ||
      typeof VideoFrame === 'undefined') {
    return [];
  }
  const configs = [];
  const seen = new Set();
  for (const hardwareAcceleration of
       ['prefer-hardware', 'no-preference', 'prefer-software']) {
    for (const codec of resolution.codecs) {
      const config = {
        codec,
        width: resolution.width,
        height: resolution.height,
        bitrate: resolution.bitrate,
        framerate: resolution.fps,
        bitrateMode: 'variable',
        latencyMode: 'quality',
        hardwareAcceleration,
        avc: {format: 'avc'},
      };
      try {
        const support = await VideoEncoder.isConfigSupported(config);
        if (support?.supported) {
          const resolved = support.config ?? config;
          const key =
              `${resolved.codec}|${resolved.hardwareAcceleration ?? ''}`;
          if (!seen.has(key)) {
            seen.add(key);
            configs.push(resolved);
          }
          break;
        }
      } catch {
        // Try next codec / acceleration preference.
      }
    }
  }
  return configs;
}

/**
 * Encodes a deterministic, constant-frame-rate high-resolution MP4 using
 * WebCodecs `VideoEncoder` + `AvcMp4Muxer`.
 *
 * @param {!Object} params
 * @return {!Promise<?{blob: !Blob, ext: string, filename: string}>}
 */
async function recordViaWebCodecs(params) {
  const {
    encoderConfig,
    resolution,
    stage,
    envelope,
    compCanvas,
    ctx,
    backdropCanvas,
    presetId,
    staged,
    includeCaptions,
    dark,
    title,
    subtitle,
    schedule,
    cfg,
    safeSlug,
    signal,
    onProgress,
  } = params;

  const {width, height, fps} = resolution;
  const totalSec = evaluateVideoTimeline(presetId, 0, cfg).totalSec;
  const totalFrames = Math.max(2, Math.round(totalSec * fps) + 1);
  const frameDurationUs = Math.round(1_000_000 / fps);
  const keyFrameInterval = Math.max(1, Math.round(fps * 2));
  const muxer = new AvcMp4Muxer({width, height, fps});

  let encoderError = null;
  const encoder = new VideoEncoder({
    output(chunk, metadata) {
      try {
        const data = new Uint8Array(chunk.byteLength);
        chunk.copyTo(data);
        muxer.addSample(data, {
          isKey: chunk.type === 'key',
          timestampUs: chunk.timestamp,
          durationUs: chunk.duration ?? frameDurationUs,
          description: metadata?.decoderConfig?.description ?? null,
        });
      } catch (err) {
        encoderError = err instanceof Error ? err : new Error(String(err));
      }
    },
    error(err) {
      encoderError = err instanceof Error ? err : new Error(String(err));
    },
  });

  const closeEncoder = () => {
    if (encoder.state !== 'closed') {
      try {
        encoder.close();
      } catch {
        // Ignore close errors after abort or encoder error.
      }
    }
  };
  const onAbort = () => {
    closeEncoder();
  };
  signal.addEventListener('abort', onAbort, {once: true});

  const yieldToUi = () => new Promise((resolve) => setTimeout(resolve, 0));

  try {
    if (signal.aborted) return null;
    encoder.configure(encoderConfig);

    let lastUiYieldMs = performance.now();
    for (let i = 0; i < totalFrames; i++) {
      if (signal.aborted) return null;
      if (encoderError) throw encoderError;

      // Throttle queue depth so 4K frames never accumulate unbounded memory.
      while (encoder.encodeQueueSize >= 8) {
        if (signal.aborted) return null;
        if (encoderError) throw encoderError;
        await yieldToUi();
      }

      const elapsedSec = Math.min(totalSec, i / fps);
      const step = evaluateVideoTimeline(presetId, elapsedSec, cfg);
      const radius = envelope.radiusAt(step.fold, step.isSpin);
      const rendered = stage.renderVideoFrame({
        progress: step.fold,
        staged,
        azimuthDeg: step.azimuth,
        elevationDeg: step.elevation,
        radius,
        verticalOffsetFrac: includeCaptions ? 0.055 : 0,
      });
      compositeVideoFrame(ctx, backdropCanvas, rendered.canvas, {
        width,
        height,
        dark,
        includeCaptions,
        title,
        subtitle,
        schedule,
        lastState: rendered.state,
        step,
      });

      const timestampUs = Math.round((i * 1_000_000) / fps);
      const frame = new VideoFrame(compCanvas, {
        timestamp: timestampUs,
        duration: frameDurationUs,
      });
      try {
        if (signal.aborted) return null;
        encoder.encode(frame, {keyFrame: i % keyFrameInterval === 0});
      } finally {
        frame.close();
      }

      const nowMs = performance.now();
      if (i === 0 || i === totalFrames - 1 || nowMs - lastUiYieldMs >= 40) {
        onProgress((i + 1) / totalFrames, step.fold, rendered.state);
        lastUiYieldMs = nowMs;
        await yieldToUi();
      }
    }

    if (signal.aborted) return null;
    try {
      await encoder.flush();
    } catch (err) {
      if (signal.aborted) return null;
      throw err;
    }
    if (encoderError) throw encoderError;
  } finally {
    signal.removeEventListener('abort', onAbort);
    closeEncoder();
  }

  if (signal.aborted) return null;
  const mp4Parts = muxer.finalizeParts();
  return {
    blob: new Blob(mp4Parts, {type: 'video/mp4'}),
    ext: 'mp4',
    filename: `${safeSlug}-${presetId}-${resolution.shortLabel}.mp4`,
  };
}

/**
 * Fallback real-time `MediaRecorder` exporter when WebCodecs is unavailable.
 *
 * @param {!Object} params
 * @return {!Promise<?{blob: !Blob, ext: string, filename: string}>}
 */
async function recordViaMediaRecorder(params) {
  const {
    resolution,
    stage,
    envelope,
    compCanvas,
    ctx,
    backdropCanvas,
    presetId,
    staged,
    includeCaptions,
    dark,
    title,
    subtitle,
    schedule,
    cfg,
    safeSlug,
    signal,
    onProgress,
  } = params;

  const format = pickMediaRecorderFormat();
  if (!format) {
    throw new Error('Video recording is not supported in this browser.');
  }

  const {width, height, fps, bitrate} = resolution;
  const manualFrames = typeof CanvasCaptureMediaStreamTrack !== 'undefined' &&
      typeof CanvasCaptureMediaStreamTrack.prototype?.requestFrame ===
          'function';
  const stream = compCanvas.captureStream(manualFrames ? 0 : fps);
  const videoTrack = stream.getVideoTracks()[0];
  const recorderOptions = {videoBitsPerSecond: bitrate};
  if (format.mimeType) recorderOptions.mimeType = format.mimeType;
  const recorder = new MediaRecorder(stream, recorderOptions);

  const chunks = [];
  recorder.addEventListener('dataavailable', (event) => {
    if (event.data && event.data.size > 0) chunks.push(event.data);
  });

  const stopped = new Promise((resolve, reject) => {
    recorder.addEventListener('stop', resolve, {once: true});
    recorder.addEventListener(
        'error', (e) => reject(e.error ?? new Error('MediaRecorder failed.')),
        {once: true});
  });

  let hiddenError = null;
  let finishLoop = null;
  let rafId = 0;
  const onVisibilityChange = () => {
    if (document.visibilityState === 'hidden' && !hiddenError) {
      hiddenError = new Error(
          'Video recording aborted because the tab became hidden.');
      cancelAnimationFrame(rafId);
      finishLoop?.();
    }
  };
  const onAbort = () => {
    cancelAnimationFrame(rafId);
    finishLoop?.();
  };
  document.addEventListener('visibilitychange', onVisibilityChange);
  signal.addEventListener('abort', onAbort, {once: true});

  try {
    const firstStep = evaluateVideoTimeline(presetId, 0, cfg);
    const firstRadius = envelope.radiusAt(firstStep.fold, firstStep.isSpin);
    const firstRender = stage.renderVideoFrame({
      progress: firstStep.fold,
      staged,
      azimuthDeg: firstStep.azimuth,
      elevationDeg: firstStep.elevation,
      radius: firstRadius,
      verticalOffsetFrac: includeCaptions ? 0.055 : 0,
    });
    compositeVideoFrame(ctx, backdropCanvas, firstRender.canvas, {
      width,
      height,
      dark,
      includeCaptions,
      title,
      subtitle,
      schedule,
      lastState: firstRender.state,
      step: firstStep,
    });

    recorder.start(250);
    if (manualFrames && videoTrack) videoTrack.requestFrame();
    let startMs = null;

    await new Promise((resolve) => {
      finishLoop = resolve;
      if (signal.aborted || hiddenError) {
        resolve();
        return;
      }
      const tick = (nowMs) => {
        if (signal.aborted || hiddenError) {
          resolve();
          return;
        }
        if (startMs === null) startMs = nowMs;
        const elapsedSec = Math.max(0, (nowMs - startMs) / 1000);
        const step = evaluateVideoTimeline(presetId, elapsedSec, cfg);
        const radius = envelope.radiusAt(step.fold, step.isSpin);
        const rendered = stage.renderVideoFrame({
          progress: step.fold,
          staged,
          azimuthDeg: step.azimuth,
          elevationDeg: step.elevation,
          radius,
          verticalOffsetFrac: includeCaptions ? 0.055 : 0,
        });
        compositeVideoFrame(ctx, backdropCanvas, rendered.canvas, {
          width,
          height,
          dark,
          includeCaptions,
          title,
          subtitle,
          schedule,
          lastState: rendered.state,
          step,
        });
        if (manualFrames && videoTrack) {
          videoTrack.requestFrame();
        }
        onProgress(
            Math.max(0, Math.min(1, elapsedSec / step.totalSec)), step.fold,
            rendered.state);
        if (step.done) {
          resolve();
          return;
        }
        rafId = requestAnimationFrame(tick);
      };
      rafId = requestAnimationFrame(tick);
    });

    if (recorder.state !== 'inactive') recorder.stop();
    await stopped;
  } finally {
    cancelAnimationFrame(rafId);
    signal.removeEventListener('abort', onAbort);
    document.removeEventListener('visibilitychange', onVisibilityChange);
    for (const track of stream.getTracks()) track.stop();
  }

  if (hiddenError) throw hiddenError;
  if (signal.aborted) return null;
  const mimeType = recorder.mimeType || format.mimeType || 'video/webm';
  const ext = mimeType.includes('mp4') ? 'mp4' : format.ext;
  return {
    blob: new Blob(chunks, {type: mimeType}),
    ext,
    filename: `${safeSlug}-${presetId}-${resolution.shortLabel}.${ext}`,
  };
}

/**
 * Records a high-resolution folding & showcase video of the active model on
 * `stage` and resolves to a downloadable `{blob, ext, filename}` object (or
 * `null` if cancelled).
 *
 * @param {{
 *   stage: !Object,
 *   presetId: string,
 *   resolutionId: (string|undefined),
 *   staged: boolean,
 *   includeCaptions: boolean,
 *   dark: boolean,
 *   title: string,
 *   subtitle: string,
 *   slug: string,
 *   schedule: ?Object,
 *   initialFold: number,
 *   signal: !AbortSignal,
 *   onProgress: function(number, number, ?Object): void,
 * }} options
 * @return {!Promise<?{blob: !Blob, ext: string, filename: string}>}
 */
export async function recordFoldingVideo(options) {
  if (!pickSupportedVideoFormat()) {
    throw new Error('Video capture is not supported in this browser.');
  }

  const {
    stage,
    presetId,
    resolutionId = '1080p',
    staged,
    includeCaptions,
    dark,
    title,
    subtitle,
    slug,
    schedule,
    initialFold,
    signal,
    onProgress,
  } = options;

  const resolution = getVideoResolution(resolutionId);
  const {width, height} = resolution;
  const savedState = stage.captureState();
  const envelope = stage.computeVideoEnvelope(staged);
  const hero = stage.hero;

  const compCanvas = document.createElement('canvas');
  compCanvas.width = width;
  compCanvas.height = height;
  const ctx = compCanvas.getContext('2d', {alpha: false});
  const backdropCanvas = buildStudioBackdropCanvas(width, height, dark);

  const cfg = {
    staged,
    baseCompleteT: schedule?.baseCompleteT ?? DEFAULT_BASE_COMPLETE_T,
    shapingStartT: schedule?.shapingStartT ?? DEFAULT_SHAPING_START_T,
    standupStartT: schedule?.standupStartT ?? DEFAULT_STANDUP_START_T,
    s2TimeMap: schedule?.s2TimeMap ?? null,
    heroAzimuth: hero.azimuth,
    heroElevation: hero.elevation,
    initialFold,
  };

  const safeSlug =
      (slug || title || 'origami').toLowerCase().replace(/[^a-z0-9]+/g, '-');

  stage.beginVideoSession(width, height);

  try {
    const encoderConfigs = await pickWebCodecsConfigs(resolution);
    const sharedParams = {
      resolution,
      stage,
      envelope,
      compCanvas,
      ctx,
      backdropCanvas,
      presetId,
      staged,
      includeCaptions,
      dark,
      title,
      subtitle,
      schedule,
      cfg,
      safeSlug,
      signal,
      onProgress,
    };
    let lastWebCodecsError = null;
    for (const encoderConfig of encoderConfigs) {
      if (signal.aborted) return null;
      try {
        return await recordViaWebCodecs({...sharedParams, encoderConfig});
      } catch (err) {
        if (signal.aborted) return null;
        lastWebCodecsError = err;
      }
    }
    if (pickMediaRecorderFormat()) {
      return await recordViaMediaRecorder(sharedParams);
    }
    if (lastWebCodecsError) throw lastWebCodecsError;
    throw new Error('Video recording is not supported in this browser.');
  } finally {
    stage.endVideoSession(savedState);
  }
}
