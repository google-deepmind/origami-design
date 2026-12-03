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
 * @fileoverview Minimal, zero-dependency ISO-BMFF MP4 muxer for H.264 (AVC)
 * elementary streams produced by WebCodecs `VideoEncoder` (`avc` format).
 *
 * Writes fast-start (`ftyp` + `moov` + `mdat`) single-chunk MP4 files with
 * BT.709 `colr` color metadata, exact per-sample durations (`stts`), and
 * sync-sample tables (`stss`), requiring strictly increasing sample timestamps
 * (no `ctts` B-frame reordering) and payloads within the 32-bit MP4 box limit.
 * Callers can use `finalizeParts()` to build a `Blob` without copying samples.
 *
 * Free of DOM dependencies so it can be unit-tested directly under Node.
 */

const TEXT_ENCODER = new TextEncoder();

/**
 * Concatenates a sequence of `Uint8Array` chunks into a single `Uint8Array`.
 *
 * @param {!Array<!Uint8Array>} parts
 * @return {!Uint8Array}
 */
function concatBytes(parts) {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.byteLength;
  }
  return out;
}

/**
 * Builds a 4-byte ASCII FourCC `Uint8Array`.
 *
 * @param {string} str Four-character ASCII box type.
 * @return {!Uint8Array}
 */
function fourcc(str) {
  return TEXT_ENCODER.encode(str);
}

/**
 * Writes an unsigned 16-bit big-endian integer.
 *
 * @param {number} v
 * @return {!Uint8Array}
 */
function u16(v) {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setUint16(0, v >>> 0, false);
  return b;
}

/**
 * Writes an unsigned 32-bit big-endian integer.
 *
 * @param {number} v
 * @return {!Uint8Array}
 */
function u32(v) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, v >>> 0, false);
  return b;
}

/**
 * Wraps `payload` parts in an ISO-BMFF box `[size(4), type(4), ...payload]`.
 *
 * @param {string} type Four-character ASCII box name.
 * @param {...!Uint8Array} parts
 * @return {!Uint8Array}
 */
function box(type, ...parts) {
  let size = 8;
  for (const p of parts) size += p.byteLength;
  return concatBytes([u32(size), fourcc(type), ...parts]);
}

/**
 * Wraps `payload` parts in a FullBox `[size(4), type(4), version(1), flags(3)]`.
 *
 * @param {string} type Four-character ASCII box name.
 * @param {number} version
 * @param {number} flags 24-bit flags integer.
 * @param {...!Uint8Array} parts
 * @return {!Uint8Array}
 */
function fullBox(type, version, flags, ...parts) {
  const vf = new Uint8Array(4);
  vf[0] = version & 0xff;
  vf[1] = (flags >>> 16) & 0xff;
  vf[2] = (flags >>> 8) & 0xff;
  vf[3] = flags & 0xff;
  return box(type, vf, ...parts);
}

/**
 * Identity 3x3 display transformation matrix in ISO-BMFF 16.16 / 2.30 fixed point.
 *
 * @return {!Uint8Array}
 */
function identityMatrix() {
  return concatBytes([
    u32(0x00010000), u32(0), u32(0),
    u32(0), u32(0x00010000), u32(0),
    u32(0), u32(0), u32(0x40000000),
  ]);
}

/**
 * Extracts raw `avcC` configuration record bytes from a WebCodecs
 * `VideoDecoderConfig.description` (handling either raw `avcC` body bytes or a
 * full `avcC` box if wrapped).
 *
 * @param {!ArrayBuffer|!ArrayBufferView} description
 * @return {!Uint8Array}
 */
function normalizeAvcCBody(description) {
  const bytes = description instanceof Uint8Array ?
      description :
      ArrayBuffer.isView(description) ?
      new Uint8Array(
          description.buffer, description.byteOffset, description.byteLength) :
      new Uint8Array(description);
  if (bytes.byteLength >= 8 &&
      bytes[4] === 0x61 && bytes[5] === 0x76 &&
      bytes[6] === 0x63 && bytes[7] === 0x43) {
    return bytes.subarray(8);
  }
  return bytes;
}

/**
 * Builds the `stts` (time-to-sample) box using run-length encoding.
 *
 * @param {!Array<number>} durations Sample durations in media timescale ticks.
 * @return {!Uint8Array}
 */
function buildStts(durations) {
  const runs = [];
  for (const d of durations) {
    const tick = Math.max(1, Math.round(d));
    if (runs.length > 0 && runs[runs.length - 1].delta === tick) {
      runs[runs.length - 1].count++;
    } else {
      runs.push({count: 1, delta: tick});
    }
  }
  const body = new Uint8Array(4 + runs.length * 8);
  const view = new DataView(body.buffer);
  view.setUint32(0, runs.length, false);
  for (let i = 0; i < runs.length; i++) {
    view.setUint32(4 + i * 8, runs[i].count, false);
    view.setUint32(8 + i * 8, runs[i].delta, false);
  }
  return fullBox('stts', 0, 0, body);
}

/**
 * Builds the `stss` (sync / keyframe sample numbers, 1-indexed) box.
 *
 * @param {!Array<number>} keyIndices 1-based indices of keyframe samples.
 * @return {!Uint8Array}
 */
function buildStss(keyIndices) {
  const body = new Uint8Array(4 + keyIndices.length * 4);
  const view = new DataView(body.buffer);
  view.setUint32(0, keyIndices.length, false);
  for (let i = 0; i < keyIndices.length; i++) {
    view.setUint32(4 + i * 4, keyIndices[i], false);
  }
  return fullBox('stss', 0, 0, body);
}

/**
 * Builds the `stsz` (per-sample byte size) box.
 *
 * @param {!Array<number>} sizes Byte length of each encoded sample.
 * @return {!Uint8Array}
 */
function buildStsz(sizes) {
  const body = new Uint8Array(8 + sizes.length * 4);
  const view = new DataView(body.buffer);
  view.setUint32(0, 0, false);  // Variable sample size.
  view.setUint32(4, sizes.length, false);
  for (let i = 0; i < sizes.length; i++) {
    view.setUint32(8 + i * 4, sizes[i], false);
  }
  return fullBox('stsz', 0, 0, body);
}

/**
 * Builds the `moov` container given a target `mdat` payload start byte offset.
 *
 * @param {{
 *   width: number,
 *   height: number,
 *   timescale: number,
 *   totalDuration: number,
 *   avcCBody: !Uint8Array,
 *   durations: !Array<number>,
 *   keyIndices: !Array<number>,
 *   sizes: !Array<number>,
 *   mdatDataOffset: number,
 * }} params
 * @return {!Uint8Array}
 */
function buildMoov(params) {
  const {
    width,
    height,
    timescale,
    totalDuration,
    avcCBody,
    durations,
    keyIndices,
    sizes,
    mdatDataOffset,
  } = params;

  const sampleCount = sizes.length;

  // `mvhd` (version 0, 100 bytes payload).
  const mvhd = fullBox(
      'mvhd', 0, 0,
      u32(0),  // creation_time
      u32(0),  // modification_time
      u32(timescale),
      u32(totalDuration),
      u32(0x00010000),  // rate 1.0
      u16(0x0100),      // volume 1.0
      new Uint8Array(10),
      identityMatrix(),
      new Uint8Array(24),
      u32(2),  // next_track_ID
  );

  // `tkhd` (version 0, flags = 0x000003: track_enabled | track_in_movie).
  const tkhd = fullBox(
      'tkhd', 0, 0x000003,
      u32(0),  // creation_time
      u32(0),  // modification_time
      u32(1),  // track_ID
      u32(0),  // reserved
      u32(totalDuration),
      new Uint8Array(8),
      u16(0),  // layer
      u16(0),  // alternate_group
      u16(0),  // volume (0 for video)
      u16(0),  // reserved
      identityMatrix(),
      u32((width & 0xffff) << 16),
      u32((height & 0xffff) << 16),
  );

  // `mdhd` (version 0).
  const mdhd = fullBox(
      'mdhd', 0, 0,
      u32(0),
      u32(0),
      u32(timescale),
      u32(totalDuration),
      u16(0x55c4),  // language: 'und'
      u16(0),
  );

  // `hdlr` (vide).
  const handlerName = TEXT_ENCODER.encode('COrigami VideoHandler\0');
  const hdlr = fullBox(
      'hdlr', 0, 0,
      u32(0),
      fourcc('vide'),
      new Uint8Array(12),
      handlerName,
  );

  // `vmhd` (flags = 1 per ISO 14496-12).
  const vmhd = fullBox('vmhd', 0, 1, new Uint8Array(8));

  // `dinf` -> `dref` -> `url ` (self-contained media flag = 1).
  const urlBox = fullBox('url ', 0, 1);
  const dref = fullBox('dref', 0, 0, u32(1), urlBox);
  const dinf = box('dinf', dref);

  // `avc1` VisualSampleEntry + `avcC` + `pasp` (1:1) + `colr` (BT.709).
  const compressorName = new Uint8Array(32);
  const avcCBox = box('avcC', avcCBody);
  const paspBox = box('pasp', u32(1), u32(1));
  // nclx: primaries=1 (BT.709), transfer=1 (BT.709), matrix=1 (BT.709),
  // full_range_flag=0 (standard TV range expected by WebCodecs H.264).
  const colrBox = box(
      'colr', fourcc('nclx'), u16(1), u16(1), u16(1), new Uint8Array([0]));
  const avc1 = box(
      'avc1',
      new Uint8Array(6),  // reserved
      u16(1),             // data_reference_index
      new Uint8Array(16), // pre_defined + reserved
      u16(width),
      u16(height),
      u32(0x00480000),    // horizresolution = 72 dpi
      u32(0x00480000),    // vertresolution = 72 dpi
      u32(0),             // reserved
      u16(1),             // frame_count
      compressorName,
      u16(0x0018),        // depth = 24-bit color
      u16(0xffff),        // pre_defined = -1
      avcCBox,
      paspBox,
      colrBox,
  );
  const stsd = fullBox('stsd', 0, 0, u32(1), avc1);

  const stts = buildStts(durations);
  const stss = buildStss(keyIndices);

  // Single contiguous chunk holding all samples in `mdat`.
  const stsc = fullBox(
      'stsc', 0, 0,
      u32(1),            // entry_count
      u32(1),            // first_chunk
      u32(sampleCount),  // samples_per_chunk
      u32(1),            // sample_description_index
  );
  const stsz = buildStsz(sizes);
  const stco = fullBox('stco', 0, 0, u32(1), u32(mdatDataOffset));

  const stbl = box('stbl', stsd, stts, stss, stsc, stsz, stco);
  const minf = box('minf', vmhd, dinf, stbl);
  const mdia = box('mdia', mdhd, hdlr, minf);
  const trak = box('trak', tkhd, mdia);
  return box('moov', mvhd, trak);
}

/**
 * Streaming in-memory MP4 muxer for single-track AVC video streams.
 */
export class AvcMp4Muxer {
  /**
   * @param {{
   *   width: number,
   *   height: number,
   *   fps: number,
   *   timescale: (number|undefined),
   * }} config
   */
  constructor({width, height, fps, timescale = 60000}) {
    /** @private @const {number} */
    this._width = width;
    /** @private @const {number} */
    this._height = height;
    /** @private @const {number} */
    this._fps = fps;
    /** @private @const {number} */
    this._timescale = timescale;
    /** @private {?Uint8Array} */
    this._avcCBody = null;
    /** @private @const {!Array<!Uint8Array>} */
    this._samples = [];
    /** @private @const {!Array<number>} */
    this._timestampsUs = [];
    /** @private @const {!Array<number>} */
    this._durationsUs = [];
    /** @private @const {!Array<number>} */
    this._keyIndices = [];
  }

  /**
   * Appends one encoded H.264 sample (in AVCC length-prefixed NAL format).
   *
   * @param {!Uint8Array} data Encoded sample bytes.
   * @param {{
   *   isKey: boolean,
   *   timestampUs: number,
   *   durationUs: (number|undefined),
   *   description: (!ArrayBuffer|!ArrayBufferView|null|undefined),
   * }} meta
   */
  addSample(data, meta) {
    if (this._timestampsUs.length > 0) {
      const prevTs = this._timestampsUs[this._timestampsUs.length - 1];
      if (!(meta.timestampUs > prevTs)) {
        throw new Error(
            `Non-increasing sample timestamp (${meta.timestampUs} <= ` +
            `${prevTs}); reordered frames without ctts are not supported.`);
      }
    }
    if (meta.description && !this._avcCBody) {
      this._avcCBody = normalizeAvcCBody(meta.description);
    }
    this._samples.push(data);
    this._timestampsUs.push(meta.timestampUs);
    this._durationsUs.push(
        meta.durationUs ?? Math.round(1_000_000 / this._fps));
    if (meta.isKey) {
      this._keyIndices.push(this._samples.length);
    }
  }

  /**
   * Finalizes the fast-start MP4 file (`ftyp` + `moov` + `mdat`) and returns
   * its ordered `Uint8Array` parts (`[ftyp, moov, mdatHeader, ...samples]`)
   * without copying sample buffers.
   *
   * @return {!Array<!Uint8Array>}
   */
  finalizeParts() {
    if (this._samples.length === 0) {
      throw new Error('Cannot finalize MP4 with zero video samples.');
    }
    if (!this._avcCBody || this._avcCBody.byteLength < 7) {
      throw new Error(
          'Missing H.264 AVC decoder configuration record (avcC).');
    }

    const ftyp = box(
        'ftyp',
        fourcc('isom'),
        u32(0x00000200),
        fourcc('isom'),
        fourcc('iso2'),
        fourcc('avc1'),
        fourcc('mp41'),
    );

    const n = this._samples.length;
    const scale = this._timescale / 1_000_000;
    const defaultTick = Math.max(1, Math.round(this._timescale / this._fps));
    const durations = new Array(n);
    let totalDuration = 0;
    for (let i = 0; i < n; i++) {
      let tick;
      if (i + 1 < n) {
        const dtUs = this._timestampsUs[i + 1] - this._timestampsUs[i];
        if (!(dtUs > 0)) {
          throw new Error(
              `Non-increasing sample timestamps at index ${i + 1} (` +
              `${this._timestampsUs[i + 1]} <= ${this._timestampsUs[i]}).`);
        }
        tick = Math.max(1, Math.round(dtUs * scale));
      } else {
        tick = this._durationsUs[i] > 0 ?
            Math.max(1, Math.round(this._durationsUs[i] * scale)) :
            defaultTick;
      }
      durations[i] = tick;
      totalDuration += tick;
    }

    const sizes = this._samples.map((s) => s.byteLength);
    let payloadBytes = 0;
    for (const s of sizes) payloadBytes += s;
    if (payloadBytes + 8 > 0xffffffff) {
      throw new Error('MP4 mdat payload exceeds 32-bit box size limit.');
    }

    const keyIndices = this._keyIndices.length > 0 ? this._keyIndices : [1];

    // First pass computes exact `moov` size so `stco` can point directly at
    // `ftyp.byteLength + moov.byteLength + 8` (fast-start MP4).
    const baseParams = {
      width: this._width,
      height: this._height,
      timescale: this._timescale,
      totalDuration,
      avcCBody: this._avcCBody,
      durations,
      keyIndices,
      sizes,
    };
    const probeMoov = buildMoov({...baseParams, mdatDataOffset: 0});
    const mdatDataOffset = ftyp.byteLength + probeMoov.byteLength + 8;
    if (mdatDataOffset > 0xffffffff) {
      throw new Error('MP4 chunk offset exceeds 32-bit stco limit.');
    }
    const moov = buildMoov({...baseParams, mdatDataOffset});
    const mdatHeader = concatBytes([u32(payloadBytes + 8), fourcc('mdat')]);

    return [ftyp, moov, mdatHeader, ...this._samples];
  }

  /**
   * Finalizes the fast-start MP4 file (`ftyp` + `moov` + `mdat`) and returns
   * a single concatenated `Uint8Array`.
   *
   * @return {!Uint8Array}
   */
  finalize() {
    return concatBytes(this.finalizeParts());
  }
}
