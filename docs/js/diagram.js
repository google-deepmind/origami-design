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
 * @fileoverview Draws crease patterns, packings and stick figures as SVG.
 *
 * Everything is built with DOM calls and explicit presentation attributes
 * rather than markup strings and CSS, so the drawings are safe for untrusted
 * files and stay correct when serialized to a standalone `.svg`.
 */

const SVG_NS = 'http://www.w3.org/2000/svg';

/** Stroke per FOLD edge assignment; anything else is drawn as a flat crease. */
const CREASE_STROKES = {
  B: '#111827',
  M: '#dc2626',
  V: '#2563eb'
};
const FLAT_CREASE_STROKE = '#9ca3af';
const PAPER_FILL = '#fffdf7';
/** Fill per kind of packed region; `style.css` repeats these in its legend. */
const REGION_FILLS = {
  flap: '#ead9b5',
  river: '#b9d7ea',
  reserved: '#d8d4cc'
};
const HIGHLIGHT_FILL = '#fcd34d';

/**
 * Creates an SVG element with the given attributes.
 *
 * @param {string} name Tag name in the SVG namespace.
 * @param {!Object<string, *>=} attributes Presentation or geometry attributes.
 * @return {!SVGElement}
 */
function svgElement(name, attributes = {}) {
  const element = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attributes)) {
    element.setAttribute(key, value);
  }
  return element;
}

/**
 * Bounding box of the model's flat sheet.
 *
 * @param {!Float64Array} flat Flat x, y coordinates per vertex.
 * @return {{minX: number, minY: number, maxX: number, maxY: number,
 *     width: number, height: number}}
 */
export function sheetBounds(flat) {
  let [minX, minY, maxX, maxY] = [Infinity, Infinity, -Infinity, -Infinity];
  for (let i = 0; i < flat.length; i += 2) {
    minX = Math.min(minX, flat[i]);
    maxX = Math.max(maxX, flat[i]);
    minY = Math.min(minY, flat[i + 1]);
    maxY = Math.max(maxY, flat[i + 1]);
  }
  return {minX, minY, maxX, maxY, width: maxX - minX, height: maxY - minY};
}

/**
 * Starts a drawing of a model's flat sheet, replacing the content of `svg`.
 *
 * FOLD frames have y pointing up, so the drawing flips the y axis of SVG.
 *
 * @param {!SVGSVGElement} svg
 * @param {!Object} model Parsed model from `fold.js`.
 * @return {!SVGGElement} A group in the coordinates of the model's flat
 *     frame, holding the blank paper.
 */
function startSheet(svg, {flat}) {
  const {minX, minY, maxY, width, height} = sheetBounds(flat);
  const margin = 0.01 * Math.max(width, height);
  const viewBox =
      [minX - margin, -maxY - margin, width + 2 * margin, height + 2 * margin];
  svg.setAttribute('viewBox', viewBox.join(' '));
  const sheet = svgElement(
      'g', {transform: 'scale(1 -1)', fill: 'none', 'stroke-linecap': 'round'});
  sheet.append(
      svgElement('rect', {x: minX, y: minY, width, height, fill: PAPER_FILL}));
  svg.replaceChildren(sheet);
  return sheet;
}

/**
 * Returns whether `region` carries original integer-grid packing rectangles.
 *
 * @param {?Object} region Entry from `model.regions`.
 * @param {?number} gridSize `model.gridSize`.
 * @return {boolean}
 */
export function hasPackingRects(region, gridSize) {
  return Boolean(
      gridSize && gridSize > 0 && Array.isArray(region?.rects) &&
      region.rects.length > 0);
}

/**
 * Builds the SVG path `d` string for integer-grid rectangles `[x, y, w, h]`.
 *
 * @param {!Array<!Array<number>>} rects `[x, y, width, height]` grid boxes.
 * @param {{minX: number, minY: number, width: number, height: number}} bounds
 * @param {number} gridSize
 * @return {string}
 */
export function rectsPathData(rects, {minX, minY, width, height}, gridSize) {
  const sx = width / gridSize;
  const sy = height / gridSize;
  const parts = [];
  for (const [rx, ry, rw, rh] of rects) {
    if (rw <= 0 || rh <= 0) continue;
    const x = minX + rx * sx;
    const y = minY + ry * sy;
    parts.push(`M${x} ${y}h${rw * sx}v${rh * sy}h${-rw * sx}Z`);
  }
  return parts.join('');
}

/**
 * A filled path covering a region's original integer-grid packing rectangles.
 *
 * @param {!Array<!Array<number>>} rects `[x, y, width, height]` grid boxes.
 * @param {{minX: number, minY: number, width: number, height: number}} bounds
 * @param {number} gridSize
 * @param {string} fill
 * @return {!SVGPathElement}
 */
export function rectsPath(rects, bounds, gridSize, fill) {
  return svgElement('path', {
    d: rectsPathData(rects, bounds, gridSize),
    fill,
    'shape-rendering': 'crispEdges',
  });
}

/**
 * Symmetric difference (XOR) of 1D intervals `[a, b]`: even overlaps cancel and
 * abutting odd segments merge into single maximal intervals.
 *
 * @param {!Array<!Array<number>>} intervals
 * @return {!Array<!Array<number>>}
 */
function xorIntervals(intervals) {
  const events = [];
  for (const [a, b] of intervals) {
    if (a < b) events.push(a, b);
  }
  events.sort((a, b) => a - b);
  const out = [];
  let inside = false;
  for (let i = 0; i < events.length;) {
    const pos = events[i];
    let count = 0;
    while (i < events.length && events[i] === pos) {
      count++;
      i++;
    }
    if (count % 2 === 1) {
      inside = !inside;
      if (inside) {
        out.push([pos, pos]);
      } else {
        out[out.length - 1][1] = pos;
      }
    }
  }
  return out;
}

/**
 * Merges overlapping or abutting 1D intervals `[a, b]` into a disjoint union.
 *
 * @param {!Array<!Array<number>>} intervals
 * @return {!Array<!Array<number>>}
 */
function unionIntervals(intervals) {
  if (!intervals.length) return [];
  const sorted = [...intervals].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const out = [[sorted[0][0], sorted[0][1]]];
  for (let i = 1; i < sorted.length; i++) {
    const [a, b] = sorted[i];
    const last = out[out.length - 1];
    if (a <= last[1]) {
      last[1] = Math.max(last[1], b);
    } else {
      out.push([a, b]);
    }
  }
  return out;
}

/**
 * Appends an interval `[a, b]` to `map.get(key)`.
 *
 * @param {!Map<number, !Array<!Array<number>>>} map
 * @param {number} key
 * @param {number} a
 * @param {number} b
 */
function pushInterval(map, key, a, b) {
  if (a >= b) return;
  let list = map.get(key);
  if (!list) {
    list = [];
    map.set(key, list);
  }
  list.push([a, b]);
}

/**
 * Collects the exterior axis-aligned boundary segments of a region composed of
 * disjoint integer-grid rectangles (canceling internal shared edges) into
 * `horiz` (`y -> [x0, x1]`) and `vert` (`x -> [y0, y1]`).
 *
 * @param {!Array<!Array<number>>} rects `[x, y, width, height]` grid boxes.
 * @param {!Map<number, !Array<!Array<number>>>} horiz
 * @param {!Map<number, !Array<!Array<number>>>} vert
 */
export function addRectOutline(rects, horiz, vert) {
  const localH = new Map();
  const localV = new Map();
  for (const [rx, ry, rw, rh] of rects) {
    if (rw <= 0 || rh <= 0) continue;
    pushInterval(localH, ry, rx, rx + rw);
    pushInterval(localH, ry + rh, rx, rx + rw);
    pushInterval(localV, rx, ry, ry + rh);
    pushInterval(localV, rx + rw, ry, ry + rh);
  }
  for (const [y, list] of localH) {
    for (const [x0, x1] of xorIntervals(list)) pushInterval(horiz, y, x0, x1);
  }
  for (const [x, list] of localV) {
    for (const [y0, y1] of xorIntervals(list)) pushInterval(vert, x, y0, y1);
  }
}

/**
 * A stroked SVG `<path>` for the deduplicated union of axis-aligned grid
 * boundary segments.
 *
 * @param {!Map<number, !Array<!Array<number>>>} horiz `y -> [[x0, x1], ...]`.
 * @param {!Map<number, !Array<!Array<number>>>} vert `x -> [[y0, y1], ...]`.
 * @param {{minX: number, minY: number, width: number, height: number}} bounds
 * @param {number} gridSize
 * @param {string} stroke
 * @param {number} strokeWidth Line width in screen pixels.
 * @return {!SVGPathElement}
 */
function gridOutlinesPath(horiz, vert, {minX, minY, width, height},
    gridSize, stroke, strokeWidth) {
  const sx = width / gridSize;
  const sy = height / gridSize;
  const parts = [];
  for (const [y, list] of horiz) {
    const syVal = minY + y * sy;
    for (const [x0, x1] of unionIntervals(list)) {
      parts.push(`M${minX + x0 * sx} ${syVal}H${minX + x1 * sx}`);
    }
  }
  for (const [x, list] of vert) {
    const sxVal = minX + x * sx;
    for (const [y0, y1] of unionIntervals(list)) {
      parts.push(`M${sxVal} ${minY + y0 * sy}V${minY + y1 * sy}`);
    }
  }
  return svgElement('path', {
    d: parts.join(''),
    stroke,
    'stroke-width': strokeWidth,
    'vector-effect': 'non-scaling-stroke',
    'pointer-events': 'none',
  });
}

/**
 * Appends the crisp exterior outline strokes for a packing diagram, combining
 * grid-rect boundary segments (with outer border) and any fallback face edges.
 *
 * @param {!SVGGElement} sheet
 * @param {!Object} model Parsed model from `fold.js`.
 * @param {{minX: number, minY: number, width: number, height: number}} bounds
 * @param {!Map<number, !Array<!Array<number>>>} horiz
 * @param {!Map<number, !Array<!Array<number>>>} vert
 * @param {!Array<!Array<number>>} faceOutlines Fallback mesh edge pairs.
 * @param {boolean} drewRects Whether any region rendered via grid `rects`.
 * @param {boolean} drewFaces Whether any region fell back to mesh faces.
 */
export function appendPackingOutlines(
    sheet, model, bounds, horiz, vert, faceOutlines, drewRects, drewFaces) {
  if (drewRects) {
    const g = model.gridSize;
    pushInterval(horiz, 0, 0, g);
    pushInterval(horiz, g, 0, g);
    pushInterval(vert, 0, 0, g);
    pushInterval(vert, g, 0, g);
    sheet.append(
        gridOutlinesPath(horiz, vert, bounds, g, CREASE_STROKES.B, 1));
  }
  if (!drewRects) {
    const border = model.edges.filter((_, e) => model.assignments[e] === 'B');
    sheet.append(edgesPath(
        model, [...border, ...faceOutlines], CREASE_STROKES.B, 1));
  } else if (drewFaces) {
    sheet.append(edgesPath(model, faceOutlines, CREASE_STROKES.B, 1));
  }
}

/**
 * Returns a function that formats a vertex of `flat` for SVG path data.
 *
 * @param {!Float64Array} flat Flat x, y coordinates per vertex.
 * @return {function(number): string}
 */
const pathPoint = (flat) => (v) => `${flat[2 * v]} ${flat[2 * v + 1]}`;

/**
 * A filled path covering some faces of a model.
 *
 * @param {!Object} model Parsed model from `fold.js`.
 * @param {!Array<!Array<number>>} faces Vertex indices per face.
 * @param {string} fill
 * @return {!SVGPathElement}
 */
function facesPath({flat}, faces, fill) {
  const point = pathPoint(flat);
  return svgElement('path', {
    d: faces.map((face) => `M${face.map(point).join('L')}Z`).join(''),
    fill,
    'shape-rendering': 'crispEdges',
  });
}

/**
 * A stroked path along some edges of a model.
 *
 * @param {!Object} model Parsed model from `fold.js`.
 * @param {!Array<!Array<number>>} edges Vertex index pairs.
 * @param {string} stroke
 * @param {number} width Line width in screen pixels.
 * @param {number=} opacity Optional stroke opacity.
 * @return {!SVGPathElement}
 */
function edgesPath({flat}, edges, stroke, width, opacity = 1) {
  const point = pathPoint(flat);
  const attrs = {
    d: edges.map(([u, v]) => `M${point(u)}L${point(v)}`).join(''),
    stroke,
    'stroke-width': width,
    'vector-effect': 'non-scaling-stroke',
  };
  if (opacity < 1) attrs['stroke-opacity'] = opacity;
  return svgElement('path', attrs);
}

/**
 * The faces of a model that belong to the given region.
 *
 * @param {!Object} model Parsed model from `fold.js`.
 * @param {number} region Index into `model.regions`.
 * @return {!Array<!Array<number>>}
 */
function regionFaces({faces, faceRegions}, region) {
  return faces.filter((_, f) => faceRegions[f] === region);
}

/**
 * The outline of a set of faces: the edges that lie on exactly one of them.
 *
 * @param {!Array<!Array<number>>} faces Vertex indices per face.
 * @return {!Array<!Array<number>>} Vertex index pairs.
 */
function outlineEdges(faces) {
  const outline = new Map();
  for (const face of faces) {
    face.forEach((u, i) => {
      const v = face[(i + 1) % face.length];
      const key = u < v ? `${u} ${v}` : `${v} ${u}`;
      if (!outline.delete(key)) outline.set(key, [u, v]);
    });
  }
  return [...outline.values()];
}

/**
 * Draws a model's crease pattern, replacing the content of `svg`.
 *
 * @param {!SVGSVGElement} svg
 * @param {!Object} model Parsed model from `fold.js`.
 * @param {{
 *   baseOnly: (boolean|undefined),
 *   highlight: (?number|undefined),
 *   activeEdges: (?Set<number>|undefined),
 *   foldedEdges: (?Set<number>|undefined)
 * }=} options
 */
export function drawCreasePattern(
    svg, model,
    {baseOnly = false, highlight = null, activeEdges = null,
     foldedEdges = null} = {}) {
  const sheet = startSheet(svg, model);
  if (highlight !== null) {
    const region = model.regions[highlight];
    if (hasPackingRects(region, model.gridSize)) {
      sheet.append(rectsPath(
          region.rects, sheetBounds(model.flat), model.gridSize,
          HIGHLIGHT_FILL));
    } else {
      sheet.append(
          facesPath(model, regionFaces(model, highlight), HIGHLIGHT_FILL));
    }
  }

  const showLiveStage = !baseOnly && activeEdges && activeEdges.size > 0;
  const edges = {flat: [], B: [], M: [], V: []};
  const upcoming = {M: [], V: []};
  const active = {M: [], V: []};

  model.edges.forEach((edge, e) => {
    let assignment = model.assignments[e];
    if (baseOnly) {
      if (model.baseFoldAngles) {
        const baseAngle = model.baseFoldAngles[e];
        if (assignment !== 'B') {
          assignment = baseAngle < -1 ? 'M' : (baseAngle > 1 ? 'V' : 'F');
          if (assignment === 'F' && model.shaping?.[e]) return;
        }
      } else if (model.shaping?.[e]) {
        return;
      }
    }
    if (!(assignment in CREASE_STROKES)) {
      edges.flat.push(edge);
    } else if (assignment === 'B') {
      edges.B.push(edge);
    } else if (showLiveStage) {
      if (activeEdges.has(e)) {
        active[assignment].push(edge);
      } else if (foldedEdges?.has(e)) {
        edges[assignment].push(edge);
      } else {
        upcoming[assignment].push(edge);
      }
    } else {
      edges[assignment].push(edge);
    }
  });

  sheet.append(edgesPath(model, edges.flat, FLAT_CREASE_STROKE, 0.5));
  if (showLiveStage) {
    sheet.append(edgesPath(model, upcoming.M, CREASE_STROKES.M, 0.65, 0.28));
    sheet.append(edgesPath(model, upcoming.V, CREASE_STROKES.V, 0.65, 0.28));
    sheet.append(edgesPath(model, edges.M, CREASE_STROKES.M, 1, 0.62));
    sheet.append(edgesPath(model, edges.V, CREASE_STROKES.V, 1, 0.62));
    sheet.append(edgesPath(model, edges.B, CREASE_STROKES.B, 1.15));
    sheet.append(edgesPath(model, active.M, CREASE_STROKES.M, 2.2));
    sheet.append(edgesPath(model, active.V, CREASE_STROKES.V, 2.2));
  } else {
    for (const [assignment, stroke] of Object.entries(CREASE_STROKES)) {
      sheet.append(edgesPath(model, edges[assignment], stroke, 1));
    }
  }
}

/**
 * Serializes a model's crease pattern to a standalone SVG document.
 *
 * @param {!Object} model Parsed model from `fold.js`.
 * @return {string}
 */
export function creasePatternSvg(model) {
  const svg = svgElement('svg');
  drawCreasePattern(svg, model);
  return new XMLSerializer().serializeToString(svg);
}

/**
 * Draws how a model's flaps and rivers tile the sheet, replacing the content
 * of `svg`.
 *
 * @param {!SVGSVGElement} svg
 * @param {!Object} model Parsed model from `fold.js`.
 * @param {?number=} highlight Region of the model to pick out, or null.
 */
export function drawPacking(svg, model, highlight = null) {
  const sheet = startSheet(svg, model);
  const bounds = sheetBounds(model.flat);
  const horiz = new Map();
  const vert = new Map();
  const faceOutlines = [];
  let drewRects = false;
  let drewFaces = false;
  model.regions.forEach((region, r) => {
    const fill = r === highlight ? HIGHLIGHT_FILL :
                                   REGION_FILLS[region.kind] ?? PAPER_FILL;
    let area;
    if (hasPackingRects(region, model.gridSize)) {
      area = rectsPath(region.rects, bounds, model.gridSize, fill);
      addRectOutline(region.rects, horiz, vert);
      drewRects = true;
    } else {
      const faces = regionFaces(model, r);
      area = facesPath(model, faces, fill);
      faceOutlines.push(...outlineEdges(faces));
      drewFaces = true;
    }
    area.dataset.region = r;
    const label = region.sticks?.length ?
        `${region.kind}: ${region.sticks.map((s) => s.replaceAll('_', ' ')).join(' + ')}` :
        region.kind;
    const title = svgElement('title');
    title.textContent = label;
    area.append(title);
    sheet.append(area);
  });
  appendPackingOutlines(
      sheet, model, bounds, horiz, vert, faceOutlines, drewRects, drewFaces);
}

/**
 * Positions of the joints of a `bp_pipeline` stick figure.
 *
 * @param {!Object} stickFigure Parsed stick figure JSON.
 * @return {!Map<string, !Array<number>>}
 */
export function jointPositions(stickFigure) {
  const sticks = stickFigure.children;
  const root = sticks.find((s) => s.name === stickFigure.root) ?? sticks[0];
  const positions = new Map([[root.start, [0, 0, 0]]]);
  let placed;
  do {
    placed = false;
    for (const stick of sticks) {
      const known = positions.has(stick.start);
      if (known === positions.has(stick.end)) continue;
      const azimuth = stick.azimuth_angle * Math.PI / 180;
      const elevation = stick.elevation_angle * Math.PI / 180;
      const sign = known ? 1 : -1;
      const along = [
        Math.cos(elevation) * Math.sin(azimuth),
        Math.sin(elevation),
        Math.cos(elevation) * Math.cos(azimuth),
      ];
      const from = positions.get(known ? stick.start : stick.end);
      positions.set(
          known ? stick.end : stick.start,
          from.map((x, i) => x + sign * stick.length * along[i]));
      placed = true;
    }
  } while (placed);
  return positions;
}

/**
 * Draws a stick figure as seen by a camera, replacing the content of `svg`.
 *
 * @param {!SVGSVGElement} svg
 * @param {!Object} stickFigure Parsed stick figure JSON.
 * @param {!Array<number>} view Row-major 3x3 rotation from world axes to
 *     camera axes (x right, y up, z towards the viewer).
 */
export function drawStickFigure(svg, stickFigure, view) {
  const joints = jointPositions(stickFigure);
  const points = [...joints.values()];
  const center = [0, 1, 2].map(
      (i) => points.reduce((sum, p) => sum + p[i], 0) / points.length);
  const radius = Math.max(
      ...points.map((p) => Math.hypot(...p.map((x, i) => x - center[i]))));
  const project = (p) => [0, 1, 2].map(
      (row) => (row === 1 ? -1 : 1) *
          p.reduce(
              (sum, x, i) => sum + view[3 * row + i] * (x - center[i]), 0));

  const size = 1.15 * radius;
  svg.setAttribute('viewBox', [-size, -size, 2 * size, 2 * size].join(' '));
  const sticks = stickFigure.children
                     .filter((s) => joints.has(s.start) && joints.has(s.end))
                     .map((stick) => ({
                            stick,
                            start: project(joints.get(stick.start)),
                            end: project(joints.get(stick.end)),
                          }));
  sticks.sort((a, b) => a.start[2] + a.end[2] - b.start[2] - b.end[2]);
  const figure = svgElement('g', {
    stroke: 'currentColor',
    fill: 'currentColor',
    'stroke-linecap': 'round',
  });
  for (const {stick, start, end} of sticks) {
    const depth = (start[2] + end[2]) / (2 * radius);
    const line = svgElement('line', {
      x1: start[0],
      y1: start[1],
      x2: end[0],
      y2: end[1],
      'stroke-width': Math.max(0.02 * radius, 0.12 * stick.width),
      opacity: 0.6 + 0.3 * depth,
    });
    const title = svgElement('title');
    title.textContent = stick.name;
    line.append(title);
    figure.append(line);
  }
  for (const joint of points.map(project)) {
    figure.append(svgElement(
        'circle',
        {cx: joint[0], cy: joint[1], r: 0.03 * radius, stroke: 'none'}));
  }
  svg.replaceChildren(figure);
}
