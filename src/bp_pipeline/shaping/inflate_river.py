# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Exact 4-wall 3D barrel inflation for straight box-pleated rivers.

Inflates a clean accordion-pleated horizontal or vertical river band
`[start, end]` into a closed 4-sided hollow 3D barrel of depth `2 * s` without
altering either bounding hinge line. Interior accordion seams inside the band
are split and soft-erased (`0.001 deg` by default) so solved-base Maekawa parity
remains intact for Act-I collapse.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
import dataclasses
import functools
import itertools
import math
from typing import Any, Literal

from ..crease_pattern import crease as crease_lib
from ..crease_pattern import crease_pattern as cp_lib
from ..crease_pattern import point as point_lib
from . import overlay_3d
from . import shaping_elements
from . import state as state_lib

DEFAULT_SOFT_ERASE_DEG = 0.001
_ROUNDED_SEGMENTS = 5
_BOX_RAMP_FRACTION = 0.3
_WIDE_PANEL_GRID_THRESHOLD = 20
_MAX_BARREL_BETA_DEG = 44.8
_MAX_BARREL_SLOPE = math.tan(math.radians(_MAX_BARREL_BETA_DEG))
_MIN_SEG_FACTOR = 1.0 + 1e-6
_MIN_FOLD_DEG = 1e-4
_ZERO_TOL = 1e-9
_UNIT_RECT_TOL = 1e-4


Axis = Literal['horizontal', 'vertical']
Side = Literal['top', 'bottom']


@dataclasses.dataclass(frozen=True, slots=True)
class RiverBarrelBand:
  """Validated diagonal-free straight accordion band on a `ShapingRiver`."""

  start: float
  end: float
  raw_start: float
  raw_end: float
  grid_size: int
  present_seams: tuple[int, ...]
  axis: Axis = 'horizontal'


def _swap_xy_point(p: point_lib.Point) -> point_lib.Point:
  return point_lib.Point(x=p.y, y=p.x, require_on_paper=p.require_on_paper)


def _swap_xy_creases(
    creases: Sequence[crease_lib.Crease],
) -> list[crease_lib.Crease]:
  return [
      dataclasses.replace(
          c,
          p1_init=_swap_xy_point(c.p1_init),
          p2_init=_swap_xy_point(c.p2_init),
      )
      for c in creases
  ]


def _finite(name: str, value: float) -> float:
  if isinstance(value, bool) or not math.isfinite(float(value)):
    raise ValueError(f'{name} must be a finite number, got {value!r}.')
  return float(value)


def _as_int(name: str, value: int | float) -> int:
  if isinstance(value, bool):
    raise ValueError(f'{name} must be an integer, got bool {value!r}.')
  if isinstance(value, int):
    return value
  val = _finite(name, value)
  if not val.is_integer():
    raise ValueError(f'{name} must be an integer, got {value!r}.')
  return int(val)


def _merge_intervals(
    intervals: Sequence[tuple[float, float]], tol: float
) -> list[tuple[float, float]]:
  """Merges overlapping or `tol`-adjacent `[lo, hi]` intervals."""
  merged: list[tuple[float, float]] = []
  for lo, hi in sorted(intervals):
    if merged and lo <= merged[-1][1] + tol:
      merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
    else:
      merged.append((lo, hi))
  return merged


def _barrel_angles_rad(beta_rad: float) -> tuple[float, float]:
  """Returns exact `(flank_pitch, rib_dihedral)` in radians for slope `beta`."""
  abs_beta = abs(beta_rad)
  if abs_beta >= math.radians(_MAX_BARREL_BETA_DEG):
    raise ValueError(
        f'Barrel slope |beta|={math.degrees(abs_beta):.2f} deg must be'
        f' < {_MAX_BARREL_BETA_DEG:.1f} deg.'
    )
  # Crown and flank normals satisfy n_crown . n_flank = -tan^2(beta).
  tan_b = math.tan(abs_beta)
  return math.copysign(math.asin(tan_b), beta_rad), math.acos(-tan_b * tan_b)


# ------------------------------------------------------------------------------
# 1. Clean straight river band discovery (horizontal or vertical).
# ------------------------------------------------------------------------------


def _full_width_river_rows(
    rects: Sequence[tuple[float, float, float, float]], grid_size: int
) -> list[int]:
  """Returns sorted grid row indices where `rects` span full width `[0, 1]`."""
  row_xs: dict[int, list[tuple[float, float]]] = {}
  inv_g = 1.0 / float(grid_size)
  for rx, ry, rxl, ryl in rects:
    x0, x1 = sorted((rx, rx + rxl))
    y0, y1 = sorted((ry, ry + ryl))
    x0, x1 = max(0.0, x0), min(1.0, x1)
    y0, y1 = max(0.0, y0), min(1.0, y1)
    if x1 - x0 <= _UNIT_RECT_TOL or y1 - y0 <= 0.5 * inv_g:
      continue
    for row in range(
        max(0, math.floor(y0 * grid_size)),
        min(grid_size, math.ceil(y1 * grid_size)),
    ):
      if y0 <= row * inv_g + _UNIT_RECT_TOL and y1 >= (
          row + 1
      ) * inv_g - _UNIT_RECT_TOL:
        row_xs.setdefault(row, []).append((x0, x1))

  return [
      row
      for row, xs in sorted(row_xs.items())
      if (m := _merge_intervals(xs, _UNIT_RECT_TOL))
      and len(m) == 1
      and m[0][0] <= _UNIT_RECT_TOL
      and m[0][1] >= 1.0 - _UNIT_RECT_TOL
  ]


def _clean_row_columns(
    row: int,
    segs_by_col: dict[int, list[tuple[float, float, crease_lib.Fold]]],
    g_tol: float,
) -> tuple[tuple[int, ...] | None, str | None]:
  """Validates that every vertical column in `row` has uniform fold and span."""
  cols: list[int] = []
  for col, segs in sorted(segs_by_col.items()):
    if len({fold for _, _, fold in segs}) != 1:
      return None, f'row [{row},{row + 1}] column x={col} flips fold polarity'
    merged = _merge_intervals([(lo, hi) for lo, hi, _ in segs], g_tol)
    if (
        len(merged) != 1
        or merged[0][0] > row + g_tol
        or merged[0][1] < row + 1 - g_tol
    ):
      return None, f'row [{row},{row + 1}] column x={col} is incomplete'
    cols.append(col)
  if len(cols) < 2:
    return None, f'row [{row},{row + 1}] has < 2 vertical accordion seams'
  return tuple(cols), None


def _find_horizontal_run(
    creases: Sequence[crease_lib.Crease],
    full_rows: Sequence[int],
    *,
    grid_size: int,
    g_tol: float,
) -> tuple[tuple[int, int, tuple[int, ...], set[int]] | None, str | None]:
  """Finds the longest clean horizontal accordion run over `full_rows`."""
  row_set = set(full_rows)
  dirty: dict[int, str] = {}
  row_cols: dict[int, dict[int, list[tuple[float, float, crease_lib.Fold]]]] = {
      row: {} for row in full_rows
  }
  blocked_bounds: set[int] = {0, grid_size}

  # Single pass: bucket creases into row spans and mark blocked grid lines.
  scale = float(grid_size)
  for c in creases:
    if c.fold == crease_lib.Fold.BORDER:
      continue
    x1, y1 = float(c.p1_init.x) * scale, float(c.p1_init.y) * scale
    x2, y2 = float(c.p2_init.x) * scale, float(c.p2_init.y) * scale
    if math.hypot(x2 - x1, y2 - y1) <= 1e-7:
      continue
    ymin, ymax = (y1, y2) if y1 <= y2 else (y2, y1)
    dx, dy = abs(x2 - x1), abs(y2 - y1)
    rows_hit = [
        r
        for r in range(
            max(0, math.floor(ymin + g_tol)),
            min(grid_size, math.ceil(ymax - g_tol)),
        )
        if r in row_set
    ]
    if dx <= g_tol and dy > g_tol:
      x_mid = 0.5 * (x1 + x2)
      x_col = round(x_mid)
      bad: str | None = None
      if not c.mountain_or_valley() or c.fold_percent < 0.99:
        bad = 'already-shaped or non-180 vertical crease'
      elif abs(x_mid - x_col) > g_tol or not 1 <= x_col <= grid_size - 1:
        bad = f'off-grid vertical crease at x={x_mid:.3f}'
      for row in rows_hit:
        if bad is not None:
          dirty.setdefault(row, f'row [{row},{row + 1}] contains {bad}')
        elif (
            (c_hi := min(row + 1.0, ymax)) - (c_lo := max(float(row), ymin))
            > g_tol
        ):
          row_cols[row].setdefault(x_col, []).append((c_lo, c_hi, c.fold))
    else:
      blocked_bounds.update(
          range(
              max(0, math.ceil(ymin - g_tol)),
              min(grid_size, math.floor(ymax + g_tol)) + 1,
          )
      )
      kind = 'interior horizontal crease' if dy <= g_tol else 'diagonal crease'
      for row in rows_hit:
        dirty.setdefault(row, f'row [{row},{row + 1}] contains {kind}')

  clean_rows: list[tuple[int, tuple[int, ...]]] = []
  reasons: list[str] = []
  for row in full_rows:
    if row in dirty:
      reasons.append(dirty[row])
      continue
    cols, err = _clean_row_columns(row, row_cols[row], g_tol)
    if cols is not None:
      clean_rows.append((row, cols))
    elif err is not None:
      reasons.append(err)

  if not clean_rows:
    return None, '; '.join(reasons[:3]) or 'no clean rows found'

  # Group contiguous clean rows with matching columns and no grid-line divider.
  runs: list[tuple[int, int, tuple[int, ...]]] = []
  r_start, r_cols = clean_rows[0]
  r_end = r_start + 1
  for row, cols in clean_rows[1:]:
    if row == r_end and cols == r_cols and row not in blocked_bounds:
      r_end = row + 1
    else:
      runs.append((r_start, r_end, r_cols))
      r_start, r_end, r_cols = row, row + 1, cols
  runs.append((r_start, r_end, r_cols))

  mid = 0.5 * (full_rows[0] + full_rows[-1] + 1)
  best_lo, best_hi, best_cols = max(
      runs, key=lambda r: (r[1] - r[0], -abs(0.5 * (r[0] + r[1]) - mid))
  )
  return (best_lo, best_hi, best_cols, blocked_bounds), None


def find_clean_river_band(
    cp: cp_lib.CreasePattern,
    river: shaping_elements.ShapingRiver,
    *,
    grid_size: int | None = None,
    margin: float | None = None,
) -> RiverBarrelBand:
  """Discovers the longest clean straight horizontal or vertical river band.

  Args:
    cp: Current crease pattern.
    river: Target `ShapingRiver`.
    grid_size: Optional solving grid size; defaults to `river.grid_size`.
    margin: Optional end inset in grid units; `None` auto-insets blocked ends.

  Returns:
    Validated `RiverBarrelBand` for the longest clean straight accordion run.
  """
  gs = _as_int(
      'grid_size', grid_size if grid_size is not None else river.grid_size
  )
  if gs < 4:
    raise ValueError(f'inflate_river({river.name}): grid_size must be >= 4.')
  tol = max(cp.tolerance, crease_lib.DEFAULT_TOLERANCE)
  g_tol = max(2.0 * tol * gs, 1e-3)

  rects = [
      (r.x_start, r.y_start, r.x_len, r.y_len)
      for r in river.covering_rectangles
  ]
  axis_specs: tuple[
      tuple[Axis, list[tuple[float, float, float, float]]], ...
  ] = (
      ('horizontal', rects),
      ('vertical', [(y, x, yl, xl) for x, y, xl, yl in rects]),
  )

  candidates: list[tuple[Axis, int, int, tuple[int, ...], set[int]]] = []
  reasons: list[str] = []
  for axis, axis_rects in axis_specs:
    full_rows = _full_width_river_rows(axis_rects, gs)
    if not full_rows:
      continue
    axis_creases = (
        cp.creases if axis == 'horizontal' else _swap_xy_creases(cp.creases)
    )
    run, err = _find_horizontal_run(
        axis_creases, full_rows, grid_size=gs, g_tol=g_tol
    )
    if run is not None:
      lo, hi, seams, blocked = run
      candidates.append((axis, lo, hi, seams, blocked))
    elif err is not None:
      reasons.append(f'{axis}: {err}')

  if not candidates:
    if not reasons:
      raise ValueError(
          f'inflate_river({river.name}): river has no full-width horizontal or'
          ' vertical band.'
      )
    raise ValueError(
        f'inflate_river({river.name}): no clean horizontal or vertical band'
        f' ({"; ".join(reasons[:3])}).'
    )

  axis, best_lo, best_hi, best_seams, blocked_bounds = max(
      candidates,
      key=lambda c: (c[2] - c[1], 1 if c[0] == 'horizontal' else 0),
  )

  raw_span = float(best_hi - best_lo)
  lo_blk, hi_blk = best_lo in blocked_bounds, best_hi in blocked_bounds
  if margin is not None:
    m_val = _finite('margin', margin)
    if m_val < 0.0 or 2.0 * m_val >= raw_span - 0.05:
      raise ValueError(
          f'inflate_river({river.name}): margin={margin} leaves insufficient'
          f' span inside [{best_lo}, {best_hi}].'
      )
    if (lo_blk or hi_blk) and m_val <= g_tol:
      raise ValueError(
          f'inflate_river({river.name}): margin={margin} too small at blocked'
          f' boundary of [{best_lo}, {best_hi}] (need > {g_tol:.3f}g).'
      )
    inset_lo = inset_hi = m_val
  else:
    min_clear = min(max(0.10, 2.5 * tol * gs), 0.22 * raw_span)
    inset_lo = min_clear if lo_blk else 0.0
    inset_hi = min_clear if hi_blk else 0.0

  return RiverBarrelBand(
      start=float(best_lo) + inset_lo,
      end=float(best_hi) - inset_hi,
      raw_start=float(best_lo),
      raw_end=float(best_hi),
      grid_size=gs,
      present_seams=best_seams,
      axis=axis,
  )


# ------------------------------------------------------------------------------
# 2. Depth profile construction and seam selection.
# ------------------------------------------------------------------------------


def _build_profile(
    start: float,
    end: float,
    thickness: float = 0.7,
    *,
    shape: str | Sequence[Sequence[float]] = 'rounded',
) -> tuple[tuple[float, float], ...]:
  """Builds validated `(pos_grid, half_depth)` stations under 44.8-deg slope."""
  s0, s1 = _finite('start', start), _finite('end', end)
  span = s1 - s0
  if span <= 1e-6:
    raise ValueError(f'Barrel span must be positive, got [{start}, {end}].')

  if isinstance(shape, str):
    t_val = _finite('thickness', thickness)
    if t_val <= 0.0:
      raise ValueError(f'thickness must be positive, got {thickness}.')
    half_d = 0.5 * t_val
    match shape:
      case 'rounded':
        n = _ROUNDED_SEGMENTS
        raw = [math.sin(math.pi * k / n) ** 2 for k in range(n + 1)]
        peak = max(raw)
        stations = [
            (s0 + (k / n) * span, (half_d * v / peak) if 0 < k < n else 0.0)
            for k, v in enumerate(raw)
        ]
      case 'box':
        r = _BOX_RAMP_FRACTION * span
        stations = [(s0, 0.0), (s0 + r, half_d), (s1 - r, half_d), (s1, 0.0)]
      case 'diamond':
        stations = [(s0, 0.0), (s0 + 0.5 * span, half_d), (s1, 0.0)]
      case _:
        raise ValueError(
            f"Unsupported shape {shape!r}; expected 'rounded', 'box',"
            " 'diamond', or [(pos, thickness), ...]."
        )
  else:
    if isinstance(shape, (bytes, bytearray)) or not isinstance(shape, Sequence):
      raise ValueError(
          f'shape must be a preset name or sequence of (pos, thickness) pairs,'
          f' got {shape!r}.'
      )
    if len(shape) < 3 or any(
        isinstance(p, (str, bytes, bytearray))
        or not isinstance(p, Sequence)
        or len(p) != 2
        for p in shape
    ):
      raise ValueError('Custom shape requires >= 3 (pos, thickness) pairs.')
    pts = [
        (_finite('shape pos', pos), _finite('shape thickness', thick))
        for pos, thick in shape
    ]
    if any(b[0] <= a[0] for a, b in itertools.pairwise(pts)):
      raise ValueError('Custom shape positions must be strictly increasing.')
    if abs(pts[0][0]) > _ZERO_TOL or abs(pts[-1][0] - 1.0) > _ZERO_TOL:
      raise ValueError('Custom shape must start at pos=0.0 and end at pos=1.0.')
    if abs(pts[0][1]) > _ZERO_TOL or abs(pts[-1][1]) > _ZERO_TOL:
      raise ValueError(
          'Custom shape must start and end with thickness == 0.0.'
      )
    if any(thick <= _ZERO_TOL for _, thick in pts[1:-1]):
      raise ValueError('Interior custom shape thickness must be > 0.')
    stations = [
        (s0 + pos * span, 0.0 if i in (0, len(pts) - 1) else 0.5 * thick)
        for i, (pos, thick) in enumerate(pts)
    ]

  for (ya, sa), (yb, sb) in itertools.pairwise(stations):
    dy = yb - ya
    if dy <= _ZERO_TOL or abs(sb - sa) / dy >= _MAX_BARREL_SLOPE:
      max_dt = 2.0 * _MAX_BARREL_SLOPE * max(dy, 0.0)
      raise ValueError(
          f'Barrel profile slope exceeds {_MAX_BARREL_BETA_DEG:.1f} deg on'
          f' [{ya:.3f}, {yb:.3f}]g (max thickness change < {max_dt:.3f}g).'
      )
  return tuple(stations)


def _select_seams(
    grid_size: int,
    present_columns: Collection[int],
    *,
    seam_stride: int = 2,
    erased_seams: Sequence[int] | None = None,
) -> tuple[int, ...]:
  """Selects mirror-symmetric interior vertical seams to soft-erase."""
  stride = _as_int('seam_stride', seam_stride)
  if stride < 2:
    raise ValueError(f'seam_stride must be >= 2, got {seam_stride}.')
  present = set(present_columns)

  if erased_seams is not None:
    seams = tuple(
        sorted({_as_int('erased_seams entry', x) for x in erased_seams})
    )
    if not seams or any(x not in present for x in seams):
      raise ValueError(f'erased_seams must be non-empty subset of {present}.')
    return seams

  bounds = present | {0, grid_size}
  eligible = {x for x in present if (x - 1) in bounds and (x + 1) in bounds}
  half = grid_size // 2
  gap = 0 if (grid_size % 2 == 0 and half not in present) else 1
  left = sorted(
      x for x in range(max(1, half - stride + gap), 0, -stride) if x in eligible
  )
  right = sorted(grid_size - x for x in left if (grid_size - x) in eligible)
  if not right:
    right = [
        x for x in range(half + (2 - gap), grid_size, stride) if x in eligible
    ]
  seams = tuple(sorted(set(left + right)))
  if not seams:
    raise ValueError(f'No eligible interior seams on grid_size={grid_size}.')
  return seams


# ------------------------------------------------------------------------------
# 3. 4-wall barrel crease synthesis and soft-erase application.
# ------------------------------------------------------------------------------


def _validate_clearances(
    stations: Sequence[tuple[float, float]],
    strips: Sequence[tuple[int, int]],
    erased_set: Collection[int],
    grid_size: int,
    min_clear_g: float,
) -> None:
  """Verifies border bounds, station spacing, and rib-to-seam clearances."""
  y_start, y_end = stations[0][0], stations[-1][0]
  if y_start <= min_clear_g or y_end >= grid_size - min_clear_g:
    raise ValueError(
        f'Barrel band y=[{y_start:.3f}, {y_end:.3f}]g violates border clearance'
        f' > {min_clear_g:.3f}g on (0, {grid_size}).'
    )
  if any(
      yb - ya <= min_clear_g
      for (ya, _), (yb, _) in itertools.pairwise(stations)
  ):
    raise ValueError(
        f'Barrel stations closer than clearance {min_clear_g:.3f}g.'
    )
  depths = [s for _, s in stations[1:-1]]
  min_s, max_s = min(depths), max(depths)
  if min_s <= min_clear_g:
    raise ValueError(
        f'Barrel thickness {2.0 * min_s:.3f}g violates minimum clearance >'
        f' {2.0 * min_clear_g:.3f}g.'
    )
  for xl, xr in strips:
    n_erased = int(xl in erased_set) + int(xr in erased_set)
    if n_erased and (xr - xl) - n_erased * max_s <= min_clear_g:
      label = (
          f'Adjacent erased seams ({xl}, {xr})'
          if n_erased == 2
          else f'Strip [{xl}, {xr}]'
      )
      max_t = 2.0 * ((xr - xl) - min_clear_g) / n_erased
      raise ValueError(
          f'{label} clearance violated for thickness={2.0 * max_s:.3f}g'
          f' (max thickness < {max_t:.3f}g).'
      )


def _barrel_creases(
    stations: Sequence[tuple[float, float]],
    grid_size: int,
    boundaries: Sequence[int],
    erased_set: Collection[int],
    global_sign: int,
) -> list[crease_lib.Crease]:
  """Synthesizes exact 0%-strain 4-wall barrel creases across `boundaries`."""
  angles = [
      _barrel_angles_rad(math.atan2(sj - si, yj - yi))
      for (yi, si), (yj, sj) in itertools.pairwise(stations)
  ]
  phis = [phi for phi, _ in angles]
  ribs = [rib for _, rib in angles]
  dphis = [a - b for a, b in zip((0.0, *phis), (*phis, 0.0), strict=True)]

  inv_grid = 1.0 / float(grid_size)
  out: list[crease_lib.Crease] = []

  def _emit(
      p1_g: tuple[float, float], p2_g: tuple[float, float], signed_rad: float
  ) -> None:
    deg = abs(math.degrees(signed_rad))
    if deg < _MIN_FOLD_DEG:
      return
    pt1 = point_lib.Point(
        x=p1_g[0] * inv_grid, y=p1_g[1] * inv_grid, require_on_paper=False
    )
    pt2 = point_lib.Point(
        x=p2_g[0] * inv_grid, y=p2_g[1] * inv_grid, require_on_paper=False
    )
    if not pt1.isclose(pt2):
      fold = (
          crease_lib.Fold.VALLEY
          if signed_rad > 0.0
          else crease_lib.Fold.MOUNTAIN
      )
      out.append(
          crease_lib.Crease(
              pt1, pt2, fold=fold, fold_percent=min(179.999, deg) / 180.0
          )
      )

  # Strip normal flips across every intact 180-deg seam, not across erased ones.
  strip_sign = float(global_sign)
  for idx, (x_left, x_right) in enumerate(itertools.pairwise(boundaries)):
    if idx > 0 and boundaries[idx] not in erased_set:
      strip_sign = -strip_sign
    xl, xr = float(x_left), float(x_right)
    sides = [
        (x, d)
        for x, d, on in (
            (xl, 1.0, x_left in erased_set),
            (xr, -1.0, x_right in erased_set),
        )
        if on
    ]
    for x_edge, inward in sides:
      for ((yi, si), (yj, sj)), rib in zip(
          itertools.pairwise(stations), ribs, strict=True
      ):
        _emit(
            (x_edge + inward * si, yi),
            (x_edge + inward * sj, yj),
            strip_sign * rib,
        )
    for (yk, sk), dphi in zip(stations, dphis, strict=True):
      if abs(dphi) < 1e-7:
        continue
      flank_lo, flank_hi = xl, xr
      if sk > _ZERO_TOL:
        for x_edge, inward in sides:
          p_in = x_edge + inward * sk
          lo_x, hi_x = (x_edge, p_in) if inward > 0.0 else (p_in, x_edge)
          _emit((lo_x, yk), (hi_x, yk), -strip_sign * dphi)
          if inward > 0.0:
            flank_lo = p_in
          else:
            flank_hi = p_in
      if flank_hi - flank_lo > _ZERO_TOL:
        _emit((flank_lo, yk), (flank_hi, yk), strip_sign * dphi)
  return out


def _soft_erase_vertical_seams(
    creases: Sequence[crease_lib.Crease],
    *,
    seam_xs: Sequence[float],
    y0: float,
    y1: float,
    soft_erase_deg: float | None,
    tol: float,
) -> list[crease_lib.Crease]:
  """Splits vertical M/V seams on `seam_xs` over `[y0, y1]` and soft-erases."""
  snap = crease_lib.DEFAULT_TOLERANCE * _MIN_SEG_FACTOR
  soft_pct = None if soft_erase_deg is None else soft_erase_deg / 180.0
  out: list[crease_lib.Crease] = []
  for c in creases:
    if c.fold == crease_lib.Fold.BORDER or not c.mountain_or_valley():
      out.append(c)
      continue
    x1, cy1 = float(c.p1_init.x), float(c.p1_init.y)
    x2, cy2 = float(c.p2_init.x), float(c.p2_init.y)
    mid_x = 0.5 * (x1 + x2)
    if (
        abs(x2 - x1) > tol
        or abs(cy2 - cy1) <= snap
        or not any(abs(mid_x - sx) <= tol for sx in seam_xs)
    ):
      out.append(c)
      continue
    lo, hi = (cy1, cy2) if cy1 <= cy2 else (cy2, cy1)
    o_lo, o_hi = max(lo, y0), min(hi, y1)
    if o_hi - o_lo <= snap:
      out.append(c)
      continue
    o_lo = lo if o_lo - lo <= snap else o_lo
    o_hi = hi if hi - o_hi <= snap else o_hi
    req = c.p1_init.require_on_paper and c.p2_init.require_on_paper
    for ya, yb, pct in (
        (lo, o_lo, c.fold_percent),
        (o_lo, o_hi, soft_pct),
        (o_hi, hi, c.fold_percent),
    ):
      if pct is None or yb - ya <= snap:
        continue
      pt1 = point_lib.Point(x=mid_x, y=ya, require_on_paper=req)
      pt2 = point_lib.Point(x=mid_x, y=yb, require_on_paper=req)
      if not pt1.isclose(pt2):
        out.append(
            dataclasses.replace(c, p1_init=pt1, p2_init=pt2, fold_percent=pct)
        )
  return out


def _apply_barrel(
    cp: cp_lib.CreasePattern,
    stations: Sequence[tuple[float, float]],
    *,
    grid_size: int,
    present_seams: Sequence[int],
    axis: Axis = 'horizontal',
    global_sign: int = 1,
    seam_stride: int = 2,
    erased_seams: Sequence[int] | None = None,
    soft_erase_deg: float | None = DEFAULT_SOFT_ERASE_DEG,
) -> tuple[cp_lib.CreasePattern, tuple[int, ...]]:
  """Splits selected seams and overlays a 4-wall barrel onto `cp`."""
  if axis not in ('horizontal', 'vertical'):
    raise ValueError(f"axis must be 'horizontal' or 'vertical', got {axis!r}.")
  if isinstance(global_sign, bool) or global_sign not in (-1, 1):
    raise ValueError(f'global_sign must be -1 or 1, got {global_sign!r}.')
  soft_deg: float | None = None
  if soft_erase_deg is not None:
    soft_deg = _finite('soft_erase_deg', soft_erase_deg)
    if not 0.0 < soft_deg < 1.0:
      raise ValueError(
          f'soft_erase_deg must be None or in (0, 1), got {soft_erase_deg!r}.'
      )

  seams = _select_seams(
      grid_size,
      present_seams,
      seam_stride=seam_stride,
      erased_seams=erased_seams,
  )
  boundaries = (0, *present_seams, grid_size)
  erased_set = set(seams)
  # Soft-erased seams stay outside render_3d's 2 * DEFAULT_TOLERANCE snap band.
  min_clear_g = (
      2.0 * crease_lib.DEFAULT_TOLERANCE * grid_size
      if soft_deg is not None
      else crease_lib.DEFAULT_TOLERANCE * grid_size * _MIN_SEG_FACTOR
  )
  _validate_clearances(
      stations,
      list(itertools.pairwise(boundaries)),
      erased_set,
      grid_size,
      min_clear_g,
  )
  creases_new = _barrel_creases(
      stations, grid_size, boundaries, erased_set, global_sign
  )
  if not creases_new:
    raise ValueError('Barrel profile generated zero creases.')

  inv_grid = 1.0 / float(grid_size)
  src_creases = (
      cp.creases if axis == 'horizontal' else _swap_xy_creases(cp.creases)
  )
  split_creases = _soft_erase_vertical_seams(
      src_creases,
      seam_xs=[x_s * inv_grid for x_s in seams],
      y0=stations[0][0] * inv_grid,
      y1=stations[-1][0] * inv_grid,
      soft_erase_deg=soft_deg,
      tol=max(cp.tolerance, crease_lib.DEFAULT_TOLERANCE),
  )
  if axis == 'vertical':
    split_creases = _swap_xy_creases(split_creases)
    creases_new = _swap_xy_creases(creases_new)

  base_updated = cp_lib.CreasePattern(
      creases=split_creases,
      grid_size=-1,
      light_mode=True,
      tolerance=cp.tolerance,
  )
  shaped = base_updated.update_with_shaping_creases(
      creases_new,
      split_base_by_shaping=True,
      split_shaping_by_base=True,
      split_shaping_by_shaping=True,
  )
  return shaped, seams


# ------------------------------------------------------------------------------
# 4. Toolbox actuator entrypoints.
# ------------------------------------------------------------------------------


def inflate_river_outcome(
    state: state_lib.ShapingState,
    *,
    element_name: str,
    thickness: float = 0.7,
    shape: str | Sequence[Sequence[float]] = 'rounded',
    side: Side = 'top',
    verify_fold: bool = True,
) -> state_lib.ToolOutcome:
  """Inflates a clean straight river into a 4-wall 3D barrel (`ToolOutcome`).

  Args:
    state: Current `ShapingState`.
    element_name: Target `ShapingRiver` name (horizontal or vertical band).
    thickness: Total 3D barrel thickness in grid units (used by preset shapes;
      ignored when `shape` provides explicit `[pos, thickness]` waypoints).
    shape: `'rounded'` (smooth arch), `'box'` (flat plateau), `'diamond'`
      (peaked ridge), or custom `[[pos_0_to_1, thickness], ...]` waypoints.
    side: `'top'` or `'bottom'` paper face inflating outward.
    verify_fold: Whether to validate 3D folding strain via `verify_3d_fold`.

  Returns:
    `ToolOutcome` carrying the updated `ShapingState` and summary note.
  """
  if side not in ('top', 'bottom'):
    raise ValueError(f"side must be 'top' or 'bottom', got {side!r}.")
  elem = state.element(element_name)
  if not isinstance(elem, shaping_elements.ShapingRiver):
    raise ValueError(
        f'inflate_river({element_name}): expected a ShapingRiver, got a flap.'
    )

  band = find_clean_river_band(
      state.pattern, elem, grid_size=state.solving_grid_size
  )
  stations = _build_profile(band.start, band.end, thickness, shape=shape)
  stride = 3 if band.grid_size >= _WIDE_PANEL_GRID_THRESHOLD else 2
  cand, seams = _apply_barrel(
      state.pattern,
      stations,
      grid_size=band.grid_size,
      present_seams=band.present_seams,
      axis=band.axis,
      global_sign=1 if side == 'top' else -1,
      seam_stride=stride,
      soft_erase_deg=DEFAULT_SOFT_ERASE_DEG,
  )

  # Preserve the pre-barrel flat backbone even if a symmetric profile (such as
  # 'diamond') satisfies 2D Kawasaki sector sums.
  prior_bb = state.flat_backbone or (
      overlay_3d.as_flat_backbone(state.pattern)
      if state.pattern.local_flat_foldability()
      else None
  )
  accepted, reason, model = state_lib.accept_pattern(
      state, cand, allow_3d_vertices=True, verify_fold=verify_fold
  )
  if accepted is None:
    raise ValueError(f'inflate_river({element_name}) failed: {reason}')

  out = accepted.replace(flat_backbone=prior_bb)
  strain = f', strain {model.vertex_error:.3f}%' if model is not None else ''
  peak_t = 2.0 * max(s for _, s in stations)
  span_axis = 'y' if band.axis == 'horizontal' else 'x'
  note = (
      f'{element_name}: 4-wall barrel'
      f' {span_axis}=[{band.start:.2f}, {band.end:.2f}]g,'
      f' thickness={peak_t:.2f}g ({len(seams)} seams){strain}.'
  )
  return state_lib.ToolOutcome(state=out, note=note)


@functools.wraps(inflate_river_outcome)
def inflate_river(*args: Any, **kwargs: Any) -> state_lib.ShapingState:
  return inflate_river_outcome(*args, **kwargs).state


__all__ = [
    'Axis',
    'DEFAULT_SOFT_ERASE_DEG',
    'RiverBarrelBand',
    'Side',
    'find_clean_river_band',
    'inflate_river',
    'inflate_river_outcome',
]
