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

"""Unit tests for `bp_pipeline.shaping.inflate_river` (4-wall 3D barrels)."""

import dataclasses
import math
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import bp_pipeline as bp
from bp_pipeline import folder_3d
from bp_pipeline.crease_pattern import crease as crease_lib
from bp_pipeline.crease_pattern import crease_pattern as cp_lib
from bp_pipeline.crease_pattern import point as point_lib
from bp_pipeline.shaping import base_rectangle
from bp_pipeline.shaping import inflate_river
from bp_pipeline.shaping import shaping_elements
from bp_pipeline.shaping import toolbox
import numpy as np


def _make_accordion_cp(
    grid_size: int,
    *,
    central_crease_removed: bool = False,
    axis: inflate_river.Axis = 'horizontal',
) -> cp_lib.CreasePattern:
  """Builds a clean flat-foldable accordion sheet on `[0, 1]^2`."""
  inv_g = 1.0 / float(grid_size)
  creases: list[crease_lib.Crease] = [
      crease_lib.Crease(
          point_lib.Point(x=0.0, y=0.0),
          point_lib.Point(x=1.0, y=0.0),
          fold=crease_lib.Fold.BORDER,
      ),
      crease_lib.Crease(
          point_lib.Point(x=1.0, y=0.0),
          point_lib.Point(x=1.0, y=1.0),
          fold=crease_lib.Fold.BORDER,
      ),
      crease_lib.Crease(
          point_lib.Point(x=1.0, y=1.0),
          point_lib.Point(x=0.0, y=1.0),
          fold=crease_lib.Fold.BORDER,
      ),
      crease_lib.Crease(
          point_lib.Point(x=0.0, y=1.0),
          point_lib.Point(x=0.0, y=0.0),
          fold=crease_lib.Fold.BORDER,
      ),
  ]
  half = grid_size // 2
  fold = crease_lib.Fold.MOUNTAIN
  for x in range(1, grid_size):
    if central_crease_removed and grid_size % 2 == 0 and x == half:
      continue
    if central_crease_removed and grid_size % 2 == 0 and x > half:
      # Mirror polarity across the open central bridge.
      dist = x - half
      use_fold = (
          crease_lib.Fold.MOUNTAIN
          if (half - dist) % 2 == 1
          else crease_lib.Fold.VALLEY
      )
    else:
      use_fold = fold
      fold = fold.flip()
    p1 = (
        point_lib.Point(x=x * inv_g, y=0.0)
        if axis == 'horizontal'
        else point_lib.Point(x=0.0, y=x * inv_g)
    )
    p2 = (
        point_lib.Point(x=x * inv_g, y=1.0)
        if axis == 'horizontal'
        else point_lib.Point(x=1.0, y=x * inv_g)
    )
    creases.append(
        crease_lib.Crease(p1, p2, fold=use_fold, fold_percent=1.0)
    )
  return cp_lib.CreasePattern(creases=creases, grid_size=grid_size)


def _max_internal_holonomy(cp: cp_lib.CreasePattern) -> float:
  eye = np.eye(3, dtype=float)
  errs = [
      float(np.linalg.norm(v.rotation_matrix - eye))
      for v in cp.vertices
      if v.internal
  ]
  return max(errs) if errs else 0.0


def _base_maekawa_violations(fold_dict: dict[str, object]) -> tuple[int, int]:
  """Counts interior `edges_bp:baseFoldAngle` Maekawa & shaping violations."""
  v2 = fold_dict['file_frames'][0]['vertices_coords']
  edges = fold_dict['edges_vertices']
  assigns = fold_dict['edges_assignment']
  shaping = fold_dict['edges_bp:shaping']
  base_ang = fold_dict['edges_bp:baseFoldAngle']

  inconsistent = sum(
      1
      for a, sh, ba in zip(assigns, shaping, base_ang, strict=True)
      if a in ('M', 'V') and bool(sh) != (abs(ba) < 1e-6)
  )
  border_verts: set[int] = set()
  for (u, w), a in zip(edges, assigns, strict=True):
    if a == 'B':
      border_verts.add(u)
      border_verts.add(w)
  for idx, (x, y) in enumerate(v2):
    if x <= 1e-5 or x >= 1.0 - 1e-5 or y <= 1e-5 or y >= 1.0 - 1e-5:
      border_verts.add(idx)

  m_cnt: dict[int, int] = {}
  v_cnt: dict[int, int] = {}
  for (u, w), ba in zip(edges, base_ang, strict=True):
    if ba == -180.0:
      m_cnt[u] = m_cnt.get(u, 0) + 1
      m_cnt[w] = m_cnt.get(w, 0) + 1
    elif ba == 180.0:
      v_cnt[u] = v_cnt.get(u, 0) + 1
      v_cnt[w] = v_cnt.get(w, 0) + 1

  viols = sum(
      1
      for vid in set(m_cnt) | set(v_cnt)
      if vid not in border_verts
      and abs(m_cnt.get(vid, 0) - v_cnt.get(vid, 0)) != 2
  )
  return viols, inconsistent


def _solve_human(
    *, remove_central_crease: bool = False
) -> bp.SolvedCreasePattern:
  sf = bp.load_example('HUMAN_SIMPLE')
  design = bp.prepare(sf)
  packed = bp.pack(
      design,
      bp.PackingTaskConfig(
          packing_config=bp.PackingConfig(
              use_level_shifter=False,
              enforce_proximity_constraints=False,
          ),
          max_retries=5,
          max_cps_per_grid_size=1,
          max_number_of_cps=1,
          sweep_timeout_seconds=20.0,
      ),
  )
  cfg = bp.SolverConfig(
      max_steps=1500,
      max_time_limit=20.0,
      max_number_of_cps=1,
      disallow_trapping_edge_flaps=True,
      hinges_from_stick_figure=False,
      remove_central_crease=remove_central_crease,
      up_down_method='flaps_down',
  )
  return bp.solve_best(packed, cfg)


class InflateRiverGeometryTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='closed_center_even_half_rounded',
          grid_size=12,
          central_crease_removed=False,
          shape='rounded',
          thickness=0.80,
          seam_stride=2,
          global_sign=1,
      ),
      dict(
          testcase_name='closed_center_odd_half_box',
          grid_size=10,
          central_crease_removed=False,
          shape='box',
          thickness=0.90,
          seam_stride=2,
          global_sign=-1,
      ),
      dict(
          testcase_name='open_center_even_half_rounded',
          grid_size=12,
          central_crease_removed=True,
          shape='rounded',
          thickness=0.80,
          seam_stride=2,
          global_sign=1,
      ),
      dict(
          testcase_name='open_center_stride3_deep_box',
          grid_size=16,
          central_crease_removed=True,
          shape='box',
          thickness=1.50,
          seam_stride=3,
          global_sign=1,
      ),
      dict(
          testcase_name='open_center_odd_half_diamond',
          grid_size=14,
          central_crease_removed=True,
          shape='diamond',
          thickness=0.70,
          seam_stride=2,
          global_sign=-1,
      ),
      dict(
          testcase_name='odd_grid_mirror_symmetric',
          grid_size=9,
          central_crease_removed=False,
          shape='rounded',
          thickness=0.70,
          seam_stride=2,
          global_sign=1,
          axis='horizontal',
      ),
      dict(
          testcase_name='vertical_even_rounded',
          grid_size=12,
          central_crease_removed=False,
          shape='rounded',
          thickness=0.80,
          seam_stride=2,
          global_sign=1,
          axis='vertical',
      ),
      dict(
          testcase_name='vertical_odd_box_stride3',
          grid_size=11,
          central_crease_removed=False,
          shape='box',
          thickness=1.20,
          seam_stride=3,
          global_sign=-1,
          axis='vertical',
      ),
  )
  def test_standalone_4wall_barrel_exact_holonomy_and_thickness(
      self,
      grid_size: int,
      central_crease_removed: bool,
      shape: str,
      thickness: float,
      seam_stride: int,
      global_sign: int,
      axis: inflate_river.Axis = 'horizontal',
  ):
    base_cp = _make_accordion_cp(
        grid_size,
        central_crease_removed=central_crease_removed,
        axis=axis,
    )
    half = grid_size // 2
    present = tuple(
        x
        for x in range(1, grid_size)
        if not (central_crease_removed and grid_size % 2 == 0 and x == half)
    )
    stations = inflate_river._build_profile(
        2.0, grid_size - 2.0, thickness, shape=shape
    )
    # Hard-erased seams satisfy exact Belcastro-Hull holonomy (< 1e-10).
    exact_shaped, exact_seams = inflate_river._apply_barrel(
        base_cp,
        stations,
        grid_size=grid_size,
        present_seams=present,
        axis=axis,
        global_sign=global_sign,
        seam_stride=seam_stride,
        soft_erase_deg=None,
    )
    self.assertNotEmpty(exact_seams)
    self.assertEqual(
        exact_seams, tuple(sorted(grid_size - x for x in exact_seams))
    )
    self.assertLess(_max_internal_holonomy(exact_shaped), 1e-10)
    exact_folded = folder_3d.fold_3d(exact_shaped)
    self.assertLess(exact_folded.vertex_error, 1e-3)

    # Soft-erased seams (0.001 deg) introduce only a ~2.47e-5 residual.
    shaped, seams = inflate_river._apply_barrel(
        base_cp,
        stations,
        grid_size=grid_size,
        present_seams=present,
        axis=axis,
        global_sign=global_sign,
        seam_stride=seam_stride,
        soft_erase_deg=inflate_river.DEFAULT_SOFT_ERASE_DEG,
    )
    self.assertEqual(seams, exact_seams)
    self.assertLess(_max_internal_holonomy(shaped), 5e-5)

    folded = folder_3d.fold_3d(shaped)
    self.assertLess(folded.vertex_error, 1e-3)

    # Verify real 3D thickness (~thickness / grid_size) along the sheet normal.
    z_span = float(np.ptp(folded.vertices_3d[:, 2]))
    expected_thickness = thickness / float(grid_size)
    self.assertAlmostEqual(
        z_span, expected_thickness, delta=0.02 * expected_thickness + 1e-4
    )

  def test_custom_shape_waypoints_and_validation(self):
    pts = [(0.0, 0.0), (0.2, 0.70), (0.5, 1.20), (0.8, 0.70), (1.0, 0.0)]
    stations = inflate_river._build_profile(4.0, 9.0, 0.0, shape=pts)
    self.assertLen(stations, 5)
    self.assertAlmostEqual(stations[2][0], 6.5)
    self.assertAlmostEqual(stations[2][1], 0.60)

    # Slope > 44.8 deg must raise ValueError.
    with self.assertRaisesRegex(ValueError, 'slope'):
      inflate_river._build_profile(0.0, 0.5, 0.8, shape='box')

    # Interior zero-thickness stations (which would emit duplicate 90 deg
    # creases on erased seams) and non-finite inputs must raise ValueError.
    with self.assertRaisesRegex(ValueError, 'Interior custom shape'):
      inflate_river._build_profile(
          2.0,
          8.0,
          0.0,
          shape=[(0.0, 0.0), (0.3, 0.0), (0.6, 0.70), (1.0, 0.0)],
      )
    with self.assertRaisesRegex(ValueError, 'finite'):
      inflate_river._build_profile(2.0, 8.0, math.nan)
    with self.assertRaisesRegex(ValueError, 'Unsupported shape'):
      inflate_river._build_profile(2.0, 8.0, 0.7, shape='oval')

    # Integral floats (e.g. from JS/JSON number inputs) are accepted for
    # integer-valued options while fractional floats are rejected.
    self.assertEqual(
        inflate_river._select_seams(9, range(1, 9), seam_stride=2.0),
        (1, 3, 6, 8),
    )
    with self.assertRaisesRegex(ValueError, 'integer'):
      inflate_river._select_seams(9, range(1, 9), seam_stride=2.5)

  def test_clearance_and_parameter_guards(self):
    base_cp = _make_accordion_cp(28)
    cols = tuple(range(1, 28))

    # Adjacent erased seams must leave > min_clear between the two ribs.
    stations_wide = inflate_river._build_profile(4.0, 10.0, 0.98)
    with self.assertRaisesRegex(ValueError, 'Adjacent erased seams'):
      inflate_river._apply_barrel(
          base_cp,
          stations_wide,
          grid_size=28,
          present_seams=cols,
          erased_seams=[4, 5],
          soft_erase_deg=None,
      )

    # Hard-erased ribs still enforce Point.isclose clearance against intact
    # seams so vertices cannot collapse onto an adjacent vertical crease.
    stations_tight = inflate_river._build_profile(4.0, 10.0, 1.98)
    with self.assertRaisesRegex(ValueError, 'clearance'):
      inflate_river._apply_barrel(
          base_cp,
          stations_tight,
          grid_size=28,
          present_seams=cols,
          soft_erase_deg=None,
      )

    # Stations touching the paper border y=0 or y=G are rejected.
    stations_border = inflate_river._build_profile(0.0, 6.0, 0.70)
    with self.assertRaisesRegex(ValueError, 'border clearance'):
      inflate_river._apply_barrel(
          base_cp,
          stations_border,
          grid_size=28,
          present_seams=cols,
          soft_erase_deg=None,
      )

    # Reject bool global_sign and non-positive soft_erase_deg.
    stations_ok = inflate_river._build_profile(4.0, 10.0, 0.70)
    with self.assertRaisesRegex(ValueError, 'global_sign'):
      inflate_river._apply_barrel(
          base_cp,
          stations_ok,
          grid_size=28,
          present_seams=cols,
          global_sign=True,
      )
    with self.assertRaisesRegex(ValueError, 'soft_erase_deg'):
      inflate_river._apply_barrel(
          base_cp,
          stations_ok,
          grid_size=28,
          present_seams=cols,
          soft_erase_deg=0.0,
      )

  def test_find_clean_river_band_splits_across_grid_line_and_merges_rects(self):
    gs = 10
    inv_g = 1.0 / float(gs)
    base_cp = _make_accordion_cp(gs)
    horiz_river = shaping_elements.ShapingRiver(
        name='torso_band',
        bank_1=[
            crease_lib.Crease(
                point_lib.Point(x=0.0, y=2 * inv_g),
                point_lib.Point(x=1.0, y=2 * inv_g),
                fold=crease_lib.Fold.HINGE,
            ),
        ],
        bank_2=[
            crease_lib.Crease(
                point_lib.Point(x=0.0, y=8 * inv_g),
                point_lib.Point(x=1.0, y=8 * inv_g),
                fold=crease_lib.Fold.HINGE,
            ),
        ],
        width=6,
        grid_size=gs,
    )
    band = inflate_river.find_clean_river_band(
        base_cp, horiz_river, grid_size=gs
    )
    self.assertEqual(band.axis, 'horizontal')
    self.assertEqual((band.raw_start, band.raw_end), (2.0, 8.0))

    # Multi-rectangle full-width horizontal union ([0, 0.5] U [0.5, 1.0]).
    split_rect_river = types.SimpleNamespace(
        name='split_rects',
        grid_size=gs,
        covering_rectangles=(
            base_rectangle.Rectangle(
                name='left',
                x_start=0.0,
                y_start=2 * inv_g,
                x_len=0.5,
                y_len=6 * inv_g,
            ),
            base_rectangle.Rectangle(
                name='right',
                x_start=0.5,
                y_start=2 * inv_g,
                x_len=0.5,
                y_len=6 * inv_g,
            ),
        ),
    )
    merged_band = inflate_river.find_clean_river_band(
        base_cp, split_rect_river, grid_size=gs
    )
    self.assertEqual(merged_band.axis, 'horizontal')
    self.assertEqual((merged_band.raw_start, merged_band.raw_end), (2.0, 8.0))

    # Inject a horizontal crease right on integer grid line y = 4.0 inside the
    # river; clean runs must split into [2, 4] and [4, 8] and pick [4, 8] with
    # an automatic inset away from y = 4.0.
    horiz = crease_lib.Crease(
        point_lib.Point(x=0.0, y=4 * inv_g),
        point_lib.Point(x=1.0, y=4 * inv_g),
        fold=crease_lib.Fold.MOUNTAIN,
        fold_percent=1.0,
    )
    divided_cp = cp_lib.CreasePattern(
        creases=list(base_cp.creases) + [horiz],
        grid_size=-1,
        light_mode=True,
        tolerance=base_cp.tolerance,
    )
    split_band = inflate_river.find_clean_river_band(
        divided_cp, horiz_river, grid_size=gs
    )
    self.assertEqual((split_band.raw_start, split_band.raw_end), (4.0, 8.0))
    self.assertGreater(split_band.start, 4.0)

    # Explicit margin=0.0 on a boundary touched by a horizontal crease fails.
    with self.assertRaisesRegex(ValueError, 'margin=0.0'):
      inflate_river.find_clean_river_band(
          divided_cp, horiz_river, grid_size=gs, margin=0.0
      )

  def test_vertical_river_band_discovery_and_grid_line_split(self):
    gs = 10
    inv_g = 1.0 / float(gs)
    vert_cp = _make_accordion_cp(gs, axis='vertical')
    vert_river = shaping_elements.ShapingRiver(
        name='vert_torso',
        bank_1=[
            crease_lib.Crease(
                point_lib.Point(x=2 * inv_g, y=0.0),
                point_lib.Point(x=2 * inv_g, y=1.0),
                fold=crease_lib.Fold.HINGE,
            ),
        ],
        bank_2=[
            crease_lib.Crease(
                point_lib.Point(x=8 * inv_g, y=0.0),
                point_lib.Point(x=8 * inv_g, y=1.0),
                fold=crease_lib.Fold.HINGE,
            ),
        ],
        width=6,
        grid_size=gs,
    )
    band = inflate_river.find_clean_river_band(
        vert_cp, vert_river, grid_size=gs
    )
    self.assertEqual(band.axis, 'vertical')
    self.assertEqual((band.raw_start, band.raw_end), (2.0, 8.0))
    self.assertEqual(band.present_seams, tuple(range(1, gs)))

    # Inject a vertical crease on x = 4.0; runs must split into [2, 4] and
    # [4, 8], picking [4, 8] with auto-inset > 4.0 and rejecting margin=0.0.
    vert_div = crease_lib.Crease(
        point_lib.Point(x=4 * inv_g, y=0.0),
        point_lib.Point(x=4 * inv_g, y=1.0),
        fold=crease_lib.Fold.MOUNTAIN,
        fold_percent=1.0,
    )
    divided_cp = cp_lib.CreasePattern(
        creases=list(vert_cp.creases) + [vert_div],
        grid_size=-1,
        light_mode=True,
        tolerance=vert_cp.tolerance,
    )
    split_band = inflate_river.find_clean_river_band(
        divided_cp, vert_river, grid_size=gs
    )
    self.assertEqual(split_band.axis, 'vertical')
    self.assertEqual((split_band.raw_start, split_band.raw_end), (4.0, 8.0))
    self.assertGreater(split_band.start, 4.0)
    with self.assertRaisesRegex(ValueError, 'margin=0.0'):
      inflate_river.find_clean_river_band(
          divided_cp, vert_river, grid_size=gs, margin=0.0
      )

    # Dual-axis river: vertical clean span [3, 8] (5g) beats horizontal [1, 3].
    dual_river = types.SimpleNamespace(
        name='dual_axis',
        grid_size=gs,
        covering_rectangles=(
            base_rectangle.Rectangle(
                name='h_strip',
                x_start=0.0,
                y_start=1 * inv_g,
                x_len=1.0,
                y_len=2 * inv_g,
            ),
            base_rectangle.Rectangle(
                name='v_strip',
                x_start=3 * inv_g,
                y_start=0.0,
                x_len=5 * inv_g,
                y_len=1.0,
            ),
        ),
    )
    dual_band = inflate_river.find_clean_river_band(
        vert_cp, dual_river, grid_size=gs
    )
    self.assertEqual(dual_band.axis, 'vertical')
    self.assertEqual((dual_band.raw_start, dual_band.raw_end), (3.0, 8.0))


class InflateRiverToolboxIntegrationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='closed_center', remove_central_crease=False),
      dict(testcase_name='open_center', remove_central_crease=True),
  )
  def test_apply_shaping_tool_inflate_river_and_base_maekawa(
      self, remove_central_crease: bool
  ):
    solved = _solve_human(remove_central_crease=remove_central_crease)
    state = bp.ShapingState.from_solved(solved)
    probed = bp.probe_shaping(state, ['torso', 'left_arm'])
    self.assertIn('inflate_river', probed['torso']['available_tools'])
    self.assertNotIn('inflate_river', probed['left_arm']['available_tools'])

    before_model = folder_3d.fold_3d(state.pattern)
    before_z = float(np.ptp(before_model.vertices_3d[:, 2]))

    boxed_state, res = bp.apply_shaping_tool(
        state,
        'inflate_river',
        {'element_name': 'torso', 'thickness': 0.7, 'shape': 'rounded'},
    )
    self.assertTrue(res.ok, msg=res.message)
    self.assertGreater(
        len(boxed_state.pattern.creases), len(state.pattern.creases)
    )
    self.assertLess(_max_internal_holonomy(boxed_state.pattern), 5e-5)

    # Probe no longer advertises inflate_river on an already-inflated river.
    probed_after = bp.probe_shaping(boxed_state, ['torso'])
    self.assertNotIn('inflate_river', probed_after['torso']['available_tools'])

    # Opposite side ('bottom') and 'box' preset succeed with clean folding.
    bottom_state, bottom_res = bp.apply_shaping_tool(
        state,
        'inflate_river',
        {
            'element_name': 'torso',
            'thickness': 0.7,
            'shape': 'box',
            'side': 'bottom',
        },
    )
    self.assertTrue(bottom_res.ok, msg=bottom_res.message)
    self.assertLess(_max_internal_holonomy(bottom_state.pattern), 5e-5)

    after_model = folder_3d.fold_3d(boxed_state.pattern)
    self.assertLess(after_model.vertex_error, 1e-3)
    after_z = float(np.ptp(after_model.vertices_3d[:, 2]))
    self.assertGreater(after_z, before_z + 0.02)

    # Studio Act-I contract: 0 baseMaekawaViol and 0 shaping inconsistencies.
    shaped_bus = boxed_state.to_shaped(solved)
    fold_dict = bp.mesh_to_fold_dict(
        bp.build_folded_mesh_3d(shaped_bus), 'human_boxed'
    )
    viols, incon = _base_maekawa_violations(fold_dict)
    self.assertEqual(viols, 0)
    self.assertEqual(incon, 0)

    # Calling inflate_river a second time on an already-inflated river fails.
    again_state, again_res = bp.apply_shaping_tool(
        boxed_state,
        'inflate_river',
        {'element_name': 'torso', 'thickness': 0.7},
    )
    self.assertFalse(again_res.ok)
    self.assertLen(
        again_state.pattern.creases, len(boxed_state.pattern.creases)
    )

  def test_inflate_river_rejects_flap_apply_symmetric_and_diagonal_interference(
      self,
  ):
    solved = _solve_human(remove_central_crease=False)
    state = bp.ShapingState.from_solved(solved)

    # Rejects flaps and invalid side values.
    st_flap, res_flap = bp.apply_shaping_tool(
        state, 'inflate_river', {'element_name': 'left_arm', 'thickness': 0.7}
    )
    self.assertFalse(res_flap.ok)
    self.assertIn('ShapingRiver', res_flap.message)
    self.assertIs(st_flap.pattern, state.pattern)

    _, res_side = bp.apply_shaping_tool(
        state, 'inflate_river', {'element_name': 'torso', 'side': 'left'}
    )
    self.assertFalse(res_side.ok)
    self.assertIn('side', res_side.message)

    # Rejects wrapping in apply_symmetric (inflate_river is already symmetric).
    _, res_sym = bp.apply_shaping_tool(
        state,
        'apply_symmetric',
        {'tool': 'inflate_river', 'element_name': 'torso'},
    )
    self.assertFalse(res_sym.ok)
    self.assertIn('global/multi-element', res_sym.message)

    # Inject a diagonal crease across the torso river and verify rejection.
    torso = state.element('torso')
    band = inflate_river.find_clean_river_band(
        state.pattern, torso, grid_size=state.solving_grid_size
    )
    inv_g = 1.0 / float(band.grid_size)
    diag = crease_lib.Crease(
        point_lib.Point(x=2.0 * inv_g, y=band.raw_start * inv_g),
        point_lib.Point(x=4.0 * inv_g, y=band.raw_end * inv_g),
        fold=crease_lib.Fold.MOUNTAIN,
        fold_percent=1.0,
    )
    dirty_cp = cp_lib.CreasePattern(
        creases=list(state.pattern.creases) + [diag],
        grid_size=-1,
        light_mode=True,
        tolerance=state.pattern.tolerance,
    )
    dirty_state = dataclasses.replace(state, pattern=dirty_cp)
    with self.assertRaisesRegex(ValueError, 'diagonal'):
      inflate_river.find_clean_river_band(
          dirty_state.pattern, torso, grid_size=dirty_state.solving_grid_size
      )

  def test_inflate_river_verify_fold_rollback_and_composition(self):
    solved = _solve_human(remove_central_crease=False)
    state = bp.ShapingState.from_solved(solved)

    # Rollback when verify_3d_fold reports excessive strain.
    with mock.patch.object(
        inflate_river.state_lib,
        'verify_3d_fold',
        autospec=True,
        return_value=(False, 'synthetic strain failure', None),
    ):
      rolled_state, res = bp.apply_shaping_tool(
          state,
          'inflate_river',
          {'element_name': 'torso', 'thickness': 0.7, 'verify_fold': True},
      )
    self.assertFalse(res.ok)
    self.assertIn('synthetic strain failure', res.message)
    self.assertIs(rolled_state.pattern, state.pattern)

    # Symmetric 'diamond' shape must preserve pre-barrel flat_backbone so
    # downstream 2D folds replay cleanly.
    tri_boxed, tri_res = bp.apply_shaping_tool(
        state,
        'inflate_river',
        {'element_name': 'torso', 'thickness': 0.7, 'shape': 'diamond'},
    )
    self.assertTrue(tri_res.ok, msg=tri_res.message)
    self.assertIsNotNone(tri_boxed.flat_backbone)
    self.assertLen(tri_boxed.flat_backbone.creases, len(state.pattern.creases))

    # Compose inflate_river followed by a 2D limb fold (3D overlay replay).
    boxed, res1 = bp.apply_shaping_tool(
        state,
        'inflate_river',
        {'element_name': 'torso', 'thickness': 0.7},
    )
    self.assertTrue(res1.ok, msg=res1.message)
    composed, res2 = bp.apply_shaping_tool(
        boxed,
        'simple_fold',
        {
            'element_name': 'left_arm',
            'angle': 45.0,
            'depth': 0.0,
            'verify_fold': True,
        },
    )
    self.assertTrue(res2.ok, msg=res2.message)
    model = folder_3d.fold_3d(composed.pattern)
    self.assertLess(model.vertex_error, 1e-2)
    self.assertGreater(float(np.ptp(model.vertices_3d[:, 2])), 0.02)

    # Verify direct toolbox export `toolbox.inflate_river`.
    direct = toolbox.inflate_river(state, element_name='torso', thickness=0.7)
    self.assertGreater(len(direct.pattern.creases), len(state.pattern.creases))

  def test_inflate_river_outcome_vertical_transposed_model(self):
    solved = _solve_human(remove_central_crease=False)
    state = bp.ShapingState.from_solved(solved)
    torso = state.element('torso')
    self.assertIsInstance(torso, shaping_elements.ShapingRiver)

    # Transpose the solved crease pattern and torso banks into a vertical river.
    vert_cp = cp_lib.CreasePattern(
        creases=inflate_river._swap_xy_creases(state.pattern.creases),
        grid_size=state.solving_grid_size,
        light_mode=True,
        tolerance=state.pattern.tolerance,
    )
    vert_torso = shaping_elements.ShapingRiver(
        name=torso.name,
        bank_1=inflate_river._swap_xy_creases(torso.bank_1),
        bank_2=inflate_river._swap_xy_creases(torso.bank_2),
        width=torso.width,
        grid_size=torso.grid_size,
    )
    vert_state = dataclasses.replace(
        state, pattern=vert_cp, base_pattern=vert_cp
    )
    with mock.patch.object(
        type(vert_state),
        'element',
        autospec=True,
        return_value=vert_torso,
    ):
      outcome = inflate_river.inflate_river_outcome(
          vert_state,
          element_name='torso',
          thickness=0.7,
          shape='rounded',
          verify_fold=True,
      )
    self.assertIn('x=[', outcome.note)
    self.assertLess(_max_internal_holonomy(outcome.state.pattern), 5e-5)
    before_z = float(np.ptp(folder_3d.fold_3d(vert_cp).vertices_3d[:, 2]))
    after_model = folder_3d.fold_3d(outcome.state.pattern)
    self.assertLess(after_model.vertex_error, 1e-3)
    self.assertGreater(
        float(np.ptp(after_model.vertices_3d[:, 2])), before_z + 0.02
    )


if __name__ == '__main__':
  absltest.main()
