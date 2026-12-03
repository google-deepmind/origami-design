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

"""Tests for the FOLD export of 3D folded meshes."""

from absl.testing import absltest
import bp_pipeline as bp
from bp_pipeline import folder_3d as fold_3d
from bp_pipeline import render_3d
from bp_pipeline.crease_pattern import crease as crease_lib
from bp_pipeline.crease_pattern import crease_pattern as cp_lib
from bp_pipeline.crease_pattern import point as point_lib
import fold_checks
import numpy as np


class MeshToFoldDictTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.result = bp.fold('cat', preset='demo', shape=True)
    cls.fold = bp.build_folded_mesh_3d(cls.result.shaped).to_fold_dict('cat')

  def test_flat_frame_is_the_unit_sheet_with_counter_clockwise_faces(self):
    flat, _ = fold_checks.frames(self.fold)
    areas = fold_checks.face_areas(self.fold)

    np.testing.assert_allclose(flat.min(axis=0), [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(flat.max(axis=0), [1.0, 1.0], atol=1e-6)
    self.assertGreater(areas.min(), 0.0)
    self.assertAlmostEqual(areas.sum(), 1.0, places=5)

  def test_folded_frame_folds_the_flat_frame_by_the_fold_angles(self):
    errors = fold_checks.fold_angle_errors(self.fold)

    # Without partly folded creases, a mirrored folded frame would pass too.
    self.assertTrue(fold_checks.partly_folded_creases(self.fold).any())
    self.assertLess(np.nanmax(errors), 1.0)
    self.assertLess(fold_checks.mean_strain(self.fold), 1e-4)

  def test_regions_are_the_flaps_and_rivers_of_the_packing(self):
    regions = self.fold['file_bp:regions']
    faces_region = self.fold['faces_bp:region']

    self.assertEqual(
        self.fold['file_bp:gridSize'], self.result.packed.grid_size
    )
    region_sticks = []
    for region in regions:
      region_sticks.extend(region['sticks'])
    self.assertCountEqual(
        region_sticks,
        [stick.name for stick in bp.load_example('cat').children],
    )
    self.assertContainsSubset(
        {region['kind'] for region in regions}, {'flap', 'river', 'reserved'}
    )
    self.assertLen(faces_region, len(self.fold['faces_vertices']))
    # The flaps and rivers tile the sheet, so every face lies in one of them
    # and none of them is left without faces.
    self.assertCountEqual(set(faces_region), range(len(regions)))

    grid_size = self.fold['file_bp:gridSize']
    flat, _ = fold_checks.frames(self.fold)
    covered = np.zeros((grid_size, grid_size), dtype=int)
    for region in regions:
      self.assertIn('rects', region)
      self.assertNotEmpty(region['rects'])
      for rect in region['rects']:
        self.assertLen(rect, 4)
        rx, ry, rw, rh = rect
        self.assertTrue(
            all(isinstance(v, int) and not isinstance(v, bool) for v in rect)
        )
        self.assertGreaterEqual(rx, 0)
        self.assertGreaterEqual(ry, 0)
        self.assertGreater(rw, 0)
        self.assertGreater(rh, 0)
        self.assertLessEqual(rx + rw, grid_size)
        self.assertLessEqual(ry + rh, grid_size)
        covered[ry : ry + rh, rx : rx + rw] += 1
    np.testing.assert_array_equal(covered, 1)

    for face, r_idx in zip(self.fold['faces_vertices'], faces_region):
      cx, cy = flat[face].mean(axis=0) * grid_size
      self.assertTrue(
          any(
              rx - 1e-3 <= cx <= rx + rw + 1e-3
              and ry - 1e-3 <= cy <= ry + rh + 1e-3
              for rx, ry, rw, rh in regions[r_idx]['rects']
          ),
          f'Face centroid ({cx}, {cy}) outside region {r_idx} rects',
      )

  def test_shaping_marks_folded_creases_that_the_solved_base_lacks(self):
    shaping = np.asarray(self.fold['edges_bp:shaping'])
    base_angles = np.asarray(self.fold['edges_bp:baseFoldAngle'])
    assignments = np.asarray(self.fold['edges_assignment'])
    solved = bp.build_folded_mesh_3d(self.result.solved).to_fold_dict('cat')

    self.assertLen(shaping, len(assignments))
    self.assertLen(base_angles, len(assignments))
    self.assertTrue(np.isin(assignments[shaping], ['M', 'V']).all())
    self.assertTrue(shaping.any())
    self.assertTrue(np.all(base_angles[shaping] == 0.0))
    self.assertTrue(np.isin(base_angles, [-180.0, 0.0, 180.0]).all())
    self.assertTrue(np.any(base_angles == -180.0))
    self.assertTrue(np.any(base_angles == 180.0))
    self.assertTrue(np.all(base_angles[assignments == 'B'] == 0.0))
    # Unchanged base creases keep their solved mountain (-180) or valley (+180)
    # sign.
    kept_m = ~shaping & (assignments == 'M') & (base_angles != 0.0)
    kept_v = ~shaping & (assignments == 'V') & (base_angles != 0.0)
    self.assertGreater(np.mean(base_angles[kept_m] == -180.0), 0.8)
    self.assertGreater(np.mean(base_angles[kept_v] == 180.0), 0.8)
    # The creases kept from the base lie on creases of the base, so together
    # they cannot be longer.
    folded_creases = np.isin(assignments, ['M', 'V'])
    self.assertLessEqual(
        _total_length(self.fold, folded_creases & ~shaping),
        _total_length(solved, np.isin(solved['edges_assignment'], ['M', 'V']))
        + 1e-6,
    )
    self.assertNotIn('edges_bp:shaping', solved)
    self.assertNotIn('edges_bp:baseFoldAngle', solved)

  def test_mesh_of_a_bare_crease_pattern_has_no_pipeline_properties(self):
    mesh = bp.build_folded_mesh_3d(self.result.shaped.creases)

    fold = mesh.to_fold_dict('cat')

    fold_checks.frames(fold)
    self.assertEmpty([key for key in fold if 'bp:' in key])

  def test_folded_frame_shares_proper_so3_handedness_with_folder_3d(self):
    model = fold_3d.fold_3d(
        self.result.shaped.creases,
        vert_tol=0.001,
        add_border=True,
        merge_collinear=False,
        strict=False,
    )
    src = model.vertices_3d - model.vertices_3d.mean(axis=0)
    dst = np.asarray(self.fold['vertices_coords'], dtype=float)
    dst = dst - dst.mean(axis=0)
    self.assertEqual(src.shape, dst.shape)
    u, _, vt = np.linalg.svd(src.T @ dst)
    rot = u @ vt
    self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=5)
    np.testing.assert_allclose(src @ rot, dst, atol=2e-5)

  def test_base_fold_angle_preserves_solved_sign_across_flipped_shaping_crease(
      self,
  ):
    base_cp = cp_lib.CreasePattern([
        crease_lib.Crease(
            point_lib.Point(x=0.25, y=0.0),
            point_lib.Point(x=0.25, y=1.0),
            fold=crease_lib.Fold.MOUNTAIN,
        ),
        crease_lib.Crease(
            point_lib.Point(x=0.5, y=0.0),
            point_lib.Point(x=0.5, y=1.0),
            fold=crease_lib.Fold.VALLEY,
        ),
        crease_lib.Crease(
            point_lib.Point(x=0.0, y=0.0),
            point_lib.Point(x=1.0, y=0.0),
            fold=crease_lib.Fold.BORDER,
        ),
    ])
    verts_2d = (
        (-0.25, -0.5),
        (-0.25, 0.5),
        (0.0, -0.5),
        (0.0, 0.5),
        (0.25, -0.5),
        (0.25, 0.5),
        (-0.5, -0.5),
        (0.5, -0.5),
    )
    edges = ((0, 1), (2, 3), (4, 5), (0, 1), (4, 4))
    # Edge 0 was a base mountain (-180) flipped to 'V' in shaping; edge 1 is a
    # base valley (+180); edge 2 is a shaping-added 'M'; edge 3 is a border 'B'
    # segment; edge 4 is a zero-length 'M' edge.
    added, base_angles = render_3d._classify_base_edges(  # pylint: disable=protected-access
        verts_2d, edges, ('V', 'V', 'M', 'B', 'M'), base_cp
    )
    self.assertEqual(added, (False, False, True, False, False))
    self.assertEqual(base_angles, (-180.0, 180.0, 0.0, 0.0, 0.0))

  def test_classify_base_edges_keeps_snapped_subsegments_and_dedups_overlaps(
      self,
  ):
    base_cp = cp_lib.CreasePattern(
        [
            crease_lib.Crease(
                point_lib.Point(x=0.75, y=0.0),
                point_lib.Point(x=0.75, y=0.5),
                fold=crease_lib.Fold.MOUNTAIN,
            ),
            crease_lib.Crease(
                point_lib.Point(x=0.75, y=0.5),
                point_lib.Point(x=0.75, y=1.0),
                fold=crease_lib.Fold.MOUNTAIN,
            ),
            # Duplicate half-segment on `x = 0.25`: must not double-count to
            # cover `[0.0, 1.0]`.
            crease_lib.Crease(
                point_lib.Point(x=0.25, y=0.0),
                point_lib.Point(x=0.25, y=0.5),
                fold=crease_lib.Fold.VALLEY,
            ),
            crease_lib.Crease(
                point_lib.Point(x=0.25, y=0.0),
                point_lib.Point(x=0.25, y=0.45),
                fold=crease_lib.Fold.VALLEY,
            ),
        ],
        grid_size=28,
    )
    vertices_2d = [
        (0.25, -0.10),
        (0.2504, -0.05),
        (0.25, 0.10),
        (0.10, 0.0),
        (0.25, 0.0),
        (-0.25, -0.5),
        (-0.25, 0.5),
    ]
    edges = [(0, 1), (0, 2), (3, 4), (5, 6)]
    assignments = ['V', 'M', 'V', 'V']
    added, base_angles = render_3d._classify_base_edges(  # pylint: disable=protected-access
        vertices_2d, edges, assignments, base_cp
    )
    self.assertEqual(added, (False, False, True, True))
    self.assertEqual(base_angles, (-180.0, -180.0, 0.0, 0.0))

  def test_candidate_root_rects_prefers_root_flap_when_root_is_leaf(self):
    tree = {
        'name': 'bridge_twins',
        'category': 'humans',
        'complexity': 1,
        'root': 'bridge',
        'children': [
            {
                'name': 'bridge',
                'start': 'j0',
                'end': 'j_top',
                'azimuth_angle': 0,
                'elevation_angle': 0,
                'length': 1,
                'width': 2,
            },
            {
                'name': 'arm_l',
                'start': 'j0',
                'end': 'j_l',
                'azimuth_angle': 90,
                'elevation_angle': 0,
                'length': 2,
                'width': 1,
            },
            {
                'name': 'hand_l',
                'start': 'j_l',
                'end': 'j_hl',
                'azimuth_angle': 90,
                'elevation_angle': -45,
                'length': 2,
                'width': 1,
            },
            {
                'name': 'arm_r',
                'start': 'j0',
                'end': 'j_r',
                'azimuth_angle': -90,
                'elevation_angle': 0,
                'length': 2,
                'width': 1,
            },
            {
                'name': 'hand_r',
                'start': 'j_r',
                'end': 'j_hr',
                'azimuth_angle': -90,
                'elevation_angle': -45,
                'length': 2,
                'width': 1,
            },
        ],
    }
    packed = bp.pack(bp.prepare(tree))
    rects = render_3d._candidate_root_rects(packed)  # pylint: disable=protected-access
    self.assertEqual(rects, [packed.flaps['bridge'].rect])

  def test_reserved_regions_mapped_without_none_faces(self):
    human = bp.load_example('human')
    packed = bp.pack(
        bp.prepare(human), bp.PackingConfig(remove_central_crease=True)
    )
    solved = bp.solve_best(
        packed, bp.SolverConfig(remove_central_crease=True)
    )
    fold = bp.build_folded_mesh_3d(solved).to_fold_dict('human')
    regions = fold['file_bp:regions']
    faces_region = fold['faces_bp:region']

    region_sticks = []
    for region in regions:
      region_sticks.extend(region['sticks'])
    self.assertCountEqual(
        region_sticks, [stick.name for stick in human.children]
    )
    kinds = {region['kind'] for region in regions}
    self.assertIn('reserved', kinds)
    self.assertContainsSubset(kinds, {'flap', 'river', 'reserved'})
    self.assertNotIn(None, faces_region)
    self.assertCountEqual(set(faces_region), range(len(regions)))
    for region in regions:
      self.assertNotEmpty(region.get('rects'))
      if region['kind'] == 'reserved':
        self.assertEmpty(region['sticks'])
    grid_size = fold['file_bp:gridSize']
    covered = np.zeros((grid_size, grid_size), dtype=int)
    for region in regions:
      for rx, ry, rw, rh in region['rects']:
        covered[ry : ry + rh, rx : rx + rw] += 1
    np.testing.assert_array_equal(covered, 1)

    # When flanking hinges stay flat, no empty reserved region is emitted, so
    # the remaining region rects are disjoint and leave only the dropped
    # reserved strip uncovered.
    solved_flat = bp.solve_best(packed)
    fold_flat = bp.build_folded_mesh_3d(solved_flat).to_fold_dict('human')
    self.assertNotIn(None, fold_flat['faces_bp:region'])
    self.assertCountEqual(
        set(fold_flat['faces_bp:region']),
        range(len(fold_flat['file_bp:regions'])),
    )
    self.assertNotIn(
        'reserved', {r['kind'] for r in fold_flat['file_bp:regions']}
    )
    covered_flat = np.zeros((grid_size, grid_size), dtype=int)
    for region in fold_flat['file_bp:regions']:
      self.assertNotEmpty(region.get('rects'))
      for rx, ry, rw, rh in region['rects']:
        covered_flat[ry : ry + rh, rx : rx + rw] += 1
    self.assertTrue(np.all(covered_flat <= 1))
    reserved_cells = sum(
        r.rect.width * r.rect.height for r in packed.reservations
    )
    self.assertEqual(int((covered_flat == 0).sum()), reserved_cells)


def _total_length(fold, edge_mask):
  """Returns the summed flat length of the edges selected by `edge_mask`."""
  flat, _ = fold_checks.frames(fold)
  start, end = np.asarray(fold['edges_vertices'])[edge_mask].T
  return np.linalg.norm(flat[start] - flat[end], axis=1).sum()


if __name__ == '__main__':
  absltest.main()
