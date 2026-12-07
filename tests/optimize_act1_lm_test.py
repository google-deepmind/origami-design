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

"""Unit tests for `scripts/optimize_act1_lm.py`."""

import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

from absl.testing import absltest
import numpy as np

_REPO_ROOT = pathlib.Path(__file__).parents[1]
_DOCS_DIR = _REPO_ROOT / 'docs'


def _load_optimizer_module():
  script_path = _REPO_ROOT / 'scripts' / 'optimize_act1_lm.py'
  if 'optimize_act1_lm' in sys.modules:
    return sys.modules['optimize_act1_lm']
  spec = importlib.util.spec_from_file_location('optimize_act1_lm', script_path)
  module = importlib.util.module_from_spec(spec)
  assert spec is not None and spec.loader is not None
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


def _make_single_crease_sheet():
  """Minimal 2-quad sheet folded 180 deg across the midline `x = 0.5`."""
  flat = np.array(
      [
          [0.0, 0.0],
          [0.5, 0.0],
          [1.0, 0.0],
          [0.0, 1.0],
          [0.5, 1.0],
          [1.0, 1.0],
      ],
      dtype=np.float64,
  )
  edges = [
      (0, 1),
      (1, 2),
      (3, 4),
      (4, 5),
      (0, 3),
      (1, 4),
      (2, 5),
  ]
  faces = [
      [0, 1, 4, 3],
      [1, 2, 5, 4],
  ]
  # Midline edge (1, 4) is a valley fold (+180 deg).
  base_fold_angles = [0.0, 0.0, 0.0, 0.0, 0.0, 180.0, 0.0]
  return flat, edges, faces, base_fold_angles


def _make_cross_vertex_box_pleat(valid_maekawa: bool = True):
  """2x2 square grid forming a degree-4 cross vertex at `(0.5, 0.5)`."""
  flat = np.array(
      [
          [0.0, 0.0],
          [0.5, 0.0],
          [1.0, 0.0],
          [0.0, 0.5],
          [0.5, 0.5],
          [1.0, 0.5],
          [0.0, 1.0],
          [0.5, 1.0],
          [1.0, 1.0],
      ],
      dtype=np.float64,
  )
  # 8 boundary edges + 4 interior creases meeting at vertex 4.
  edges = [
      (0, 1),
      (1, 2),
      (2, 5),
      (5, 8),
      (8, 7),
      (7, 6),
      (6, 3),
      (3, 0),
      (1, 4),  # bottom interior
      (4, 7),  # top interior
      (3, 4),  # left interior
      (4, 5),  # right interior
  ]
  faces = [
      [0, 1, 4, 3],
      [1, 2, 5, 4],
      [4, 5, 8, 7],
      [3, 4, 7, 6],
  ]
  if valid_maekawa:
    # 3M + 1V satisfies Maekawa (`|3 - 1| == 2`) and Kawasaki (`90+90=180`).
    interior_angles = [-180.0, -180.0, -180.0, 180.0]
    interior_assign = ['M', 'M', 'M', 'V']
  else:
    # 4M + 0V violates Maekawa (`|4 - 0| != 2`).
    interior_angles = [-180.0, -180.0, -180.0, -180.0]
    interior_assign = ['M', 'M', 'M', 'M']
  bfa = [0.0] * 8 + interior_angles
  assigns = ['B'] * 8 + interior_assign
  fold_data = {
      'file_bp:gridSize': 2,
      'file_frames': [{'vertices_coords': flat.tolist()}],
      'edges_vertices': [list(e) for e in edges],
      'edges_assignment': assigns,
      'edges_bp:baseFoldAngle': bfa,
      'faces_vertices': faces,
  }
  return flat, edges, faces, bfa, fold_data


class OptimizeAct1LmTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.mod = _load_optimizer_module()

  def _resolve_node_bin(self) -> str:
    node = os.environ.get('NODE_BIN') or shutil.which('node')
    if node and not os.path.isabs(node) and not os.path.exists(node):
      node = os.path.join(
          os.environ.get('TEST_SRCDIR', ''),
          os.environ.get('TEST_WORKSPACE', ''),
          node,
      )
    if os.environ.get('NODE_BIN'):
      self.assertTrue(os.path.exists(node), node)
    if not node or not (os.path.exists(node) or shutil.which(node)):
      self.skipTest('node runtime not available')
    return node

  def test_radix41_roundtrip_is_letter_free_and_bounded(self):
    rng = np.random.default_rng(7)
    kfs = [rng.uniform(-0.8, 1.2, size=(12, 3)) for _ in range(7)]
    bounds, encoded = self.mod.quantize_act1_delta_q(
        kfs, includes_base_frame=False
    )
    self.assertLen(bounds, 6)
    self.assertEmpty(re.findall(r'[A-Za-z]', encoded))
    decoded = self.mod.decode_act1_delta_q(encoded, bounds, n_verts=12)
    self.assertLen(decoded, 5)  # interior 1..5
    span = np.array(bounds[3:]) - np.array(bounds[:3])
    tol = float(np.max(span)) / self.mod.QUANT_MAX + 1e-5
    for orig, dec in zip(kfs[1:-1], decoded):
      np.testing.assert_allclose(dec, orig, atol=tol)

    _, enc_inc = self.mod.quantize_act1_delta_q(kfs, includes_base_frame=True)
    self.assertLen(enc_inc, 6 * 12 * 2 * 3)
    self.assertEmpty(re.findall(r'[A-Za-z]', enc_inc))

  def test_wrap_pi_normalizes_angles(self):
    vals = np.array([-3.0 * np.pi, -np.pi, 0.0, np.pi, 2.5 * np.pi])
    wrapped = self.mod.wrap_pi(vals)
    self.assertTrue(np.all((wrapped >= -np.pi) & (wrapped < np.pi)))

  def test_ear_clip_2d_preserves_area_for_concave_polygon(self):
    xy = np.array(
        [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [1.0, 0.8], [0.0, 2.0]],
        dtype=np.float64,
    )
    tris = self.mod.ear_clip_2d([0, 1, 2, 3, 4], xy)
    self.assertLen(tris, 3)
    area = 0.0
    for a, b, c in tris:
      area += 0.5 * abs(self.mod._area2(xy[a], xy[b], xy[c]))
    self.assertAlmostEqual(area, 2.8, places=6)

  def test_fold_base_by_bfs_folds_valley_crease(self):
    flat, edges, faces, bfa = _make_single_crease_sheet()
    folded = self.mod.fold_base_by_bfs(flat, edges, faces, bfa, root_face=0)
    # Right edge (vertices 2, 5) folds cleanly onto left edge (0, 3) with z=0.
    np.testing.assert_allclose(folded[2], [0.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(folded[5], [0.0, 1.0, 0.0], atol=1e-9)

  def test_prune_backtracks_removes_bistable_excursion(self):
    frames = [np.array([[k / 100.0, 0.0, 0.0]]) for k in range(11)]
    # Inject a temporary excursion bounce `A -> B -> A` at frames 4 and 5.
    frames[4] = np.array([[0.04, 0.12, 0.0]])
    frames[5] = np.array([[0.05, 0.12, 0.0]])
    pruned, dropped = self.mod.prune_backtracks(
        frames, max_jump=3, ratio_thresh=0.6, max_chord=0.035
    )
    self.assertLen(pruned, len(frames))
    self.assertEqual(dropped, 2)
    for k, fr in enumerate(pruned):
      np.testing.assert_allclose(fr, [[k / 100.0, 0.0, 0.0]], atol=1e-9)

  def test_ground_frames_so3_is_pure_rigid_motion(self):
    flat3 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    frames = []
    for k in range(6):
      ang = 0.25 * k
      rot = np.array([
          [np.cos(ang), 0.0, np.sin(ang)],
          [0.0, 1.0, 0.0],
          [-np.sin(ang), 0.0, np.cos(ang)],
      ])
      frames.append(flat3 @ rot.T + np.array([0.1 * k, 0.0, 0.05 * k]))
    for mode in ('pca', 'kabsch'):
      grounded = self.mod.ground_frames_so3(
          frames, flat3, frames[-1], mode=mode, smooth_passes=10
      )
      np.testing.assert_allclose(grounded[0], flat3, atol=1e-9)
      np.testing.assert_allclose(grounded[-1], frames[-1], atol=1e-9)
      for k, fr in enumerate(grounded):
        d01 = np.linalg.norm(fr[1] - fr[0])
        d02 = np.linalg.norm(fr[2] - fr[0])
        d12 = np.linalg.norm(fr[2] - fr[1])
        self.assertAlmostEqual(d01, 1.0, places=9, msg=f'{mode} frame {k}')
        self.assertAlmostEqual(d02, 1.0, places=9, msg=f'{mode} frame {k}')
        self.assertAlmostEqual(
            d12, np.sqrt(2.0), places=9, msg=f'{mode} frame {k}'
        )

  def test_signed_error_and_ranking_catch_wrong_sign_folds(self):
    h_base = np.array([True, True, False])
    h_sgn = np.array([1.0, -1.0, 0.0])
    # Exact match gives 0 deg error.
    exact = np.array([np.pi, -np.pi, 0.0])
    self.assertAlmostEqual(
        self.mod.signed_base_angle_error_deg(exact, h_base, h_sgn), 0.0
    )
    # Wrong sign on first crease (`-pi` vs `+pi`) must report 180 deg mean error
    # (`(360 + 0) / 2`), NOT 0 deg!
    flipped = np.array([-np.pi, -np.pi, 0.0])
    self.assertAlmostEqual(
        self.mod.signed_base_angle_error_deg(flipped, h_base, h_sgn), 180.0
    )
    # Ranking shares consistent `%` units (`end_err_deg` normalized by 180 deg).
    self.assertAlmostEqual(
        self.mod.rank_candidate_score(2.0, 3.0, 9.0), 10.0, places=6
    )

  def test_solve_act1_lm_unfolds_single_crease_isometrically(self):
    flat, edges, faces, bfa = _make_single_crease_sheet()
    pos_base = self.mod.fold_base_by_bfs(flat, edges, faces, bfa, root_face=0)
    inp = {
        'slug': 'unit_sheet',
        'gridSize': 2,
        'rootFace': 0,
        'nV': len(flat),
        'flat': flat.reshape(-1).tolist(),
        'edges': edges,
        'faces': faces,
        'baseFoldAngles': bfa,
        'faceLayerRanks': [0, 1],
        'posBase': pos_base.reshape(-1).tolist(),
    }
    sd = self.mod.extract_base_only(inp)
    frames, info = self.mod.solve_act1_lm(
        sd,
        strategy='rev_unif',
        n_steps=12,
        target_k=15,
        max_k=19,
        verbose=False,
    )
    self.assertLess(info['max_area_dev_pct'], 1.0)
    self.assertLess(info['max_warp_pct'], 1.0)
    self.assertLess(info['end_err_deg'], 1.0)
    np.testing.assert_allclose(frames[0][:, :2], flat, atol=1e-7)
    np.testing.assert_allclose(frames[-1], pos_base, atol=1e-7)

  def test_solve_act1_lm_cross_vertex_rev_and_fwd(self):
    flat, edges, faces, bfa, _ = _make_cross_vertex_box_pleat(
        valid_maekawa=True
    )
    pos_base = self.mod.fold_base_by_bfs(flat, edges, faces, bfa, root_face=0)
    inp = {
        'slug': 'cross_2x2',
        'gridSize': 2,
        'rootFace': 0,
        'nV': len(flat),
        'flat': flat.reshape(-1).tolist(),
        'edges': edges,
        'faces': faces,
        'baseFoldAngles': bfa,
        'faceLayerRanks': [0, 1, 2, 3],
        'posBase': pos_base.reshape(-1).tolist(),
    }
    sd = self.mod.extract_base_only(inp)
    # Four interior base creases plus 4 bending quad diagonals -> 8 hinges.
    self.assertEqual(int(sd['h_is_base'].sum()), 4)
    self.assertEqual(int((~sd['h_is_base']).sum()), 4)

    for strat in (
        'rev_unif',
        'rev_rad',
        'rev_cin',
        'rev_symx',
        'rev_flap',
        'rev_ls',
        'fwd_unif',
        'fwd_nest',
        'fwd_mf',
        'fwd_rad',
        'fwd_cin',
        'fwd_symx',
        'fwd_flap',
        'fwd_ls',
        'bidir_unif',
        'bidir_nest',
        'bidir_mf',
        'bidir_symx',
        'bidir_flap',
        'bidir_ls',
    ):
      frames, info = self.mod.solve_act1_lm(
          sd,
          strategy=strat,
          grounding='kabsch',
          n_steps=16,
          target_k=17,
          max_k=21,
          nest_spread=0.12,
          prune_ratio=0.45,
          retime_power=0.7,
          verbose=False,
      )
      self.assertIn('end_err_deg', info, msg=strat)
      if strat.startswith('bidir_'):
        self.assertIn('join_deg', info, msg=strat)
        self.assertIn('join_rms', info, msg=strat)
        self.assertLess(info['join_rms'], 0.08, msg=strat)
      self.assertLess(info['max_area_dev_pct'], 3.0, msg=strat)
      self.assertLess(info['max_warp_pct'], 5.0, msg=strat)
      post_a, post_w, _ = self.mod.post_strain_stats(frames, sd)
      self.assertLess(post_a, 3.0, msg=strat)
      self.assertLess(post_w, 5.0, msg=strat)
      np.testing.assert_allclose(frames[0][:, :2], flat, atol=1e-6)
      np.testing.assert_allclose(frames[-1], pos_base, atol=1e-6)

  def test_lm_solve_guide_ref_pulls_toward_branch_reference(self):
    flat, edges, faces, bfa = _make_single_crease_sheet()
    pos_base = self.mod.fold_base_by_bfs(flat, edges, faces, bfa, root_face=0)
    inp = {
        'slug': 'unit_sheet',
        'gridSize': 2,
        'rootFace': 0,
        'nV': len(flat),
        'flat': flat.reshape(-1).tolist(),
        'edges': edges,
        'faces': faces,
        'baseFoldAngles': bfa,
        'faceLayerRanks': [0, 1],
        'posBase': pos_base.reshape(-1).tolist(),
    }
    sd = self.mod.extract_base_only(inp)
    # Build a 90-degree folded reference where the right half stands vertically.
    ref90 = sd['flat3'].copy()
    for v in (2, 5):
      ref90[v] = [0.5, flat[v, 1], 0.5]
    th90, _, _ = self.mod.compute_dihedrals(ref90, sd['hv'], return_jac=False)
    p_guided, _ = self.mod.lm_solve(
        sd['flat3'] + 0.05 * (ref90 - sd['flat3']),
        sd['flat3'],
        np.zeros(sd['nH'], dtype=np.float64),
        sd,
        np.where(sd['h_is_base'], th90, 0.0),
        np.where(sd['h_is_base'], 1.5, 0.3),
        w_bar=400.0,
        w_sign=16.0,
        gamma_v=0.1,
        guide_ref=ref90,
        w_guide=12.0,
        max_iters=10,
    )
    err = float(np.sqrt(np.mean(np.sum((p_guided - ref90) ** 2, axis=1))))
    self.assertLess(err, 0.05)

  def test_polish_base_frames_isometric_projects_and_bisects(self):
    flat, edges, faces, bfa = _make_single_crease_sheet()
    pos_base = self.mod.fold_base_by_bfs(flat, edges, faces, bfa, root_face=0)
    inp = {
        'slug': 'unit_sheet',
        'gridSize': 2,
        'rootFace': 0,
        'nV': len(flat),
        'flat': flat.reshape(-1).tolist(),
        'edges': edges,
        'faces': faces,
        'baseFoldAngles': bfa,
        'faceLayerRanks': [0, 1],
        'posBase': pos_base.reshape(-1).tolist(),
    }
    sd = self.mod.extract_base_only(inp)
    # Linear chord halfway between flat and folded shrinks the moving half to 0.
    coarse = [sd['flat3'].copy(), sd['pos_base'].copy()]
    bisected = self.mod.polish_base_frames_isometric(
        coarse, sd, max_k=9, allow_bisect=True
    )
    self.assertGreater(len(bisected), len(coarse))
    np.testing.assert_allclose(bisected[0], sd['flat3'], atol=1e-9)
    np.testing.assert_allclose(bisected[-1], sd['pos_base'], atol=1e-9)
    # `allow_bisect=False` keeps exact frame count while projecting interior.
    no_bisect = self.mod.polish_base_frames_isometric(
        bisected, sd, max_k=len(bisected), allow_bisect=False
    )
    self.assertLen(no_bisect, len(bisected))

    # Pass >=5 frames with a warped detour: `sd=None` prunes it, whereas
    # strain-guarded `prune_backtracks(..., sd=sd)` rejects the warped chord.
    mid_90 = sd['flat3'].copy()
    for v in (2, 5):
      mid_90[v] = [0.5, flat[v, 1], 0.5]
    q1 = sd['flat3'] + 0.01 * (mid_90 - sd['flat3'])
    q2 = mid_90 + 0.02 * (sd['pos_base'] - mid_90)
    seq_5 = [sd['flat3'], q1, mid_90, q2, sd['pos_base']]
    _, dropped_unconstrained = self.mod.prune_backtracks(
        seq_5,
        max_jump=3,
        ratio_thresh=0.99,
        max_chord=2.0,
        sd=None,
    )
    self.assertGreater(dropped_unconstrained, 0)
    _, dropped_guarded = self.mod.prune_backtracks(
        seq_5,
        max_jump=3,
        ratio_thresh=0.99,
        max_chord=2.0,
        sd=sd,
    )
    self.assertEqual(dropped_guarded, 0)

    # Strained interior frame is projected onto the isometric manifold, and
    # bisection respects a tight `max_k` eviction cap.
    strained_mid = 0.5 * (sd['flat3'] + sd['pos_base'])
    _, _, ad_before, _, _ = self.mod.frame_strain_stats(strained_mid, sd)
    self.assertGreater(ad_before, 5.0)
    projected = self.mod.polish_base_frames_isometric(
        [sd['flat3'], strained_mid, sd['pos_base']],
        sd,
        max_k=3,
        allow_bisect=False,
    )
    self.assertLen(projected, 3)
    _, _, ad_after, _, _ = self.mod.frame_strain_stats(projected[1], sd)
    self.assertLess(ad_after, ad_before)

    evicted = self.mod.polish_base_frames_isometric(
        [sd['flat3'], q1, strained_mid, q2, sd['pos_base']],
        sd,
        max_k=5,
        allow_bisect=True,
    )
    self.assertLessEqual(len(evicted), 5)

    # All schedule strategies reach full completion (`1.0` / `0.0`) at
    # `s = 1.0`, even at maximum `--nest-spread=0.5`.
    for strat in ('rev_flap', 'fwd_flap', 'rev_ls', 'fwd_ls'):
      fn = self.mod.make_schedule_fn(strat, nest_spread=0.5)
      vals = fn(sd, 1.0)[sd['h_is_base']]
      expected = 0.0 if strat.startswith('rev') else 1.0
      np.testing.assert_allclose(vals, expected, atol=1e-9, err_msg=strat)

  def test_extract_face_layer_ranks_valid_and_rejected(self):
    flat, edges, faces, bfa, fold_ok = _make_cross_vertex_box_pleat(
        valid_maekawa=True
    )
    pos_base = self.mod.fold_base_by_bfs(flat, edges, faces, bfa, root_face=0)
    ranks = self.mod.extract_face_layer_ranks(fold_ok, pos_base)
    self.assertIsNotNone(ranks)
    self.assertLen(ranks, len(faces))
    self.assertGreater(max(ranks), min(ranks))

    # Non-flat-foldable 4M+0V vertex violates Maekawa -> must reject cleanly.
    _, _, _, bfa_bad, fold_bad = _make_cross_vertex_box_pleat(
        valid_maekawa=False
    )
    pos_bad = self.mod.fold_base_by_bfs(
        flat, edges, faces, bfa_bad, root_face=0
    )
    self.assertIsNone(self.mod.extract_face_layer_ranks(fold_bad, pos_bad))

  def test_build_act1_phases_and_preset_manifest(self):
    flat, edges, faces, bfa, _ = _make_cross_vertex_box_pleat(
        valid_maekawa=True
    )
    pos_base = self.mod.fold_base_by_bfs(flat, edges, faces, bfa, root_face=0)
    flat3 = np.zeros((len(flat), 3), dtype=np.float64)
    flat3[:, :2] = flat
    phases = self.mod.build_act1_phases(
        [flat3, pos_base], edges, faces, bfa, base_complete_t=0.37
    )
    self.assertLen(phases, 4)
    assigned = sum((ph['edgeIndices'] for ph in phases), [])
    expected_base = [e for e, a in enumerate(bfa) if abs(a) >= 1.0]
    self.assertCountEqual(assigned, expected_base)
    for ph in phases:
      self.assertEqual(ph['stageGroup'], 'collapse')
      self.assertEqual(len(ph['edgeIndices']), len(ph['deltas']))

    catalog = json.loads(
        (_DOCS_DIR / 'models' / 'catalog.json').read_text(encoding='utf-8')
    )
    for entry in catalog:
      self.assertIn(entry['slug'], self.mod.SHOWCASE_PRESETS)

  def test_cli_exits_nonzero_when_end_error_exceeds_threshold(self):
    tmp = pathlib.Path(self.create_tempdir().full_path)
    _, _, _, _, fold_data = _make_cross_vertex_box_pleat(valid_maekawa=True)
    fold_path = tmp / 'shaped_3d.fold'
    fold_path.write_text(json.dumps(fold_data), encoding='utf-8')
    sched_path = tmp / 'schedule.json'
    sched_path.write_text(
        json.dumps({'rootFace': 0, 'baseCompleteT': 0.37, 'phases': []}),
        encoding='utf-8',
    )
    out_path = tmp / 'out_schedule.json'
    with self.assertRaises(SystemExit) as exc:
      self.mod.main([
          f'--fold={fold_path}',
          f'--schedule={sched_path}',
          f'--out={out_path}',
          '--strategy=rev_unif',
          '--n-steps=8',
          '--target-k=9',
          '--max-k=11',
          '--max-end-err-deg=1e-9',
      ])
    self.assertEqual(exc.exception.code, 2)
    self.assertFalse(out_path.exists())

  def test_python_to_node_act1_delta_q_and_layer_ranks_parity(self):
    node = self._resolve_node_bin()
    sched_path = _DOCS_DIR / 'models' / 'triceratops' / 'schedule.json'
    fold_path = _DOCS_DIR / 'models' / 'triceratops' / 'shaped_3d.fold'
    sched_raw = json.loads(sched_path.read_text(encoding='utf-8'))
    nv = int(sched_raw['numVertices'])
    bounds = sched_raw['act1Bounds']
    delta_q = sched_raw['act1DeltaQ']
    py_frames = self.mod.decode_act1_delta_q(delta_q, bounds, n_verts=nv)
    self.assertNotEmpty(py_frames)
    self.assertIn('faceLayerRanks', sched_raw)
    self.assertNotIn('faceOrders', sched_raw)

    # Compare the first, middle, and last interior keyframes against fold.js.
    sample_indices = [0, len(py_frames) // 2, len(py_frames) - 1]
    expected_json = {
        str(k): py_frames[k].reshape(-1).tolist() for k in sample_indices
    }
    tmp = pathlib.Path(self.create_tempdir().full_path)
    (tmp / 'package.json').write_text('{"type": "module"}\n', encoding='utf-8')
    for js_file in (_DOCS_DIR / 'js').glob('*.js'):
      shutil.copy2(js_file, tmp / js_file.name)
    script = f"""
      import fs from 'node:fs';
      import assert from 'node:assert/strict';
      import {{parseFold, hydrateSchedule}} from './fold.js';
      const fold = JSON.parse(
          fs.readFileSync({json.dumps(str(fold_path.resolve()))}, 'utf8'));
      const schedRaw = JSON.parse(
          fs.readFileSync({json.dumps(str(sched_path.resolve()))}, 'utf8'));
      const model = parseFold(fold);
      const hyd = hydrateSchedule(schedRaw, model);
      assert(hyd !== null, 'triceratops hydrateSchedule returned null');
      assert(Array.isArray(hyd.faceLayerRanks));
      assert.equal(hyd.faceLayerRanks.length, model.faces.length);
      assert.equal(hyd.act1InteriorKeyframes.length, {len(py_frames)});
      const expected = {json.dumps(expected_json)};
      for (const [kStr, pyFlat] of Object.entries(expected)) {{
        const jsFlat = hyd.act1InteriorKeyframes[Number(kStr)];
        assert.equal(jsFlat.length, pyFlat.length);
        for (let i = 0; i < jsFlat.length; i++) {{
          const diff = Math.abs(jsFlat[i] - pyFlat[i]);
          assert(diff < 1e-5, `k=${{kStr}} i=${{i}} diff=${{diff}}`);
        }}
      }}
    """
    script_path = tmp / 'verify_parity.mjs'
    script_path.write_text(script, encoding='utf-8')
    completed = subprocess.run(
        [node, str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(
        completed.returncode,
        0,
        f'stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}',
    )


if __name__ == '__main__':
  absltest.main()
