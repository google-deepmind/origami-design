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

r"""Global Sparse Levenberg-Marquardt Act-I box-pleat collapse optimizer.

Optimizes smooth, low-strain, low-intersection Act-I collapse trajectories
(`t in [0, baseCompleteT]`, flat `1x1` sheet -> pressed flat-foldable base)
while preserving Stage-2 shaping phases (`stageGroup != 'collapse'`) unchanged.

The six-stage pipeline solves on the *base-only* reduced mesh (merging flat
coplanar shaping subdivisions before sparse solves and lifting back to all
vertices via an exact sparse barycentric matrix `L_lift`):

  1. Base-only mesh extraction (`extract_base_only`) + `bp_pipeline_flat_folder`
     exact `faceLayerRanks` lookup (per-face bottom-to-top ply rank array,
     distinct from FOLD 1.2's `[f, g, s]` `faceOrders` triple list), with a
     signed-hinge Laplacian fallback for non-flat-foldable or level-shifted
     bases so seeding always works.
  2. Global sparse Levenberg-Marquardt continuation (`scipy.sparse.linalg.spsolve`)
     with axial bar inextensibility, flat-quad hinges, and unilateral M/V sign
     barriers. Crucially, LM damping scales *only* by hinge curvature and
     viscous inertia `gamma` (never bar stiffness), allowing free glide along
     the zero-strain folding nullspace.
  3. Implicit-Euler viscous manifold flow across bistable energy saddles, with
     selectable fold-ordering schedules (`rev_unif`, `rev_mf`, `rev_nest`,
     `rev_rad`, `rev_cin`, `rev_symx`, `rev_flap`, `rev_ls`, `fwd_unif`,
     `fwd_nest`, `fwd_mf`, `fwd_rad`, `fwd_cin`, `fwd_symx`, `fwd_flap`,
     `fwd_ls`, and bidirectional `bidir_<base>` stitching a crisp forward
     `flat3 -> P_mid` opening onto the ply-ordered `rev_<base>` second half).
  4. Dihedral tail unfolding (`unfold_tail_exact`) / closing (`fold_tail_exact`)
     with `wrap_pi` angle unwrapping and adaptive saddle-relief bar relaxation,
     driving remaining dihedral angles toward `< 0.25 deg`. When a near-flat
     fold stalls, it falls back to a bounded Kabsch-aligned nudge immediately
     followed by a bar-projection LM solve (`w_bar = 640.0`).
  5. Coupled bar polish, rigid manifold midpoint bisection, and `C^2`-smooth
     `SO(3)` tabletop grounding (`pca`, `left_half`, or `kabsch`, `det = +1`,
     zero strain).
  6. Monotone DP detour pruning (`prune_backtracks`) removing isolated
     `A -> B -> A` bistable frame bounces, smooth arc-length re-timing,
     4-phase Act-I progress rewriting (`build_act1_phases`), and letter-free
     2-byte radix-41 `act1DeltaQ` encoding (`docs/js/fold.js`).

Optional dependencies beyond core `bp_pipeline`: `scipy` (required for the
sparse direct solver), and `bp_pipeline_flat_folder` (optional, for exact C++20
`faceLayerRanks` ply ordering used in `docs/js/stage.js` anti-flicker layering).

Example usage (from the repository root):

  python3 scripts/optimize_act1_lm.py \
    --fold docs/models/triceratops/shaped_3d.fold \
    --schedule docs/models/triceratops/schedule.json \
    --out docs/models/triceratops/schedule.json \
    --preset triceratops
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import json
import math
import pathlib
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# Exact 41-symbol letter-free JSON-safe alphabet matching `docs/js/fold.js`
# (`41^2 = 1681`, `0..1680`). Contains zero `[A-Za-z]` letters.
DELTA_Q_ALPHABET = "0123456789!#$%&()*+,-./:;<=>?@[]^_`'|{}~ "
QUANT_MAX = 41 * 41 - 1  # 1680
assert len(DELTA_Q_ALPHABET) == 41


@dataclasses.dataclass(frozen=True)
class SolverConfig:
  """Documented Levenberg-Marquardt penalty weights and continuation params.

  Attributes:
    w_bar_cont: Axial bar inextensibility stiffness during continuation.
    w_bar_polish: Axial bar stiffness during final polish and bisection.
    w_sign_rev: Unilateral M/V sign-barrier weight during reverse unfolding.
    w_sign_fwd: Unilateral M/V sign-barrier weight during forward folding.
    w_pin_cont: Soft coordinate pinning stiffness removing global drift.
    gamma_rev_min: Lower clamp on viscous inertia during reverse steps.
    gamma_rev_max: Upper clamp on viscous inertia after saddle subdivision.
    saddle_step_trigger: Per-vertex displacement triggering viscous substeps.
    stall_blend_alpha: Initial flat-sheet Kabsch blend factor (`0..1`) when
      tail unfolding stalls (`(stall >= 7 and mean_d < 45)` or `(stall >= 12
      and mean_d < 65)`), escalating by `+0.15` per escape up to `0.75`.
    step_cap: Per-iteration vertex displacement clamp inside `lm_solve`.
  """

  w_bar_cont: float = 360.0
  w_bar_polish: float = 750.0
  w_sign_rev: float = 16.0
  w_sign_fwd: float = 22.0
  w_pin_cont: float = 1e-3
  gamma_rev_min: float = 0.32
  gamma_rev_max: float = 2.5
  saddle_step_trigger: float = 0.085
  stall_blend_alpha: float = 0.28
  step_cap: float = 0.065


DEFAULT_SOLVER_CONFIG = SolverConfig()

# Reproducibility manifest recording the exact per-model strategy, grounding,
# head-strip shift, backtrack-pruning ratio, re-timing power, keyframe budget,
# and 4 Act-I collapse labels used for the 14 committed showcase schedules.
SHOWCASE_PRESETS: dict[str, dict[str, Any]] = {
    'golden-eagle': {
        'strategy': 'rev_mf',
        'grounding': 'pca',
        'max_k': 101,
        'head_shift': 0.0,
        'prune_ratio': 0.45,
        'retime_power': 0.0,
        'max_end_err_deg': 15.0,
        'labels': (
            'Arch Wing Canopy',
            'Collapse Inner Body & Tail Pleats',
            'Gather Diagonal Wing Ridges',
            'Press Eagle Base Flat',
        ),
    },
    'winged-pegasus': {
        'strategy': 'rev_mf',
        'grounding': 'pca',
        'max_k': 61,
        'head_shift': 0.0,
        'prune_ratio': 0.55,
        'retime_power': 0.75,
        'max_end_err_deg': 15.0,
        'labels': (
            'Curve Wing Canopy Sheet',
            'Gather Body & Feather Pleats',
            'Close Limbs & Diagonal Ridges',
            'Press Pegasus Base Flat',
        ),
    },
    'triceratops': {
        'strategy': 'rev_unif',
        'grounding': 'pca',
        'max_k': 131,
        'head_shift': 0.0,
        'prune_ratio': 0.45,
        'retime_power': 0.0,
        'max_end_err_deg': 15.0,
        'labels': (
            'Pre-Fold Isometric Arch',
            'Gather Outer Pleat Strips',
            'Collapse Leg & Crest Ridges',
            'Close Book & Press Base',
        ),
    },
    'wyrmlord-dragon': {
        'strategy': 'bidir_mf',
        'grounding': 'kabsch',
        'max_k': 105,
        'head_shift': 0.0,
        'nest_spread': 0.0,
        'prune_ratio': 0.45,
        'retime_power': 0.72,
        'max_end_err_deg': 15.0,
        'labels': (
            'Arch Swept Wing Sheet',
            'Collapse Central Spine & Tail Pleats',
            'Close Head & Claw Flaps',
            'Press Dragon Base Flat',
        ),
    },
    'king-cobra': {
        'strategy': 'rev_mf',
        'grounding': 'pca',
        'max_k': 131,
        'head_shift': -0.06,
        'prune_ratio': 0.38,
        'retime_power': 0.0,
        'max_end_err_deg': 15.0,
        'labels': (
            'Pre-Fold Concentric Arch',
            'Collapse Inner Body & Ribs',
            'Close 45 DEG Corner Ridges',
            'Wrap Hood & Outer Kite Base',
        ),
    },
    'emperor-scorpion': {
        'strategy': 'bidir_symx',
        'grounding': 'kabsch',
        'max_k': 95,
        'head_shift': 0.0,
        'nest_spread': 0.20,
        'prune_ratio': 0.45,
        'retime_power': 0.72,
        'max_end_err_deg': 15.0,
        'labels': (
            'Curve Broad Carapace Sheet',
            'Gather Segmented Tail & Leg Pleats',
            'Close Symmetrical Pincer Flaps',
            'Press Scorpion Base Flat',
        ),
    },
    'boxer-crab': {
        'strategy': 'rev_unif',
        'grounding': 'left_half',
        'max_k': 131,
        'head_shift': 0.0,
        'prune_ratio': 0.50,
        'retime_power': 0.75,
        'max_end_err_deg': 15.0,
        'labels': (
            'Ease Flat Sheet & Wing Margins',
            'Gather Carapace & Pincer Pleats',
            'Close Symmetrical Flaps',
            'Press Stacked Crab Base',
        ),
    },
    'bull-moose': {
        'strategy': 'fwd_nest',
        'grounding': 'pca',
        'max_k': 49,
        'head_shift': 0.0,
        'prune_ratio': 0.55,
        'retime_power': 0.78,
        'max_end_err_deg': 15.0,
        'labels': (
            'Arch Broad Antler Sheet',
            'Collapse Spine & Leg Pleats',
            'Close Antler & Neck Flaps',
            'Press Moose Base Flat',
        ),
    },
    'indian-peacock': {
        'strategy': 'bidir_unif',
        'grounding': 'kabsch',
        'max_k': 131,
        'head_shift': 0.0,
        'nest_spread': 0.0,
        'prune_ratio': 0.45,
        'retime_power': 0.72,
        'max_end_err_deg': 15.0,
        'labels': (
            'Arch Broad Canopy & Fan',
            'Gather Nested Accordion Pleats',
            'Close Z-Pleat Tail & Crest',
            'Press Narrow Peacock Base',
        ),
    },
    'crested-hoopoe': {
        'strategy': 'bidir_ls',
        'grounding': 'kabsch',
        'max_k': 79,
        'head_shift': 0.0,
        'nest_spread': 0.20,
        'prune_ratio': 0.45,
        'retime_power': 0.72,
        'max_end_err_deg': 28.0,
        'labels': (
            'Arch Wing & Crest Sheet',
            'Gather Radial Plume Pleats',
            'Close Tail & Beak Flaps',
            'Press Hoopoe Base Flat',
        ),
    },
    'castor-and-pollux': {
        'strategy': 'bidir_nest',
        'grounding': 'pca',
        'max_k': 171,
        'head_shift': 0.0,
        'nest_spread': 0.24,
        'prune_ratio': 0.50,
        'retime_power': 0.72,
        'max_end_err_deg': 25.0,
        'labels': (
            'Unfurl Dual Figure Sheet',
            'Gather Twin Body Pleats',
            'Fold Arms & Ridge Seams',
            'Press Twin Base Flat',
        ),
    },
    'spinosaurus': {
        'strategy': 'fwd_nest',
        'grounding': 'left_half',
        'max_k': 131,
        'head_shift': 0.0,
        'prune_ratio': 0.60,
        'retime_power': 0.75,
        'max_end_err_deg': 15.0,
        'labels': (
            'Curve Sheet & Back Margins',
            'Gather Sail & Spine Pleats',
            'Fold Flanks & Tail Monotonically',
            'Press Sail Spine Flat',
        ),
    },
    'bounding-red-kangaroo': {
        'strategy': 'bidir_ls',
        'grounding': 'kabsch',
        'max_k': 101,
        'head_shift': 0.0,
        'nest_spread': 0.22,
        'prune_ratio': 0.50,
        'retime_power': 0.75,
        'max_end_err_deg': 15.0,
        'labels': (
            'Curve Broad Sheet',
            'Fold Hind-Leg & Tail Pleats',
            'Gather Upper Torso Flaps',
            'Press Kangaroo Base Flat',
        ),
    },
    'southern-white-rhino': {
        'strategy': 'bidir_unif',
        'grounding': 'pca',
        'max_k': 95,
        'head_shift': 0.0,
        'nest_spread': 0.0,
        'prune_ratio': 0.45,
        'retime_power': 0.75,
        'max_end_err_deg': 15.0,
        'labels': (
            'Ease Heavy Plate Margins',
            'Gather Body & Horn Pleats',
            'Close Flank & Leg Flaps',
            'Press Rhino Base Flat',
        ),
    },
    'african-elephant': {
        'strategy': 'rev_unif',
        'grounding': 'pca',
        'max_k': 131,
        'head_shift': 0.0,
        'prune_ratio': 0.55,
        'retime_power': 0.75,
        'max_end_err_deg': 15.0,
        'labels': (
            'Arch Broad Elephant Sheet',
            'Gather Torso & Trunk Pleats',
            'Close Leg & Ear Flaps',
            'Press Elephant Base Flat',
        ),
    },
}

DEFAULT_ACT1_LABELS = (
    'Arch Flat Sheet',
    'Gather Inner Pleats',
    'Close Secondary Flaps',
    'Press Base Flat',
)


def sm5(x: float) -> float:
  """C^2 quintic smootherstep clamped to [0, 1]."""
  c = max(0.0, min(1.0, float(x)))
  return c * c * c * (c * (c * 6.0 - 15.0) + 10.0)


def wrap_pi(angles: np.ndarray) -> np.ndarray:
  """Wraps dihedral angles element-wise into `[-pi, pi)`."""
  return (angles + math.pi) % (2.0 * math.pi) - math.pi


def _area2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
  return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def ear_clip_2d(
    ring: Sequence[int], xy: np.ndarray
) -> list[tuple[int, int, int]]:
  """Triangulates a simple 2D polygon ring via quality-ranked ear clipping."""
  pts = list(ring)
  if len(pts) < 3:
    return []
  area2 = sum(
      xy[pts[i], 0] * xy[pts[(i + 1) % len(pts)], 1]
      - xy[pts[(i + 1) % len(pts)], 0] * xy[pts[i], 1]
      for i in range(len(pts))
  )
  if area2 < 0.0:
    pts.reverse()
  if len(pts) == 3:
    return [(pts[0], pts[1], pts[2])]
  if len(pts) == 4:
    a, b, c, d = pts
    if (
        _area2(xy[a], xy[b], xy[c]) > 1e-10
        and _area2(xy[a], xy[c], xy[d]) > 1e-10
        and _area2(xy[b], xy[c], xy[d]) > 1e-10
        and _area2(xy[b], xy[d], xy[a]) > 1e-10
    ):
      if np.linalg.norm(xy[c] - xy[a]) <= np.linalg.norm(xy[d] - xy[b]):
        return [(a, b, c), (a, c, d)]
      return [(b, c, d), (b, d, a)]
  tris: list[tuple[int, int, int]] = []
  guard = 0
  limit = 4 * len(pts) ** 2 + 16
  while len(pts) > 3 and guard < limit:
    guard += 1
    m = len(pts)
    best_i, best_q = -1, -1.0
    for i in range(m):
      a, b, c = pts[(i - 1) % m], pts[i], pts[(i + 1) % m]
      ar = _area2(xy[a], xy[b], xy[c])
      if ar <= 1e-11:
        continue
      ok = True
      for p in pts:
        if p in (a, b, c):
          continue
        if (
            _area2(xy[a], xy[b], xy[p]) >= -1e-12
            and _area2(xy[b], xy[c], xy[p]) >= -1e-12
            and _area2(xy[c], xy[a], xy[p]) >= -1e-12
        ):
          ok = False
          break
      if ok:
        peri = (
            float(np.linalg.norm(xy[b] - xy[a]))
            + float(np.linalg.norm(xy[c] - xy[b]))
            + float(np.linalg.norm(xy[a] - xy[c]))
        )
        q = ar / max(peri * peri, 1e-18)
        if q > best_q:
          best_q, best_i = q, i
    if best_i >= 0:
      a, b, c = pts[(best_i - 1) % m], pts[best_i], pts[(best_i + 1) % m]
      tris.append((a, b, c))
      pts.pop(best_i)
    else:
      for k in range(1, len(pts) - 1):
        tris.append((pts[0], pts[k], pts[k + 1]))
      return tris
  if len(pts) == 3:
    tris.append((pts[0], pts[1], pts[2]))
  return tris


def _axis_angle_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
  """Rodrigues rotation matrix for unit axis `axis` and right-hand angle."""
  c = math.cos(angle_rad)
  s = math.sin(angle_rad)
  x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
  k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
  return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def fold_base_by_bfs(
    flat_xy: np.ndarray,
    edges: Sequence[tuple[int, int]],
    faces: Sequence[Sequence[int]],
    base_fold_angles: Sequence[float],
    root_face: int,
) -> np.ndarray:
  """Computes the flat-folded base 3D coordinates via BFS tree traversal.

  Matches `Folder.foldByHingesRaw(baseFoldAngles)` in `docs/js/fold.js` for
  flat-foldable bases. Vertices shared by multiple faces are averaged across
  incident reached faces.

  Args:
    flat_xy: `(nV, 2)` 2D crease-pattern vertex coordinates.
    edges: List of `(u, v)` vertex-index pairs.
    faces: List of face vertex rings.
    base_fold_angles: Per-edge base fold angle in degrees (`-180`, `0`, `180`).
    root_face: Anchor face index held stationary in the `z = 0` plane.

  Returns:
    `(nV, 3)` float64 array of folded base vertex coordinates.
  """
  n_v = len(flat_xy)
  n_f = len(faces)
  emap = {(min(u, v), max(u, v)): e for e, (u, v) in enumerate(edges)}

  # Ensure faces are CCW in flat 2D for consistent half-edge crease signs.
  ccw_faces: list[list[int]] = []
  for fc in faces:
    a2 = sum(
        flat_xy[fc[i], 0] * flat_xy[fc[(i + 1) % len(fc)], 1]
        - flat_xy[fc[(i + 1) % len(fc)], 0] * flat_xy[fc[i], 1]
        for i in range(len(fc))
    )
    ccw_faces.append(list(fc) if a2 >= 0.0 else list(reversed(fc)))

  edge_adj: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
  for fi, fc in enumerate(ccw_faces):
    m = len(fc)
    for i in range(m):
      a, b = fc[i], fc[(i + 1) % m]
      edge_adj.setdefault((min(a, b), max(a, b)), []).append((fi, a, b))

  f_rot: list[np.ndarray | None] = [None] * n_f
  f_trn: list[np.ndarray | None] = [None] * n_f
  f_rot[root_face] = np.eye(3, dtype=np.float64)
  f_trn[root_face] = np.zeros(3, dtype=np.float64)
  flat3 = np.zeros((n_v, 3), dtype=np.float64)
  flat3[:, :2] = flat_xy

  queue: collections.deque[int] = collections.deque([root_face])
  while queue:
    f0 = queue.popleft()
    r0 = f_rot[f0]
    t0 = f_trn[f0]
    assert r0 is not None and t0 is not None
    fc = ccw_faces[f0]
    m = len(fc)
    for i in range(m):
      u, v = fc[i], fc[(i + 1) % m]
      ek = (min(u, v), max(u, v))
      inc = edge_adj.get(ek, [])
      if len(inc) != 2:
        continue
      f1 = inc[0][0] if inc[1][0] == f0 else inc[1][0]
      if f_rot[f1] is not None:
        continue
      ei = emap.get(ek)
      ang_deg = 0.0 if ei is None else float(base_fold_angles[ei])
      if abs(ang_deg) < 1e-6:
        f_rot[f1] = r0.copy()
        f_trn[f1] = t0.copy()
      else:
        p_u = r0 @ flat3[u] + t0
        p_v = r0 @ flat3[v] + t0
        axis = p_v - p_u
        ln = float(np.linalg.norm(axis))
        if ln < 1e-12:
          f_rot[f1] = r0.copy()
          f_trn[f1] = t0.copy()
        else:
          # Fold `f1` across oriented half-edge (u -> v) of CCW `f0`.
          rm = _axis_angle_matrix(axis / ln, math.radians(-ang_deg))
          f_rot[f1] = rm @ r0
          f_trn[f1] = p_u - rm @ (p_u - t0)
      queue.append(f1)

  acc = np.zeros((n_v, 3), dtype=np.float64)
  cnt = np.zeros(n_v, dtype=np.float64)
  for fi, fc in enumerate(ccw_faces):
    rf, tf = f_rot[fi], f_trn[fi]
    if rf is None or tf is None:
      continue
    for v in fc:
      acc[v] += rf @ flat3[v] + tf
      cnt[v] += 1.0
  mask = cnt > 0
  acc[mask] /= cnt[mask, None]
  acc[~mask] = flat3[~mask]
  return acc


def estimate_face_layer_ranks_laplacian(
    flat_xy: np.ndarray,
    pos_base: np.ndarray,
    edges: Sequence[tuple[int, int]],
    faces: Sequence[Sequence[int]],
    base_fold_angles: Sequence[float],
) -> np.ndarray:
  """Fallback harmonic layer-rank proxy from `baseFoldAngle` signs & face normals."""
  n_f = len(faces)
  emap = {(min(u, v), max(u, v)): e for e, (u, v) in enumerate(edges)}
  eadj: dict[tuple[int, int], list[int]] = {}
  fnz = np.zeros(n_f, dtype=np.float64)
  for fi, fc in enumerate(faces):
    a2 = sum(
        flat_xy[fc[i], 0] * flat_xy[fc[(i + 1) % len(fc)], 1]
        - flat_xy[fc[(i + 1) % len(fc)], 0] * flat_xy[fc[i], 1]
        for i in range(len(fc))
    )
    v0, v1, v2 = (fc[0], fc[1], fc[2]) if a2 >= 0 else (fc[0], fc[2], fc[1])
    fnz[fi] = float(
        np.cross(pos_base[v1] - pos_base[v0], pos_base[v2] - pos_base[v0])[2]
    )
    for i in range(len(fc)):
      a, b = fc[i], fc[(i + 1) % len(fc)]
      eadj.setdefault((min(a, b), max(a, b)), []).append(fi)

  rows, cols, vals, rhs = [], [], [], []
  r_idx = 0
  for (u, v), fl in eadj.items():
    if len(fl) != 2:
      continue
    f0, f1 = fl[0], fl[1]
    e = emap.get((u, v))
    ang = 0.0 if e is None else float(base_fold_angles[e])
    if abs(ang) < 1.0:
      w, tgt = 4.0, 0.0
    else:
      up = 1.0 if fnz[f0] >= 0.0 else -1.0
      tgt = (-1.0 if ang < 0.0 else 1.0) * up
      w = 1.0
    rows.extend([r_idx, r_idx])
    cols.extend([f0, f1])
    vals.extend([-w, w])
    rhs.append(w * tgt)
    r_idx += 1
  if r_idx == 0:
    return np.zeros(n_f, dtype=np.float64)
  d_mat = sp.csr_matrix((vals, (rows, cols)), shape=(r_idx, n_f))
  b_vec = np.asarray(rhs, dtype=np.float64)
  ata = (d_mat.T @ d_mat).tocsc() + sp.eye(n_f, format='csc') * 1e-4
  ranks = spla.spsolve(ata, d_mat.T @ b_vec)
  order = np.argsort(ranks)
  discrete = np.zeros(n_f, dtype=np.float64)
  discrete[order] = np.arange(n_f, dtype=np.float64)
  return discrete


def check_face_order_polarity(
    flat_xy: np.ndarray,
    pos_base: np.ndarray,
    edges: Sequence[tuple[int, int]],
    faces: Sequence[Sequence[int]],
    base_fold_angles: Sequence[float],
    orders: Sequence[int],
) -> tuple[int, int]:
  """Counts creases agreeing vs disagreeing with `orders` relative to `posBase`."""
  emap = {(min(u, v), max(u, v)): e for e, (u, v) in enumerate(edges)}
  eadj: dict[tuple[int, int], list[int]] = {}
  fnz = np.zeros(len(faces), dtype=np.float64)
  for fi, fc in enumerate(faces):
    a2 = sum(
        flat_xy[fc[i], 0] * flat_xy[fc[(i + 1) % len(fc)], 1]
        - flat_xy[fc[(i + 1) % len(fc)], 0] * flat_xy[fc[i], 1]
        for i in range(len(fc))
    )
    v0, v1, v2 = (fc[0], fc[1], fc[2]) if a2 >= 0 else (fc[0], fc[2], fc[1])
    fnz[fi] = float(
        np.cross(pos_base[v1] - pos_base[v0], pos_base[v2] - pos_base[v0])[2]
    )
    for i in range(len(fc)):
      a, b = fc[i], fc[(i + 1) % len(fc)]
      eadj.setdefault((min(a, b), max(a, b)), []).append(fi)
  good = bad = 0
  for (u, v), fl in eadj.items():
    if len(fl) != 2:
      continue
    e = emap.get((u, v))
    if e is None or abs(base_fold_angles[e]) < 1.0:
      continue
    f0, f1 = fl
    if abs(fnz[f0]) < 1e-8 or abs(fnz[f1]) < 1e-8:
      continue
    up = 1 if fnz[f0] > 0.0 else -1
    want = (-1 if base_fold_angles[e] < 0.0 else 1) * up
    diff = orders[f1] - orders[f0]
    if diff == 0:
      continue
    if diff * want > 0:
      good += 1
    else:
      bad += 1
  return good, bad


def _point_in_poly(
    x: float, y: float, poly: Sequence[tuple[float, float]]
) -> bool:
  """Returns whether point `(x, y)` lies inside the 2D polygon `poly`."""
  inside = False
  n = len(poly)
  j = n - 1
  for i in range(n):
    xi, yi = poly[i]
    xj, yj = poly[j]
    if ((yi > y) != (yj > y)) and (
        x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-18) + xi
    ):
      inside = not inside
    j = i
  return inside


def _load_flat_folder_session():
  """Imports `FlatFolderSession`, adding in-tree `src/` roots if uninstalled."""
  try:
    import bp_pipeline_flat_folder  # pylint: disable=g-import-not-at-top
    return bp_pipeline_flat_folder.FlatFolderSession
  except ImportError:
    # Use `.absolute()` (not `.resolve()`) so symlinked runfiles trees retain
    # compiled `_fast_flat_folder` extension siblings.
    repo_root = pathlib.Path(__file__).absolute().parent.parent
    for candidate in (
        repo_root / 'packages' / 'bp_pipeline_flat_folder' / 'src',
        repo_root / 'src',
    ):
      if candidate.is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
    try:
      import bp_pipeline_flat_folder  # pylint: disable=g-import-not-at-top
      return bp_pipeline_flat_folder.FlatFolderSession
    except ImportError:
      return None


def extract_face_layer_ranks(
    fold_data: dict[str, Any],
    pos_base: np.ndarray,
) -> list[int] | None:
  """Extracts exact C++20 `FlatFolderSession` per-face layer ranks if valid.

  Args:
    fold_data: Parsed `.fold` dictionary containing `file_frames`,
      `edges_vertices`, `edges_bp:baseFoldAngle`, and `faces_vertices`.
    pos_base: Folded base vertex positions of shape `(nV, 3)`.

  Returns:
    Per-face stack ranks ordered from bottom to top, or `None` when
    `bp_pipeline_flat_folder` is unavailable or rejects a legacy non-flat base.
  """
  flat_folder_session_cls = _load_flat_folder_session()
  if flat_folder_session_cls is None:
    return None

  grid = float(fold_data.get('file_bp:gridSize', 40))
  vc = fold_data['file_frames'][0]['vertices_coords']
  edges = [tuple(map(int, e)) for e in fold_data['edges_vertices']]
  bfa = fold_data['edges_bp:baseFoldAngle']
  faces = fold_data['faces_vertices']
  flat_xy = np.asarray(vc, dtype=np.float64)[:, :2]

  ecnt: dict[tuple[int, int], int] = {}
  for fc in faces:
    for i in range(len(fc)):
      u, v = fc[i], fc[(i + 1) % len(fc)]
      k = (u, v) if u < v else (v, u)
      ecnt[k] = ecnt.get(k, 0) + 1

  adj: dict[int, list[tuple[int, str]]] = {}
  for e, (u, v) in enumerate(edges):
    k = (u, v) if u < v else (v, u)
    ang = float(bfa[e]) if e < len(bfa) else 0.0
    if ecnt.get(k, 0) == 1:
      code = 'B'
    elif abs(ang) >= 1.0:
      code = 'M' if ang < 0.0 else 'V'
    else:
      continue
    adj.setdefault(u, []).append((v, code))
    adj.setdefault(v, []).append((u, code))

  def _is_col(a: int, b: int, c: int) -> bool:
    dx1, dy1 = vc[b][0] - vc[a][0], vc[b][1] - vc[a][1]
    dx2, dy2 = vc[c][0] - vc[b][0], vc[c][1] - vc[b][1]
    l1, l2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
    if l1 < 1e-12 or l2 < 1e-12:
      return True
    return (
        abs(dx1 * dy2 - dy1 * dx2) / (l1 * l2) < 1e-4
        and (dx1 * dx2 + dy1 * dy2) / (l1 * l2) > 0.999
    )

  deg2 = {
      v
      for v, nbrs in adj.items()
      if len(nbrs) == 2
      and nbrs[0][1] == nbrs[1][1]
      and _is_col(nbrs[0][0], v, nbrs[1][0])
  }

  def _build_segs(
      snap_scale: int | None,
  ) -> list[tuple[float, float, float, float, str]]:
    def _snap(val: float) -> float:
      gx = val * grid
      if snap_scale is None:
        return gx
      sn = round(gx * snap_scale) / snap_scale
      return float(sn) if abs(gx - sn) < 1e-3 else gx

    seen: set[tuple[int, int]] = set()
    segs: list[tuple[float, float, float, float, str]] = []
    for u in adj:
      if u in deg2:
        continue
      for v, code in adj[u]:
        ek = (min(u, v), max(u, v))
        if ek in seen:
          continue
        seen.add(ek)
        prev, cur = u, v
        while cur in deg2:
          nbs = adj[cur]
          nxt = nbs[0][0] if nbs[1][0] == prev else nbs[1][0]
          seen.add((min(cur, nxt), max(cur, nxt)))
          prev, cur = cur, nxt
        x1, y1 = _snap(vc[u][0]), _snap(vc[u][1])
        x2, y2 = _snap(vc[cur][0]), _snap(vc[cur][1])
        if math.hypot(x2 - x1, y2 - y1) >= 1e-7:
          segs.append(
              (round(x1, 7), round(y1, 7), round(x2, 7), round(y2, 7), code)
          )
    return segs

  session = flat_folder_session_cls()
  res = None
  used_segs: list[tuple[float, float, float, float, str]] = []
  for scale in (2, 1, None):
    segs = _build_segs(scale)
    r = session.solve_segments(
        segs, flip_to_top_face_up=False, solution_limit=1
    )
    if r.flat_foldable:
      res = r
      used_segs = segs
      break
  if res is None:
    return None

  xs = [p[0] for p in res.vertex_coords]
  ys = [p[1] for p in res.vertex_coords]
  sx0, sy0 = min(xs), min(ys)
  span = max(max(xs) - sx0, max(ys) - sy0)
  v_norm = [
      ((x - sx0) / span * grid, (y - sy0) / span * grid)
      for x, y in res.vertex_coords
  ]
  ends: set[tuple[float, float]] = set()
  for sg in used_segs:
    ends.add((round(sg[0], 2), round(sg[1], 2)))
    ends.add((round(sg[2], 2), round(sg[3], 2)))
  hit = sum((round(x, 2), round(y, 2)) in ends for x, y in v_norm)
  hit_flip = sum((round(x, 2), round(grid - y, 2)) in ends for x, y in v_norm)
  if hit_flip > hit:
    v_norm = [(x, grid - y) for x, y in v_norm]

  base_polys = [[v_norm[i] for i in fc] for fc in res.face_vertices]
  base_bboxes = [
      (
          min(p[0] for p in poly),
          min(p[1] for p in poly),
          max(p[0] for p in poly),
          max(p[1] for p in poly),
      )
      for poly in base_polys
  ]
  base_orders = list(res.face_orders)
  orders: list[int] = []
  for fc in faces:
    cx = grid * sum(vc[i][0] for i in fc) / len(fc)
    cy = grid * sum(vc[i][1] for i in fc) / len(fc)
    found = None
    for bf, poly in enumerate(base_polys):
      x0, y0, x1, y1 = base_bboxes[bf]
      if cx < x0 - 1e-4 or cx > x1 + 1e-4 or cy < y0 - 1e-4 or cy > y1 + 1e-4:
        continue
      if _point_in_poly(cx, cy, poly):
        found = base_orders[bf]
        break
    if found is None:
      best_d, best_r = 1e18, 0
      for bf, poly in enumerate(base_polys):
        bx = sum(p[0] for p in poly) / len(poly)
        by = sum(p[1] for p in poly) / len(poly)
        d = (bx - cx) ** 2 + (by - cy) ** 2
        if d < best_d:
          best_d, best_r = d, base_orders[bf]
      found = best_r
    orders.append(int(found))

  good, bad = check_face_order_polarity(
      flat_xy, pos_base, edges, faces, bfa, orders
  )
  if bad > good:
    mx = max(orders)
    orders = [mx - o for o in orders]
    good, bad = check_face_order_polarity(
        flat_xy, pos_base, edges, faces, bfa, orders
    )
  if good + bad > 0 and good / (good + bad) < 0.95:
    return None
  return orders


def _extract_outer_ring(
    d_ed: dict[tuple[int, int], bool],
    flat_xy: np.ndarray,
) -> list[int]:
  """Traces directed boundary loops of a merged base face and keeps largest CCW ring."""
  nxt: dict[int, list[int]] = {}
  for a, b in d_ed:
    nxt.setdefault(a, []).append(b)
  loops: list[list[int]] = []
  while any(nxt.values()):
    st = next(k for k, v in nxt.items() if v)
    ring = [st]
    cur = nxt[st].pop()
    guard = 0
    while cur != st and guard < 4000:
      guard += 1
      ring.append(cur)
      outs = nxt.get(cur)
      if not outs:
        break
      cur = outs.pop()
    if len(ring) >= 3:
      loops.append(ring)
  if not loops:
    return []
  if len(loops) == 1:
    return loops[0]

  def _poly_area(r: list[int]) -> float:
    return abs(
        sum(
            flat_xy[r[i], 0] * flat_xy[r[(i + 1) % len(r)], 1]
            - flat_xy[r[(i + 1) % len(r)], 0] * flat_xy[r[i], 1]
            for i in range(len(r))
        )
    )

  return max(loops, key=_poly_area)


def _merge_flat_regions(
    flat_f: np.ndarray,
    pos_base_f: np.ndarray,
    faces_f: Sequence[Sequence[int]],
    emap: dict[tuple[int, int], int],
    bfa_f: np.ndarray,
    fo_f: np.ndarray,
) -> tuple[list[list[int]], np.ndarray, np.ndarray, list[list[int]]]:
  """Unions coplanar shaping faces across flat creases into region rings."""
  n_ff = len(faces_f)
  ccw_faces: list[list[int]] = []
  for fc in faces_f:
    a2 = sum(
        flat_f[fc[i], 0] * flat_f[fc[(i + 1) % len(fc)], 1]
        - flat_f[fc[(i + 1) % len(fc)], 0] * flat_f[fc[i], 1]
        for i in range(len(fc))
    )
    ccw_faces.append(list(fc) if a2 >= 0.0 else list(reversed(fc)))

  edge_adj: dict[tuple[int, int], list[int]] = {}
  for fi, fc in enumerate(ccw_faces):
    for i in range(len(fc)):
      u, v = fc[i], fc[(i + 1) % len(fc)]
      edge_adj.setdefault((min(u, v), max(u, v)), []).append(fi)

  def _face_nz(fc_ring: Sequence[int]) -> float:
    nz = 0.0
    m = len(fc_ring)
    for i in range(m):
      a, b = fc_ring[i], fc_ring[(i + 1) % m]
      nz += (pos_base_f[a, 0] - pos_base_f[b, 0]) * (
          pos_base_f[a, 1] + pos_base_f[b, 1]
      )
    return float(nz)

  fnz_f = [_face_nz(fc) for fc in ccw_faces]
  par = list(range(n_ff))

  def _find(x: int) -> int:
    while par[x] != x:
      par[x] = par[par[x]]
      x = par[x]
    return x

  for (u, v), fl in edge_adj.items():
    if len(fl) == 2:
      ei = emap.get((u, v))
      if ei is not None and abs(bfa_f[ei]) < 1.0:
        n0, n1 = fnz_f[fl[0]], fnz_f[fl[1]]
        if abs(n0) > 1e-12 and abs(n1) > 1e-12 and n0 * n1 < 0.0:
          continue
        ra, rb = _find(fl[0]), _find(fl[1])
        if ra != rb:
          par[ra] = rb

  cm: dict[int, list[int]] = {}
  for fi in range(n_ff):
    cm.setdefault(_find(fi), []).append(fi)
  comps = list(cm.values())
  comp_polys: list[list[int]] = []
  comp_fo = np.zeros(len(comps), dtype=np.float64)
  o2c = np.zeros(n_ff, dtype=np.int32)
  for ci, fl in enumerate(comps):
    for fi in fl:
      o2c[fi] = ci
    comp_fo[ci] = float(np.median([fo_f[fi] for fi in fl]))
    d_ed: dict[tuple[int, int], bool] = {}
    for fi in fl:
      fc = ccw_faces[fi]
      for i in range(len(fc)):
        a, b = fc[i], fc[(i + 1) % len(fc)]
        if (b, a) in d_ed:
          del d_ed[(b, a)]
        else:
          d_ed[(a, b)] = True
    comp_polys.append(_extract_outer_ring(d_ed, flat_f))
  return comp_polys, comp_fo, o2c, comps


def _simplify_collinear_vertices(
    comp_polys: Sequence[list[int]],
    flat_f: np.ndarray,
    emap: dict[tuple[int, int], int],
    bfa_f: np.ndarray,
) -> tuple[list[list[int]], dict[tuple[int, int], float]]:
  """Drops interior collinear degree-2 vertices on merged region rings."""

  def _is_col(a: int, b: int, c: int) -> bool:
    va, vb = flat_f[b] - flat_f[a], flat_f[c] - flat_f[b]
    la, lb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if la < 1e-12 or lb < 1e-12:
      return True
    return (
        abs(va[0] * vb[1] - va[1] * vb[0]) / (la * lb) < 1e-4
        and (va[0] * vb[0] + va[1] * vb[1]) / (la * lb) > 0.999
    )

  v_in: dict[int, list[int]] = {}
  for ci, ring in enumerate(comp_polys):
    for v in ring:
      v_in.setdefault(v, []).append(ci)
  drop: set[int] = set()
  for v, cl in v_in.items():
    if len(cl) > 2:
      continue
    ok = True
    angs: set[int] = set()
    for ci in cl:
      ring = comp_polys[ci]
      if ring.count(v) != 1:
        ok = False
        break
      idx = ring.index(v)
      pv, nv = ring[(idx - 1) % len(ring)], ring[(idx + 1) % len(ring)]
      if not _is_col(pv, v, nv):
        ok = False
        break
      e1 = emap.get((min(pv, v), max(pv, v)))
      e2 = emap.get((min(v, nv), max(v, nv)))
      a1 = 0 if e1 is None else round(float(bfa_f[e1]))
      a2 = 0 if e2 is None else round(float(bfa_f[e2]))
      if a1 != a2:
        ok = False
        break
      angs.add(a1)
    if ok and len(angs) == 1:
      drop.add(v)

  simple: list[list[int]] = []
  bea: dict[tuple[int, int], float] = {}
  for ring in comp_polys:
    kept = [v for v in ring if v not in drop]
    if len(kept) < 3:
      kept = list(ring)
    m = len(ring)
    for k_i in range(len(kept)):
      u, w = kept[k_i], kept[(k_i + 1) % len(kept)]
      nu = ring[(ring.index(u) + 1) % m]
      ei = emap.get((min(u, nu), max(u, nu)))
      ang = 0.0 if ei is None else float(bfa_f[ei])
      if abs(ang) >= 1.0:
        bea[(min(u, w), max(u, w))] = ang
    simple.append(kept)
  return simple, bea


def _build_base_bars_and_hinges(
    faces_b: Sequence[Sequence[int]],
    flat_b: np.ndarray,
    pos_base_b: np.ndarray,
    used_old: Sequence[int],
    bea: dict[tuple[int, int], float],
    comp_fo: np.ndarray,
) -> dict[str, Any]:
  """Triangulates base faces into inextensible bars and dihedral hinge quads."""
  bset: dict[tuple[int, int], int] = {}
  bpairs: list[tuple[int, int]] = []
  blens: list[float] = []
  eadj: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
  ftris: list[list[tuple[int, int, int]]] = []
  btris: list[tuple[int, int, int, int]] = []
  for ci, fc in enumerate(faces_b):
    ts = ear_clip_2d(fc, flat_b)
    ftris.append(ts)
    for a, b, c in ts:
      btris.append((a, b, c, ci))
      for p, q, opp in ((a, b, c), (b, c, a), (c, a, b)):
        k = (p, q) if p < q else (q, p)
        if k not in bset:
          seg_len = float(np.linalg.norm(flat_b[q] - flat_b[p]))
          if seg_len > 1e-8:
            bset[k] = len(blens)
            bpairs.append(k)
            blens.append(seg_len)
        eadj.setdefault(k, []).append((p, q, opp, ci))

  hv_l, hang_l, hb_l, hnest_l, hdir_l, hlen_l, hc_l = [], [], [], [], [], [], []
  skipped = 0
  for (u, v), lst in eadj.items():
    if len(lst) != 2:
      continue
    (p1, q1, o1, c1), (p2, q2, o2, c2) = lst
    if p1 != q2 or q1 != p2:
      continue
    lf = float(np.linalg.norm(flat_b[q1] - flat_b[p1]))
    alt1 = abs(_area2(flat_b[p1], flat_b[q1], flat_b[o1])) / max(lf, 1e-12)
    alt2 = abs(_area2(flat_b[q1], flat_b[p1], flat_b[o2])) / max(lf, 1e-12)
    if lf < 1e-5 or min(alt1, alt2) < 1e-4:
      skipped += 1
      continue
    eb = pos_base_b[q1] - pos_base_b[p1]
    n1b = np.cross(eb, pos_base_b[o1] - pos_base_b[p1])
    n2b = -np.cross(eb, pos_base_b[o2] - pos_base_b[q1])
    l1, l2 = float(np.linalg.norm(n1b)), float(np.linalg.norm(n2b))
    if l1 < 1e-11 or l2 < 1e-11:
      skipped += 1
      continue
    dotb = float(np.dot(n1b, n2b)) / (l1 * l2)
    if c1 == c2:
      if dotb < 0.5:
        skipped += 1
        continue
      hv_l.append((p1, q1, o1, o2))
      hang_l.append(0.0)
      hb_l.append(False)
      hnest_l.append(0.0)
      hdir_l.append(0)
      hlen_l.append(lf)
      hc_l.append((c1, c2))
    else:
      ang = bea.get(
          (min(used_old[u], used_old[v]), max(used_old[u], used_old[v])), 0.0
      )
      is_b = abs(ang) >= 1.0
      if (is_b and dotb > -0.5) or ((not is_b) and dotb < 0.5):
        skipped += 1
        continue
      hv_l.append((p1, q1, o1, o2))
      hang_l.append(ang)
      hb_l.append(is_b)
      hnest_l.append(max(1.0, abs(comp_fo[c1] - comp_fo[c2])))
      dx = abs(flat_b[v, 0] - flat_b[u, 0])
      dy = abs(flat_b[v, 1] - flat_b[u, 1])
      hdir_l.append(
          1
          if dy < 1e-5
          else (2 if dx < 1e-5 else (3 if abs(dx - dy) < 1e-3 else 4))
      )
      hlen_l.append(lf)
      hc_l.append((c1, c2))
  return {
      'bpairs': bpairs,
      'blens': blens,
      'ftris': ftris,
      'btris': btris,
      'hv_l': hv_l,
      'hang_l': hang_l,
      'hb_l': hb_l,
      'hnest_l': hnest_l,
      'hdir_l': hdir_l,
      'hlen_l': hlen_l,
      'hc_l': hc_l,
      'skipped': skipped,
  }


def _build_barycentric_lift(
    n_vf: int,
    n_vb: int,
    flat_f: np.ndarray,
    flat_b: np.ndarray,
    faces_f: Sequence[Sequence[int]],
    o2c: np.ndarray,
    o2n: dict[int, int],
    ftris: Sequence[Sequence[tuple[int, int, int]]],
) -> sp.csr_matrix:
  """Builds sparse lift matrix `L_lift`: maps `(nV_b, 3)` -> `(nV_f, 3)`."""
  lr, lc, lv = [], [], []
  v2c: dict[int, int] = {}
  for fi, fc in enumerate(faces_f):
    ci = int(o2c[fi])
    for v in fc:
      v2c.setdefault(v, ci)
  for vf in range(n_vf):
    if vf in o2n:
      lr.append(vf)
      lc.append(o2n[vf])
      lv.append(1.0)
      continue
    xy, ci = flat_f[vf], v2c[vf]
    best = None
    best_err = 1e9
    for a, b, c in ftris[ci]:
      pa, pb, pc = flat_b[a], flat_b[b], flat_b[c]
      den = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pc[0] - pa[0]) * (
          pb[1] - pa[1]
      )
      if abs(den) < 1e-14:
        continue
      w1 = (
          (pc[1] - pa[1]) * (xy[0] - pa[0]) - (pc[0] - pa[0]) * (xy[1] - pa[1])
      ) / den
      w2 = (
          -(pb[1] - pa[1]) * (xy[0] - pa[0]) + (pb[0] - pa[0]) * (xy[1] - pa[1])
      ) / den
      w0 = 1.0 - w1 - w2
      neg = max(0.0, -min(w0, w1, w2))
      if neg < best_err:
        best_err = neg
        best = (a, b, c, w0, w1, w2)
    if best is None:
      d2 = np.sum((flat_b - xy) ** 2, axis=1)
      lr.append(vf)
      lc.append(int(np.argmin(d2)))
      lv.append(1.0)
    else:
      a, b, c, w0, w1, w2 = best
      lr.extend([vf, vf, vf])
      lc.extend([a, b, c])
      lv.extend([w0, w1, w2])
  return sp.csr_matrix((lv, (lr, lc)), shape=(n_vf, n_vb))


def extract_base_only(data: dict[str, Any]) -> dict[str, Any]:
  """Merges flat coplanar shaping faces to build the reduced base-only mesh.

  Args:
    data: Model input dictionary containing `nV`, `flat`, `posBase`, `edges`,
      `baseFoldAngles`, `faces`, and optional `faceLayerRanks`.

  Returns:
    Reduced solver dictionary containing base vertices, axial bars, dihedral
    hinges, sparse barycentric lift matrix `L_lift`, and residual vectors.
  """
  n_vf = int(data['nV'])
  flat_f = np.asarray(data['flat'], dtype=np.float64).reshape(n_vf, 2)
  pos_base_f = np.asarray(data['posBase'], dtype=np.float64).reshape(n_vf, 3)
  edges_f = [tuple(map(int, e)) for e in data['edges']]
  bfa_f = np.asarray(data['baseFoldAngles'], dtype=np.float64)
  faces_f = [list(map(int, fc)) for fc in data['faces']]
  n_ff = len(faces_f)
  raw_ranks = data.get('faceLayerRanks')
  if (
      raw_ranks is not None
      and len(raw_ranks) == n_ff
      and max(raw_ranks) > min(raw_ranks)
  ):
    fo_f = np.asarray(raw_ranks, dtype=np.float64)
    has_exact_fo = True
  else:
    fo_f = estimate_face_layer_ranks_laplacian(
        flat_f, pos_base_f, edges_f, faces_f, bfa_f
    )
    has_exact_fo = False

  emap = {(min(u, v), max(u, v)): ei for ei, (u, v) in enumerate(edges_f)}
  comp_polys, comp_fo, o2c, comps = _merge_flat_regions(
      flat_f, pos_base_f, faces_f, emap, bfa_f, fo_f
  )
  simple, bea = _simplify_collinear_vertices(comp_polys, flat_f, emap, bfa_f)

  used_set: set[int] = set()
  for ring in simple:
    used_set.update(ring)
  used_old = sorted(used_set)
  o2n = {ov: ni for ni, ov in enumerate(used_old)}
  n_vb = len(used_old)
  flat_b = flat_f[used_old].copy()
  pos_base_b = pos_base_f[used_old].copy()
  faces_b = [[o2n[v] for v in r] for r in simple]

  bh = _build_base_bars_and_hinges(
      faces_b, flat_b, pos_base_b, used_old, bea, comp_fo
  )
  l_lift = _build_barycentric_lift(
      n_vf, n_vb, flat_f, flat_b, faces_f, o2c, o2n, bh['ftris']
  )

  root_ci = int(o2c[int(data['rootFace'])])
  root_verts_b = np.array(faces_b[root_ci][:3], dtype=np.int32)
  fo_span = max(1.0, float(comp_fo.max() - comp_fo.min()))
  fo_min = float(comp_fo.min())
  vs, vc_arr = np.zeros(n_vb), np.zeros(n_vb)
  for ci, fc in enumerate(faces_b):
    rank_n = (comp_fo[ci] - fo_min) / fo_span - 0.5
    for v in fc:
      vs[v] += rank_n
      vc_arr[v] += 1.0
  v_rank_b = vs / np.maximum(vc_arr, 1.0)

  bp = np.array(bh['bpairs'], dtype=np.int32)
  bl = np.array(bh['blens'], dtype=np.float64)
  hv_l = bh['hv_l']
  hv = (
      np.array(hv_l, dtype=np.int32)
      if hv_l
      else np.zeros((0, 4), dtype=np.int32)
  )
  h_is_b = np.array(bh['hb_l'], dtype=bool)
  h_sgn = np.where(
      h_is_b, np.sign(np.array(bh['hang_l'], dtype=np.float64)), 0.0
  )
  h_nest = np.array(bh['hnest_l'], dtype=np.float64)
  h_dir = np.array(bh['hdir_l'], dtype=np.int8)
  h_len = np.array(bh['hlen_l'], dtype=np.float64)
  # Treat hinges separating >1 ply (`h_nest > 1`) on orthogonal axes as minor
  # (book/wrapper) folds when exact `faceLayerRanks` are available; otherwise
  # use a relative rank step threshold.
  if has_exact_fo or not np.any(h_is_b):
    nest_cut = 1.0
  else:
    nest_cut = float(np.median(h_nest[h_is_b])) * 1.5
  n_b, n_h = len(bl), len(hv)
  h_minor = h_is_b & ((h_dir == 1) | (h_dir == 2)) & (h_nest > nest_cut)
  # Region classification per base hinge (`intra_flap`, `ls_pocket`) when
  # `facesRegion` / `regions` metadata is provided from `shaped_3d.fold`.
  faces_region = data.get('facesRegion')
  regions_meta = data.get('regions') or []
  n_c = len(comps)
  comp_regs: list[set[int]] = [set() for _ in range(n_c)]
  comp_kinds: list[set[str]] = [set() for _ in range(n_c)]
  if isinstance(faces_region, list) and len(faces_region) == n_ff:
    for ci, fl in enumerate(comps):
      for f_orig in fl:
        raw_r = faces_region[f_orig]
        if raw_r is None:
          continue
        reg_i = int(raw_r)
        comp_regs[ci].add(reg_i)
        if 0 <= reg_i < len(regions_meta):
          comp_kinds[ci].add(str(regions_meta[reg_i].get('kind', '')))
  hc_arr = bh['hc_l']
  h_intra_flap = np.zeros(n_h, dtype=bool)
  h_ls_pocket = np.zeros(n_h, dtype=bool)
  for hi, (c1, c2) in enumerate(hc_arr):
    if not h_is_b[hi]:
      continue
    ks1, ks2 = comp_kinds[c1], comp_kinds[c2]
    is_f1, is_f2 = ('flap' in ks1), ('flap' in ks2)
    shared_reg = bool(comp_regs[c1] & comp_regs[c2])
    if 'reserved' in ks1 or 'reserved' in ks2:
      h_ls_pocket[hi] = True
    if (
        (is_f1 and is_f2 and (shared_reg or h_nest[hi] <= 3.0))
        or ((is_f1 or is_f2) and h_nest[hi] <= 1.5)
    ):
      h_intra_flap[hi] = True
  if not np.any(h_intra_flap):
    h_intra_flap = h_is_b & (h_nest <= 2.0)
  if not np.any(h_ls_pocket):
    h_ls_pocket = h_is_b & (h_dir >= 3) & (h_nest <= 5.0)
  b_rows = np.repeat(np.arange(n_b, dtype=np.int32), 6)
  b_cols = np.empty(n_b * 6, dtype=np.int32)
  b_cols[0::6] = 3 * bp[:, 0]
  b_cols[1::6] = 3 * bp[:, 0] + 1
  b_cols[2::6] = 3 * bp[:, 0] + 2
  b_cols[3::6] = 3 * bp[:, 1]
  b_cols[4::6] = 3 * bp[:, 1] + 1
  b_cols[5::6] = 3 * bp[:, 1] + 2
  h_rows = np.repeat(np.arange(n_h, dtype=np.int32), 12)
  h_cols = (
      3 * hv[:, :, None] + np.arange(3, dtype=np.int32)[None, None, :]
  ).reshape(-1)
  tris_b = np.array([(a, b, c) for (a, b, c, _) in bh['btris']], dtype=np.int32)
  tri_area0 = 0.5 * np.abs(
      (flat_b[tris_b[:, 1], 0] - flat_b[tris_b[:, 0], 0])
      * (flat_b[tris_b[:, 2], 1] - flat_b[tris_b[:, 0], 1])
      - (flat_b[tris_b[:, 2], 0] - flat_b[tris_b[:, 0], 0])
      * (flat_b[tris_b[:, 1], 1] - flat_b[tris_b[:, 0], 1])
  )
  h_mid = (
      0.5 * (flat_b[hv[:, 0]] + flat_b[hv[:, 1]])
      if n_h > 0
      else np.zeros((0, 2))
  )
  flat3_b = np.zeros((n_vb, 3), dtype=np.float64)
  flat3_b[:, :2] = flat_b
  flat3_f = np.zeros((n_vf, 3), dtype=np.float64)
  flat3_f[:, :2] = flat_f
  bar_w = np.clip(bl / float(np.median(bl)), 0.25, 4.0)
  return {
      'slug': data.get('slug', 'model'),
      'gridSize': int(data.get('gridSize', 40)),
      'has_exact_fo': has_exact_fo,
      'nV_full': n_vf,
      'nV': n_vb,
      'used_old': np.array(used_old, dtype=np.int32),
      'nB': n_b,
      'nH': n_h,
      'skipped': bh['skipped'],
      'flat': flat_b,
      'flat3': flat3_b,
      'pos_base': pos_base_b,
      'bp': bp,
      'bl': bl,
      'bar_w': bar_w,
      'b_rows': b_rows,
      'b_cols': b_cols,
      'hv': hv,
      'h_rows': h_rows,
      'h_cols': h_cols,
      'h_is_base': h_is_b,
      'h_sgn': h_sgn,
      'h_nest': h_nest,
      'h_dir': h_dir,
      'h_minor': h_minor,
      'h_intra_flap': h_intra_flap,
      'h_ls_pocket': h_ls_pocket,
      'h_len': h_len,
      'h_mid': h_mid,
      'v_rank': v_rank_b,
      'root_verts': root_verts_b,
      'pin_idx': np.concatenate([3 * root_verts_b + d for d in range(3)]),
      'tris': tris_b,
      'tri_area0': tri_area0,
      'total_area0': float(tri_area0.sum()),
      'L_lift': l_lift,
      'flat3_f': flat3_f,
      'pos_base_f': pos_base_f,
      'base_lift_residual': pos_base_f - (l_lift @ pos_base_b),
  }


def compute_dihedrals(
    p: np.ndarray,
    hv: np.ndarray,
    prev_th: np.ndarray | None = None,
    return_jac: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
  """Computes unwrapped `atan2` signed dihedral angles and exact gradients."""
  if len(hv) == 0:
    empty = np.zeros(0, dtype=np.float64)
    return (
        empty,
        np.zeros(0, dtype=bool),
        np.zeros((0, 4, 3)) if return_jac else None,
    )
  p3, p4, p1, p2 = p[hv[:, 0]], p[hv[:, 1]], p[hv[:, 2]], p[hv[:, 3]]
  e = p4 - p3
  el = np.linalg.norm(e, axis=1)
  valid = el > 1e-8
  inv_l = 1.0 / np.where(valid, el, 1.0)
  u = e * inv_l[:, None]
  a1, a2 = p1 - p3, p2 - p4
  n1, n2 = np.cross(e, a1), -np.cross(e, a2)
  a1_n, a2_n = np.linalg.norm(n1, axis=1), np.linalg.norm(n2, axis=1)
  valid &= (a1_n > 1e-10) & (a2_n > 1e-10)
  n1h = n1 / np.where(a1_n > 1e-10, a1_n, 1.0)[:, None]
  n2h = n2 / np.where(a2_n > 1e-10, a2_n, 1.0)[:, None]
  th = np.arctan2(
      -np.einsum('ij,ij->i', u, np.cross(n1h, n2h)),
      np.einsum('ij,ij->i', n1h, n2h),
  )
  if prev_th is not None:
    th = th - np.round((th - prev_th) / (2.0 * math.pi)) * (2.0 * math.pi)
  if not return_jac:
    return th, valid, None
  h1 = np.maximum(np.where(a1_n > 1e-10, a1_n, 1.0) * inv_l, 1e-3)
  h2 = np.maximum(np.where(a2_n > 1e-10, a2_n, 1.0) * inv_l, 1e-3)
  s1 = np.einsum('ij,ij->i', a1, u) * inv_l
  s2 = np.einsum('ij,ij->i', p2 - p3, u) * inv_l
  g1, g2 = n1h / h1[:, None], n2h / h2[:, None]
  g3 = -(1.0 - s1)[:, None] * g1 - (1.0 - s2)[:, None] * g2
  g4 = -s1[:, None] * g1 - s2[:, None] * g2
  grad = np.stack([g3, g4, g1, g2], axis=1)
  grad[~valid] = 0.0
  return th, valid, grad


def lm_solve(
    p_init: np.ndarray,
    p_prev: np.ndarray,
    prev_th: np.ndarray,
    sd: dict[str, Any],
    th_tgt: np.ndarray,
    w_h: np.ndarray,
    *,
    w_bar: float = 360.0,
    w_sign: float = 16.0,
    sign_margin: float = 0.0,
    gamma_v: float | np.ndarray = 0.25,
    pin_ref: np.ndarray | None = None,
    w_pin: float = 1e-4,
    guide_ref: np.ndarray | None = None,
    w_guide: float = 0.0,
    max_iters: int = 9,
    step_cap: float = 0.065,
) -> tuple[np.ndarray, np.ndarray]:
  """Runs damped sparse Levenberg-Marquardt along the isometric manifold.

  LM damping multiplies only hinge curvature and viscous inertia `gamma_v`
  (never the axial bar Hessian), allowing smooth glide along zero-strain modes.

  Args:
    p_init: Initial vertex coordinates of shape `(nV, 3)`.
    p_prev: Reference previous-frame coordinates for viscous inertia.
    prev_th: Previous unwrapped hinge dihedral angles `(nH,)`.
    sd: Base-only solver dictionary from `extract_base_only`.
    th_tgt: Target dihedral angles `(nH,)`.
    w_h: Per-hinge target stiffness weights `(nH,)`.
    w_bar: Axial bar stiffness multiplier.
    w_sign: Unilateral M/V sign-barrier weight.
    sign_margin: Margin in radians for the sign barrier.
    gamma_v: Viscous implicit-Euler inertia weight (scalar or per-vertex).
    pin_ref: Optional coordinate pin target `(nV, 3)`.
    w_pin: Soft pinning stiffness applied toward `pin_ref`.
    guide_ref: Optional rotation-aligned reference coordinates `(nV, 3)` for
      branch guidance.
    w_guide: Soft coordinate guidance stiffness applied toward `guide_ref`.
    max_iters: Maximum LM iterations.
    step_cap: Per-step vertex displacement cap.

  Returns:
    Tuple `(positions, angles)` with updated coordinates `(nV, 3)` and
    unwrapped dihedral angles `(nH,)`.
  """
  n_v = sd['nV']
  ndof = 3 * n_v
  bp, bl = sd['bp'], sd['bl']
  inv_bl = 1.0 / np.maximum(bl, 2e-3)
  bw = w_bar * sd['bar_w']
  sbw = np.sqrt(bw)
  b_rows, b_cols = sd['b_rows'], sd['b_cols']
  hv, h_rows, h_cols = sd['hv'], sd['h_rows'], sd['h_cols']
  h_base, h_sgn = sd['h_is_base'], sd['h_sgn']
  pin_idx = sd['pin_idx']
  gv = (
      np.full(ndof, float(gamma_v))
      if np.ndim(gamma_v) == 0
      else np.repeat(gamma_v, 3)
  )
  pf = p_prev.reshape(-1)
  gf = (
      guide_ref.reshape(-1)
      if (guide_ref is not None and w_guide > 0.0)
      else None
  )
  wg = float(w_guide) if gf is not None else 0.0
  pin_ref_v = (pin_ref if pin_ref is not None else p_prev)[
      sd['root_verts']
  ].reshape(-1)

  def _energy(x: np.ndarray, pth: np.ndarray) -> tuple[float, np.ndarray]:
    d = np.linalg.norm(x[bp[:, 1]] - x[bp[:, 0]], axis=1)
    rb = (d - bl) * inv_bl
    eb = 0.5 * float(np.dot(bw * rb, rb))
    th, val, _ = compute_dihedrals(x, hv, pth, return_jac=False)
    rh = np.where(val, th - th_tgt, 0.0)
    eh = 0.5 * float(np.dot(w_h * rh, rh))
    es = 0.0
    if w_sign > 0.0:
      viol = np.where(
          h_base & val, np.maximum(0.0, sign_margin - h_sgn * th), 0.0
      )
      es = 0.5 * w_sign * float(np.dot(viol, viol))
    dp = x.reshape(-1) - pf
    ev = 0.5 * float(np.dot(gv * dp, dp))
    eg = 0.0
    if gf is not None:
      dg = x.reshape(-1) - gf
      eg = 0.5 * wg * float(np.dot(dg, dg))
    pr = x.reshape(-1)[pin_idx] - pin_ref_v
    ep = 0.5 * w_pin * float(np.dot(pr, pr))
    return eb + eh + es + ev + eg + ep, th

  p = p_init.copy()
  th_ref = prev_th.copy()
  lam = 1e-4
  e_cur, _ = _energy(p, th_ref)
  for _ in range(max_iters):
    vec = p[bp[:, 1]] - p[bp[:, 0]]
    d = np.linalg.norm(vec, axis=1)
    u = vec * (inv_bl / np.maximum(d, 1e-10))[:, None]
    rb = (d - bl) * inv_bl
    bv_raw = np.empty((sd['nB'], 6), dtype=np.float64)
    bv_raw[:, :3] = -u
    bv_raw[:, 3:] = u
    jb_raw = sp.csr_matrix(
        (bv_raw.ravel(), (b_rows, b_cols)), shape=(sd['nB'], ndof)
    )
    jb_w = sp.csr_matrix(
        ((bv_raw * sbw[:, None]).ravel(), (b_rows, b_cols)),
        shape=(sd['nB'], ndof),
    )

    th, val, grad = compute_dihedrals(p, hv, th_ref, return_jac=True)
    rh = np.where(val, th - th_tgt, 0.0)
    we = np.where(val, w_h, 0.0)
    rhs_h = we * rh
    if w_sign > 0.0:
      viol = np.where(
          h_base & val, np.maximum(0.0, sign_margin - h_sgn * th), 0.0
      )
      acts = viol > 0.0
      we = np.where(acts, we + w_sign, we)
      rhs_h = np.where(acts, rhs_h - w_sign * h_sgn * viol, rhs_h)
    jh_raw = sp.csr_matrix(
        (grad.ravel(), (h_rows, h_cols)), shape=(sd['nH'], ndof)
    )
    jh_w = sp.csr_matrix(
        (
            (grad * np.sqrt(np.maximum(we, 0.0))[:, None, None]).ravel(),
            (h_rows, h_cols),
        ),
        shape=(sd['nH'], ndof),
    )
    hh = jh_w.T @ jh_w
    h_diag = np.asarray(hh.diagonal(), dtype=np.float64)
    h_base_mat = ((jb_w.T @ jb_w) + hh).tocsc()
    g_vec = (
        (jb_raw.T @ (bw * rb)) + (jh_raw.T @ rhs_h) + gv * (p.reshape(-1) - pf)
    )
    if gf is not None:
      g_vec += wg * (p.reshape(-1) - gf)
    g_vec[pin_idx] += w_pin * (p.reshape(-1)[pin_idx] - pin_ref_v)
    if float(np.max(np.abs(g_vec))) < 1e-4 and float(np.max(np.abs(rb))) < 2e-4:
      break

    accepted = False
    for _ in range(5):
      d_add = gv + wg + lam * (h_diag + 1e-2) + 1e-6
      d_add[pin_idx] += w_pin
      h_mat = h_base_mat + sp.diags(d_add, format='csc')
      step = spla.spsolve(h_mat, -g_vec, permc_spec='MMD_AT_PLUS_A')
      if not np.all(np.isfinite(step)):
        lam = min(lam * 10.0, 1e5)
        continue
      ms = float(np.max(np.abs(step)))
      scale = min(1.0, step_cap / ms) if ms > step_cap else 1.0
      for sfac in (scale, 0.5 * scale, 0.25 * scale):
        cand = p + (sfac * step).reshape(n_v, 3)
        ec, thc = _energy(cand, th_ref)
        if ec < e_cur:
          p, th_ref, e_cur = cand, thc, ec
          lam = max(1e-6, lam * 0.4)
          accepted = True
          break
      if accepted:
        if ms < 3e-5:
          return p, th_ref
        break
      lam = min(lam * 6.0, 1e5)
    if not accepted:
      break
  return p, th_ref


def kabsch(
    src: np.ndarray, ref: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Optimal proper rigid rotation `R` (`det(R) = +1`) mapping `src` to `ref`."""
  cs, cr = src.mean(axis=0), ref.mean(axis=0)
  u, _, vt = np.linalg.svd((src - cs).T @ (ref - cr))
  rot = vt.T @ u.T
  if np.linalg.det(rot) < 0.0:
    vt[-1, :] *= -1.0
    rot = vt.T @ u.T
  return rot, cs, cr


def _r2q(rot: np.ndarray) -> np.ndarray:
  """Converts a `3x3` proper rotation matrix into a unit quaternion."""
  tr = rot[0, 0] + rot[1, 1] + rot[2, 2]
  if tr > 0.0:
    s = 2.0 * math.sqrt(tr + 1.0)
    q = np.array([
        0.25 * s,
        (rot[2, 1] - rot[1, 2]) / s,
        (rot[0, 2] - rot[2, 0]) / s,
        (rot[1, 0] - rot[0, 1]) / s,
    ])
  elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
    s = 2.0 * math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
    q = np.array([
        (rot[2, 1] - rot[1, 2]) / s,
        0.25 * s,
        (rot[0, 1] + rot[1, 0]) / s,
        (rot[0, 2] + rot[2, 0]) / s,
    ])
  elif rot[1, 1] > rot[2, 2]:
    s = 2.0 * math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
    q = np.array([
        (rot[0, 2] - rot[2, 0]) / s,
        (rot[0, 1] + rot[1, 0]) / s,
        0.25 * s,
        (rot[1, 2] + rot[2, 1]) / s,
    ])
  else:
    s = 2.0 * math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
    q = np.array([
        (rot[1, 0] - rot[0, 1]) / s,
        (rot[0, 2] + rot[2, 0]) / s,
        (rot[1, 2] + rot[2, 1]) / s,
        0.25 * s,
    ])
  return q / (np.linalg.norm(q) + 1e-15)


def _q2r(q: np.ndarray) -> np.ndarray:
  w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
  return np.array(
      [
          [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
      ],
      dtype=np.float64,
  )


def ground_frames_so3(
    frames: Sequence[np.ndarray],
    flat3: np.ndarray,
    target_base: np.ndarray,
    *,
    mode: str = 'pca',
    mask: np.ndarray | None = None,
    smooth_passes: int = 36,
) -> list[np.ndarray]:
  """C^2-smooth `SO(3)` rigid grounding (`det = +1`, zero added strain)."""
  k_len = len(frames)
  seq = [flat3.copy()]
  for k in range(1, k_len):
    rk, cs, cr = kabsch(frames[k], seq[-1])
    seq.append((frames[k] - cs) @ rk.T + cr)
  r0, _, _ = kabsch(seq[0], flat3)
  rk_end, _, _ = kabsch(seq[-1], target_base)
  quats = np.zeros((k_len, 4), dtype=np.float64)
  quats[0] = _r2q(r0)
  quats[-1] = _r2q(rk_end)
  for k in range(1, k_len - 1):
    u = k / (k_len - 1)
    w = u * u * (3.0 - 2.0 * u)
    if mode == 'left_half' and mask is not None and int(mask.sum()) >= 3:
      ref_m = (1.0 - w) * flat3[mask] + w * target_base[mask]
      rtot, _, _ = kabsch(seq[k][mask], ref_m)
    else:
      ref = (1.0 - w) * flat3 + w * target_base
      rtot, _, _ = kabsch(seq[k], ref)
      if mode == 'pca':
        pa = (seq[k] - seq[k].mean(axis=0)) @ rtot.T
        ev, evec = np.linalg.eigh((pa.T @ pa) / max(1, len(pa)))
        n = evec[:, 0]
        if n[2] < 0.0:
          n = -n
        vc = np.cross(n, np.array([0.0, 0.0, 1.0]))
        sn = float(np.linalg.norm(vc))
        if sn > 1e-8 and ev[1] > 1.15 * ev[0]:
          env = min(1.0, math.sin(math.pi * u) * 1.8)
          tw = env * min(1.0, (ev[1] / max(ev[0], 1e-10) - 1.0) / 1.5)
          ang = tw * math.atan2(sn, float(np.clip(n[2], -1.0, 1.0)))
          rtot = _axis_angle_matrix(vc / sn, ang) @ rtot
    q = _r2q(rtot)
    if float(np.dot(q, quats[k - 1])) < 0.0:
      q = -q
    quats[k] = q
  if float(np.dot(quats[-1], quats[-2])) < 0.0:
    quats[-1] = -quats[-1]
  cur = quats.copy()
  for _ in range(smooth_passes):
    nxt = cur.copy()
    for k in range(1, k_len - 1):
      pq = cur[k - 1] * (
          1.0 if float(np.dot(cur[k - 1], cur[k])) >= 0.0 else -1.0
      )
      rq = cur[k + 1] * (
          1.0 if float(np.dot(cur[k + 1], cur[k])) >= 0.0 else -1.0
      )
      avg = 0.25 * pq + 0.5 * cur[k] + 0.25 * rq
      nxt[k] = avg / (np.linalg.norm(avg) + 1e-15)
    cur = nxt
  c0, c1 = flat3.mean(axis=0), target_base.mean(axis=0)
  out = [flat3.copy()]
  for k in range(1, k_len - 1):
    u = k / (k_len - 1)
    w = u * u * (3.0 - 2.0 * u)
    out.append(
        (seq[k] - seq[k].mean(axis=0)) @ _q2r(cur[k]).T
        + ((1.0 - w) * c0 + w * c1)
    )
  out.append(target_base.copy())
  return out


def frame_strain_stats(
    p: np.ndarray, sd: dict[str, Any]
) -> tuple[float, float, float, float, int]:
  """Returns `(max_edge_pct, p95_edge_pct, area_dev_pct, warp_pct, over20_count)`."""
  d = np.linalg.norm(p[sd['bp'][:, 1]] - p[sd['bp'][:, 0]], axis=1)
  rel = np.abs(d - sd['bl']) / np.maximum(sd['bl'], 1e-6)
  t = sd['tris']
  a = 0.5 * np.linalg.norm(
      np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1
  )
  ad = abs(float(a.sum()) / sd['total_area0'] - 1.0) * 100.0
  ratio = np.abs(a / np.maximum(sd['tri_area0'], 1e-12) - 1.0)
  wp = float(sd['tri_area0'][ratio > 0.15].sum() / sd['total_area0'] * 100.0)
  n20 = int((ratio > 0.20).sum())
  return (
      float(rel.max() * 100.0),
      float(np.percentile(rel, 95) * 100.0),
      ad,
      wp,
      n20,
  )


def unfold_tail_exact(
    p: np.ndarray,
    prev_th: np.ndarray,
    back: list[np.ndarray],
    sd: dict[str, Any],
    lscale: np.ndarray,
    max_extra: int = 55,
) -> tuple[np.ndarray, float, float]:
  """Unfolds residual `+-180 deg` corners to exact flat paper via adaptive saddle relief."""
  h_base, h_sgn = sd['h_is_base'], sd['h_sgn']
  th_z = np.zeros(sd['nH'], dtype=np.float64)
  p_cur, th_cur = p.copy(), prev_th.copy()
  stall, n_escapes = 0, 0
  if np.any(h_base):
    init_mod = np.abs(wrap_pi(th_cur[h_base])) * 180.0 / math.pi
    best_mx, best_mean = float(init_mod.max()), float(init_mod.mean())
  else:
    best_mx, best_mean = 0.0, 0.0
  for uf in range(max_extra):
    if not np.any(h_base):
      break
    a_mod = np.abs(wrap_pi(th_cur[h_base])) * 180.0 / math.pi
    mx_d, mean_d = float(a_mod.max()), float(a_mod.mean())
    if mx_d < 0.25:
      break
    if uf > 0:
      if mx_d < best_mx - 0.5 or mean_d < best_mean - 0.3:
        stall = 0
        best_mx = min(best_mx, mx_d)
        best_mean = min(best_mean, mean_d)
      else:
        stall += 1
    th_fixed = wrap_pi(th_cur)
    near_pi = h_base & (np.abs(th_fixed) > 2.75)
    th_fixed = np.where(near_pi, h_sgn * np.abs(th_fixed), th_fixed)
    extra_w = np.where(
        h_base,
        1.0
        + (4.0 if stall >= 3 else 3.0) * (np.abs(wrap_pi(th_fixed)) / math.pi),
        1.0,
    )
    escaped = False
    if stall >= 3:
      wb = 160.0 if stall < 6 else 70.0
      w_flat = 0.08 if stall >= 4 else 0.25
      gv = max(0.015, 0.20 * (0.8 ** max(0, uf - 2)))
      w_uf = lscale * np.where(h_base, 4.5, w_flat) * extra_w
      p_tmp, _ = lm_solve(
          p_cur,
          p_cur,
          th_fixed,
          sd,
          th_z,
          w_uf,
          w_bar=wb,
          w_sign=0.0,
          gamma_v=gv,
          pin_ref=p_cur,
          w_pin=1e-4,
          max_iters=10,
          step_cap=0.05,
      )
      th_t, _, _ = compute_dihedrals(
          p_tmp, sd['hv'], th_fixed, return_jac=False
      )
      p_nxt, th_nxt = lm_solve(
          p_tmp,
          p_tmp,
          th_t,
          sd,
          np.where(h_base, wrap_pi(th_t) * 0.72, 0.0),
          lscale * np.where(h_base, 0.55, 0.35),
          w_bar=560.0,
          w_sign=0.0,
          gamma_v=0.30,
          pin_ref=p_tmp,
          w_pin=1e-4,
          max_iters=7,
      )
      if (stall >= 7 and mean_d < 45.0) or (stall >= 12 and mean_d < 65.0):
        n_escapes += 1
        r0, cs0, cr0 = kabsch(p_nxt, sd['flat3'])
        pa = (p_nxt - cs0) @ r0.T + cr0
        alpha = min(
            0.75,
            DEFAULT_SOLVER_CONFIG.stall_blend_alpha + 0.15 * (n_escapes - 1),
        )
        pa_blend = (1.0 - alpha) * pa + alpha * sd['flat3']
        tht, _, _ = compute_dihedrals(pa_blend, sd['hv'], return_jac=False)
        p_mid, th_mid = lm_solve(
            pa_blend,
            pa_blend,
            tht,
            sd,
            np.where(h_base, 0.20 * wrap_pi(tht), 0.0),
            lscale * np.where(h_base, 2.5, 0.18),
            w_bar=280.0,
            w_sign=0.0,
            gamma_v=0.30,
            pin_ref=sd['flat3'],
            w_pin=1e-3,
            max_iters=8,
        )
        p_nxt, th_nxt = lm_solve(
            p_mid,
            p_mid,
            th_mid,
            sd,
            np.where(h_base, 0.75 * wrap_pi(th_mid), 0.0),
            lscale * np.where(h_base, 1.0, 0.40),
            w_bar=640.0,
            w_sign=0.0,
            gamma_v=0.40,
            pin_ref=sd['flat3'],
            w_pin=1e-3,
            max_iters=7,
        )
        stall = 0
        escaped = True
    else:
      w_uf = lscale * np.where(h_base, 2.8, 0.8) * extra_w
      gv = max(0.004, 0.30 * (0.72**uf))
      p_nxt, th_nxt = lm_solve(
          p_cur,
          p_cur,
          th_fixed,
          sd,
          th_z,
          w_uf,
          w_bar=520.0,
          w_sign=0.0,
          gamma_v=gv,
          pin_ref=p_cur,
          w_pin=1e-4,
          max_iters=9,
      )
    a_nxt = np.abs(wrap_pi(th_nxt[h_base])) * 180.0 / math.pi
    mx_nxt, mean_nxt = float(a_nxt.max()), float(a_nxt.mean())
    made_progress = (
        escaped
        or stall < 3
        or mx_nxt < best_mx - 0.5
        or mean_nxt < best_mean - 0.2
    )
    step_d = float(np.linalg.norm(p_nxt - p_cur, axis=1).max())
    if made_progress and (step_d > 0.003 or escaped):
      back.append(p_nxt.copy())
      p_cur, th_cur = p_nxt, th_nxt
    if escaped:
      best_mx = min(best_mx, mx_nxt)
      best_mean = min(best_mean, mean_nxt)
  rem = (
      float(np.abs(wrap_pi(th_cur[h_base])).max()) * 180.0 / math.pi
      if np.any(h_base)
      else 0.0
  )
  r0, cs0, cr0 = kabsch(p_cur, sd['flat3'])
  fg = float(
      np.linalg.norm((p_cur - cs0) @ r0.T + cr0 - sd['flat3'], axis=1).max()
  )
  return p_cur, rem, fg


def fold_tail_exact(
    p: np.ndarray,
    prev_th: np.ndarray,
    raw_fwd: list[np.ndarray],
    sd: dict[str, Any],
    lscale: np.ndarray,
    max_extra: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
  """Closes residual forward-fold flaps onto `pos_base` via adaptive saddle relief."""
  cfg = DEFAULT_SOLVER_CONFIG
  h_base, h_sgn = sd['h_is_base'], sd['h_sgn']
  th_180 = np.where(h_base, h_sgn * math.pi, 0.0)
  p_cur, th_cur = p.copy(), prev_th.copy()
  if not np.any(h_base):
    return p_cur, th_cur
  stall, n_escapes = 0, 0
  best_err = signed_base_angle_error_deg(th_cur, h_base, h_sgn)
  for uf in range(max_extra):
    err_deg = signed_base_angle_error_deg(th_cur, h_base, h_sgn)
    mx_err = (
        float(np.abs(th_cur[h_base] - h_sgn[h_base] * math.pi).max())
        * 180.0
        / math.pi
    )
    if err_deg < 0.25 and mx_err < 1.5:
      break
    if uf > 0:
      if err_deg < best_err - 0.5:
        stall = 0
        best_err = err_deg
      else:
        stall += 1
    escaped = False
    if stall >= 3:
      rem_frac = np.abs(th_cur - th_180) / math.pi
      extra_w = np.where(h_base, 1.0 + 3.0 * np.minimum(1.5, rem_frac), 1.0)
      wb = 200.0 if stall < 6 else 90.0
      p_tmp, th_t = lm_solve(
          p_cur,
          p_cur,
          th_cur,
          sd,
          th_180,
          lscale * np.where(h_base, 4.5, 0.12) * extra_w,
          w_bar=wb,
          w_sign=cfg.w_sign_fwd,
          gamma_v=0.08,
          pin_ref=p_cur,
          w_pin=cfg.w_pin_cont,
          max_iters=9,
          step_cap=0.05,
      )
      p_nxt, th_nxt = lm_solve(
          p_tmp,
          p_tmp,
          th_t,
          sd,
          th_180,
          lscale * np.where(h_base, 3.0, 0.40),
          w_bar=680.0,
          w_sign=cfg.w_sign_fwd,
          gamma_v=0.08,
          pin_ref=p_tmp,
          w_pin=cfg.w_pin_cont,
          max_iters=8,
      )
      if stall >= 6 and err_deg < 40.0:
        n_escapes += 1
        rb, csb, crb = kabsch(p_nxt, sd['pos_base'])
        pa = (p_nxt - csb) @ rb.T + crb
        alpha = min(0.75, 0.28 + 0.15 * (n_escapes - 1))
        pa_blend = (1.0 - alpha) * pa + alpha * sd['pos_base']
        tht, _, _ = compute_dihedrals(
            pa_blend, sd['hv'], prev_th=th_nxt, return_jac=False
        )
        p_mid, th_mid = lm_solve(
            pa_blend,
            pa_blend,
            tht,
            sd,
            th_180,
            lscale * np.where(h_base, 3.5, 0.20),
            w_bar=360.0,
            w_sign=cfg.w_sign_fwd,
            gamma_v=0.15,
            pin_ref=sd['pos_base'],
            w_pin=cfg.w_pin_cont,
            max_iters=8,
        )
        p_nxt, th_nxt = lm_solve(
            p_mid,
            p_mid,
            th_mid,
            sd,
            th_180,
            lscale * np.where(h_base, 3.0, 0.45),
            w_bar=720.0,
            w_sign=cfg.w_sign_fwd,
            gamma_v=0.10,
            pin_ref=sd['pos_base'],
            w_pin=cfg.w_pin_cont,
            max_iters=8,
        )
        stall = 0
        escaped = True
    else:
      p_nxt, th_nxt = lm_solve(
          p_cur,
          p_cur,
          th_cur,
          sd,
          th_180,
          lscale * np.where(h_base, 3.5, 0.45),
          w_bar=720.0,
          w_sign=cfg.w_sign_fwd,
          gamma_v=0.04,
          pin_ref=p_cur,
          w_pin=cfg.w_pin_cont,
          max_iters=9,
      )
    err_nxt = signed_base_angle_error_deg(th_nxt, h_base, h_sgn)
    step_d = float(np.linalg.norm(p_nxt - p_cur, axis=1).max())
    made_progress = escaped or stall < 3 or err_nxt < best_err - 0.2 or uf < 4
    if made_progress and (step_d > 0.003 or escaped):
      raw_fwd.append(p_nxt.copy())
      p_cur, th_cur = p_nxt, th_nxt
    if escaped:
      best_err = min(best_err, err_nxt)
  # Smoothly bridge any residual Kabsch gap to `pos_base` along the isometric
  # manifold using decelerating steps so the final interval neither stretches
  # linearly nor causes a velocity spike entering the pause at `baseCompleteT`.
  pre_err = signed_base_angle_error_deg(th_cur, h_base, h_sgn)
  rb, csb, crb = kabsch(p_cur, sd['pos_base'])
  pa = (p_cur - csb) @ rb.T + crb
  diffs = np.linalg.norm(pa - sd['pos_base'], axis=1)
  rem_rms = float(np.sqrt(np.mean(diffs * diffs)))
  rem_max = float(diffs.max())
  if (
      (rem_rms > 0.008 or rem_max > 0.015)
      and pre_err < 40.0
      and rem_max < 0.25
  ):
    th_start = th_cur.copy()
    n_bridge = max(3, min(8, int(math.ceil(rem_max / 0.025))))
    for bi in range(1, n_bridge + 1):
      u = bi / (n_bridge + 1)
      # Ease-in toward `pos_base` so step widths taper near the resting state.
      frac = 1.0 - (1.0 - u) ** 1.35
      p_bl = (1.0 - frac) * pa + frac * sd['pos_base']
      th_tgt_bi = (1.0 - frac) * th_start + frac * th_180
      th_bl, _, _ = compute_dihedrals(
          p_bl, sd['hv'], prev_th=th_cur, return_jac=False
      )
      p_cur, th_cur = lm_solve(
          p_bl,
          p_bl,
          th_bl,
          sd,
          th_tgt_bi,
          lscale * np.where(h_base, 2.5, 0.45),
          w_bar=720.0,
          w_sign=cfg.w_sign_fwd,
          gamma_v=0.45 + 0.6 * frac,
          pin_ref=p_bl,
          w_pin=cfg.w_pin_cont,
          guide_ref=p_bl,
          w_guide=12.0 * frac,
          max_iters=7,
      )
      raw_fwd.append(p_cur.copy())
  return p_cur, th_cur, pre_err


def polish_resample_bisect(
    frames: Sequence[np.ndarray],
    sd: dict[str, Any],
    *,
    target_k: int = 102,
    max_k: int = 131,
    power: float = 0.65,
    grounding: str = 'pca',
) -> list[np.ndarray]:
  """Runs coupled bar polish, arc-length resample, midpoint bisection, and SO(3) grounding."""
  h_base = sd['h_is_base']
  w_pol = np.where(h_base, 0.04, 0.35)
  left_mask = sd['flat'][:, 0] <= 0.501 if grounding == 'left_half' else None
  al = ground_frames_so3(
      frames,
      sd['flat3'],
      sd['pos_base'],
      mode=grounding,
      mask=left_mask,
      smooth_passes=32,
  )
  for k in range(1, len(al) - 1):
    _, p95, ad, wp, n20 = frame_strain_stats(al[k], sd)
    if p95 > 0.8 or ad > 0.4 or wp > 1.5 or n20 > 0:
      thk, _, _ = compute_dihedrals(al[k], sd['hv'], return_jac=False)
      al[k], _ = lm_solve(
          al[k],
          al[k],
          thk,
          sd,
          np.where(h_base, thk, 0.0),
          w_pol,
          w_bar=800.0,
          w_sign=0.0,
          gamma_v=0.35,
          max_iters=6,
      )
  al = ground_frames_so3(
      al,
      sd['flat3'],
      sd['pos_base'],
      mode=grounding,
      mask=left_mask,
      smooth_passes=30,
  )

  cum = [0.0]
  for k in range(1, len(al)):
    rms = float(np.sqrt(np.mean(np.sum((al[k] - al[k - 1]) ** 2, axis=1))))
    mx = float(np.linalg.norm(al[k] - al[k - 1], axis=1).max())
    cum.append(cum[-1] + (0.6 * rms + 0.4 * mx + 0.0018) ** power)
  tot = cum[-1] or 1.0
  # Always reserve ~22% of `max_k` for midpoint bisection on large rotations;
  # otherwise `target_k >= max_k` would skip bisection entirely.
  eff_target = min(target_k, max_k, max(3, int(round(max_k * 0.78))))
  res = [sd['flat3'].copy()]
  for i in range(1, eff_target - 1):
    tgt = (i / (eff_target - 1)) * tot
    hi = 1
    while hi < len(al) - 1 and cum[hi] < tgt:
      hi += 1
    lo = hi - 1
    f = max(0.0, min(1.0, (tgt - cum[lo]) / max(1e-9, cum[hi] - cum[lo])))
    pm = (1.0 - f) * al[lo] + f * al[hi]
    if 0.03 < f < 0.97:
      _, p95, ad, wp, n20 = frame_strain_stats(pm, sd)
      if p95 > 0.6 or ad > 0.35 or wp > 0.8 or n20 > 0:
        tha, _, _ = compute_dihedrals(al[lo], sd['hv'], return_jac=False)
        thb, _, _ = compute_dihedrals(
            al[hi], sd['hv'], prev_th=tha, return_jac=False
        )
        thm = (1.0 - f) * tha + f * thb
        pm, _ = lm_solve(
            pm,
            pm,
            thm,
            sd,
            np.where(h_base, thm, 0.0),
            w_pol,
            w_bar=750.0,
            w_sign=0.0,
            gamma_v=1.2,
            max_iters=6,
        )
    res.append(pm)
  res.append(sd['pos_base'].copy())

  for _ in range(4):
    if len(res) >= max_k:
      break
    nxt = [res[0]]
    added = 0
    for k in range(len(res) - 1):
      a, b = res[k], res[k + 1]
      mid = 0.5 * (a + b)
      _, _, ad, wp, n20 = frame_strain_stats(mid, sd)
      step = float(np.linalg.norm(b - a, axis=1).max())
      if (len(nxt) + (len(res) - k) <= max_k) and (
          ad > 0.7 or wp > 2.2 or n20 > 0 or step > 0.048
      ):
        tha, _, _ = compute_dihedrals(a, sd['hv'], return_jac=False)
        thb, _, _ = compute_dihedrals(
            b, sd['hv'], prev_th=tha, return_jac=False
        )
        thm = 0.5 * (tha + thb)
        pm, _ = lm_solve(
            mid,
            mid,
            thm,
            sd,
            np.where(h_base, thm, 0.0),
            w_pol,
            w_bar=750.0,
            w_sign=0.0,
            gamma_v=1.5,
            max_iters=6,
        )
        _, _, adm, _, _ = frame_strain_stats(pm, sd)
        if adm <= ad + 0.2:
          nxt.append(pm)
          added += 1
      nxt.append(b)
    res = nxt
    if added == 0:
      break
  res[0] = sd['flat3'].copy()
  res[-1] = sd['pos_base'].copy()
  return res


def lift_frames(
    fb: Sequence[np.ndarray], sd: dict[str, Any]
) -> list[np.ndarray]:
  """Lifts base-only `(nV_b, 3)` frames to the full showcase vertex set."""
  l_mat, res = sd['L_lift'], sd['base_lift_residual']
  k_len = len(fb)
  out = [sd['flat3_f'].copy()]
  for k in range(1, k_len - 1):
    u = k / (k_len - 1)
    out.append(l_mat @ fb[k] + (u * u * u) * res)
  out.append(sd['pos_base_f'].copy())
  return out


def prune_backtracks(
    frames: Sequence[np.ndarray],
    max_jump: int = 10,
    ratio_thresh: float = 0.45,
    max_chord: float = 0.055,
    sd: dict[str, Any] | None = None,
) -> tuple[list[np.ndarray], int]:
  """Removes isolated `A -> B -> A` bistable excursions via shortest-path DP.

  Args:
    frames: Sequence of `(nV, 3)` trajectory keyframes.
    max_jump: Maximum keyframe span allowed for a shortcut chord.
    ratio_thresh: Maximum chord-to-path RMS ratio triggering a skip.
    max_chord: Maximum vertex displacement along a skipped chord.
    sd: Optional base-only solver dict; when supplied, rejects any shortcut
      chord whose midpoint warps triangles or drifts surface area.

  Returns:
    Tuple `(pruned_frames, num_dropped)` preserving length `len(frames)`.
  """
  k_len = len(frames)
  if k_len <= 3:
    return [f.copy() for f in frames], 0
  pts = [np.asarray(f, dtype=np.float64).reshape(-1, 3) for f in frames]
  use_idx = (
      sd['used_old']
      if (sd is not None and len(pts[0]) == sd['nV_full'])
      else None
  )
  sr = np.zeros(k_len - 1, dtype=np.float64)
  sm = np.zeros(k_len - 1, dtype=np.float64)
  for k in range(k_len - 1):
    diff = pts[k + 1] - pts[k]
    d2 = np.sum(diff * diff, axis=1)
    sr[k] = float(np.sqrt(np.mean(d2)))
    sm[k] = float(np.sqrt(np.max(d2)))
  cum = np.zeros(k_len, dtype=np.float64)
  cum[1:] = np.cumsum(sr)

  dp = np.full(k_len, 1e18, dtype=np.float64)
  prev = np.full(k_len, -1, dtype=np.int32)
  dp[0] = 0.0
  for i in range(k_len - 1):
    c1 = dp[i] + sr[i] ** 2 + 0.25 * sm[i] ** 2
    if c1 < dp[i + 1]:
      dp[i + 1] = c1
      prev[i + 1] = i
    for j in range(i + 2, min(k_len, i + max_jump + 1)):
      path_rms = cum[j] - cum[i]
      diff = pts[j] - pts[i]
      d2 = np.sum(diff * diff, axis=1)
      dr = float(np.sqrt(np.mean(d2)))
      dm = float(np.sqrt(np.max(d2)))
      if dr < ratio_thresh * path_rms and dm < max_chord:
        if sd is not None:
          mid = 0.5 * (pts[i] + pts[j])
          mid_b = mid[use_idx] if use_idx is not None else mid
          _, _, mid_ad, mid_wp, mid_n20 = frame_strain_stats(mid_b, sd)
          if mid_ad > 2.5 or mid_wp > 8.0 or mid_n20 > 0:
            continue
        c = dp[i] + (dr**2 + 0.25 * dm**2) / (j - i)
        if c < dp[j]:
          dp[j] = c
          prev[j] = i

  path: list[int] = []
  cur = k_len - 1
  while cur != -1:
    path.append(int(cur))
    cur = int(prev[cur])
  path.reverse()

  out: list[np.ndarray] = []
  p = 0
  for k in range(k_len):
    while p + 1 < len(path) and path[p + 1] < k:
      p += 1
    if k == path[p]:
      out.append(pts[k].copy())
    elif p + 1 < len(path) and k == path[p + 1]:
      p += 1
      out.append(pts[k].copy())
    else:
      i0, i1 = path[p], path[p + 1]
      frac = (k - i0) / (i1 - i0)
      out.append((1.0 - frac) * pts[i0] + frac * pts[i1])
  return out, k_len - len(path)


def smooth_retime(
    frames: Sequence[np.ndarray],
    k_out: int = 131,
    power: float = 0.75,
    mix_max: float = 0.55,
    smooth_passes: int = 3,
) -> list[np.ndarray]:
  """Reparameterizes keyframes smoothly along a weighted RMS/max arc-length."""
  k_len = len(frames)
  pts = [np.asarray(f, dtype=np.float64).reshape(-1, 3) for f in frames]
  ds = np.zeros(k_len - 1, dtype=np.float64)
  for k in range(k_len - 1):
    diff = np.linalg.norm(pts[k + 1] - pts[k], axis=1)
    rms = float(np.sqrt(np.mean(diff * diff)))
    mx = float(np.max(diff))
    ds[k] = ((1.0 - mix_max) * rms + mix_max * mx + 0.002) ** power
  for _ in range(smooth_passes):
    nxt = ds.copy()
    if len(ds) > 2:
      nxt[1:-1] = 0.25 * ds[:-2] + 0.5 * ds[1:-1] + 0.25 * ds[2:]
    ds = nxt
  cum = np.zeros(k_len, dtype=np.float64)
  cum[1:] = np.cumsum(ds)
  tot = float(cum[-1]) or 1.0
  out = [pts[0].copy()]
  for i in range(1, k_out - 1):
    tgt = (i / (k_out - 1)) * tot
    hi = int(np.searchsorted(cum, tgt, side='left'))
    hi = max(1, min(k_len - 1, hi))
    lo = hi - 1
    frac = max(0.0, min(1.0, (tgt - cum[lo]) / max(1e-12, cum[hi] - cum[lo])))
    out.append((1.0 - frac) * pts[lo] + frac * pts[hi])
  out.append(pts[-1].copy())
  return out


def polish_base_frames_isometric(
    frames: Sequence[np.ndarray],
    sd: dict[str, Any],
    max_k: int | None = None,
    *,
    allow_bisect: bool = True,
) -> list[np.ndarray]:
  """Projects interpolated base frames onto the isometric manifold and bisects strained gaps."""
  h_base = sd['h_is_base']
  w_pol = np.where(h_base, 0.25, 0.35)
  out = [f.copy() for f in frames]
  for k in range(1, len(out) - 1):
    _, p95, ad, wp, n20 = frame_strain_stats(out[k], sd)
    if p95 > 0.8 or ad > 0.6 or wp > 1.5 or n20 > 0:
      th_prev, _, _ = compute_dihedrals(
          out[k - 1], sd['hv'], return_jac=False
      )
      th_next, _, _ = compute_dihedrals(
          out[k + 1], sd['hv'], prev_th=th_prev, return_jac=False
      )
      thm = 0.5 * (th_prev + th_next)
      d_orig = max(
          float(np.linalg.norm(out[k] - out[k - 1], axis=1).max()),
          float(np.linalg.norm(out[k + 1] - out[k], axis=1).max()),
      )
      cand, _ = lm_solve(
          out[k],
          out[k],
          thm,
          sd,
          np.where(h_base, thm, 0.0),
          w_pol,
          w_bar=750.0,
          w_sign=0.0,
          gamma_v=4.0,
          max_iters=6,
          step_cap=0.035,
      )
      d_cand = max(
          float(np.linalg.norm(cand - out[k - 1], axis=1).max()),
          float(np.linalg.norm(out[k + 1] - cand, axis=1).max()),
      )
      if d_cand <= max(1.25 * d_orig + 0.012, 0.045):
        out[k] = cand
      else:
        # Take the isometric projection damped toward `out[k]` if an unstable
        # bistable flap would otherwise jump toward an adjacent keyframe.
        blend = 0.5 * out[k] + 0.5 * cand
        _, _, adb, wpb, _ = frame_strain_stats(blend, sd)
        if adb < ad or wpb < wp:
          out[k] = blend
  if not allow_bisect:
    out[0] = sd['flat3'].copy()
    out[-1] = sd['pos_base'].copy()
    return out
  # Eliminate any remaining high-strain midpoint chord between adjacent frames.
  cap = max_k if max_k is not None else len(out)
  for _ in range(16):
    worst_k, worst_ad = -1, 0.0
    for k in range(len(out) - 1):
      mid = 0.5 * (out[k] + out[k + 1])
      _, _, ad, wp, n20 = frame_strain_stats(mid, sd)
      score = ad + 0.3 * wp + (2.0 if n20 > 0 else 0.0)
      if (ad > 1.8 or wp > 5.0 or n20 > 0) and score > worst_ad:
        worst_ad = score
        worst_k = k
    if worst_k < 0:
      break
    a, b = out[worst_k], out[worst_k + 1]
    mid = 0.5 * (a + b)
    tha, _, _ = compute_dihedrals(a, sd['hv'], return_jac=False)
    thb, _, _ = compute_dihedrals(b, sd['hv'], prev_th=tha, return_jac=False)
    thm = 0.5 * (tha + thb)
    pm, _ = lm_solve(
        mid,
        mid,
        thm,
        sd,
        np.where(h_base, thm, 0.0),
        w_pol,
        w_bar=750.0,
        w_sign=0.0,
        gamma_v=1.5,
        max_iters=6,
    )
    _, _, adm, wpm, n20m = frame_strain_stats(pm, sd)
    score_m = adm + 0.3 * wpm + (2.0 if n20m > 0 else 0.0)
    if score_m >= worst_ad - 0.05:
      break
    out.insert(worst_k + 1, pm)
    if len(out) > cap:
      # Drop the interior frame whose removal creates the smallest combined
      # step-displacement and local velocity-spike ratio within `cap`.
      best_drop, best_cost = -1, 1e18
      for j in range(1, len(out) - 1):
        if j in (worst_k, worst_k + 1, worst_k + 2):
          continue
        c_mid = 0.5 * (out[j - 1] + out[j + 1])
        _, _, c_ad, c_wp, c_n20 = frame_strain_stats(c_mid, sd)
        if c_ad > 1.0 or c_wp > 2.5 or c_n20 > 0:
          continue
        d_step = float(
            np.linalg.norm(out[j + 1] - out[j - 1], axis=1).max()
        )
        d_prev = (
            float(np.linalg.norm(out[j - 1] - out[j - 2], axis=1).max())
            if j >= 2
            else d_step
        )
        d_next = (
            float(np.linalg.norm(out[j + 2] - out[j + 1], axis=1).max())
            if j + 2 < len(out)
            else d_step
        )
        nb = max(1e-3, 0.5 * (d_prev + d_next))
        ratio = d_step / nb
        if ratio > 2.6:
          continue
        cost = d_step * (1.0 + 0.5 * max(0.0, ratio - 1.0))
        if cost < best_cost:
          best_cost = cost
          best_drop = j
      if best_drop > 0:
        out.pop(best_drop)
      else:
        out.pop(worst_k + 1)
        break
  out[0] = sd['flat3'].copy()
  out[-1] = sd['pos_base'].copy()
  return out


def make_schedule_fn(
    strategy: str, head_shift: float = 0.0, nest_spread: float = 0.0
) -> Callable[[dict[str, Any], float], np.ndarray]:
  """Returns dihedral fraction generator `f(sd, s) -> [0, 1]^nH`."""
  nest_spread = max(0.0, min(0.5, float(nest_spread)))
  if strategy == 'rev_unif':
    return lambda sd, s: np.full(sd['nH'], 1.0 - sm5(s), dtype=np.float64)
  if strategy == 'rev_mf':

    def _rev_mf(sd: dict[str, Any], s: float) -> np.ndarray:
      ym = sd['h_mid'][:, 1]
      out = np.zeros(sd['nH'], dtype=np.float64)
      for h in range(sd['nH']):
        if not sd['h_is_base'][h]:
          continue
        hb = head_shift * (1.0 - min(1.0, float(ym[h]) / 0.35))
        if sd['h_minor'][h]:
          u = (s - hb * 0.4) / 0.58
        elif sd['h_dir'][h] == 3:
          u = (s - 0.08 - hb) / 0.68
        else:
          u = (s - 0.14 - hb) / 0.72
        out[h] = 1.0 - sm5(u)
      return out

    return _rev_mf
  if strategy == 'rev_nest':
    spread = nest_spread if nest_spread > 0.0 else 0.14
    span = max(0.45, 0.96 - spread)

    def _rev_nest(sd: dict[str, Any], s: float) -> np.ndarray:
      logn = np.log1p(sd['h_nest']) / math.log1p(
          max(1.0, float(sd['h_nest'].max()))
      )
      out = np.zeros(sd['nH'], dtype=np.float64)
      for h in range(sd['nH']):
        if not sd['h_is_base'][h]:
          continue
        u = (s - spread * (1.0 - float(logn[h]))) / span
        out[h] = 1.0 - sm5(u)
      return out

    return _rev_nest
  if strategy == 'fwd_unif':
    return lambda sd, g: np.full(sd['nH'], sm5(g), dtype=np.float64)
  if strategy == 'fwd_nest':
    spread = nest_spread if nest_spread > 0.0 else 0.10
    span = max(0.45, 1.0 - spread)

    def _fwd_nest(sd: dict[str, Any], g: float) -> np.ndarray:
      logn = np.log1p(sd['h_nest']) / math.log1p(
          max(1.0, float(sd['h_nest'].max()))
      )
      out = np.zeros(sd['nH'], dtype=np.float64)
      for h in range(sd['nH']):
        if not sd['h_is_base'][h]:
          continue
        u = (g - spread * float(logn[h])) / span
        out[h] = sm5(u)
      return out

    return _fwd_nest
  if strategy == 'fwd_mf':

    def _fwd_mf(sd: dict[str, Any], g: float) -> np.ndarray:
      out = np.zeros(sd['nH'], dtype=np.float64)
      for h in range(sd['nH']):
        if not sd['h_is_base'][h]:
          continue
        if sd['h_minor'][h]:
          u = (g - 0.22) / 0.78
        elif sd['h_dir'][h] == 3:
          u = (g - 0.08) / 0.74
        else:
          u = g / 0.74
        out[h] = sm5(u)
      return out

    return _fwd_mf
  if strategy in ('rev_rad', 'fwd_rad', 'rev_cin', 'fwd_cin'):
    spread = nest_spread if nest_spread > 0.0 else 0.18
    is_rev_s = strategy.startswith('rev')
    is_center_first = strategy.endswith('cin')
    span = max(0.38, (0.96 if is_rev_s else 1.0) - spread)

    def _rad(sd: dict[str, Any], s: float) -> np.ndarray:
      mid = sd['h_mid']
      rad = np.clip(
          np.hypot(mid[:, 0] - 0.5, mid[:, 1] - 0.5) / math.sqrt(0.5),
          0.0,
          1.0,
      )
      # `rev_rad`/`fwd_rad` fold outer perimeter first; `rev_cin`/`fwd_cin`
      # fold central creases (e.g. central level shifters) first.
      priority = (1.0 - rad) if is_center_first else rad
      out = np.zeros(sd['nH'], dtype=np.float64)
      for h in range(sd['nH']):
        if not sd['h_is_base'][h]:
          continue
        if is_rev_s:
          u = (s - spread * float(priority[h])) / span
          out[h] = 1.0 - sm5(u)
        else:
          u = (s - spread * (1.0 - float(priority[h]))) / span
          out[h] = sm5(u)
      return out

    return _rad
  if strategy in ('rev_symx', 'fwd_symx'):
    spread = nest_spread if nest_spread > 0.0 else 0.18
    span = max(0.45, (0.96 if strategy == 'rev_symx' else 1.0) - spread)

    def _symx(sd: dict[str, Any], s: float) -> np.ndarray:
      rx = np.clip(2.0 * np.abs(sd['h_mid'][:, 0] - 0.5), 0.0, 1.0)
      out = np.zeros(sd['nH'], dtype=np.float64)
      is_rev_s = strategy == 'rev_symx'
      for h in range(sd['nH']):
        if not sd['h_is_base'][h]:
          continue
        if is_rev_s:
          # Unfold centerline spine/bridge first, lateral twins last.
          u = (s - spread * float(rx[h])) / span
          out[h] = 1.0 - sm5(u)
        else:
          u = (s - spread * (1.0 - float(rx[h]))) / span
          out[h] = sm5(u)
      return out

    return _symx
  if strategy in ('rev_flap', 'fwd_flap'):
    spread = nest_spread if nest_spread > 0.0 else 0.36
    is_rev_s = strategy == 'rev_flap'
    # Wave 1 (`h_intra_flap`) collapses completely flat before Wave 2 (river /
    # major book folds) closes, preventing open flaps from colliding.
    if is_rev_s:
      w1_span = max(0.28, 0.88 - spread)
      w2_span = max(0.30, min(0.86, 0.96 - spread))
    else:
      w1_span = max(0.28, min(0.90, 0.92 - spread))
      w2_span = max(0.28, 0.88 - spread)

    def _flap(sd: dict[str, Any], s: float) -> np.ndarray:
      logn = np.log1p(sd['h_nest']) / math.log1p(
          max(1.0, float(sd['h_nest'].max()))
      )
      intra = sd['h_intra_flap']
      out = np.zeros(sd['nH'], dtype=np.float64)
      for h in range(sd['nH']):
        if not sd['h_is_base'][h]:
          continue
        if is_rev_s:
          # Reverse: unfold major rivers/book folds FIRST (`s` near 0),
          # intra-flap pleats LAST (`s` near 1) -> forward folds flaps FIRST.
          if intra[h]:
            u = (s - spread - 0.12 * (1.0 - float(logn[h]))) / w1_span
          else:
            u = (s - 0.14 * (1.0 - float(logn[h]))) / w2_span
          out[h] = 1.0 - sm5(u)
        else:
          if intra[h]:
            u = (s - 0.10 * float(logn[h])) / w1_span
          else:
            u = (s - spread - 0.12 * float(logn[h])) / w2_span
          out[h] = sm5(u)
      return out

    return _flap
  if strategy in ('rev_ls', 'fwd_ls'):
    spread = nest_spread if nest_spread > 0.0 else 0.24
    is_rev_s = strategy == 'rev_ls'

    def _ls(sd: dict[str, Any], s: float) -> np.ndarray:
      logn = np.log1p(sd['h_nest']) / math.log1p(
          max(1.0, float(sd['h_nest'].max()))
      )
      mid = sd['h_mid']
      rad = np.clip(
          np.hypot(mid[:, 0] - 0.5, mid[:, 1] - 0.5) / math.sqrt(0.5),
          0.0,
          1.0,
      )
      is_pocket = sd['h_ls_pocket'] | (
          (sd['h_dir'] >= 3) & (sd['h_nest'] <= 5.0)
      )
      is_central_ls = is_pocket & (rad < 0.62)
      out = np.zeros(sd['nH'], dtype=np.float64)
      for h in range(sd['nH']):
        if not sd['h_is_base'][h]:
          continue
        if is_rev_s:
          # Reverse: unfold outer/major folds first, central level-shifter
          # pockets last -> forward folds central level shifters cleanly first.
          c_delay = min(0.55, spread * 1.4)
          if is_central_ls[h]:
            u = (s - c_delay) / max(0.30, 1.0 - c_delay)
          elif is_pocket[h]:
            u = (s - spread) / max(0.35, 1.0 - spread)
          else:
            u = (s - 0.12 * (1.0 - float(logn[h]))) / min(
                0.88, max(0.45, 0.90 - spread)
            )
          out[h] = 1.0 - sm5(u)
        else:
          if is_central_ls[h]:
            u = s / 0.34
          elif is_pocket[h]:
            u = (s - 0.06) / 0.46
          else:
            u = (s - spread - 0.18 * float(logn[h])) / max(
                0.28, 0.82 - spread
            )
          out[h] = sm5(u)
      return out

    return _ls
  raise ValueError(f'Unknown strategy: {strategy!r}')


def solve_act1_lm(
    sd: dict[str, Any],
    *,
    strategy: str = 'rev_unif',
    grounding: str = 'pca',
    n_steps: int = 64,
    target_k: int = 102,
    max_k: int = 131,
    seed_puff: float = 0.002,
    head_shift: float = 0.0,
    nest_spread: float = 0.0,
    prune_ratio: float = 0.0,
    retime_power: float = 0.0,
    verbose: bool = True,
) -> tuple[list[np.ndarray], dict[str, Any]]:
  """Runs one Global Sparse LM collapse trajectory and lifts it to all vertices."""
  t0 = time.time()
  h_base, h_sgn = sd['h_is_base'], sd['h_sgn']
  mean_len = float(sd['h_len'].mean()) if len(sd['h_len']) else 1.0
  lscale = np.maximum(0.25, sd['h_len'] / max(mean_len, 1e-6))
  is_bidir = strategy.startswith('bidir_')
  sched_name = f"rev_{strategy[len('bidir_'):]}" if is_bidir else strategy
  sched_fn = make_schedule_fn(
      sched_name, head_shift=head_shift, nest_spread=nest_spread
  )
  is_rev = sched_name.startswith('rev')

  if is_bidir:
    # Bidirectional manifold continuation:
    # 1) Unfold backward from `pos_base` only to an open, ply-ordered midpoint
    #    (`mean_deg <= 58 deg`), completely avoiding `unfold_tail_exact` stalls.
    # 2) Fold forward directly from `flat3` into that exact midpoint with smooth
    #    rotation-invariant Kabsch branch guidance from step 1, giving a crisp,
    #    symmetrical first half joined seamlessly to the low-intersection second
    #    half.
    cfg = DEFAULT_SOLVER_CONFIG
    p = sd['pos_base'].copy()
    p_seed = p.copy()
    p_seed[:, 2] += seed_puff * sd['v_rank']
    prev_th = np.where(h_base, h_sgn * math.pi, 0.0)
    back = [sd['pos_base'].copy()]
    gamma_cur = 0.32
    k_stop = min(n_steps, max(12, int(round(0.68 * n_steps))))
    for k in range(1, k_stop + 1):
      s = k / n_steps
      frac = sched_fn(sd, s)
      th_tgt = np.where(h_base, h_sgn * frac * math.pi, 0.0)
      w_h = lscale * np.where(h_base, 0.65, 0.24)
      p_nxt, th_nxt = lm_solve(
          p_seed if k == 1 else p,
          p,
          prev_th,
          sd,
          th_tgt,
          w_h,
          w_bar=360.0,
          w_sign=16.0,
          sign_margin=0.002,
          gamma_v=gamma_cur,
          pin_ref=sd['pos_base'],
          w_pin=1e-3,
          max_iters=10 if k <= 3 else 7,
      )
      step_mx = float(np.linalg.norm(p_nxt - p, axis=1).max())
      if step_mx > 0.085 and k > 2:
        ps, ths = p.copy(), prev_th.copy()
        for _ in range(3):
          ps, ths = lm_solve(
              ps,
              ps,
              ths,
              sd,
              th_tgt,
              w_h,
              w_bar=360.0,
              w_sign=16.0,
              gamma_v=max(gamma_cur * 5.0, 4.0),
              pin_ref=sd['pos_base'],
              w_pin=1e-3,
              max_iters=6,
          )
          back.append(ps.copy())
        p_nxt, th_nxt = ps, ths
        gamma_cur = min(2.5, gamma_cur * 1.3)
      else:
        back.append(p_nxt.copy())
        gamma_cur = max(0.32, gamma_cur * 0.92)
      p, prev_th = p_nxt, th_nxt
      if np.any(h_base) and k >= int(round(0.34 * n_steps)):
        mean_deg = (
            float(np.abs(wrap_pi(prev_th[h_base])).mean()) * 180.0 / math.pi
        )
        if mean_deg <= 58.0:
          break

    p_mid = back[-1].copy()
    r_m, cs_m, cr_m = kabsch(p_mid, sd['flat3'])
    p_mid_al = (p_mid - cs_m) @ r_m.T + cr_m
    th_mid, _, _ = compute_dihedrals(
        p_mid_al, sd['hv'], prev_th=prev_th, return_jac=False
    )
    # Keep target dihedrals strictly on the valid M/V side for forward folding.
    th_mid = np.where(
        h_base,
        h_sgn * np.clip(h_sgn * th_mid, 0.0, math.pi),
        0.0,
    )

    n_fwd = max(12, int(round(0.75 * n_steps)))
    pf = sd['flat3'].copy()
    pf_seed = pf.copy()
    pf_seed[:, 2] += 1.2e-3 * sd['v_rank']
    pf_seed += 0.008 * (p_mid_al - sd['flat3'])
    th_f = np.zeros(sd['nH'], dtype=np.float64)
    fwd_half = [sd['flat3'].copy()]
    for k in range(1, n_fwd + 1):
      g = k / n_fwd
      sc = sm5(g)
      th_tgt = np.where(h_base, sc * th_mid, 0.0)
      w_h = lscale * np.where(h_base, 0.75 * (0.9 + 3.0 * g), 0.30)
      # Smooth rotation-invariant Kabsch branch guidance from g > 0 prevents
      # mid-fold arch switches while keeping the opening steps crisp & natural.
      rg, csg, crg = kabsch(p_mid_al, pf)
      g_ref = (p_mid_al - csg) @ rg.T + crg
      wg = 0.5 * g + 16.0 * (g**3)
      p_nxt, th_nxt = lm_solve(
          pf_seed if k == 1 else pf,
          pf,
          th_f,
          sd,
          th_tgt,
          w_h,
          w_bar=cfg.w_bar_cont,
          w_sign=cfg.w_sign_fwd,
          sign_margin=0.002 if g > 0.06 else 0.0,
          gamma_v=0.20 if g < 0.75 else 0.10,
          pin_ref=sd['flat3'] if g < 0.15 else pf,
          w_pin=cfg.w_pin_cont,
          guide_ref=g_ref,
          w_guide=wg,
          max_iters=10,
      )
      fwd_half.append(p_nxt.copy())
      pf, th_f = p_nxt, th_nxt

    # Smoothly close any remaining branch gap into `p_mid_al` along the
    # isometric manifold so the join at `P_mid` has near-zero discontinuity.
    mid_mean_deg = (
        float(np.abs(wrap_pi(prev_th[h_base])).mean()) * 180.0 / math.pi
        if np.any(h_base)
        else 0.0
    )
    pre_join_deg = (
        float(np.abs(th_f[h_base] - th_mid[h_base]).mean()) * 180.0 / math.pi
        if np.any(h_base)
        else 0.0
    )
    rg, csg, crg = kabsch(pf, p_mid_al)
    pf_al = (pf - csg) @ rg.T + crg
    join_diffs = np.linalg.norm(pf_al - p_mid_al, axis=1)
    join_max = float(join_diffs.max())
    join_rms = float(np.sqrt(np.mean(join_diffs * join_diffs)))
    if (
        (join_max > 0.010 or join_rms > 0.004)
        and join_max < 0.25
        and pre_join_deg < 40.0
    ):
      th_start = th_f.copy()
      n_br = max(4, min(12, int(math.ceil(join_max / 0.020))))
      for bi in range(1, n_br + 1):
        u = bi / (n_br + 1)
        frac = sm5(u)
        p_bl = (1.0 - frac) * pf_al + frac * p_mid_al
        th_tgt_bi = (1.0 - frac) * th_start + frac * th_mid
        th_bl, _, _ = compute_dihedrals(
            p_bl, sd['hv'], prev_th=th_f, return_jac=False
        )
        pf, th_f = lm_solve(
            p_bl,
            p_bl,
            th_bl,
            sd,
            th_tgt_bi,
            lscale * np.where(h_base, 2.0 + 0.8 * frac, 0.35),
            w_bar=720.0,
            w_sign=cfg.w_sign_fwd,
            gamma_v=0.4,
            pin_ref=p_bl,
            w_pin=cfg.w_pin_cont,
            guide_ref=p_bl,
            w_guide=16.0 + 32.0 * frac,
            max_iters=9,
        )
        fwd_half.append(pf.copy())
    rg, csg, crg = kabsch(pf, p_mid_al)
    pf_al = (pf - csg) @ rg.T + crg
    final_join_rms = float(
        np.sqrt(np.mean(np.sum((pf_al - p_mid_al) ** 2, axis=1)))
    )
    post_join_deg = (
        float(np.abs(th_f[h_base] - th_mid[h_base]).mean()) * 180.0 / math.pi
        if np.any(h_base)
        else 0.0
    )
    join_deg = max(pre_join_deg, post_join_deg)
    raw_fwd = fwd_half + list(reversed(back[:-1]))
    meta_end = {
        'mid_mean_deg': round(mid_mean_deg, 2),
        'pre_join_deg': round(pre_join_deg, 3),
        'join_deg': round(post_join_deg, 3),
        'end_err_deg': round(join_deg, 3),
        'join_rms': round(final_join_rms, 5),
    }
  elif is_rev:
    p = sd['pos_base'].copy()
    p_seed = p.copy()
    p_seed[:, 2] += seed_puff * sd['v_rank']
    prev_th = np.where(h_base, h_sgn * math.pi, 0.0)
    back = [sd['pos_base'].copy()]
    gamma_cur = 0.32
    for k in range(1, n_steps + 1):
      s = k / n_steps
      frac = sched_fn(sd, s)
      th_tgt = np.where(h_base, h_sgn * frac * math.pi, 0.0)
      w_h = lscale * np.where(h_base, 0.65 * (1.0 if s < 0.85 else 2.0), 0.24)
      p_nxt, th_nxt = lm_solve(
          p_seed if k == 1 else p,
          p,
          prev_th,
          sd,
          th_tgt,
          w_h,
          w_bar=360.0,
          w_sign=(16.0 if s < 0.88 else 1.5),
          sign_margin=0.002 if s < 0.82 else 0.0,
          gamma_v=gamma_cur,
          pin_ref=sd['pos_base'],
          w_pin=1e-3,
          max_iters=10 if k <= 3 else 7,
      )
      step_mx = float(np.linalg.norm(p_nxt - p, axis=1).max())
      if step_mx > 0.085 and k > 2:
        ps, ths = p.copy(), prev_th.copy()
        for _ in range(3):
          ps, ths = lm_solve(
              ps,
              ps,
              ths,
              sd,
              th_tgt,
              w_h,
              w_bar=360.0,
              w_sign=16.0,
              gamma_v=max(gamma_cur * 5.0, 4.0),
              pin_ref=sd['pos_base'],
              w_pin=1e-3,
              max_iters=6,
          )
          back.append(ps.copy())
        p_nxt, th_nxt = ps, ths
        gamma_cur = min(2.5, gamma_cur * 1.3)
      else:
        back.append(p_nxt.copy())
        gamma_cur = max(0.32, gamma_cur * 0.92)
      p, prev_th = p_nxt, th_nxt
    _, rem_deg, fgap = unfold_tail_exact(
        p, prev_th, back, sd, lscale, max_extra=55
    )
    raw_fwd = list(reversed(back))
    meta_end = {
        'rem_deg': round(rem_deg, 3),
        'end_err_deg': round(rem_deg, 3),
        'flat_gap': round(fgap, 5),
    }
  else:
    cfg = DEFAULT_SOLVER_CONFIG
    fwd_steps = max(n_steps, 78)
    p = sd['flat3'].copy()
    p_seed = p.copy()
    p_seed[:, 2] = 1.2e-3 * sd['v_rank']
    prev_th = np.zeros(sd['nH'], dtype=np.float64)
    raw_fwd = [sd['flat3'].copy()]
    for k in range(1, fwd_steps + 1):
      g = k / fwd_steps
      frac = sched_fn(sd, g)
      th_tgt = np.where(h_base, h_sgn * frac * math.pi, 0.0)
      w_h = lscale * np.where(h_base, 0.65 * (0.9 + 2.2 * g), 0.30)
      p_nxt, th_nxt = lm_solve(
          p_seed if k == 1 else p,
          p,
          prev_th,
          sd,
          th_tgt,
          w_h,
          w_bar=cfg.w_bar_cont,
          w_sign=cfg.w_sign_fwd,
          sign_margin=0.002 if g > 0.06 else 0.0,
          gamma_v=0.22 if g < 0.78 else 0.08,
          pin_ref=sd['flat3'] if g < 0.15 else p,
          w_pin=cfg.w_pin_cont,
          max_iters=9,
      )
      raw_fwd.append(p_nxt.copy())
      p, prev_th = p_nxt, th_nxt
    p, prev_th, pre_err_deg = fold_tail_exact(
        p, prev_th, raw_fwd, sd, lscale, max_extra=24
    )
    post_err_deg = signed_base_angle_error_deg(prev_th, h_base, h_sgn)
    end_err_deg = max(pre_err_deg, post_err_deg)
    mean_end = max(0.0, 180.0 - post_err_deg)
    rb, csb, crb = kabsch(p, sd['pos_base'])
    gap = float(
        np.sqrt(
            np.mean(
                np.sum(((p - csb) @ rb.T + crb - sd['pos_base']) ** 2, axis=1)
            )
        )
    )
    meta_end = {
        'end_deg': round(mean_end, 2),
        'pre_err_deg': round(pre_err_deg, 3),
        'end_err_deg': round(end_err_deg, 3),
        'base_gap': round(gap, 5),
    }

  pol = polish_resample_bisect(
      raw_fwd,
      sd,
      target_k=target_k,
      max_k=max_k,
      power=0.65,
      grounding=grounding,
  )
  pruned_detours = 0
  if prune_ratio > 0.0:
    pol, pruned_detours = prune_backtracks(
        pol, ratio_thresh=prune_ratio, sd=sd
    )
    pol = polish_base_frames_isometric(
        pol,
        sd,
        max_k=max(max_k, len(pol) + 16) if retime_power > 0.0 else max_k,
        allow_bisect=True,
    )
  if retime_power > 0.0:
    # Bisect strained intervals freely before arc-length re-timing so we keep
    # uniform speed spacing after down-sampling to `max_k` (no frame drops).
    if prune_ratio <= 0.0:
      pol = polish_base_frames_isometric(
          pol, sd, max_k=max(max_k, len(pol) + 16), allow_bisect=True
      )
    pol = smooth_retime(
        pol, k_out=max_k, power=retime_power, mix_max=0.68, smooth_passes=1
    )
    pol = polish_base_frames_isometric(
        pol, sd, max_k=max_k, allow_bisect=False
    )
    # Softly ease the terminal interval into `pos_base` if it exceeds the
    # preceding step, preventing a spike against the pause at `baseCompleteT`.
    if len(pol) >= 4:
      d_last = float(np.linalg.norm(pol[-1] - pol[-2], axis=1).max())
      d_prev = float(np.linalg.norm(pol[-2] - pol[-3], axis=1).max())
      if d_last > max(1e-3, 1.35 * d_prev):
        a, b = pol[-2], pol[-1]
        mid = 0.5 * (a + b)
        tha, _, _ = compute_dihedrals(a, sd['hv'], return_jac=False)
        thb, _, _ = compute_dihedrals(
            b, sd['hv'], prev_th=tha, return_jac=False
        )
        thm = 0.5 * (tha + thb)
        pm, _ = lm_solve(
            mid,
            mid,
            thm,
            sd,
            np.where(h_base, thm, 0.0),
            np.where(h_base, 0.25, 0.35),
            w_bar=750.0,
            w_sign=0.0,
            gamma_v=4.0,
            max_iters=6,
        )
        pol = pol[:-1] + [pm, pol[-1]]
        pol = smooth_retime(
            pol, k_out=max_k, power=retime_power, mix_max=0.68, smooth_passes=1
        )
        pol = polish_base_frames_isometric(
            pol, sd, max_k=max_k, allow_bisect=False
        )
  st = [frame_strain_stats(x, sd) for x in pol]
  elapsed = time.time() - t0
  info = {
      'strategy': strategy,
      'grounding': grounding,
      'elapsed_s': round(elapsed, 2),
      'K': len(pol),
      'max_area_dev_pct': round(max(x[2] for x in st), 3),
      'max_warp_pct': round(max(x[3] for x in st), 3),
      'max_edge_p95_pct': round(max(x[1] for x in st), 3),
      'pruned_detours': pruned_detours,
      **meta_end,
  }
  if verbose:
    print(
        f"  [{sd['slug']}] {strategy}:{grounding} {elapsed:5.1f}s"
        f" K={len(pol):3d} aDev={info['max_area_dev_pct']:.2f}%"
        f" wp={info['max_warp_pct']:.2f}% {meta_end}",
        flush=True,
    )
  return lift_frames(pol, sd), info


def signed_base_angle_error_deg(
    prev_th: np.ndarray,
    h_base: np.ndarray,
    h_sgn: np.ndarray,
) -> float:
  """Returns mean signed dihedral error (deg) against `h_sgn * pi`.

  Unlike `abs(prev_th)`, wrong-sign folds (`-180 deg` when target is `+180 deg`)
  register their true `360 deg` magnitude instead of appearing converged.

  Args:
    prev_th: Current unwrapped dihedral angles in radians, shape `(nH,)`.
    h_base: Boolean mask selecting base-crease hinges.
    h_sgn: Target crease sign array (`+1` valley, `-1` mountain, `0` flat).

  Returns:
    Mean absolute signed angle error in degrees (`0.0` when `h_base` is empty).
  """
  if not np.any(h_base):
    return 0.0
  diff = prev_th[h_base] - h_sgn[h_base] * math.pi
  return float(np.mean(np.abs(diff)) * 180.0 / math.pi)


def post_strain_stats(
    frames: Sequence[np.ndarray],
    sd: dict[str, Any],
) -> tuple[float, float, float]:
  """Measures peak `(area_dev_pct, warp_pct, edge_p95_pct)` after lifting."""
  idx = sd['used_old']
  max_area = 0.0
  max_warp = 0.0
  max_p95 = 0.0
  for fr in frames:
    _, p95, area_dev, warp, _ = frame_strain_stats(fr[idx], sd)
    if area_dev > max_area:
      max_area = area_dev
    if warp > max_warp:
      max_warp = warp
    if p95 > max_p95:
      max_p95 = p95
  return round(max_area, 3), round(max_warp, 3), round(max_p95, 3)


def rank_candidate_score(
    max_area_dev_pct: float,
    max_warp_pct: float,
    end_err_deg: float,
) -> float:
  """Combines area drift, warp, and fold-end error in dimensionless `%` units.

  Converts `end_err_deg` from degrees to `%` of a `180 deg` flat fold so all
  three additive terms share consistent percentage units (lower is better).

  Args:
    max_area_dev_pct: Peak surface-area deviation percentage across Act I.
    max_warp_pct: Peak warped-area fraction (`>15%` triangle distortion).
    end_err_deg: Mean residual dihedral error in degrees (`rev` or `fwd`).

  Returns:
    Dimensionless composite ranking penalty (lower is better).
  """
  end_err_pct = 100.0 * max(0.0, float(end_err_deg)) / 180.0
  return float(max_area_dev_pct) + float(max_warp_pct) + end_err_pct


def build_act1_phases(
    frames: Sequence[np.ndarray],
    edges: Sequence[tuple[int, int]],
    faces: Sequence[Sequence[int]],
    base_fold_angles: Sequence[float],
    base_complete_t: float,
    labels: Sequence[str] = DEFAULT_ACT1_LABELS,
) -> list[dict[str, Any]]:
  """Buckets Act-I base creases into 4 timeline phases by fold mid-progress.

  Mirrors the 4-stage `Act I.1 .. Act I.4` phase rewrite shipped in the
  showcase `schedule.json` files without modifying any Stage-2 phases.

  Args:
    frames: Full-mesh Act-I trajectory keyframes (`0..K-1`, shape `(nV, 3)`).
    edges: Edge index pairs `(u, v)`.
    faces: Face vertex index rings.
    base_fold_angles: Per-edge base fold target angles in degrees.
    base_complete_t: Schedule timestamp where Act I finishes (typically `0.37`).
    labels: Ordered display titles for the Act-I collapse phases.

  Returns:
    List of `stageGroup == 'collapse'` phase dicts sorted chronologically.
  """
  n_e = len(edges)
  n_f = len(faces)
  edge_key = {(min(a, b), max(a, b)): ei for ei, (a, b) in enumerate(edges)}
  e_adj: list[list[int]] = [[] for _ in range(n_e)]
  for fi, fc in enumerate(faces):
    m = len(fc)
    for i in range(m):
      a, b = fc[i], fc[(i + 1) % m]
      ei = edge_key.get((min(a, b), max(a, b)))
      if ei is not None:
        e_adj[ei].append(fi)

  def _face_normal(pos: np.ndarray, fi: int) -> np.ndarray:
    fc = faces[fi]
    p0 = pos[fc[0]]
    acc = np.zeros(3, dtype=np.float64)
    for i in range(1, len(fc) - 1):
      acc += np.cross(pos[fc[i]] - p0, pos[fc[i + 1]] - p0)
    ln = float(np.linalg.norm(acc)) or 1.0
    return acc / ln

  base_edges = [
      e
      for e in range(n_e)
      if abs(float(base_fold_angles[e])) >= 1.0 and len(e_adj[e]) == 2
  ]
  mid_u = np.full(n_e, 0.5, dtype=np.float64)
  seen = np.zeros(n_e, dtype=bool)
  k_len = len(frames)
  if k_len >= 2 and base_edges:
    for ki, pos in enumerate(frames):
      norms = [_face_normal(pos, fi) for fi in range(n_f)]
      for e in base_edges:
        if seen[e]:
          continue
        f0, f1 = e_adj[e]
        dot = float(np.clip(np.dot(norms[f0], norms[f1]), -1.0, 1.0))
        if math.acos(dot) / math.pi >= 0.45:
          seen[e] = True
          mid_u[e] = ki / (k_len - 1)

  n_bins = max(1, len(labels))
  buckets: list[list[int]] = [[] for _ in range(n_bins)]
  for e in range(n_e):
    if abs(float(base_fold_angles[e])) < 1.0:
      continue
    b_idx = min(n_bins - 1, max(0, int(mid_u[e] * n_bins)))
    buckets[b_idx].append(e)

  phases: list[dict[str, Any]] = []
  for b_idx, lbl in enumerate(labels):
    t0 = round(base_complete_t * (b_idx / n_bins), 4)
    t1 = round(base_complete_t * ((b_idx + 1) / n_bins), 4)
    phases.append({
        'id': f'lm_act1_{b_idx}',
        'act': 'I',
        'stageGroup': 'collapse',
        'label': f'Act I.{b_idx + 1} · {lbl}',
        'tStart': t0,
        'tEnd': max(t0 + 0.005, t1),
        'easeOut': 0.55 if b_idx == n_bins - 1 else 0.25,
        'power': 1,
        'edgeIndices': buckets[b_idx],
        'deltas': [
            round(float(base_fold_angles[e]), 3) for e in buckets[b_idx]
        ],
    })
  return phases


def quantize_act1_delta_q(
    keyframes: Sequence[np.ndarray],
    includes_base_frame: bool = False,
) -> tuple[list[float], str]:
  """Encodes interior Act-I keyframes into letter-free radix-41 `act1DeltaQ`.

  Matches `quantizeAct1KeyframesDeltaQ` / `decodeAct1CoordsQ` in
  `docs/js/fold.js` and emits zero `[A-Za-z]` letters.

  Args:
    keyframes: Sequence of `(nV, 3)` trajectory frames (endpoints included).
    includes_base_frame: Whether frame `K - 1` is encoded inside `act1DeltaQ`.

  Returns:
    Tuple `(bounds, delta_q)` containing `[x0, y0, z0, x1, y1, z1]` bounds and
    the quantized radix-41 string payload.
  """
  pts = [np.asarray(fr, dtype=np.float64).reshape(-1, 3) for fr in keyframes]
  interior = pts[1:] if includes_base_frame else pts[1:-1]
  stacked = np.stack(interior, axis=0)  # (M, nV, 3)
  mn = np.min(stacked, axis=(0, 1))
  mx = np.max(stacked, axis=(0, 1))
  b_min = [round(float(mn[d]), 7) for d in range(3)]
  b_max = [round(max(float(mx[d]), b_min[d] + 1e-5), 7) for d in range(3)]
  bounds = b_min + b_max
  scale = np.array(
      [QUANT_MAX / (b_max[d] - b_min[d]) for d in range(3)], dtype=np.float64
  )
  origin = np.array(b_min, dtype=np.float64)
  q = np.rint((stacked - origin) * scale).astype(np.int32)
  q = np.clip(q, 0, QUANT_MAX).reshape(-1)
  c1 = q // 41
  c0 = q % 41
  alpha = DELTA_Q_ALPHABET
  encoded = ''.join(alpha[int(a)] + alpha[int(b)] for a, b in zip(c1, c0))
  return bounds, encoded


def decode_act1_delta_q(
    encoded: str,
    bounds: Sequence[float],
    n_verts: int,
) -> list[np.ndarray]:
  """Decodes a radix-41 `act1DeltaQ` payload back into `(nV, 3)` float32 arrays."""
  lut = {ch: i for i, ch in enumerate(DELTA_Q_ALPHABET)}
  n_coords = len(encoded) // 2
  n_floats = 3 * n_verts
  if len(encoded) % 2 != 0 or n_coords % n_floats != 0:
    raise ValueError('Malformed act1DeltaQ length')
  vals = np.empty(n_coords, dtype=np.float64)
  for i in range(n_coords):
    hi = lut[encoded[2 * i]]
    lo = lut[encoded[2 * i + 1]]
    vals[i] = hi * 41 + lo
  m_frames = n_coords // n_floats
  arr = vals.reshape(m_frames, n_verts, 3)
  x0, y0, z0, x1, y1, z1 = map(float, bounds)
  origin = np.array([x0, y0, z0], dtype=np.float64)
  span = np.array([x1 - x0, y1 - y0, z1 - z0], dtype=np.float64) / QUANT_MAX
  return [(origin + arr[k] * span).astype(np.float32) for k in range(m_frames)]


def load_fold_input(
    fold_path: pathlib.Path,
    schedule_path: pathlib.Path | None = None,
    *,
    extract_orders: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[int] | None]:
  """Builds the solver input dict directly from `shaped_3d.fold` and `schedule.json`."""
  fold_data = json.loads(fold_path.read_text(encoding='utf-8'))
  sched_raw = (
      json.loads(schedule_path.read_text(encoding='utf-8'))
      if schedule_path and schedule_path.exists()
      else None
  )
  vc2 = fold_data['file_frames'][0]['vertices_coords']
  flat_xy = np.asarray(vc2, dtype=np.float64)[:, :2]
  edges = [tuple(map(int, e)) for e in fold_data['edges_vertices']]
  faces = [list(map(int, fc)) for fc in fold_data['faces_vertices']]
  bfa = [float(x) for x in fold_data['edges_bp:baseFoldAngle']]
  root_face = (
      int(sched_raw['rootFace']) if sched_raw and 'rootFace' in sched_raw else 0
  )
  pos_base = fold_base_by_bfs(flat_xy, edges, faces, bfa, root_face)

  layer_ranks = None
  if (
      sched_raw
      and isinstance(sched_raw.get('faceLayerRanks'), list)
      and len(sched_raw['faceLayerRanks']) == len(faces)
  ):
    layer_ranks = [int(x) for x in sched_raw['faceLayerRanks']]
  elif extract_orders:
    layer_ranks = extract_face_layer_ranks(fold_data, pos_base)

  inp = {
      'slug': fold_path.parent.name,
      'gridSize': int(fold_data.get('file_bp:gridSize', 40)),
      'rootFace': root_face,
      'baseCompleteT': (
          float(sched_raw.get('baseCompleteT', 0.37)) if sched_raw else 0.37
      ),
      'includesBaseFrame': (
          bool(sched_raw.get('includesBaseFrame', False))
          if sched_raw
          else False
      ),
      'nV': len(flat_xy),
      'flat': flat_xy.reshape(-1).tolist(),
      'edges': edges,
      'faces': faces,
      'baseFoldAngles': bfa,
      'faceLayerRanks': layer_ranks,
      'facesRegion': fold_data.get('faces_bp:region'),
      'regions': fold_data.get('file_bp:regions'),
      'posBase': pos_base.reshape(-1).tolist(),
  }
  return inp, sched_raw, layer_ranks


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """Parses command-line flags for the standalone Act-I LM optimizer."""
  parser = argparse.ArgumentParser(
      description='Global Sparse LM Act-I collapse trajectory optimizer.'
  )
  parser.add_argument(
      '--fold', type=pathlib.Path, required=True, help='Path to shaped_3d.fold.'
  )
  parser.add_argument(
      '--schedule',
      type=pathlib.Path,
      default=None,
      help='Existing schedule.json (preserves Stage 2 phases and metadata).',
  )
  parser.add_argument(
      '--input-json',
      type=pathlib.Path,
      default=None,
      help=(
          'Optional pre-dumped input JSON (overrides posBase with exact'
          ' JS-relaxed base).'
      ),
  )
  parser.add_argument(
      '--out',
      type=pathlib.Path,
      default=None,
      help='Output schedule.json path.',
  )
  parser.add_argument(
      '--dump-candidates',
      type=pathlib.Path,
      default=None,
      help=(
          'Optional JSON path storing raw float32 keyframes for each solved'
          ' strategy.'
      ),
  )
  parser.add_argument(
      '--strategy',
      default='rev_unif',
      help=(
          'Comma-separated list from {rev_unif,rev_mf,rev_nest,rev_rad,'
          'rev_cin,rev_symx,rev_flap,rev_ls,fwd_unif,fwd_nest,fwd_mf,'
          'fwd_rad,fwd_cin,fwd_symx,fwd_flap,fwd_ls,bidir_*} '
          '(any bidir_<base> stitches clean forward flat->mid to rev_<base>).'
      ),
  )
  parser.add_argument(
      '--grounding',
      default='pca',
      choices=('pca', 'left_half', 'kabsch'),
      help='SO(3) tabletop grounding mode (zero strain).',
  )
  parser.add_argument(
      '--n-steps', type=int, default=64, help='Base LM continuation steps.'
  )
  parser.add_argument(
      '--target-k',
      type=int,
      default=102,
      help='Resampled keyframe count before bisection.',
  )
  parser.add_argument(
      '--max-k',
      type=int,
      default=131,
      help='Maximum keyframe count including endpoints.',
  )
  parser.add_argument(
      '--head-shift',
      type=float,
      default=0.0,
      help='Lower-strip reverse shift for rev_mf.',
  )
  parser.add_argument(
      '--nest-spread',
      type=float,
      default=0.0,
      help=(
          'Optional ply-nesting delay spread in [0, 0.5] for rev_nest/fwd_nest'
          ' (0 uses strategy default).'
      ),
  )
  parser.add_argument(
      '--prune-ratio',
      type=float,
      default=0.45,
      help='DP backtrack-pruning ratio threshold.',
  )
  parser.add_argument(
      '--retime-power',
      type=float,
      default=0.0,
      help='If >0, apply smooth arc-length re-timing.',
  )
  parser.add_argument(
      '--no-layer-ranks',
      action='store_true',
      help='Skip bp_pipeline_flat_folder layer-rank lookup.',
  )
  parser.add_argument(
      '--preset',
      default=None,
      choices=sorted(SHOWCASE_PRESETS.keys()),
      help='Apply the recorded reproducibility preset for a showcase model.',
  )
  parser.add_argument(
      '--no-rewrite-phases',
      action='store_true',
      help='Keep existing Act-I collapse phases in schedule.json untouched.',
  )
  parser.add_argument(
      '--max-end-err-deg',
      type=float,
      default=15.0,
      help=(
          'Fail nonzero (exit 2) without writing --out when mean residual'
          ' dihedral error exceeds this threshold in degrees (<=0 disables).'
      ),
  )
  parser.add_argument(
      '--workers',
      type=int,
      default=1,
      help='Parallel worker processes across comma-separated strategies.',
  )
  return parser.parse_args(argv)


def _run_strategy_worker(
    task: tuple[
        dict[str, Any], str, str, int, int, int, float, float, float, float
    ],
) -> tuple[str, list[np.ndarray], dict[str, Any]]:
  """Runs one strategy end-to-end (helper for optional parallel evaluation)."""
  (
      sd,
      strat,
      grounding,
      n_steps,
      target_k,
      max_k,
      head_shift,
      nest_spread,
      prune_ratio,
      retime_power,
  ) = task
  frames, info = solve_act1_lm(
      sd,
      strategy=strat,
      grounding=grounding,
      n_steps=n_steps,
      target_k=target_k,
      max_k=max_k,
      head_shift=head_shift,
      nest_spread=nest_spread,
      prune_ratio=prune_ratio,
      retime_power=retime_power,
  )
  post_area, post_warp, post_p95 = post_strain_stats(frames, sd)
  info['post_max_area_dev_pct'] = post_area
  info['post_max_warp_pct'] = post_warp
  info['post_max_edge_p95_pct'] = post_p95
  return strat, frames, info


def main(argv: Sequence[str] | None = None) -> None:
  args = _parse_args(argv)
  phase_labels: Sequence[str] = DEFAULT_ACT1_LABELS
  if args.preset is not None:
    preset = SHOWCASE_PRESETS[args.preset]
    args.strategy = preset['strategy']
    args.grounding = preset['grounding']
    args.max_k = preset['max_k']
    args.head_shift = preset['head_shift']
    args.nest_spread = max(0.0, min(0.5, float(preset.get('nest_spread', 0.0))))
    args.prune_ratio = preset['prune_ratio']
    args.retime_power = preset['retime_power']
    args.max_end_err_deg = preset['max_end_err_deg']
    phase_labels = preset['labels']

  if args.input_json is not None:
    inp = json.loads(args.input_json.read_text(encoding='utf-8'))
    sched_raw = (
        json.loads(args.schedule.read_text(encoding='utf-8'))
        if args.schedule and args.schedule.exists()
        else None
    )
    ranks = inp.get('faceLayerRanks')
    layer_ranks = (
        ranks
        if (isinstance(ranks, list) and ranks and max(ranks) > min(ranks))
        else None
    )
  else:
    inp, sched_raw, layer_ranks = load_fold_input(
        args.fold, args.schedule, extract_orders=not args.no_layer_ranks
    )
    if args.preset is None and inp.get('slug') in SHOWCASE_PRESETS:
      phase_labels = SHOWCASE_PRESETS[inp['slug']]['labels']

  sd = extract_base_only(inp)
  print(
      f"[{sd['slug']}] base mesh: nV {sd['nV_full']}->{sd['nV']}, "
      f"nB={sd['nB']}, DOF=+{3 * sd['nV'] - 6 - sd['nB']}, "
      f"nH={sd['nH']}, exactFaceLayerRanks={sd['has_exact_fo']}",
      flush=True,
  )

  args.nest_spread = max(0.0, min(0.5, float(args.nest_spread)))
  strategies = [s.strip() for s in args.strategy.split(',') if s.strip()]
  results: dict[str, list[list[float]]] = {}
  best_frames: list[np.ndarray] | None = None
  best_info: dict[str, Any] | None = None
  best_score = float('inf')
  tasks = [
      (
          sd,
          strat,
          args.grounding,
          args.n_steps,
          args.target_k,
          args.max_k,
          args.head_shift,
          args.nest_spread,
          args.prune_ratio,
          args.retime_power,
      )
      for strat in strategies
  ]
  n_workers = max(1, min(int(args.workers), len(tasks)))
  if n_workers > 1:
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
      outputs = list(pool.map(_run_strategy_worker, tasks))
  else:
    outputs = [_run_strategy_worker(t) for t in tasks]

  for strat, frames, info in outputs:
    results[strat] = [np.round(f.reshape(-1), 5).tolist() for f in frames]
    rank = rank_candidate_score(
        float(info['post_max_area_dev_pct']),
        float(info['post_max_warp_pct']),
        float(info.get('end_err_deg', 0.0)),
    )
    if rank < best_score:
      best_score = rank
      best_frames = frames
      best_info = info

  if args.dump_candidates is not None:
    args.dump_candidates.parent.mkdir(parents=True, exist_ok=True)
    args.dump_candidates.write_text(
        json.dumps(results, separators=(',', ':')) + '\n', encoding='utf-8'
    )

  if (
      best_info is not None
      and args.max_end_err_deg > 0.0
      and float(best_info.get('end_err_deg', 0.0)) > args.max_end_err_deg
  ):
    print(
        f"ERROR: best strategy `{best_info['strategy']}` finished with "
        f"end_err_deg={best_info['end_err_deg']:.2f} > "
        f'--max-end-err-deg={args.max_end_err_deg:.2f}; not writing --out.',
        file=sys.stderr,
        flush=True,
    )
    raise SystemExit(2)

  if args.out is not None and best_frames is not None:
    if sched_raw is None:
      raise ValueError(
          '--schedule is required when writing --out schedule.json'
      )
    inc_base = bool(sched_raw.get('includesBaseFrame', False))
    bounds, delta_q = quantize_act1_delta_q(
        best_frames, includes_base_frame=inc_base
    )
    out_sched = dict(sched_raw)
    out_sched['act1Bounds'] = bounds
    out_sched['act1DeltaQ'] = delta_q
    if layer_ranks is not None:
      out_sched['faceLayerRanks'] = layer_ranks
    if not args.no_rewrite_phases and 'phases' in out_sched:
      s2_phases = [
          ph for ph in out_sched['phases'] if ph.get('stageGroup') != 'collapse'
      ]
      act1_phases = build_act1_phases(
          best_frames,
          inp['edges'],
          inp['faces'],
          inp['baseFoldAngles'],
          float(out_sched.get('baseCompleteT', 0.37)),
          labels=phase_labels,
      )
      out_sched['phases'] = act1_phases + s2_phases
    payload = json.dumps(out_sched, separators=(',', ':')) + '\n'
    args.out.write_text(payload, encoding='utf-8')
    print(f'Wrote {args.out} ({len(payload) // 1024} KB)', flush=True)


if __name__ == '__main__':
  main()
