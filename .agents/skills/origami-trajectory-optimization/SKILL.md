---
name: origami-trajectory-optimization
description: >-
  Evaluates and optimizes continuous two-stage 3D origami folding trajectories
  from flat crease patterns to shaped sculptures using an 8-metric physicality
  scorecard, Global Sparse Levenberg-Marquardt (`scipy.sparse.linalg.spsolve`)
  Act-I box-pleat collapse, signed-dihedral XPBD browser fallback, exact
  `faceLayerRanks` anti-flicker layering, and Short-Hop Radial Dijkstra Stage-2
  shaping. Use when adding a showcase model to COrigami Studio, generating or
  auditing `schedule.json`, diagnosing mid-fold paper stretching, flicker,
  curled starts, flares/rebounds, seam tears, layer self-intersections (top
  and underside views), or velocity spikes, or restoring solved-base creases
  on `shaped_3d.fold`. Don't use for static stick-figure authoring (use
  `stick-figure-design`), packing/solving crease patterns (use
  `origami-solving-pipeline`), or static 3D pose sculpting and turnaround
  fidelity scoring (use `origami-shaping` and `origami-critique`).
---

# Two-Stage Origami Trajectory Metrics & Optimization

Static turnaround renders (`bp.evaluate_fidelity`) only measure the final
`t = 1` pose. Continuous folding animations from the flat `1x1` sheet (`t = 0`)
through the collapsed box-pleated base (`t = 0.37`) to the 3D sculpture
(`t = 1.0`) fail physically unless optimized as a constrained trajectory
problem:

- **Spanning-tree base collapse tears 2D box pleats**: Folding closed degree-4
  and degree-8 box-pleat cycles along a rigid face tree cuts every non-tree
  crease, opening `6g–17g` seam gaps and inflating mid-fold surface area by
  `20%–168%`.
- **Act I (`0 -> 0.37`) — canonical offline solver**: Pre-baked showcase
  `schedule.json` files use `scripts/optimize_act1_lm.py`
  (`scipy.sparse.linalg.spsolve`). It reduces each shaping-subdivided mesh to
  its coarse *base-only* crease pattern and solves all edge/quad-diagonal bars,
  flat-quad hinges, target `M/V` dihedrals, and unilateral sign barriers
  simultaneously. Compared with pure XPBD relaxation, coupled LM cuts
  surface-area deviation, warped area, edge strain, and deep
  self-intersections dramatically while gliding along the zero-strain nullspace.
- **Browser fallback & Stage-2 seeder**: `docs/js/optimize_trajectory.mjs`
  remains step 1 for seeding initial `schedule.json` metadata, Stage-2 phases
  (`0.41 -> 1.00`, `Short-Hop Radial Dijkstra` + Simulated Annealing), and
  scoring (`scorecard.js`). `docs/js/xpbd.js` and `xpbd_worker.js` stay as the
  zero-`scipy` browser fallback when a model loads without a matching pre-baked
  `schedule.json`. Re-run `scripts/optimize_act1_lm.py` (`--preset <slug>` for
  the 14 recorded showcase configs) to upgrade Act I (`act1Bounds`,
  `act1DeltaQ`, `faceLayerRanks`, and the 4 `stageGroup == 'collapse'` phases)
  while keeping Stage-2 shaping phases **byte-for-byte identical**.
- **Anti-flicker rendering (`docs/js/stage.js` + `faceLayerRanks`)**: Attach
  per-face bottom-to-top ply ranks (`faceLayerRanks`, distinct from FOLD 1.2's
  `[f, g, s]` `faceOrders` triple list) from `bp_pipeline_flat_folder`
  (`FlatFolderSession`, polarity-checked against `edges_bp:baseFoldAngle` and
  `posBase` face normals) to drive the non-indexed per-face shader depth offset
  (`aLayerRank`), and render a softly single-hued Tant reverse side during
  Act I before cross-fading to the catalog duo-color back during Stage 2.

## 1. Quick Start Workflow (End-to-End Recipe)

Run from the repository root (`docs/js/package.json` configures Node ESM;
`pip install -e ".[trajectory]"` installs `scipy` for the LM solver):

```bash
# 1. First generate initial schedule.json (exact meshHash, rootFace, Stage 2 phases):
node docs/js/optimize_trajectory.mjs --mode=optimize \
  --fold=docs/models/<slug>/shaped_3d.fold \
  --stick-figure=docs/models/<slug>/stick_figure.json \
  --out=docs/models/<slug>/schedule.json

# 2. Upgrade Act I (0 -> baseCompleteT) via Global Sparse LM (keeps Stage 2 intact!):
python3 scripts/optimize_act1_lm.py \
  --fold docs/models/<slug>/shaped_3d.fold \
  --schedule docs/models/<slug>/schedule.json \
  --out docs/models/<slug>/schedule.json \
  --strategy rev_unif \
  --grounding pca \
  --prune-ratio 0.45

# 3. Sweep multiple fold-order strategies when a model has deep crossings or flares:
python3 scripts/optimize_act1_lm.py \
  --fold docs/models/<slug>/shaped_3d.fold \
  --schedule docs/models/<slug>/schedule.json \
  --dump-candidates /tmp/lm_candidates_<slug>.json \
  --strategy rev_unif,rev_mf,rev_nest,fwd_nest \
  --grounding pca

# 4. Score the updated schedule.json across M1..M8 (or benchmark the full catalog):
node docs/js/optimize_trajectory.mjs --mode=score \
  --fold=docs/models/<slug>/shaped_3d.fold \
  --stick-figure=docs/models/<slug>/stick_figure.json \
  --schedule=docs/models/<slug>/schedule.json

node docs/js/optimize_trajectory.mjs --mode=benchmark --models-dir=docs/models
```

Pass `--fast` to `optimize_trajectory.mjs` for rapid smoke checks and `--json`
for machine-readable output.

## 2. Six-Stage Global Sparse LM Pipeline (`scripts/optimize_act1_lm.py`)

1. **Base-only reduction (`extract_base_only`)**: Merges adjacent faces joined
   by flat/shaping creases (`|baseFoldAngle| < 1 deg`) and drops interior
   collinear degree-2 vertices, shrinking 2,400–4,200-vertex shaped meshes down
   to ~150–600 base vertices. Maps results back to all vertices via an exact
   sparse barycentric lift matrix `L_lift` (fading any residual level-shifter
   base discrepancy cubically toward `baseCompleteT`).
2. **Curvature-only LM damping (`lm_solve`)**: Minimizes axial bar strain
   (`w_bar = 360–800`), flat-quad hinges (`0 deg`), crease targets (`M/V`), and
   unilateral `M/V` sign barriers simultaneously with `spsolve(...,
   permc_spec='MMD_AT_PLUS_A')`. Scaling diagonal damping strictly by **hinge
   curvature plus viscous inertia `gamma` (never bar stiffness)** prevents the
   solver from locking along the isometric folding nullspace.
3. **Implicit-Euler viscous saddle flow**: When an unfolding step exceeds
   `0.085`, subdivides it with higher viscous inertia `gamma * ||P - P_prev||^2`
   so bistable box-pleat saddles cross smoothly instead of snapping violently.
4. **Dihedral tail unfolding (`unfold_tail_exact`)**: Avoids curled front edges
   at `t = 0` (`rem` stuck at `100–145 deg`). Wraps near-`+-pi` hinges via
   `wrap_pi`, temporarily relaxes `w_bar` (`520 -> 160 -> 70`) on stalled steps
   and immediately re-projects onto `w_bar = 560`. If a near-flat hinge still
   stalls (`(stall >= 7 and mean_d < 45.0)` or `(stall >= 12 and mean_d <
   65.0)`), applies an escalating Kabsch-aligned nudge toward the flat sheet
   (`alpha = min(0.75, 0.28 + 0.15 * (n_escapes - 1))`) followed immediately by a
   two-stage bar projection solve (`w_bar = 280 -> 640`).
5. **Coupled bar polish, midpoint bisection, and `SO(3)` grounding**: Polishes
   interior frames back onto the isometric bar manifold, bisects chords with
   area/warp drift above tolerance, and runs `C^2`-smooth quaternion `SO(3)`
   table grounding (`det = +1`, zero added strain; endpoints exact).
6. **Monotone DP detour pruning (`prune_backtracks`) & arc-length re-timing**:
   Skips isolated alternating `A -> B -> A` bistable frame bounces between
   converged manifold keyframes whenever a short direct chord `i -> j` is
   strictly shorter than the cumulative detour (`rms < ratio * path_rms` and
   `max < 0.055`), then applies optional smooth arc-length re-timing
   (`--retime-power 0.75`) so dense 200-step velocity ratios stay `< 4.5x`.

### Strategy Selection Cheat Sheet

| Symptom / Failure Mode | What to Try First |
| :--- | :--- |
| General symmetric box-pleated base (default) | `--strategy rev_unif --grounding pca` (unfolds from pressed base to flat sheet, replays in reverse). |
| Ugly/asymmetric `1%–30%` first steps (corner crumple, frozen dome, fold-then-unfold rebound from `unfold_tail_exact`) **while keeping low late intersections** | **`--strategy bidir_<base>`** (e.g., `bidir_unif`, `bidir_mf`, `bidir_nest`, `bidir_symx`, `bidir_flap`, `bidir_ls`): unfolds `rev_<base>` only to an open ply-ordered midpoint (`mean_deg <= 58 deg`, completely bypassing `unfold_tail_exact`), then runs crisp forward LM continuation from `flat3` into that exact midpoint with smooth rotation-invariant Kabsch branch guidance (`guide_ref`, `w_guide`). |
| Small flaps intersecting a giant outer kite / diagonal sleeve | `--strategy rev_mf` or `bidir_mf` (minor book folds -> 45 deg ridges -> inner pleats). Add `--head-shift -0.06` to open dense head/hood strips slightly earlier in reverse. |
| Underside radial rosette / spiky pinwheel tangle | `--strategy rev_nest` or `bidir_nest` (nested-ply order `log(1 + delta)` so paper gathers into an accordion Z-pleat). |
| Central level shifters (`reserved` corner pockets) folding messy or asymmetrically | `--strategy bidir_ls` or `bidir_unif` (folds central level-shifter pockets & parallel pleats cleanly from `1%` onward with low deep intersections). |
| Long tubular / rounded body or tail staying curled too long | `--strategy bidir_symx` (`--nest-spread 0.20`) so the spine book-folds flat and lateral twins collapse crisply instead of rolling into a U-tube. |
| Flaps colliding before main rivers close | `--strategy bidir_flap` or `rev_flap` (collapses intra-flap creases from `faces_bp:region` ahead of river book folds). |
| Early book-fold snap or late flaring rebound ("fighting back") | `--strategy fwd_nest` or `--strategy fwd_rad` with `--grounding kabsch` (smooth Kabsch grounding without `pca` 90° tube-roll flips or `left_half` tilts; tune `--nest-spread 0.06..0.22`). |
| Bilateral twin-figure sheet (`--remove-central-crease`) | `--strategy bidir_nest --grounding pca --nest-spread 0.24` (or `fwd_rad` / `bidir_symx`) so both outer halves lift symmetrically without ribbon-and-reopen rebounds. |
| Curled or lifted edge at `t = 0.02` (reverse stalled at `> 5 deg`) | Switch to `bidir_<base>` (eliminates `unfold_tail_exact`), or verify `rem_deg < 1.0` and check for missing corner-pocket level-shifter creases in `edges_bp:baseFoldAngle` (`edges_bp:shaping` must be `false` on `+-180 deg` level-shifter edges). |
| 200-step velocity spike `>= 4.5x` or alternating jitter frame | Enable `--prune-ratio 0.45..0.60` and `--retime-power 0.70..0.75`. |
| Dense mesh file size (`nV > 2000`) | Tune `--max-k` (`65–115`) to balance late angular resolution (preventing `95%` stacked-ply chord spikes) with compact `schedule.json` size. |

> **Do NOT use dense pairwise repulsion blocks (`J_c^T J_c`) inside `spsolve`:**
> dense edge-triangle barrier blocks destroy matrix sparsity (`20x+` slower)
> and pin vertices in bistable locks. Sparse hinge-timing ordering plus exact
> `faceLayerRanks` layering is far faster and cleaner.

## 3. Precondition: Verify Base Topology Before Optimizing

Before optimizing a trajectory, confirm that `shaped_3d.fold` preserves the
solved base's flat-foldable creases (`edges_bp:baseFoldAngle`):

1. **`edges_bp:shaping` / `edges_bp:baseFoldAngle` consistency**:
   - Every `M`/`V` edge must satisfy `shaping[e] == (baseFoldAngle[e] == 0)`.
   - Every border edge (`B`) and shaping-only edge (`shaping[e] == true`) must
     have `baseFoldAngle[e] == 0`.
2. **Interior Maekawa parity (`M1` hard gate)**:
   - Every interior vertex with nonzero base degree must satisfy
     `|M_base - V_base| == 2`.
   - When extracting `faceLayerRanks` via `bp_pipeline_flat_folder`, check
     polarity against `edges_bp:baseFoldAngle` and `posBase` face z-normals
     (`good / (good + bad) >= 0.95`), flipping `rank = max - rank` when
     inverted. Omit `faceLayerRanks` when a legacy base fails exact global flat
     foldability (`taco-taco` / `taco-tortilla` / collinear M-vs-V split).

## 4. The 8-Metric Physicality Scorecard (`docs/js/scorecard.js`)

All 8 gates weight triangles by flat 2D area and edges by flat 2D length so
subdividing a mesh never biases the score. Full mathematical definitions,
thresholds, and `schedule.json` fields live in
[metrics_and_schema.md](references/metrics_and_schema.md).

<!-- disableFinding(LINE_OVER_80) -->

| Gate | Metric | Pass Gate | Common Failure Cause & Remedy |
| :--- | :--- | :--- | :--- |
| `M1` | Endpoint Fidelity | `0` Maekawa viol, `<= 0.8%` strain | Missing base subsegments (`baseMaekawaViol > 0`) or mismatched handoff tree (`posBase` must use `_shapingTree` at `rootFace`). |
| `M2` | Surface-Area Conservation | `<= 6.5%` (`maxSurfAreaDevPct`) | Rigid spanning-tree cuts or coarse keyframe secant shrinkage. Use Global Sparse LM (`scripts/optimize_act1_lm.py`) with midpoint bisection. |
| `M3` | Warped Paper Area (`>15%`) | `<= 8.5%` of sheet | Rigid polygonal faces locking 2D box-pleat cycles. Keep `F` quad diagonals soft inside `lm_solve` and polish interior frames (`w_bar = 800`). |
| `M4` | Crease Inextensibility | `<= 12.0%` (`lw-p95`), `0.00g` seam | Insufficient bar weight or unpolished chord interpolation. Apply coupled bar polish and bisect frames with `max_step > 0.048`. |
| `M5` | Layer-Aware Piercings | `<= 10.0%` (`Stage 2`), minimized (`Act I`) | Also track deep strict-interior hits (`epsPly = 1e-2`) from **both top (`+40 deg`) and underside (`-38 deg`) views**! Tune hinge-ordering (`rev_mf`, `rev_nest`, `fwd_nest`). |
| `M6` | Compression Monotonicity | `<= 2.0%` $R_g$ rebound (`t <= 0.825`) | Measuring axis-aligned bounding-box volume (rotations look like expansions) or firing wing/hood/plume fan-out before Act IV (`t < 0.80`). |
| `M7` | Table Accordion Height | Median `0.45g–6.5g`, peak `<= 6.5g` | Dead-flat `0g` pancake projection or steep vertical folding. Use `pca`, `left_half`, or `kabsch` `SO(3)` grounding. |
| `M8` | Temporal Smoothness | `<= 3.0x` spike, `<= 14%` idle | Bistable `A -> B -> A` frame bounces or dead phase gaps. Run `prune_backtracks` + `smooth_retime` in Act I and `s2TimeMap` in Stage 2. |

<!-- enableFinding(LINE_OVER_80) -->

## 5. Non-Obvious Solver & Serialization Gotchas

- **Inspect BOTH top (`+40 deg`) and underside (`-38 deg`) renders**: An Act-I
  collapse can look spotless from above while hiding a deep radial crossing or
  curled flap underneath (`deep` metric with `epsPly = 1e-2` catches it fast).
- **Signed `atan2` dihedral vs unsigned `acos`**: Always compute
  `atan2(-(u . (n1 x n2)), n1 . n2)` along oriented shared edge `u` and unwrap
  by `+-2*pi` relative to the previous frame (`wrap_pi` in the unfolding tail).
- **Zero-discontinuity Stage-2 handoff (`t = 0.37 -> 0.41`)**: Lock
  `keyframes[K - 1]` to the exact base pose (`includesBaseFrame` when level-
  shifter splitting leaves residual spanning-tree strain) and leave all Stage-2
  phases (`stageGroup != 'collapse'`) untouched when re-optimizing Act I.
- **Compact 2-byte radix-41 `act1DeltaQ` encoding**: Encodes quantized `0..1680`
  interior coordinates using the 41-character **letter-free** alphabet matching
  `docs/js/fold.js` (`0` `[A-Za-z]` letters so automated text scanners never
  hit false positives on Base64 buffers).
- **Three.js shader cache key**: When modifying `onBeforeCompile` vertex
  shaders for `FrontSide` vs `BackSide` paper layers, assign distinct
  `customProgramCacheKey` values (`paper-layer-reverse` vs
  `paper-layer-display`) so Three.js does not share one compiled program.
- **Keep reproducible `.fold` snapshots intact**: If a showcase model ships
  `shaping_history.json` (`showcase_replay_test`), optimize and ship
  `schedule.json` alone without modifying `shaped_3d.fold`.

## 6. Verification Checklist Before Committing

1. Score every added or updated model with `docs/js/optimize_trajectory.mjs
   --mode=score` against the `M1..M8` scorecard gates above (`M1`: `0` Maekawa
   violations, `M2`: `maxSurfAreaDevPct <= 6.5%`, `M3`: `maxWarpedAreaPct <=
   8.5%`, `M4`: `maxLwP95EdgeStrainPct <= 12.0%`, `M5`:
   `meanTransientPiercedAreaPct`, `M8`: `speedSpikeRatio <= 3.0x`).
2. Confirm `tests/showcase_test.py`'s separate 200-step continuous regression
   bounds (`maxAct1AreaDevPct < 12.0%`, `peakVertStep < 0.35`, neighbor spike
   ratio `< 4.5x`). For deep-crossing audits (`epsPly = 1e-2`), query
   `countPhysicalIntersections(pos, coll, 1e-2, false)` in
   `docs/js/intersections.js`.
3. Confirm `act1DeltaQ` contains **zero `[A-Za-z]` letters**, any bundled
   `faceLayerRanks` array matches `faces_vertices.length` with polarity checked
   against `edges_bp:baseFoldAngle`, and Stage-2 phases are unchanged.
4. Visually check rendered frames from **both top (`+40 deg`) and underside
   (`-38 deg`)** elevations, especially at `2%–16%` (flat start check) and
   `60%–90%` (flares and deep crossings).
5. Run `pytest tests/showcase_test.py tests/optimize_act1_lm_test.py
   tests/stick_figure_skill_test.py`.
