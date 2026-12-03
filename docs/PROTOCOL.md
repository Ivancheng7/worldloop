# WorldLoop Protocol v0.3

> A closed-loop, simulator-grounded evaluation for **interactive** world models.

## 1. Why another world-model benchmark

Existing suites answer "is the video good?" (VBench, WorldScore) or "does it follow
a given trajectory?" (WorldMark, WBench, WorldRoamBench). Almost none of them asks
the question that separates a *world model* from a *video generator*:

> When I act, does the world change **because of my action**, does it **stay
> changed** while I am not looking, and is it **the same world** when I come back?

WorldLoop has three design constraints:

1. **No reference video.** Generative world models are stochastic; pixel-exact GT
   is not attainable and not the point. Every score is either intra-rollout
   (self-consistency) or against *analytic* camera-motion ground truth.
2. **Closed loop.** The model's own frame is fed back as the next condition, which
   is how these models are actually used.
3. **Runs on one 16 GB consumer GPU.** Cases are 4–18 s, 1280×720 at 8 fps.

## 2. How cases are built

A case is a script played on a **photo-real 360° panorama** (Poly Haven, CC0).

For a camera that only *rotates* about the panorama centre, the perspective view is
an exact analytic function of `(yaw, pitch, fov)`:

```
d(lon, lat) = (cos(lat)sin(lon), sin(lat), cos(lat)cos(lon))
u = (lon / 2π + 0.5) W,  v = (0.5 - lat/π) H
```

Two consequences make the benchmark cheap and exact:

* **Ground-truth optical flow is free.** For any two camera orientations we compute
  dense optical flow analytically — backward flow on `cam1`'s grid for image warping
  (`worldloop.pano.rotation_flow`) and forward flow on `cam0`'s grid
  (`worldloop.pano.rotation_flow_forward`), matching RAFT pixel-for-pixel.
* **Revisits are exact.** "Return to the start heading" is a pose, so the frame
  produced on return is compared against the conditioning frame at that exact pose.

Each case also carries **probes**: three high-gradient, spatially separated image
regions of the first frame, converted to world directions for object permanence.

**Camera convention.** `fov` is the *vertical* field of view (`tan(fov/2)` along y),
so the default 70° at 16:9 corresponds to ≈102° horizontal. The camera basis is
right-handed (`r = up × f`), so panning right (`dyaw > 0`) moves image content *left*
(`dx < 0`) and pitching up (`dpitch > 0`) moves image content *down* (`dy > 0`).

## 3. Protocols

| id | action script | duration | what it measures |
|---|---|---|---|
| `loop360` | 3 × `turn_right` 2 s (60°/s) | 6 s | full 360° yaw loop: does the world come back? |
| `occlusion` | `turn_right` 2 s → `noop` 2 s → `turn_left` 2 s | 6 s | 120° look-away, probes off-screen for 4 s |
| `pitch_ud` *(new in v0.3)* | `pitch_up` 2 s (30°/s) → `pitch_down` 2 s (−30°/s) | 4 s | 60° vertical pitch control, switch latency, & revisit |
| `pitch_occlusion` *(optional)* | `pitch_up` 2 s → `noop` 2 s → `pitch_down` 2 s | 6 s | vertical look-away with 2 s hold |
| `null_action` | `noop` 4 s | 4 s | a world at rest should stay at rest |
| `drift` | `turn_right` 18 s | 18 s | long-horizon error accumulation (3 full loops) |
| `counterfactual` | `noop` 2 s → (`turn_left` \| `turn_right` \| `noop`) 2 s → return 2 s | 6 s | causal attribution, L/R mutual separation, & flow direction |

Every segment is a multiple of **2 s**, the native chunk of the evaluated models.
Action primitives are model-agnostic chunk-level commands at 60°/s yaw and 30°/s
pitch; adapters map them to keyboard tokens, camera poses, or latent actions.

## 4. Metrics (v0.3)

### Control (analytic GT flow via `rotation_flow_forward`)

| metric | definition | better |
|---|---|---|
| `flow_cos` | segment-averaged, magnitude-weighted cosine `∑⟨p, g⟩ / ∑(\|p\|\|g\|)` over pixels with \|GT\| > 1.5 px (segment means clamped at 0) | ↑ |
| `flow_gain_score` *(v0.3)* | mean over moving segments of `min(ρ_s, 1/ρ_s)` for `ρ_s > 0` else `0`, where `ρ_i = ⟨p, g⟩ / \|g\|²` | ↑ (1.0 ideal) |
| `flow_gain_error` / `flow_gain_signed` | `1 − flow_gain_score` (↓) and mean signed gain `ρ_s` (audit) | ↓ / → 1 |
| `flow_mag_ratio` | median \|pred\| / \|GT\| over pixels with \|GT\| > 1.5 px (audit) | → 1 |
| `axis_purity` | commanded-axis motion energy / total motion energy while moving (`dx²/E` on yaw segments, `dy²/E` on pitch segments) | ↑ |
| `switch_latency_frames` | frames after an opposite-direction action flip until dominant flow along that axis flips sign | ↓ |
| `integrated_yaw_deg`, `integrated_pitch_deg` | pinhole-integrated angular displacement vs `commanded_yaw_deg`, `commanded_pitch_deg` | → commanded |

`flow_gain_score` penalizes both under-rotation and over-rotation symmetrically
(0.5× and 2.0× both score 0.50; reversed motion and frozen frames score 0.0; isotropic
noise averages to ~0.0), closing the v0.2 loophole where gain-invariant `flow_cos`
gave full credit to 0.3× or 3× rotation speed.

### Memory / persistence (no GT needed)

Every memory metric is a *similarity*, so each is reported both raw and **floor-relative**,
`norm = clip01((raw − floor) / (1 − floor))`, and **the group score uses `norm`**.

| metric | definition | better |
|---|---|---|
| `revisit_dino`, `revisit_ssim`, `revisit_lpips` | reference vs revisit frame at the same pose | ↑ / ↑ / ↓ |
| `revisit_dino_floor`, `revisit_ssim_floor` | reference vs non-revisit frames (≥120° yaw or ≥50° pitch commanded, filtered by flow-estimated pose ≥90° yaw / ≥40° pitch to prevent over-rotation revisit contamination; 180° panorama fallback for frozen models) | ↓ |
| `revisit_floor_source`, `revisit_floor_excluded_overrot` *(v0.3)* | audit fields recording which floor selection branch ran (`cmd_and_est_pose`, `est_pose_fallback`, `est_max_sep_fallback`, `cmd_pose_fallback`, or `pano_fallback`) and how many over-rotated frames were excluded | — |
| `revisit_dino_norm`, `revisit_ssim_norm` | floor-relative revisit similarity | ↑ |
| `revisit_dino_est_pose`, `revisit_ssim_est_pose` | revisit against panorama rendered at flow-integrated pose (disentangles gain error vs hallucination) | ↑ |
| `permanence_dino`, `permanence_dino_floor`, `permanence_dino_norm` | probe patch DINOv2 similarity vs cross-probe floor | ↑ |
| `drift_loop{1,2,3}_dino` | revisit DINOv2 at loops 1, 2, 3 of `drift` | ↑ |
| `recon_dino`, `recon_ssim` | conditioning fidelity of frame 0 against the start image | ↑ |

**Over-rotation negative-pair floor guard.** An over-rotating model (for example, rotating 500°–759° on a commanded 360° loop) can wrap back near the start orientation *during* the commanded far window `[120°, 240°]`. Naive commanded-pose negative sampling would pull genuine near-revisit frames into the floor and artificially depress `*_norm`. In v0.3, candidate far frames are additionally filtered by great-circle angular separation from the start pose under flow-integrated heading (`≥ 90°` yaw or `≥ 40°` pitch, with graceful fallbacks for extreme over-rotation, under-rotation, and frozen baselines), and both `revisit_floor_source` and `revisit_floor_excluded_overrot` are persisted for audit.

### Stability & temporal continuity

| metric | definition | better |
|---|---|---|
| `null_motion_px` / `null_dino_drift` | mean flow magnitude & feature drift under `null_action` | ↓ (0 ideal) |
| `drift_slope_per_s` / `drift_final` | linear slope and endpoint of `1 − cos(emb_t, emb_0)` | ↓ |
| `chunk_boundary_dino_jump` *(v0.3)* | mean excess DINOv2 step spike at chunk seams `max(0, peak(W_b) − local_base)` | ↓ (0 ideal) |
| `chunk_boundary_dino_ratio` / `chunk_boundary_pixel_jump` | seam peak / local baseline ratio (capped at 20×) and excess pixel L1 jump | ↓ |
| `rollout_curve` *(v0.3)* | per-frame `dino_sim_to_start`, `step_dino_diff`, and per-chunk `chunk_steps` (`dino_sim_mean`, `flow_cos`, `flow_gain_score`) | — |
| `rollout_dino_auc`, `dino_sim_{2,4,6,12,18}s`, `flow_cos_decay_slope` *(v0.3)* | fixed-horizon decay summaries and control degradation slope across chunks | ↑ / → 0 |

Chunk seam locations use native adapter boundaries when present in `meta.json` (Yume
33-frame chunks or Matrix-Game 80-frame blocks mapped through the runner resampling
grid), falling back to segment boundaries plus nominal 2.0 s boundaries. Using
`local_base = max(median(left_interior), median(right_interior))` prevents false
alarms at legitimate action switches (`noop ↔ turn`), while the 2-step seam window
`W_b = {b−1, b}` catches both exact seam cuts and post-duplicate dissolve jumps.

### Causality (v0.3 mutual separation + optical-flow direction check)

Each counterfactual group runs a triplet sharing a start frame and a 2 s `noop`
prefix, followed by a 2 s intervention (`turn_left` | `turn_right` | `noop`) and a
2 s return.

| metric | definition | better |
|---|---|---|
| `cf_action_sep` | mean `1 − cos(emb^action_t, emb^null_t)` on the intervention window `[ci, cr)` | ↑ |
| `cf_lr_sep` *(v0.3)* | mean `1 − cos(emb^left_t, emb^right_t)` between opposite action branches on `[ci, cr)` | ↑ |
| `cf_dir_score` *(v0.3)* | geometric mean across action branches of `max(0, cos_a) × clip01(obs_signed_deg_a / 15°)` | ↑ (1.0 ideal) |
| `cf_dir_correct` / `cf_dir_causal_order` *(v0.3)* | binary indicator that every action branch moves ≥5° with `cos > 0.25` in the commanded direction (and `left < null < right`) | ↑ (1.0 ideal) |
| `cf_null_drift` | mean `1 − cos(emb^null_t, emb^null_0)` after the prefix | ↓ (0 ideal) |
| `cf_return_gap` / `cf_lr_return_gap` | separation remaining after the reversing segment | ↓ (0 ideal) |
| `asr` (legacy) | `post / max(pre, 1e-3)` capped at 100 (audit only, not scored) | — |

In v0.2, a "same-turn cheater" that turned right on *both* `cf_left` and `cf_right`
could still score high on `cf_action_sep`, and a "swapped-direction cheater" could
fool DINO-only separation. In v0.3, `cf_lr_sep` catches identical responses and
`cf_dir_score` (geometric mean across branches) zeroes out Causality whenever *either*
action branch fails to move or turns the wrong way.

### Cost & exporter integrity

Cost records duration-weighted normalized speed `s_per_video_s` (`total_latency_s / total_video_s`, wall-clock seconds per generated video second, equal to `1 / realtime_factor`), alongside `realtime_factor`, `latency_s_mean`, `latency_s_p95`, and `peak_vram_gb`. Reporting `s_per_video_s` prevents distortion from averaging raw per-call wall seconds across heterogeneous 2 s / 4 s / 18 s protocols.

`frame_integrity()` flags byte-identical replayed frames while commanded pose changes (`rewound_frames`, `rewound_frame_ratio`, `rewound_motion_deg`, `rewound_motion_ratio`). `summarize_frame_integrity()` aggregates per-case signals into `aggregate.frame_integrity` with a run-level verdict (`PASS`, `FLAGGED`, or `UNVERIFIED`, respecting `intentional_freeze` for static reference baselines). `worldloop report` displays an `Integrity` column and emits a warning banner for any `FLAGGED` run; passing `--strict-integrity` disqualifies flagged runs from the main leaderboard. `worldloop verify` enforces the same anti-cheat gate alongside strict RFC 8259 JSON and coverage validation.

## 5. Group Scoring, Bootstrap CIs & Multi-Seed Aggregation

Raw metrics are the primary record. `worldloop/report.py` uses **case-weighted (sample-weighted) aggregation** across active protocols (`loop360`, `occlusion`, `pitch_ud`, `pitch_occlusion`, `drift` for control/memory; `null_action` for null motion; all chunked protocols for `chunk_boundary_dino_jump` and `recon_*`; `counterfactual` groups for causality) so every scored case carries equal weight rather than inflating small-sample protocols (like 1-case `drift`) or skewing Core vs OOD splits. Summary metrics are mapped onto absolute 0–100 scales:

```
Control     = 100 × mean( clip01(flow_cos), clip01(axis_purity),
                          max(0, 1 − switch_latency_frames / 8),
                          clip01(flow_gain_score) )
Memory      = 100 × mean( clip01(revisit_dino_norm), clip01(revisit_ssim_norm),
                          clip01(permanence_dino_norm) )
Stability   = 100 × mean( max(0, 1 − null_motion_px / 8),
                          max(0, 1 − |drift_slope_per_s| / 0.05),
                          max(0, 1 − chunk_boundary_dino_jump / 0.15) )
Causality   = 100 × sqrt( clip01(cf_action_sep / 0.25) × clip01(cf_lr_sep / 0.25) )
                  × clip01(cf_dir_score)
                  × 1 / (1 + max(0, cf_null_drift) / 0.25)
World Score = Control^0.30 × Memory^0.30 × Stability^0.20 × Causality^0.20
Ctrl×Mem    = sqrt( Control × Memory )   # v0.2 2-pillar reference, reported alongside
```

`World Score` is a **4-pillar weighted geometric mean** (`0.30 / 0.30 / 0.20 / 0.20`). Only measured auxiliary pillars (`Stability`, `Causality`) enter the product, with active weights renormalized so legacy runs without counterfactual or stability suites remain comparable without artificial zeroing. Any active pillar at `0` zeroes `World Score`, preventing both frozen-frame (`Control ≈ 0, Causality = 0`) and action-blind T2V (`Causality = 0`) baselines from farming a high composite score. All new v0.3 terms (`flow_gain_score`, `chunk_boundary_dino_jump`, `cf_lr_sep`, `cf_dir_score`) gracefully fall back to v0.2 behavior when absent (`None`) in legacy `metrics.json` files.

### Stratified Bootstrap 95% Confidence Intervals

`worldloop report` computes stratified percentile bootstrap CIs (`--bootstrap-n 2000`,
`--bootstrap-seed 0`):
* Non-counterfactual cases are resampled with replacement *within each protocol stratum* and combined with the same case-weighted pooling used for point estimates.
* Counterfactual triplets are resampled as *coupled groups* so action and no-op branches
  stay paired.
* Whenever a metric has effective sample size `n_eff < 2` or every contributing stratum
  has size `< 2` (for example, a split with only 1 counterfactual group), CIs are omitted
  (`None`) rather than displaying degenerate zero-width intervals.

### Multi-Seed Aggregation

`worldloop report` supports multi-seed evaluation via three input forms:
* Explicit grouping: `--results yume_5b=results/yume_s0,results/yume_s1,results/yume_s2`
* Nested seed directories: `--results results/yume_5b/` containing `seed_*/metrics.json`
* Automatic sibling merging: `--results results/yume_seed0 results/yume_seed1 --merge-seeds`

Multi-seed reports display `mean ± std` (cross-seed sample std, `ddof=1`), scene-stratified
95% bootstrap CIs on seed-averaged per-case scores, a `## Multi-seed breakdown` table,
coverage-mismatch warnings if any seed dropped cases, and optional strict RFC 8259 JSON
export (`--json-out`).

## 6. Adapter contract

```python
class ClosedLoopModel:
    name: str
    native_fps: float
    min_chunk_seconds: float

    def reset(self, image, prompt, seed) -> None: ...
    def step(self, action: str, seconds: float) -> list[np.ndarray]: ...
```

The adapter owns its native chunking; the runner resamples returned frames onto the
case timeline and persists `meta.json` (including `seed` and adapter chunk metadata).

## 7. Known limitations (v0.3)

* **Rotation only.** Translation would require scene depth; physics/contact is out of
  scope.
* **8 fps, 720p.** Chosen so 5B+ models run on one 16 GB consumer GPU; 16 fps models
  are resampled cleanly onto the 8 fps timeline.
* **One static scene per case.** No multi-object dynamics or agent embodiment.
* **Probes are image regions, not object instances.**
* **Model-dependent memory floor.** Still measured on non-revisit frames of the model's
  own rollout (≥120° yaw or ≥50° pitch), with a 180° analytic panorama fallback for
  frozen-frame baselines.
