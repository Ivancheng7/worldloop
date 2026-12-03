# WorldLoop v0.3 — Results & Diagnostic Analysis

Evaluation suite: locked **25 in-distribution Core + 15 out-of-distribution (OOD)** cases,
scored with **WorldLoop v0.3.0** (4-pillar `World Score`, case-weighted protocol pooling,
RAFT zero-noise suppression, signed flow-gain fidelity, chunk-boundary seam jump,
mutual counterfactual separation + direction check, over-rotation pose-filtered memory
floor, and `frame_integrity` aggregate gating) · one RTX 5060 Ti (16 GB, `sm_120`) ·
1280×720, 8 fps timeline · single `seed=42`.

Four systems now have **100% matched coverage** across both splits (`25/25 Core` and
`15/15 OOD`), and every run passes the `frame_integrity` exporter replay audit
(`PASS`, `0` rewound frames):

| system | kind | params | where | Core coverage | OOD coverage | Integrity |
|---|---|---|---|---|---|---|
| `oracle_sim` / `oracle_sim_ood` | analytic panorama renderer | — | CPU | 25 / 25 | 15 / 15 | PASS |
| `static` / `static_ood` | degenerate (freezes frame 0) | 0 | CPU | 25 / 25 | 15 / 15 | PASS *(intentional freeze)* |
| `yume_5b` / `yume_5b_ood` | interactive world model | 5 B | local 16 GB | 25 / 25 | 15 / 15 | PASS |
| `wan_t2v` / `wan_t2v_ood` | text-to-video, **no action input** | 1.3 B | local 16 GB | 25 / 25 | 15 / 15 | PASS |

*(The expanded v0.3 case sets — `cases_v03/` 110 cases + `cases_v03_ood/` 24 cases with
`pitch_ud`, 6+2 `drift`, and 8+2 counterfactual groups — are generated and oracle/static
smoke-verified; multi-model, multi-seed runs on `cases_v03` are slated for Phase 1.5 cloud
compute.)*

## Leaderboard (v0.3)

Brackets `[lo, hi]` report **95% stratified percentile bootstrap confidence intervals**
(2,000 draws resampled within each protocol stratum with case-weighted pooling and coupled
counterfactual triplets; omitted when fewer than 2 independent units contribute, such as
the 1-group OOD counterfactual split).

### Core (`25/25` cases: 6 `loop360`, 6 `occlusion`, 6 `null_action`, 1 `drift`, 2×3 `counterfactual`)

| model | Integrity | Control | Memory | Stability | Causality | Ctrl×Mem (v0.2) | **World Score** |
|---|---|---|---|---|---|---|---|
| `oracle_sim` | PASS | 96.4 [96.0, 96.5] | 98.7 [98.5, 98.8] | 92.3 [87.5, 97.6] | 100.0 [82.1, 100.0] | 97.5 [97.3, 97.7] | **96.9** [92.6, 98.0] |
| `yume_5b` | PASS | 75.5 [72.2, 78.6] | 6.4 [3.4, 9.4] | 26.0 [23.7, 28.1] | 22.3 [8.1, 24.9] | 22.0 [15.9, 26.7] | **22.8** [16.6, 25.7] |
| `static` | PASS | 0.1 [0.1, 0.1] | 98.7 [98.5, 98.8] | 99.9 [99.9, 99.9] | 0.0 [0.0, 0.0] | 3.3 [2.6, 3.8] | **0.0** [0.0, 0.0] |
| `wan_t2v` | PASS | 24.2 [20.1, 27.9] | 5.0 [3.3, 6.5] | 41.3 [32.9, 51.6] | 0.0 [0.0, 0.0] | 11.0 [8.4, 13.0] | **0.0** [0.0, 0.0] |

### Out-of-Distribution (`15/15` cases: 4 `loop360`, 4 `occlusion`, 4 `null_action`, 1×3 `counterfactual`)

Four held-out panoramas (`hotel_room`, `lebombo`, `venice_sunset`, `modern_buildings`):

| model | Integrity | Control | Memory | Stability | Causality | Ctrl×Mem (v0.2) | **World Score** |
|---|---|---|---|---|---|---|---|
| `oracle_sim_ood` | PASS | 96.5 [96.5, 96.6] | 98.0 [97.4, 98.5] | 94.1 [83.7, 98.9] | 100.0 | 97.3 [97.0, 97.5] | **97.2** [94.9, 98.1] |
| `yume_5b_ood` | PASS | 72.1 [67.9, 76.8] | 6.6 [3.2, 10.3] | 30.0 [28.9, 31.1] | 48.1 | 21.8 [15.3, 27.1] | **27.3** [21.9, 31.2] |
| `static_ood` | PASS | 0.2 [0.1, 0.3] | 98.0 [97.4, 98.5] | 99.9 [99.9, 99.9] | 0.0 | 4.5 [3.8, 5.2] | **0.0** [0.0, 0.0] |
| `wan_t2v_ood` | PASS | 18.7 [16.5, 20.6] | 4.6 [2.8, 6.3] | 16.7 [4.7, 51.4] | 0.0 | 9.3 [7.2, 11.0] | **0.0** [0.0, 0.0] |

**How v0.3 fixed the v0.2 shortcut loophole:**
In v0.2, `static` scored **23.7** (Core) / **36.3** (OOD) on `Ctrl×Mem = sqrt(Control × Memory)` — *above* `yume_5b` (20.0) — because tiny RAFT zero-flow noise inflated static's Control to 5.7–13.5, and `World Score` omitted Stability and Causality. Two v0.3 fixes eliminated both failure modes cleanly:
1. Suppressing RAFT zero-flow noise via `max(|pred|, 1.0)` in the `flow_cos` denominator and adding `flow_gain_score` collapsed `static`'s Control from 5.7/13.5 → **0.1/0.2** and its v0.2 `Ctrl×Mem` from 23.7/36.3 → **3.3/4.5** (2.8 under equal-protocol weighting; 3.3 under case-weighted pooling).
2. Upgrading `World Score` to the **4-pillar weighted geometric mean** (`Control^0.30 × Memory^0.30 × Stability^0.20 × Causality^0.20`) brought **both** degenerate controls (`static` and action-blind `wan_t2v`, both at Causality `0.0`) cleanly to **0.0**, while keeping `oracle_sim` at **96.9 / 97.2** and placing `yume_5b` at **22.8 / 27.3**.

### Core Raw Metrics (case-weighted)

| model | flow_cos | flow_gain | flow_mag | axis purity | switch lat. (f) | revisit DINO | DINO floor | DINO norm | revisit SSIM | SSIM floor | SSIM norm | perm. DINO | perm. floor | perm. norm | drift/s | null px/f | chunk jump | CF sep | CF L/R | CF dir | CF null drift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `oracle_sim` | 0.997 | 0.983 | 0.999 | 1.000 | 1.00 | 1.000 | 0.507 | 0.999 | 0.990 | 0.406 | 0.982 | 0.988 | 0.359 | 0.980 | −0.008 | 0.023 | 0.009 | 0.263 | 0.318 | 1.000 | 0.000 |
| `static` | 0.002 | 0.000 | 0.000 | — | — | 1.000 | 0.514 | 0.999 | 0.990 | 0.418 | 0.981 | 0.988 | 0.359 | 0.980 | −0.000 | 0.023 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `wan_t2v` | 0.168 | 0.006 | 0.023 | 0.551 | — | 0.087 | 0.223 | 0.024 | 0.536 | 0.483 | 0.109 | 0.183 | 0.192 | 0.016 | 0.031 | 1.09 | **0.236** | **0.000** | **0.000** | **0.000** | **0.810** |
| `yume_5b` | 0.959 | 0.692 | 1.07 | 0.996 | 5.00 | 0.331 | **0.374** | 0.049 | 0.547 | 0.488 | 0.129 | 0.214 | **0.214** | 0.014 | 0.095 | **42.13** | 0.033 | 0.212 | 0.256 | 0.764 | 0.540 |
| `oracle_sim_ood` | 1.000 | 0.986 | 0.999 | 1.000 | 1.00 | 0.999 | 0.432 | 0.999 | 0.989 | 0.532 | 0.974 | 0.981 | 0.364 | 0.967 | −0.008 | 0.026 | 0.003 | 0.483 | 0.613 | 1.000 | 0.000 |
| `static_ood` | 0.004 | 0.000 | 0.000 | — | — | 0.999 | 0.482 | 0.999 | 0.989 | 0.528 | 0.974 | 0.981 | 0.364 | 0.967 | −0.000 | 0.026 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `yume_5b_ood` | 0.856 | 0.591 | 0.789 | 0.997 | 4.50 | 0.317 | 0.374 | 0.093 | 0.622 | **0.572** | 0.103 | 0.223 | 0.232 | 0.003 | 0.120 | 15.94 | 0.015 | 0.322 | 0.384 | 0.879 | 0.207 |
| `wan_t2v_ood` | 0.114 | 0.011 | 0.060 | 0.434 | — | 0.215 | 0.296 | 0.071 | 0.575 | 0.583 | 0.048 | 0.198 | 0.183 | 0.021 | 0.025 | 12.07 | **0.299** | **0.000** | **0.000** | **0.000** | **0.702** |

### v0.3 Surfaced Diagnostics & Long-Horizon Decay

| model | Revisit DINO (est. pose) | Revisit SSIM (est. pose) | Recon DINO | Recon SSIM | Rollout DINO AUC | Flow decay / s | Drift loop 1 | Drift loop 2 | Drift loop 3 |
|---|---|---|---|---|---|---|---|---|---|
| `oracle_sim` | 0.993 | 0.657 | 0.983 | 0.741 | 0.644 | −0.000 | 0.999 | 0.999 | 0.999 |
| `static` | 0.997 | 0.914 | 1.000 | 0.989 | 1.000 | 0.001 | 0.999 | 0.999 | 0.999 |
| `wan_t2v` | 0.091 | 0.532 | 1.000 | 0.989 | 0.140 | −0.002 | 0.083 | 0.268 | 0.080 |
| `yume_5b` | **0.324** | 0.544 | 0.970 | 0.689 | 0.437 | −0.009 | **0.366** | **0.269** | **0.227** |
| `oracle_sim_ood` | 0.992 | 0.753 | 0.979 | 0.780 | 0.540 | 0.000 | — | — | — |
| `static_ood` | 0.997 | 0.910 | 0.999 | 0.989 | 0.999 | 0.002 | — | — | — |
| `yume_5b_ood` | **0.261** | 0.633 | 0.978 | 0.796 | 0.447 | −0.049 | — | — | — |
| `wan_t2v_ood` | 0.236 | 0.596 | 0.999 | 0.989 | 0.211 | 0.000 | — | — | — |

### Normalized Cost (same GPU unless noted)

Duration-weighted `s/vid-s` (`total_latency_s / total_video_s = 1 / realtime_factor`) replaces raw `s/chunk` averaging across heterogeneous 2 s / 4 s / 18 s protocols:

| model | s/vid-s | realtime factor | s/chunk (raw) | peak VRAM (GB) |
|---|---|---|---|---|
| `oracle_sim` / `oracle_sim_ood` | 0.730 / 0.731 | 1.37× / 1.37× | 2.28 / 1.86 | — |
| `static` / `static_ood` | 0.002 / 0.002 | 455× / 459× | 0.007 / 0.006 | — |
| `wan_t2v` / `wan_t2v_ood` | 36.81 / 35.62 | 0.027× / 0.028× | 122 / 92.82 | 4.73 / 4.73 |
| `yume_5b` / `yume_5b_ood` | 89.46 / 90.65 | 0.011× / 0.011× | 191 / 197 | 13.62 / 13.62 |

Complete machine-generated tables, per-protocol breakdowns, and strict RFC 8259 JSON are in
[`RESULTS_leaderboard.md`](RESULTS_leaderboard.md) and [`../results/leaderboard_v03.json`](../results/leaderboard_v03.json).
Interactive offline HTML checkup reports and synchronized side-by-side comparison GIFs/MP4s live in
`results/viz/` (`diagnostic_report_core.html`, `diagnostic_report_ood.html`, `diagnostic_report_all.html`).

## Uncertainty

95% confidence intervals come from a 2,000-draw stratified percentile bootstrap (`worldloop/report.py:stratified_bootstrap_ci`) that resamples non-counterfactual cases *within each protocol stratum* using the exact same case-weighted pooling as point estimates, and resamples counterfactual triplets as *coupled groups* so action and no-op branches stay paired:

- **Single-group OOD Causality has no bootstrap interval (`n_eff = 1`).** Rather than emitting a fake zero-width interval, v0.3 omits the CI (`None`). On Core (`n_eff = 2` groups), Yume's Causality CI `[8.1, 24.9]` reflects large per-scene spread (`cf_action_sep = 0.356` on `abandoned_bakery` vs `0.068` on `empty_warehouse_01`).
- **Yume's Core Control CI is `[72.2, 78.6]`** because camera turn gain varies widely by scene (`flow_mag_ratio` `0.70–2.08` across the 6 `loop360` scenes; see F1).

## Figures

![loop360 across four systems](figures/sheet_loop360.png)

*Same case, same start frame, four systems. Oracle returns to the start view. Yume
turns smoothly and plausibly but ends in a different room. Wan abandons the scene
entirely after the first chunk. Static never moves.*

![drift](figures/drift.png)

*Feature drift against the conditioning frame during the 360° loop. The oracle's
U-shape is the signature of a persistent world: it drifts while facing away and comes
back to ~0 at t = 6 s. Yume rises monotonically and never comes back. Wan jumps
immediately. Static is flat.*

![group scores](figures/leaderboard.png)

*4-pillar group scores. Yume and Wan collapse on Memory while Static collapses on Control and Causality.*

## Findings

**F1 — Interactive models follow direction, and get the gain wildly wrong by scene.**
Yume's direction agreement is **0.959** on Core (`0.994` on `loop360`, `0.918` on `occlusion`) and **0.856** on OOD: it turns the right way. The *gain*, however, varies by 3× across scenes — `loop360` flow magnitude ratio spans `0.70` (`empty_warehouse_01`) to **`2.08`** (`small_empty_room_1`), and integrated yaw for a commanded 360° loop is **271° / 298° / 398° / 559° / 710° / 759°** (mean **499°**; `flow_gain_score = 0.692` Core / `0.591` OOD). On low-texture rooms, Yume spins more than *twice* as far as commanded. Direction and gain must be scored separately (`flow_cos` + `flow_gain_score`) and pre-calibrated via `worldloop calibrate`.

**F2 — One 360° turn erases the world — and `revisit_dino_est_pose` rules out pure gain error.**
Yume's raw revisit DINO is **0.331** Core / **0.317** OOD (Oracle: `1.000 / 0.999`). A natural objection is: *"if Yume rotated 499° instead of 360°, maybe it remembered the room and simply stopped at the wrong angle!"* Surfaced in v0.3, `revisit_dino_est_pose` renders the ground-truth panorama at Yume's *own flow-integrated heading* and checks DINO similarity there: Oracle scores **0.993 / 0.992**, while Yume scores only **0.324 Core / 0.261 OOD** (`0.184` on `loop360` Core, `0.166` on `loop360` OOD). Even looking at the exact angle its own optical flow traveled to, the scene has genuinely been hallucinated into a different room.

**F3 — Raw memory metrics measure image smoothness, not memory (negative-pair floor + over-rotation guard).**
Smooth, low-texture imagery is similar to everything. Measured against non-revisit frames from the same rollout, Yume's raw revisit DINO (**0.331**) sits *below* its negative-pair floor (**0.374** → `revisit_dino_norm = 0.049`), and permanence (**0.214**) sits exactly *on* its cross-probe floor (**0.214** → `permanence_dino_norm = 0.014`). On OOD, raw revisit SSIM jumps from `0.547` → `0.622`, yet the OOD floor simultaneously jumps from `0.488` → **`0.572`**, keeping normalized Memory flat (`6.4` Core → `6.6` OOD). In v0.3, the floor sampler also filters out over-rotated frames whose flow-estimated pose wraps back within 90° of the start heading (`revisit_floor_source` / `revisit_floor_excluded_overrot`), ensuring models that spin 759° cannot contaminate their own negative floor.

**F4 — Object permanence vanishes off-screen, and 18 s multi-loop drift decays monotonically.**
Floor-relative permanence (`0.014` Core / `0.003` OOD) is even lower than whole-frame revisit (`0.049` / `0.093`): salient objects vanish as soon as they leave the field of view. On the 18 s three-loop `drift` protocol, Yume's revisit DINO drops monotonically across consecutive 360° loops — **0.366 (Loop 1) → 0.269 (Loop 2) → 0.227 (Loop 3)** — versus Oracle's flat **0.999 → 0.999 → 0.999**, with `rollout_dino_auc = 0.437` vs Oracle's `0.644`.

**F5 — The model cannot stand still (`null_action` hallucination).**
Under `null_action` (`noop` for 4 s), Yume moves **42.13 px/frame** on Core (`15.94 px/frame` on OOD; Oracle: `0.023 / 0.026` RAFT floor). Per Core scene: `10.5 / 19.6 / 23.3 / 34.8 / 37.5 / 127.0 px/frame` — on `small_empty_room_2`, commanded to stay completely motionless, Yume spins **+363°** (a full phantom revolution). A world model whose no-op triggers an uncommanded camera spin cannot serve as a policy environment.

**F6 — v0.3 Causality (mutual L/R separation + flow direction + null specificity) cleanly separates world models from video generators.**
Counterfactual triplets (shared 2 s `noop` prefix → 2 s `turn_left` / `turn_right` / `noop` → 2 s return) require *all four* conditions: action-vs-null separation (`cf_action_sep`), left-vs-right mutual separation (`cf_lr_sep`, catching same-turn cheaters), optical-flow direction agreement on both action branches (`cf_dir_score`, catching swapped/wrong-way turns), and a stable no-op branch (`cf_null_drift`). On Core:
- `oracle_sim`: `sep 0.263`, `L/R 0.318`, `dir 1.000`, `null_drift 0.000` → Causality **100.0**.
- `yume_5b`: `sep 0.212`, `L/R 0.256`, `dir 0.764`, `null_drift 0.540` → Causality **22.3** (OOD `n=1` group: `sep 0.322`, `L/R 0.384`, `dir 0.879`, `null_drift 0.207` → **48.1**).
- `wan_t2v` & `static`: `0.000 / 0.000 / 0.000` → Causality **0.0** on both Core and OOD (`wan_t2v` branches are byte-identical while drifting `0.810` Core / `0.702` OOD).
Legacy `ASR` is preserved for audit only and does not enter any score.

**F7 — Chunk-boundary seam discontinuities expose non-autoregressive stitching.**
`chunk_boundary_dino_jump` detects abrupt DINOv2 jumps at chunk seams above local interior motion. `oracle_sim` sits at `0.009 / 0.003` and `yume_5b` stays smooth at `0.033 / 0.015` (Core / OOD), whereas `wan_t2v` spikes to **`0.236 / 0.299`** (exceeding the `0.15` fail threshold) as each chunk resets visual coherence. Note that fixing `wan_t2v.py` to implement `meta()` now exposes exact chunk boundaries across all protocols (including 18 s `drift`).

**F8 — Sandwich calibration & 4-pillar World Score eliminate one-armed shortcuts.**
`static` achieves `98.7 / 98.0` Memory and `99.9 / 99.9` Stability by freezing frame 0, while `wan_t2v` achieves `41.3 / 16.7` Stability with zero action responsiveness. Under the v0.3 4-pillar geometric mean `World Score = C^0.30 · M^0.30 · S^0.20 · Ca^0.20`, **both** score **0.0** on Core and OOD, while `oracle_sim` hits **96.9 / 97.2** and `yume_5b` scores **22.8 / 27.3** — exposing *exactly* where the 5 B model succeeds (Control `75.5 / 72.1`) and fails (Memory `6.4 / 6.6`, Stability `26.0 / 30.0`, Causality `22.3 / 48.1`).

**F9 — Cost is the quiet constraint (normalized `s/vid-s`).**
On a 16 GB consumer RTX 5060 Ti at `544×960` / 4 sampling steps, `yume_5b` takes **89.5–90.6 wall seconds per generated video second** (`0.011×` realtime, 13.62 GB peak VRAM; ~191 s per 2 s chunk, ~1,889 s for one 18 s `drift` episode). `wan_t2v` takes **35.6–36.8 s/vid-s** (`0.027–0.028×` realtime, 4.73 GB VRAM). "Fits on 16 GB" does not yet mean interactive.

**F10 — Exporter replay bugs can flatter a benchmark — now gated by `frame_integrity` & `worldloop verify`.**
The original v0.1 Yume rollout suffered a buffer-reuse bug that froze 7 frames at the first chunk boundary and replayed opening frames, *flattering* fidelity and null-motion metrics. That run was withdrawn; every case now computes frame hashes against commanded motion (`rewound_frames`, `rewound_motion_deg`), `score` writes an aggregate `frame_integrity` verdict (`PASS` / `FLAGGED` / `UNVERIFIED`), `report --strict-integrity` disqualifies flagged runs from main rankings, and `worldloop verify` audits submissions before inclusion. All 40 Core+OOD cases per system above verify `PASS` (`rewound_frames = 0`).

## Calibration

The analytic `oracle_sim` reaches the ceiling on both splits: **96.9** Core (`Control 96.4`, `Memory 98.7`, `Stability 92.3`, `Causality 100.0`) and **97.2** OOD (`Control 96.5`, `Memory 98.0`, `Stability 94.1`, `Causality 100.0`). Reaching 100.0 exactly is bounded by sub-pixel RAFT noise (`0.023 px` on identical frames) and JPEG encoding.

With v0.3's RAFT zero-noise suppression and case-weighted protocol aggregation, the Core-vs-OOD calibration gap on `static` (which previously jumped from Control `5.7` → `13.5` in v0.2!) virtually disappears: `static` Control is now **0.1 Core vs 0.2 OOD** (`World Score 0.0` on both splits).

## Threats to validity

1. **Sampling settings.** `yume_5b` ran at `544×960` / 4 steps for local 16 GB tractability; absolute numbers are a lower bound on the model's full-step quality, though the qualitative failure taxonomy (gain overshoot, revisit amnesia, standstill drift) is structural.
2. **Single seed & v0.2 locked case set.** All four systems have complete 25/25 Core + 15/15 OOD coverage, but at `seed=42` on the 6+4 scene sets (without `pitch_ud`). Full multi-model, multi-seed runs on `cases_v03` (110 + 24 cases) are planned on cloud GPUs.
3. **Negative control text encoder.** `wan_t2v` used a local fp8→bf16 umT5-XXL conversion alongside official DiT and VAE weights; this affects visual aesthetics, not action blindness (counterfactual branches are verified byte-identical).
4. **Action gain calibration.** Commands are mapped at nominal 60°/s without per-model tuning; `worldloop calibrate` now provides a standardized 2 s pre-calibration sweep for keyboard-driven models.
5. **RAFT determinism & masking.** Torchvision `Raft_Large_Weights.C_T_SKHT_V2` is explicitly pinned (`worldloop/metrics/features.py`) and executed in batches (`batch_size=8`), masking pixels with `|GT| < 1.5 px` and clamping denominator noise via `max(|pred|, 1.0)`.
6. **3-DoF rotation only (Track-A).** Pure rotation tests spatial memory and control fidelity without requiring depth, but cannot test 3D parallax or physical contact (addressed by planned Phase 2 3DGS Track-B).

## Not yet evaluated locally (and why)

| model | blocker on single 16 GB local GPU |
|---|---|
| Matrix-Game 3.5 (5 B) | ≥40 GB locally; official HF Space refuses anonymous ZeroGPU (min request 278 s vs 120 s/day quota) — adapter (`matrix_game_space`) written & geometry-verified offline |
| Matrix-Game 3.0 (5 B) | 24 GB + FlashAttention-3, A100/H100 only |
| Matrix-Game 4.0 | Linux + CUDA 13.2 only; different paradigm (engine-fed low-poly stream) |
| HY-WorldPlay (8 B) | 28 GB at `sp=8`, 72 GB at `sp=1` |
| LingBot-World (A14B) | 8-GPU FSDP launch scripts |
| ABot-World-0 (5 B) | 19 GB measured on RTX 5090 + custom kernel build |
| Cosmos 3 Nano (16 B) | RTX Pro 6000 / H100 |
| Genie 3 | closed weights |

## Reproduce

```bash
python scripts/fetch_panos.py --out data/panos --n 24
python -m worldloop.cli gen-cases --n-panos 6 --out cases
python -m worldloop.cli gen-cases --preset v0.3             # 110-case v0.3 Core
python -m worldloop.cli gen-cases --preset v0.3-ood         # 24-case v0.3 OOD

# Run & score (add --shard k/N for multi-GPU sharding or --mini for 20-case smoke test)
python -m worldloop.cli run   --model oracle --cases cases/cases.json --out results/oracle_sim
python -m worldloop.cli run   --model static --cases cases/cases.json --out results/static
python -m worldloop.cli run   --model wan    --cases cases/cases.json --steps 6 --out results/wan_t2v
python -m worldloop.cli run   --model yume   --cases cases/cases.json --steps 4 --resolution 544x960 \
    --model-python .venv_yume/Scripts/python.exe --out results/yume_5b

python -m worldloop.cli score --results results/yume_5b --cases cases/cases.json
python -m worldloop.cli verify results/yume_5b --cases cases/cases.json --require-meta

# Leaderboard Markdown + strict JSON
python -m worldloop.cli report \
    --results results/oracle_sim results/static results/wan_t2v results/yume_5b \
              results/oracle_sim_ood results/static_ood results/yume_5b_ood results/wan_t2v_ood \
    --strict-integrity --out docs/RESULTS_leaderboard.md --json-out results/leaderboard_v03.json

# Interactive offline HTML diagnostic reports + side-by-side comparison GIFs/MP4s
python -m worldloop.cli viz showcase \
    --results Oracle=results/oracle_sim Static=results/static Yume-5B=results/yume_5b Wan2.1-T2V=results/wan_t2v \
    --cases cases/cases.json --out-dir results/viz --report-name diagnostic_report_core.html
python -m worldloop.cli viz report \
    --results Oracle-OOD=results/oracle_sim_ood Static-OOD=results/static_ood Yume-5B-OOD=results/yume_5b_ood Wan2.1-T2V-OOD=results/wan_t2v_ood \
    --cases cases_ood/cases.json --out results/viz/diagnostic_report_ood.html
```
