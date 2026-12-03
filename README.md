# WorldLoop

**A closed-loop, simulator-grounded benchmark and diagnostic suite for interactive world models (v0.3.0).**

Most world-model evaluations score a *video*: they feed a trajectory, render the
result, and compare it with a reference clip. That answers "is this a good video?",
not "is this a world?". WorldLoop asks the three questions that separate a world
model from a video generator:

1. **Does the world change because of my action?** (counterfactual sensitivity & direction)
2. **Does it stay changed while I am not looking?** (state persistence)
3. **Is it the same world when I come back?** (revisit / loop closure)

It is *closed loop* — every generated frame is fed back as the next condition,
exactly how interactive models are used — and *simulator-grounded*: cases are built on
24 photo-real CC0 360° panoramas, so the camera trajectory, the occlusion schedule,
and the ground-truth optical flow are analytic, not annotated.

```
panorama (CC0)  ──►  start frame + pose script  ──►  model plays the script
      │                                              (frame → action → frame …)
      └────────────────►  analytic GT flow  ◄──────  4-pillar scores + HTML checkup
```

## Why

The 2026 survey of world-model benchmarks
([world-model-benchmarks.github.io](https://world-model-benchmarks.github.io/))
highlights an *evidence gap*: dozens of benchmarks evaluate action control, yet only a
handful close the loop, and returning to a previously visited state remains the
cheapest behavioural test of a world model — and the one that fails first in practice.

## Protocols & Case Sets (v0.3)

| Protocol | Script | Duration | Question |
|---|---|---|---|
| `loop360` | 3 × `turn_right` 2 s (60°/s) | 6 s | Does the world survive a full 360° yaw turn? |
| `occlusion` | `turn_right` 2 s → `noop` 2 s → `turn_left` 2 s | 6 s | Do objects survive being off-screen for 4 s? |
| `pitch_ud` *(v0.3)* | `pitch_up` 2 s (30°/s) → `pitch_down` 2 s (−30°/s) | 4 s | Does vertical pitch follow commands and revisit cleanly? |
| `null_action` | `noop` 4 s | 4 s | Does a world at rest stay at rest? |
| `drift` | `turn_right` 18 s (3 full loops) | 18 s | How fast does memory decay over multiple loops? |
| `counterfactual` | `noop` 2 s → (`turn_left` \| `turn_right` \| `noop`) 2 s → return 2 s | 6 s | Do opposite actions diverge in the commanded direction while `noop` stays still? |

**Case sets shipped in v0.3** (24 CC0 Poly Haven panoramas: 16 indoor + 8 outdoor):
- **Locked v0.2 benchmark sets** (`cases/` **25 cases**, `cases_ood/` **15 cases**): currently hold complete 4-system results (25/25 Core + 15/15 OOD).
- **Expanded v0.3 sets** (`cases_v03/` **110 cases** across 20 scenes, `cases_v03_ood/` **24 cases** across 4 held-out scenes): adds `pitch_ud`, 6+2 `drift`, and 8+2 counterfactual groups for tight confidence intervals.
- **WorldLoop-Mini** (`--mini` / `--preset mini`, ~20 balanced cases across 4 diverse scenes): fast smoke-check preset covering all protocols.

**Metrics & anti-cheat instrumentation:**
- **Control:** analytic forward-flow direction (`flow_cos`, RAFT zero-noise suppressed), signed multiplicatively symmetric gain (`flow_gain_score`), commanded-axis purity (`axis_purity`), reversal latency (`switch_latency_frames`).
- **Memory:** revisit DINOv2 / SSIM / LPIPS and probe permanence (`permanence_dino`), all scored **relative to a negative-pair floor** (`*_norm`) with **over-rotation pose filtering** (`revisit_floor_source` / `revisit_floor_excluded_overrot`), plus flow-estimated-pose revisit (`revisit_dino_est_pose`) to separate gain error from true scene hallucination.
- **Stability:** standstill motion (`null_motion_px`), feature drift slope (`drift_slope_per_s`), chunk-boundary seam jump (`chunk_boundary_dino_jump`), plus surfaced `rollout_dino_auc`, `drift_loop{1,2,3}_dino`, and `recon_dino/ssim`.
- **Causality:** action-vs-null separation (`cf_action_sep`), left-vs-right mutual separation (`cf_lr_sep`), optical-flow direction verification (`cf_dir_score`), and no-op branch drift (`cf_null_drift`).
- **4-Pillar Composite:** `World Score = Control^0.30 × Memory^0.30 × Stability^0.20 × Causality^0.20` (case-weighted across active protocols; v0.2 `Ctrl×Mem = sqrt(Control × Memory)` is reported alongside for continuity).
- **Integrity & Cost:** every run carries an aggregate `frame_integrity` verdict (`PASS` / `FLAGGED` / `UNVERIFIED`, gated by `--strict-integrity` and `worldloop verify`) and duration-normalized timing `s/vid-s` (`1 / realtime_factor`) alongside peak VRAM.

## Quick start

```bash
pip install -e .
python scripts/fetch_panos.py --out data/panos --n 24      # 24 CC0 panoramas

# Generate case sets (--preset v0.3 | v0.3-ood | mini)
python -m worldloop.cli gen-cases --preset v0.3            # 110 Core cases -> cases_v03/
python -m worldloop.cli gen-cases --preset v0.3-ood        # 24 OOD cases   -> cases_v03_ood/
python -m worldloop.cli gen-cases --mini                   # ~20-case WorldLoop-Mini -> cases_mini/

# Pre-calibrate camera turn gain against analytic optical flow (2s smoke check)
python -m worldloop.cli calibrate --oracle-check --out scratch/cal_smoke

# Run & score (supports --mini and multi-GPU --shard k/N)
python -m worldloop.cli run   --model oracle --cases cases/cases.json --out results/oracle_sim
python -m worldloop.cli score --results results/oracle_sim --cases cases/cases.json
python -m worldloop.cli run   --model yume   --cases cases/cases.json --out results/yume_5b --shard 1/4
python -m worldloop.cli score --results results/yume_5b --cases cases/cases.json

# Verify submission integrity & schema
python -m worldloop.cli verify results/yume_5b --cases cases/cases.json --require-meta

# Build Markdown + strict RFC 8259 JSON leaderboard (with --strict-integrity gate & 95% CIs)
python -m worldloop.cli report \
    --results results/oracle_sim results/static results/wan_t2v results/yume_5b \
    --strict-integrity --out docs/RESULTS_leaderboard.md --json-out results/leaderboard_v03.json

# Generate standalone HTML diagnostic report + side-by-side comparison GIFs & MP4s
python -m worldloop.cli viz showcase \
    --results Oracle=results/oracle_sim Static=results/static Yume-5B=results/yume_5b Wan2.1-T2V=results/wan_t2v \
    --cases cases/cases.json --out-dir results/viz --report-name diagnostic_report_core.html
```

**Docker & CI:**
```bash
# Reproducible CPU or CUDA container
docker build -t worldloop:cpu .
docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 -t worldloop:cu124 .
docker run --rm worldloop:cpu --help
```
CPU unit tests and CLI smoke checks run automatically on Python 3.10 / 3.11 via `.github/workflows/ci.yml` (`pytest -v tests/`).

## Visual Diagnostics (`worldloop viz`)

`worldloop viz` ships zero-CDN, single-file interactive HTML diagnostic reports and synchronized multi-model comparison GIF/MP4 videos:

- `worldloop viz report` — standalone offline HTML checkup (dark/light toggle, 4-pillar scorecards with `Integrity` badges, sortable leaderboard, inline SVG radar / protocol bars / gain overshoot / memory floor illusion / multi-loop decay charts, auto-selected "Smoking Gun" filmstrip cards, and expandable per-case explorer).
- `worldloop viz compare` — synchronized side-by-side multi-model GIF / MP4 with broadcast HUD overlays (live commanded action vector, phase progress bar, per-panel status badge & metrics strip).
- `worldloop viz showcase` — one-command pack that auto-selects the highest-contrast failure per protocol, renders comparison GIFs & MP4s, and links them directly into the HTML diagnostic report.

## Adding a model

Any model with a `step(action) -> frames` loop can be evaluated:

```python
from worldloop.adapters.base import ClosedLoopModel

class MyModel(ClosedLoopModel):
    name = "my_model"
    native_fps = 16.0
    min_chunk_seconds = 2.0

    def reset(self, image, prompt="", seed=0): ...
    def step(self, action, seconds): ...   # returns BGR frames at native_fps
```

Chunk size stays inside the adapter, so a 0.5 s-chunk streaming model and a 4 s-chunk
offline model are compared on the same timeline. See `docs/PROTOCOL.md` for the full
spec and `worldloop/adapters/` for reference implementations (`oracle` analytic
renderer, `static` frozen baseline, `yume` keyboard-driven world model,
`matrix_game_space` trajectory-conditioned Space adapter, and `wan_t2v` negative
control).

## Results

See [`docs/RESULTS.md`](docs/RESULTS.md) for the full v0.3 analysis,
[`docs/RESULTS_leaderboard.md`](docs/RESULTS_leaderboard.md) +
[`results/leaderboard_v03.json`](results/leaderboard_v03.json) for machine-generated tables,
and [`docs/PORTFOLIO_zh.md`](docs/PORTFOLIO_zh.md) for a Chinese write-up.

The figure below is the same `loop360` case played by four systems: four frames out
of a 6 s, 360° turn. A world model has to end where it started — the analytic
renderer does (`revisit_ssim = 0.99`), the 5 B interactive model does not, the
text-to-video model leaves the scene entirely, and the frozen baseline never moves.

![oracle loop360](docs/figures/sheet_loop360.png)

Headline numbers (v0.3 scoring & 4-pillar `World Score` on the locked **25/25 Core** and **15/15 OOD** sets; 1× RTX 5060 Ti 16 GB; brackets show 95% stratified percentile bootstrap CIs over 2,000 draws; every run verified `Integrity: PASS`):

### Core (`25/25` cases across all 4 systems)

| model | Integrity | Control | Memory | Stability | Causality | Ctrl×Mem (v0.2) | **World Score** | s/vid-s |
|---|---|---|---|---|---|---|---|---|
| `oracle_sim` (analytic) | PASS | 96.4 [96.0, 96.5] | 98.7 [98.5, 98.8] | 92.3 [87.5, 97.6] | 100.0 [82.1, 100.0] | 97.5 | **96.9** [92.6, 98.0] | 0.73 |
| `yume_5b` (interactive WM) | PASS | 75.5 [72.2, 78.6] | 6.4 [3.4, 9.4] | 26.0 [23.7, 28.1] | 22.3 [8.1, 24.9] | 22.0 | **22.8** [16.6, 25.7] | 89.46 |
| `static` (frozen frame) | PASS | 0.1 [0.1, 0.1] | 98.7 [98.5, 98.8] | 99.9 [99.9, 99.9] | 0.0 [0.0, 0.0] | 3.3 | **0.0** [0.0, 0.0] | 0.002 |
| `wan_t2v` (1.3B, no actions) | PASS | 24.2 [20.1, 27.9] | 5.0 [3.3, 6.5] | 41.3 [32.9, 51.6] | 0.0 [0.0, 0.0] | 11.0 | **0.0** [0.0, 0.0] | 36.81 |

### Out-of-Distribution (`15/15` held-out cases across all 4 systems)

| model | Integrity | Control | Memory | Stability | Causality | Ctrl×Mem (v0.2) | **World Score** | s/vid-s |
|---|---|---|---|---|---|---|---|---|
| `oracle_sim_ood` | PASS | 96.5 [96.5, 96.6] | 98.0 [97.4, 98.5] | 94.1 [83.7, 98.9] | 100.0 | 97.3 | **97.2** [94.9, 98.1] | 0.73 |
| `yume_5b_ood` | PASS | 72.1 [67.9, 76.8] | 6.6 [3.2, 10.3] | 30.0 [28.9, 31.1] | 48.1 | 21.8 | **27.3** [21.9, 31.2] | 90.65 |
| `static_ood` | PASS | 0.2 [0.1, 0.3] | 98.0 [97.4, 98.5] | 99.9 [99.9, 99.9] | 0.0 | 4.5 | **0.0** [0.0, 0.0] | 0.002 |
| `wan_t2v_ood` | PASS | 18.7 [16.5, 20.6] | 4.6 [2.8, 6.3] | 16.7 [4.7, 51.4] | 0.0 | 9.3 | **0.0** [0.0, 0.0] | 35.62 |

Key takeaways:
- **Sandwich calibration closes degenerate shortcuts:** suppressing RAFT zero-noise collapsed `static`'s v0.2 `Ctrl×Mem` from 23.7 → 3.3, and the 4-pillar `World Score` drops **both** `static` and action-blind `wan_t2v` to **0.0** while keeping `oracle_sim` at **96.9 / 97.2**.
- **Direction is solved, gain is scene-dependent:** `yume_5b` follows commanded direction closely (`flow_cos = 0.959` Core / `0.856` OOD), yet its `loop360` integrated yaw spans **271°–759°** (mean 499° vs 360° commanded; `flow_gain_score = 0.692`).
- **One 360° loop erases the world — even after removing gain error:** `yume_5b`'s raw revisit DINO (`0.331`) sits *below* its own negative-pair floor (`0.374`, normalized `0.049`, Memory **6.4**), and evaluating at its flow-integrated pose (`revisit_dino_est_pose = 0.324` Core / `0.261` OOD vs Oracle `0.993`) proves the scene genuinely hallucinated rather than merely stopping at the wrong angle.
- **Standstill hallucination & multi-loop decay:** commanded to hold still (`null_action`), `yume_5b` drifts **42.13 px/frame** on Core (15.94 OOD; up to +363° phantom rotation on `small_empty_room_2`), and over 3 consecutive 360° loops (18 s `drift`), revisit DINO decays **0.366 → 0.269 → 0.227** (Oracle: `0.999 → 0.999 → 0.999`).
- **Exporter integrity is gated:** `frame_integrity` checks every rollout for silent frame replay during active motion; all reported runs above verify `PASS` (`0` rewound frames).

## Repository layout

```
worldloop/
  pano.py          equirect → perspective rendering + analytic GT flow
  actions.py       chunk-level action language → per-frame pose timeline
  cases.py         protocol definitions, v0.3 presets, and WorldLoop-Mini selector
  runner.py        closed-loop rollout + deterministic --shard k/N slicing
  calibrate.py     camera-gain pre-calibration CLI (worldloop calibrate)
  verify.py        third-party submission integrity & schema verifier (worldloop verify)
  metrics/         batched pinned-RAFT flow, DINOv2, revisit/floor/est-pose, seams, counterfactuals
  adapters/        oracle, static, yume (keyboard WM), matrix_game_space (pose), wan_t2v
  report.py        case-weighted 4-pillar leaderboard, bootstrap CIs, multi-seed & JSON export
  viz/             zero-CDN HTML diagnostic reports & side-by-side comparison GIF/MP4 generator
docs/PROTOCOL.md   v0.3 evaluation spec
docs/DATASET.md    24-scene panorama bank & case-set card
docs/RESULTS.md    v0.3 analysis (machine tables in docs/RESULTS_leaderboard.md)
docs/HANDOFF.md    benchmark roadmap & phase status
Dockerfile         reproducible CPU / CUDA container
.github/workflows/ GitHub Actions CPU unit-test & CLI smoke CI
```

## Limitations

Rotation-only camera motion (3-DoF Track-A; no translation ⇒ no parallax or contact
physics yet — 6-DoF 3DGS Track-B is planned for Phase 2), 720p at 8 fps, one static
panorama per case, and gradient-salient image regions rather than segmented object
instances. Current learned-model runs cover all 25/25 Core + 15/15 OOD locked v0.2
cases at single `seed=42` on one 16 GB consumer GPU (`cases_v03` 110+24 multi-model,
multi-seed runs require cloud A100/H100 compute). Details in `docs/PROTOCOL.md` §7.

## License

Code: Apache-2.0. Panoramas: CC0 (Poly Haven).
