# WorldLoop Case Sets v0.3 — dataset card

## What it is

Reproducible closed-loop evaluation case sets for interactive world models built from
a **24-scene CC0 panorama bank** (`data/panos/panos.json`). Each case ships with:

* one `1280×720` start frame rendered from a 4096×2048 CC0 equirectangular panorama,
* a chunk-level action script (yaw/pitch commands in 2 s multiples; durations 4 s–18 s),
* an exact analytic pose timeline and per-frame ground-truth optical flow,
* three salient probe regions (world directions) for object permanence,
* scene metadata tags (`pano_slug`, `split`, `environment`, `setting`).

No model output is included: the case set is the deterministic *input* to the benchmark.

## Case Sets Overview

WorldLoop v0.3 preserves the locked v0.2 manifests (`cases/`, `cases_ood/`) untouched
and introduces expanded **v0.3** manifests with 20 core scenes, vertical pitch control
(`pitch_ud`), expanded long-horizon `drift`, and 8 counterfactual groups for tight
stratified bootstrap confidence intervals.

### v0.3 Core Set (`cases_v03/cases.json` — 20 scenes, 110 cases)

| protocol | n | duration | purpose |
|---|---|---|---|
| `loop360` | 20 | 6 s | full 360° yaw loop, revisit start view |
| `occlusion` | 20 | 6 s | 120° look-away (probes off-screen 4 s) |
| `pitch_ud` | 20 | 4 s | 60° vertical pitch up & down revisit + pitch switch latency |
| `null_action` | 20 | 4 s | static world, motion & drift floor |
| `drift` | 6 | 18 s | three consecutive 360° loops across diverse indoor/outdoor scenes |
| `counterfactual` | 24 (8 groups × 3 branches) | 6 s | left / right / no-op from shared 2 s prefix |
| **total** | **110** | **652 s of video** | |

### v0.3 Holdout OOD Set (`cases_v03_ood/cases.json` — 4 scenes, 24 cases)

| protocol | n | duration | purpose |
|---|---|---|---|
| `loop360` | 4 | 6 s | full 360° yaw loop on new outdoor/night/foliage OOD scenes |
| `occlusion` | 4 | 6 s | 120° look-away |
| `pitch_ud` | 4 | 4 s | 60° vertical pitch up & down |
| `null_action` | 4 | 4 s | static world motion floor |
| `drift` | 2 | 18 s | long-horizon drift on forest & night skyline |
| `counterfactual` | 6 (2 groups × 3 branches) | 6 s | daylight canal bridge & night street triplets |
| **total** | **24** | **152 s of video** | |

### Legacy v0.2 Locked Sets (preserved unchanged)

* `cases/cases.json`: 6 scenes, **25 cases** (6 `loop360`, 6 `occlusion`, 6 `null_action`, 1 `drift`, 2×3 `counterfactual`).
* `cases_ood/cases.json`: 4 scenes, **15 cases** (4 `loop360`, 4 `occlusion`, 4 `null_action`, 1×3 `counterfactual`, 0 `drift`).

## 24-Scene Panorama Bank (`data/panos/panos.json`)

All 24 panoramas are CC0 from [Poly Haven](https://polyhaven.com), downscaled to `4096×2048`:

* **Original Core (6 indoor, `split: "core"`):** `abandoned_bakery`, `empty_warehouse_01`,
  `small_empty_room_1`, `small_empty_room_2`, `brown_photostudio_02`, `studio_small_03`
* **Original OOD (2 indoor + 2 outdoor, `split: "ood"`):** `hotel_room`, `lebombo`,
  `venice_sunset`, `modern_buildings`
* **v0.3 Core Expansion (8 indoor + 2 outdoor, `split: "v03_core"`):** `subway_entrance`,
  `leadenhall_market`, `small_cathedral`, `hall_of_mammals`, `carpentry_shop_02`,
  `parking_garage`, `warm_restaurant`, `kiara_interior`, `braustuble_alley`, `quattro_canti`
* **v0.3 Holdout OOD (4 outdoor daylight/foliage/night, `split: "v03_ood"`):**
  `san_giuseppe_bridge`, `epping_forest_01`, `shanghai_bund`, `cobblestone_street_night`

`cases_v03` uses all 20 scenes from `core` + `ood` + `v03_core` (16 indoor, 4 outdoor),
and `cases_v03_ood` holds out the 4 `v03_ood` scenes (canal bridge, forest canopy, night
urban skyline, night cobblestone street). The start heading of scene `i` is
`i × 47° mod 360°` at eye level (`start_pitch = 0`).

## Files

```
cases_v03/
  cases.json            # version "0.3.0": segments, poses, probes, tags
  start/<case_id>.png   # conditioned first frames (1280x720)
cases_v03_ood/
  cases.json
  start/<case_id>.png
```

## Regenerating

```bash
# v0.3 expanded core (20 scenes, 110 cases -> cases_v03/)
python -m worldloop.cli gen-cases --preset v0.3

# v0.3 holdout OOD (4 scenes, 24 cases -> cases_v03_ood/)
python -m worldloop.cli gen-cases --preset v0.3-ood

# Legacy v0.2 default (6 scenes, 25 cases -> cases/)
python -m worldloop.cli gen-cases --n-panos 6 --out cases \
    --protocols loop360 occlusion null_action --cf-scenes 2 --drift-scenes 1
```

Generation is deterministic: same panoramas + same code ⇒ identical `cases.json` and
start frames.

## Licence

Panoramas are CC0 (Poly Haven). Start frames and scripts are derived works released
under CC0. Code: Apache-2.0.

## Known issues

* `small_empty_room_1` resolves to a low-texture wall in some headings; probe selection
  still finds gradient edges, and v0.3's 20-scene average dilutes single-scene variance.
* Rotation-only motion: no translation, no object physics.
* 8 fps timeline; 16 fps models are resampled cleanly onto the case grid.
