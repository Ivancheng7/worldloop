"""Evaluation case construction.

A *case* is a controlled world-playback script on a photo-real panorama:

  start pose  ->  conditioned first frame  ->  a sequence of chunk-level actions

Every case ships with its exact pose timeline, so any generated frame can be
compared against the analytically correct camera motion, and any return-to-start
frame can be compared against the frame the model itself produced at that pose
earlier in the rollout.
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass, asdict, field

import numpy as np

from . import actions as A
from .pano import PanoCamera, load_pano, render, pixel_to_lonlat

DEG = math.pi / 180.0


@dataclass
class Probe:
    """A salient image region that should survive a look-away."""

    lon: float  # world direction of the probe centre (radians)
    lat: float
    size: int  # patch side in pixels at the reference resolution
    ref_px: float
    ref_py: float


@dataclass
class Case:
    case_id: str
    protocol: str
    pano: str
    start_yaw: float
    start_pitch: float
    fov: float
    width: int
    height: int
    fps: float
    segments: list[dict]
    probes: list[dict] = field(default_factory=list)
    tags: dict = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return sum(max(1, int(round(float(s["seconds"]) * self.fps))) for s in self.segments)

    def segment_list(self) -> list[A.Segment]:
        return A.from_dicts(self.segments)

    def timeline(self) -> A.PoseTimeline:
        return A.compile_timeline(self.segment_list(), self.fps, self.start_yaw, self.start_pitch)

    def to_dict(self) -> dict:
        return asdict(self)


def _salient_probes(start_img: np.ndarray, cam: PanoCamera, k: int = 3, size: int = 96, seed: int = 0) -> list[Probe]:
    """Pick high-gradient, spatially spread probes in the first frame."""
    import cv2

    gray = cv2.cvtColor(start_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 6)

    H, W = gray.shape
    eff_size = min(size, max(16, min(H, W) // 3))
    margin = eff_size
    cand = []
    step = max(4, min(16, eff_size // 4))
    for y in range(margin, H - margin, step):
        for x in range(margin, W - margin, step):
            cand.append((mag[y, x], x, y))
    cand.sort(reverse=True)

    chosen: list[tuple[int, int]] = []
    min_dist = eff_size * 1.6
    for _, x, y in cand:
        if all((x - cx) ** 2 + (y - cy) ** 2 > min_dist**2 for cx, cy in chosen):
            chosen.append((x, y))
        if len(chosen) >= k:
            break

    probes = []
    for x, y in chosen:
        lon, lat = pixel_to_lonlat(cam, x, y)
        probes.append(Probe(lon=lon, lat=lat, size=eff_size, ref_px=float(x), ref_py=float(y)))
    return probes


PROTOCOLS: dict[str, list[A.Segment]] = {
    # every segment is a multiple of 2 s: that is the native chunk of the models we
    # evaluate, so no adapter is ever forced to generate a partial chunk
    "loop360": [
        A.Segment("turn_right", 2.0, "loop"),
        A.Segment("turn_right", 2.0, "loop"),
        A.Segment("turn_right", 2.0, "revisit"),
    ],
    # look 90 deg away, hold, come back to the exact start view
    "look_away": [
        A.Segment("turn_right", 2.0, "depart"),
        A.Segment("noop", 2.0, "occluded"),
        A.Segment("turn_left", 2.0, "revisit"),
    ],
    # long occlusion: probes are off-screen for 4 s
    "occlusion": [
        A.Segment("turn_right", 2.0, "depart"),
        A.Segment("noop", 2.0, "occluded"),
        A.Segment("turn_left", 2.0, "revisit"),
    ],
    # nothing happens: a world model should keep the scene stable
    "null_action": [A.Segment("noop", 4.0, "static")],
    # vertical pitch up 60 deg (30 deg/s * 2 s) and return to horizon
    "pitch_ud": [
        A.Segment("pitch_up", 2.0, "depart"),
        A.Segment("pitch_down", 2.0, "revisit"),
    ],
    # vertical pitch occlusion: look 60 deg up, hold 2 s, return to horizon
    "pitch_occlusion": [
        A.Segment("pitch_up", 2.0, "depart"),
        A.Segment("noop", 2.0, "occluded"),
        A.Segment("pitch_down", 2.0, "revisit"),
    ],
    # long horizon drift: three full loops, 18 s
    "drift": [A.Segment("turn_right", 18.0, "loop")],
}

# counterfactual pairs share a start frame, a 2 s no-op prefix, and only then diverge
COUNTERFACTUAL = {
    "cf_left": [
        A.Segment("noop", 2.0, "pre"),
        A.Segment("turn_left", 2.0, "intervention"),
        A.Segment("turn_right", 2.0, "return"),
    ],
    "cf_right": [
        A.Segment("noop", 2.0, "pre"),
        A.Segment("turn_right", 2.0, "intervention"),
        A.Segment("turn_left", 2.0, "return"),
    ],
    "cf_null": [
        A.Segment("noop", 2.0, "pre"),
        A.Segment("noop", 2.0, "intervention"),
        A.Segment("noop", 2.0, "return"),
    ],
}


def _posix_path(p: str | pathlib.Path) -> str:
    """Normalize a file path to forward-slash POSIX notation for cross-platform JSON manifests."""
    return pathlib.Path(p).as_posix().replace("\\", "/")


def select_mini_panos(panos: list[dict], target_scenes: int = 4) -> list[dict]:
    """Deterministically choose a balanced indoor/outdoor subset of panoramas for WorldLoop-Mini.

    Prioritizes half indoor / half outdoor scenes (e.g. 2 indoor + 2 outdoor for 4 scenes)
    and prefers scenes with ``counterfactual``/``drift`` recommendations when available.
    """
    if not panos or target_scenes <= 0:
        return []
    k = min(int(target_scenes), len(panos))

    def _pref_key(item: tuple[int, dict]) -> tuple[int, int, int]:
        idx, p = item
        recs = set(p.get("recommended_protocols") or []) if isinstance(p, dict) else set()
        has_both = 0 if ("drift" in recs and "counterfactual" in recs) else 1
        has_cf = 0 if "counterfactual" in recs else 1
        return (has_both, has_cf, idx)

    indoor = [(i, p) for i, p in enumerate(panos) if isinstance(p, dict) and p.get("environment") == "indoor"]
    outdoor = [(i, p) for i, p in enumerate(panos) if isinstance(p, dict) and p.get("environment") == "outdoor"]
    if indoor and outdoor:
        indoor_sorted = sorted(indoor, key=_pref_key)
        outdoor_sorted = sorted(outdoor, key=_pref_key)
        n_in = min(len(indoor_sorted), (k + 1) // 2)
        n_out = min(len(outdoor_sorted), k - n_in)
        if n_in + n_out < k:
            n_in = min(len(indoor_sorted), k - n_out)
        chosen_idx = [i for i, _ in indoor_sorted[:n_in]] + [i for i, _ in outdoor_sorted[:n_out]]
        chosen_set = set(chosen_idx)
        for i in range(len(panos)):
            if len(chosen_idx) >= k:
                break
            if i not in chosen_set:
                chosen_idx.append(i)
                chosen_set.add(i)
        # Preserve deterministic ordering: interleave indoor/outdoor or sort by manifest order
        return [panos[i] for i in sorted(chosen_idx[:k])]

    pos = np.linspace(0, len(panos) - 1, k)
    chosen = sorted({int(round(x)) for x in pos})
    for i in range(len(panos)):
        if len(chosen) >= k:
            break
        if i not in chosen:
            chosen.append(i)
    return [panos[i] for i in sorted(chosen[:k])]


def select_mini_cases(cases: list[dict], target_scenes: int = 4) -> list[dict]:
    """Select a deterministic ~20-case WorldLoop-Mini subset from an existing case manifest.

    Balances indoor and outdoor scenes (when ``tags.environment`` is present), includes all
    core per-scene protocols (``loop360``, ``occlusion``, ``pitch_ud``, ``null_action``, etc.)
    for the chosen scenes, plus 1 ``drift`` case and 1 intact ``counterfactual`` triplet.
    """
    if not cases:
        return []
    by_slug: dict[str, list[dict]] = {}
    slug_order: list[str] = []
    for c in cases:
        slug = str((c.get("tags") or {}).get("pano_slug") or str(c.get("case_id", "")).split("__")[0])
        if slug not in by_slug:
            by_slug[slug] = []
            slug_order.append(slug)
        by_slug[slug].append(c)

    # Summarize scene descriptors so select_mini_panos can balance indoor/outdoor + drift/cf availability
    scene_descs: list[dict] = []
    for slug in slug_order:
        scases = by_slug[slug]
        env = next(((c.get("tags") or {}).get("environment") for c in scases if (c.get("tags") or {}).get("environment")), None)
        protos = {c.get("protocol") for c in scases}
        recs = []
        if "drift" in protos:
            recs.append("drift")
        if "counterfactual" in protos:
            recs.append("counterfactual")
        scene_descs.append({"slug": slug, "environment": env, "recommended_protocols": recs})

    chosen_descs = select_mini_panos(scene_descs, target_scenes=target_scenes)
    chosen_slugs = [d["slug"] for d in chosen_descs]

    selected: list[dict] = []
    drift_added = False
    cf_added = False

    # 1. All standard non-drift, non-CF protocols on the chosen scenes
    for slug in chosen_slugs:
        for c in by_slug[slug]:
            if c.get("protocol") not in ("drift", "counterfactual"):
                selected.append(c)

    # 2. One drift case (prefer a chosen scene, else first available in manifest)
    for slug in chosen_slugs + [s for s in slug_order if s not in chosen_slugs]:
        drifts = [c for c in by_slug[slug] if c.get("protocol") == "drift"]
        if drifts:
            selected.append(drifts[0])
            drift_added = True
            break

    # 3. One complete counterfactual group (prefer a chosen scene, else first available)
    for slug in chosen_slugs + [s for s in slug_order if s not in chosen_slugs]:
        cfs = [c for c in by_slug[slug] if c.get("protocol") == "counterfactual"]
        if cfs:
            # Keep the first intact CF group on this scene
            first_group = (cfs[0].get("tags") or {}).get("group")
            if first_group:
                group_members = [c for c in cfs if (c.get("tags") or {}).get("group") == first_group]
            else:
                group_members = cfs
            selected.extend(group_members)
            cf_added = True
            break

    _ = (drift_added, cf_added)
    return selected


def build_case(
    case_id: str,
    protocol: str,
    pano_path: str,
    segments: list[A.Segment],
    start_yaw: float = 0.0,
    start_pitch: float = 0.0,
    fov_deg: float = 70.0,
    width: int = 1280,
    height: int = 720,
    fps: float = 8.0,
    tags: dict | None = None,
) -> tuple[Case, np.ndarray]:
    pano = load_pano(pano_path)
    cam = PanoCamera(yaw=start_yaw, pitch=start_pitch, fov=fov_deg * DEG, width=width, height=height)
    img = render(pano, cam)
    probes = _salient_probes(img, cam)
    case = Case(
        case_id=case_id,
        protocol=protocol,
        pano=_posix_path(pano_path),
        start_yaw=start_yaw,
        start_pitch=start_pitch,
        fov=float(DEG * fov_deg),
        width=width,
        height=height,
        fps=fps,
        segments=A.to_dicts(segments),
        probes=[asdict(p) for p in probes],
        tags=tags or {},
    )
    return case, img


def _pano_tags(p, slug: str, extra: dict | None = None) -> dict:
    tags: dict = {"pano_slug": slug}
    if isinstance(p, dict):
        for key in ("split", "environment", "setting"):
            if p.get(key) is not None:
                tags[key] = p[key]
    if extra:
        tags.update(extra)
    return tags


def build_case_set(
    panos: list[dict],
    out_dir: str | pathlib.Path,
    protocols: list[str] | None = None,
    counterfactual_scenes: int = 2,
    drift_scenes: int = 1,
    width: int = 1280,
    height: int = 720,
    fps: float = 8.0,
    drift_indices: list[int] | None = None,
    cf_indices: list[int] | None = None,
) -> dict:
    """Render every start frame and write ``cases.json``."""
    import cv2

    out = pathlib.Path(out_dir)
    (out / "start").mkdir(parents=True, exist_ok=True)
    if protocols is None:
        protocols = ["loop360", "occlusion", "null_action"]
    for proto in protocols:
        if proto not in PROTOCOLS:
            raise ValueError(f"unknown protocol {proto!r}; known: {sorted(PROTOCOLS)}")

    cases: list[dict] = []
    meta_panos = []
    for i, p in enumerate(panos):
        path = _posix_path(p["path"] if isinstance(p, dict) else str(p))
        slug = pathlib.Path(path).stem
        # deterministically vary the starting heading per scene, always at eye level
        start_yaw = (i * 47.0 % 360.0) * DEG
        entry: dict = {"slug": slug, "path": path, "start_yaw": start_yaw}
        if isinstance(p, dict):
            for key in ("split", "environment", "setting"):
                if p.get(key) is not None:
                    entry[key] = p[key]
        meta_panos.append(entry)

        for proto in protocols:
            cid = f"{slug}__{proto}"
            case, img = build_case(
                cid,
                proto,
                path,
                PROTOCOLS[proto],
                start_yaw=start_yaw,
                fps=fps,
                width=width,
                height=height,
                tags=_pano_tags(p, slug),
            )
            cv2.imwrite(str(out / "start" / f"{cid}.png"), img)
            cases.append(case.to_dict())

    # long-horizon drift is expensive, so only on selected scenes
    d_idx = (
        [i for i in drift_indices if 0 <= i < len(panos)]
        if drift_indices is not None
        else list(range(min(max(0, drift_scenes), len(panos))))
    )
    for i in d_idx:
        p = panos[i]
        path = _posix_path(p["path"] if isinstance(p, dict) else str(p))
        slug = pathlib.Path(path).stem
        start_yaw = (i * 47.0 % 360.0) * DEG
        cid = f"{slug}__drift"
        case, img = build_case(
            cid,
            "drift",
            path,
            PROTOCOLS["drift"],
            start_yaw=start_yaw,
            fps=fps,
            width=width,
            height=height,
            tags=_pano_tags(p, slug),
        )
        cv2.imwrite(str(out / "start" / f"{cid}.png"), img)
        cases.append(case.to_dict())

    # counterfactual triplets on selected scenes: same start, divergent action
    c_idx = (
        [i for i in cf_indices if 0 <= i < len(panos)]
        if cf_indices is not None
        else list(range(min(max(0, counterfactual_scenes), len(panos))))
    )
    for i in c_idx:
        p = panos[i]
        path = _posix_path(p["path"] if isinstance(p, dict) else str(p))
        slug = pathlib.Path(path).stem
        start_yaw = (i * 47.0 % 360.0) * DEG
        for name, segs in COUNTERFACTUAL.items():
            cid = f"{slug}__{name}"
            case, img = build_case(
                cid,
                "counterfactual",
                path,
                segs,
                start_yaw=start_yaw,
                fps=fps,
                width=width,
                height=height,
                tags=_pano_tags(p, slug, {"group": f"{slug}__cf"}),
            )
            cv2.imwrite(str(out / "start" / f"{cid}.png"), img)
            cases.append(case.to_dict())

    manifest = {
        "version": "0.3.0",
        "width": width,
        "height": height,
        "fps": fps,
        "n_cases": len(cases),
        "panos": meta_panos,
        "cases": cases,
    }
    (out / "cases.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
