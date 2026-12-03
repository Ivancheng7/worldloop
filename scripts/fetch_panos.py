"""Download CC0 indoor/outdoor equirectangular panoramas from Poly Haven.

Poly Haven serves every asset as HDRI (.hdr/.exr) plus a tonemapped JPG.
We use the tonemapped JPG (already display-referred, 8-bit) so no tonemapping
code is needed, then downscale to a fixed 2:1 equirect size for reproducibility.

Usage:
    python scripts/fetch_panos.py --out data/panos --n 24
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import urllib.request

import cv2

API_ASSETS = "https://api.polyhaven.com/assets?t=hdris&c={cat}"
API_FILES = "https://api.polyhaven.com/files/{slug}"

# Curated scene bank:
# - Indices 0..5: original WorldLoop v0.2 core scenes (keep order intact)
# - Indices 6..9: original WorldLoop v0.2 OOD scenes (keep order intact)
# - Indices 10..19: WorldLoop v0.3 core expansion (high vertical + 360 asymmetry)
# - Indices 20..23: WorldLoop v0.3 OOD expansion (bridge, canopy forest, night urban)
SCENE_METADATA: dict[str, dict] = {
    # --- v0.2 core (6) ---
    "abandoned_bakery": {
        "split": "core",
        "environment": "indoor",
        "setting": "abandoned_industrial",
        "lighting": "mixed",
        "recommended_protocols": ["loop360", "occlusion", "null_action", "counterfactual", "drift"],
    },
    "empty_warehouse_01": {
        "split": "core",
        "environment": "indoor",
        "setting": "warehouse",
        "lighting": "mixed",
        "recommended_protocols": ["loop360", "occlusion", "null_action", "counterfactual"],
    },
    "small_empty_room_1": {
        "split": "core",
        "environment": "indoor",
        "setting": "office_room",
        "lighting": "daylight",
        "recommended_protocols": ["loop360", "occlusion", "null_action"],
    },
    "small_empty_room_2": {
        "split": "core",
        "environment": "indoor",
        "setting": "office_room",
        "lighting": "artificial",
        "recommended_protocols": ["loop360", "occlusion", "null_action"],
    },
    "brown_photostudio_02": {
        "split": "core",
        "environment": "indoor",
        "setting": "studio_loft",
        "lighting": "mixed",
        "recommended_protocols": ["loop360", "occlusion", "null_action"],
    },
    "studio_small_03": {
        "split": "core",
        "environment": "indoor",
        "setting": "photo_studio",
        "lighting": "artificial",
        "recommended_protocols": ["loop360", "occlusion", "null_action"],
    },
    # --- v0.2 OOD (4) ---
    "hotel_room": {
        "split": "ood",
        "environment": "indoor",
        "setting": "hotel_bedroom",
        "lighting": "mixed",
        "recommended_protocols": ["loop360", "occlusion", "null_action", "counterfactual"],
    },
    "lebombo": {
        "split": "ood",
        "environment": "indoor",
        "setting": "modern_house",
        "lighting": "mixed",
        "recommended_protocols": ["loop360", "occlusion", "null_action"],
    },
    "venice_sunset": {
        "split": "ood",
        "environment": "outdoor",
        "setting": "waterfront_town",
        "lighting": "sunset",
        "recommended_protocols": ["loop360", "occlusion", "null_action"],
    },
    "modern_buildings": {
        "split": "ood",
        "environment": "outdoor",
        "setting": "urban_riverside",
        "lighting": "sunset",
        "recommended_protocols": ["loop360", "occlusion", "null_action"],
    },
    # --- v0.3 core expansion (10) ---
    "subway_entrance": {
        "split": "v03_core",
        "environment": "indoor",
        "setting": "corridor_transit",
        "lighting": "artificial",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "counterfactual", "drift"],
    },
    "leadenhall_market": {
        "split": "v03_core",
        "environment": "indoor",
        "setting": "victorian_arcade_hall",
        "lighting": "mixed",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "counterfactual", "drift"],
    },
    "small_cathedral": {
        "split": "v03_core",
        "environment": "indoor",
        "setting": "cathedral_church",
        "lighting": "mixed",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "drift"],
    },
    "hall_of_mammals": {
        "split": "v03_core",
        "environment": "indoor",
        "setting": "natural_history_museum",
        "lighting": "artificial",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "counterfactual", "drift"],
    },
    "carpentry_shop_02": {
        "split": "v03_core",
        "environment": "indoor",
        "setting": "woodworking_workshop",
        "lighting": "mixed",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "counterfactual", "drift"],
    },
    "parking_garage": {
        "split": "v03_core",
        "environment": "indoor",
        "setting": "underground_garage",
        "lighting": "artificial",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "counterfactual"],
    },
    "warm_restaurant": {
        "split": "v03_core",
        "environment": "indoor",
        "setting": "restaurant_dining_hall",
        "lighting": "mixed",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "counterfactual", "drift"],
    },
    "kiara_interior": {
        "split": "v03_core",
        "environment": "indoor",
        "setting": "kitchen_lounge",
        "lighting": "daylight",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "counterfactual"],
    },
    "braustuble_alley": {
        "split": "v03_core",
        "environment": "outdoor",
        "setting": "historic_urban_alley",
        "lighting": "daylight",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "counterfactual", "drift"],
    },
    "quattro_canti": {
        "split": "v03_core",
        "environment": "outdoor",
        "setting": "baroque_urban_plaza",
        "lighting": "daylight",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "counterfactual"],
    },
    # --- v0.3 OOD expansion (4) ---
    "san_giuseppe_bridge": {
        "split": "v03_ood",
        "environment": "outdoor",
        "setting": "canal_bridge",
        "lighting": "daylight",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "counterfactual"],
    },
    "epping_forest_01": {
        "split": "v03_ood",
        "environment": "outdoor",
        "setting": "forest_canopy_pond",
        "lighting": "daylight",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "counterfactual", "drift"],
    },
    "shanghai_bund": {
        "split": "v03_ood",
        "environment": "outdoor",
        "setting": "night_urban_skyline",
        "lighting": "night",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "drift"],
    },
    "cobblestone_street_night": {
        "split": "v03_ood",
        "environment": "outdoor",
        "setting": "night_cobblestone_street",
        "lighting": "night",
        "recommended_protocols": ["loop360", "occlusion", "pitch", "counterfactual"],
    },
}

FALLBACK: list[str] = list(SCENE_METADATA.keys())

CATEGORIES = ["indoor", "urban", "outdoor"]

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
TONEMAPPED_URL = "https://dl.polyhaven.org/file/ph-assets/HDRIs/extra/Tonemapped%20JPG/{slug}.jpg"


def _open(url: str, timeout: int = 120):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    return urllib.request.urlopen(req, timeout=timeout)


def get_json(url: str):
    with _open(url, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def discover(limit: int = 200) -> list[str]:
    """Return candidate slugs ordered by category preference."""
    seen, ordered = set(), []
    for cat in CATEGORIES:
        try:
            assets = get_json(API_ASSETS.format(cat=cat))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] category {cat} failed: {e}", file=sys.stderr)
            continue
        for slug in assets:
            if slug in seen:
                continue
            seen.add(slug)
            ordered.append(slug)
    return ordered[:limit]


def tonemapped_url(slug: str) -> str | None:
    try:
        files = get_json(API_FILES.format(slug=slug))
        tm = files.get("tonemapped") or {}
        if tm.get("url"):
            return tm["url"]
    except Exception:
        pass
    return TONEMAPPED_URL.format(slug=slug)


def download(url: str, dst: pathlib.Path, *, force: bool = False) -> bool:
    if not force and dst.exists() and dst.stat().st_size > 0:
        return True
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        # curl is present on Windows 10+, macOS and most Linux images and is the most
        # reliable path through corporate proxies / TLS interception.
        if shutil.which("curl"):
            r = subprocess.run(
                ["curl", "-sSL", "--fail", "-m", "600", "-A", UA, "-o", str(tmp), url],
                capture_output=True,
            )
            if r.returncode != 0:
                raise RuntimeError(r.stderr.decode("utf-8", "ignore")[:300])
        else:
            with _open(url, timeout=300) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f, length=1 << 20)
        tmp.replace(dst)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[warn] download failed {url}: {e}", file=sys.stderr)
        if tmp.exists():
            tmp.unlink()
        return False


def _build_entry(slug: str, dst: pathlib.Path, w: int, h: int, source: str) -> dict:
    entry: dict = {
        "slug": slug,
        "path": dst.as_posix(),
        "w": w,
        "h": h,
        "source": source,
    }
    meta = SCENE_METADATA.get(slug)
    if meta:
        entry.update(meta)
    entry["license"] = "CC0"
    return entry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/panos")
    ap.add_argument("--n", type=int, default=len(FALLBACK), help="number of panoramas to fetch")
    ap.add_argument("--width", type=int, default=4096, help="equirect width after downscale")
    ap.add_argument("--discover", action="store_true", help="query the API for additional candidates")
    ap.add_argument("--force", action="store_true", help="re-download and re-encode existing files")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "panos.json"

    existing_sources: dict[str, str] = {}
    if meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            for item in old.get("panoramas", []):
                if item.get("slug") and item.get("source"):
                    existing_sources[item["slug"]] = item["source"]
        except Exception:
            pass

    candidates = discover() if args.discover else []
    ordered = FALLBACK + [c for c in candidates if c not in set(FALLBACK)]

    manifest = []
    for slug in ordered:
        if len(manifest) >= args.n:
            break
        dst = out / f"{slug}.jpg"
        if not args.force and dst.exists() and dst.stat().st_size > 0:
            img = cv2.imread(str(dst))
            if img is not None:
                h, w = img.shape[:2]
                src = existing_sources.get(slug) or TONEMAPPED_URL.format(slug=slug)
                manifest.append(_build_entry(slug, dst, w, h, src))
                print(f"[skip] {slug} {w}x{h} (already present)")
                continue
        url = tonemapped_url(slug)
        if not url:
            continue
        if not download(url, dst, force=args.force):
            continue
        img = cv2.imread(str(dst))
        if img is None:
            print(f"[warn] unreadable {dst}", file=sys.stderr)
            dst.unlink(missing_ok=True)
            continue
        h, w = img.shape[:2]
        if h == 0 or abs((w / h) - 2.0) > 0.02:
            print(f"[warn] {slug} non-2:1 aspect ratio ({w}x{h}); skipping", file=sys.stderr)
            dst.unlink(missing_ok=True)
            continue
        # 2:1 equirect, downscale to keep the eval set small and deterministic
        target_w, target_h = args.width, args.width // 2
        if w != target_w or h != target_h:
            img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
            tmp_jpg = dst.with_name(f".{dst.stem}.resized.jpg")
            ok = cv2.imwrite(str(tmp_jpg), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                tmp_jpg.unlink(missing_ok=True)
                print(f"[warn] failed writing resized {dst}", file=sys.stderr)
                continue
            tmp_jpg.replace(dst)
        manifest.append(_build_entry(slug, dst, img.shape[1], img.shape[0], url))
        print(f"[ok] {slug} {img.shape[1]}x{img.shape[0]}")

    meta_path.write_text(json.dumps({"panoramas": manifest}, indent=2) + "\n", encoding="utf-8")
    print(f"[done] {len(manifest)} panoramas -> {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
