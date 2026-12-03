"""Closed-loop rollout runner."""

from __future__ import annotations

import json
import pathlib
import time

import cv2
import numpy as np

from .adapters.base import ClosedLoopModel


def _resample(frames: list[np.ndarray], n: int) -> list[np.ndarray]:
    if not frames:
        raise RuntimeError("adapter returned no frames")
    if len(frames) == n:
        return frames
    if len(frames) == 1:
        return [frames[0]] * n
    idx = np.linspace(0, len(frames) - 1, n)
    idx = np.clip(np.round(idx).astype(int), 0, len(frames) - 1)
    return [frames[i] for i in idx]


def load_cases(path: str | pathlib.Path) -> dict:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def parse_shard(spec: str) -> tuple[int, int]:
    """Parse a 1-indexed shard specification ``k/N`` (e.g. ``1/4`` .. ``4/4``)."""
    raw = str(spec).strip()
    parts = raw.split("/")
    if len(parts) != 2:
        raise ValueError(f"invalid --shard {spec!r}; expected 1-indexed 'k/N' (e.g. '1/4')")
    try:
        k = int(parts[0].strip())
        n = int(parts[1].strip())
    except ValueError as exc:
        raise ValueError(f"invalid --shard {spec!r}; expected integers 'k/N'") from exc
    if n < 1 or k < 1 or k > n:
        raise ValueError(f"invalid --shard {spec!r}; require 1 <= k <= N and N >= 1")
    return k, n


def slice_shard(cases: list[dict], shard: str | None) -> list[dict]:
    """Deterministically partition cases sorted by ``case_id`` into ``N`` balanced contiguous shards.

    Shard index ``k`` is 1-indexed (``1/N`` .. ``N/N``). The union of all ``N`` shards
    is an exact disjoint cover of ``cases``.
    """
    if not shard:
        return list(cases)
    k, n = parse_shard(shard)
    ordered = sorted(cases, key=lambda c: str(c.get("case_id", "")))
    total = len(ordered)
    base, rem = divmod(total, n)
    idx = k - 1
    start = idx * base + min(idx, rem)
    end = start + base + (1 if idx < rem else 0)
    return ordered[start:end]


def run_case(
    model: ClosedLoopModel,
    case: dict,
    start_image: np.ndarray,
    out_dir: str | pathlib.Path,
    prompt: str = "",
    seed: int = 0,
) -> dict:
    case_id = case["case_id"]
    fps = float(case["fps"])
    cdir = pathlib.Path(out_dir) / case_id
    fdir = cdir / "frames"
    fdir.mkdir(parents=True, exist_ok=True)

    model.records.clear()
    t0 = time.perf_counter()
    model.reset(start_image, prompt=prompt, seed=seed)
    if hasattr(model, "set_pose"):
        model.set_pose(float(case["start_yaw"]), float(case["start_pitch"]))
    if hasattr(model, "set_fov") and "fov" in case:
        model.set_fov(float(case["fov"]))
    # pose-conditioned models want the whole trajectory up front
    if hasattr(model, "plan"):
        model.plan(case["segments"], fps)

    frames: list[np.ndarray] = []
    for seg in case["segments"]:
        seconds = float(seg["seconds"])
        got = model.step(seg["action"], seconds)
        target_n = max(1, int(round(seconds * fps)))
        frames.extend(_resample(got, target_n))

    if not frames:
        raise RuntimeError("rollout produced no frames")

    wall = time.perf_counter() - t0
    for i, fr in enumerate(frames):
        cv2.imwrite(str(fdir / f"{i:04d}.jpg"), fr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(cdir / "rollout.mp4"), fourcc, fps, (w, h))
    for fr in frames:
        vw.write(fr)
    vw.release()
    cv2.imwrite(str(cdir / "start.png"), start_image)

    video_seconds = float(len(frames) / fps) if fps > 0 else 0.0
    cost = model.cost_summary() or {}
    if video_seconds > 0.0:
        cost.setdefault("total_video_s", video_seconds)
        cost.setdefault("total_latency_s", float(wall))
        if cost.get("s_per_video_s") is None:
            cost["s_per_video_s"] = float(wall / video_seconds)
        if cost.get("realtime_factor") is None:
            cost["realtime_factor"] = float(video_seconds / max(wall, 1e-6))

    meta = {
        "case_id": case_id,
        "protocol": case["protocol"],
        "model": model.name,
        "n_frames": len(frames),
        "fps": fps,
        "video_seconds": video_seconds,
        "segments": case["segments"],
        "prompt": prompt,
        "seed": seed,
        "wall_seconds": wall,
        "s_per_video_s": float(wall / video_seconds) if video_seconds > 0.0 else None,
        "cost": cost,
        "intentional_freeze": bool(getattr(model, "intentional_freeze", False)),
    }
    if hasattr(model, "meta") and callable(model.meta):
        meta["adapter"] = model.meta()
    (cdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    model.close()
    return meta
