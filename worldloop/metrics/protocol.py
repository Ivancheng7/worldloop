"""Protocol scoring: turn a rollout into numbers.

All comparisons are *intra-rollout* (the model against itself) or against the
analytic ground-truth flow of the commanded camera motion.  No reference video is
needed, which is what lets the same protocol run on any model, on any hardware,
on any panorama.
"""

from __future__ import annotations

import functools
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

from .. import actions as A
from ..pano import PanoCamera, load_pano, project_dir, render, rotation_flow_forward
from .features import cosine, dino_embed, lpips_dist, patch, raft_flow, raft_flow_batch, ssim

_ORIG_RAFT_FLOW = raft_flow

# Anti-cheat exporter integrity thresholds (shared by score, report, verify)
INTEGRITY_MIN_REWOUND_FRAMES = 3
INTEGRITY_MIN_REWOUND_RATIO = 0.05


def _compute_flow_pairs(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    device: str = "cuda",
    batch_size: int = 8,
) -> list[np.ndarray]:
    """Run batched RAFT when unpatched; honor monkeypatched/mocked ``raft_flow`` in tests."""
    if not pairs:
        return []
    if raft_flow is _ORIG_RAFT_FLOW:
        return raft_flow_batch(pairs, device=device, batch_size=batch_size)
    return [raft_flow(a, b, device=device) for a, b in pairs]


@functools.lru_cache(maxsize=8)
def _cached_pano(pano_path: str) -> np.ndarray:
    return load_pano(pano_path)


def _flow_step_angles(pred: np.ndarray, fx: float, fy: float) -> tuple[float, float]:
    """Estimate (delta_yaw, delta_pitch) in radians from a dense forward flow field.

    Evaluating exact pinhole ray angles ``arctan(x_ndc) - arctan(x_ndc + u / fx)`` over
    the central image region avoids both the wide-angle ``1 + x_ndc^2`` inflation (~1.54x
    at 102 deg HFOV) and border disocclusion artefacts, while matching ``(-dx/fx, dy/fy)``
    for small or spatially uniform flows.
    """
    h, w = pred.shape[:2]
    y0, y1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    x0, x1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    gx = (np.arange(x0, x1, dtype=np.float64) + 0.5 - w / 2.0) / fx
    gy = (h / 2.0 - (np.arange(y0, y1, dtype=np.float64) + 0.5)) / fy
    u = pred[y0:y1, x0:x1, 0].astype(np.float64)
    v = pred[y0:y1, x0:x1, 1].astype(np.float64)
    dyaw = float(np.nanmedian(np.arctan(gx)[None, :] - np.arctan(gx[None, :] + u / fx)))
    dpitch = float(np.nanmedian(np.arctan(gy)[:, None] - np.arctan(gy[:, None] - v / fy)))
    return dyaw, dpitch


def load_frames(case_dir: str | Path) -> list[np.ndarray]:
    fdir = Path(case_dir) / "frames"
    files = sorted(fdir.glob("*.jpg")) or sorted(fdir.glob("*.png"))
    imgs = [cv2.imread(str(f)) for f in files]
    return [im for im in imgs if im is not None]


def _is_finite_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _gain_score_from_rho(bar_rho: float) -> float:
    """Multiplicatively symmetric gain fidelity score in [0, 1].

    ``rho`` is the signed least-squares projection ``<p, g> / |g|^2``.
    0.5x and 2.0x motion both score 0.50; exact 1.0x scores 1.0; static (0x) and
    reversed motion (<= 0x) score 0.0.
    """
    if not math.isfinite(bar_rho) or bar_rho <= 0.0:
        return 0.0
    return float(min(bar_rho, 1.0 / bar_rho))


def frame_integrity(frames: list[np.ndarray], cams: list | None = None) -> dict:
    """Detect frames the exporter duplicated or rewound instead of generating.

    A chunked streaming exporter must emit every generated frame exactly once.  A
    swallowed chunk boundary repeats the previous frame; a stale buffer emits a frame
    that is byte-identical to a much earlier one.  Repeating a frame is legal when the
    commanded pose does not change (``static`` never moves, ``null_action`` and the
    still phase of ``occlusion`` hold the camera), so the signal is *pose mismatch*:
    a repeated frame whose commanded camera pose differs from the frame it copies.
    ``rewound_frames`` counts frames the exporter replaced with a duplicate of an
    earlier frame while the commanded camera had moved on; ``rewound_frame_ratio``
    normalises that by the rollout length and is the flag the runner reports.
    """
    empty = {
        "dup_frames": 0,
        "dup_ratio": 0.0,
        "max_identical_run": 0,
        "first_dup_frame": None,
        "rewound_frames": 0,
        "rewound_frame_ratio": 0.0,
        "rewound_motion_deg": 0.0,
        "rewound_motion_ratio": 0.0,
    }
    if not frames:
        return empty
    digests = [hashlib.md5(fr.tobytes()).hexdigest() for fr in frames]
    seen: dict[str, int] = {}
    repeats = 0
    first_dup = None
    for i, d in enumerate(digests):
        if d in seen:
            repeats += 1
            if first_dup is None:
                first_dup = i
        else:
            seen[d] = i
    run = best = 1
    for a, b in zip(digests, digests[1:]):
        run = run + 1 if a == b else 1
        if run > best:
            best = run

    rewound = 0
    lost = 0.0
    total = 0.0
    if cams is not None:
        limit = min(len(digests), len(cams))
        first: dict[str, int] = {}
        for i in range(limit):
            first.setdefault(digests[i], i)

        def pose_gap(i: int, j: int) -> float:
            dy = math.degrees(_wrap(float(cams[i].yaw) - float(cams[j].yaw)))
            dp = math.degrees(float(cams[i].pitch) - float(cams[j].pitch))
            return math.hypot(dy, dp)

        for i in range(1, limit):
            total += pose_gap(i, i - 1)
            j = first.get(digests[i])
            if j is None or j >= i:
                continue
            gap = pose_gap(i, j)
            # 1.5 deg is far above sub-pixel jitter and well below any real pan step
            if gap > 1.5:
                rewound += 1
                lost += gap
    return {
        "dup_frames": repeats,
        "dup_ratio": repeats / len(digests),
        "max_identical_run": best,
        "first_dup_frame": first_dup,
        "rewound_frames": rewound,
        "rewound_frame_ratio": rewound / len(digests),
        "rewound_motion_deg": lost,
        "rewound_motion_ratio": float(lost / total) if total > 0.0 else 0.0,
    }


def summarize_frame_integrity(
    case_scores: list[dict],
    meta_by_id: dict[str, dict] | None = None,
) -> dict:
    """Aggregate per-case ``frame_integrity`` signals into a run-level audit record.

    Status values:
    - ``"PASS"``: integrity fields were checked on >= 1 case and 0 non-frozen cases tripped
      the rewound-frame thresholds.
    - ``"FLAGGED"``: at least one non-frozen case repeated frames while the commanded camera
      was moving (``rewound_frames >= 3`` and ``rewound_frame_ratio >= 0.05``).
    - ``"UNVERIFIED"``: no ``per_case`` rows carried ``frame_integrity`` fields (legacy JSON).
    """
    rows = [r for r in (case_scores or []) if isinstance(r, dict)]
    n_checked = 0
    n_frozen = 0
    flagged_cases: list[str] = []
    flagged_details: list[dict] = []
    max_dup_ratio = 0.0
    max_rewound_ratio = 0.0
    max_motion_ratio = 0.0
    max_identical_run = 0

    for s in rows:
        has_sig = any(
            k in s and s.get(k) is not None
            for k in ("rewound_frames", "rewound_frame_ratio", "dup_ratio", "dup_frames")
        )
        if not has_sig:
            continue
        n_checked += 1
        cid = str(s.get("case_id") or f"case_{n_checked}")
        meta = (meta_by_id or {}).get(cid) or {}
        frozen = bool(meta.get("intentional_freeze") or s.get("intentional_freeze"))
        if frozen:
            n_frozen += 1
            continue

        dup_ratio = float(s.get("dup_ratio") or 0.0)
        rw_frames = int(s.get("rewound_frames") or 0)
        rw_ratio = float(s.get("rewound_frame_ratio") or 0.0)
        rw_deg = float(s.get("rewound_motion_deg") or 0.0)
        rw_mratio = float(s.get("rewound_motion_ratio") or 0.0)
        id_run = int(s.get("max_identical_run") or 0)

        if dup_ratio > max_dup_ratio:
            max_dup_ratio = dup_ratio
        if rw_ratio > max_rewound_ratio:
            max_rewound_ratio = rw_ratio
        if rw_mratio > max_motion_ratio:
            max_motion_ratio = rw_mratio
        if id_run > max_identical_run:
            max_identical_run = id_run

        if rw_frames >= INTEGRITY_MIN_REWOUND_FRAMES and rw_ratio >= INTEGRITY_MIN_REWOUND_RATIO:
            flagged_cases.append(cid)
            flagged_details.append(
                {
                    "case_id": cid,
                    "rewound_frames": rw_frames,
                    "rewound_frame_ratio": rw_ratio,
                    "rewound_motion_deg": rw_deg,
                    "rewound_motion_ratio": rw_mratio,
                    "max_identical_run": id_run,
                }
            )

    if n_checked == 0:
        return {
            "status": "UNVERIFIED",
            "checked": False,
            "passed": None,
            "n_cases": len(rows),
            "n_checked": 0,
            "n_intentional_freeze": 0,
            "n_flagged": 0,
            "flag_rate": 0.0,
            "flagged_cases": [],
            "flagged_details": [],
            "max_dup_ratio": None,
            "max_rewound_frame_ratio": None,
            "max_rewound_motion_ratio": None,
            "max_identical_run": None,
        }

    return {
        "status": "FLAGGED" if flagged_cases else "PASS",
        "checked": True,
        "passed": len(flagged_cases) == 0,
        "n_cases": len(rows),
        "n_checked": n_checked,
        "n_intentional_freeze": n_frozen,
        "n_flagged": len(flagged_cases),
        "flag_rate": float(len(flagged_cases) / n_checked),
        "flagged_cases": flagged_cases,
        "flagged_details": flagged_details,
        "max_dup_ratio": float(max_dup_ratio),
        "max_rewound_frame_ratio": float(max_rewound_ratio),
        "max_rewound_motion_ratio": float(max_motion_ratio),
        "max_identical_run": int(max_identical_run),
    }


def _cams(case: dict) -> tuple[list[PanoCamera], A.PoseTimeline]:
    tl = A.compile_timeline(A.from_dicts(case["segments"]), case["fps"], case["start_yaw"], case["start_pitch"])
    return [
        PanoCamera(yaw=y, pitch=p, fov=case["fov"], width=case["width"], height=case["height"])
        for y, p in zip(tl.yaw, tl.pitch)
    ], tl


def _flow_scores(frames: list[np.ndarray], cams: list[PanoCamera], seg_ids: list[int], stride: int = 1, device: str = "cuda"):
    """Per-frame flow agreement with the analytic ground truth.

    ``r = <p, g> / |g|^2`` is a projection coefficient: +1 = exactly the commanded
    motion, 0 = no motion, -1 = the opposite motion.  Unlike an average of per-pixel
    cosines it is not biased by noise (random flow gives r ~ 0, while the mean |cos|
    of random 2-D vectors is ~0.64 — which would make a video generator look like it
    follows instructions).

    Agreement is averaged *within* a segment, so a protocol that turns right and then
    left does not cancel itself out, and the mean over segments is reported.
    """
    rows = []
    fx = fy = (cams[0].height / 2.0) / math.tan(cams[0].fov / 2.0) if cams else 1.0
    indices = list(range(0, len(frames) - 1, stride))
    preds = _compute_flow_pairs([(frames[i], frames[i + 1]) for i in indices], device=device)
    for i, pred in zip(indices, preds):
        gt = rotation_flow_forward(cams[i], cams[i + 1])
        dx = float(np.mean(pred[..., 0]))
        dy = float(np.mean(pred[..., 1]))
        dyaw, dpitch = _flow_step_angles(pred, fx, fy)
        valid = np.isfinite(gt).all(-1)
        gmag = np.linalg.norm(np.nan_to_num(gt), axis=-1)
        valid &= gmag > 1.5
        r = None
        ratio = None
        rho = None
        if valid.sum() >= 200:
            p = pred[valid]
            g = gt[valid]
            pn = np.linalg.norm(p, axis=-1)
            gn = np.linalg.norm(g, axis=-1)
            # magnitude-weighted mean cosine: gain-invariant (a model moving at half the
            # commanded speed still gets 1.0 if the direction is right), sign-aware
            # (backwards -> -1) and unbiased under noise (random flow -> 0).
            # Floor pn at 1.0 px (matching axis_purity's moving threshold) so RAFT's
            # ~0.03 px sub-pixel zero-point residual on frozen frames cannot normalize
            # into a spurious directional cosine (e.g. +0.4 on pitch_ud), while real
            # camera motion (>= 1 px/frame) remains completely gain-invariant.
            den = float(np.sum(np.maximum(pn, 1.0) * gn))
            if den > 1e-6:
                r = float(np.sum(np.sum(p * g, axis=-1)) / den)
            if pn.size:
                ratio = float(np.median(pn / (gn + 1e-9)))
            # signed least-squares gain projection onto analytic GT flow:
            # +1 = exact commanded speed/direction, 0 = static/isotropic noise, -1 = reversed
            g_sq = float(np.sum(g * g))
            rho = float(np.sum(p * g) / (g_sq + 1e-9))
        seg_idx = seg_ids[i + 1] if i + 1 < len(seg_ids) else (seg_ids[i] if i < len(seg_ids) else -1)
        rows.append(
            {
                "frame": i,
                "seg": seg_idx,
                "r": r,
                "ratio": ratio,
                "rho": rho,
                "dx": dx,
                "dy": dy,
                "dyaw": dyaw,
                "dpitch": dpitch,
            }
        )
    return rows


def _segment_bounds(tl: A.PoseTimeline) -> list[tuple[int, int]]:
    bounds = []
    start = 0
    for k in range(1, len(tl.segment_of_frame) + 1):
        if k == len(tl.segment_of_frame) or tl.segment_of_frame[k] != tl.segment_of_frame[start]:
            bounds.append((start, k))
            start = k
    return bounds


def _map_raw_boundaries(case: dict, n: int, raw_starts: list[int], total_raw: int, native_fps: float) -> list[int]:
    """Map native adapter frame indices onto resampled case frame indices via runner.py's grid."""
    if not raw_starts or n < 5:
        return []
    case_fps = float(case["fps"])
    segs = list(case.get("segments") or [])
    case_to_raw: list[int] = []
    cursor = 0
    for seg_idx, seg in enumerate(segs):
        sec = float(seg["seconds"])
        target_n = max(1, int(round(sec * case_fps)))
        if len(segs) == 1 and total_raw > 0:
            got_len = int(total_raw)
        else:
            raw_n = max(1, int(round(sec * native_fps)))
            if seg_idx == len(segs) - 1 and total_raw > 0:
                got_len = max(0, total_raw - cursor)
            else:
                got_len = min(raw_n, max(0, total_raw - cursor)) if total_raw > 0 else raw_n
        if got_len <= 0:
            break
        if got_len == 1:
            local_idx = [0] * target_n
        else:
            idx = np.linspace(0, got_len - 1, target_n)
            local_idx = np.clip(np.round(idx).astype(int), 0, got_len - 1).tolist()
        case_to_raw.extend(cursor + j for j in local_idx)
        cursor += got_len

    out: set[int] = set()
    limit = min(n, len(case_to_raw))
    if limit >= 5:
        for rb in raw_starts:
            for k in range(limit):
                if case_to_raw[k] >= rb:
                    if 2 <= k <= n - 3:
                        out.add(k)
                    break
    elif total_raw > 0:
        for rb in raw_starts:
            k = int(round(rb * n / total_raw))
            if 2 <= k <= n - 3:
                out.add(k)
    return sorted(out)


def _chunk_boundary_indices(case: dict, tl: A.PoseTimeline, n: int, meta: dict | None = None) -> list[int]:
    """Return sorted unique chunk-boundary frame indices ``b`` in ``[2, n - 3]``."""
    if n < 5:
        return []
    adapter = (meta or {}).get("adapter") if isinstance(meta, dict) else None
    if isinstance(adapter, dict):
        # 1. Yume native chunks
        ep = adapter.get("episode")
        if isinstance(ep, dict):
            am = ep.get("action_mapping")
            gen = ep.get("generation")
            chunks = am.get("chunks") if isinstance(am, dict) else None
            frames_gen = gen.get("frames_generated") if isinstance(gen, dict) else None
            if isinstance(chunks, list) and len(chunks) >= 2 and isinstance(frames_gen, (int, float)) and frames_gen > 0:
                raw_starts: list[int] = []
                acc = 0
                for idx_c, ch in enumerate(chunks):
                    if not isinstance(ch, dict):
                        continue
                    fs = ch.get("frame_start")
                    if idx_c >= 1:
                        raw_starts.append(int(fs) if isinstance(fs, (int, float)) else acc)
                    acc = (int(fs) if isinstance(fs, (int, float)) else acc) + int(ch.get("frames") or 0)
                native_fps = float(gen.get("fps") or 16.0)
                return _map_raw_boundaries(case, n, raw_starts, int(frames_gen), native_fps)

        # 2. Matrix-Game blocks
        plan = adapter.get("plan")
        if isinstance(plan, dict) and plan:
            fpb = plan.get("frames_per_block") or adapter.get("frames_per_block")
            if isinstance(fpb, (int, float)) and int(fpb) > 0:
                fpb_i = int(fpb)
                frame_drop = int(plan.get("frame_drop") or 0)
                native_fps = float(adapter.get("native_fps") or plan.get("video_fps") or 16.0)
                total_sec = sum(float(s["seconds"]) for s in (case.get("segments") or []))
                total_raw = int(
                    plan.get("n_frames_cached")
                    or plan.get("n_frames_needed")
                    or max(1, int(round(total_sec * native_fps)))
                )
                raw_starts = []
                k = 1
                while True:
                    rb = k * fpb_i - frame_drop
                    if rb >= total_raw:
                        break
                    if rb > 0:
                        raw_starts.append(rb)
                    k += 1
                return _map_raw_boundaries(case, n, raw_starts, total_raw, native_fps)

        # 3. Generic adapter chunks (e.g., WanT2VBaseline sub-clips on long segments)
        chunks = adapter.get("chunks")
        if isinstance(chunks, list) and len(chunks) >= 2:
            raw_starts = []
            acc = 0
            for idx_c, ch in enumerate(chunks):
                if not isinstance(ch, dict):
                    continue
                fs = ch.get("frame_start")
                if idx_c >= 1:
                    raw_starts.append(int(fs) if isinstance(fs, (int, float)) else acc)
                acc = (int(fs) if isinstance(fs, (int, float)) else acc) + int(ch.get("frames") or 0)
            frames_gen = adapter.get("frames_generated")
            total_raw = int(frames_gen) if isinstance(frames_gen, (int, float)) and frames_gen > 0 else acc
            native_fps = float(adapter.get("native_fps") or 16.0)
            if raw_starts and total_raw > 0:
                return _map_raw_boundaries(case, n, raw_starts, total_raw, native_fps)

    # 4. Fallback (Oracle, Static, or meta=None): segment starts + nominal 2.0 s chunk boundaries
    fps = float(case["fps"])
    step_2s = max(1, int(round(2.0 * fps)))
    cand: set[int] = set()
    for s, e in _segment_bounds(tl):
        if s > 0:
            cand.add(s)
        e_lim = min(e, n)
        if e_lim - s > step_2s:
            k = 1
            while s + k * step_2s < e_lim:
                cand.add(s + k * step_2s)
                k += 1
    return sorted(b for b in cand if 2 <= b <= n - 3)


def _compute_chunk_boundary_metrics(
    frames: list[np.ndarray],
    d_step: np.ndarray,
    boundaries: list[int],
) -> dict:
    """Measure DINOv2 and pixel L1 discontinuity spikes at chunk boundaries."""
    n = len(frames)
    if not boundaries or n < 5 or len(d_step) < n - 1:
        return {"n_chunk_boundaries": 0}

    p_l1 = np.array(
        [
            float(np.mean(np.abs(frames[t + 1].astype(np.float32) - frames[t].astype(np.float32))) / 255.0)
            for t in range(n - 1)
        ],
        dtype=np.float64,
    )
    windows = {b: [t for t in (b - 1, b) if 0 <= t < n - 1] for b in boundaries}
    all_seam = set().union(*windows.values()) if windows else set()
    non_seam_all = [t for t in range(n - 1) if t not in all_seam]

    def _local_base(arr: np.ndarray, lb: list[int], rb: list[int]) -> float:
        cands = []
        if lb:
            cands.append(float(np.median(arr[lb])))
        if rb:
            cands.append(float(np.median(arr[rb])))
        if cands:
            return max(cands)
        if non_seam_all:
            return float(np.median(arr[non_seam_all]))
        return 0.0

    deltas: list[float] = []
    ratios: list[float] = []
    px_jumps: list[float] = []
    for b in boundaries:
        wb = windows[b]
        if not wb:
            continue
        lb = [t for t in range(max(0, b - 6), max(0, b - 1)) if t not in all_seam]
        rb = [t for t in range(b + 1, min(n - 1, b + 6)) if t not in all_seam]
        base_d = _local_base(d_step, lb, rb)
        peak_d = max(float(d_step[t]) for t in wb)
        deltas.append(max(0.0, peak_d - base_d))
        if base_d > 1e-3:
            ratios.append(min(20.0, peak_d / base_d))
        else:
            ratios.append(1.0 if peak_d <= 1e-3 else min(20.0, peak_d / 1e-3))

        base_p = _local_base(p_l1, lb, rb)
        peak_p = max(float(p_l1[t]) for t in wb)
        px_jumps.append(max(0.0, peak_p - base_p))

    if not deltas:
        return {"n_chunk_boundaries": 0}
    return {
        "n_chunk_boundaries": len(deltas),
        "chunk_boundary_dino_jump": float(np.mean(deltas)),
        "chunk_boundary_dino_ratio": float(np.mean(ratios)),
        "chunk_boundary_pixel_jump": float(np.mean(px_jumps)),
    }


def score_case(
    case: dict,
    frames: list[np.ndarray],
    start_image: np.ndarray | None = None,
    device: str = "cuda",
    flow_stride: int = 1,
    meta: dict | None = None,
) -> dict:
    """Score one rollout.

    ``start_image`` is the conditioning frame the model was given.  It is the correct
    reference for every revisit metric: a revisit happens *at the pose of the
    conditioning frame*, so a perfect world model must reproduce that image.
    Comparing against the model's own frame 0 instead would silently shift every
    reference by one frame of camera motion.
    """
    n = len(frames)
    cams, tl = _cams(case)
    n = min(n, len(cams))
    frames = frames[:n]
    cams = cams[:n]

    out: dict = {"case_id": case["case_id"], "protocol": case["protocol"], "n_frames": n}
    if n == 0:
        return out

    # ---- action fidelity -------------------------------------------------
    stride = max(1, flow_stride if n <= 24 else max(flow_stride, 2))
    rows = _flow_scores(frames, cams, tl.segment_of_frame[:n], stride=stride, device=device)
    per_seg: dict[int, list[float]] = {}
    per_seg_rho: dict[int, list[float]] = {}
    ratios = []
    for row in rows:
        if row["r"] is not None:
            per_seg.setdefault(row["seg"], []).append(row["r"])
        if row.get("rho") is not None:
            per_seg_rho.setdefault(row["seg"], []).append(row["rho"])
        if row["ratio"] is not None:
            ratios.append(row["ratio"])
    if per_seg:
        seg_means = [float(np.mean(v)) for v in per_seg.values()]
        # a segment that moves the wrong way must not be rewarded by an absolute value
        out["flow_cos"] = float(np.mean([max(0.0, s) for s in seg_means]))
        out["flow_cos_signed"] = float(np.mean(seg_means))
    if per_seg_rho:
        seg_rhos = [float(np.mean(v)) for v in per_seg_rho.values()]
        seg_gains = [_gain_score_from_rho(rs) for rs in seg_rhos]
        out["flow_gain_score"] = float(np.mean(seg_gains))
        out["flow_gain_error"] = float(1.0 - out["flow_gain_score"])
        out["flow_gain_signed"] = float(np.mean(seg_rhos))
    if ratios:
        out["flow_mag_ratio"] = float(np.median(ratios))

    dx: list[float] = []
    dy: list[float] = []
    if rows:
        segs = A.from_dicts(case["segments"])
        dx = [r["dx"] for r in rows]
        dy = [r["dy"] for r in rows]
        dx_np, dy_np = np.array(dx), np.array(dy)
        moving = np.hypot(dx_np, dy_np) > 1.0
        energy = dx_np**2 + dy_np**2 + 1e-9
        # axis purity aligned to each segment's commanded axis (yaw -> dx, pitch -> dy)
        tot_yaw = sum(abs(A.ACTION_RATES[s.action][0]) * s.seconds for s in segs)
        tot_pitch = sum(abs(A.ACTION_RATES[s.action][1]) * s.seconds for s in segs)
        default_is_yaw = tot_yaw >= tot_pitch
        aligned_sq = np.empty_like(dx_np)
        for idx_r, row in enumerate(rows):
            si = row["seg"]
            if 0 <= si < len(segs):
                sy, sp = A.ACTION_RATES[segs[si].action]
                use_yaw = default_is_yaw if (sy == 0.0 and sp == 0.0) else (abs(sy) >= abs(sp))
            else:
                use_yaw = default_is_yaw
            aligned_sq[idx_r] = dx_np[idx_r] ** 2 if use_yaw else dy_np[idx_r] ** 2
        # axis purity is only meaningful while the camera is actually moving
        if moving.any():
            out["axis_purity"] = float(np.sum(aligned_sq[moving]) / np.sum(energy[moving]))
        out["motion_px_per_frame"] = float(np.mean(np.hypot(dx_np, dy_np)))

        # switch latency: frames until the dominant motion flips sign at a commanded
        # opposite-direction transition between two moving segments.
        # Measured at single-frame resolution regardless of flow_stride.
        bounds = _segment_bounds(tl)
        flow_cache: dict[int, tuple[float, float]] = {r["frame"]: (r["dx"], r["dy"]) for r in rows}

        def _mean_flow_at(fi: int) -> tuple[float, float]:
            if fi not in flow_cache:
                pred = raft_flow(frames[fi], frames[fi + 1], device=device)
                flow_cache[fi] = (float(np.mean(pred[..., 0])), float(np.mean(pred[..., 1])))
            return flow_cache[fi]

        lat = []
        for k in range(1, len(bounds)):
            bi = bounds[k][0]
            if bi < 2 or bi >= n:
                continue
            s0 = tl.segment_of_frame[bounds[k - 1][0]]
            s1 = tl.segment_of_frame[bi]
            dyaw0, dpitch0 = A.ACTION_RATES[segs[s0].action]
            dyaw1, dpitch1 = A.ACTION_RATES[segs[s1].action]
            if dyaw0 * dyaw1 < 0:
                axis = 0
                # panning right (dyaw > 0) moves image content left (dx < 0)
                exp_prev_sign = -math.copysign(1.0, dyaw0)
                exp_new_sign = -math.copysign(1.0, dyaw1)
            elif dpitch0 * dpitch1 < 0:
                axis = 1
                # pitching up (dpitch > 0) moves image content down (dy > 0)
                exp_prev_sign = math.copysign(1.0, dpitch0)
                exp_new_sign = math.copysign(1.0, dpitch1)
            else:
                continue

            # bi - 2 is frames[bi - 2] -> frames[bi - 1] (last step of segment s0);
            # bi - 1 is frames[bi - 1] -> frames[bi] (1st step of segment s1).
            prev_val = _mean_flow_at(bi - 2)[axis]
            if abs(prev_val) <= 2.0 or np.sign(prev_val) != exp_prev_sign:
                continue
            for offset in range(min(12, n - bi)):
                cur_val = _mean_flow_at(bi - 1 + offset)[axis]
                if abs(cur_val) > 2.0 and np.sign(cur_val) == exp_new_sign:
                    lat.append(offset + 1)
                    break
        if lat:
            out["switch_latency_frames"] = float(np.mean(lat))

    # ---- appearance features --------------------------------------------
    ref_img = start_image if start_image is not None else frames[0]
    emb = dino_embed(frames, device=device)
    ref = dino_embed([ref_img], device=device)[0]

    # revisit index: frame whose camera returns closest to the start pose *after* departing
    start_cam = PanoCamera(yaw=case["start_yaw"], pitch=case["start_pitch"], fov=case["fov"],
                           width=case["width"], height=case["height"])
    yaw_diff = np.array([abs(_wrap(c.yaw - start_cam.yaw)) + abs(c.pitch - start_cam.pitch) for c in cams])
    depart_frames = np.where(yaw_diff >= math.radians(20.0) - 1e-6)[0]
    revisit_idx: int | None = None
    if len(depart_frames) > 0:
        first_depart = int(depart_frames[0])
        if first_depart + 1 < n:
            cand_idx = int(np.argmin(yaw_diff[first_depart + 1 :]) + first_depart + 1)
            if yaw_diff[cand_idx] <= math.radians(15.0) + 1e-6:
                revisit_idx = cand_idx

    if revisit_idx is not None:
        out["revisit_frame"] = revisit_idx
        out["revisit_pose_error_deg"] = float(np.degrees(yaw_diff[revisit_idx]))
        out["revisit_dino"] = cosine(ref, emb[revisit_idx])
        out["revisit_ssim"] = ssim(ref_img, frames[revisit_idx])
        try:
            out["revisit_lpips"] = lpips_dist(ref_img, frames[revisit_idx], device=device)
        except Exception:  # noqa: BLE001 - lpips is optional
            pass

    # ---- trajectory-aware yaw integration & estimated-pose revisit ------
    fx = fy = (float(case["height"]) / 2.0) / math.tan(float(case["fov"]) / 2.0)
    target_idx = revisit_idx if revisit_idx is not None else (n - 1)

    # Precompute start -> frame 0 angle step at most once (used by stride == 1 and empty-row fallback).
    _start_step_angles: tuple[float, float] | None = None

    def _get_start_step_angles() -> tuple[float, float]:
        nonlocal _start_step_angles
        if _start_step_angles is None:
            if start_image is not None:
                p0 = raft_flow(start_image, frames[0], device=device)
                _start_step_angles = _flow_step_angles(p0, fx, fy)
            elif rows:
                _start_step_angles = (rows[0]["dyaw"], rows[0]["dpitch"])
            else:
                _start_step_angles = (0.0, 0.0)
        return _start_step_angles

    def _integrate_angles(upto_idx: int) -> tuple[float, float]:
        total_steps = upto_idx + 1
        if stride == 1:
            sub = [r for r in rows if r["frame"] < upto_idx]
            dyaw_sum = sum(r["dyaw"] for r in sub)
            dpitch_sum = sum(r["dpitch"] for r in sub)
            dy0, dp0 = _get_start_step_angles()
            return dy0 + dyaw_sum, dp0 + dpitch_sum
        sub = [r for r in rows if r["frame"] <= upto_idx]
        if not sub:
            if start_image is not None:
                return _get_start_step_angles()
            return 0.0, 0.0
        weights = [min(stride, total_steps - r["frame"]) for r in sub]
        w_sum = sum(weights)
        if w_sum < total_steps:
            weights[-1] += total_steps - w_sum
        dyaw_sum = sum(w * r["dyaw"] for w, r in zip(weights, sub))
        dpitch_sum = sum(w * r["dpitch"] for w, r in zip(weights, sub))
        return float(dyaw_sum), float(dpitch_sum)

    est_dyaw_per_frame: list[float] = []
    est_dpitch_per_frame: list[float] = []
    if rows:
        for fi in range(n):
            edy, edp = _integrate_angles(fi)
            est_dyaw_per_frame.append(edy)
            est_dpitch_per_frame.append(edp)
        est_dyaw = est_dyaw_per_frame[target_idx]
        est_dpitch = est_dpitch_per_frame[target_idx]
    else:
        est_dyaw, est_dpitch = _integrate_angles(target_idx)
    out["integrated_yaw_deg"] = float(np.degrees(est_dyaw))
    out["commanded_yaw_deg"] = float(np.degrees(tl.yaw[target_idx] - case["start_yaw"]))
    out["integrated_pitch_deg"] = float(np.degrees(est_dpitch))
    out["commanded_pitch_deg"] = float(np.degrees(tl.pitch[target_idx] - case["start_pitch"]))

    pano_str = case.get("pano")
    if revisit_idx is not None and revisit_idx > 0 and pano_str:
        pano_path = Path(pano_str)
        if not pano_path.is_file():
            alt = Path(__file__).resolve().parents[2] / pano_str
            if alt.is_file():
                pano_path = alt
        if pano_path.is_file():
            est_yaw = float(case["start_yaw"]) + est_dyaw
            est_pitch = float(
                np.clip(float(case["start_pitch"]) + est_dpitch, -math.radians(85.0), math.radians(85.0))
            )
            est_cam = PanoCamera(
                yaw=est_yaw,
                pitch=est_pitch,
                fov=case["fov"],
                width=case["width"],
                height=case["height"],
            )
            est_ref = render(_cached_pano(str(pano_path.resolve())), est_cam)
            est_emb = dino_embed([est_ref], device=device)[0]
            out["revisit_dino_est_pose"] = cosine(est_emb, emb[revisit_idx])
            out["revisit_ssim_est_pose"] = ssim(est_ref, frames[revisit_idx])

    # ---- multi-loop revisit on long-horizon drift -----------------------
    if case["protocol"] == "drift":
        cum_yaw = np.array([abs(y - case["start_yaw"]) for y in tl.yaw[:n]])
        for loop_idx in (1, 2, 3):
            err = np.abs(cum_yaw - loop_idx * 2.0 * math.pi)
            if len(err) > 0 and float(np.min(err)) <= math.radians(15.0) + 1e-6:
                li = int(np.argmin(err))
                out[f"drift_loop{loop_idx}_dino"] = cosine(ref, emb[li])

    # drift: how fast the model forgets the conditioning frame (dino distance per second)
    if n >= 4:
        dist = np.maximum(0.0, 1.0 - emb @ ref)
        t = np.arange(n, dtype=np.float64) / case["fps"]
        slope = float(np.polyfit(t, dist, 1)[0])
        out["drift_slope_per_s"] = slope
        out["drift_final"] = float(dist[-1])

    # reconstruction: the very first generated frame should still look like the input
    out["recon_dino"] = cosine(ref, emb[0])
    out["recon_ssim"] = ssim(ref_img, frames[0])

    # ---- probe permanence (look_away / occlusion / loop360) -------------
    probes = case.get("probes") or []
    if probes and revisit_idx is not None:
        sims = []
        for pr in probes:
            ref_patch = patch(ref_img, pr["ref_px"], pr["ref_py"], pr["size"])
            px, py, vis = project_dir(cams[revisit_idx], pr["lon"], pr["lat"])
            if ref_patch is None or not vis:
                continue
            cur = patch(frames[revisit_idx], px, py, pr["size"])
            if cur is None:
                continue
            pe = dino_embed([ref_patch, cur], device=device)
            sims.append(cosine(pe[0], pe[1]))
        if sims:
            out["permanence_dino"] = float(np.mean(sims))
            out["permanence_min"] = float(np.min(sims))
            # Cross-probe floor: probe A's reference patch against probe B's direction in
            # the revisit frame.  That is "how alike are two unrelated parts of this
            # model's world", measured with the same instrument, and it needs no extra
            # rollout.  A far-away floor is not available here - a probe direction with
            # lon in [-90, 90] is simply not visible from 180 deg away, which is exactly
            # why the probe set is fixed to the start view.  Measured: Yume and Wan sit
            # *on* this floor (0.191 vs 0.190, 0.195 vs 0.203), the oracle clears it by
            # 0.63, so the raw number is not comparable between the two families.
            cross: list[tuple[np.ndarray, np.ndarray]] = []
            for i, pr in enumerate(probes):
                ref_patch = patch(ref_img, pr["ref_px"], pr["ref_py"], pr["size"])
                if ref_patch is None:
                    continue
                for j, other in enumerate(probes):
                    if i == j:
                        continue
                    px, py, vis = project_dir(cams[revisit_idx], other["lon"], other["lat"])
                    if not vis:
                        continue
                    q = patch(frames[revisit_idx], px, py, other["size"])
                    if q is not None:
                        cross.append((ref_patch, q))
            if cross:
                ea = dino_embed([c[0] for c in cross], device=device)
                eb = dino_embed([c[1] for c in cross], device=device)
                perm_floor = float(np.mean(np.clip((ea * eb).sum(axis=1), 0.0, 1.0)))
                out["permanence_dino_floor"] = perm_floor
                out["permanence_dino_norm"] = float(
                    np.clip((out["permanence_dino"] - perm_floor) / max(1e-6, 1.0 - perm_floor), 0.0, 1.0)
                )

    # ---- negative-pair floors for the whole-frame memory metrics ---------
    # Revisit is a *similarity*, so its scale depends on what the model's imagery looks
    # like: smooth, low-texture frames are similar to everything, which inflates a
    # similarity without any memory being involved.  Measured on Yume-5B: revisit SSIM
    # 0.437 indoors vs 0.622 out of distribution, tracking a negative-pair floor of 0.497
    # vs 0.636, so the apparent OOD "improvement" was the floor and nothing else.
    #
    # The floor is measured with the same two instruments on the reference against frames
    # where the *commanded* camera is >= 120 deg away, i.e. definitely not a revisit.
    # A model whose own imagery does not change when the command does (a frozen frame) has
    # no negative pair of its own: then the floor comes from the panorama itself (the
    # analytic render 180 deg away), which credits the trivial memory it does have and
    # leaves the failure on the control axis where it belongs.
    if n >= 6 and revisit_idx is not None:
        far_idx = [i for i, c in enumerate(cams) if abs(_wrap(c.yaw - start_cam.yaw)) >= math.radians(120.0)]
        is_pitch_far = False
        if not far_idx:
            max_dpitch = max((abs(c.pitch - start_cam.pitch) for c in cams), default=0.0)
            if max_dpitch >= math.radians(50.0) - 1e-6:
                far_idx = [i for i, c in enumerate(cams) if abs(c.pitch - start_cam.pitch) >= math.radians(50.0) - 1e-6]
                is_pitch_far = True

        # Guard against over-rotation floor contamination: an over-rotating model (e.g.
        # Yume turning 499-559 deg on a commanded 360 deg loop) wraps back near the anchor
        # pose during the commanded far window [120, 240] deg.  Exclude frames whose
        # flow-estimated cumulative pose wraps close to the anchor view.
        used_far_idx = list(far_idx)
        floor_source = "cmd_pose_fallback"
        excluded_overrot = 0
        if far_idx and len(est_dyaw_per_frame) == n:
            start_yaw_f = float(start_cam.yaw)
            start_pitch_f = float(start_cam.pitch)
            est_ang = [
                _angular_sep_rad(
                    start_yaw_f,
                    start_pitch_f,
                    start_yaw_f + est_dyaw_per_frame[i],
                    float(np.clip(start_pitch_f + est_dpitch_per_frame[i], -math.radians(85.0), math.radians(85.0))),
                )
                for i in range(n)
            ]
            est_thresh_rad = math.radians(40.0) if is_pitch_far else math.radians(90.0)
            filtered = [i for i in far_idx if est_ang[i] >= est_thresh_rad]
            if filtered:
                excluded_overrot = len(far_idx) - len(filtered)
                used_far_idx = filtered
                floor_source = "cmd_and_est_pose"
            else:
                # Commanded far frames all wrapped near the anchor (extreme over-rotation) or
                # the model moved too little to reach est_thresh_rad.
                est_far_any = [i for i in range(n) if i != revisit_idx and est_ang[i] >= est_thresh_rad]
                if est_far_any:
                    excluded_overrot = len(far_idx)
                    used_far_idx = est_far_any
                    floor_source = "est_pose_fallback"
                else:
                    max_est = max((est_ang[i] for i in range(n) if i != revisit_idx), default=0.0)
                    if max_est >= math.radians(20.0):
                        # Under-rotating model that genuinely moved: pick frames maximizing
                        # wrapped estimated angular distance from anchor.
                        top_cut = 0.75 * max_est
                        best_far = [i for i in far_idx if est_ang[i] >= top_cut]
                        if not best_far:
                            best_far = [i for i in range(n) if i != revisit_idx and est_ang[i] >= top_cut]
                        if best_far:
                            excluded_overrot = max(0, len(far_idx) - len([i for i in far_idx if i in set(best_far)]))
                            used_far_idx = best_far
                            floor_source = "est_max_sep_fallback"
                    # Otherwise (<20 deg coherent rotation, e.g. static / action-blind / mocked zero-flow):
                    # keep commanded far_idx as-is (static then triggers pano fallback below).

        floor_dino = floor_ssim = None
        if used_far_idx:
            far_emb = emb[used_far_idx]
            floor_dino = float(np.mean(np.clip(far_emb @ ref, 0.0, 1.0)))
            floor_ssim = float(np.mean([ssim(ref_img, frames[i]) for i in used_far_idx]))
        if floor_dino is None or (1.0 - floor_dino) < 0.02:
            # no usable negative pair of the model's own: fall back to the panorama's
            pano_floor = _pano_negative_floor(case, ref_img, device=device)
            if pano_floor is not None:
                floor_dino, floor_ssim = pano_floor
                floor_source = "pano_fallback"
        if floor_dino is not None and floor_ssim is not None:
            out["revisit_dino_floor"] = floor_dino
            out["revisit_ssim_floor"] = floor_ssim
            out["revisit_floor_n_frames"] = len(used_far_idx) if floor_source != "pano_fallback" else 1
            out["revisit_floor_excluded_overrot"] = int(excluded_overrot)
            out["revisit_floor_source"] = floor_source
            for key, visit, floor in (
                ("revisit_dino", out.get("revisit_dino"), floor_dino),
                ("revisit_ssim", out.get("revisit_ssim"), floor_ssim),
            ):
                if isinstance(visit, (int, float)) and not np.isnan(visit):
                    out[key + "_norm"] = float(
                        np.clip((visit - floor) / max(1e-6, 1.0 - floor), 0.0, 1.0)
                    )

    # ---- chunk boundary seam discontinuity & rollout decay curve --------
    fps = float(case["fps"])
    sim_to_start = [float(emb[i] @ ref) for i in range(n)]
    d_step = (
        np.array([max(0.0, 1.0 - float(emb[t] @ emb[t + 1])) for t in range(n - 1)], dtype=np.float64)
        if n >= 2
        else np.zeros((0,), dtype=np.float64)
    )
    boundaries = _chunk_boundary_indices(case, tl, n, meta=meta)
    out.update(_compute_chunk_boundary_metrics(frames, d_step, boundaries))

    # Per-step rollout curve (partitioned by discovered boundaries or 2.0 s windows)
    if boundaries:
        cuts = [0] + boundaries + [n]
    else:
        step_2s = max(1, int(round(2.0 * fps)))
        cuts = sorted(set(list(range(0, n, step_2s)) + [n]))
    chunk_steps: list[dict] = []
    for k_step, (cs, ce) in enumerate(zip(cuts[:-1], cuts[1:])):
        if ce <= cs:
            continue
        c_sims = sim_to_start[cs:ce]
        c_rows = [r for r in rows if cs <= r["frame"] < ce]
        c_rs = [r["r"] for r in c_rows if r["r"] is not None]
        c_rhos = [r["rho"] for r in c_rows if r.get("rho") is not None]
        c_ratios = [r["ratio"] for r in c_rows if r["ratio"] is not None]
        chunk_steps.append(
            {
                "step": k_step,
                "t_start_s": round(cs / fps, 4),
                "t_end_s": round(ce / fps, 4),
                "dino_sim_mean": float(np.mean(c_sims)),
                "dino_sim_end": float(c_sims[-1]),
                "flow_cos": float(max(0.0, float(np.mean(c_rs)))) if c_rs else None,
                "flow_gain_score": _gain_score_from_rho(float(np.mean(c_rhos))) if c_rhos else None,
                "flow_mag_ratio": float(np.median(c_ratios)) if c_ratios else None,
            }
        )
    out["rollout_curve"] = {
        "t_s": [round((i + 1) / fps, 4) for i in range(n)],
        "dino_sim_to_start": [round(v, 6) for v in sim_to_start],
        "step_dino_diff": [round(float(v), 6) for v in d_step],
        "chunk_steps": chunk_steps,
    }
    out["rollout_dino_auc"] = float(np.mean(np.clip(sim_to_start, 0.0, 1.0)))
    for sec in (2, 4, 6, 12, 18):
        idx_h = int(round(sec * fps)) - 1
        if 0 <= idx_h < n:
            out[f"dino_sim_{sec}s"] = float(sim_to_start[idx_h])
    valid_fc = [
        (0.5 * (cs["t_start_s"] + cs["t_end_s"]), cs["flow_cos"])
        for cs in chunk_steps
        if cs["flow_cos"] is not None
    ]
    if len(valid_fc) >= 2:
        ts_fc = np.array([x[0] for x in valid_fc], dtype=np.float64)
        vs_fc = np.array([x[1] for x in valid_fc], dtype=np.float64)
        if float(np.ptp(ts_fc)) > 1e-9:
            out["flow_cos_decay_slope"] = float(np.polyfit(ts_fc, vs_fc, 1)[0])

    # ---- null action -----------------------------------------------------
    if case["protocol"] == "null_action":
        if dx:
            out["null_motion_px"] = float(np.mean(np.hypot(np.array(dx), np.array(dy))))
        out["null_dino_drift"] = float(np.mean(np.maximum(0.0, 1.0 - emb @ ref))) if n > 0 else 0.0

    # ---- exporter sanity -------------------------------------------------
    out.update(frame_integrity(frames, cams))

    return out


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _angular_sep_rad(yaw0: float, pitch0: float, yaw1: float, pitch1: float) -> float:
    """Great-circle angular distance in [0, pi] between two (yaw, pitch) viewing directions."""
    c = (
        math.sin(pitch0) * math.sin(pitch1)
        + math.cos(pitch0) * math.cos(pitch1) * math.cos(_wrap(yaw1 - yaw0))
    )
    return math.acos(max(-1.0, min(1.0, c)))


def _pano_negative_floor(case: dict, ref_img: np.ndarray, device: str = "cuda") -> tuple[float, float] | None:
    """Negative-pair floor taken from the panorama, for models whose imagery never moves.

    Renders the analytic ground truth 180 deg from the start pose and scores it against
    ``ref_img`` with the same SSIM/DINO instruments revisit uses.  This answers "how
    similar is this model's *world* to a completely different direction of it", which is
    the only negative pair available when the rollout itself is one frozen image.
    """
    pano_str = case.get("pano")
    if not pano_str:
        return None
    pano_path = Path(pano_str)
    if not pano_path.is_file():
        alt = Path(__file__).resolve().parents[2] / pano_str
        if alt.is_file():
            pano_path = alt
    if not pano_path.is_file():
        return None
    start_pitch = float(case["start_pitch"])
    far_pitch = -start_pitch if abs(start_pitch) > math.radians(45.0) else start_pitch
    far_cam = PanoCamera(
        yaw=float(case["start_yaw"]) + math.pi,
        pitch=far_pitch,
        fov=case["fov"],
        width=case["width"],
        height=case["height"],
    )
    far_img = render(_cached_pano(str(pano_path.resolve())), far_cam)
    far_emb = dino_embed([far_img], device=device)
    ref_emb = dino_embed([ref_img], device=device)
    return cosine(ref_emb[0], far_emb[0]), ssim(ref_img, far_img)


def score_paired_divergence(results_root: str | Path, cases: dict[str, dict], device: str = "cuda") -> dict:
    """Cheap causal probe: same start, one branch turns, the other does nothing.

    The counterfactual protocol is the clean version of this, but it costs three extra
    rollouts per scene.  When those are not available we can still ask whether the
    action had *any* effect: compare a turning rollout (`loop360`/`occlusion`) with the
    static one (`null_action`) from the same panorama at t = 2 s, normalised by their
    distance at t = 0.

        divergence = D(emb_turn(2s), emb_static(2s)) / D(emb_turn(0), emb_static(0))

    It is not ASR (there is no shared no-op prefix), but a model that ignores actions
    scores ~1 and a model that acts scores > 1.
    """
    root = Path(results_root)
    by_pano: dict[str, list[str]] = {}
    for cid, c in cases.items():
        if (root / cid / "frames").is_dir():
            by_pano.setdefault((c.get("tags") or {}).get("pano_slug", ""), []).append(cid)

    out: dict = {}
    for slug, cids in by_pano.items():
        actions = [
            c
            for c in cids
            if cases[c]["protocol"] in ("loop360", "occlusion", "look_away", "pitch_ud", "pitch_occlusion")
        ]
        statics = [c for c in cids if cases[c]["protocol"] == "null_action"]
        if not actions or not statics:
            continue
        a, s = actions[0], statics[0]
        fa, fs = load_frames(root / a), load_frames(root / s)
        if len(fa) < 17 or len(fs) < 17:
            continue
        ea = dino_embed(fa[:17:2], device=device)  # ~2 s at 8 fps
        es = dino_embed(fs[:17:2], device=device)
        d0 = max(0.0, 1.0 - float(ea[0] @ es[0]))
        dt = max(0.0, 1.0 - float(np.mean(np.sum(ea[1:] * es[1:], axis=-1))))
        out[slug] = {"turn_case": a, "static_case": s, "d0": d0, "d_2s": dt,
                     "divergence_ratio": dt / max(d0, 1e-3)}
    if out:
        vals = [v["d_2s"] for k, v in out.items() if k != "_summary"]
        out["_summary"] = {"n_scenes": len(out), "d_2s_mean": float(np.mean(vals))}
    return out


def aggregate_metrics(case_scores: list[dict]) -> dict:
    """Group per-case scores into protocol-level numbers and aggregated rollout curves."""
    by_proto: dict[str, list[dict]] = {}
    for s in case_scores:
        by_proto.setdefault(s["protocol"], []).append(s)

    agg: dict = {"per_protocol": {}, "rollout_curves": {}}
    for proto, rows in by_proto.items():
        keys = set().union(*[set(r) for r in rows]) - {"case_id", "protocol"}
        entry = {}
        for k in keys:
            vals = [float(r[k]) for r in rows if _is_finite_num(r.get(k))]
            if not vals:
                continue
            entry[k] = float(np.mean(vals))
            entry[f"{k}__std"] = float(np.std(vals))
        entry["n_cases"] = len(rows)
        agg["per_protocol"][proto] = entry

        curves = [r["rollout_curve"] for r in rows if isinstance(r.get("rollout_curve"), dict)]
        if curves:
            longest = max(curves, key=lambda c: len(c.get("t_s") or []))
            t_s = list(longest.get("t_s") or [])
            sim_mean: list[float | None] = []
            sim_std: list[float | None] = []
            n_at_t: list[int] = []
            for t in range(len(t_s)):
                vt = [
                    float(c["dino_sim_to_start"][t])
                    for c in curves
                    if t < len(c.get("dino_sim_to_start") or []) and _is_finite_num(c["dino_sim_to_start"][t])
                ]
                sim_mean.append(float(np.mean(vt)) if vt else None)
                sim_std.append(float(np.std(vt)) if vt else None)
                n_at_t.append(len(vt))

            max_steps = max((len(c.get("chunk_steps") or []) for c in curves), default=0)
            agg_steps: list[dict] = []
            for k_step in range(max_steps):
                sk = [c["chunk_steps"][k_step] for c in curves if k_step < len(c.get("chunk_steps") or [])]
                if not sk:
                    continue

                def _stat(field: str) -> tuple[float | None, float | None]:
                    vs = [float(x[field]) for x in sk if _is_finite_num(x.get(field))]
                    if not vs:
                        return None, None
                    return float(np.mean(vs)), float(np.std(vs))

                d_m, d_s = _stat("dino_sim_mean")
                fc_m, fc_s = _stat("flow_cos")
                fg_m, fg_s = _stat("flow_gain_score")
                ts_vals = [float(x["t_start_s"]) for x in sk if _is_finite_num(x.get("t_start_s"))]
                te_vals = [float(x["t_end_s"]) for x in sk if _is_finite_num(x.get("t_end_s"))]
                agg_steps.append(
                    {
                        "step": k_step,
                        "t_start_s": float(np.mean(ts_vals)) if ts_vals else None,
                        "t_end_s": float(np.mean(te_vals)) if te_vals else None,
                        "n_cases": len(sk),
                        "dino_sim_mean": d_m,
                        "dino_sim_mean__std": d_s,
                        "flow_cos": fc_m,
                        "flow_cos__std": fc_s,
                        "flow_gain_score": fg_m,
                        "flow_gain_score__std": fg_s,
                    }
                )
            agg["rollout_curves"][proto] = {
                "t_s": t_s,
                "dino_sim_mean": sim_mean,
                "dino_sim_std": sim_std,
                "n_cases_at_t": n_at_t,
                "chunk_steps": agg_steps,
            }
    return agg


def _pre_cutoff_frames(case: dict, prefix_seconds: float) -> int:
    fps = float(case["fps"])
    segs = case.get("segments") or []
    pre_frames = 0
    for s in segs:
        tag = s.get("tag") if isinstance(s, dict) else getattr(s, "tag", None)
        sec = float(s["seconds"] if isinstance(s, dict) else s.seconds)
        if tag == "pre":
            pre_frames += max(1, int(round(sec * fps)))
        else:
            break
    if pre_frames > 0:
        return pre_frames
    return max(0, int(round(prefix_seconds * fps)))


def _window_cutoffs(case: dict, prefix_seconds: float) -> tuple[int, int]:
    """Frame indices where the intervention starts and where the return starts."""
    fps = float(case["fps"])
    t = 0
    cut_inter: int | None = None
    cut_ret: int | None = None
    for s in case.get("segments") or []:
        tag = s.get("tag") if isinstance(s, dict) else getattr(s, "tag", None)
        sec = float(s["seconds"] if isinstance(s, dict) else s.seconds)
        k = max(1, int(round(sec * fps)))
        if tag == "pre":
            t += k
            cut_inter = t
        elif tag == "intervention" and cut_inter is not None and cut_ret is None:
            t += k
            cut_ret = t
        else:
            t += k
    pre = _pre_cutoff_frames(case, prefix_seconds)
    if cut_inter is None:
        cut_inter = pre
    if cut_ret is None:
        cut_ret = cut_inter + max(1, int(round(prefix_seconds * fps)))
    return cut_inter, cut_ret


def cf_pair_stats(ea: np.ndarray, eb: np.ndarray, cut_inter: int, cut_ret: int) -> dict:
    """Windowed divergence between two branches that shared a no-op prefix.

    ``ea``/``eb`` are L2-normalised embeddings of the two rollouts.  The three windows
    the protocol defines are measured separately, because averaging them together hides
    the one signal that matters: a model that follows the command diverges while the
    command is applied and *re-converges* once the reversing command undoes it.

    ``pre``       - before the intervention; both branches must agree, so ~0 for any
                    deterministic model and larger for a stochastic one.
    ``inter``     - while the commanded action is applied; this is the response to it.
    ``ret``       - after the reversing action; near ``pre`` again for a model that
                    honours the command.

    The legacy ``asr = post / pre`` is retained for audit but is *not* used for scoring:
    it divides by a quantity that is legitimately zero, so it saturates at its cap for
    every deterministic model and cannot rank models.  See ``cf_action_sep`` and
    ``cf_null_drift`` below for the two unbounded, comparable quantities.
    """
    n = min(len(ea), len(eb))
    ci, cr = min(cut_inter, n), min(cut_ret, n)
    dist = np.maximum(0.0, 1.0 - np.sum(ea[:n] * eb[:n], axis=-1))
    pre = float(np.mean(dist[:ci])) if ci > 0 else 0.0
    inter = float(np.mean(dist[ci:cr])) if cr > ci else 0.0
    ret = float(np.mean(dist[cr:])) if n > cr else 0.0
    post = float(np.mean(dist[ci:])) if n > ci else 0.0
    asr = post / max(pre, 1e-3)
    return {
        "pre": pre,
        "inter": inter,
        "ret": ret,
        "post": post,
        "asr": asr,
        "asr_capped": float(min(asr, 100.0)),
    }


def _intervention_rate(case: dict) -> tuple[float, float]:
    """Return commanded ``(dyaw_deg_per_s, dpitch_deg_per_s)`` of the intervention segment."""
    for s in case.get("segments") or []:
        tag = s.get("tag") if isinstance(s, dict) else getattr(s, "tag", None)
        if tag == "intervention":
            act = s.get("action") if isinstance(s, dict) else getattr(s, "action", None)
            if act in A.ACTION_RATES:
                return A.ACTION_RATES[act]
            return (0.0, 0.0)
    return (0.0, 0.0)


def cf_group_metrics(
    embs: dict[str, np.ndarray],
    cases: dict[str, dict],
    null_id: str | None,
    prefix_seconds: float = 2.0,
    branch_dir: dict[str, dict] | None = None,
) -> dict:
    """Counterfactual sensitivity, mutual L/R separation, and direction verification.

    The protocol gives every group a branch that is commanded to do nothing alongside
    opposite-direction action branches (e.g. ``turn_left`` vs ``turn_right``):

    ``cf_action_sep``  - DINO distance between an action branch and the no-op branch
                         during the intervention window.
    ``cf_lr_sep``      - Mutual DINO distance between opposite action branches during
                         the intervention window (catches same-turn cheaters).
    ``cf_dir_score``   - Geometric mean of per-branch optical-flow direction scores
                         (0 if either action branch fails to move or turns wrong way).
    ``cf_null_drift``  - DINO distance between the no-op branch and its own first
                         frame, after the prefix.
    """
    ids = sorted(embs)
    if not ids:
        return {}
    n = min(len(e) for e in embs.values())
    cuts = {cid: _window_cutoffs(cases[cid], prefix_seconds) for cid in ids}
    ci = min(cuts[c][0] for c in ids)
    cr = min(cuts[c][1] for c in ids)
    null_id = null_id if null_id in embs else None

    out: dict = {"members": ids, "pairs": {}}
    stats = {}
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            stats[f"{ids[i]}__vs__{ids[j]}"] = cf_pair_stats(embs[ids[i]], embs[ids[j]], ci, cr)
    out["pairs"] = stats

    acts = [cid for cid in ids if cid != null_id]
    if null_id is not None:
        en = embs[null_id][:n]
        if acts:
            seps = []
            rets = []
            for a in acts:
                ea = embs[a][:n]
                if cr > ci:
                    seps.append(float(np.mean(np.maximum(0.0, 1.0 - np.sum(ea[ci:cr] * en[ci:cr], axis=-1)))))
                if n > cr:
                    rets.append(float(np.mean(np.maximum(0.0, 1.0 - np.sum(ea[cr:] * en[cr:], axis=-1)))))
            if seps:
                out["cf_action_sep"] = float(np.mean(seps))
            if rets:
                out["cf_return_gap"] = float(np.mean(rets))
        drift = np.maximum(0.0, 1.0 - (en @ en[0]))
        out["cf_null_drift"] = float(np.mean(drift[ci:])) if n > ci else 0.0

    # Opposite-action mutual separation (e.g. cf_left vs cf_right)
    rates = {cid: _intervention_rate(cases.get(cid, {})) for cid in acts}
    opp_pairs: list[tuple[str, str]] = []
    for i in range(len(acts)):
        for j in range(i + 1, len(acts)):
            a, b = acts[i], acts[j]
            dy_a, dp_a = rates[a]
            dy_b, dp_b = rates[b]
            if (dy_a * dy_b < 0.0) or (dp_a * dp_b < 0.0):
                opp_pairs.append((a, b))
    if not opp_pairs and len(acts) >= 2:
        for i in range(len(acts)):
            for j in range(i + 1, len(acts)):
                opp_pairs.append((acts[i], acts[j]))

    if opp_pairs:
        lr_seps: list[float] = []
        lr_rets: list[float] = []
        for a, b in opp_pairs:
            ea = embs[a][:n]
            eb = embs[b][:n]
            if cr > ci:
                lr_seps.append(float(np.mean(np.maximum(0.0, 1.0 - np.sum(ea[ci:cr] * eb[ci:cr], axis=-1)))))
            if n > cr:
                lr_rets.append(float(np.mean(np.maximum(0.0, 1.0 - np.sum(ea[cr:] * eb[cr:], axis=-1)))))
        if lr_seps:
            out["cf_lr_sep"] = float(np.mean(lr_seps))
            if "cf_action_sep" in out:
                act_sep = float(out["cf_action_sep"])
                if act_sep <= 1e-6 and out["cf_lr_sep"] <= 1e-6:
                    out["cf_lr_sep_ratio"] = 0.0
                else:
                    out["cf_lr_sep_ratio"] = float(min(10.0, out["cf_lr_sep"] / max(act_sep, 1e-6)))
        if lr_rets:
            out["cf_lr_return_gap"] = float(np.mean(lr_rets))

    # Optical-flow direction verification across action branches
    if branch_dir and acts and all(a in branch_dir for a in acts):
        dir_scores = [max(0.0, float(branch_dir[a]["dir_score"])) for a in acts]
        out["cf_dir_score"] = float(np.prod(dir_scores) ** (1.0 / len(dir_scores)))

        signed_opp: list[tuple[str, str]] = []
        for a, b in opp_pairs:
            dy_a, dp_a = rates[a]
            dy_b, dp_b = rates[b]
            if dy_a * dy_b < 0.0:
                signed_opp.append((a, b) if dy_a < dy_b else (b, a))
            elif dp_a * dp_b < 0.0:
                signed_opp.append((a, b) if dp_a < dp_b else (b, a))

        ordered_lr = all(
            float(branch_dir[neg]["obs_deg"]) < float(branch_dir[pos]["obs_deg"])
            for neg, pos in signed_opp
        )
        all_ok = all(bool(branch_dir[a]["dir_ok"]) for a in acts)
        out["cf_dir_correct"] = 1.0 if (all_ok and ordered_lr) else 0.0

        if null_id is not None and null_id in branch_dir and signed_opp:
            null_obs = float(branch_dir[null_id]["obs_deg"])
            causal_ord = all(
                float(branch_dir[neg]["obs_deg"]) < null_obs < float(branch_dir[pos]["obs_deg"])
                for neg, pos in signed_opp
            )
            out["cf_dir_causal_order"] = 1.0 if causal_ord else 0.0

        out["cf_inter_yaw_deg"] = {
            cid: float(branch_dir[cid]["d_yaw_deg"]) for cid in ids if cid in branch_dir
        }
        out["cf_inter_pitch_deg"] = {
            cid: float(branch_dir[cid]["d_pitch_deg"]) for cid in ids if cid in branch_dir
        }
        out["cf_inter_dir_cos"] = {
            a: float(branch_dir[a]["dir_cos"]) for a in acts if a in branch_dir
        }

    return out


def _branch_intervention_dir(
    frames_by_id: dict[str, list[np.ndarray]],
    cases: dict[str, dict],
    null_id: str | None,
    ci: int,
    cr: int,
    device: str = "cuda",
) -> dict[str, dict]:
    """Compute intervention-window optical-flow direction & angular displacement per branch."""
    ids = sorted(frames_by_id)
    acts = [cid for cid in ids if cid != null_id]
    tot_yaw = sum(abs(_intervention_rate(cases[a])[0]) for a in acts)
    tot_pitch = sum(abs(_intervention_rate(cases[a])[1]) for a in acts)
    group_is_yaw = tot_yaw >= tot_pitch

    stride = 2 if (cr - ci) >= 6 else 1
    out: dict[str, dict] = {}
    for cid in ids:
        case = cases[cid]
        fr_list = frames_by_id[cid]
        if not all(k in case for k in ("fov", "width", "height", "start_yaw", "start_pitch")):
            continue
        cams, _ = _cams(case)
        n_c = min(len(fr_list), len(cams))
        ci_c = min(ci, n_c)
        cr_c = min(cr, n_c)
        fx = fy = (float(case["height"]) / 2.0) / math.tan(float(case["fov"]) / 2.0)

        dyaw_rad = 0.0
        dpitch_rad = 0.0
        cos_vals: list[float] = []
        is_action = cid != null_id
        step_indices = [
            i for i in range(ci_c, max(ci_c, cr_c - 1), stride) if i + 1 < n_c
        ]
        step_preds = _compute_flow_pairs([(fr_list[i], fr_list[i + 1]) for i in step_indices], device=device)
        for i, pred in zip(step_indices, step_preds):
            j_next = i + 1
            step = min(stride, (cr_c - 1) - i)
            dy_i, dp_i = _flow_step_angles(pred, fx, fy)
            dyaw_rad += step * dy_i
            dpitch_rad += step * dp_i
            if is_action:
                gt = rotation_flow_forward(cams[i], cams[j_next])
                valid = np.isfinite(gt).all(-1)
                gmag = np.linalg.norm(np.nan_to_num(gt), axis=-1)
                valid &= gmag > 1.5
                if valid.sum() >= 200:
                    p = pred[valid]
                    g = gt[valid]
                    pn = np.linalg.norm(p, axis=-1)
                    gn = np.linalg.norm(g, axis=-1)
                    den = float(np.sum(np.maximum(pn, 1.0) * gn))
                    if den > 1e-6:
                        cos_vals.append(float(np.sum(p * g) / den))

        d_yaw_deg = float(np.degrees(dyaw_rad))
        d_pitch_deg = float(np.degrees(dpitch_rad))
        rate_y, rate_p = _intervention_rate(case)
        if is_action:
            use_yaw = abs(rate_y) >= abs(rate_p)
            rate = rate_y if use_yaw else rate_p
            sgn = 1.0 if rate >= 0.0 else -1.0
            obs_deg = d_yaw_deg if use_yaw else d_pitch_deg
            obs_signed_deg = sgn * obs_deg
            dir_cos = max(0.0, float(np.mean(cos_vals))) if cos_vals else 0.0
            dir_ok = (obs_signed_deg >= 5.0) and (dir_cos > 0.25)
            dir_score = float(dir_cos * float(np.clip(obs_signed_deg / 15.0, 0.0, 1.0)))
        else:
            obs_deg = d_yaw_deg if group_is_yaw else d_pitch_deg
            obs_signed_deg = 0.0
            dir_cos = 0.0
            dir_ok = True
            dir_score = 0.0

        out[cid] = {
            "d_yaw_deg": d_yaw_deg,
            "d_pitch_deg": d_pitch_deg,
            "obs_deg": obs_deg,
            "obs_signed_deg": obs_signed_deg,
            "dir_cos": dir_cos,
            "dir_ok": dir_ok,
            "dir_score": dir_score,
        }
    return out


def score_counterfactual(
    results_root: str | Path,
    cases: dict[str, dict],
    device: str = "cuda",
    prefix_seconds: float = 2.0,
) -> dict:
    """Counterfactual sensitivity, L/R separation, and direction verification on paired rollouts.

    All rollouts in a group start from the same frame and share a ``"pre"``-tagged
    (or ``prefix_seconds``) no-op prefix, then diverge.  Each group contains a branch
    commanded to do nothing alongside opposite-direction action branches.
    """
    root = Path(results_root)
    groups: dict[str, dict[str, Path]] = {}
    for cid, c in cases.items():
        g = (c.get("tags") or {}).get("group")
        if not g:
            continue
        d = root / cid
        if (d / "frames").is_dir() and load_frames(d):
            groups.setdefault(g, {})[cid] = d

    out: dict = {}
    for g, members in groups.items():
        if len(members) < 2:
            continue
        frames_by_id = {cid: load_frames(d) for cid, d in members.items()}
        frames_by_id = {k: v for k, v in frames_by_id.items() if len(v)}
        if len(frames_by_id) < 2:
            continue
        embs = {cid: dino_embed(frs, device=device) for cid, frs in frames_by_id.items()}
        embs = {k: v for k, v in embs.items() if len(v)}
        if len(embs) < 2:
            continue
        null_id = _find_null_branch(embs, cases)
        ids = sorted(embs)
        cuts = {cid: _window_cutoffs(cases[cid], prefix_seconds) for cid in ids}
        ci = min(cuts[c][0] for c in ids)
        cr = min(cuts[c][1] for c in ids)
        branch_dir = _branch_intervention_dir(
            {cid: frames_by_id[cid] for cid in ids}, cases, null_id, ci, cr, device=device
        )
        entry = cf_group_metrics(embs, cases, null_id, prefix_seconds, branch_dir=branch_dir or None)
        if entry:
            out[g] = entry

    if out:
        group_vals = list(out.values())

        def _mean(key: str) -> float | None:
            vals = [float(g[key]) for g in group_vals if _is_finite_num(g.get(key))]
            return float(np.mean(vals)) if vals else None

        def _std(key: str) -> float | None:
            vals = [float(g[key]) for g in group_vals if _is_finite_num(g.get(key))]
            return float(np.std(vals)) if vals else None

        asrs = [p["asr_capped"] for g in group_vals for p in g["pairs"].values()]
        summary: dict = {
            "n_groups": len(group_vals),
            "cf_action_sep": _mean("cf_action_sep"),
            "cf_action_sep__std": _std("cf_action_sep"),
            "cf_null_drift": _mean("cf_null_drift"),
            "cf_null_drift__std": _std("cf_null_drift"),
            "cf_return_gap": _mean("cf_return_gap"),
            "cf_return_gap__std": _std("cf_return_gap"),
            "cf_lr_sep": _mean("cf_lr_sep"),
            "cf_lr_sep__std": _std("cf_lr_sep"),
            "cf_lr_return_gap": _mean("cf_lr_return_gap"),
            "cf_lr_return_gap__std": _std("cf_lr_return_gap"),
            "cf_dir_score": _mean("cf_dir_score"),
            "cf_dir_score__std": _std("cf_dir_score"),
            "cf_dir_correct": _mean("cf_dir_correct"),
            "cf_dir_correct__std": _std("cf_dir_correct"),
            # legacy, audit only
            "asr_mean": float(np.mean(asrs)) if asrs else 0.0,
            "asr_min": float(np.min(asrs)) if asrs else 0.0,
        }
        out["_summary"] = summary
    return out


def _find_null_branch(embs: dict[str, np.ndarray], cases: dict[str, dict]) -> str | None:
    """The member of a counterfactual group whose intervention is a no-op."""
    for cid in sorted(embs):
        for s in cases.get(cid, {}).get("segments") or []:
            tag = s.get("tag") if isinstance(s, dict) else getattr(s, "tag", None)
            if tag == "intervention":
                act = s.get("action") if isinstance(s, dict) else getattr(s, "action", None)
                if act in (None, "noop"):
                    return cid
                break
    for cid in sorted(embs):
        if cid.endswith("null"):
            return cid
    return None
