"""Multi-model side-by-side comparison GIF / MP4 generator with broadcast-grade HUD.

Composites multiple model rollouts for the same ``case_id`` onto a synchronized
timeline, gracefully handling mismatched resolutions, framerates, and early
termination (holding last frame with an ``ENDED`` badge), and renders crisp
Pillow HUD overlays (global banner, live commanded action vector icon, per-panel
status badge & diagnostic metrics strip, and segmented protocol phase bar).
"""

from __future__ import annotations

import math
import pathlib
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import (
    NULL_MOTION_FAIL,
    PROTOCOL_LABELS,
    ModelRun,
    _find_cf_group_for_case,
    fmt_num,
    is_finite,
    load_cases_index,
    load_rollout_frames_rgb,
    load_runs,
    resolve_case_schedule,
)

# ---------------------------------------------------------------------------
# Color & Typography helpers
# ---------------------------------------------------------------------------
_BG_DARK = (11, 17, 32)
_BAR_BG = (15, 23, 42, 224)
_FOOTER_BG = (9, 14, 26, 236)
_BORDER_RGB = (51, 65, 85)
_TEXT_MAIN = (241, 245, 249)
_TEXT_MUTED = (148, 163, 184)

_STATUS_COLORS = {
    "GT": ((16, 185, 129), (255, 255, 255)),
    "STATIC": ((100, 116, 139), (255, 255, 255)),
    "PASS": ((16, 185, 129), (255, 255, 255)),
    "WARN": ((245, 158, 11), (15, 23, 42)),
    "FAIL": ((244, 63, 94), (255, 255, 255)),
    "INFO": ((56, 189, 248), (15, 23, 42)),
}

_ACTION_INFO = {
    "turn_right": ("TURN RIGHT +60 deg/s", (56, 189, 248)),
    "turn_left": ("TURN LEFT -60 deg/s", (56, 189, 248)),
    "pitch_up": ("PITCH UP +30 deg/s", (168, 85, 247)),
    "pitch_down": ("PITCH DOWN -30 deg/s", (168, 85, 247)),
    "noop": ("HOLD STILL (NOOP)", (245, 158, 11)),
}

_PHASE_COLORS = {
    "loop": (14, 165, 233),
    "depart": (56, 189, 248),
    "occluded": (245, 158, 11),
    "static": (244, 63, 94),
    "revisit": (16, 185, 129),
    "return": (16, 185, 129),
    "pre": (100, 116, 139),
    "intervention": (129, 140, 248),
}


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    if len(h) == 6:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return (56, 189, 248)


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    if mono:
        candidates = (
            ["consolab.ttf", "DejaVuSansMono-Bold.ttf", "courbd.ttf", "consola.ttf", "DejaVuSansMono.ttf"]
            if bold
            else ["consola.ttf", "DejaVuSansMono.ttf", "cour.ttf", "arial.ttf"]
        )
    else:
        candidates = (
            ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]
            if bold
            else ["segoeui.ttf", "arial.ttf", "calibri.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
        )

    search_dirs = [
        pathlib.Path("C:/Windows/Fonts"),
        pathlib.Path("/usr/share/fonts/truetype/dejavu"),
        pathlib.Path("/usr/share/fonts/truetype/liberation"),
        pathlib.Path("/System/Library/Fonts"),
        pathlib.Path("/Library/Fonts"),
    ]
    for name in candidates:
        for d in search_dirs:
            p = d / name
            if p.is_file():
                try:
                    return ImageFont.truetype(str(p), size=size)
                except Exception:
                    pass
        try:
            return ImageFont.truetype(name, size=size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _text_metrics(draw: ImageDraw.ImageDraw, text: str, font: Any) -> tuple[int, int, int, int]:
    """Return ``(width, height, x_offset, y_offset)`` from Pillow textbbox for pixel-exact centering."""
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1]), int(bbox[0]), int(bbox[1])


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: Any) -> tuple[int, int]:
    w, h, _, _ = _text_metrics(draw, text, font)
    return w, h


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: Any,
    fill: tuple[int, int, int, int],
    align: str = "center",
    pad_x: int = 0,
) -> None:
    x0, y0, x1, y1 = box
    tw, th, ox, oy = _text_metrics(draw, text, font)
    if align == "left":
        tx = x0 + pad_x - ox
    elif align == "right":
        tx = x1 - pad_x - tw - ox
    else:
        tx = x0 + (x1 - x0 - tw) // 2 - ox
    ty = y0 + (y1 - y0 - th) // 2 - oy
    draw.text((tx, ty), text, fill=fill, font=font)


def _clean_zero(v: float, eps: float = 0.005) -> float:
    return 0.0 if abs(v) < eps else v


def _truncate_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: int) -> str:
    if max_w <= 12:
        return ""
    tw, _ = _text_size(draw, text, font)
    if tw <= max_w:
        return text
    ell = "..."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _text_size(draw, text[:mid] + ell, font)[0] <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + ell


# ---------------------------------------------------------------------------
# Panel sizing, status evaluation & metric callouts
# ---------------------------------------------------------------------------
def _letterbox_rgb(frame: np.ndarray, width: int, height: int) -> Image.Image:
    """Resize RGB numpy array to fit inside ``(width, height)`` preserving aspect ratio."""
    fh, fw = frame.shape[:2]
    if fw <= 0 or fh <= 0:
        return Image.new("RGB", (width, height), _BG_DARK)
    scale = min(width / float(fw), height / float(fh))
    nw = max(1, int(round(fw * scale)))
    nh = max(1, int(round(fh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (nw, nh), interpolation=interp)
    canvas = Image.new("RGB", (width, height), _BG_DARK)
    ox = (width - nw) // 2
    oy = (height - nh) // 2
    canvas.paste(Image.fromarray(resized), (ox, oy))
    return canvas


def _panel_status(run: ModelRun, case_id: str, protocol: str) -> str:
    low = run.label.lower()
    if "oracle" in low:
        return "GT"
    if "static" in low or bool(run.integrity.get("intentional_freeze")) or run.integrity.get("status") == "INTENTIONAL_FREEZE":
        return "STATIC"

    row = run.per_case_by_id.get(case_id) or {}
    if not row:
        return "INFO"

    # Exporter replay bug check
    if (row.get("rewound_frames") or 0) >= 3 and float(row.get("rewound_frame_ratio") or 0.0) >= 0.05:
        return "FAIL"

    if protocol == "null_action":
        npx = row.get("null_motion_px")
        ndr = row.get("null_dino_drift")
        if is_finite(npx) or is_finite(ndr):
            if (is_finite(npx) and float(npx) >= NULL_MOTION_FAIL) or (is_finite(ndr) and float(ndr) >= 0.35):
                return "FAIL"
            if (is_finite(npx) and float(npx) >= 2.0) or (is_finite(ndr) and float(ndr) >= 0.15):
                return "WARN"
            return "PASS"
        return "INFO"

    if protocol == "counterfactual":
        cf_g = _find_cf_group_for_case(run, case_id) or {}
        sep = cf_g.get("cf_action_sep")
        nd = cf_g.get("cf_null_drift")
        ds = cf_g.get("cf_dir_score")
        if is_finite(sep) and is_finite(nd):
            if float(sep) < 0.08 or (is_finite(ds) and float(ds) < 0.3):
                return "FAIL"
            if float(nd) >= 0.25 or float(sep) < 0.16:
                return "WARN"
            return "PASS"
        fc = row.get("flow_cos")
        if is_finite(fc):
            return "PASS" if float(fc) >= 0.8 else ("WARN" if float(fc) >= 0.4 else "FAIL")
        return "INFO"

    # loop360, occlusion, drift, pitch_ud, pitch_occlusion
    rn = row.get("revisit_dino_norm")
    fg = row.get("flow_gain_score")
    fc = row.get("flow_cos")
    if is_finite(rn):
        if float(rn) < 0.15 or (is_finite(fg) and float(fg) < 0.25):
            return "FAIL"
        if float(rn) < 0.55 or (is_finite(fg) and float(fg) < 0.65):
            return "WARN"
        return "PASS"
    if is_finite(fc):
        if float(fc) < 0.30:
            return "FAIL"
        if float(fc) < 0.75:
            return "WARN"
        return "PASS"
    return "INFO"


def _panel_metric_strip(run: ModelRun, case_id: str, protocol: str) -> str:
    row = run.per_case_by_id.get(case_id) or {}
    if not row:
        return "No case metrics"

    if protocol == "null_action":
        parts = []
        if is_finite(row.get("null_motion_px")):
            parts.append(f"Drift {_clean_zero(float(row['null_motion_px']), 0.05):.1f} px/f")
        if is_finite(row.get("integrated_yaw_deg")):
            yv = _clean_zero(float(row["integrated_yaw_deg"]), 0.5)
            parts.append(f"Yaw {yv:+.0f} deg" if yv != 0.0 else "Yaw 0 deg")
        if is_finite(row.get("null_dino_drift")):
            parts.append(f"DINO-Dr {_clean_zero(float(row['null_dino_drift']), 0.005):.2f}")
        return " | ".join(parts) or "Null hold"

    if protocol == "loop360":
        parts = []
        if is_finite(row.get("integrated_yaw_deg")):
            cmd = float(row.get("commanded_yaw_deg") or 360.0)
            yv = _clean_zero(float(row["integrated_yaw_deg"]), 0.5)
            rat = _clean_zero(yv / max(cmd, 1.0), 0.005)
            parts.append(f"Rot {yv:.0f}/{cmd:.0f} deg (x{rat:.2f})")
        if is_finite(row.get("revisit_dino_norm")):
            parts.append(f"RevNorm {float(row['revisit_dino_norm']):.2f}")
        elif is_finite(row.get("revisit_dino")):
            parts.append(f"Rev {float(row['revisit_dino']):.2f}")
        if is_finite(row.get("revisit_dino_est_pose")):
            parts.append(f"EstPose {float(row['revisit_dino_est_pose']):.2f}")
        return " | ".join(parts) or "Loop360"

    if protocol in ("occlusion", "pitch_ud", "pitch_occlusion", "look_away"):
        parts = []
        if is_finite(row.get("flow_gain_score")):
            parts.append(f"Gain {float(row['flow_gain_score']):.2f}")
        if is_finite(row.get("revisit_dino_norm")):
            raw_txt = f" (raw {float(row['revisit_dino']):.2f})" if is_finite(row.get("revisit_dino")) else ""
            parts.append(f"RevNorm {float(row['revisit_dino_norm']):.2f}{raw_txt}")
        if is_finite(row.get("integrated_yaw_deg")) and protocol == "occlusion":
            parts.append(f"Err {abs(float(row['integrated_yaw_deg'])):.0f} deg")
        elif is_finite(row.get("flow_cos")):
            parts.append(f"Cos {float(row['flow_cos']):.2f}")
        return " | ".join(parts) or protocol

    if protocol == "drift":
        parts = []
        l1 = row.get("drift_loop1_dino")
        l2 = row.get("drift_loop2_dino")
        l3 = row.get("drift_loop3_dino")
        if is_finite(l1) and is_finite(l3):
            mid = f"->{float(l2):.2f}" if is_finite(l2) else ""
            parts.append(f"L1-L3: {float(l1):.2f}{mid}->{float(l3):.2f}")
        if is_finite(row.get("rollout_dino_auc")):
            parts.append(f"AUC {float(row['rollout_dino_auc']):.2f}")
        if is_finite(row.get("flow_gain_score")):
            parts.append(f"Gain {float(row['flow_gain_score']):.2f}")
        return " | ".join(parts) or "Drift"

    if protocol == "counterfactual":
        cf_g = _find_cf_group_for_case(run, case_id) or {}
        parts = []
        if is_finite(cf_g.get("cf_action_sep")):
            parts.append(f"CF Sep {float(cf_g['cf_action_sep']):.2f}")
        if is_finite(cf_g.get("cf_dir_score")):
            parts.append(f"Dir {float(cf_g['cf_dir_score']):.2f}")
        if is_finite(cf_g.get("cf_null_drift")):
            parts.append(f"NullDr {float(cf_g['cf_null_drift']):.2f}")
        if not parts:
            if is_finite(row.get("flow_cos")):
                parts.append(f"Cos {float(row['flow_cos']):.2f}")
            if is_finite(row.get("integrated_yaw_deg")):
                parts.append(f"Yaw {float(row['integrated_yaw_deg']):+.0f} deg")
        return " | ".join(parts) or "Counterfactual"

    return f"Cos {fmt_num(row.get('flow_cos'), 2)} | Gain {fmt_num(row.get('flow_gain_score'), 2)}"


# ---------------------------------------------------------------------------
# Vector Action Icon Drawing (100% OS & font-independent)
# ---------------------------------------------------------------------------
def _draw_action_icon(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int, action: str, color: tuple[int, int, int]) -> None:
    if action == "noop":
        # Two crisp pause bars
        bw = max(2, r // 3)
        bh = int(r * 1.25)
        draw.rectangle([cx - bw - 2, cy - bh // 2, cx - 2, cy + bh // 2], fill=color)
        draw.rectangle([cx + 2, cy - bh // 2, cx + bw + 2, cy + bh // 2], fill=color)
    elif action == "turn_right":
        # Circular clockwise arc + right arrowhead
        draw.arc([cx - r, cy - r, cx + r, cy + r], start=200, end=40, fill=color, width=2)
        ax, ay = cx + int(r * 0.78), cy + int(r * 0.62)
        draw.polygon([(ax + 3, ay + 2), (ax - 5, ay + 2), (ax + 1, ay - 5)], fill=color)
    elif action == "turn_left":
        # Circular counter-clockwise arc + left arrowhead
        draw.arc([cx - r, cy - r, cx + r, cy + r], start=140, end=340, fill=color, width=2)
        ax, ay = cx - int(r * 0.78), cy + int(r * 0.62)
        draw.polygon([(ax - 3, ay + 2), (ax + 5, ay + 2), (ax - 1, ay - 5)], fill=color)
    elif action == "pitch_up":
        draw.line([(cx, cy + r), (cx, cy - r + 2)], fill=color, width=2)
        draw.polygon([(cx, cy - r), (cx - 5, cy - r + 6), (cx + 5, cy - r + 6)], fill=color)
    elif action == "pitch_down":
        draw.line([(cx, cy - r), (cx, cy + r - 2)], fill=color, width=2)
        draw.polygon([(cx, cy + r), (cx - 5, cy + r - 6), (cx + 5, cy + r - 6)], fill=color)
    else:
        draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=color)


def _segment_at_time(segments: list[dict[str, Any]], t_s: float) -> tuple[dict[str, Any], int]:
    acc = 0.0
    for idx, seg in enumerate(segments):
        dur = float(seg.get("seconds") or 0.0)
        if t_s <= acc + dur + 1e-6 or idx == len(segments) - 1:
            return seg, idx
        acc += dur
    return (segments[-1], len(segments) - 1) if segments else ({"action": "noop", "seconds": 1.0, "tag": "rollout"}, 0)


# ---------------------------------------------------------------------------
# Video & GIF Encoding (ffmpeg preferred, cv2/PIL seamless fallback)
# ---------------------------------------------------------------------------
def _encode_mp4(frames_rgb: list[np.ndarray], out_path: pathlib.Path, fps: float) -> None:
    if not frames_rgb:
        raise ValueError("No frames to encode")
    h, w = frames_rgb[0].shape[:2]
    # H.264 requires even dimensions
    ew = w if w % 2 == 0 else w - 1
    eh = h if h % 2 == 0 else h - 1
    if ew != w or eh != h:
        frames_rgb = [f[:eh, :ew] for f in frames_rgb]
        w, h = ew, eh

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}",
            "-r", f"{fps:.4f}",
            "-i", "-",
            "-an",
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "22",
            "-preset", "medium",
            "-movflags", "+faststart",
            str(out_path),
        ]
        with subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as proc:
            assert proc.stdin is not None
            try:
                for fr in frames_rgb:
                    proc.stdin.write(np.ascontiguousarray(fr).tobytes())
                proc.stdin.close()
                ret = proc.wait()
                if ret == 0 and out_path.is_file() and out_path.stat().st_size > 0:
                    return
            except Exception:
                proc.kill()
                proc.wait()

    # Fallback: OpenCV VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
    try:
        for fr in frames_rgb:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _encode_gif(frames_rgb: list[np.ndarray], out_path: pathlib.Path, fps: float, max_colors: int = 160) -> None:
    if not frames_rgb:
        raise ValueError("No frames to encode")
    h, w = frames_rgb[0].shape[:2]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        # 2-pass palettegen/paletteuse via rawvideo pipe to a temp lossless/raw or direct filter_complex
        # Note: split+palettegen works in a single ffmpeg invocation with rawvideo stdin!
        vf = (
            f"split[s0][s1];"
            f"[s0]palettegen=max_colors={max_colors}:stats_mode=diff[p];"
            f"[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
        )
        cmd = [
            ffmpeg,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}",
            "-r", f"{fps:.4f}",
            "-i", "-",
            "-lavfi", vf,
            "-loop", "0",
            str(out_path),
        ]
        with subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as proc:
            assert proc.stdin is not None
            try:
                for fr in frames_rgb:
                    proc.stdin.write(np.ascontiguousarray(fr).tobytes())
                proc.stdin.close()
                ret = proc.wait()
                if ret == 0 and out_path.is_file() and out_path.stat().st_size > 0:
                    return
            except Exception:
                proc.kill()
                proc.wait()

    # Fallback: Pillow quantized animated GIF
    pil_frames = [
        Image.fromarray(fr).quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT)
        for fr in frames_rgb
    ]
    duration_ms = max(20, int(round(1000.0 / max(fps, 1.0))))
    pil_frames[0].save(
        str(out_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


# ---------------------------------------------------------------------------
# Main public function: generate_comparison_video
# ---------------------------------------------------------------------------
def generate_comparison_video(
    run_dirs: str | pathlib.Path | Mapping[str, str | pathlib.Path] | Sequence[str | pathlib.Path | tuple[str, str | pathlib.Path]],
    case_id: str,
    output_path: str | pathlib.Path,
    *,
    cases_json: str | pathlib.Path | None = None,
    panel_width: int | None = None,
    panel_height: int | None = None,
    cols: int | None = None,
    fps: float | None = None,
    max_frames: int | None = None,
    title: str = "WorldLoop",
) -> dict[str, Any]:
    """Generate a side-by-side multi-model comparison ``.gif`` or ``.mp4`` with HUD overlay.

    Returns metadata dict: ``{output_path, case_id, protocol, width, height, n_frames, fps, bytes}``.
    """
    out_p = pathlib.Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ext = out_p.suffix.lower()
    if ext not in (".gif", ".mp4"):
        raise ValueError(f"Unsupported output format {ext!r}; use '.gif' or '.mp4'")

    runs = load_runs(run_dirs)
    if not runs:
        raise ValueError("No valid run directories supplied")
    cases_index = load_cases_index(cases_json)
    sched = resolve_case_schedule(case_id, runs, cases_index=cases_index)
    protocol = sched["protocol"]
    segments = sched["segments"]

    # Load frames & native fps for every model
    panel_data: list[dict[str, Any]] = []
    max_duration_s = 0.0
    max_native_fps = float(sched["fps"] or 8.0)

    for r in runs:
        frames, m_fps = load_rollout_frames_rgb(r.run_dir, case_id)
        dur = (len(frames) / max(m_fps, 1.0)) if frames else 0.0
        max_duration_s = max(max_duration_s, dur)
        if frames and m_fps > 0:
            max_native_fps = max(max_native_fps, m_fps)
        panel_data.append(
            {
                "run": r,
                "frames": frames,
                "fps": m_fps if m_fps > 0 else float(sched["fps"] or 8.0),
                "duration_s": dur,
                "status": _panel_status(r, case_id, protocol),
                "strip": _panel_metric_strip(r, case_id, protocol),
                "color_rgb": _hex_to_rgb(r.color),
            }
        )

    if max_duration_s <= 0.0:
        raise FileNotFoundError(f"No rollout video or frames found for case '{case_id}' across given run_dirs")

    # Determine output fps and common timeline length
    target_fps = float(fps) if (fps is not None and fps > 0) else min(12.0, max(6.0, float(sched["fps"] or 8.0)))
    total_s = max(max_duration_s, float(sched["total_seconds"] or 0.0))
    # Never extend far past actual video duration if schedule is longer
    timeline_s = max_duration_s
    n_out = max(1, int(round(timeline_s * target_fps)))
    if max_frames is not None and max_frames > 0 and n_out > max_frames:
        # Subsample evenly across the full duration rather than truncating the ending
        sample_times = np.linspace(0.0, max(0.0, timeline_s - 1.0 / target_fps), max_frames).tolist()
        effective_fps = max(2.0, max_frames / max(timeline_s, 1e-3))
    else:
        sample_times = [i / target_fps for i in range(n_out)]
        effective_fps = target_fps

    # Grid geometry
    n_panels = len(panel_data)
    if cols is None or cols <= 0:
        if n_panels <= 3:
            grid_cols = n_panels
        elif n_panels == 4:
            grid_cols = 2
        else:
            grid_cols = 3
    else:
        grid_cols = min(n_panels, cols)
    grid_rows = int(math.ceil(n_panels / float(grid_cols)))

    is_gif = ext == ".gif"
    pw = int(panel_width) if panel_width else (360 if (is_gif and grid_cols >= 2) else (440 if is_gif else 480))
    ph = int(panel_height) if panel_height else int(round(pw * 9.0 / 16.0))
    pw = pw if pw % 2 == 0 else pw + 1
    ph = ph if ph % 2 == 0 else ph + 1

    header_h = 52
    footer_h = 44
    gap = 6
    pad = 8
    canvas_w = pad * 2 + grid_cols * pw + (grid_cols - 1) * gap
    canvas_h = header_h + pad + grid_rows * ph + (grid_rows - 1) * gap + pad + footer_h
    canvas_w = canvas_w if canvas_w % 2 == 0 else canvas_w + 1
    canvas_h = canvas_h if canvas_h % 2 == 0 else canvas_h + 1

    # Fonts scaled to panel size
    f_brand = _load_font(15, bold=True)
    f_head = _load_font(14, bold=True)
    f_sub = _load_font(12, bold=False, mono=True)
    f_action = _load_font(13, bold=True)
    f_panel = _load_font(13 if pw >= 400 else 12, bold=True)
    f_badge = _load_font(11, bold=True)
    f_strip = _load_font(11 if pw >= 400 else 10, bold=False, mono=True)
    f_phase = _load_font(11, bold=True)

    # Pre-letterbox cache per panel frame index to avoid redundant resizing
    resized_cache: list[dict[int, Image.Image]] = [{} for _ in panel_data]
    placeholder_img = Image.new("RGB", (pw, ph), _BG_DARK)
    ph_draw = ImageDraw.Draw(placeholder_img)
    mw, mh = _text_size(ph_draw, "NO VIDEO", f_panel)
    ph_draw.text(((pw - mw) // 2, (ph - mh) // 2), "NO VIDEO", fill=_TEXT_MUTED, font=f_panel)

    rendered_frames: list[np.ndarray] = []
    seg_total_s = sum(float(s.get("seconds") or 0.0) for s in segments) or max(timeline_s, 1.0)

    for fi, t_s in enumerate(sample_times):
        base = Image.new("RGBA", (canvas_w, canvas_h), _BG_DARK + (255,))
        overlay = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)

        # ---- 1. Top Global Banner ---------------------------------------
        odraw.rectangle([0, 0, canvas_w, header_h], fill=_BAR_BG)
        odraw.line([(0, header_h - 1), (canvas_w, header_h - 1)], fill=_BORDER_RGB + (255,), width=1)

        # Brand pill
        brand_txt = title.upper()
        bw_t, bh_t = _text_size(odraw, brand_txt, f_brand)
        bx0, by0 = pad, (header_h - (bh_t + 12)) // 2
        b_box = (bx0, by0, bx0 + bw_t + 18, by0 + bh_t + 12)
        odraw.rounded_rectangle(list(b_box), radius=6, fill=(14, 165, 233, 255))
        _draw_centered_text(odraw, b_box, brand_txt, f_brand, (255, 255, 255, 255))

        # Case ID & Protocol
        cur_x = bx0 + bw_t + 28
        proto_lbl = PROTOCOL_LABELS.get(protocol, protocol).upper()
        seg_cur, _ = _segment_at_time(segments, t_s)
        act_name = str(seg_cur.get("action") or "noop")
        act_tag = str(seg_cur.get("tag") or "").upper()
        act_label, act_rgb = _ACTION_INFO.get(act_name, (act_name.upper(), (148, 163, 184)))
        if act_tag and act_tag not in act_label:
            act_pill_text = f"{act_label} [{act_tag}]"
        else:
            act_pill_text = act_label

        # Right side: Live Action Pill + Timestamp
        time_str = f"t = {t_s:4.1f}s / {timeline_s:.1f}s"
        tw_time, _ = _text_size(odraw, time_str, f_sub)
        time_x = canvas_w - pad - tw_time
        _draw_centered_text(odraw, (time_x, 0, canvas_w - pad, header_h), time_str, f_sub, _TEXT_MAIN + (255,), align="right")

        # Action pill to left of timestamp
        aw_t, ah_t = _text_size(odraw, act_pill_text, f_action)
        pill_w = aw_t + 38
        pill_h = max(28, ah_t + 12)
        pill_x1 = time_x - 14
        pill_x0 = pill_x1 - pill_w
        pill_y0 = (header_h - pill_h) // 2
        if pill_x0 > cur_x + 110:
            odraw.rounded_rectangle(
                [pill_x0, pill_y0, pill_x1, pill_y0 + pill_h],
                radius=7,
                fill=(act_rgb[0], act_rgb[1], act_rgb[2], 42),
                outline=(act_rgb[0], act_rgb[1], act_rgb[2], 220),
                width=1,
            )
            _draw_action_icon(odraw, pill_x0 + 15, pill_y0 + pill_h // 2, 6, act_name, act_rgb + (255,))
            _draw_centered_text(
                odraw,
                (pill_x0 + 27, pill_y0, pill_x1 - 8, pill_y0 + pill_h),
                act_pill_text,
                f_action,
                _TEXT_MAIN + (255,),
                align="left",
            )
            avail_title_w = pill_x0 - cur_x - 12
        else:
            avail_title_w = time_x - cur_x - 12

        # Draw case_id & protocol cleanly in available width
        case_line = _truncate_text(odraw, case_id, f_head, avail_title_w)
        _draw_centered_text(odraw, (cur_x, 6, cur_x + avail_title_w, 26), case_line, f_head, _TEXT_MAIN + (255,), align="left")
        sub_line = _truncate_text(odraw, f"PROTOCOL: {proto_lbl}", f_strip, avail_title_w)
        _draw_centered_text(odraw, (cur_x, 26, cur_x + avail_title_w, 44), sub_line, f_strip, _TEXT_MUTED + (255,), align="left")

        # ---- 2. Model Panels --------------------------------------------
        for pi, pd in enumerate(panel_data):
            r_idx = pi // grid_cols
            c_idx = pi % grid_cols
            px0 = pad + c_idx * (pw + gap)
            py0 = header_h + pad + r_idx * (ph + gap)

            frames = pd["frames"]
            ended = False
            if not frames:
                pimg = placeholder_img
            else:
                src_idx = int(math.floor(t_s * pd["fps"] + 1e-6))
                if src_idx >= len(frames):
                    src_idx = len(frames) - 1
                    ended = True
                if src_idx not in resized_cache[pi]:
                    resized_cache[pi][src_idx] = _letterbox_rgb(frames[src_idx], pw, ph)
                pimg = resized_cache[pi][src_idx]

            base.paste(pimg, (px0, py0))

            # Panel border
            odraw.rectangle([px0, py0, px0 + pw - 1, py0 + ph - 1], outline=_BORDER_RGB + (255,), width=1)

            # Top panel bar (model name + color dot + status badge)
            top_h = 28
            odraw.rectangle([px0 + 1, py0 + 1, px0 + pw - 2, py0 + top_h], fill=(9, 14, 26, 198))
            mcol = pd["color_rgb"]
            odraw.ellipse([px0 + 8, py0 + 9, px0 + 18, py0 + 19], fill=mcol + (255,))

            # Status pill on top-right
            st = pd["status"]
            st_bg, st_fg = _STATUS_COLORS.get(st, _STATUS_COLORS["INFO"])
            stw, _ = _text_size(odraw, st, f_badge)
            sp_w = stw + 14
            sp_x1 = px0 + pw - 6
            sp_x0 = sp_x1 - sp_w
            sp_box = (sp_x0, py0 + 5, sp_x1, py0 + top_h - 5)
            odraw.rounded_rectangle(list(sp_box), radius=5, fill=st_bg + (235,))
            _draw_centered_text(odraw, sp_box, st, f_badge, st_fg + (255,))

            # Optional ENDED pill when model finished early
            name_max_w = sp_x0 - (px0 + 26) - 6
            if ended:
                ew_t, _ = _text_size(odraw, "ENDED", f_badge)
                ep_w = ew_t + 12
                ep_x1 = sp_x0 - 5
                ep_x0 = ep_x1 - ep_w
                ep_box = (ep_x0, py0 + 5, ep_x1, py0 + top_h - 5)
                odraw.rounded_rectangle(list(ep_box), radius=5, fill=(190, 18, 60, 235))
                _draw_centered_text(odraw, ep_box, "ENDED", f_badge, (255, 255, 255, 255))
                name_max_w = ep_x0 - (px0 + 26) - 6

            lbl_txt = _truncate_text(odraw, pd["run"].label, f_panel, name_max_w)
            _draw_centered_text(odraw, (px0 + 24, py0 + 1, px0 + 24 + name_max_w, py0 + top_h), lbl_txt, f_panel, _TEXT_MAIN + (255,), align="left")

            # Bottom diagnostic strip
            bot_h = 24
            odraw.rectangle([px0 + 1, py0 + ph - bot_h, px0 + pw - 2, py0 + ph - 2], fill=(9, 14, 26, 212))
            strip_txt = _truncate_text(odraw, pd["strip"], f_strip, pw - 16)
            _draw_centered_text(odraw, (px0 + 8, py0 + ph - bot_h, px0 + pw - 8, py0 + ph - 2), strip_txt, f_strip, (226, 232, 240, 255), align="left")

        # ---- 3. Bottom Global Phase Timeline Bar ------------------------
        fy0 = canvas_h - footer_h
        odraw.rectangle([0, fy0, canvas_w, canvas_h], fill=_FOOTER_BG)
        odraw.line([(0, fy0), (canvas_w, fy0)], fill=_BORDER_RGB + (255,), width=1)

        bar_x0 = pad + 4
        bar_x1 = canvas_w - pad - 4
        bar_w = max(40, bar_x1 - bar_x0)
        bar_y0 = fy0 + 10
        bar_y1 = fy0 + 34
        bar_h = bar_y1 - bar_y0

        # Draw segmented phases
        acc_s = 0.0
        for sidx, seg in enumerate(segments):
            dur = float(seg.get("seconds") or 0.0)
            sx0 = bar_x0 + int(round((acc_s / seg_total_s) * bar_w))
            sx1 = bar_x0 + int(round(((acc_s + dur) / seg_total_s) * bar_w))
            if sidx == len(segments) - 1:
                sx1 = bar_x1
            tag = str(seg.get("tag") or seg.get("action") or "phase").lower()
            act = str(seg.get("action") or "noop").lower()
            pcol = _PHASE_COLORS.get(tag, _ACTION_INFO.get(act, ("", (56, 189, 248)))[1])
            # Background tint
            odraw.rectangle([sx0, bar_y0, max(sx0 + 1, sx1 - 1), bar_y1], fill=(pcol[0], pcol[1], pcol[2], 62))
            odraw.rectangle([sx0, bar_y0, max(sx0 + 1, sx1 - 1), bar_y1], outline=(pcol[0], pcol[1], pcol[2], 160), width=1)

            # Active fill up to playhead
            prog_x = bar_x0 + int(round(min(1.0, t_s / max(timeline_s, 1e-6)) * bar_w))
            if prog_x > sx0:
                fx1 = min(prog_x, max(sx0 + 1, sx1 - 1))
                odraw.rectangle([sx0, bar_y0, fx1, bar_y1], fill=(pcol[0], pcol[1], pcol[2], 150))

            # Phase label
            plbl = tag.upper() if tag else act.upper()
            if protocol == "loop360" and len(segments) == 3:
                plbl = ["0-120 deg", "120-240 deg", "240-360 (REVISIT)"][sidx]
            elif protocol == "drift" and len(segments) == 1:
                plbl = "CONTINUOUS 3x360 deg (18s DRIFT)"
            elif act == "noop" and tag == "static":
                plbl = "HOLD STILL (NOOP)"
            seg_w = sx1 - sx0 - 8
            plbl_fit = _truncate_text(odraw, plbl, f_phase, seg_w)
            if plbl_fit:
                _draw_centered_text(odraw, (sx0, bar_y0, sx1, bar_y1), plbl_fit, f_phase, _TEXT_MAIN + (255,))
            acc_s += dur

        # Playhead needle
        play_x = bar_x0 + int(round(min(1.0, t_s / max(timeline_s, 1e-6)) * bar_w))
        odraw.line([(play_x, bar_y0 - 3), (play_x, bar_y1 + 3)], fill=(255, 255, 255, 255), width=2)

        comp = Image.alpha_composite(base, overlay).convert("RGB")
        rendered_frames.append(np.asarray(comp, dtype=np.uint8))

    if is_gif:
        _encode_gif(rendered_frames, out_p, fps=effective_fps)
    else:
        _encode_mp4(rendered_frames, out_p, fps=effective_fps)

    return {
        "output_path": str(out_p),
        "case_id": case_id,
        "protocol": protocol,
        "width": canvas_w,
        "height": canvas_h,
        "n_frames": len(rendered_frames),
        "fps": round(effective_fps, 2),
        "bytes": out_p.stat().st_size if out_p.is_file() else 0,
    }
