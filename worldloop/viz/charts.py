"""Pure-Python inline SVG chart generators for the WorldLoop HTML diagnostic report.

Zero external JS charting libraries required: every chart renders cleanly offline,
supports dark/light theme CSS variables, and exposes ``data-tip`` attributes for
lightweight interactive hover tooltips.
"""

from __future__ import annotations

import html
import math
from typing import Any, Sequence

from .data import (
    NULL_MOTION_FAIL,
    PROTOCOL_LABELS,
    PROTOCOL_ORDER,
    ModelRun,
    clip01,
    fmt_num,
    fmt_score,
    is_finite,
)


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _empty_svg(title: str, subtitle: str, width: int = 520, height: int = 240) -> str:
    return (
        f'<svg class="wl-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">'
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="10" class="svg-empty-box"/>'
        f'<text x="{width / 2:.1f}" y="{height / 2 - 8:.1f}" text-anchor="middle" class="svg-title">{_esc(title)}</text>'
        f'<text x="{width / 2:.1f}" y="{height / 2 + 14:.1f}" text-anchor="middle" class="svg-sub">{_esc(subtitle)}</text>'
        f"</svg>"
    )


def render_legend_html(runs: Sequence[ModelRun]) -> str:
    items = []
    for r in runs:
        split_tag = f' <span class="legend-split">{_esc(r.split)}</span>' if len({x.split for x in runs}) > 1 else ""
        items.append(
            f'<span class="legend-item">'
            f'<span class="legend-dot" style="background:{_esc(r.color)}"></span>'
            f'<span class="legend-name">{_esc(r.label)}</span>{split_tag}'
            f"</span>"
        )
    return '<div class="chart-legend">' + "".join(items) + "</div>"


# ---------------------------------------------------------------------------
# 1. 4-Pillar Radar / Spider Chart
# ---------------------------------------------------------------------------
def svg_radar_chart(runs: Sequence[ModelRun], size: int = 380) -> str:
    if not runs:
        return _empty_svg("4-Pillar Radar", "No models loaded", width=size, height=size)

    cx = size / 2.0
    cy = size / 2.0 + 4.0
    radius = size * 0.34
    axes = [
        ("control", "Control", -math.pi / 2.0),
        ("memory", "Memory", 0.0),
        ("stability", "Stability", math.pi / 2.0),
        ("causality", "Causality", math.pi),
    ]

    parts: list[str] = [
        f'<svg class="wl-svg radar-svg" viewBox="0 0 {size} {size}" role="img" aria-label="4-Pillar WorldLoop Radar Chart">',
    ]

    # Concentric grid polygons (25, 50, 75, 100)
    for ring in (25, 50, 75, 100):
        rr = radius * (ring / 100.0)
        pts = " ".join(f"{cx + rr * math.cos(a):.1f},{cy + rr * math.sin(a):.1f}" for _, _, a in axes)
        cls = "svg-grid-outer" if ring == 100 else "svg-grid"
        parts.append(f'<polygon points="{pts}" class="{cls}"/>')
        parts.append(
            f'<text x="{cx + 5:.1f}" y="{cy - rr + 11:.1f}" class="svg-tick">{ring}</text>'
        )

    # Spokes & axis labels
    for key, label, ang in axes:
        x2 = cx + radius * math.cos(ang)
        y2 = cy + radius * math.sin(ang)
        parts.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="svg-axis"/>')

        lx = cx + (radius + 26.0) * math.cos(ang)
        ly = cy + (radius + 22.0) * math.sin(ang)
        anchor = "middle"
        if math.cos(ang) > 0.5:
            anchor = "start"
            lx = cx + radius + 12.0
        elif math.cos(ang) < -0.5:
            anchor = "end"
            lx = cx - radius - 12.0
        elif math.sin(ang) > 0.5:
            ly = cy + radius + 22.0
        else:
            ly = cy - radius - 14.0
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" dominant-baseline="middle" '
            f'class="svg-axis-label">{_esc(label)}</text>'
        )

    # Model polygons (draw baselines first so learned models sit clearly on top)
    ordered = sorted(runs, key=lambda r: (0 if r.is_baseline else 1))
    for r in ordered:
        coords: list[tuple[float, float, str, str]] = []
        for key, label, ang in axes:
            raw_val = r.scores.get(key)
            val = float(max(0.0, min(100.0, float(raw_val)))) if is_finite(raw_val) else 0.0
            rr = radius * (val / 100.0)
            px = cx + rr * math.cos(ang)
            py = cy + rr * math.sin(ang)
            vtxt = f"{val:.1f} / 100" if is_finite(raw_val) else "N/A"
            coords.append((px, py, label, vtxt))

        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in coords)
        dash = ' stroke-dasharray="5 3"' if "static" in r.label.lower() else ""
        parts.append(
            f'<polygon points="{pts}" fill="{_esc(r.color)}" fill-opacity="0.14" '
            f'stroke="{_esc(r.color)}" stroke-width="2.4" stroke-linejoin="round"{dash} '
            f'class="radar-poly" data-model="{_esc(r.label)}"/>'
        )
        for px, py, ax_lbl, vtxt in coords:
            tip = f"{r.label} · {ax_lbl}: {vtxt}"
            parts.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{_esc(r.color)}" '
                f'class="svg-dot tip-target" data-tip="{_esc(tip)}" data-model="{_esc(r.label)}"/>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 2. Protocol Breakdown Grouped Bar Chart
# ---------------------------------------------------------------------------
def _protocol_diagnostic_score(run: ModelRun, proto: str) -> tuple[float | None, str]:
    """Return a clean 0-100 protocol score + rich tooltip string."""
    pv = run.per_protocol.get(proto) or {}
    if not pv:
        return None, f"{run.label} · {PROTOCOL_LABELS.get(proto, proto)}: not run"

    if proto == "null_action":
        npx = pv.get("null_motion_px")
        if is_finite(npx):
            sc = max(0.0, 1.0 - float(npx) / NULL_MOTION_FAIL) * 100.0
            return sc, (
                f"{run.label} · Null Action: {sc:.1f}/100 "
                f"(drift {float(npx):.2f} px/f, yaw {fmt_num(pv.get('integrated_yaw_deg'), 1)}°)"
            )
        return None, f"{run.label} · Null Action: N/A"

    if proto == "counterfactual":
        sc = run.scores.get("causality")
        if is_finite(sc):
            return float(sc), (
                f"{run.label} · Counterfactual: {float(sc):.1f}/100 "
                f"(sep {fmt_num(run.raw.get('cf_action_sep'))}, L/R {fmt_num(run.raw.get('cf_lr_sep'))}, "
                f"dir {fmt_num(run.raw.get('cf_dir_score'))}, null_drift {fmt_num(run.raw.get('cf_null_drift'))})"
            )
        return None, f"{run.label} · Counterfactual: N/A"

    # Motion + memory protocols: geometric mean of control & floor-normalized memory
    ctrl_v = pv.get("flow_gain_score")
    if not is_finite(ctrl_v):
        ctrl_v = pv.get("flow_cos")
    mem_v = pv.get("revisit_dino_norm")
    if not is_finite(mem_v):
        mem_v = pv.get("revisit_dino")

    if is_finite(ctrl_v) and is_finite(mem_v):
        c01 = clip01(ctrl_v) or 0.0
        m01 = clip01(mem_v) or 0.0
        sc = math.sqrt(c01 * m01) * 100.0
        return sc, (
            f"{run.label} · {PROTOCOL_LABELS.get(proto, proto)}: {sc:.1f}/100 "
            f"(gain {fmt_num(pv.get('flow_gain_score'))}, cos {fmt_num(pv.get('flow_cos'))}, "
            f"rev_norm {fmt_num(pv.get('revisit_dino_norm'))}, raw {fmt_num(pv.get('revisit_dino'))})"
        )
    if is_finite(ctrl_v):
        sc = (clip01(ctrl_v) or 0.0) * 100.0
        return sc, f"{run.label} · {PROTOCOL_LABELS.get(proto, proto)}: {sc:.1f}/100 (control only)"
    return None, f"{run.label} · {PROTOCOL_LABELS.get(proto, proto)}: N/A"


def svg_protocol_bars(runs: Sequence[ModelRun], width: int = 640, height: int = 310) -> str:
    if not runs:
        return _empty_svg("Protocol Breakdown", "No models loaded", width=width, height=height)

    protos = sorted(
        {p for r in runs for p in r.per_protocol.keys()},
        key=lambda p: (PROTOCOL_ORDER.index(p) if p in PROTOCOL_ORDER else 99, p),
    )
    if not protos:
        return _empty_svg("Protocol Breakdown", "No protocol data found", width=width, height=height)

    ml, mr, mt, mb = 44, 18, 22, 54
    pw = width - ml - mr
    ph = height - mt - mb

    parts: list[str] = [
        f'<svg class="wl-svg" viewBox="0 0 {width} {height}" role="img" aria-label="Protocol Breakdown Chart">',
    ]

    # Y gridlines
    for tick in (0, 25, 50, 75, 100):
        y = mt + ph * (1.0 - tick / 100.0)
        cls = "svg-axis" if tick == 0 else "svg-grid"
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" class="{cls}"/>')
        parts.append(
            f'<text x="{ml - 8}" y="{y + 3.5:.1f}" text-anchor="end" class="svg-tick">{tick}</text>'
        )

    n_protos = len(protos)
    n_models = len(runs)
    group_w = pw / max(1, n_protos)
    inner_pad = min(18.0, group_w * 0.16)
    usable_w = max(12.0, group_w - 2.0 * inner_pad)
    bar_gap = 3.0 if n_models <= 6 else 1.5
    bar_w = max(5.0, min(32.0, (usable_w - bar_gap * (n_models - 1)) / max(1, n_models)))
    total_bars_w = n_models * bar_w + (n_models - 1) * bar_gap

    for gi, proto in enumerate(protos):
        gx_center = ml + (gi + 0.5) * group_w
        x0 = gx_center - total_bars_w / 2.0

        # Subtle group hover zone
        if gi % 2 == 1:
            parts.append(
                f'<rect x="{ml + gi * group_w:.1f}" y="{mt}" width="{group_w:.1f}" height="{ph}" class="svg-zebra"/>'
            )

        for mi, r in enumerate(runs):
            sc, tip = _protocol_diagnostic_score(r, proto)
            bx = x0 + mi * (bar_w + bar_gap)
            if sc is None:
                # Subtle missing tick
                parts.append(
                    f'<line x1="{bx:.1f}" y1="{mt + ph - 2:.1f}" x2="{bx + bar_w:.1f}" y2="{mt + ph - 2:.1f}" '
                    f'stroke="{_esc(r.color)}" stroke-opacity="0.35" stroke-width="2" class="tip-target" data-tip="{_esc(tip)}"/>'
                )
                continue
            bh = max(2.0, ph * (max(0.0, min(100.0, sc)) / 100.0))
            by = mt + ph - bh
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" '
                f'fill="{_esc(r.color)}" class="svg-bar tip-target" data-tip="{_esc(tip)}" data-model="{_esc(r.label)}"/>'
            )
            if bar_w >= 14.0 and n_protos <= 6:
                lbl_y = max(mt + 10.0, by - 4.0)
                parts.append(
                    f'<text x="{bx + bar_w / 2.0:.1f}" y="{lbl_y:.1f}" text-anchor="middle" '
                    f'class="svg-val-sm">{sc:.0f}</text>'
                )

        short_lbl = PROTOCOL_LABELS.get(proto, proto).replace(" (18s)", "")
        parts.append(
            f'<text x="{gx_center:.1f}" y="{mt + ph + 18:.1f}" text-anchor="middle" class="svg-cat">{_esc(short_lbl)}</text>'
        )
        # Subtitle metric cue
        cue = {
            "loop360": "√(Gain×Mem)",
            "occlusion": "√(Gain×Mem)",
            "null_action": "Hold Stability",
            "drift": "√(Gain×Mem)",
            "counterfactual": "Causality",
            "pitch_ud": "√(Gain×Mem)",
            "pitch_occlusion": "√(Gain×Mem)",
        }.get(proto, "Score")
        parts.append(
            f'<text x="{gx_center:.1f}" y="{mt + ph + 33:.1f}" text-anchor="middle" class="svg-sub-xs">{_esc(cue)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 3. Gain Calibration & Rotation Overshoot Diagnostic Chart
# ---------------------------------------------------------------------------
def svg_gain_calibration_chart(runs: Sequence[ModelRun], width: int = 620) -> str:
    if not runs:
        return _empty_svg("Gain & Rotation Calibration", "No models loaded", width=width)

    # Check if we have loop360 integrated yaw degrees across runs
    has_loop360_yaw = any(is_finite(r.raw.get("loop360_integrated_yaw_deg")) for r in runs)

    # Collect per-model value + per-case scatter points
    rows_data: list[dict[str, Any]] = []
    max_val = 1.35 if not has_loop360_yaw else 460.0

    for r in runs:
        if has_loop360_yaw:
            mean_v = r.raw.get("loop360_integrated_yaw_deg")
            pts: list[tuple[float, str]] = []
            for c in r.per_case:
                if c.get("protocol") == "loop360" and is_finite(c.get("integrated_yaw_deg")):
                    yv = float(c["integrated_yaw_deg"])
                    cmd = float(c.get("commanded_yaw_deg") or 360.0)
                    pts.append((yv, f"{r.label} · {c['case_id']}: {yv:.1f}° / {cmd:.0f}° (×{yv / max(cmd, 1.0):.2f})"))
                    max_val = max(max_val, yv * 1.08)
            if is_finite(mean_v):
                max_val = max(max_val, float(mean_v) * 1.1)
            rows_data.append({"run": r, "val": mean_v, "pts": pts})
        else:
            mean_v = r.raw.get("flow_gain_signed")
            if not is_finite(mean_v):
                mean_v = r.raw.get("flow_mag_ratio")
            pts = []
            for c in r.per_case:
                gv = c.get("flow_gain_signed") if is_finite(c.get("flow_gain_signed")) else c.get("flow_mag_ratio")
                if is_finite(gv):
                    fv = float(gv)
                    pts.append((fv, f"{r.label} · {c['case_id']}: ×{fv:.2f}"))
                    max_val = max(max_val, fv * 1.15)
            if is_finite(mean_v):
                max_val = max(max_val, float(mean_v) * 1.15)
            rows_data.append({"run": r, "val": mean_v, "pts": pts})

    if all(d["val"] is None for d in rows_data):
        return _empty_svg("Gain & Rotation Calibration", "No optical-flow gain or yaw data", width=width)

    row_h = 46
    ml, mr, mt, mb = 128, 74, 34, 42
    height = mt + mb + row_h * len(rows_data)
    pw = width - ml - mr
    ph = height - mt - mb

    if has_loop360_yaw:
        # Clean upper bound in multiples of 180 deg
        x_max = max(540.0, math.ceil(max_val / 180.0) * 180.0)
        ideal_x = 360.0
        band_lo, band_hi = 306.0, 414.0  # +/-15%
        ticks = [float(t) for t in range(0, int(x_max) + 1, 180)]
        x_caption = "Observed Integrated Yaw on Loop 360° (degrees; ideal = 360° / 1.00×)"
    else:
        x_max = max(1.6, math.ceil(max_val * 2.0) / 2.0)
        ideal_x = 1.0
        band_lo, band_hi = 0.85, 1.15
        ticks = [round(t * 0.5, 1) for t in range(0, int(x_max * 2) + 1)]
        x_caption = "Observed Flow Gain Ratio vs Commanded Velocity (ideal = 1.00×)"

    def sx(v: float) -> float:
        clamped = max(-0.04 * x_max, min(x_max, v))
        return ml + max(0.0, clamped / x_max) * pw

    parts: list[str] = [
        f'<svg class="wl-svg" viewBox="0 0 {width} {height}" role="img" aria-label="Gain Calibration Chart">',
    ]

    # Ideal tolerance band
    bx0, bx1 = sx(band_lo), sx(band_hi)
    parts.append(
        f'<rect x="{bx0:.1f}" y="{mt}" width="{max(1.0, bx1 - bx0):.1f}" height="{ph}" class="svg-ideal-band"/>'
    )

    # Vertical grid ticks
    for t in ticks:
        tx = sx(t)
        is_ideal = abs(t - ideal_x) < 1e-6
        cls = "svg-ideal-line" if is_ideal else "svg-grid"
        parts.append(f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt + ph}" class="{cls}"/>')
        tlbl = f"{t:.0f}°" if has_loop360_yaw else f"{t:.1f}×"
        parts.append(f'<text x="{tx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" class="svg-tick">{tlbl}</text>')

    # Ideal callout at top
    ix = sx(ideal_x)
    ideal_lbl = "IDEAL 360° (1.0×)" if has_loop360_yaw else "IDEAL 1.0×"
    parts.append(
        f'<text x="{ix:.1f}" y="{mt - 10:.1f}" text-anchor="middle" class="svg-ideal-label">{ideal_lbl}</text>'
    )

    # Rows
    for idx, item in enumerate(rows_data):
        r: ModelRun = item["run"]
        val = item["val"]
        pts = item["pts"]
        yc = mt + (idx + 0.5) * row_h

        # Row separator
        if idx > 0:
            parts.append(f'<line x1="{ml}" y1="{mt + idx * row_h:.1f}" x2="{width - mr}" y2="{mt + idx * row_h:.1f}" class="svg-grid-faint"/>')

        # Model label
        parts.append(
            f'<text x="{ml - 10}" y="{yc + 4:.1f}" text-anchor="end" class="svg-row-label">{_esc(r.label[:18])}</text>'
        )

        if is_finite(val):
            fv = float(val)
            bar_x = sx(max(0.0, fv))
            bw = max(3.0, bar_x - ml)
            ratio = (fv / 360.0) if has_loop360_yaw else fv
            val_txt = f"{fv:.0f}° (×{ratio:.2f})" if has_loop360_yaw else f"×{fv:.2f}"
            tip = f"{r.label} mean: {val_txt} · flow_gain_score={fmt_num(r.raw.get('flow_gain_score'))}"
            parts.append(
                f'<rect x="{ml}" y="{yc - 10:.1f}" width="{bw:.1f}" height="20" rx="4" '
                f'fill="{_esc(r.color)}" fill-opacity="0.78" class="svg-bar tip-target" '
                f'data-tip="{_esc(tip)}" data-model="{_esc(r.label)}"/>'
            )
            parts.append(
                f'<text x="{min(width - mr + 6, bar_x + 7):.1f}" y="{yc + 4:.1f}" class="svg-val-sm">{_esc(val_txt)}</text>'
            )

        # Individual scene dots (reveals 759 deg outliers on Yume!)
        for pidx, (pv, ptip) in enumerate(pts):
            px = sx(max(0.0, pv))
            jitter = ((pidx % 3) - 1) * 5.0
            parts.append(
                f'<circle cx="{px:.1f}" cy="{yc + jitter:.1f}" r="3.6" fill="{_esc(r.color)}" '
                f'class="svg-scatter-dot tip-target" data-tip="{_esc(ptip)}" data-model="{_esc(r.label)}"/>'
            )

    parts.append(
        f'<text x="{ml + pw / 2.0:.1f}" y="{height - 6:.1f}" text-anchor="middle" class="svg-sub-xs">{_esc(x_caption)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 4A. Memory Raw vs Negative-Pair Floor & Est-Pose Chart
# ---------------------------------------------------------------------------
def svg_memory_floor_chart(runs: Sequence[ModelRun], width: int = 620) -> str:
    if not runs:
        return _empty_svg("Memory vs Negative-Pair Floor", "No models loaded", width=width)

    has_any = any(
        is_finite(r.raw.get("revisit_dino")) or is_finite(r.raw.get("revisit_dino_norm"))
        for r in runs
    )
    if not has_any:
        return _empty_svg("Memory vs Negative-Pair Floor", "No revisit DINO metrics available", width=width)

    row_h = 54
    ml, mr, mt, mb = 128, 66, 32, 44
    height = mt + mb + row_h * len(runs)
    pw = width - ml - mr
    ph = height - mt - mb

    def sx(v: float) -> float:
        return ml + max(0.0, min(1.0, v)) * pw

    parts: list[str] = [
        f'<svg class="wl-svg" viewBox="0 0 {width} {height}" role="img" aria-label="Memory Raw vs Floor Normalization Chart">',
    ]

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx = sx(tick)
        cls = "svg-axis" if tick == 0.0 else "svg-grid"
        parts.append(f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt + ph}" class="{cls}"/>')
        parts.append(f'<text x="{tx:.1f}" y="{mt + ph + 15:.1f}" text-anchor="middle" class="svg-tick">{tick:.2f}</text>')

    # Mini inline key at top
    parts.append(
        f'<g class="svg-mini-key">'
        f'<rect x="{ml}" y="8" width="12" height="8" rx="2" class="svg-key-raw"/>'
        f'<text x="{ml + 16}" y="15" class="svg-sub-xs">Raw Revisit DINO</text>'
        f'<line x1="{ml + 114}" y1="6" x2="{ml + 114}" y2="18" class="svg-floor-tick"/>'
        f'<text x="{ml + 120}" y="15" class="svg-sub-xs">Neg-Pair Floor</text>'
        f'<rect x="{ml + 206}" y="8" width="12" height="8" rx="2" fill="#10b981"/>'
        f'<text x="{ml + 222}" y="15" class="svg-sub-xs">Floor-Normalized</text>'
        f'<polygon points="{ml + 324},7 {ml + 329},12 {ml + 324},17 {ml + 319},12" class="svg-est-diamond"/>'
        f'<text x="{ml + 334}" y="15" class="svg-sub-xs">Est-Pose DINO</text>'
        f"</g>"
    )

    for idx, r in enumerate(runs):
        y_top = mt + idx * row_h
        yc = y_top + row_h / 2.0
        if idx > 0:
            parts.append(f'<line x1="{ml}" y1="{y_top:.1f}" x2="{width - mr}" y2="{y_top:.1f}" class="svg-grid-faint"/>')

        parts.append(
            f'<text x="{ml - 10}" y="{yc + 4:.1f}" text-anchor="end" class="svg-row-label">{_esc(r.label[:18])}</text>'
        )

        raw_d = r.raw.get("revisit_dino")
        flr_d = r.raw.get("revisit_dino_floor")
        nrm_d = r.raw.get("revisit_dino_norm")
        est_d = r.raw.get("revisit_dino_est_pose")

        # Upper thin bar: Raw Revisit DINO + Floor tick + Est-Pose diamond
        if is_finite(raw_d):
            rv = float(raw_d)
            tip_raw = (
                f"{r.label} · Raw Revisit DINO: {rv:.3f}"
                + (f" vs Neg-Pair Floor {float(flr_d):.3f}" if is_finite(flr_d) else "")
            )
            parts.append(
                f'<rect x="{ml}" y="{y_top + 9:.1f}" width="{max(2.0, sx(rv) - ml):.1f}" height="12" rx="3" '
                f'fill="{_esc(r.color)}" fill-opacity="0.28" stroke="{_esc(r.color)}" stroke-width="1" '
                f'class="tip-target" data-tip="{_esc(tip_raw)}"/>'
            )
            parts.append(
                f'<text x="{sx(rv) + 5:.1f}" y="{y_top + 19:.1f}" class="svg-sub-xs">raw {rv:.2f}</text>'
            )

        if is_finite(flr_d):
            fx = sx(float(flr_d))
            tip_flr = f"{r.label} · Negative-Pair Floor (≥120° away): {float(flr_d):.3f}"
            parts.append(
                f'<line x1="{fx:.1f}" y1="{y_top + 6:.1f}" x2="{fx:.1f}" y2="{y_top + 24:.1f}" '
                f'class="svg-floor-tick tip-target" data-tip="{_esc(tip_flr)}"/>'
            )

        if is_finite(est_d):
            ex = sx(float(est_d))
            ey = y_top + 15.0
            tip_est = f"{r.label} · Flow-Integrated Est-Pose Revisit DINO: {float(est_d):.3f}"
            parts.append(
                f'<polygon points="{ex:.1f},{ey - 5:.1f} {ex + 5:.1f},{ey:.1f} {ex:.1f},{ey + 5:.1f} {ex - 5:.1f},{ey:.1f}" '
                f'class="svg-est-diamond tip-target" data-tip="{_esc(tip_est)}"/>'
            )

        # Lower solid bar: Floor-Normalized Revisit DINO
        if is_finite(nrm_d):
            nv = float(nrm_d)
            tip_n = f"{r.label} · Floor-Normalized Revisit DINO: {nv:.3f} (0 = at floor, 1 = perfect revisit)"
            parts.append(
                f'<rect x="{ml}" y="{y_top + 27:.1f}" width="{max(2.0, sx(nv) - ml):.1f}" height="14" rx="3" '
                f'fill="{_esc(r.color)}" class="svg-bar tip-target" data-tip="{_esc(tip_n)}"/>'
            )
            parts.append(
                f'<text x="{sx(nv) + 5:.1f}" y="{y_top + 38:.1f}" class="svg-val-sm">norm {nv:.2f}</text>'
            )

    parts.append(
        f'<text x="{ml + pw / 2.0:.1f}" y="{height - 6:.1f}" text-anchor="middle" class="svg-sub-xs">'
        f'DINOv2 Cosine Similarity (0–1): Raw similarity near the red floor tick collapses after normalization'
        f"</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 4B. Multi-Loop Drift / Rollout Memory Decay Curve
# ---------------------------------------------------------------------------
def svg_drift_decay_chart(runs: Sequence[ModelRun], width: int = 620, height: int = 300) -> str:
    if not runs:
        return _empty_svg("Rollout Retention & Multi-Loop Decay", "No models loaded", width=width, height=height)

    # Prefer 18s drift rollout_curves, else loop360 rollout_curves, else drift_loop1/2/3 points
    curve_proto = None
    for cand in ("drift", "loop360", "occlusion", "pitch_ud"):
        if any(
            isinstance(r.rollout_curves.get(cand), dict)
            and (r.rollout_curves[cand].get("t_s") or [])
            and (r.rollout_curves[cand].get("dino_sim_mean") or [])
            for r in runs
        ):
            curve_proto = cand
            break

    has_loop_pts = any(
        is_finite(r.raw.get("drift_loop1_dino")) and is_finite(r.raw.get("drift_loop3_dino"))
        for r in runs
    )

    if curve_proto is None and not has_loop_pts:
        return _empty_svg(
            "Rollout Retention & Multi-Loop Decay",
            "No rollout_curves or multi-loop drift metrics available",
            width=width,
            height=height,
        )

    ml, mr, mt, mb = 48, 22, 26, 48
    pw = width - ml - mr
    ph = height - mt - mb

    parts: list[str] = [
        f'<svg class="wl-svg" viewBox="0 0 {width} {height}" role="img" aria-label="Memory Retention Decay Curve">',
    ]

    # Y grid (0.0 .. 1.0)
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = mt + ph * (1.0 - tick)
        cls = "svg-axis" if tick == 0.0 else "svg-grid"
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" class="{cls}"/>')
        parts.append(f'<text x="{ml - 8}" y="{y + 3.5:.1f}" text-anchor="end" class="svg-tick">{tick:.2f}</text>')

    if curve_proto is not None:
        max_t = 6.0
        for r in runs:
            rc = r.rollout_curves.get(curve_proto)
            if isinstance(rc, dict) and rc.get("t_s"):
                max_t = max(max_t, float(max(rc["t_s"])))

        def sx(t: float) -> float:
            return ml + (max(0.0, min(max_t, t)) / max(max_t, 1e-6)) * pw

        def sy(v: float) -> float:
            return mt + ph * (1.0 - max(0.0, min(1.0, v)))

        # Vertical revisit markers (6s, 12s, 18s for drift; or 2s/4s/6s)
        step_t = 6.0 if max_t >= 12.0 else 2.0
        t_cur = step_t
        loop_i = 1
        while t_cur <= max_t + 0.05:
            tx = sx(t_cur)
            parts.append(f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt + ph}" class="svg-revisit-line"/>')
            lbl = f"Loop {loop_i} ({t_cur:.0f}s)" if curve_proto == "drift" else f"{t_cur:.0f}s"
            parts.append(f'<text x="{tx:.1f}" y="{mt - 7:.1f}" text-anchor="middle" class="svg-sub-xs">{lbl}</text>')
            parts.append(f'<text x="{tx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" class="svg-tick">{t_cur:.0f}s</text>')
            t_cur += step_t
            loop_i += 1
        parts.append(f'<text x="{ml:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" class="svg-tick">0s</text>')

        ordered = sorted(runs, key=lambda r: (0 if r.is_baseline else 1))
        for r in ordered:
            rc = r.rollout_curves.get(curve_proto)
            if not isinstance(rc, dict):
                continue
            ts = rc.get("t_s") or []
            vs = rc.get("dino_sim_mean") or []
            n = min(len(ts), len(vs))
            if n < 2:
                continue
            # Subsample smoothly if very long (>96 pts)
            stride = max(1, n // 96)
            idxs = list(range(0, n, stride))
            if idxs[-1] != n - 1:
                idxs.append(n - 1)
            pts = " ".join(f"{sx(float(ts[i])):.1f},{sy(float(vs[i])):.1f}" for i in idxs if is_finite(vs[i]))
            dash = ' stroke-dasharray="5 3"' if "static" in r.label.lower() else ""
            parts.append(
                f'<polyline points="{pts}" fill="none" stroke="{_esc(r.color)}" stroke-width="2.3" '
                f'stroke-linejoin="round" stroke-linecap="round"{dash} data-model="{_esc(r.label)}"/>'
            )

            # Interactive sample points at revisit / 2s milestones
            if curve_proto == "drift":
                milestones = [(6.0, "Loop 1", r.raw.get("drift_loop1_dino")), (12.0, "Loop 2", r.raw.get("drift_loop2_dino")), (18.0, "Loop 3", r.raw.get("drift_loop3_dino"))]
                for mt_s, mlbl, mval in milestones:
                    if is_finite(mval) and mt_s <= max_t + 0.5:
                        tip = f"{r.label} · {mlbl} ({mt_s:.0f}s) DINO: {float(mval):.3f} · AUC {fmt_num(r.raw.get('rollout_dino_auc'), 2)}"
                        parts.append(
                            f'<circle cx="{sx(mt_s):.1f}" cy="{sy(float(mval)):.1f}" r="4.5" '
                            f'fill="{_esc(r.color)}" class="svg-dot tip-target" data-tip="{_esc(tip)}"/>'
                        )
            else:
                for p_idx in (0, n // 2, n - 1):
                    if is_finite(vs[p_idx]):
                        tip = f"{r.label} · {PROTOCOL_LABELS.get(curve_proto, curve_proto)} @ {float(ts[p_idx]):.1f}s: DINO {float(vs[p_idx]):.3f}"
                        parts.append(
                            f'<circle cx="{sx(float(ts[p_idx])):.1f}" cy="{sy(float(vs[p_idx])):.1f}" r="4.0" '
                            f'fill="{_esc(r.color)}" class="svg-dot tip-target" data-tip="{_esc(tip)}"/>'
                        )

        caption = (
            f"DINOv2 Similarity to Start Frame over Time ({PROTOCOL_LABELS.get(curve_proto, curve_proto)})"
        )
    else:
        # Pure 3-point multi-loop decay plot
        xs = [ml + pw * 0.15, ml + pw * 0.5, ml + pw * 0.85]
        xlbls = ["Loop 1 (360°)", "Loop 2 (720°)", "Loop 3 (1080°)"]
        for x, lbl in zip(xs, xlbls):
            parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" class="svg-revisit-line"/>')
            parts.append(f'<text x="{x:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" class="svg-tick">{lbl}</text>')

        def sy2(v: float) -> float:
            return mt + ph * (1.0 - max(0.0, min(1.0, v)))

        for r in runs:
            vals = [r.raw.get("drift_loop1_dino"), r.raw.get("drift_loop2_dino"), r.raw.get("drift_loop3_dino")]
            valid = [(xs[i], float(v), xlbls[i]) for i, v in enumerate(vals) if is_finite(v)]
            if len(valid) >= 2:
                pts = " ".join(f"{x:.1f},{sy2(v):.1f}" for x, v, _ in valid)
                parts.append(
                    f'<polyline points="{pts}" fill="none" stroke="{_esc(r.color)}" stroke-width="2.5"/>'
                )
            for x, v, ll in valid:
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{sy2(v):.1f}" r="4.8" fill="{_esc(r.color)}" '
                    f'class="svg-dot tip-target" data-tip="{_esc(f"{r.label} · {ll}: DINO {v:.3f}")}"/>'
                )
        caption = "Multi-Loop Drift Revisit DINO Retention (Loop 1 → Loop 2 → Loop 3)"

    parts.append(
        f'<text x="{ml + pw / 2.0:.1f}" y="{height - 6:.1f}" text-anchor="middle" class="svg-sub-xs">{_esc(caption)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)
