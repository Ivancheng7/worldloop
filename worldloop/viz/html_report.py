"""Self-contained single-page HTML Diagnostic Report ("WorldLoop 体检报告").

Zero external CDN dependencies: inline CSS (dark-slate default + light theme toggle),
crisp inline SVG charts, optional base64 JPEG filmstrip thumbnails extracted from
rollout videos/frames, and vanilla JS for interactive search, filtering, sorting,
expandable per-case inspection, and SVG tooltips.
"""

from __future__ import annotations

import datetime
import html
import json
import pathlib
from typing import Any, Mapping, Sequence

from .charts import (
    render_legend_html,
    svg_drift_decay_chart,
    svg_gain_calibration_chart,
    svg_memory_floor_chart,
    svg_protocol_bars,
    svg_radar_chart,
)
from .data import (
    PROTOCOL_LABELS,
    PROTOCOL_ORDER,
    ModelRun,
    extract_filmstrip_b64,
    fmt_num,
    fmt_score,
    is_finite,
    load_cases_index,
    load_runs,
    sanitize_json,
    select_smoking_gun_cases,
)


def _esc(v: Any) -> str:
    return html.escape(str(v), quote=True)


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for inline ``<script>`` blocks (escapes ``</``)."""
    raw = json.dumps(sanitize_json(obj), ensure_ascii=False, allow_nan=False)
    return raw.replace("</", "<\\/").replace("<!--", "<\\!--")


def _score_tone(val: float | None) -> str:
    if not is_finite(val):
        return "muted"
    v = float(val)
    if v >= 75.0:
        return "good"
    if v >= 40.0:
        return "warn"
    return "bad"


def _integrity_class(status: str) -> str:
    s = status.upper()
    if s == "PASS":
        return "badge-good"
    if s == "FLAGGED":
        return "badge-bad"
    if s == "INTENTIONAL_FREEZE":
        return "badge-info"
    return "badge-warn"


def _fmt_speed(raw: dict[str, float | None]) -> str:
    spv = raw.get("s_per_video_s")
    rt = raw.get("realtime_factor")
    lat = raw.get("latency_s_mean")
    if is_finite(rt) and float(rt) >= 1.0:
        return f"{float(rt):.1f}× RT"
    if is_finite(spv):
        return f"{float(spv):.1f} s/vid-s"
    if is_finite(lat):
        return f"{float(lat):.1f} s/ch"
    return "—"


def _build_verdict_summary(runs: Sequence[ModelRun]) -> tuple[str, str]:
    """Generate a high-signal executive verdict headline & takeaway."""
    if not runs:
        return "No runs loaded", "Provide at least one WorldLoop run directory with metrics.json."
    if len(runs) == 1:
        r = runs[0]
        ws = fmt_score(r.scores.get("world_score"))
        top_tags = ", ".join(t["label"] for t in r.tags[:3])
        headline = f"{r.label} — World Score {ws}/100 ({r.integrity.get('badge', 'UNVERIFIED')})"
        summary = (
            f"Evaluated on {r.n_cases} cases ({r.split} split; Control {fmt_score(r.scores.get('control'))}, "
            f"Memory {fmt_score(r.scores.get('memory'))}, Stability {fmt_score(r.scores.get('stability'))}, "
            f"Causality {fmt_score(r.scores.get('causality'))}). Key findings: {top_tags}."
        )
        return headline, summary

    eval_runs = [r for r in runs if not r.is_baseline]
    ranked = sorted(
        eval_runs or list(runs),
        key=lambda r: float(r.scores.get("world_score") or -1.0),
        reverse=True,
    )
    leader = ranked[0]
    flagged = [r.label for r in runs if r.integrity.get("status") == "FLAGGED"]
    oracle = next((r for r in runs if "oracle" in r.label.lower()), None)
    static = next((r for r in runs if "static" in r.label.lower()), None)

    parts: list[str] = []
    if oracle and static:
        parts.append(
            f"Sandwich calibration verified: Oracle hits {fmt_score(oracle.scores.get('world_score'))} "
            f"while Static Shortcut collapses to {fmt_score(static.scores.get('world_score'))} despite "
            f"{fmt_score(static.scores.get('memory'))} Memory."
        )
    parts.append(
        f"Top learned model: {leader.label} (World Score {fmt_score(leader.scores.get('world_score'))} — "
        f"Control {fmt_score(leader.scores.get('control'))}, Memory {fmt_score(leader.scores.get('memory'))}, "
        f"Stability {fmt_score(leader.scores.get('stability'))}, Causality {fmt_score(leader.scores.get('causality'))})."
    )
    if flagged:
        parts.append(f"INTEGRITY WARNING: {', '.join(flagged)} flagged for silent frame replay.")
    else:
        parts.append("All runs passed frame-integrity audit.")

    headline = (
        f"Comparative Diagnostic Audit · {len(runs)} Models · "
        f"Leader: {leader.label} ({fmt_score(leader.scores.get('world_score'))}/100)"
    )
    return headline, " ".join(parts)


def _render_scorecards(runs: Sequence[ModelRun]) -> str:
    cards: list[str] = []
    multi_split = len({r.split for r in runs}) > 1
    for r in runs:
        ws = r.scores.get("world_score")
        ws_tone = _score_tone(ws)
        fi_cls = _integrity_class(r.integrity.get("status", "UNVERIFIED"))
        split_pill = f'<span class="pill pill-split">{_esc(r.split)}</span>' if multi_split else ""

        pillars_html = []
        for pkey, plbl in (("control", "Control"), ("memory", "Memory"), ("stability", "Stability"), ("causality", "Causality")):
            pv = r.scores.get(pkey)
            pct = max(0.0, min(100.0, float(pv))) if is_finite(pv) else 0.0
            tone = _score_tone(pv)
            pillars_html.append(
                f'<div class="pillar-row">'
                f'<div class="pillar-meta"><span>{plbl}</span><strong class="num tone-{tone}">{fmt_score(pv)}</strong></div>'
                f'<div class="bar-track"><div class="bar-fill tone-bg-{tone}" style="width:{pct:.1f}%"></div></div>'
                f"</div>"
            )

        tags_html = "".join(
            f'<span class="diag-tag sev-{_esc(t["severity"])}" title="{_esc(t["detail"])}">{_esc(t["label"])}</span>'
            for t in r.tags
        )

        seed_txt = f"seed {','.join(str(s) for s in r.seeds)}" if r.seeds else "seed n/a"
        cm = r.scores.get("ctrl_mem_score")
        cm_html = f'<span class="ws-sub num" title="v0.2 2-pillar √(Control × Memory)">C×M {fmt_score(cm)}</span>' if is_finite(cm) else ""
        cards.append(
            f'<article class="scorecard" data-split="{_esc(r.split)}" style="--model-color:{_esc(r.color)}">'
            f'  <div class="sc-head">'
            f'    <div class="sc-title-wrap">'
            f'      <span class="model-swatch" style="background:{_esc(r.color)}"></span>'
            f'      <div>'
            f'        <h3 class="sc-name">{_esc(r.label)}</h3>'
            f'        <div class="sc-meta">{r.n_cases} cases · {_esc(seed_txt)} · {_esc(_fmt_speed(r.raw))}</div>'
            f'      </div>'
            f'    </div>'
            f'    <div class="sc-badges">{split_pill}<span class="pill {fi_cls}" title="{_esc(r.integrity.get("summary", ""))}">{_esc(r.integrity.get("badge", "UNVERIFIED"))}</span></div>'
            f'  </div>'
            f'  <div class="sc-hero">'
            f'    <div class="ws-box" title="4-pillar weighted geometric mean: C^0.30 · M^0.30 · S^0.20 · Ca^0.20">'
            f'      <span class="ws-label">WORLD SCORE</span>'
            f'      <span class="ws-val num tone-{ws_tone}">{fmt_score(ws)}</span>'
            f'      {cm_html}'
            f'    </div>'
            f'    <div class="pillars-col">{"".join(pillars_html)}</div>'
            f'  </div>'
            f'  <div class="sc-tags">{tags_html}</div>'
            f"</article>"
        )
    return '<div class="scorecard-grid">' + "\n".join(cards) + "</div>"


def _render_comparison_table(runs: Sequence[ModelRun]) -> str:
    multi_split = len({r.split for r in runs}) > 1
    headers = [
        ("Model", "str"),
        *( [("Split", "str")] if multi_split else [] ),
        ("World", "num"),
        ("Control", "num"),
        ("Memory", "num"),
        ("Stability", "num"),
        ("Causality", "num"),
        ("Ctrl×Mem", "num"),
        ("Flow Cos", "num"),
        ("Flow Gain", "num"),
        ("Rev DINO (Norm / Raw / Est)", "num"),
        ("Null Drift px/f", "num"),
        ("Chunk Jump", "num"),
        ("CF Sep", "num"),
        ("Speed", "str"),
        ("Integrity", "str"),
    ]

    th_html = "".join(f'<th data-type="{t}">{_esc(h)}</th>' for h, t in headers)
    rows_html: list[str] = []
    for r in runs:
        raw = r.raw
        sc = r.scores
        rev_n = fmt_num(raw.get("revisit_dino_norm"), 2)
        rev_r = fmt_num(raw.get("revisit_dino"), 2)
        rev_e = fmt_num(raw.get("revisit_dino_est_pose"), 2)
        rev_cell = f'<strong>{rev_n}</strong> <span class="muted">/ {rev_r} / {rev_e}</span>'
        fi_cls = _integrity_class(r.integrity.get("status", "UNVERIFIED"))

        split_td = f'<td><span class="pill pill-split">{_esc(r.split)}</span></td>' if multi_split else ""
        rows_html.append(
            f'<tr data-split="{_esc(r.split)}">'
            f'  <td class="model-cell"><span class="model-swatch" style="background:{_esc(r.color)}"></span><strong>{_esc(r.label)}</strong></td>'
            f'  {split_td}'
            f'  <td class="num strong tone-{_score_tone(sc.get("world_score"))}" data-val="{sc.get("world_score") if is_finite(sc.get("world_score")) else -1}">{fmt_score(sc.get("world_score"))}</td>'
            f'  <td class="num" data-val="{sc.get("control") if is_finite(sc.get("control")) else -1}">{fmt_score(sc.get("control"))}</td>'
            f'  <td class="num" data-val="{sc.get("memory") if is_finite(sc.get("memory")) else -1}">{fmt_score(sc.get("memory"))}</td>'
            f'  <td class="num" data-val="{sc.get("stability") if is_finite(sc.get("stability")) else -1}">{fmt_score(sc.get("stability"))}</td>'
            f'  <td class="num" data-val="{sc.get("causality") if is_finite(sc.get("causality")) else -1}">{fmt_score(sc.get("causality"))}</td>'
            f'  <td class="num muted" data-val="{sc.get("ctrl_mem_score") if is_finite(sc.get("ctrl_mem_score")) else -1}">{fmt_score(sc.get("ctrl_mem_score"))}</td>'
            f'  <td class="num" data-val="{raw.get("flow_cos") if is_finite(raw.get("flow_cos")) else -1}">{fmt_num(raw.get("flow_cos"), 3)}</td>'
            f'  <td class="num" data-val="{raw.get("flow_gain_score") if is_finite(raw.get("flow_gain_score")) else -1}">{fmt_num(raw.get("flow_gain_score"), 3)}</td>'
            f'  <td class="num" data-val="{raw.get("revisit_dino_norm") if is_finite(raw.get("revisit_dino_norm")) else -1}">{rev_cell}</td>'
            f'  <td class="num" data-val="{raw.get("null_motion_px") if is_finite(raw.get("null_motion_px")) else 9999}">{fmt_num(raw.get("null_motion_px"), 2)}</td>'
            f'  <td class="num" data-val="{raw.get("chunk_boundary_dino_jump") if is_finite(raw.get("chunk_boundary_dino_jump")) else 9999}">{fmt_num(raw.get("chunk_boundary_dino_jump"), 3)}</td>'
            f'  <td class="num" data-val="{raw.get("cf_action_sep") if is_finite(raw.get("cf_action_sep")) else -1}">{fmt_num(raw.get("cf_action_sep"), 3)}</td>'
            f'  <td class="num muted">{_esc(_fmt_speed(raw))}</td>'
            f'  <td><span class="pill {fi_cls}" title="{_esc(r.integrity.get("summary", ""))}">{_esc(r.integrity.get("badge", "UNVERIFIED"))}</span></td>'
            f"</tr>"
        )

    return (
        '<div class="table-wrap">'
        '<table class="wl-table sortable-table" id="leaderboard-table">'
        f"<thead><tr>{th_html}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )


def _render_smoking_guns(
    runs: Sequence[ModelRun],
    smoking_guns: Sequence[dict[str, Any]],
    embed_thumbnails: bool,
    comparison_media: Mapping[str, Mapping[str, str]] | None = None,
) -> str:
    if not smoking_guns:
        return '<div class="empty-note">No overlapping cases available for smoking-gun failure extraction.</div>'

    cards: list[str] = []
    for sg in smoking_guns:
        cid = sg["case_id"]
        proto = sg["protocol"]
        media = (comparison_media or {}).get(cid) or {}
        media_links: list[str] = []
        if media.get("gif"):
            media_links.append(f'<a class="media-link" href="{_esc(media["gif"])}" target="_blank">Open Comparison GIF</a>')
        if media.get("mp4"):
            media_links.append(f'<a class="media-link" href="{_esc(media["mp4"])}" target="_blank">Open Comparison MP4</a>')
        media_bar = f'<div class="sg-media-links">{"".join(media_links)}</div>' if media_links else ""

        strips_html: list[str] = []
        for r in runs:
            row = r.per_case_by_id.get(cid)
            callout = sg["per_model_callouts"].get(r.label, "—")
            thumbs_html = ""
            if embed_thumbnails and row is not None:
                rev_f = row.get("revisit_frame") if isinstance(row.get("revisit_frame"), int) else None
                thumbs = extract_filmstrip_b64(
                    r.run_dir,
                    cid,
                    protocol=proto,
                    revisit_frame=rev_f,
                    n_thumbs=4 if proto == "drift" else 3,
                    thumb_width=240,
                    jpeg_quality=75,
                )
                if thumbs:
                    t_items = []
                    for th in thumbs:
                        t_items.append(
                            f'<figure class="thumb-item">'
                            f'<img src="{th["data_uri"]}" alt="{_esc(r.label)} {_esc(cid)} {_esc(th["label"])}" loading="lazy"/>'
                            f'<figcaption>{_esc(th["label"])}</figcaption>'
                            f"</figure>"
                        )
                    thumbs_html = f'<div class="filmstrip cols-{len(thumbs)}">{"".join(t_items)}</div>'
                else:
                    thumbs_html = '<div class="thumb-missing">No rollout video / frames on disk</div>'
            elif not embed_thumbnails:
                thumbs_html = '<div class="thumb-missing">Thumbnails disabled</div>'
            else:
                thumbs_html = '<div class="thumb-missing">Case not run for this model</div>'

            strips_html.append(
                f'<div class="sg-model-row">'
                f'  <div class="sg-model-head">'
                f'    <span class="sg-model-name"><span class="model-swatch" style="background:{_esc(r.color)}"></span>{_esc(r.label)}</span>'
                f'    <span class="sg-callout num">{_esc(callout)}</span>'
                f'  </div>'
                f'  {thumbs_html}'
                f"</div>"
            )

        cards.append(
            f'<article class="sg-card">'
            f'  <div class="sg-head">'
            f'    <div>'
            f'      <span class="proto-pill proto-{_esc(proto)}">{_esc(sg["protocol_label"])}</span>'
            f'      <code class="case-code">{_esc(cid)}</code>'
            f'      <h3 class="sg-title">{_esc(sg["headline"])}</h3>'
            f'      <p class="sg-desc">{_esc(sg["narrative"])}</p>'
            f'    </div>'
            f'    {media_bar}'
            f'  </div>'
            f'  <div class="sg-models">{"".join(strips_html)}</div>'
            f"</article>"
        )
    return '<div class="sg-grid">' + "\n".join(cards) + "</div>"


def _render_cf_table(runs: Sequence[ModelRun]) -> str:
    rows: list[str] = []
    for r in runs:
        cf = r.counterfactual or {}
        for gname, gval in sorted(cf.items()):
            if gname == "_summary" or not isinstance(gval, dict):
                continue
            rows.append(
                f"<tr>"
                f'<td class="model-cell"><span class="model-swatch" style="background:{_esc(r.color)}"></span>{_esc(r.label)}</td>'
                f'<td><code>{_esc(gname)}</code></td>'
                f'<td class="num">{fmt_num(gval.get("cf_action_sep"), 3)}</td>'
                f'<td class="num">{fmt_num(gval.get("cf_lr_sep"), 3)}</td>'
                f'<td class="num">{fmt_num(gval.get("cf_dir_score"), 3)}</td>'
                f'<td class="num">{fmt_num(gval.get("cf_null_drift"), 3)}</td>'
                f'<td class="num">{fmt_num(gval.get("cf_return_gap"), 3)}</td>'
                f"</tr>"
            )
    if not rows:
        return ""
    return (
        '<section class="card">'
        '  <div class="section-head">'
        '    <h2>Counterfactual Branch Audit</h2>'
        '    <p class="section-sub">Branched left / right / no-op interventions from identical start states.</p>'
        '  </div>'
        '  <div class="table-wrap"><table class="wl-table">'
        '    <thead><tr><th>Model</th><th>CF Group</th><th>Action Sep</th><th>L/R Sep</th><th>Dir Score</th><th>Null Drift</th><th>Return Gap</th></tr></thead>'
        f'    <tbody>{"".join(rows)}</tbody>'
        '  </table></div>'
        "</section>"
    )


def _build_explorer_payload(
    runs: Sequence[ModelRun],
    cases_index: dict[str, dict[str, Any]],
    embed_thumbnails: bool,
    max_thumb_cases: int = 32,
) -> list[dict[str, Any]]:
    """Prepare compact JSON rows for the interactive Per-Case Explorer."""
    all_cids: list[str] = []
    seen: set[str] = set()
    for r in runs:
        for c in r.per_case:
            cid = str(c.get("case_id") or "")
            if cid and cid not in seen:
                seen.add(cid)
                all_cids.append(cid)

    # Decide which cases get explorer filmstrips (prioritize diverse protocols within cap)
    thumb_cids = set(all_cids[:max_thumb_cases]) if embed_thumbnails else set()

    payload: list[dict[str, Any]] = []
    for r in runs:
        for row in r.per_case:
            cid = str(row.get("case_id") or "")
            if not cid:
                continue
            proto = str(row.get("protocol") or "unknown")
            # Strip large rollout_curve arrays from per-case detail dump to keep HTML snappy
            clean_metrics = {
                k: v for k, v in row.items()
                if k not in ("rollout_curve", "case_id", "protocol") and v is not None
            }
            thumbs: list[dict[str, Any]] = []
            if cid in thumb_cids:
                rev_f = row.get("revisit_frame") if isinstance(row.get("revisit_frame"), int) else None
                thumbs = extract_filmstrip_b64(
                    r.run_dir,
                    cid,
                    protocol=proto,
                    revisit_frame=rev_f,
                    n_thumbs=3,
                    thumb_width=180,
                    jpeg_quality=68,
                )
            cmeta = cases_index.get(cid) or {}
            segs = cmeta.get("segments") or []
            seg_str = " → ".join(f"{s.get('action')} ({s.get('seconds')}s)" for s in segs if isinstance(s, dict))

            payload.append(
                {
                    "model": r.label,
                    "color": r.color,
                    "split": r.split,
                    "case_id": cid,
                    "protocol": proto,
                    "protocol_label": PROTOCOL_LABELS.get(proto, proto),
                    "flow_cos": row.get("flow_cos"),
                    "flow_gain_score": row.get("flow_gain_score"),
                    "integrated_yaw_deg": row.get("integrated_yaw_deg"),
                    "commanded_yaw_deg": row.get("commanded_yaw_deg"),
                    "revisit_dino": row.get("revisit_dino"),
                    "revisit_dino_floor": row.get("revisit_dino_floor"),
                    "revisit_dino_norm": row.get("revisit_dino_norm"),
                    "revisit_dino_est_pose": row.get("revisit_dino_est_pose"),
                    "null_motion_px": row.get("null_motion_px"),
                    "chunk_boundary_dino_jump": row.get("chunk_boundary_dino_jump"),
                    "drift_slope_per_s": row.get("drift_slope_per_s"),
                    "rewound_frames": row.get("rewound_frames"),
                    "schedule": seg_str,
                    "metrics": clean_metrics,
                    "thumbs": thumbs,
                }
            )
    return payload


# ---------------------------------------------------------------------------
# CSS & Vanilla JS (100% self-contained, zero external CDN)
# ---------------------------------------------------------------------------
_CSS = r"""
:root {
  --bg: #090e1a;
  --bg-elev: #111827;
  --bg-soft: #172033;
  --bg-hover: #1e293b;
  --border: #243247;
  --border-strong: #334155;
  --text: #f1f5f9;
  --text-sec: #94a3b8;
  --text-muted: #64748b;
  --accent: #38bdf8;
  --good: #10b981;
  --good-bg: rgba(16, 185, 129, 0.14);
  --warn: #f59e0b;
  --warn-bg: rgba(245, 158, 11, 0.15);
  --bad: #f43f5e;
  --bad-bg: rgba(244, 63, 94, 0.15);
  --info: #94a3b8;
  --info-bg: rgba(148, 163, 184, 0.14);
  --shadow: 0 10px 28px rgba(0, 0, 0, 0.32);
  --radius: 14px;
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}
[data-theme="light"] {
  --bg: #f4f6fb;
  --bg-elev: #ffffff;
  --bg-soft: #f8fafc;
  --bg-hover: #eef2f7;
  --border: #dde5f0;
  --border-strong: #cbd5e1;
  --text: #0f172a;
  --text-sec: #475569;
  --text-muted: #64748b;
  --accent: #0284c7;
  --good: #059669;
  --good-bg: rgba(5, 150, 105, 0.12);
  --warn: #d97706;
  --warn-bg: rgba(217, 119, 6, 0.12);
  --bad: #e11d48;
  --bad-bg: rgba(225, 29, 72, 0.12);
  --info: #475569;
  --info-bg: rgba(71, 85, 105, 0.11);
  --shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
}
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--font-sans);
  font-size: 14px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
.container {
  max-width: 1380px;
  margin: 0 auto;
  padding: 24px 20px 64px;
}
.topbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 14px;
  margin-bottom: 18px;
}
.brand {
  display: flex;
  align-items: center;
  gap: 12px;
}
.brand-mark {
  width: 38px;
  height: 38px;
  border-radius: 10px;
  background: linear-gradient(135deg, #10b981, #0ea5e9 55%, #6366f1);
  display: grid;
  place-items: center;
  color: #fff;
  font-weight: 800;
  font-size: 15px;
  letter-spacing: -0.04em;
  box-shadow: 0 4px 14px rgba(14, 165, 233, 0.32);
}
.brand-kicker {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: var(--accent);
  font-weight: 700;
}
h1 {
  margin: 0;
  font-size: 22px;
  letter-spacing: -0.02em;
  line-height: 1.2;
}
h2 {
  margin: 0;
  font-size: 17px;
  letter-spacing: -0.015em;
}
h3 {
  margin: 0;
  font-size: 15px;
}
.topbar-actions {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.meta-chip {
  font-size: 12px;
  color: var(--text-sec);
  background: var(--bg-elev);
  border: 1px solid var(--border);
  padding: 5px 10px;
  border-radius: 999px;
  font-variant-numeric: tabular-nums;
}
.btn-theme {
  cursor: pointer;
  background: var(--bg-elev);
  color: var(--text);
  border: 1px solid var(--border-strong);
  padding: 6px 12px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  transition: background 0.15s, border-color 0.15s;
}
.btn-theme:hover { background: var(--bg-hover); }

.verdict-banner {
  background: linear-gradient(135deg, rgba(16, 185, 129, 0.09), rgba(14, 165, 233, 0.08) 50%, rgba(99, 102, 241, 0.09));
  border: 1px solid var(--border-strong);
  border-radius: var(--radius);
  padding: 16px 20px;
  margin-bottom: 20px;
  box-shadow: var(--shadow);
}
.verdict-title {
  font-size: 15px;
  font-weight: 700;
  margin-bottom: 4px;
}
.verdict-text {
  margin: 0;
  color: var(--text-sec);
  font-size: 13.5px;
}
.split-filter-bar {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 16px;
}
.split-filter-bar span { font-size: 12px; color: var(--text-sec); font-weight: 600; }

.card {
  background: var(--bg-elev);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px 20px;
  margin-bottom: 20px;
  box-shadow: var(--shadow);
}
.section-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: 8px;
  margin-bottom: 14px;
}
.section-sub {
  margin: 0;
  font-size: 12.5px;
  color: var(--text-sec);
}

/* Scorecards */
.scorecard-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
  gap: 14px;
  margin-bottom: 20px;
}
.scorecard {
  background: var(--bg-elev);
  border: 1px solid var(--border);
  border-top: 3px solid var(--model-color, var(--accent));
  border-radius: var(--radius);
  padding: 15px 16px;
  box-shadow: var(--shadow);
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.sc-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 8px;
}
.sc-title-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}
.model-swatch {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 999px;
  flex-shrink: 0;
}
.sc-name {
  font-size: 15px;
  font-weight: 700;
  word-break: break-word;
}
.sc-meta {
  font-size: 11.5px;
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
}
.sc-badges {
  display: flex;
  gap: 5px;
  flex-wrap: wrap;
  justify-content: flex-end;
}
.sc-hero {
  display: grid;
  grid-template-columns: 96px 1fr;
  gap: 14px;
  align-items: center;
}
.ws-box {
  background: var(--bg-soft);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 8px;
  text-align: center;
}
.ws-label {
  display: block;
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--text-muted);
}
.ws-val {
  display: block;
  font-size: 28px;
  font-weight: 800;
  line-height: 1.15;
  margin-top: 2px;
}
.ws-sub {
  display: block;
  font-size: 10.5px;
  color: var(--text-muted);
  margin-top: 3px;
}
.pillars-col {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.pillar-row { display: flex; flex-direction: column; gap: 2px; }
.pillar-meta {
  display: flex;
  justify-content: space-between;
  font-size: 11.5px;
  color: var(--text-sec);
}
.bar-track {
  height: 6px;
  background: var(--bg-soft);
  border-radius: 999px;
  overflow: hidden;
}
.bar-fill { height: 100%; border-radius: 999px; }
.sc-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.diag-tag {
  font-size: 11px;
  font-weight: 600;
  padding: 3px 8px;
  border-radius: 6px;
  border: 1px solid transparent;
  cursor: help;
}
.sev-good { color: var(--good); background: var(--good-bg); border-color: rgba(16,185,129,0.28); }
.sev-warn { color: var(--warn); background: var(--warn-bg); border-color: rgba(245,158,11,0.30); }
.sev-bad  { color: var(--bad);  background: var(--bad-bg);  border-color: rgba(244,63,94,0.30); }
.sev-info { color: var(--info); background: var(--info-bg); border-color: rgba(148,163,184,0.30); }

.pill {
  display: inline-block;
  font-size: 10.5px;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 999px;
  letter-spacing: 0.03em;
  white-space: nowrap;
}
.badge-good { color: var(--good); background: var(--good-bg); }
.badge-warn { color: var(--warn); background: var(--warn-bg); }
.badge-bad  { color: var(--bad);  background: var(--bad-bg); }
.badge-info { color: var(--info); background: var(--info-bg); }
.pill-split { color: var(--accent); background: rgba(56, 189, 248, 0.14); }

.tone-good { color: var(--good); }
.tone-warn { color: var(--warn); }
.tone-bad  { color: var(--bad); }
.tone-muted { color: var(--text-muted); }
.tone-bg-good { background: var(--good); }
.tone-bg-warn { background: var(--warn); }
.tone-bg-bad  { background: var(--bad); }
.tone-bg-muted { background: var(--text-muted); }

/* Tables */
.table-wrap { overflow-x: auto; }
.wl-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
.wl-table th, .wl-table td {
  padding: 9px 10px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  white-space: nowrap;
}
.wl-table th {
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-sec);
  background: var(--bg-soft);
  position: sticky;
  top: 0;
  user-select: none;
}
.sortable-table th { cursor: pointer; }
.sortable-table th:hover { color: var(--text); }
.sortable-table th.sort-asc::after { content: " ▲"; font-size: 9px; }
.sortable-table th.sort-desc::after { content: " ▼"; font-size: 9px; }
.wl-table tbody tr:hover { background: var(--bg-hover); }
.model-cell { display: flex; align-items: center; gap: 8px; }
.num {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}
.strong { font-weight: 700; }
.muted { color: var(--text-muted); }

/* Charts Grid */
.charts-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
  margin-bottom: 20px;
}
@media (max-width: 960px) {
  .charts-grid { grid-template-columns: 1fr; }
}
.chart-card {
  background: var(--bg-elev);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px;
  box-shadow: var(--shadow);
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.chart-title { font-size: 15px; font-weight: 700; }
.chart-desc { font-size: 12px; color: var(--text-sec); margin: 0 0 4px; }
.chart-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 16px;
  padding-top: 6px;
  border-top: 1px solid var(--border);
  font-size: 12px;
}
.legend-item { display: inline-flex; align-items: center; gap: 6px; color: var(--text-sec); }
.legend-dot { width: 9px; height: 9px; border-radius: 999px; display: inline-block; }
.legend-split { font-size: 10px; color: var(--accent); font-weight: 700; }

/* Inline SVG styles */
.wl-svg { width: 100%; height: auto; display: block; overflow: visible; }
.radar-svg { max-width: 390px; margin: 0 auto; }
.svg-grid { stroke: var(--border); stroke-width: 1; fill: none; }
.svg-grid-faint { stroke: var(--border); stroke-opacity: 0.55; stroke-width: 1; }
.svg-grid-outer { stroke: var(--border-strong); stroke-width: 1.2; fill: none; }
.svg-axis { stroke: var(--border-strong); stroke-width: 1.2; }
.svg-zebra { fill: var(--bg-soft); fill-opacity: 0.45; }
.svg-tick { fill: var(--text-muted); font-size: 10.5px; font-family: var(--font-mono); }
.svg-axis-label { fill: var(--text); font-size: 12.5px; font-weight: 700; }
.svg-row-label { fill: var(--text); font-size: 12px; font-weight: 600; }
.svg-cat { fill: var(--text); font-size: 11.5px; font-weight: 600; }
.svg-val-sm { fill: var(--text); font-size: 10.5px; font-weight: 700; font-family: var(--font-mono); }
.svg-sub { fill: var(--text-sec); font-size: 12px; }
.svg-sub-xs { fill: var(--text-muted); font-size: 10px; }
.svg-title { fill: var(--text); font-size: 14px; font-weight: 700; }
.svg-empty-box { fill: var(--bg-soft); stroke: var(--border); stroke-dasharray: 4 4; }
.svg-ideal-band { fill: rgba(16, 185, 129, 0.10); }
.svg-ideal-line { stroke: #10b981; stroke-width: 1.8; stroke-dasharray: 5 3; }
.svg-ideal-label { fill: #10b981; font-size: 10.5px; font-weight: 700; letter-spacing: 0.04em; }
.svg-revisit-line { stroke: var(--border-strong); stroke-width: 1; stroke-dasharray: 4 4; }
.svg-floor-tick { stroke: #f43f5e; stroke-width: 2.5; }
.svg-est-diamond { fill: #38bdf8; stroke: var(--bg-elev); stroke-width: 1.2; }
.svg-key-raw { fill: var(--text-muted); fill-opacity: 0.35; stroke: var(--text-muted); stroke-width: 1; }
.svg-dot { stroke: var(--bg-elev); stroke-width: 1.5; cursor: pointer; transition: r 0.12s; }
.svg-scatter-dot { stroke: var(--bg-elev); stroke-width: 1.2; cursor: pointer; }
.svg-bar { cursor: pointer; transition: opacity 0.12s; }
.svg-bar:hover { opacity: 0.85; }

/* Smoking Gun Cards */
.sg-grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 16px;
}
.sg-card {
  background: var(--bg-soft);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 15px 16px;
}
.sg-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 10px;
  margin-bottom: 12px;
}
.sg-title { margin-top: 6px; font-size: 15.5px; }
.sg-desc { margin: 4px 0 0; font-size: 12.5px; color: var(--text-sec); }
.case-code {
  font-family: var(--font-mono);
  font-size: 11.5px;
  color: var(--text-sec);
  background: var(--bg-elev);
  border: 1px solid var(--border);
  padding: 2px 7px;
  border-radius: 6px;
  margin-left: 6px;
}
.proto-pill {
  display: inline-block;
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  padding: 2px 8px;
  border-radius: 6px;
  background: rgba(56, 189, 248, 0.16);
  color: var(--accent);
}
.proto-null_action { background: var(--bad-bg); color: var(--bad); }
.proto-loop360 { background: var(--warn-bg); color: var(--warn); }
.proto-drift { background: rgba(168, 85, 247, 0.16); color: #a855f7; }
.proto-counterfactual { background: rgba(99, 102, 241, 0.18); color: #818cf8; }
.sg-media-links { display: flex; gap: 8px; flex-wrap: wrap; }
.media-link {
  font-size: 12px;
  font-weight: 600;
  color: var(--accent);
  text-decoration: none;
  border: 1px solid var(--border-strong);
  background: var(--bg-elev);
  padding: 5px 10px;
  border-radius: 8px;
}
.media-link:hover { background: var(--bg-hover); }
.sg-models {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 12px;
}
.sg-model-row {
  background: var(--bg-elev);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px;
}
.sg-model-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
  font-size: 12px;
}
.sg-model-name { display: inline-flex; align-items: center; gap: 6px; font-weight: 700; }
.sg-callout { font-size: 11px; color: var(--text-sec); text-align: right; }
.filmstrip {
  display: grid;
  gap: 6px;
}
.filmstrip.cols-2 { grid-template-columns: repeat(2, 1fr); }
.filmstrip.cols-3 { grid-template-columns: repeat(3, 1fr); }
.filmstrip.cols-4 { grid-template-columns: repeat(4, 1fr); }
.thumb-item {
  margin: 0;
  background: #000;
  border-radius: 6px;
  overflow: hidden;
  border: 1px solid var(--border);
}
.thumb-item img {
  display: block;
  width: 100%;
  aspect-ratio: 16 / 9;
  object-fit: cover;
}
.thumb-item figcaption {
  font-size: 10px;
  font-family: var(--font-mono);
  color: var(--text-sec);
  background: var(--bg-soft);
  padding: 3px 5px;
  text-align: center;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.thumb-missing {
  font-size: 11.5px;
  color: var(--text-muted);
  text-align: center;
  padding: 16px 8px;
  background: var(--bg-soft);
  border-radius: 6px;
  border: 1px dashed var(--border);
}

/* Explorer Controls */
.explorer-controls {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}
.search-input {
  background: var(--bg-soft);
  color: var(--text);
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  padding: 7px 12px;
  font-size: 13px;
  min-width: 240px;
  outline: none;
}
.search-input:focus { border-color: var(--accent); }
.filter-pills { display: flex; flex-wrap: wrap; gap: 6px; }
.fpill {
  cursor: pointer;
  background: var(--bg-soft);
  color: var(--text-sec);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 4px 11px;
  font-size: 12px;
  font-weight: 600;
}
.fpill.active {
  background: var(--accent);
  color: #fff;
  border-color: var(--accent);
}
.exp-row { cursor: pointer; }
.exp-detail-row td {
  background: var(--bg-soft);
  white-space: normal;
  padding: 12px 14px;
}
.exp-detail-box {
  display: grid;
  grid-template-columns: minmax(260px, 1.2fr) 1.8fr;
  gap: 16px;
  align-items: start;
}
@media (max-width: 820px) {
  .exp-detail-box { grid-template-columns: 1fr; }
}
.kv-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
  gap: 6px 12px;
  font-size: 11.5px;
}
.kv-item {
  background: var(--bg-elev);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 8px;
  display: flex;
  justify-content: space-between;
  gap: 8px;
}
.kv-k { color: var(--text-muted); overflow: hidden; text-overflow: ellipsis; }
.kv-v { font-family: var(--font-mono); font-weight: 600; }

/* Tooltip */
#wl-tooltip {
  position: fixed;
  z-index: 9999;
  pointer-events: none;
  background: rgba(15, 23, 42, 0.96);
  color: #f8fafc;
  border: 1px solid #334155;
  border-radius: 8px;
  padding: 6px 10px;
  font-size: 12px;
  max-width: 340px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
  opacity: 0;
  transition: opacity 0.1s;
}
footer {
  margin-top: 28px;
  text-align: center;
  color: var(--text-muted);
  font-size: 12px;
}
.empty-note { color: var(--text-muted); font-size: 13px; padding: 12px 0; }
"""

_JS = r"""
(function() {
  // Theme toggle
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  function applyTheme(t) {
    if (t === "light") {
      root.setAttribute("data-theme", "light");
      if (themeBtn) themeBtn.textContent = "Dark Mode";
    } else {
      root.removeAttribute("data-theme");
      if (themeBtn) themeBtn.textContent = "Light Mode";
    }
    try { localStorage.setItem("worldloop_viz_theme", t); } catch (e) {}
  }
  try {
    const saved = localStorage.getItem("worldloop_viz_theme");
    if (saved === "light" || saved === "dark") applyTheme(saved);
  } catch (e) {}
  if (themeBtn) {
    themeBtn.addEventListener("click", function() {
      const cur = root.getAttribute("data-theme") === "light" ? "light" : "dark";
      applyTheme(cur === "light" ? "dark" : "light");
    });
  }

  // Hover tooltips for SVG targets
  const tip = document.getElementById("wl-tooltip");
  if (tip) {
    document.addEventListener("mousemove", function(e) {
      const target = e.target.closest ? e.target.closest(".tip-target") : null;
      if (target && target.getAttribute("data-tip")) {
        tip.textContent = target.getAttribute("data-tip");
        tip.style.opacity = "1";
        const x = Math.min(window.innerWidth - 360, e.clientX + 14);
        const y = Math.max(10, e.clientY - 36);
        tip.style.left = Math.max(10, x) + "px";
        tip.style.top = y + "px";
      } else {
        tip.style.opacity = "0";
      }
    });
  }

  // Generic table sorting (leaderboard)
  document.querySelectorAll(".sortable-table").forEach(function(tbl) {
    const headers = tbl.querySelectorAll("thead th");
    headers.forEach(function(th, colIdx) {
      th.addEventListener("click", function() {
        const tbody = tbl.querySelector("tbody");
        const rows = Array.from(tbody.querySelectorAll("tr"));
        const isNum = th.getAttribute("data-type") === "num";
        const asc = !th.classList.contains("sort-asc");
        headers.forEach(function(h) { h.classList.remove("sort-asc", "sort-desc"); });
        th.classList.add(asc ? "sort-asc" : "sort-desc");
        rows.sort(function(a, b) {
          const ca = a.children[colIdx];
          const cb = b.children[colIdx];
          if (isNum) {
            const va = parseFloat(ca.getAttribute("data-val") || ca.textContent);
            const vb = parseFloat(cb.getAttribute("data-val") || cb.textContent);
            const na = isNaN(va) ? -1e9 : va;
            const nb = isNaN(vb) ? -1e9 : vb;
            return asc ? na - nb : nb - na;
          }
          return asc
            ? ca.textContent.localeCompare(cb.textContent)
            : cb.textContent.localeCompare(ca.textContent);
        });
        rows.forEach(function(r) { tbody.appendChild(r); });
      });
    });
  });

  // Optional split filter (when Core + OOD combined)
  document.querySelectorAll(".split-pill-btn").forEach(function(btn) {
    btn.addEventListener("click", function() {
      const sp = btn.getAttribute("data-split-filter");
      document.querySelectorAll(".split-pill-btn").forEach(function(b) { b.classList.remove("active"); });
      btn.classList.add("active");
      document.querySelectorAll(".scorecard[data-split], #leaderboard-table tbody tr[data-split]").forEach(function(el) {
        el.style.display = (sp === "ALL" || el.getAttribute("data-split") === sp) ? "" : "none";
      });
    });
  });

  // Interactive Per-Case Explorer
  const dataEl = document.getElementById("explorer-data");
  const expBody = document.getElementById("explorer-tbody");
  if (!dataEl || !expBody) return;
  let allRows = [];
  try { allRows = JSON.parse(dataEl.textContent || "[]"); } catch (e) { allRows = []; }

  let activeProto = "ALL";
  let activeModel = "ALL";
  let searchQ = "";
  let sortKey = "case_id";
  let sortAsc = true;
  const openSet = new Set();

  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function fmtV(v, d) {
    if (v === null || v === undefined || typeof v !== "number" || !isFinite(v)) return "—";
    return d !== undefined ? v.toFixed(d) : (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3));
  }

  function renderExplorer() {
    const q = searchQ.trim().toLowerCase();
    let filtered = allRows.filter(function(r) {
      if (activeProto !== "ALL" && r.protocol !== activeProto) return false;
      if (activeModel !== "ALL" && r.model !== activeModel) return false;
      if (q && !(r.case_id.toLowerCase().includes(q) || r.model.toLowerCase().includes(q) || r.protocol.toLowerCase().includes(q))) {
        return false;
      }
      return true;
    });

    filtered.sort(function(a, b) {
      const va = a[sortKey];
      const vb = b[sortKey];
      if (typeof va === "number" || typeof vb === "number") {
        const na = (typeof va === "number" && isFinite(va)) ? va : -1e9;
        const nb = (typeof vb === "number" && isFinite(vb)) ? vb : -1e9;
        return sortAsc ? na - nb : nb - na;
      }
      return sortAsc
        ? String(va || "").localeCompare(String(vb || ""))
        : String(vb || "").localeCompare(String(va || ""));
    });

    const countEl = document.getElementById("explorer-count");
    if (countEl) countEl.textContent = filtered.length + " / " + allRows.length + " rows";

    const frag = document.createDocumentFragment();
    filtered.forEach(function(r) {
      const rowKey = r.model + "::" + r.case_id;
      const isOpen = openSet.has(rowKey);
      const tr = document.createElement("tr");
      tr.className = "exp-row";
      const yawTxt = (typeof r.integrated_yaw_deg === "number" && isFinite(r.integrated_yaw_deg))
        ? r.integrated_yaw_deg.toFixed(0) + "°"
        : "—";
      tr.innerHTML =
        '<td class="model-cell"><span class="model-swatch" style="background:' + escHtml(r.color) + '"></span>' + escHtml(r.model) + "</td>" +
        '<td><code>' + escHtml(r.case_id) + "</code></td>" +
        '<td><span class="proto-pill proto-' + escHtml(r.protocol) + '">' + escHtml(r.protocol_label) + "</span></td>" +
        '<td class="num">' + fmtV(r.flow_cos, 3) + "</td>" +
        '<td class="num">' + fmtV(r.flow_gain_score, 3) + "</td>" +
        '<td class="num">' + yawTxt + "</td>" +
        '<td class="num">' + fmtV(r.revisit_dino_norm, 3) + ' <span class="muted">(' + fmtV(r.revisit_dino, 2) + ")</span></td>" +
        '<td class="num">' + fmtV(r.revisit_dino_est_pose, 2) + "</td>" +
        '<td class="num">' + fmtV(r.null_motion_px, 1) + "</td>" +
        '<td class="num">' + fmtV(r.chunk_boundary_dino_jump, 3) + "</td>" +
        '<td class="muted">' + (isOpen ? "▾" : "▸") + "</td>";

      tr.addEventListener("click", function() {
        if (openSet.has(rowKey)) openSet.delete(rowKey);
        else openSet.add(rowKey);
        renderExplorer();
      });
      frag.appendChild(tr);

      if (isOpen) {
        const dtr = document.createElement("tr");
        dtr.className = "exp-detail-row";
        let thumbsHtml = '<div class="thumb-missing">No embedded filmstrip for this row</div>';
        if (r.thumbs && r.thumbs.length) {
          thumbsHtml = '<div class="filmstrip cols-' + r.thumbs.length + '">' +
            r.thumbs.map(function(t) {
              return '<figure class="thumb-item"><img src="' + t.data_uri + '" alt="frame"/><figcaption>' + escHtml(t.label) + "</figcaption></figure>";
            }).join("") + "</div>";
        }
        const kvItems = Object.keys(r.metrics || {}).sort().map(function(k) {
          const val = r.metrics[k];
          const vstr = (typeof val === "number") ? fmtV(val, Math.abs(val) >= 10 ? 2 : 4) : String(val);
          return '<div class="kv-item"><span class="kv-k">' + escHtml(k) + '</span><span class="kv-v">' + escHtml(vstr) + "</span></div>";
        }).join("");
        const sched = r.schedule ? '<div style="margin-bottom:8px;font-size:12px;color:var(--text-sec)">Schedule: <code>' + escHtml(r.schedule) + "</code></div>" : "";
        dtr.innerHTML = '<td colspan="11">' + sched +
          '<div class="exp-detail-box"><div>' + thumbsHtml + '</div><div class="kv-grid">' + kvItems + "</div></div></td>";
        frag.appendChild(dtr);
      }
    });

    expBody.innerHTML = "";
    expBody.appendChild(frag);
  }

  const searchEl = document.getElementById("explorer-search");
  if (searchEl) {
    searchEl.addEventListener("input", function() {
      searchQ = searchEl.value;
      renderExplorer();
    });
  }
  document.querySelectorAll(".proto-filter-btn").forEach(function(btn) {
    btn.addEventListener("click", function() {
      activeProto = btn.getAttribute("data-proto");
      document.querySelectorAll(".proto-filter-btn").forEach(function(b) { b.classList.remove("active"); });
      btn.classList.add("active");
      renderExplorer();
    });
  });
  const modelSel = document.getElementById("explorer-model-select");
  if (modelSel) {
    modelSel.addEventListener("change", function() {
      activeModel = modelSel.value;
      renderExplorer();
    });
  }
  document.querySelectorAll("#explorer-table thead th[data-sort]").forEach(function(th) {
    th.addEventListener("click", function() {
      const k = th.getAttribute("data-sort");
      if (sortKey === k) sortAsc = !sortAsc;
      else { sortKey = k; sortAsc = (k === "case_id" || k === "model" || k === "protocol"); }
      document.querySelectorAll("#explorer-table thead th").forEach(function(h) { h.classList.remove("sort-asc", "sort-desc"); });
      th.classList.add(sortAsc ? "sort-asc" : "sort-desc");
      renderExplorer();
    });
  });

  renderExplorer();
})();
"""


def generate_html_report(
    run_dirs: str | pathlib.Path | Mapping[str, str | pathlib.Path] | Sequence[str | pathlib.Path | tuple[str, str | pathlib.Path]],
    output_path: str | pathlib.Path,
    *,
    cases_json: str | pathlib.Path | None = None,
    title: str = "WorldLoop Diagnostic Report",
    embed_thumbnails: bool = True,
    max_smoking_guns: int = 5,
    max_explorer_thumb_cases: int = 32,
    comparison_media: Mapping[str, Mapping[str, str]] | None = None,
) -> str:
    """Generate a self-contained single-file interactive HTML diagnostic report.

    Parameters
    ----------
    run_dirs:
        Single run directory (single-model "体检报告" mode) or mapping/list of
        ``(label, run_dir)`` / ``"label=path"`` entries (comparative leaderboard mode).
    output_path:
        Destination ``.html`` file path.
    cases_json:
        Optional path to ``cases.json`` for action schedule display in the case explorer.
    title:
        Report title rendered in the header and ``<title>``.
    embed_thumbnails:
        If True, embeds compact base64 JPEG filmstrip thumbnails from rollout videos/frames.
    max_smoking_guns:
        Maximum auto-selected smoking-gun failure cards (one per protocol).
    max_explorer_thumb_cases:
        Cap on unique cases that embed thumbnails inside the expandable per-case explorer.
    comparison_media:
        Optional mapping ``{case_id: {"gif": rel_path, "mp4": rel_path}}`` linked from
        smoking-gun cards (used automatically by ``generate_showcase_pack``).
    """
    runs = load_runs(run_dirs)
    cases_index = load_cases_index(cases_json)
    out_p = pathlib.Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    verdict_title, verdict_text = _build_verdict_summary(runs)
    splits = sorted({r.split for r in runs})
    protos_present = sorted(
        {p for r in runs for p in r.per_protocol.keys()},
        key=lambda p: (PROTOCOL_ORDER.index(p) if p in PROTOCOL_ORDER else 99, p),
    )
    proto_ver = runs[0].protocol_version if runs else "0.3.0"
    total_cases_chip = (
        f"{runs[0].n_cases} cases"
        if len({r.n_cases for r in runs}) == 1 and runs
        else f"{min(r.n_cases for r in runs)}–{max(r.n_cases for r in runs)} cases" if runs else "0 cases"
    )
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    # Charts
    legend_html = render_legend_html(runs)
    radar_svg = svg_radar_chart(runs)
    proto_svg = svg_protocol_bars(runs)
    gain_svg = svg_gain_calibration_chart(runs)
    floor_svg = svg_memory_floor_chart(runs)
    decay_svg = svg_drift_decay_chart(runs)

    # Smoking Guns
    smoking_guns = select_smoking_gun_cases(runs, max_cases=max_smoking_guns)
    resolved_media: dict[str, dict[str, str]] | None = (
        {str(k): dict(v) for k, v in comparison_media.items()} if comparison_media is not None else None
    )
    if resolved_media is None and smoking_guns:
        discovered: dict[str, dict[str, str]] = {}
        for sg in smoking_guns:
            cid = sg["case_id"]
            proto = sg["protocol"]
            found: dict[str, str] = {}
            for fmt in ("gif", "mp4"):
                fname = f"compare_{proto}_{cid}.{fmt}"
                if (out_p.parent / fname).is_file():
                    found[fmt] = fname
            if found:
                discovered[cid] = found
        if discovered:
            resolved_media = discovered
    sg_html = _render_smoking_guns(runs, smoking_guns, embed_thumbnails=embed_thumbnails, comparison_media=resolved_media)

    # Counterfactual breakdown
    cf_section_html = _render_cf_table(runs)

    # Explorer payload
    explorer_rows = _build_explorer_payload(
        runs,
        cases_index=cases_index,
        embed_thumbnails=embed_thumbnails,
        max_thumb_cases=max_explorer_thumb_cases,
    )

    # Split filter pills when multiple splits exist
    split_bar_html = ""
    if len(splits) > 1:
        sp_btns = ['<button type="button" class="fpill split-pill-btn active" data-split-filter="ALL">All Splits</button>']
        for sp in splits:
            sp_btns.append(f'<button type="button" class="fpill split-pill-btn" data-split-filter="{_esc(sp)}">{_esc(sp)}</button>')
        split_bar_html = f'<div class="split-filter-bar"><span>Filter Split:</span>{"".join(sp_btns)}</div>'

    # Explorer protocol filter pills
    proto_pills = ['<button type="button" class="fpill proto-filter-btn active" data-proto="ALL">All</button>']
    for p in protos_present:
        proto_pills.append(
            f'<button type="button" class="fpill proto-filter-btn" data-proto="{_esc(p)}">'
            f'{_esc(PROTOCOL_LABELS.get(p, p))}</button>'
        )

    model_opts = ['<option value="ALL">All Models</option>'] + [
        f'<option value="{_esc(r.label)}">{_esc(r.label)}</option>' for r in runs
    ]

    mode_badge = "Single-Model Checkup" if len(runs) == 1 else f"{len(runs)}-Model Audit"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{_esc(title)}</title>
<style>{_CSS}</style>
</head>
<body>
<div id="wl-tooltip" role="tooltip"></div>
<div class="container">
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">WL</div>
      <div>
        <div class="brand-kicker">WorldLoop Diagnostic Report · v{_esc(proto_ver)}</div>
        <h1>{_esc(title)}</h1>
      </div>
    </div>
    <div class="topbar-actions">
      <span class="meta-chip">{_esc(mode_badge)}</span>
      <span class="meta-chip">{_esc(" + ".join(splits) or "Core")} · {_esc(total_cases_chip)}</span>
      <span class="meta-chip">{_esc(timestamp)}</span>
      <button type="button" id="theme-toggle" class="btn-theme">Light Mode</button>
    </div>
  </header>

  <section class="verdict-banner">
    <div class="verdict-title">{_esc(verdict_title)}</div>
    <p class="verdict-text">{_esc(verdict_text)}</p>
  </section>

  {split_bar_html}
  {_render_scorecards(runs)}

  <section class="card">
    <div class="section-head">
      <h2>Executive Comparison Table</h2>
      <p class="section-sub">Click any column header to sort · Rev DINO shows Floor-Normalized / Raw / Flow-Integrated Est-Pose.</p>
    </div>
    {_render_comparison_table(runs)}
  </section>

  <section class="charts-grid">
    <div class="chart-card">
      <div class="chart-title">4-Pillar Capability Radar</div>
      <p class="chart-desc">Control, Memory, Stability, and Causality on an absolute 0–100 analytic scale.</p>
      {radar_svg}
      {legend_html}
    </div>
    <div class="chart-card">
      <div class="chart-title">Protocol Diagnostic Breakdown</div>
      <p class="chart-desc">Per-protocol composite performance (0–100); hover any bar for raw flow &amp; revisit metrics.</p>
      {proto_svg}
      {legend_html}
    </div>
    <div class="chart-card">
      <div class="chart-title">Gain Calibration &amp; Rotation Overshoot</div>
      <p class="chart-desc">Observed optical-flow rotation vs commanded 360° target; dots mark individual scenes.</p>
      {gain_svg}
    </div>
    <div class="chart-card">
      <div class="chart-title">Memory Floor Illusion Audit (Raw vs Normalized vs Est-Pose)</div>
      <p class="chart-desc">Exposes high raw similarity sitting on the negative-pair floor (red tick) and rules out pure gain offset (blue diamond).</p>
      {floor_svg}
    </div>
  </section>

  <section class="card">
    <div class="section-head">
      <h2>Rollout Memory Retention &amp; Multi-Loop Decay</h2>
      <p class="section-sub">DINOv2 similarity to conditioning frame across time / consecutive 360° loops.</p>
    </div>
    {decay_svg}
    {legend_html}
  </section>

  <section class="card">
    <div class="section-head">
      <h2>Smoking Gun Failure Cases</h2>
      <p class="section-sub">Auto-selected highest-contrast failures per protocol with Start / Mid / Revisit filmstrips.</p>
    </div>
    {sg_html}
  </section>

  {cf_section_html}

  <section class="card">
    <div class="section-head">
      <h2>Interactive Per-Case Explorer</h2>
      <p class="section-sub">Click any row to inspect full raw metrics and rollout filmstrip · <span id="explorer-count" class="num"></span></p>
    </div>
    <div class="explorer-controls">
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
        <input id="explorer-search" class="search-input" type="search" placeholder="Search case_id, scene, model..."/>
        <select id="explorer-model-select" class="search-input" style="min-width:150px">
          {"".join(model_opts)}
        </select>
      </div>
      <div class="filter-pills">{"".join(proto_pills)}</div>
    </div>
    <div class="table-wrap">
      <table class="wl-table" id="explorer-table">
        <thead>
          <tr>
            <th data-sort="model">Model</th>
            <th data-sort="case_id" class="sort-asc">Case ID</th>
            <th data-sort="protocol">Protocol</th>
            <th data-sort="flow_cos">Flow Cos</th>
            <th data-sort="flow_gain_score">Gain</th>
            <th data-sort="integrated_yaw_deg">Est Yaw</th>
            <th data-sort="revisit_dino_norm">Rev Norm (Raw)</th>
            <th data-sort="revisit_dino_est_pose">Est-Pose</th>
            <th data-sort="null_motion_px">Null px/f</th>
            <th data-sort="chunk_boundary_dino_jump">Seam Jump</th>
            <th></th>
          </tr>
        </thead>
        <tbody id="explorer-tbody"></tbody>
      </table>
    </div>
  </section>

  <footer>
    Generated offline by <strong>WorldLoop Viz</strong> · Zero external CDN dependencies · World Score = C<sup>0.30</sup> · M<sup>0.30</sup> · S<sup>0.20</sup> · Ca<sup>0.20</sup> (4-pillar weighted geometric mean)
  </footer>
</div>

<script id="explorer-data" type="application/json">{_safe_json_for_script(explorer_rows)}</script>
<script>{_JS}</script>
</body>
</html>
"""

    out_p.write_text(doc, encoding="utf-8")
    return str(out_p)
