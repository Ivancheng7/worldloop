"""Data loading, schema normalization, integrity auditing, and diagnostics for WorldLoop viz.

Gracefully supports both current v0.3 ``metrics.json`` schemas and upcoming v0.3/v0.4
extensions (``aggregate.frame_integrity``, ``revisit_dino_est_pose``, ``rollout_dino_auc``,
``drift_loop{1,2,3}_dino``, ``recon_dino``, ``recon_ssim``, 4-pillar ``*_score`` fields,
and ``s_per_video_s``).
"""

from __future__ import annotations

import base64
import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from ..metrics.protocol import summarize_frame_integrity
from ..report import (
    ASR_HALF,
    CF_NULL_DRIFT_HALF,
    CF_SEP_REF,
    CHUNK_JUMP_FAIL,
    CHUNK_PROTOS,
    CONTROL_PROTOS,
    DRIFT_FAIL,
    LATENCY_FAIL,
    MEMORY_PROTOS,
    NULL_MOTION_FAIL,
    WORLD_SCORE_WEIGHTS,
    _composite_world_score,
    _extract as report_extract,
    group_scores as report_group_scores,
)

# ---------------------------------------------------------------------------
# Constants aligned with WorldLoop v0.3 scoring semantics
# ---------------------------------------------------------------------------
PROTOCOL_ORDER = (
    "loop360",
    "occlusion",
    "null_action",
    "drift",
    "counterfactual",
    "pitch_ud",
    "pitch_occlusion",
    "look_away",
)
PROTOCOL_LABELS = {
    "loop360": "Loop 360°",
    "occlusion": "Occlusion",
    "null_action": "Null Action",
    "drift": "Long Drift (18s)",
    "counterfactual": "Counterfactual",
    "pitch_ud": "Pitch Up/Down",
    "pitch_occlusion": "Pitch Occlusion",
    "look_away": "Look Away",
}

# Colorblind-safe palette (Okabe-Ito / Tailwind balanced for both dark and light themes)
_SEMANTIC_COLORS = [
    ("oracle", "#10b981"),     # Emerald
    ("static", "#64748b"),     # Slate
    ("yume", "#f59e0b"),       # Amber
    ("wan", "#6366f1"),        # Indigo
    ("matrix", "#06b6d4"),     # Cyan
    ("worldplay", "#f43f5e"),  # Rose
    ("lingbot", "#14b8a6"),    # Teal
    ("oasis", "#a855f7"),      # Purple
    ("camera", "#ec4899"),     # Pink
]
_FALLBACK_COLORS = [
    "#0ea5e9",
    "#f97316",
    "#8b5cf6",
    "#ec4899",
    "#14b8a6",
    "#eab308",
    "#ef4444",
    "#22c55e",
]
_VARIANT_COLORS = [
    "#059669",
    "#475569",
    "#ea580c",
    "#4f46e5",
    "#0891b2",
    "#e11d48",
    "#0d9488",
    "#9333ea",
]


def is_finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def clip01(x: Any) -> float | None:
    if not is_finite(x):
        return None
    return float(max(0.0, min(1.0, float(x))))


def fmt_num(v: Any, digits: int | None = None, dash: str = "—") -> str:
    if not is_finite(v):
        return dash
    fv = float(v)
    if digits is not None:
        return f"{fv:.{digits}f}"
    if abs(fv) >= 100:
        return f"{fv:.0f}"
    if abs(fv) >= 10:
        return f"{fv:.1f}"
    if abs(fv) >= 1:
        return f"{fv:.2f}"
    return f"{fv:.3f}"


def fmt_score(v: Any, dash: str = "—") -> str:
    if not is_finite(v):
        return dash
    return f"{float(v):.1f}"


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, pathlib.Path):
        return str(obj)
    return obj


# ---------------------------------------------------------------------------
# Run specs & color assignment
# ---------------------------------------------------------------------------
def resolve_run_specs(
    run_dirs: str | pathlib.Path | Mapping[str, str | pathlib.Path] | Sequence[str | pathlib.Path | tuple[str, str | pathlib.Path]],
) -> list[tuple[str, pathlib.Path]]:
    """Normalize flexible run-dir inputs into an ordered list of ``(label, Path)``."""
    out: list[tuple[str, pathlib.Path]] = []
    if isinstance(run_dirs, (str, pathlib.Path)):
        s = str(run_dirs)
        if "=" in s and not pathlib.Path(s).exists():
            label, path_s = s.split("=", 1)
            out.append((label.strip(), pathlib.Path(path_s.strip())))
        else:
            p = pathlib.Path(s)
            out.append((p.name, p))
        return out

    if isinstance(run_dirs, Mapping):
        for k, v in run_dirs.items():
            out.append((str(k), pathlib.Path(v)))
        return out

    for item in run_dirs:
        if isinstance(item, tuple) and len(item) == 2:
            out.append((str(item[0]), pathlib.Path(item[1])))
        else:
            s = str(item)
            if "=" in s and not pathlib.Path(s).exists():
                label, path_s = s.split("=", 1)
                out.append((label.strip(), pathlib.Path(path_s.strip())))
            else:
                p = pathlib.Path(s)
                out.append((p.name, p))
    return out


def assign_model_colors(labels: Sequence[str]) -> dict[str, str]:
    """Assign distinct colorblind-safe colors with semantic defaults for known models."""
    assigned: dict[str, str] = {}
    used: set[str] = set()
    fb_idx = 0
    for lbl in labels:
        low = lbl.lower()
        chosen: str | None = None
        for idx, (prefix, hex_color) in enumerate(_SEMANTIC_COLORS):
            if prefix in low:
                if hex_color not in used:
                    chosen = hex_color
                elif _VARIANT_COLORS[idx] not in used:
                    chosen = _VARIANT_COLORS[idx]
                break
        if chosen is None:
            while fb_idx < len(_FALLBACK_COLORS) and _FALLBACK_COLORS[fb_idx] in used:
                fb_idx += 1
            chosen = _FALLBACK_COLORS[fb_idx % len(_FALLBACK_COLORS)]
            fb_idx += 1
        assigned[lbl] = chosen
        used.add(chosen)
    return assigned


def infer_split(label: str, run_dir: pathlib.Path, metrics: dict) -> str:
    agg = metrics.get("aggregate") or {}
    if isinstance(agg.get("split"), str) and agg["split"].strip():
        return agg["split"].strip()
    low = f"{label} {run_dir.name}".lower()
    if "_ood" in low or "-ood" in low or low.endswith(" ood") or "ood" == low:
        return "OOD"
    return "Core"


def is_baseline_model(
    label: str,
    integrity: str | Mapping[str, Any] = "",
    scores: dict | None = None,
) -> bool:
    low = label.lower()
    if "oracle" in low or "static" in low:
        return True
    if isinstance(integrity, Mapping):
        if bool(integrity.get("intentional_freeze")) or str(integrity.get("status", "")).upper() == "INTENTIONAL_FREEZE":
            return True
    elif str(integrity).upper() == "INTENTIONAL_FREEZE":
        return True
    if scores:
        c = scores.get("control")
        m = scores.get("memory")
        if is_finite(c) and is_finite(m) and float(c) >= 92.0 and float(m) >= 92.0:
            return True
    return False


# ---------------------------------------------------------------------------
# Integrity audit (delegates to canonical worldloop.metrics.protocol)
# ---------------------------------------------------------------------------
def _load_case_meta(run_dir: pathlib.Path, case_id: str) -> dict:
    p = run_dir / case_id / "meta.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def audit_frame_integrity(
    run_dir: pathlib.Path,
    metrics: dict,
    per_case: list[dict],
) -> dict[str, Any]:
    """Audit exporter frame duplication / rewound playback bugs.

    Delegates to ``worldloop.metrics.protocol.summarize_frame_integrity`` and respects
    ``aggregate.frame_integrity`` when supplied, guaranteeing exact status alignment
    (``PASS`` / ``FLAGGED`` / ``UNVERIFIED``, honoring ``intentional_freeze``) with
    ``worldloop/report.py`` and ``leaderboard_v03.json``.
    """
    meta_by_id: dict[str, dict] = {}
    for row in per_case:
        cid = str(row.get("case_id") or "")
        if not cid:
            continue
        meta = _load_case_meta(run_dir, cid)
        if meta:
            if "intentional_freeze" not in meta and str(meta.get("model", "")).lower() == "static":
                meta = dict(meta)
                meta["intentional_freeze"] = True
            meta_by_id[cid] = meta

    computed = summarize_frame_integrity(per_case, meta_by_id=meta_by_id)
    agg = metrics.get("aggregate") or {}
    agg_fi = agg.get("frame_integrity") if isinstance(agg.get("frame_integrity"), dict) else None

    if agg_fi is not None and str(agg_fi.get("status") or "").upper() in ("PASS", "FLAGGED", "UNVERIFIED"):
        status = str(agg_fi["status"]).upper()
        base = dict(computed)
        base.update(agg_fi)
        base["status"] = status
        # Normalize legacy/external aliases if present
        if not is_finite(agg_fi.get("n_flagged")):
            alias_nf = agg_fi.get("n_flagged_cases")
            if not is_finite(alias_nf):
                alias_nf = agg_fi.get("n_broken")
            if is_finite(alias_nf):
                base["n_flagged"] = int(alias_nf)
        if status == "FLAGGED" and int(base.get("n_flagged") or 0) <= 0:
            base["n_flagged"] = max(1, len(base.get("flagged_cases") or []))
        if not is_finite(agg_fi.get("n_checked")) and int(base.get("n_checked") or 0) <= 0:
            base["n_checked"] = len(per_case)
        if status == "FLAGGED":
            base["checked"] = True
            base["passed"] = False
        elif status == "PASS":
            base["checked"] = True
            base["passed"] = True
        else:
            base["checked"] = False
            base["passed"] = None
    else:
        base = dict(computed)
        status = str(base.get("status") or "UNVERIFIED").upper()

    n_checked = int(base.get("n_checked") or 0)
    n_frozen = int(base.get("n_intentional_freeze") or 0)
    n_flagged = int(base.get("n_flagged") or 0)
    intentional_freeze = bool(
        (isinstance(agg_fi, dict) and agg_fi.get("intentional_freeze"))
        or (n_checked > 0 and n_frozen == n_checked)
    )
    max_rewound_ratio = float(base.get("max_rewound_frame_ratio") or 0.0)
    flagged_details = list(base.get("flagged_details") or [])
    max_rewound_deg = max(
        (float(d.get("rewound_motion_deg") or 0.0) for d in flagged_details if isinstance(d, dict)),
        default=0.0,
    )
    if max_rewound_deg == 0.0 and status == "FLAGGED":
        max_rewound_deg = max(
            (
                float(r.get("rewound_motion_deg") or 0.0)
                for r in per_case
                if not bool((meta_by_id.get(str(r.get("case_id") or "")) or {}).get("intentional_freeze"))
                and not bool(r.get("intentional_freeze"))
            ),
            default=0.0,
        )

    if status == "FLAGGED":
        badge = f"FLAGGED ({n_flagged}/{n_checked})" if n_checked > 0 else "FLAGGED"
        summary = (
            f"{n_flagged}/{n_checked} case(s) replayed frozen/stale frames while camera moved "
            f"(peak {max_rewound_ratio * 100:.1f}% rewound frames"
            + (f", {max_rewound_deg:.0f}° lost motion)." if max_rewound_deg > 0 else ").")
        )
    elif status == "PASS":
        badge = "PASS"
        if intentional_freeze:
            summary = f"Passed audit (intentional frozen-frame baseline across all {n_checked} cases)."
        else:
            summary = f"All {n_checked} rollouts passed frame-integrity audit (0 silent replays)."
    else:
        badge = "UNVERIFIED"
        summary = "Legacy metrics.json without per-frame replay integrity fields."

    base.update(
        {
            "status": status,
            "badge": badge,
            "intentional_freeze": intentional_freeze,
            "n_flagged": n_flagged,
            "n_checked": n_checked,
            "n_intentional_freeze": n_frozen,
            "max_rewound_ratio": max_rewound_ratio,
            "max_rewound_motion_deg": max_rewound_deg,
            "summary": summary,
        }
    )
    return base


# ---------------------------------------------------------------------------
# Metric extraction & 4-pillar scoring (compatible with v0.2, v0.3, v0.3+)
# ---------------------------------------------------------------------------
def _mean_finite(vals: Iterable[Any]) -> float | None:
    xs = [float(v) for v in vals if is_finite(v)]
    return float(np.mean(xs)) if xs else None


def _enrich_per_protocol(agg_pp: dict[str, dict], per_case: list[dict]) -> dict[str, dict]:
    """Merge aggregate.per_protocol with additional v0.3 metrics averaged from per_case."""
    merged: dict[str, dict] = {}
    by_proto: dict[str, list[dict]] = {}
    for row in per_case:
        p = row.get("protocol")
        if p:
            by_proto.setdefault(str(p), []).append(row)

    all_protos = set(agg_pp.keys()) | set(by_proto.keys())
    extra_keys = (
        "flow_cos",
        "flow_cos_signed",
        "flow_gain_score",
        "flow_gain_signed",
        "flow_mag_ratio",
        "axis_purity",
        "switch_latency_frames",
        "integrated_yaw_deg",
        "commanded_yaw_deg",
        "integrated_pitch_deg",
        "commanded_pitch_deg",
        "revisit_dino",
        "revisit_dino_floor",
        "revisit_dino_norm",
        "revisit_dino_est_pose",
        "revisit_ssim",
        "revisit_ssim_floor",
        "revisit_ssim_norm",
        "revisit_ssim_est_pose",
        "revisit_lpips",
        "permanence_dino",
        "permanence_dino_floor",
        "permanence_dino_norm",
        "drift_slope_per_s",
        "drift_final",
        "drift_loop1_dino",
        "drift_loop2_dino",
        "drift_loop3_dino",
        "rollout_dino_auc",
        "recon_dino",
        "recon_ssim",
        "null_motion_px",
        "null_dino_drift",
        "chunk_boundary_dino_jump",
        "motion_px_per_frame",
        "rewound_frames",
        "rewound_frame_ratio",
    )

    for proto in sorted(all_protos, key=lambda x: (PROTOCOL_ORDER.index(x) if x in PROTOCOL_ORDER else 99, x)):
        base = dict(agg_pp.get(proto) or {})
        rows = by_proto.get(proto) or []
        if "n_cases" not in base and rows:
            base["n_cases"] = len(rows)
        for k in extra_keys:
            if not is_finite(base.get(k)) and rows:
                m = _mean_finite(r.get(k) for r in rows)
                if m is not None:
                    base[k] = m
        merged[proto] = base
    return merged


def _case_weighted_mean(
    key: str,
    protos: tuple[str, ...],
    per_case: list[dict],
    per_proto: dict[str, dict],
) -> float | None:
    if per_case:
        pset = set(protos)
        vals = [
            float(r[key])
            for r in per_case
            if r.get("protocol") in pset and is_finite(r.get(key))
        ]
        if vals:
            return float(np.mean(vals))
    w_sum = 0.0
    v_sum = 0.0
    for p in protos:
        s = per_proto.get(p)
        if isinstance(s, dict) and is_finite(s.get(key)):
            raw_n = s.get("n_cases")
            w = float(raw_n) if is_finite(raw_n) and float(raw_n) > 0.0 else 1.0
            v_sum += w * float(s[key])
            w_sum += w
    return float(v_sum / w_sum) if w_sum > 0.0 else None


def _extract_raw_summary(
    per_proto: dict[str, dict],
    agg: dict,
    per_case: list[dict],
    metrics: dict | None = None,
) -> dict[str, float | None]:
    """Extract case-weighted summary metrics directly aligned with ``worldloop.report._extract``."""
    m_dict = metrics if metrics is not None else {"per_case": per_case, "aggregate": agg}
    row: dict[str, float | None] = dict(report_extract(m_dict))

    # Additional viz-specific diagnostic fields (also case-weighted)
    row["flow_gain_signed"] = _case_weighted_mean("flow_gain_signed", CONTROL_PROTOS, per_case, per_proto)

    l360_yaw = _case_weighted_mean("integrated_yaw_deg", ("loop360",), per_case, per_proto)
    l360_cmd = _case_weighted_mean("commanded_yaw_deg", ("loop360",), per_case, per_proto)
    row["loop360_integrated_yaw_deg"] = l360_yaw
    row["loop360_commanded_yaw_deg"] = l360_cmd if is_finite(l360_cmd) else 360.0
    if is_finite(l360_yaw) and abs(float(row["loop360_commanded_yaw_deg"] or 0.0)) > 1.0:
        row["loop360_gain_ratio"] = float(l360_yaw) / float(row["loop360_commanded_yaw_deg"])
    else:
        row["loop360_gain_ratio"] = row.get("flow_gain_signed") or row.get("flow_mag_ratio")

    cf = agg.get("counterfactual") or {}
    cf_sum = cf.get("_summary", {}) if isinstance(cf, dict) else {}
    row["cf_return_gap"] = float(cf_sum["cf_return_gap"]) if is_finite(cf_sum.get("cf_return_gap")) else None
    return row


def compute_pillar_scores(raw: dict[str, float | None], agg: dict | None = None) -> dict[str, float | None]:
    """Compute canonical 0-100 4-pillar scores & World Score aligned with ``worldloop.report.group_scores``.

    Uses the 4-pillar weighted geometric mean ``C^0.30 * M^0.30 * S^0.20 * Ca^0.20``
    (renormalized over active pillars when stability or causality is absent), while also
    exposing ``ctrl_mem_score`` (v0.2 ``sqrt(Control * Memory)``) and ``*_score`` aliases.
    """
    agg = agg or {}
    pre: dict[str, Any] = {}
    for container_key in ("group_scores", "pillars", "scores", "pillar_scores"):
        if isinstance(agg.get(container_key), dict):
            pre.update(agg[container_key])

    computed = report_group_scores(raw)

    def _pick(aliases: tuple[str, ...]) -> tuple[float | None, bool]:
        for a in aliases:
            if is_finite(pre.get(a)):
                return float(pre[a]), True
            if is_finite(agg.get(a)):
                return float(agg[a]), True
        return None, False

    ctrl_ov, _ = _pick(("control", "control_score"))
    mem_ov, _ = _pick(("memory", "memory_score"))
    stab_ov, stab_was_ov = _pick(("stability", "stability_score"))
    caus_ov, _ = _pick(("causality", "causality_score"))
    cm_ov, _ = _pick(("ctrl_mem_score",))
    ws_ov, _ = _pick(("world_score", "overall_score"))

    ctrl = ctrl_ov if ctrl_ov is not None else computed.get("control")
    mem = mem_ov if mem_ov is not None else computed.get("memory")
    stab = stab_ov if stab_ov is not None else computed.get("stability")
    caus = caus_ov if caus_ov is not None else computed.get("causality")

    if cm_ov is not None:
        cm = cm_ov
    elif is_finite(ctrl) and is_finite(mem):
        cm = float(math.sqrt(max(float(ctrl), 0.0) * max(float(mem), 0.0)))
    else:
        cm = None

    if ws_ov is not None:
        ws = ws_ov
    else:
        has_stability = stab_was_ov or any(
            is_finite(raw.get(k)) for k in ("null_motion_px", "drift_slope_per_s", "chunk_boundary_dino_jump")
        )
        has_causality = is_finite(caus)
        ws = _composite_world_score(
            ctrl,
            mem,
            stab,
            caus,
            has_stability=has_stability,
            has_causality=has_causality,
        )

    return {
        "control": ctrl,
        "memory": mem,
        "stability": stab,
        "causality": caus,
        "ctrl_mem_score": cm,
        "world_score": ws,
        "control_score": ctrl,
        "memory_score": mem,
        "stability_score": stab,
        "causality_score": caus,
    }


# ---------------------------------------------------------------------------
# Diagnostic tag generator
# ---------------------------------------------------------------------------
def diagnose_model(
    label: str,
    scores: dict[str, float | None],
    raw: dict[str, float | None],
    integrity: dict[str, Any],
) -> list[dict[str, str]]:
    """Derive crisp diagnostic tags with severity ('good'|'info'|'warn'|'bad') from real metrics."""
    tags: list[dict[str, str]] = []
    ctrl = scores.get("control")
    mem = scores.get("memory")
    stab = scores.get("stability")
    caus = scores.get("causality")

    is_oracle = is_finite(ctrl) and is_finite(mem) and float(ctrl) >= 90.0 and float(mem) >= 90.0
    is_static = (
        bool(integrity.get("intentional_freeze"))
        or integrity.get("status") == "INTENTIONAL_FREEZE"
        or (is_finite(ctrl) and float(ctrl) < 5.0 and is_finite(mem) and float(mem) >= 85.0 and is_finite(stab) and float(stab) >= 85.0)
    )

    if is_oracle:
        tags.append(
            {
                "label": "Oracle Reference",
                "severity": "good",
                "detail": "Analytic simulator ceiling (near-perfect control, memory, stability, and causality).",
            }
        )
        return tags

    if is_static:
        tags.append(
            {
                "label": "Static Shortcut",
                "severity": "info",
                "detail": "Frozen-frame baseline: scores ~98 Memory/Stability without obeying actions (Control ~0).",
            }
        )
        return tags

    if integrity.get("status") == "FLAGGED":
        tags.append(
            {
                "label": "Exporter Replay Bug",
                "severity": "bad",
                "detail": integrity.get("summary", "Frames duplicated while camera was commanded to move."),
            }
        )

    # Control / Gain diagnostics
    gain_ratio = raw.get("loop360_gain_ratio")
    flow_cos = raw.get("flow_cos")
    flow_gain = raw.get("flow_gain_score")
    if is_finite(flow_cos) and float(flow_cos) < 0.25 and (not is_finite(flow_gain) or float(flow_gain) < 0.1):
        tags.append(
            {
                "label": "Action-Blind",
                "severity": "bad",
                "detail": f"Ignores camera commands (flow_cos={fmt_num(flow_cos)}, flow_gain={fmt_num(flow_gain)}).",
            }
        )
    elif is_finite(gain_ratio):
        gr = float(gain_ratio)
        if gr >= 1.25:
            yaw_d = raw.get("loop360_integrated_yaw_deg")
            yaw_txt = f" ({yaw_d:.0f}° vs 360°)" if is_finite(yaw_d) else ""
            tags.append(
                {
                    "label": f"Gain Overshoot (×{gr:.2f})",
                    "severity": "warn",
                    "detail": f"Over-rotates past commanded camera angle{yaw_txt}.",
                }
            )
        elif 0.05 < gr <= 0.78:
            tags.append(
                {
                    "label": f"Gain Undershoot (×{gr:.2f})",
                    "severity": "warn",
                    "detail": f"Under-rotates relative to commanded camera speed (×{gr:.2f}).",
                }
            )

    # Standstill drift
    null_px = raw.get("null_motion_px")
    if is_finite(null_px):
        npx = float(null_px)
        if npx >= NULL_MOTION_FAIL:
            tags.append(
                {
                    "label": f"Standstill Drift ({npx:.1f} px/f)",
                    "severity": "bad",
                    "detail": f"Camera moves {npx:.1f} px/frame during noop hold (fail threshold: {NULL_MOTION_FAIL:.0f} px/f).",
                }
            )
        elif npx >= 2.0:
            tags.append(
                {
                    "label": f"Mild Null Drift ({npx:.1f} px/f)",
                    "severity": "warn",
                    "detail": f"Noticeable camera drift ({npx:.1f} px/frame) under zero-action hold.",
                }
            )

    # Memory amnesia & floor inflation
    rev_norm = raw.get("revisit_dino_norm")
    rev_raw = raw.get("revisit_dino")
    rev_ssim = raw.get("revisit_ssim")
    rev_ssim_norm = raw.get("revisit_ssim_norm")
    rev_est = raw.get("revisit_dino_est_pose")
    if is_finite(rev_norm) and float(rev_norm) < 0.15:
        est_note = (
            f" Even at flow-integrated pose, DINO={float(rev_est):.2f} (rules out pure gain mismatch)."
            if is_finite(rev_est) and float(rev_est) < 0.45
            else ""
        )
        tags.append(
            {
                "label": "Memory Amnesia",
                "severity": "bad",
                "detail": f"Floor-normalized revisit DINO collapses to {float(rev_norm):.3f}.{est_note}",
            }
        )
    if (
        ((is_finite(rev_ssim) and float(rev_ssim) >= 0.45 and is_finite(rev_ssim_norm) and float(rev_ssim_norm) < 0.20)
         or (is_finite(rev_raw) and float(rev_raw) >= 0.28 and is_finite(rev_norm) and float(rev_norm) < 0.12))
    ):
        tags.append(
            {
                "label": "Floor-Inflated Raw Sim",
                "severity": "warn",
                "detail": (
                    f"Raw similarity (DINO {fmt_num(rev_raw)}, SSIM {fmt_num(rev_ssim)}) sits near negative-pair floor "
                    f"(DINO floor {fmt_num(raw.get('revisit_dino_floor'))}, SSIM floor {fmt_num(raw.get('revisit_ssim_floor'))})."
                ),
            }
        )

    # Chunk seam jumps
    cjump = raw.get("chunk_boundary_dino_jump")
    if is_finite(cjump) and float(cjump) >= CHUNK_JUMP_FAIL:
        tags.append(
            {
                "label": f"Boundary Seam Jump ({float(cjump):.2f})",
                "severity": "bad",
                "detail": f"Severe visual discontinuity across chunk boundaries ({float(cjump):.3f} excess DINO jump).",
            }
        )
    elif is_finite(cjump) and float(cjump) >= 0.06:
        tags.append(
            {
                "label": "Visible Chunk Seams",
                "severity": "warn",
                "detail": f"Noticeable DINO discontinuity at chunk boundaries ({float(cjump):.3f}).",
            }
        )

    # Causality
    if is_finite(caus):
        cf_v = float(caus)
        if cf_v < 15.0:
            tags.append(
                {
                    "label": "Causal Failure",
                    "severity": "bad",
                    "detail": (
                        f"Counterfactual branches fail to diverge cleanly "
                        f"(action_sep={fmt_num(raw.get('cf_action_sep'))}, dir={fmt_num(raw.get('cf_dir_score'))}, "
                        f"null_drift={fmt_num(raw.get('cf_null_drift'))})."
                    ),
                }
            )
        elif cf_v < 50.0:
            tags.append(
                {
                    "label": "Noisy Counterfactual",
                    "severity": "warn",
                    "detail": f"Actions diverge (L/R sep {fmt_num(raw.get('cf_lr_sep'))}) but null branch drifts ({fmt_num(raw.get('cf_null_drift'))}).",
                }
            )

    # Switch latency
    lat = raw.get("switch_latency_frames")
    if is_finite(lat) and float(lat) >= 4.0:
        tags.append(
            {
                "label": f"Slow Reversal ({float(lat):.1f}f)",
                "severity": "warn",
                "detail": f"Takes {float(lat):.1f} frames to flip optical flow direction after an action reversal.",
            }
        )

    if not tags:
        tags.append(
            {
                "label": "Balanced",
                "severity": "good",
                "detail": "No major diagnostic failure flags triggered.",
            }
        )
    return tags


# ---------------------------------------------------------------------------
# ModelRun container & loader
# ---------------------------------------------------------------------------
@dataclass
class ModelRun:
    label: str
    run_dir: pathlib.Path
    color: str
    split: str
    protocol_version: str
    seeds: list[int]
    n_cases: int
    protocol_counts: dict[str, int]
    scores: dict[str, float | None]
    raw: dict[str, float | None]
    per_protocol: dict[str, dict[str, Any]]
    per_case: list[dict[str, Any]]
    per_case_by_id: dict[str, dict[str, Any]]
    counterfactual: dict[str, Any]
    rollout_curves: dict[str, Any]
    integrity: dict[str, Any]
    tags: list[dict[str, str]]
    is_baseline: bool
    bootstrap_ci: dict[str, Any] = field(default_factory=dict)


def load_model_run(label: str, run_dir: str | pathlib.Path, color: str = "#0ea5e9") -> ModelRun:
    rdir = pathlib.Path(run_dir)
    mpath = rdir / "metrics.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"metrics.json not found in {rdir}")
    metrics = json.loads(mpath.read_text(encoding="utf-8"))
    agg = metrics.get("aggregate") or {}
    raw_pc = metrics.get("per_case") or []
    if isinstance(raw_pc, dict):
        per_case = [v for v in raw_pc.values() if isinstance(v, dict)]
    else:
        per_case = [v for v in raw_pc if isinstance(v, dict)]
    per_case_by_id = {str(r["case_id"]): r for r in per_case if r.get("case_id")}

    per_proto = _enrich_per_protocol(agg.get("per_protocol") or {}, per_case)
    raw = _extract_raw_summary(per_proto, agg, per_case, metrics=metrics)
    scores = compute_pillar_scores(raw, agg)
    integrity = audit_frame_integrity(rdir, metrics, per_case)
    tags = diagnose_model(label, scores, raw, integrity)

    pcounts: dict[str, int] = {}
    for row in per_case:
        p = row.get("protocol")
        if p:
            pcounts[str(p)] = pcounts.get(str(p), 0) + 1
    if not pcounts:
        for p, pv in per_proto.items():
            if isinstance(pv, dict) and is_finite(pv.get("n_cases")):
                pcounts[p] = int(pv["n_cases"])

    n_cases = len(per_case) if per_case else sum(pcounts.values())
    seeds_raw = agg.get("seeds")
    seeds = [int(s) for s in seeds_raw] if isinstance(seeds_raw, list) else []
    split = infer_split(label, rdir, metrics)

    return ModelRun(
        label=label,
        run_dir=rdir,
        color=color,
        split=split,
        protocol_version=str(agg.get("protocol_version") or "0.3.0"),
        seeds=seeds,
        n_cases=n_cases,
        protocol_counts=dict(sorted(pcounts.items())),
        scores=scores,
        raw=raw,
        per_protocol=per_proto,
        per_case=per_case,
        per_case_by_id=per_case_by_id,
        counterfactual=agg.get("counterfactual") if isinstance(agg.get("counterfactual"), dict) else {},
        rollout_curves=agg.get("rollout_curves") if isinstance(agg.get("rollout_curves"), dict) else {},
        integrity=integrity,
        tags=tags,
        is_baseline=is_baseline_model(label, integrity, scores),
        bootstrap_ci=agg.get("bootstrap_ci") if isinstance(agg.get("bootstrap_ci"), dict) else {},
    )


def load_runs(
    run_dirs: str | pathlib.Path | Mapping[str, str | pathlib.Path] | Sequence[str | pathlib.Path | tuple[str, str | pathlib.Path]],
) -> list[ModelRun]:
    specs = resolve_run_specs(run_dirs)
    colors = assign_model_colors([lbl for lbl, _ in specs])
    return [load_model_run(lbl, path, color=colors[lbl]) for lbl, path in specs]


# ---------------------------------------------------------------------------
# Case metadata & action schedules
# ---------------------------------------------------------------------------
def load_cases_index(cases_json: str | pathlib.Path | None) -> dict[str, dict[str, Any]]:
    if not cases_json:
        return {}
    p = pathlib.Path(cases_json)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else data
    if not isinstance(cases, list):
        return {}
    return {str(c["case_id"]): c for c in cases if isinstance(c, dict) and c.get("case_id")}


def default_segments_for_protocol(protocol: str, case_id: str = "", duration_s: float = 6.0) -> list[dict[str, Any]]:
    """Fallback action schedule when neither cases.json nor meta.json lists segments."""
    if protocol == "loop360":
        seg_s = max(1.0, duration_s / 3.0)
        return [
            {"action": "turn_right", "seconds": seg_s, "tag": "loop"},
            {"action": "turn_right", "seconds": seg_s, "tag": "loop"},
            {"action": "turn_right", "seconds": seg_s, "tag": "revisit"},
        ]
    if protocol == "occlusion":
        seg_s = max(1.0, duration_s / 3.0)
        return [
            {"action": "turn_right", "seconds": seg_s, "tag": "depart"},
            {"action": "noop", "seconds": seg_s, "tag": "occluded"},
            {"action": "turn_left", "seconds": seg_s, "tag": "revisit"},
        ]
    if protocol == "null_action":
        return [{"action": "noop", "seconds": max(1.0, duration_s), "tag": "static"}]
    if protocol == "drift":
        return [{"action": "turn_right", "seconds": max(6.0, duration_s), "tag": "loop"}]
    if protocol == "counterfactual":
        seg_s = max(1.0, duration_s / 3.0)
        if case_id.endswith("_left"):
            return [
                {"action": "noop", "seconds": seg_s, "tag": "pre"},
                {"action": "turn_left", "seconds": seg_s, "tag": "intervention"},
                {"action": "turn_right", "seconds": seg_s, "tag": "return"},
            ]
        if case_id.endswith("_right"):
            return [
                {"action": "noop", "seconds": seg_s, "tag": "pre"},
                {"action": "turn_right", "seconds": seg_s, "tag": "intervention"},
                {"action": "turn_left", "seconds": seg_s, "tag": "return"},
            ]
        return [
            {"action": "noop", "seconds": seg_s, "tag": "pre"},
            {"action": "noop", "seconds": seg_s, "tag": "intervention"},
            {"action": "noop", "seconds": seg_s, "tag": "return"},
        ]
    if protocol == "pitch_ud":
        seg_s = max(1.0, duration_s / 2.0)
        return [
            {"action": "pitch_up", "seconds": seg_s, "tag": "depart"},
            {"action": "pitch_down", "seconds": seg_s, "tag": "revisit"},
        ]
    if protocol == "pitch_occlusion":
        seg_s = max(1.0, duration_s / 3.0)
        return [
            {"action": "pitch_up", "seconds": seg_s, "tag": "depart"},
            {"action": "noop", "seconds": seg_s, "tag": "occluded"},
            {"action": "pitch_down", "seconds": seg_s, "tag": "revisit"},
        ]
    return [{"action": "noop", "seconds": max(1.0, duration_s), "tag": "rollout"}]


def resolve_case_schedule(
    case_id: str,
    runs: Sequence[ModelRun],
    cases_index: dict[str, dict[str, Any]] | None = None,
    fallback_fps: float = 8.0,
) -> dict[str, Any]:
    """Return ``{case_id, protocol, fps, segments, prompt, total_seconds}`` for a case."""
    cmeta = (cases_index or {}).get(case_id) or {}
    meta_disk: dict[str, Any] = {}
    protocol = str(cmeta.get("protocol") or "")
    n_frames_hint = 0

    for r in runs:
        if not protocol and case_id in r.per_case_by_id:
            protocol = str(r.per_case_by_id[case_id].get("protocol") or "")
        if case_id in r.per_case_by_id and is_finite(r.per_case_by_id[case_id].get("n_frames")):
            n_frames_hint = max(n_frames_hint, int(r.per_case_by_id[case_id]["n_frames"]))
        if not meta_disk:
            md = _load_case_meta(r.run_dir, case_id)
            if md:
                meta_disk = md

    if not protocol:
        protocol = str(meta_disk.get("protocol") or "unknown")
    fps = float(cmeta.get("fps") or meta_disk.get("fps") or fallback_fps)
    segments = cmeta.get("segments") or meta_disk.get("segments")
    if not isinstance(segments, list) or not segments:
        dur = (n_frames_hint / fps) if (n_frames_hint > 0 and fps > 0) else 6.0
        segments = default_segments_for_protocol(protocol, case_id=case_id, duration_s=dur)
    total_s = sum(float(s.get("seconds") or 0.0) for s in segments)
    return {
        "case_id": case_id,
        "protocol": protocol,
        "fps": fps,
        "segments": segments,
        "prompt": str(meta_disk.get("prompt") or ""),
        "total_seconds": total_s if total_s > 0 else max(1.0, n_frames_hint / max(fps, 1.0)),
    }


# ---------------------------------------------------------------------------
# Video / frame loading & base64 JPEG filmstrip thumbnails
# ---------------------------------------------------------------------------
def load_rollout_frames_rgb(
    run_dir: pathlib.Path,
    case_id: str,
    max_frames: int | None = None,
) -> tuple[list[np.ndarray], float]:
    """Load RGB uint8 frames and fps for a rollout from ``rollout.mp4`` or ``frames/``."""
    cdir = run_dir / case_id
    meta = _load_case_meta(run_dir, case_id)
    fps = float(meta.get("fps") or 8.0)

    # Prefer frames/ directory when present (zero video-codec overhead and exact frame index)
    fdir = cdir / "frames"
    if fdir.is_dir():
        files = sorted(fdir.glob("*.jpg")) or sorted(fdir.glob("*.png"))
        if files:
            if max_frames is not None:
                files = files[:max_frames]
            frames: list[np.ndarray] = []
            for fp in files:
                bgr = cv2.imread(str(fp))
                if bgr is not None:
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if frames:
                return frames, fps

    # Fallback: rollout.mp4 or <case_id>.mp4
    for vname in (cdir / "rollout.mp4", run_dir / f"{case_id}.mp4"):
        if vname.is_file():
            cap = cv2.VideoCapture(str(vname))
            v_fps = cap.get(cv2.CAP_PROP_FPS)
            if is_finite(v_fps) and float(v_fps) > 0.5:
                fps = float(v_fps)
            frames = []
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if max_frames is not None and len(frames) >= max_frames:
                    break
            cap.release()
            if frames:
                return frames, fps

    return [], fps


def _read_single_frame_bgr(run_dir: pathlib.Path, case_id: str, frame_idx: int) -> np.ndarray | None:
    """Fast random-access read of a single frame (BGR) without decoding the whole rollout."""
    cdir = run_dir / case_id
    fdir = cdir / "frames"
    if fdir.is_dir():
        files = sorted(fdir.glob("*.jpg")) or sorted(fdir.glob("*.png"))
        if files:
            idx = max(0, min(len(files) - 1, frame_idx))
            return cv2.imread(str(files[idx]))

    for vname in (cdir / "rollout.mp4", run_dir / f"{case_id}.mp4"):
        if vname.is_file():
            cap = cv2.VideoCapture(str(vname))
            n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            idx = max(0, min(max(0, n_tot - 1), frame_idx)) if n_tot > 0 else max(0, frame_idx)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            cap.release()
            if ok and bgr is not None:
                return bgr
    return None


def _count_case_frames(run_dir: pathlib.Path, case_id: str) -> tuple[int, float]:
    cdir = run_dir / case_id
    meta = _load_case_meta(run_dir, case_id)
    fps = float(meta.get("fps") or 8.0)
    fdir = cdir / "frames"
    if fdir.is_dir():
        files = sorted(fdir.glob("*.jpg")) or sorted(fdir.glob("*.png"))
        if files:
            return len(files), fps
    for vname in (cdir / "rollout.mp4", run_dir / f"{case_id}.mp4"):
        if vname.is_file():
            cap = cv2.VideoCapture(str(vname))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            v_fps = cap.get(cv2.CAP_PROP_FPS)
            if is_finite(v_fps) and float(v_fps) > 0.5:
                fps = float(v_fps)
            cap.release()
            if n > 0:
                return n, fps
    return 0, fps


def _encode_bgr_data_uri(bgr: np.ndarray, width: int = 260, quality: int = 76) -> str:
    h, w = bgr.shape[:2]
    if w > width > 0:
        new_h = max(1, int(round(h * (width / float(w)))))
        bgr = cv2.resize(bgr, (width, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_filmstrip_b64(
    run_dir: pathlib.Path,
    case_id: str,
    protocol: str = "",
    revisit_frame: int | None = None,
    n_thumbs: int = 3,
    thumb_width: int = 240,
    jpeg_quality: int = 74,
) -> list[dict[str, Any]]:
    """Extract compact base64 JPEG filmstrip thumbnails (Start / Mid / Return-End)."""
    n_frames, fps = _count_case_frames(run_dir, case_id)
    if n_frames <= 0:
        return []

    cdir = run_dir / case_id
    start_png = cdir / "start.png"

    thumbs: list[dict[str, Any]] = []
    if protocol == "drift" and n_frames >= 120 and n_thumbs >= 3:
        # Show Start, Loop 1 (~1/3), Loop 2 (~2/3), Loop 3 (End)
        picks = [
            ("Start (t=0)", -1 if start_png.is_file() else 0),
            ("Loop 1 (6s)", min(n_frames - 1, int(round(n_frames / 3)) - 1)),
            ("Loop 2 (12s)", min(n_frames - 1, int(round(2 * n_frames / 3)) - 1)),
            ("Loop 3 (18s)", n_frames - 1),
        ]
    else:
        end_idx = (
            max(0, min(n_frames - 1, int(revisit_frame)))
            if isinstance(revisit_frame, int) and revisit_frame >= 0
            else n_frames - 1
        )
        mid_idx = max(0, min(n_frames - 1, end_idx // 2))
        end_tag = "Revisit" if protocol in ("loop360", "occlusion", "pitch_ud", "pitch_occlusion") else "End"
        if n_thumbs <= 2:
            picks = [
                ("Start (t=0)", -1 if start_png.is_file() else 0),
                (f"{end_tag} ({(end_idx + 1) / fps:.1f}s)", end_idx),
            ]
        else:
            picks = [
                ("Start (t=0)", -1 if start_png.is_file() else 0),
                (f"Mid ({(mid_idx + 1) / fps:.1f}s)", mid_idx),
                (f"{end_tag} ({(end_idx + 1) / fps:.1f}s)", end_idx),
            ]

    for lbl, idx in picks:
        if idx == -1 and start_png.is_file():
            bgr = cv2.imread(str(start_png))
        else:
            bgr = _read_single_frame_bgr(run_dir, case_id, max(0, idx))
        if bgr is None:
            continue
        uri = _encode_bgr_data_uri(bgr, width=thumb_width, quality=jpeg_quality)
        if uri:
            thumbs.append({"label": lbl, "frame_idx": idx, "data_uri": uri})
    return thumbs


# ---------------------------------------------------------------------------
# Overlapping cases & "Smoking Gun" failure auto-selector
# ---------------------------------------------------------------------------
def overlapping_cases(runs: Sequence[ModelRun]) -> list[str]:
    if not runs:
        return []
    common = set(runs[0].per_case_by_id.keys())
    for r in runs[1:]:
        common &= set(r.per_case_by_id.keys())
    return sorted(common)


def _format_case_callout(protocol: str, row: dict[str, Any], cf_group: dict[str, Any] | None = None) -> str:
    if protocol == "null_action":
        npx = row.get("null_motion_px")
        yaw = row.get("integrated_yaw_deg")
        parts = []
        if is_finite(npx):
            parts.append(f"Drift {float(npx):.1f} px/f")
        if is_finite(yaw):
            parts.append(f"Yaw {float(yaw):+.0f}°")
        return " · ".join(parts) or "No metrics"
    if protocol == "loop360":
        yaw = row.get("integrated_yaw_deg")
        cmd = row.get("commanded_yaw_deg") or 360.0
        rev_n = row.get("revisit_dino_norm")
        rev_r = row.get("revisit_dino")
        est = row.get("revisit_dino_est_pose")
        parts = []
        if is_finite(yaw):
            parts.append(f"Rot {float(yaw):.0f}°/{float(cmd):.0f}°")
        if is_finite(rev_n):
            parts.append(f"RevNorm {float(rev_n):.2f}")
        elif is_finite(rev_r):
            parts.append(f"RevDINO {float(rev_r):.2f}")
        if is_finite(est):
            parts.append(f"EstPose {float(est):.2f}")
        return " · ".join(parts) or "No metrics"
    if protocol in ("occlusion", "pitch_ud", "pitch_occlusion", "look_away"):
        rev_n = row.get("revisit_dino_norm")
        rev_r = row.get("revisit_dino")
        flr = row.get("revisit_dino_floor")
        fc = row.get("flow_cos")
        parts = []
        if is_finite(rev_r) and is_finite(flr):
            parts.append(f"DINO {float(rev_r):.2f} (flr {float(flr):.2f})")
        elif is_finite(rev_r):
            parts.append(f"DINO {float(rev_r):.2f}")
        if is_finite(rev_n):
            parts.append(f"Norm {float(rev_n):.2f}")
        if is_finite(fc):
            parts.append(f"Cos {float(fc):.2f}")
        return " · ".join(parts) or "No metrics"
    if protocol == "drift":
        l1 = row.get("drift_loop1_dino")
        l2 = row.get("drift_loop2_dino")
        l3 = row.get("drift_loop3_dino")
        if is_finite(l1) and is_finite(l3):
            mid = f"→{float(l2):.2f}" if is_finite(l2) else ""
            return f"L1→L3 {float(l1):.2f}{mid}→{float(l3):.2f} · AUC {fmt_num(row.get('rollout_dino_auc'), 2)}"
        return f"Drift/s {fmt_num(row.get('drift_slope_per_s'), 3)} · AUC {fmt_num(row.get('rollout_dino_auc'), 2)}"
    if protocol == "counterfactual":
        parts = []
        if cf_group:
            if is_finite(cf_group.get("cf_action_sep")):
                parts.append(f"Sep {float(cf_group['cf_action_sep']):.2f}")
            if is_finite(cf_group.get("cf_dir_score")):
                parts.append(f"Dir {float(cf_group['cf_dir_score']):.2f}")
            if is_finite(cf_group.get("cf_null_drift")):
                parts.append(f"NullDr {float(cf_group['cf_null_drift']):.2f}")
        if not parts:
            if is_finite(row.get("flow_cos")):
                parts.append(f"Cos {float(row['flow_cos']):.2f}")
            if is_finite(row.get("integrated_yaw_deg")):
                parts.append(f"Yaw {float(row['integrated_yaw_deg']):+.0f}°")
        return " · ".join(parts) or "No metrics"
    return f"FlowCos {fmt_num(row.get('flow_cos'), 2)}"


def _find_cf_group_for_case(run: ModelRun, case_id: str) -> dict[str, Any] | None:
    cf = run.counterfactual or {}
    for gname, gval in cf.items():
        if gname == "_summary" or not isinstance(gval, dict):
            continue
        members = gval.get("members") or []
        if case_id in members:
            return gval
    prefix = case_id.rsplit("__", 1)[0]
    cand = cf.get(f"{prefix}__cf")
    return cand if isinstance(cand, dict) else None


def select_smoking_gun_cases(
    runs: Sequence[ModelRun],
    max_cases: int = 5,
    protocols: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Auto-pick the single most diagnostic failure case per key protocol."""
    if not runs:
        return []

    common = overlapping_cases(runs)
    if not common:
        # Single-model or disjoint fallback: use union from first run
        common = sorted(runs[0].per_case_by_id.keys())
    if not common:
        return []

    # Focus severity ranking on non-baseline models when available (prefer interactive models with motion!)
    eval_runs = [r for r in runs if not r.is_baseline]
    if not eval_runs:
        eval_runs = list(runs)
    # Prefer models with actual camera motion (e.g. Yume over completely action-blind Wan) for motion/memory stories
    moving_runs = [r for r in eval_runs if is_finite(r.scores.get("control")) and float(r.scores["control"]) >= 30.0]
    rank_runs = moving_runs if moving_runs else eval_runs

    by_proto: dict[str, list[str]] = {}
    for cid in common:
        p = str(runs[0].per_case_by_id.get(cid, {}).get("protocol") or "")
        if p:
            by_proto.setdefault(p, []).append(cid)

    target_protos = list(protocols) if protocols else [
        p for p in ("null_action", "loop360", "occlusion", "counterfactual", "drift", "pitch_ud", "pitch_occlusion")
        if p in by_proto
    ]

    picked: list[dict[str, Any]] = []
    for proto in target_protos:
        cids = by_proto.get(proto) or []
        if not cids:
            continue

        best_cid = cids[0]
        best_score = -1e9
        best_headline = f"{PROTOCOL_LABELS.get(proto, proto)} Failure"
        best_narrative = ""

        for cid in cids:
            score_val = 0.0
            headline = f"{PROTOCOL_LABELS.get(proto, proto)} Diagnostic"
            narrative = ""

            for r in rank_runs:
                row = r.per_case_by_id.get(cid) or {}
                if proto == "null_action":
                    npx = float(row.get("null_motion_px") or 0.0)
                    yaw = abs(float(row.get("integrated_yaw_deg") or 0.0))
                    cand = npx * 2.0 + yaw * 0.25
                    if cand > score_val:
                        score_val = cand
                        if npx >= NULL_MOTION_FAIL:
                            headline = f"Standstill Hallucination: {npx:.1f} px/f Drift on Hold"
                            narrative = (
                                f"Commanded to stay completely motionless (noop), {r.label} drifts "
                                f"{npx:.1f} px/frame (accumulating {yaw:.0f}° phantom rotation)."
                            )
                        else:
                            headline = f"Standstill Stability Audit ({npx:.1f} px/f)"
                            narrative = f"Measured {npx:.1f} px/frame motion under zero-action hold on {r.label}."

                elif proto == "loop360":
                    cmd = float(row.get("commanded_yaw_deg") or 360.0)
                    yaw = float(row.get("integrated_yaw_deg") or 0.0)
                    rev_norm = float(row.get("revisit_dino_norm") if is_finite(row.get("revisit_dino_norm")) else 1.0)
                    rev_raw = float(row.get("revisit_dino") if is_finite(row.get("revisit_dino")) else 0.0)
                    rev_flr = float(row.get("revisit_dino_floor") if is_finite(row.get("revisit_dino_floor")) else 0.0)
                    rev_est = row.get("revisit_dino_est_pose")
                    ssim_raw = float(row.get("revisit_ssim") or 0.0)
                    ssim_norm = float(row.get("revisit_ssim_norm") if is_finite(row.get("revisit_ssim_norm")) else 1.0)
                    overshoot = abs(yaw - cmd) / max(cmd, 1.0)
                    floor_illusion = max(0.0, ssim_raw - ssim_norm)
                    cand = (1.0 - rev_norm) * 2.0 + overshoot * 2.2 + floor_illusion * 1.2
                    if cand > score_val:
                        score_val = cand
                        if overshoot >= 0.35:
                            est_txt = f", est-pose DINO={float(rev_est):.2f}" if is_finite(rev_est) else ""
                            headline = f"360° Over-Rotation ({yaw:.0f}°) & Loop Amnesia"
                            narrative = (
                                f"Commanded a 360° turn, {r.label} integrates to {yaw:.0f}° "
                                f"(×{yaw / max(cmd, 1.0):.2f} gain) with normalized revisit DINO {rev_norm:.2f}{est_txt}."
                            )
                        elif ssim_raw >= 0.50 and ssim_norm <= 0.10:
                            headline = f"Floor Illusion: Raw SSIM {ssim_raw:.2f} vs Norm {ssim_norm:.2f}"
                            narrative = (
                                f"Raw similarity looks high (SSIM {ssim_raw:.2f}, DINO {rev_raw:.2f}) only because the "
                                f"negative-pair floor is {rev_flr:.2f}; floor-normalized memory collapses to {rev_norm:.2f}."
                            )
                        else:
                            headline = f"360° Revisit Collapse (Norm DINO {rev_norm:.2f})"
                            narrative = (
                                f"After a full 360° loop, {r.label} returns to a different scene "
                                f"(revisit DINO {rev_raw:.2f} vs floor {rev_flr:.2f}, norm {rev_norm:.2f})."
                            )

                elif proto == "occlusion":
                    rev_norm = float(row.get("revisit_dino_norm") if is_finite(row.get("revisit_dino_norm")) else 1.0)
                    rev_raw = float(row.get("revisit_dino") or 0.0)
                    rev_flr = float(row.get("revisit_dino_floor") or 0.0)
                    yaw_err = abs(float(row.get("integrated_yaw_deg") or 0.0))
                    cjump = float(row.get("chunk_boundary_dino_jump") or 0.0)
                    cand = (1.0 - rev_norm) * 2.0 + (yaw_err / 90.0) * 1.2 + cjump * 3.0
                    if cand > score_val:
                        score_val = cand
                        headline = f"Occlusion Revisit Failure (Pose Err {yaw_err:.0f}°, Norm {rev_norm:.2f})"
                        narrative = (
                            f"Turn away → hold → return: {r.label} accumulates {yaw_err:.0f}° residual yaw error "
                            f"and revisit DINO {rev_raw:.2f} (floor {rev_flr:.2f}, norm {rev_norm:.2f})."
                        )

                elif proto == "counterfactual":
                    # Prefer an active intervention branch (_right or _left) for clearer visual contrast
                    branch_bonus = 0.5 if (cid.endswith("_right") or cid.endswith("_left")) else 0.0
                    cf_g = _find_cf_group_for_case(r, cid) or {}
                    sep = float(cf_g.get("cf_action_sep") if is_finite(cf_g.get("cf_action_sep")) else 0.25)
                    nd = float(cf_g.get("cf_null_drift") if is_finite(cf_g.get("cf_null_drift")) else 0.0)
                    d_sc = float(cf_g.get("cf_dir_score") if is_finite(cf_g.get("cf_dir_score")) else 1.0)
                    cand = branch_bonus + max(0.0, 1.0 - sep / CF_SEP_REF) * 1.5 + nd * 2.0 + (1.0 - d_sc) * 1.5
                    if cand > score_val:
                        score_val = cand
                        headline = f"Counterfactual Divergence & Null Drift ({nd:.2f})"
                        narrative = (
                            f"Under branched intervention, {r.label} achieves action separation {sep:.2f} "
                            f"(dir={d_sc:.2f}) while the no-op control branch drifts {nd:.2f} DINO."
                        )

                elif proto == "drift":
                    l1 = float(row.get("drift_loop1_dino") if is_finite(row.get("drift_loop1_dino")) else 1.0)
                    l3 = float(row.get("drift_loop3_dino") if is_finite(row.get("drift_loop3_dino")) else 1.0)
                    auc = float(row.get("rollout_dino_auc") if is_finite(row.get("rollout_dino_auc")) else 1.0)
                    cand = (1.0 - l3) * 2.0 + (l1 - l3) * 1.5 + (1.0 - auc)
                    if cand > score_val:
                        score_val = cand
                        headline = f"18s Multi-Loop Decay (Loop 1: {l1:.2f} → Loop 3: {l3:.2f})"
                        narrative = (
                            f"Over three consecutive 360° loops (18s), {r.label} DINO similarity decays from "
                            f"{l1:.2f} to {l3:.2f} (AUC {auc:.2f})."
                        )

                else:
                    fg = float(row.get("flow_gain_score") if is_finite(row.get("flow_gain_score")) else 1.0)
                    rn = float(row.get("revisit_dino_norm") if is_finite(row.get("revisit_dino_norm")) else 1.0)
                    cand = (1.0 - fg) + (1.0 - rn)
                    if cand > score_val:
                        score_val = cand
                        headline = f"{PROTOCOL_LABELS.get(proto, proto)} Audit (Gain {fg:.2f}, Norm {rn:.2f})"
                        narrative = f"On {cid}, {r.label} scores flow_gain={fg:.2f} and revisit_norm={rn:.2f}."

            if score_val > best_score:
                best_score = score_val
                best_cid = cid
                best_headline = headline
                best_narrative = narrative

        per_model_callouts: dict[str, str] = {}
        for r in runs:
            row = r.per_case_by_id.get(best_cid) or {}
            cf_g = _find_cf_group_for_case(r, best_cid) if proto == "counterfactual" else None
            per_model_callouts[r.label] = _format_case_callout(proto, row, cf_group=cf_g)

        picked.append(
            {
                "case_id": best_cid,
                "protocol": proto,
                "protocol_label": PROTOCOL_LABELS.get(proto, proto),
                "headline": best_headline,
                "narrative": best_narrative,
                "severity_score": round(best_score, 3),
                "per_model_callouts": per_model_callouts,
            }
        )
        if len(picked) >= max_cases:
            break

    return picked
