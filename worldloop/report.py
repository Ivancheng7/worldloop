"""Build a Markdown/JSON leaderboard from one or more ``metrics.json`` files.

Group scores use *absolute* scales (documented below) rather than ratios against the
oracle, because a perfect renderer makes some ratios meaningless (oracle LPIPS is
0.006, so a perfectly reasonable model with LPIPS 0.2 would score 3/100).  The
oracle is still reported as the calibration row and as the sanity check that every
metric can reach its ceiling.

WorldLoop v0.3 adds:
- Signed optical-flow gain fidelity (``flow_gain_score``) into Control
- Chunk-boundary seam discontinuity (``chunk_boundary_dino_jump``) into Stability
- Counterfactual L/R mutual separation (``cf_lr_sep``) and flow direction check
  (``cf_dir_score``) into Causality
- Stratified percentile bootstrap 95% confidence intervals (by protocol / CF group)
- Multi-seed aggregation (``name=dir1,dir2``, nested ``seed_*`` dirs, ``--merge-seeds``)
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from typing import Iterable

import numpy as np

from .metrics.protocol import summarize_frame_integrity

# metric -> (label, group, better) ; better in {+1, -1, 0}
# NOTE: keep the first 4 keys in exact order for backward-compatible Raw metrics tables.
METRICS = {
    "flow_cos": ("Flow dir. cos", "control", +1),
    "flow_mag_ratio": ("Flow mag. ratio", "control", 0),
    "axis_purity": ("Axis purity", "control", +1),
    "switch_latency_frames": ("Switch latency (f)", "control", -1),
    "flow_gain_score": ("Flow gain score", "control", +1),
    "revisit_dino": ("Revisit DINO", "memory", +1),
    "revisit_dino_floor": ("Revisit DINO floor", "memory", -1),
    "revisit_dino_norm": ("Revisit DINO (floor-rel.)", "memory", +1),
    "revisit_dino_est_pose": ("Revisit DINO (est. pose)", "memory", +1),
    "revisit_ssim": ("Revisit SSIM", "memory", +1),
    "revisit_ssim_floor": ("Revisit SSIM floor", "memory", -1),
    "revisit_ssim_norm": ("Revisit SSIM (floor-rel.)", "memory", +1),
    "revisit_lpips": ("Revisit LPIPS", "memory", 0),
    "permanence_dino": ("Permanence DINO", "memory", +1),
    "permanence_dino_floor": ("Permanence floor", "memory", -1),
    "permanence_dino_norm": ("Permanence (floor-rel.)", "memory", +1),
    "recon_dino": ("Recon DINO", "stability", +1),
    "recon_ssim": ("Recon SSIM", "stability", +1),
    "rollout_dino_auc": ("Rollout DINO AUC", "stability", +1),
    "flow_cos_decay_slope": ("Flow decay / s", "stability", 0),
    "drift_loop1_dino": ("Drift loop 1", "stability", +1),
    "drift_loop2_dino": ("Drift loop 2", "stability", +1),
    "drift_loop3_dino": ("Drift loop 3", "stability", +1),
    "drift_slope_per_s": ("Drift / s", "stability", -1),
    "null_motion_px": ("Null motion px", "stability", -1),
    "chunk_boundary_dino_jump": ("Chunk jump", "stability", -1),
    "cf_action_sep": ("CF action sep", "causality", +1),
    "cf_lr_sep": ("CF L/R sep", "causality", +1),
    "cf_dir_score": ("CF dir score", "causality", +1),
    "cf_null_drift": ("CF null drift", "causality", -1),
    "asr_mean": ("ASR (legacy)", "causality", 0),
}

GROUPS = ["control", "memory", "stability", "causality"]
GROUP_SCORE_KEYS = ["control", "memory", "stability", "causality", "ctrl_mem_score", "world_score"]
WORLD_SCORE_WEIGHTS = {
    "control": 0.30,
    "memory": 0.30,
    "stability": 0.20,
    "causality": 0.20,
}

CONTROL_PROTOS = ("loop360", "look_away", "occlusion", "drift", "pitch_ud", "pitch_occlusion")
MEMORY_PROTOS = ("occlusion", "look_away", "loop360", "pitch_ud", "pitch_occlusion")
CHUNK_PROTOS = ("loop360", "look_away", "occlusion", "drift", "pitch_ud", "pitch_occlusion", "null_action", "counterfactual")

# a drift of 0.05 feature-distance per second means "total failure by ~20 s"
DRIFT_FAIL = 0.05
# a switch latency beyond 8 frames (1 s at 8 fps) is a failure
LATENCY_FAIL = 8.0
# motion under a null action beyond 8 px/frame is a failure
NULL_MOTION_FAIL = 8.0
# excess DINOv2 seam jump >= 0.15 at a chunk boundary is a stability failure
CHUNK_JUMP_FAIL = 0.15
# A commanded 2 s turn separates the analytic renderer from the no-op branch by
# 0.17-0.36 DINO distance; 0.25 is "the command moved the view as much as the
# geometry says it should".
CF_SEP_REF = 0.25
# Half-credit drift for the no-op branch: 0.25 DINO distance is roughly a third of the
# 0.79 measured between two *different* panoramas.
CF_NULL_DRIFT_HALF = 0.25
# Legacy ASR saturation, retained only to display the old number.
ASR_HALF = 3.0

_SEED_SUFFIX_RE = re.compile(r"^(.+?)(?:_seed|_s)(\d+)$")


def _is_finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _fmt(v: float | None) -> str:
    if not _is_finite(v):
        return "-"
    v = float(v)
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def _fmt_score(v: float | None) -> str:
    if not _is_finite(v):
        return "-"
    return f"{float(v):.1f}"


def _fmt_group_cell(val: float | None, seed_std: float | None = None, ci: dict | None = None) -> str:
    if not _is_finite(val):
        return "-"
    parts = [_fmt_score(val)]
    if _is_finite(seed_std):
        parts.append(f"± {float(seed_std):.1f}")
    if isinstance(ci, dict) and _is_finite(ci.get("ci_low")) and _is_finite(ci.get("ci_high")):
        parts.append(f"[{float(ci['ci_low']):.1f}, {float(ci['ci_high']):.1f}]")
    return " ".join(parts)


def _fmt_ci_cell(ci: dict | None, score_scale: bool = False) -> str:
    if not isinstance(ci, dict) or not _is_finite(ci.get("point")):
        return "-"
    f = _fmt_score if score_scale else _fmt
    p = f(ci["point"])
    if _is_finite(ci.get("ci_low")) and _is_finite(ci.get("ci_high")):
        return f"{p} [{f(ci['ci_low'])}, {f(ci['ci_high'])}]"
    return p


def _clip01(x: float | None) -> float | None:
    if not _is_finite(x):
        return None
    return float(np.clip(float(x), 0.0, 1.0))


def _per_case_list(metrics: dict) -> list[dict]:
    per_case_raw = metrics.get("per_case") or []
    if isinstance(per_case_raw, dict):
        return [r for r in per_case_raw.values() if isinstance(r, dict)]
    return [r for r in per_case_raw if isinstance(r, dict)]


def _extract_frame_integrity(metrics: dict, meta_by_id: dict[str, dict] | None = None) -> dict:
    """Return a normalized run-level frame_integrity audit dict (backward compatible)."""
    agg_fi = (metrics.get("aggregate") or {}).get("frame_integrity")
    if isinstance(agg_fi, dict) and agg_fi.get("status") in ("PASS", "FLAGGED", "UNVERIFIED"):
        return dict(agg_fi)
    per_case = _per_case_list(metrics)
    return summarize_frame_integrity(per_case, meta_by_id=meta_by_id)


def _fmt_integrity_badge(fi: dict | None) -> str:
    if not isinstance(fi, dict):
        return "UNVERIFIED"
    status = str(fi.get("status") or "UNVERIFIED")
    if status == "FLAGGED":
        nf = int(fi.get("n_flagged") or 0)
        nc = int(fi.get("n_checked") or 0)
        return f"FLAGGED ({nf}/{nc})" if nc > 0 else "FLAGGED"
    return status


def _extract(metrics: dict) -> dict:
    """Extract scalar summary metrics using case-weighted (sample-weighted) aggregation.

    Every valid scored case within the active protocol group carries equal weight (1.0),
    preventing small-sample protocols (such as 1-case ``drift``) from getting inflated
    per-case weight and keeping Core vs OOD splits directly comparable. When legacy
    ``metrics.json`` inputs omit ``per_case``, protocol means are weighted by
    ``per_protocol[p]["n_cases"]`` (defaulting to 1 if absent).
    """
    row: dict[str, float | None] = {}
    proto = (metrics.get("aggregate") or {}).get("per_protocol") or {}
    per_case = _per_case_list(metrics)
    switch_protos = CONTROL_PROTOS + ("counterfactual",)

    def mean_protos(key: str, protos: tuple[str, ...]) -> float | None:
        if per_case:
            pset = set(protos)
            vals = [
                float(r[key])
                for r in per_case
                if r.get("protocol") in pset and _is_finite(r.get(key))
            ]
            if vals:
                return float(np.mean(vals))
        # Fallback for legacy/synthetic metrics dicts lacking per_case (or key only in per_protocol)
        w_sum = 0.0
        v_sum = 0.0
        for p in protos:
            s = proto.get(p)
            if isinstance(s, dict) and _is_finite(s.get(key)):
                raw_n = s.get("n_cases")
                w = float(raw_n) if _is_finite(raw_n) and float(raw_n) > 0.0 else 1.0
                v_sum += w * float(s[key])
                w_sum += w
        return float(v_sum / w_sum) if w_sum > 0.0 else None

    def mean_single(key: str, src: dict) -> float | None:
        return float(src[key]) if isinstance(src, dict) and _is_finite(src.get(key)) else None

    row["flow_cos"] = mean_protos("flow_cos", CONTROL_PROTOS)
    row["flow_mag_ratio"] = mean_protos("flow_mag_ratio", CONTROL_PROTOS)
    row["axis_purity"] = mean_protos("axis_purity", CONTROL_PROTOS)
    row["switch_latency_frames"] = mean_protos("switch_latency_frames", switch_protos)
    row["flow_gain_score"] = mean_protos("flow_gain_score", CONTROL_PROTOS)
    row["revisit_dino"] = mean_protos("revisit_dino", CONTROL_PROTOS)
    row["revisit_dino_floor"] = mean_protos("revisit_dino_floor", CONTROL_PROTOS)
    row["revisit_dino_norm"] = mean_protos("revisit_dino_norm", CONTROL_PROTOS)
    row["revisit_ssim"] = mean_protos("revisit_ssim", CONTROL_PROTOS)
    row["revisit_ssim_floor"] = mean_protos("revisit_ssim_floor", CONTROL_PROTOS)
    row["revisit_ssim_norm"] = mean_protos("revisit_ssim_norm", CONTROL_PROTOS)
    row["revisit_lpips"] = mean_protos("revisit_lpips", CONTROL_PROTOS)
    row["revisit_dino_est_pose"] = mean_protos("revisit_dino_est_pose", CONTROL_PROTOS)
    row["revisit_ssim_est_pose"] = mean_protos("revisit_ssim_est_pose", CONTROL_PROTOS)
    row["permanence_dino"] = mean_protos("permanence_dino", MEMORY_PROTOS)
    row["permanence_dino_floor"] = mean_protos("permanence_dino_floor", MEMORY_PROTOS)
    row["permanence_dino_norm"] = mean_protos("permanence_dino_norm", MEMORY_PROTOS)
    row["drift_slope_per_s"] = mean_protos("drift_slope_per_s", CONTROL_PROTOS)
    row["null_motion_px"] = mean_protos("null_motion_px", ("null_action",))
    row["chunk_boundary_dino_jump"] = mean_protos("chunk_boundary_dino_jump", CHUNK_PROTOS)
    row["rollout_dino_auc"] = mean_protos("rollout_dino_auc", CONTROL_PROTOS)
    row["flow_cos_decay_slope"] = mean_protos("flow_cos_decay_slope", CONTROL_PROTOS)
    row["drift_loop1_dino"] = mean_protos("drift_loop1_dino", ("drift",))
    row["drift_loop2_dino"] = mean_protos("drift_loop2_dino", ("drift",))
    row["drift_loop3_dino"] = mean_protos("drift_loop3_dino", ("drift",))
    row["recon_dino"] = mean_protos("recon_dino", CHUNK_PROTOS)
    row["recon_ssim"] = mean_protos("recon_ssim", CHUNK_PROTOS)

    cf = (metrics.get("aggregate") or {}).get("counterfactual") or {}
    cf_sum = cf.get("_summary", {}) if isinstance(cf, dict) else {}
    row["cf_action_sep"] = mean_single("cf_action_sep", cf_sum)
    row["cf_lr_sep"] = mean_single("cf_lr_sep", cf_sum)
    row["cf_dir_score"] = mean_single("cf_dir_score", cf_sum)
    row["cf_dir_correct"] = mean_single("cf_dir_correct", cf_sum)
    row["cf_null_drift"] = mean_single("cf_null_drift", cf_sum)
    row["asr_mean"] = mean_single("asr_mean", cf_sum)

    cost = (metrics.get("aggregate") or {}).get("cost") or {}
    row["latency_s_mean"] = mean_single("latency_s_mean", cost)
    row["realtime_factor"] = mean_single("realtime_factor", cost)
    s_per_vid = mean_single("s_per_video_s", cost)
    if s_per_vid is None and _is_finite(row["realtime_factor"]) and float(row["realtime_factor"]) > 0.0:
        s_per_vid = 1.0 / float(row["realtime_factor"])
    row["s_per_video_s"] = s_per_vid
    row["peak_vram_gb"] = mean_single("peak_vram_gb", cost)
    return row


def _composite_world_score(
    control: float | None,
    memory: float | None,
    stability: float | None,
    causality: float | None,
    *,
    has_stability: bool = True,
    has_causality: bool = True,
) -> float | None:
    """4-pillar weighted geometric mean in [0, 100].

    Weights: Control 0.30, Memory 0.30, Stability 0.20, Causality 0.20.
    Only measured auxiliary pillars (Stability / Causality) enter the product, with
    weights renormalized so legacy runs without counterfactual or stability gracefully
    fall back without artificial zeroing. Any active pillar at 0 zeroes World Score,
    ensuring degenerate static (C≈0, K=0) and action-blind T2V (K=0) baselines cannot
    farm a high composite score.
    """
    if not _is_finite(control) or not _is_finite(memory):
        return None
    active: list[tuple[float, float]] = [
        (max(0.0, float(control)), WORLD_SCORE_WEIGHTS["control"]),
        (max(0.0, float(memory)), WORLD_SCORE_WEIGHTS["memory"]),
    ]
    if has_stability and _is_finite(stability):
        active.append((max(0.0, float(stability)), WORLD_SCORE_WEIGHTS["stability"]))
    if has_causality and _is_finite(causality):
        active.append((max(0.0, float(causality)), WORLD_SCORE_WEIGHTS["causality"]))
    if any(v <= 0.0 for v, _ in active):
        return 0.0
    wsum = sum(w for _, w in active)
    log_sum = sum((w / wsum) * math.log(v) for v, w in active)
    return float(np.clip(math.exp(log_sum), 0.0, 100.0))


def group_scores(row: dict) -> dict[str, float | None]:
    """Absolute 0-100 scores. Each component is defined so that 100 = oracle-like."""
    parts: dict[str, list[float]] = {g: [] for g in GROUPS}

    def add(group: str, value: float | None) -> None:
        if _is_finite(value):
            parts[group].append(float(np.clip(float(value), 0.0, 1.0)) * 100.0)

    add("control", _clip01(row.get("flow_cos")))
    add("control", _clip01(row.get("axis_purity")))
    lat = row.get("switch_latency_frames")
    if _is_finite(lat):
        add("control", max(0.0, 1.0 - float(lat) / LATENCY_FAIL))
    add("control", _clip01(row.get("flow_gain_score")))

    for raw_key, norm_key in (
        ("revisit_dino", "revisit_dino_norm"),
        ("revisit_ssim", "revisit_ssim_norm"),
        ("permanence_dino", "permanence_dino_norm"),
    ):
        val = row.get(norm_key)
        if not _is_finite(val):
            val = row.get(raw_key)  # legacy metrics.json without floors
        add("memory", _clip01(val))

    null = row.get("null_motion_px")
    if _is_finite(null):
        add("stability", max(0.0, 1.0 - float(null) / NULL_MOTION_FAIL))
    drift = row.get("drift_slope_per_s")
    if _is_finite(drift):
        add("stability", max(0.0, 1.0 - abs(float(drift)) / DRIFT_FAIL))
    cjump = row.get("chunk_boundary_dino_jump")
    if _is_finite(cjump):
        add("stability", max(0.0, 1.0 - max(0.0, float(cjump)) / CHUNK_JUMP_FAIL))

    sep = row.get("cf_action_sep")
    cf_drift = row.get("cf_null_drift")
    if _is_finite(sep) and _is_finite(cf_drift):
        sens_null = float(_clip01(float(sep) / CF_SEP_REF))
        lr_sep = row.get("cf_lr_sep")
        if _is_finite(lr_sep):
            sens_lr = float(_clip01(float(lr_sep) / CF_SEP_REF))
            sens = math.sqrt(sens_null * sens_lr)
        else:
            sens = sens_null
        dir_score = row.get("cf_dir_score")
        dir_f = float(_clip01(float(dir_score))) if _is_finite(dir_score) else 1.0
        spec = 1.0 / (1.0 + max(0.0, float(cf_drift)) / CF_NULL_DRIFT_HALF)
        add("causality", float(sens * dir_f * spec))
    else:
        asr = row.get("asr_mean")
        if _is_finite(asr):
            add("causality", max(0.0, float(asr)) / (max(0.0, float(asr)) + ASR_HALF))

    out: dict[str, float | None] = {g: (float(np.mean(v)) if v else 0.0) for g, v in parts.items()}
    if not parts["causality"]:
        out["causality"] = None
    control, memory = out.get("control"), out.get("memory")
    out["ctrl_mem_score"] = (
        float(np.sqrt(max(control, 0.0) * max(memory, 0.0))) if control is not None and memory is not None else None
    )
    out["world_score"] = _composite_world_score(
        control,
        memory,
        out.get("stability"),
        out.get("causality"),
        has_stability=bool(parts["stability"]),
        has_causality=bool(parts["causality"]),
    )
    return out


def coverage(metrics: dict) -> tuple[int, dict[str, int]]:
    """Cases actually scored, and how many per protocol."""
    per_case = metrics.get("per_case") or []
    if isinstance(per_case, dict):
        per_case = list(per_case.values())
    counts: dict[str, int] = {}
    for row in per_case:
        proto = row.get("protocol") if isinstance(row, dict) else None
        if proto:
            counts[proto] = counts.get(proto, 0) + 1
    return len(per_case), dict(sorted(counts.items()))


# ---------------------------------------------------------------------------
# Stratified bootstrap 95% confidence intervals
# ---------------------------------------------------------------------------
_BOOT_RAW_KEYS = (
    "flow_cos",
    "flow_gain_score",
    "revisit_dino_norm",
    "revisit_dino_est_pose",
    "permanence_dino_norm",
    "recon_dino",
    "rollout_dino_auc",
    "chunk_boundary_dino_jump",
    "null_motion_px",
    "drift_slope_per_s",
    "cf_action_sep",
    "cf_lr_sep",
    "cf_dir_score",
)


def _vmean_rows(arrays: list[np.ndarray], n_boot: int) -> np.ndarray:
    """Element-wise nanmean across a list of (n_boot,) arrays without RuntimeWarnings."""
    if not arrays:
        return np.full(n_boot, np.nan, dtype=np.float64)
    stacked = np.stack(arrays, axis=0)
    valid = ~np.isnan(stacked)
    cnt = valid.sum(axis=0)
    tot = np.where(valid, stacked, 0.0).sum(axis=0)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _vclip01(arr: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(arr), np.nan, np.clip(arr, 0.0, 1.0))


def stratified_bootstrap_ci(
    metrics: dict,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, dict]:
    """Stratified percentile bootstrap CIs for group scores and key raw metrics.

    Non-counterfactual cases are resampled with replacement within each protocol stratum;
    counterfactual triplets are resampled as coupled groups so action/null pairs stay paired.
    Returns ``ci_low = ci_high = boot_std = None`` whenever a statistic has ``n_eff < 2`` or
    every contributing stratum has size ``< 2``.
    """
    row_pt = _extract(metrics)
    gs_pt = group_scores(row_pt)

    per_case_raw = metrics.get("per_case") or []
    if isinstance(per_case_raw, dict):
        per_case = list(per_case_raw.values())
    else:
        per_case = [r for r in per_case_raw if isinstance(r, dict)]

    cf_dict = (metrics.get("aggregate") or {}).get("counterfactual") or {}
    cf_groups: dict[str, dict] = {
        k: v for k, v in cf_dict.items() if k != "_summary" and isinstance(v, dict)
    }

    all_point = {**{k: row_pt.get(k) for k in _BOOT_RAW_KEYS}, **{k: gs_pt.get(k) for k in GROUP_SCORE_KEYS}}
    if n_boot <= 0 or (not per_case and not cf_groups):
        return {
            k: {
                "point": float(v) if _is_finite(v) else None,
                "ci_low": None,
                "ci_high": None,
                "boot_std": None,
                "n_eff": 0,
            }
            for k, v in all_point.items()
            if _is_finite(v)
        }

    # Group non-CF per_case rows by protocol
    by_proto: dict[str, list[dict]] = {}
    cf_cases: list[dict] = []
    for r in per_case:
        p = r.get("protocol")
        if not p:
            continue
        if p == "counterfactual":
            cf_cases.append(r)
        else:
            by_proto.setdefault(p, []).append(r)

    # Map counterfactual per_case rows to their CF group id
    cid_to_group: dict[str, str] = {}
    for gname, gval in cf_groups.items():
        for cid in gval.get("members") or []:
            cid_to_group[cid] = gname

    cf_group_order = sorted(cf_groups.keys())
    cf_case_by_group: dict[str, list[dict]] = {g: [] for g in cf_group_order}
    for r in cf_cases:
        cid = str(r.get("case_id") or "")
        g = cid_to_group.get(cid)
        if g is None and cid:
            prefix = cid.rsplit("__", 1)[0]
            cand = f"{prefix}__cf"
            g = cand if cand in cf_case_by_group else cand
        if g is not None:
            if g not in cf_case_by_group:
                cf_case_by_group[g] = []
                cf_group_order.append(g)
            cf_case_by_group[g].append(r)

    rng = np.random.default_rng(seed)

    # Pre-sample each non-CF protocol stratum (track sums + valid counts for case-weighted pooling)
    proto_keys = (
        "flow_cos",
        "axis_purity",
        "switch_latency_frames",
        "flow_gain_score",
        "revisit_dino",
        "revisit_dino_norm",
        "revisit_dino_est_pose",
        "revisit_ssim",
        "revisit_ssim_norm",
        "permanence_dino",
        "permanence_dino_norm",
        "recon_dino",
        "rollout_dino_auc",
        "drift_slope_per_s",
        "null_motion_px",
        "chunk_boundary_dino_jump",
    )
    proto_boot_sum: dict[str, dict[str, np.ndarray]] = {}
    proto_boot_cnt: dict[str, dict[str, np.ndarray]] = {}
    proto_valid_counts: dict[str, dict[str, int]] = {}
    for p in sorted(by_proto):
        rows_p = by_proto[p]
        np_len = len(rows_p)
        idx_p = rng.integers(0, np_len, size=(n_boot, np_len))
        proto_boot_sum[p] = {}
        proto_boot_cnt[p] = {}
        proto_valid_counts[p] = {}
        for k in proto_keys:
            vals = np.array(
                [float(r[k]) if _is_finite(r.get(k)) else np.nan for r in rows_p],
                dtype=np.float64,
            )
            n_val = int(np.sum(~np.isnan(vals)))
            proto_valid_counts[p][k] = n_val
            if n_val == 0:
                continue
            samp = vals[idx_p]
            mask = ~np.isnan(samp)
            proto_boot_sum[p][k] = np.where(mask, samp, 0.0).sum(axis=1)
            proto_boot_cnt[p][k] = mask.sum(axis=1).astype(np.float64)

    # Pre-sample coupled CF groups (group-level CF metrics + member case metrics)
    cf_boot: dict[str, np.ndarray] = {}
    cf_valid_counts: dict[str, int] = {}
    cf_case_boot_sum: dict[str, np.ndarray] = {}
    cf_case_boot_cnt: dict[str, np.ndarray] = {}
    cf_case_group_counts: dict[str, int] = {}
    n_cf_groups = len(cf_group_order)
    if n_cf_groups > 0:
        idx_cf = rng.integers(0, n_cf_groups, size=(n_boot, n_cf_groups))
        for k in ("cf_action_sep", "cf_lr_sep", "cf_dir_score", "cf_null_drift"):
            vals = np.array(
                [
                    float(cf_groups[g][k]) if (g in cf_groups and _is_finite(cf_groups[g].get(k))) else np.nan
                    for g in cf_group_order
                ],
                dtype=np.float64,
            )
            n_val = int(np.sum(~np.isnan(vals)))
            cf_valid_counts[k] = n_val
            if n_val > 0:
                samp = vals[idx_cf]
                mask = ~np.isnan(samp)
                cnt = mask.sum(axis=1)
                cf_boot[k] = np.where(cnt > 0, np.where(mask, samp, 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan)

        # Legacy asr_mean across pairs per group
        asr_vals = []
        for g in cf_group_order:
            pairs = (cf_groups.get(g) or {}).get("pairs") or {}
            ap = [float(p["asr_capped"]) for p in pairs.values() if isinstance(p, dict) and _is_finite(p.get("asr_capped"))]
            asr_vals.append(float(np.mean(ap)) if ap else np.nan)
        asr_arr = np.array(asr_vals, dtype=np.float64)
        n_asr = int(np.sum(~np.isnan(asr_arr)))
        cf_valid_counts["asr_mean"] = n_asr
        if n_asr > 0:
            samp = asr_arr[idx_cf]
            mask = ~np.isnan(samp)
            cnt = mask.sum(axis=1)
            cf_boot["asr_mean"] = np.where(cnt > 0, np.where(mask, samp, 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan)

        for k in ("switch_latency_frames", "chunk_boundary_dino_jump", "recon_dino"):
            sums = np.zeros(n_cf_groups, dtype=np.float64)
            cnts = np.zeros(n_cf_groups, dtype=np.float64)
            g_with_val = 0
            for gi, g in enumerate(cf_group_order):
                vs = [float(r[k]) for r in cf_case_by_group.get(g, []) if _is_finite(r.get(k))]
                if vs:
                    sums[gi] = float(np.sum(vs))
                    cnts[gi] = float(len(vs))
                    g_with_val += 1
            cf_case_group_counts[k] = g_with_val
            if g_with_val > 0:
                cf_case_boot_sum[k] = sums[idx_cf].sum(axis=1)
                cf_case_boot_cnt[k] = cnts[idx_cf].sum(axis=1)

    def _collect_proto_mean(key: str, protos: tuple[str, ...]) -> tuple[np.ndarray, dict[str, int]]:
        tot_sum = np.zeros(n_boot, dtype=np.float64)
        tot_cnt = np.zeros(n_boot, dtype=np.float64)
        strata: dict[str, int] = {}
        for p in protos:
            if p == "counterfactual":
                if key in cf_case_boot_sum:
                    tot_sum += cf_case_boot_sum[key]
                    tot_cnt += cf_case_boot_cnt[key]
                    strata["counterfactual"] = cf_case_group_counts[key]
            elif p in proto_boot_sum and key in proto_boot_sum[p]:
                tot_sum += proto_boot_sum[p][key]
                tot_cnt += proto_boot_cnt[p][key]
                strata[p] = proto_valid_counts[p][key]
        if not strata:
            return np.full(n_boot, np.nan, dtype=np.float64), strata
        return np.where(tot_cnt > 0.0, tot_sum / np.maximum(tot_cnt, 1.0), np.nan), strata

    # Vectorized _extract (case-weighted across active strata)
    b_raw: dict[str, np.ndarray] = {}
    b_strata: dict[str, dict[str, int]] = {}
    for key, protos in (
        ("flow_cos", CONTROL_PROTOS),
        ("axis_purity", CONTROL_PROTOS),
        ("switch_latency_frames", CONTROL_PROTOS + ("counterfactual",)),
        ("flow_gain_score", CONTROL_PROTOS),
        ("revisit_dino", CONTROL_PROTOS),
        ("revisit_dino_norm", CONTROL_PROTOS),
        ("revisit_dino_est_pose", CONTROL_PROTOS),
        ("revisit_ssim", CONTROL_PROTOS),
        ("revisit_ssim_norm", CONTROL_PROTOS),
        ("permanence_dino", MEMORY_PROTOS),
        ("permanence_dino_norm", MEMORY_PROTOS),
        ("recon_dino", CHUNK_PROTOS),
        ("rollout_dino_auc", CONTROL_PROTOS),
        ("drift_slope_per_s", CONTROL_PROTOS),
        ("null_motion_px", ("null_action",)),
        ("chunk_boundary_dino_jump", CHUNK_PROTOS),
    ):
        arr, st = _collect_proto_mean(key, protos)
        b_raw[key] = arr
        b_strata[key] = st

    for key in ("cf_action_sep", "cf_lr_sep", "cf_dir_score", "cf_null_drift", "asr_mean"):
        if key in cf_boot:
            b_raw[key] = cf_boot[key]
            b_strata[key] = {"counterfactual": cf_valid_counts[key]}
        else:
            b_raw[key] = np.full(n_boot, np.nan, dtype=np.float64)
            b_strata[key] = {}

    # Vectorized group_scores
    def _merge_strata(keys: Iterable[str]) -> dict[str, int]:
        merged: dict[str, int] = {}
        for k in keys:
            for s, c in b_strata.get(k, {}).items():
                merged[s] = max(merged.get(s, 0), c)
        return merged

    ctrl_parts = [
        _vclip01(b_raw["flow_cos"]) * 100.0,
        _vclip01(b_raw["axis_purity"]) * 100.0,
        _vclip01(1.0 - b_raw["switch_latency_frames"] / LATENCY_FAIL) * 100.0,
        _vclip01(b_raw["flow_gain_score"]) * 100.0,
    ]
    b_ctrl = _vmean_rows(ctrl_parts, n_boot)
    b_ctrl = np.where(np.isnan(b_ctrl), 0.0, b_ctrl)
    ctrl_strata = _merge_strata(("flow_cos", "axis_purity", "switch_latency_frames", "flow_gain_score"))

    mem_parts = []
    mem_keys_used = []
    for rk, nk in (
        ("revisit_dino", "revisit_dino_norm"),
        ("revisit_ssim", "revisit_ssim_norm"),
        ("permanence_dino", "permanence_dino_norm"),
    ):
        use = np.where(np.isnan(b_raw[nk]), b_raw[rk], b_raw[nk])
        mem_parts.append(_vclip01(use) * 100.0)
        mem_keys_used.append(nk if b_strata.get(nk) else rk)
    b_mem = _vmean_rows(mem_parts, n_boot)
    b_mem = np.where(np.isnan(b_mem), 0.0, b_mem)
    mem_strata = _merge_strata(mem_keys_used)

    stab_parts = [
        _vclip01(1.0 - b_raw["null_motion_px"] / NULL_MOTION_FAIL) * 100.0,
        _vclip01(1.0 - np.abs(b_raw["drift_slope_per_s"]) / DRIFT_FAIL) * 100.0,
        _vclip01(1.0 - np.maximum(0.0, b_raw["chunk_boundary_dino_jump"]) / CHUNK_JUMP_FAIL) * 100.0,
    ]
    b_stab = _vmean_rows(stab_parts, n_boot)
    b_stab = np.where(np.isnan(b_stab), 0.0, b_stab)
    stab_strata = _merge_strata(("null_motion_px", "drift_slope_per_s", "chunk_boundary_dino_jump"))

    has_sep_drift = (~np.isnan(b_raw["cf_action_sep"])) & (~np.isnan(b_raw["cf_null_drift"]))
    sens_null = _vclip01(b_raw["cf_action_sep"] / CF_SEP_REF)
    sens_lr = _vclip01(b_raw["cf_lr_sep"] / CF_SEP_REF)
    sens = np.where(np.isnan(sens_lr), sens_null, np.sqrt(np.maximum(0.0, sens_null * sens_lr)))
    dir_f = np.where(np.isnan(b_raw["cf_dir_score"]), 1.0, _vclip01(b_raw["cf_dir_score"]))
    spec = 1.0 / (1.0 + np.maximum(0.0, b_raw["cf_null_drift"]) / CF_NULL_DRIFT_HALF)
    caus_new = _vclip01(sens * dir_f * spec) * 100.0
    asr_pos = np.maximum(0.0, b_raw["asr_mean"])
    caus_old = _vclip01(asr_pos / (asr_pos + ASR_HALF)) * 100.0
    b_caus = np.where(has_sep_drift, caus_new, caus_old)
    caus_strata = _merge_strata(("cf_action_sep", "cf_lr_sep", "cf_dir_score", "cf_null_drift", "asr_mean"))

    b_cm = np.sqrt(np.maximum(b_ctrl, 0.0) * np.maximum(b_mem, 0.0))
    cm_strata = dict(ctrl_strata)
    for s, c in mem_strata.items():
        cm_strata[s] = max(cm_strata.get(s, 0), c)

    # 4-pillar vectorized World Score matching _composite_world_score()
    active_pillars: list[tuple[np.ndarray, float, dict[str, int]]] = [
        (np.maximum(b_ctrl, 0.0), WORLD_SCORE_WEIGHTS["control"], ctrl_strata),
        (np.maximum(b_mem, 0.0), WORLD_SCORE_WEIGHTS["memory"], mem_strata),
    ]
    if stab_strata:
        active_pillars.append((np.maximum(b_stab, 0.0), WORLD_SCORE_WEIGHTS["stability"], stab_strata))
    if caus_strata:
        active_pillars.append((np.where(np.isnan(b_caus), 0.0, np.maximum(b_caus, 0.0)), WORLD_SCORE_WEIGHTS["causality"], caus_strata))

    wsum = sum(w for _, w, _ in active_pillars)
    pos_mask = np.ones(n_boot, dtype=bool)
    log_acc = np.zeros(n_boot, dtype=np.float64)
    ws_strata: dict[str, int] = {}
    for arr_p, w_p, st_p in active_pillars:
        pos_mask &= arr_p > 0.0
        safe_p = np.where(arr_p > 0.0, arr_p, 1.0)
        log_acc += (w_p / wsum) * np.log(safe_p)
        for s, c in st_p.items():
            ws_strata[s] = max(ws_strata.get(s, 0), c)
    b_ws = np.where(pos_mask, np.clip(np.exp(log_acc), 0.0, 100.0), 0.0)

    draws_map = {
        **{k: (b_raw[k], b_strata[k]) for k in _BOOT_RAW_KEYS},
        "control": (b_ctrl, ctrl_strata),
        "memory": (b_mem, mem_strata),
        "stability": (b_stab, stab_strata),
        "causality": (b_caus, caus_strata),
        "ctrl_mem_score": (b_cm, cm_strata),
        "world_score": (b_ws, ws_strata),
    }

    alpha = 1.0 - float(ci)
    out: dict[str, dict] = {}
    for k, pt in all_point.items():
        if not _is_finite(pt):
            continue
        arr, strata = draws_map[k]
        unit_counts = [c for c in strata.values() if c > 0]
        n_eff = int(sum(unit_counts))
        can_ci = n_eff >= 2 and any(c >= 2 for c in unit_counts)
        valid_draws = arr[~np.isnan(arr)]
        if can_ci and valid_draws.size >= 2:
            lo = float(np.quantile(valid_draws, alpha / 2.0))
            hi = float(np.quantile(valid_draws, 1.0 - alpha / 2.0))
            bstd = float(np.std(valid_draws, ddof=1))
        else:
            lo = hi = bstd = None
        out[k] = {
            "point": float(pt),
            "ci_low": lo,
            "ci_high": hi,
            "boot_std": bstd,
            "n_eff": n_eff,
        }
    return out


# ---------------------------------------------------------------------------
# Multi-seed resolution & aggregation
# ---------------------------------------------------------------------------
def resolve_result_groups(
    paths: Iterable[str],
    merge_seeds: bool = False,
) -> list[tuple[str, list[pathlib.Path]]]:
    """Resolve CLI ``--results`` specs into ordered ``(model_name, [seed_dirs])`` groups.

    Supports three forms:
    1. Explicit ``name=dir1,dir2,dir3``
    2. Nested seed directory ``model_dir/`` containing ``seed_*/metrics.json`` (or child ``*/metrics.json``)
    3. Sibling directories matching ``<base>_seed<N>`` or ``<base>_s<N>`` when ``merge_seeds=True``
    """
    raw_entries: list[tuple[str, list[pathlib.Path], bool]] = []  # (name, dirs, is_single_auto)
    for spec in paths:
        if "=" in spec:
            name, rest = spec.split("=", 1)
            dirs = [pathlib.Path(d.strip()) for d in rest.split(",") if d.strip()]
            valid = [d for d in dirs if (d / "metrics.json").is_file()]
            if valid:
                raw_entries.append((name.strip(), valid, False))
            continue

        p = pathlib.Path(spec)
        if (p / "metrics.json").is_file():
            raw_entries.append((p.name, [p], True))
            continue
        if p.is_dir():
            seed_subs = sorted(
                d for d in p.iterdir() if d.is_dir() and d.name.startswith("seed_") and (d / "metrics.json").is_file()
            )
            if not seed_subs:
                seed_subs = sorted(d for d in p.iterdir() if d.is_dir() and (d / "metrics.json").is_file())
            if seed_subs:
                raw_entries.append((p.name, seed_subs, False))

    if not merge_seeds:
        return [(name, dirs) for name, dirs, _ in raw_entries]

    # Count how many single-auto entries match each base name
    base_counts: dict[str, int] = {}
    for name, _, is_auto in raw_entries:
        if is_auto:
            m = _SEED_SUFFIX_RE.match(name)
            if m:
                base = m.group(1)
                base_counts[base] = base_counts.get(base, 0) + 1

    grouped: list[tuple[str, list[pathlib.Path]]] = []
    base_pos: dict[str, int] = {}
    for name, dirs, is_auto in raw_entries:
        if is_auto:
            m = _SEED_SUFFIX_RE.match(name)
            if m and base_counts.get(m.group(1), 0) >= 2:
                base = m.group(1)
                if base in base_pos:
                    grouped[base_pos[base]][1].extend(dirs)
                else:
                    base_pos[base] = len(grouped)
                    grouped.append((base, list(dirs)))
                continue
        grouped.append((name, list(dirs)))
    return grouped


def _average_metrics_across_seeds(seed_metrics: list[tuple[str, dict]]) -> dict:
    """Build a seed-averaged metrics dict (per_case + aggregate) for scene-stratified CIs."""
    if len(seed_metrics) == 1:
        return seed_metrics[0][1]

    # 1. Average per_case scalars by case_id across seeds
    cases_by_id: dict[str, list[dict]] = {}
    for _, m in seed_metrics:
        pc = m.get("per_case") or []
        if isinstance(pc, dict):
            pc = list(pc.values())
        for row in pc:
            if isinstance(row, dict) and row.get("case_id"):
                cases_by_id.setdefault(str(row["case_id"]), []).append(row)

    avg_per_case: list[dict] = []
    for cid in sorted(cases_by_id):
        rows = cases_by_id[cid]
        merged: dict = {"case_id": cid, "protocol": rows[0].get("protocol")}
        keys = set().union(*[set(r) for r in rows]) - {"case_id", "protocol"}
        for k in keys:
            vals = [float(r[k]) for r in rows if _is_finite(r.get(k))]
            if vals:
                merged[k] = float(np.mean(vals))
        avg_per_case.append(merged)

    # 2. Average per_protocol
    per_proto: dict[str, dict] = {}
    if avg_per_case:
        by_proto: dict[str, list[dict]] = {}
        for r in avg_per_case:
            if r.get("protocol"):
                by_proto.setdefault(str(r["protocol"]), []).append(r)
        for proto, rows in by_proto.items():
            keys = set().union(*[set(r) for r in rows]) - {"case_id", "protocol"}
            entry: dict = {"n_cases": len(rows)}
            for k in keys:
                vals = [float(r[k]) for r in rows if _is_finite(r.get(k))]
                if vals:
                    entry[k] = float(np.mean(vals))
            per_proto[proto] = entry
    else:
        all_protos = sorted(
            {p for _, m in seed_metrics for p in ((m.get("aggregate") or {}).get("per_protocol") or {})}
        )
        for proto in all_protos:
            srcs = [
                ((m.get("aggregate") or {}).get("per_protocol") or {}).get(proto)
                for _, m in seed_metrics
            ]
            srcs = [s for s in srcs if isinstance(s, dict)]
            keys = set().union(*[set(s) for s in srcs])
            entry = {}
            for k in keys:
                vals = [float(s[k]) for s in srcs if _is_finite(s.get(k))]
                if vals:
                    entry[k] = float(np.mean(vals))
            per_proto[proto] = entry

    # 3. Average counterfactual groups
    cf_groups_by_name: dict[str, list[dict]] = {}
    for _, m in seed_metrics:
        cf = (m.get("aggregate") or {}).get("counterfactual") or {}
        if isinstance(cf, dict):
            for g, v in cf.items():
                if g != "_summary" and isinstance(v, dict):
                    cf_groups_by_name.setdefault(g, []).append(v)

    avg_cf: dict = {}
    for g in sorted(cf_groups_by_name):
        glist = cf_groups_by_name[g]
        g_out: dict = {"members": glist[0].get("members", []), "pairs": {}}
        scalar_keys = set().union(*[set(x) for x in glist]) - {"members", "pairs"}
        for k in scalar_keys:
            vals = [float(x[k]) for x in glist if _is_finite(x.get(k))]
            if vals:
                g_out[k] = float(np.mean(vals))
        all_pairs = sorted({pk for x in glist for pk in (x.get("pairs") or {})})
        for pk in all_pairs:
            p_srcs = [(x.get("pairs") or {}).get(pk) for x in glist]
            p_srcs = [p for p in p_srcs if isinstance(p, dict)]
            p_out = {}
            for k in set().union(*[set(p) for p in p_srcs]):
                vals = [float(p[k]) for p in p_srcs if _is_finite(p.get(k))]
                if vals:
                    p_out[k] = float(np.mean(vals))
            g_out["pairs"][pk] = p_out
        avg_cf[g] = g_out

    if avg_cf:
        gvals = list(avg_cf.values())

        def _gmean(k: str) -> float | None:
            vs = [float(x[k]) for x in gvals if _is_finite(x.get(k))]
            return float(np.mean(vs)) if vs else None

        asrs = [
            float(p["asr_capped"])
            for x in gvals
            for p in (x.get("pairs") or {}).values()
            if isinstance(p, dict) and _is_finite(p.get("asr_capped"))
        ]
        avg_cf["_summary"] = {
            "n_groups": len(gvals),
            "cf_action_sep": _gmean("cf_action_sep"),
            "cf_null_drift": _gmean("cf_null_drift"),
            "cf_return_gap": _gmean("cf_return_gap"),
            "cf_lr_sep": _gmean("cf_lr_sep"),
            "cf_lr_return_gap": _gmean("cf_lr_return_gap"),
            "cf_dir_score": _gmean("cf_dir_score"),
            "cf_dir_correct": _gmean("cf_dir_correct"),
            "asr_mean": float(np.mean(asrs)) if asrs else None,
        }
    else:
        sums = [
            ((m.get("aggregate") or {}).get("counterfactual") or {}).get("_summary")
            for _, m in seed_metrics
        ]
        sums = [s for s in sums if isinstance(s, dict)]
        if sums:
            s_out = {}
            for k in set().union(*[set(s) for s in sums]):
                vals = [float(s[k]) for s in sums if _is_finite(s.get(k))]
                if vals:
                    s_out[k] = float(np.mean(vals))
            avg_cf["_summary"] = s_out

    # 4. Average cost
    costs = [(m.get("aggregate") or {}).get("cost") for _, m in seed_metrics]
    costs = [c for c in costs if isinstance(c, dict)]
    avg_cost: dict = {}
    if costs:
        for k in set().union(*[set(c) for c in costs]):
            vals = [float(c[k]) for c in costs if _is_finite(c.get(k))]
            if vals:
                avg_cost[k] = float(np.mean(vals))

    return {
        "per_case": avg_per_case,
        "aggregate": {
            "per_protocol": per_proto,
            "counterfactual": avg_cf,
            "cost": avg_cost,
        },
    }


def _merge_seed_integrity(seed_fis: list[dict]) -> dict:
    """Combine per-seed frame_integrity summaries into a model-level audit verdict."""
    if not seed_fis:
        return summarize_frame_integrity([])
    statuses = [str(fi.get("status") or "UNVERIFIED") for fi in seed_fis]
    n_cases = sum(int(fi.get("n_cases") or 0) for fi in seed_fis)
    n_checked = sum(int(fi.get("n_checked") or 0) for fi in seed_fis)
    n_frozen = sum(int(fi.get("n_intentional_freeze") or 0) for fi in seed_fis)
    n_flagged = sum(int(fi.get("n_flagged") or 0) for fi in seed_fis)
    flagged_cases = sorted({str(c) for fi in seed_fis for c in (fi.get("flagged_cases") or [])})
    dup_vals = [float(fi["max_dup_ratio"]) for fi in seed_fis if _is_finite(fi.get("max_dup_ratio"))]
    rw_vals = [float(fi["max_rewound_frame_ratio"]) for fi in seed_fis if _is_finite(fi.get("max_rewound_frame_ratio"))]
    rm_vals = [float(fi["max_rewound_motion_ratio"]) for fi in seed_fis if _is_finite(fi.get("max_rewound_motion_ratio"))]
    run_vals = [int(fi["max_identical_run"]) for fi in seed_fis if _is_finite(fi.get("max_identical_run"))]

    if any(s == "FLAGGED" for s in statuses):
        status = "FLAGGED"
        checked = True
        passed: bool | None = False
    elif all(s == "PASS" for s in statuses):
        status = "PASS"
        checked = True
        passed = True
    else:
        status = "UNVERIFIED"
        checked = n_checked > 0
        passed = None

    return {
        "status": status,
        "checked": checked,
        "passed": passed,
        "n_cases": n_cases,
        "n_checked": n_checked,
        "n_intentional_freeze": n_frozen,
        "n_flagged": n_flagged,
        "flag_rate": float(n_flagged / n_checked) if n_checked > 0 else 0.0,
        "flagged_cases": flagged_cases,
        "max_dup_ratio": max(dup_vals) if dup_vals else None,
        "max_rewound_frame_ratio": max(rw_vals) if rw_vals else None,
        "max_rewound_motion_ratio": max(rm_vals) if rm_vals else None,
        "max_identical_run": max(run_vals) if run_vals else None,
    }


def aggregate_multiseed(
    name: str,
    seed_metrics: list[tuple[str, dict]],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict:
    """Aggregate one or more seed runs of the same model with cross-seed std and bootstrap CIs."""
    per_seed_entries: list[dict] = []
    seed_rows: list[dict] = []
    seed_groups: list[dict] = []
    seed_fis: list[dict] = []
    case_counts: list[int] = []
    proto_counts_list: list[dict[str, int]] = []

    for slabel, m in seed_metrics:
        row_s = _extract(m)
        gs_s = group_scores(row_s)
        fi_s = _extract_frame_integrity(m)
        cov_n, cov_p = coverage(m)
        seed_rows.append(row_s)
        seed_groups.append(gs_s)
        seed_fis.append(fi_s)
        case_counts.append(cov_n)
        proto_counts_list.append(cov_p)
        per_seed_entries.append(
            {
                "seed_label": slabel,
                "seeds": (m.get("aggregate") or {}).get("seeds"),
                "n_cases": cov_n,
                "per_protocol_counts": cov_p,
                "frame_integrity": fi_s,
                "raw": row_s,
                "group_scores": gs_s,
            }
        )

    n_seeds = len(seed_metrics)
    mismatch = len(set(case_counts)) > 1 or any(p != proto_counts_list[0] for p in proto_counts_list[1:])
    warning = (
        f"case coverage mismatch across {n_seeds} seeds: {case_counts}"
        if mismatch
        else None
    )

    all_raw_keys = sorted(set().union(*[set(r) for r in seed_rows])) if seed_rows else []
    raw_mean: dict[str, float | None] = {}
    raw_std: dict[str, float | None] = {}
    for k in all_raw_keys:
        vals = [float(r[k]) for r in seed_rows if _is_finite(r.get(k))]
        raw_mean[k] = float(np.mean(vals)) if vals else None
        raw_std[k] = float(np.std(vals, ddof=1)) if len(vals) >= 2 else None

    gs_mean: dict[str, float | None] = {}
    gs_std: dict[str, float | None] = {}
    for k in GROUP_SCORE_KEYS:
        vals = [float(g[k]) for g in seed_groups if _is_finite(g.get(k))]
        gs_mean[k] = float(np.mean(vals)) if vals else None
        gs_std[k] = float(np.std(vals, ddof=1)) if len(vals) >= 2 else None

    avg_metrics = _average_metrics_across_seeds(seed_metrics)
    boot_ci = stratified_bootstrap_ci(avg_metrics, n_boot=n_boot, ci=ci, seed=seed) if n_boot > 0 else {}
    # Align bootstrap point field with reported cross-seed mean
    for k, entry in boot_ci.items():
        if k in gs_mean and _is_finite(gs_mean[k]):
            entry["point"] = float(gs_mean[k])
        elif k in raw_mean and _is_finite(raw_mean[k]):
            entry["point"] = float(raw_mean[k])

    rep_cov_n = int(round(float(np.mean(case_counts)))) if case_counts else 0
    rep_cov_protos = proto_counts_list[0] if proto_counts_list else {}
    fi_merged = _merge_seed_integrity(seed_fis)

    return {
        "name": name,
        "n_seeds": n_seeds,
        "seed_labels": [sl for sl, _ in seed_metrics],
        "coverage": {
            "n_cases": rep_cov_n,
            "per_protocol": rep_cov_protos,
            "case_counts_per_seed": case_counts,
            "mismatch": mismatch,
            "warning": warning,
        },
        "frame_integrity": fi_merged,
        "raw": raw_mean,
        "raw_seed_std": raw_std,
        "group_scores": gs_mean,
        "group_seed_std": gs_std,
        "pillars": {
            "control_score": gs_mean.get("control"),
            "memory_score": gs_mean.get("memory"),
            "stability_score": gs_mean.get("stability"),
            "causality_score": gs_mean.get("causality"),
            "ctrl_mem_score": gs_mean.get("ctrl_mem_score"),
            "world_score": gs_mean.get("world_score"),
        },
        "bootstrap_ci": boot_ci,
        "per_seed": per_seed_entries,
        "per_protocol": (avg_metrics.get("aggregate") or {}).get("per_protocol") or {},
        "counterfactual": (avg_metrics.get("aggregate") or {}).get("counterfactual") or {},
    }


def build_report_data(
    groups: list[tuple[str, list[tuple[str, dict]]]],
    title: str = "WorldLoop leaderboard",
    bootstrap_n: int = 2000,
    bootstrap_seed: int = 0,
    strict_integrity: bool = False,
) -> dict:
    """Build structured report data (for Markdown rendering and JSON export)."""
    models_out: dict[str, dict] = {}
    disqualified_out: dict[str, dict] = {}
    for name, seed_metrics in groups:
        if not seed_metrics:
            continue
        entry = aggregate_multiseed(
            name,
            seed_metrics,
            n_boot=bootstrap_n,
            seed=bootstrap_seed,
        )
        is_flagged = (entry.get("frame_integrity") or {}).get("status") == "FLAGGED"
        entry["disqualified"] = bool(strict_integrity and is_flagged)
        if strict_integrity and is_flagged:
            disqualified_out[name] = entry
        else:
            models_out[name] = entry
    return {
        "title": title,
        "protocol_version": "0.3.0",
        "aggregation_weighting": "case_weighted",
        "world_score_weights": dict(WORLD_SCORE_WEIGHTS),
        "strict_integrity": bool(strict_integrity),
        "bootstrap_n": int(bootstrap_n),
        "bootstrap_seed": int(bootstrap_seed),
        "models": models_out,
        "disqualified_models": disqualified_out,
    }


def export_report_json(report_data: dict, path: str | pathlib.Path) -> str:
    """Write strict RFC 8259 JSON (no NaN / Infinity) for ``report_data``."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json(report_data)
    p.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return str(p)


def _render_from_data(data: dict) -> str:
    title = data.get("title", "WorldLoop leaderboard")
    models: dict[str, dict] = data.get("models") or {}
    disqualified: dict[str, dict] = data.get("disqualified_models") or {}
    strict_integrity = bool(data.get("strict_integrity", False))
    lines = [f"# {title}", ""]
    if not models and not disqualified:
        lines.append("_no results yet_")
        return "\n".join(lines) + "\n"

    # ---- Integrity warning banner ----------------------------------------
    all_flagged: list[tuple[str, dict]] = [
        (name, info.get("frame_integrity") or {})
        for name, info in list(models.items()) + list(disqualified.items())
        if (info.get("frame_integrity") or {}).get("status") == "FLAGGED"
    ]
    if all_flagged:
        lines.append("> [!WARNING]")
        flagged_summary = ", ".join(
            f"`{n}` ({int(fi.get('n_flagged') or 0)}/{int(fi.get('n_checked') or 0)} cases)"
            for n, fi in all_flagged
        )
        if strict_integrity:
            lines.append(
                f"> **Frame-integrity audit (`--strict-integrity`):** excluded flagged run(s) "
                f"from main rankings due to replayed/rewound frames during commanded motion: {flagged_summary}."
            )
        else:
            lines.append(
                f"> **Frame-integrity audit:** flagged run(s) repeated frames while the commanded "
                f"camera moved (exporter replay/drop bug): {flagged_summary}. "
                "Re-run with `--strict-integrity` to disqualify flagged runs from main rankings."
            )
        lines.append("")

    if not models:
        lines.append("_all submitted runs were disqualified by `--strict-integrity`_")
        lines.append("")

    if models:
        # ---- Coverage --------------------------------------------------------
        lines += ["## Coverage", ""]
        lines.append("| model | cases | integrity | per protocol |")
        lines.append("|---|---|---|---|")
        for name, info in models.items():
            cov = info["coverage"]
            n_seeds = info["n_seeds"]
            n_str = f"{cov['n_cases']} (×{n_seeds} seeds)" if n_seeds >= 2 else str(cov["n_cases"])
            if cov.get("mismatch"):
                counts_s = "/".join(str(c) for c in cov["case_counts_per_seed"])
                n_str += f" ⚠ ({counts_s})"
            badge = _fmt_integrity_badge(info.get("frame_integrity"))
            detail = ", ".join(f"{k} {v}" for k, v in (cov.get("per_protocol") or {}).items()) or "-"
            lines.append(f"| `{name}` | {n_str} | {badge} | {detail} |")

        # ---- Raw metrics (keep compact single-value formatting!) -------------
        header = ["model"] + [f"{METRICS[k][0]}" for k in METRICS]
        lines += ["", "## Raw metrics", ""]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")
        for name, info in models.items():
            row = info["raw"]
            cells = [f"`{name}`"] + [_fmt(row.get(k)) for k in METRICS]
            lines.append("| " + " | ".join(cells) + " |")

        # ---- Group scores ----------------------------------------------------
        lines += ["", "## Group scores (0-100, higher is better)", ""]
        g_header = [
            "model",
            "Integrity",
            "Control",
            "Memory",
            "Stability",
            "Causality",
            "Ctrl×Mem (v0.2)",
            "**World Score**",
        ]
        lines.append("| " + " | ".join(g_header) + " |")
        lines.append("|" + "|".join(["---"] * len(g_header)) + "|")
        for name, info in models.items():
            gs = info["group_scores"]
            gstd = info["group_seed_std"]
            bci = info["bootstrap_ci"]
            badge = _fmt_integrity_badge(info.get("frame_integrity"))
            cells = [f"`{name}`", badge] + [
                _fmt_group_cell(gs.get(g), gstd.get(g), bci.get(g))
                for g in GROUP_SCORE_KEYS
            ]
            lines.append("| " + " | ".join(cells) + " |")

        # ---- v0.3 Diagnostics & Long-Horizon Decay ---------------------------
        diag_cols = [
            ("revisit_dino_est_pose", "Revisit DINO (est. pose)"),
            ("revisit_ssim_est_pose", "Revisit SSIM (est. pose)"),
            ("recon_dino", "Recon DINO"),
            ("recon_ssim", "Recon SSIM"),
            ("rollout_dino_auc", "Rollout DINO AUC"),
            ("flow_cos_decay_slope", "Flow decay / s"),
            ("drift_loop1_dino", "Drift loop 1"),
            ("drift_loop2_dino", "Drift loop 2"),
            ("drift_loop3_dino", "Drift loop 3"),
        ]
        has_diag = any(
            _is_finite((info.get("raw") or {}).get(k))
            for info in models.values()
            for k, _ in diag_cols
        )
        if has_diag:
            lines += ["", "## Diagnostics & Long-Horizon Decay (v0.3)", ""]
            lines.append("| model | " + " | ".join(lbl for _, lbl in diag_cols) + " |")
            lines.append("|" + "|".join(["---"] * (len(diag_cols) + 1)) + "|")
            for name, info in models.items():
                row = info.get("raw") or {}
                cells = [f"`{name}`"] + [_fmt(row.get(k)) for k, _ in diag_cols]
                lines.append("| " + " | ".join(cells) + " |")

        # ---- 95% Stratified Bootstrap Confidence Intervals -------------------
        has_any_ci = any(
            _is_finite(entry.get("ci_low"))
            for info in models.values()
            for entry in (info.get("bootstrap_ci") or {}).values()
        )
        if has_any_ci:
            lines += ["", "## 95% Stratified Bootstrap Confidence Intervals", ""]
            ci_cols = [
                ("control", "Control", True),
                ("memory", "Memory", True),
                ("stability", "Stability", True),
                ("causality", "Causality", True),
                ("world_score", "World Score", True),
                ("flow_cos", "Flow cos", False),
                ("flow_gain_score", "Flow gain", False),
                ("revisit_dino_norm", "Revisit DINO (norm)", False),
                ("revisit_dino_est_pose", "Revisit DINO (est.)", False),
                ("chunk_boundary_dino_jump", "Chunk jump", False),
                ("cf_lr_sep", "CF L/R sep", False),
                ("cf_dir_score", "CF dir", False),
            ]
            lines.append("| model | " + " | ".join(lbl for _, lbl, _ in ci_cols) + " |")
            lines.append("|" + "|".join(["---"] * (len(ci_cols) + 1)) + "|")
            for name, info in models.items():
                bci = info.get("bootstrap_ci") or {}
                cells = [f"`{name}`"] + [_fmt_ci_cell(bci.get(k), score_scale=sc) for k, _, sc in ci_cols]
                lines.append("| " + " | ".join(cells) + " |")

        # ---- Multi-seed breakdown --------------------------------------------
        has_multiseed = any(info["n_seeds"] >= 2 for info in models.values())
        if has_multiseed:
            lines += ["", "## Multi-seed breakdown", ""]
            lines.append("| model | seed | cases | Integrity | Control | Memory | Stability | Causality | World Score |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for name, info in models.items():
                if info["n_seeds"] < 2:
                    continue
                for ps in info["per_seed"]:
                    gs = ps["group_scores"]
                    sbadge = _fmt_integrity_badge(ps.get("frame_integrity"))
                    lines.append(
                        f"| `{name}` | `{ps['seed_label']}` | {ps['n_cases']} | {sbadge} | "
                        f"{_fmt_score(gs.get('control'))} | {_fmt_score(gs.get('memory'))} | "
                        f"{_fmt_score(gs.get('stability'))} | {_fmt_score(gs.get('causality'))} | "
                        f"{_fmt_score(gs.get('world_score'))} |"
                    )
                gs_m = info["group_scores"]
                gs_s = info["group_seed_std"]

                def _ms_cell(k: str) -> str:
                    if not _is_finite(gs_m.get(k)):
                        return "-"
                    if _is_finite(gs_s.get(k)):
                        return f"{float(gs_m[k]):.1f} ± {float(gs_s[k]):.1f}"
                    return f"{float(gs_m[k]):.1f}"

                lines.append(
                    f"| `{name}` | **mean ± std** | {info['coverage']['n_cases']} | "
                    f"{_fmt_integrity_badge(info.get('frame_integrity'))} | "
                    f"{_ms_cell('control')} | {_ms_cell('memory')} | {_ms_cell('stability')} | "
                    f"{_ms_cell('causality')} | {_ms_cell('world_score')} |"
                )

        # ---- Cost ------------------------------------------------------------
        lines += ["", "## Cost (same GPU unless noted)", ""]
        lines.append("| model | s/vid-s | realtime factor | s/chunk (raw) | peak VRAM (GB) |")
        lines.append("|---|---|---|---|---|")
        for name, info in models.items():
            row = info["raw"]
            lines.append(
                f"| `{name}` | {_fmt(row.get('s_per_video_s'))} | {_fmt(row.get('realtime_factor'))} | "
                f"{_fmt(row.get('latency_s_mean'))} | {_fmt(row.get('peak_vram_gb'))} |"
            )

        # ---- Per-protocol detail ---------------------------------------------
        lines += ["", "## Per-protocol detail", ""]
        lines.append(
            "| model | protocol | flow_cos | flow_gain | flow_mag | int_yaw_deg | int_pitch_deg | "
            "revisit_ssim | revisit_ssim_norm | revisit_dino | revisit_dino_norm | est_pose_dino | "
            "permanence | permanence_norm | recon_dino | auc | chunk_jump | drift/s | null px |"
        )
        lines.append("|" + "|".join(["---"] * 19) + "|")
        for name, info in models.items():
            for proto, vals in sorted((info.get("per_protocol") or {}).items()):
                lines.append(
                    f"| `{name}` | {proto} | {_fmt(vals.get('flow_cos'))} | {_fmt(vals.get('flow_gain_score'))} | "
                    f"{_fmt(vals.get('flow_mag_ratio'))} | {_fmt(vals.get('integrated_yaw_deg'))} | "
                    f"{_fmt(vals.get('integrated_pitch_deg'))} | {_fmt(vals.get('revisit_ssim'))} | "
                    f"{_fmt(vals.get('revisit_ssim_norm'))} | {_fmt(vals.get('revisit_dino'))} | "
                    f"{_fmt(vals.get('revisit_dino_norm'))} | {_fmt(vals.get('revisit_dino_est_pose'))} | "
                    f"{_fmt(vals.get('permanence_dino'))} | {_fmt(vals.get('permanence_dino_norm'))} | "
                    f"{_fmt(vals.get('recon_dino'))} | {_fmt(vals.get('rollout_dino_auc'))} | "
                    f"{_fmt(vals.get('chunk_boundary_dino_jump'))} | {_fmt(vals.get('drift_slope_per_s'))} | "
                    f"{_fmt(vals.get('null_motion_px'))} |"
                )

        # ---- Counterfactual detail -------------------------------------------
        lines += ["", "## Counterfactual detail (per group)", ""]
        has_cf = False
        for name, info in models.items():
            cf = info.get("counterfactual") or {}
            groups_cf = {k: v for k, v in cf.items() if k != "_summary" and isinstance(v, dict)}
            if groups_cf and not has_cf:
                lines.append(
                    "| model | group | action sep | L/R sep | dir score | dir ok | null drift | return gap | legacy ASR |"
                )
                lines.append("|---|---|---|---|---|---|---|---|---|")
                has_cf = True
            for g, vals in sorted(groups_cf.items()):
                asrs = [
                    float(pp["asr_capped"])
                    for pp in (vals.get("pairs") or {}).values()
                    if isinstance(pp, dict) and _is_finite(pp.get("asr_capped"))
                ]
                lines.append(
                    f"| `{name}` | {g} | {_fmt(vals.get('cf_action_sep'))} | {_fmt(vals.get('cf_lr_sep'))} | "
                    f"{_fmt(vals.get('cf_dir_score'))} | {_fmt(vals.get('cf_dir_correct'))} | "
                    f"{_fmt(vals.get('cf_null_drift'))} | {_fmt(vals.get('cf_return_gap'))} | "
                    f"{_fmt(float(np.mean(asrs)) if asrs else None)} |"
                )
        if not has_cf:
            lines.append("_no counterfactual runs_")

    # ---- Disqualified runs (--strict-integrity) --------------------------
    if disqualified:
        lines += ["", "## Disqualified runs (`--strict-integrity`)", ""]
        lines.append("| model | integrity | flag rate | max rewound ratio | flagged cases |")
        lines.append("|---|---|---|---|---|")
        for name, info in disqualified.items():
            fi = info.get("frame_integrity") or {}
            badge = _fmt_integrity_badge(fi)
            fr = _fmt(fi.get("flag_rate"))
            mr = _fmt(fi.get("max_rewound_frame_ratio"))
            fc_list = fi.get("flagged_cases") or []
            fc_str = ", ".join(f"`{c}`" for c in fc_list[:5]) + (" …" if len(fc_list) > 5 else "")
            lines.append(f"| `{name}` | {badge} | {fr} | {mr} | {fc_str or '-'} |")

    # ---- Explanatory footnote (v0.3) -------------------------------------
    lines += [
        "",
        "_Component definitions (WorldLoop v0.3, all mapped to 0-100, 100 = a perfect analytic renderer; "
        "summary metrics use case-weighted aggregation across active protocols so small-sample protocols "
        "like `drift` do not receive inflated per-case weight):_",
        "_Control_ = mean(flow_cos, axis_purity, max(0, 1 − switch_latency/8), flow_gain_score). "
        "`flow_gain_score` = mean over moving segments of `min(ρ, 1/ρ)` for `ρ > 0` (else `0`), "
        "where `ρ = ⟨pred, gt⟩ / |gt|²` is the signed least-squares gain projection onto analytic GT flow "
        "(0.5× and 2.0× both score 0.50; reversed or frozen motion scores 0.0). "
        "`axis_purity` aligns to each segment's commanded axis (horizontal for yaw, vertical for pitch). ",
        "_Memory_ = mean(revisit_dino_norm, revisit_ssim_norm, permanence_dino_norm), each "
        "a similarity scored *relative to a negative-pair floor* measured with the same instrument on "
        "non-revisit frames (≥120° commanded yaw or ≥50° pitch, filtered by flow-estimated pose ≥90°/≥40° "
        "to prevent over-rotation revisit contamination; cross-probe patches for permanence; analytic 180° "
        "panorama fallback for frozen-frame baselines). Raw values and flow-estimated-pose revisit "
        "(`revisit_dino_est_pose`) stay in the tables for audit. ",
        "_Stability_ = mean(max(0, 1 − null_motion/8), max(0, 1 − |drift/s|/0.05), max(0, 1 − chunk_jump/0.15)). "
        "`chunk_jump` (`chunk_boundary_dino_jump`) measures the excess DINOv2 step discontinuity at chunk "
        "seams above the local interior median (max of left/right neighbours to avoid false alarms at "
        "legitimate action switches). ",
        "_Causality_ = `sqrt(clip01(cf_action_sep / 0.25) × clip01(cf_lr_sep / 0.25)) × clip01(cf_dir_score) "
        "× 1 / (1 + cf_null_drift / 0.25)`: action branches must separate from the no-op branch *and* from "
        "each other (`cf_lr_sep`), turn in the commanded optical-flow direction (`cf_dir_score`, geometric "
        "mean across action branches so cheating or wrong-way turns score 0), *and* keep the no-op branch "
        "still (`cf_null_drift`). Legacy `ASR` is audit-only. `-` means counterfactual was not run. ",
        "_Timing:_ `s/vid-s` reports wall-clock seconds per generated video second (`1 / realtime_factor`), "
        "eliminating distortion from averaging raw `s/chunk` across heterogeneous 2 s / 4 s / 18 s rollouts. ",
        "_Uncertainty:_ brackets `[lo, hi]` report 95% stratified percentile bootstrap confidence intervals "
        "(resampled within each protocol stratum with case-weighted pooling and coupled counterfactual groups; "
        "omitted when fewer than 2 independent units contribute). When multiple seeds are aggregated, `± std` "
        "gives the cross-seed sample standard deviation (`ddof=1`). ",
        "_**World Score = Control^0.30 × Memory^0.30 × Stability^0.20 × Causality^0.20** (4-pillar weighted "
        "geometric mean, renormalized over active pillars when counterfactual/stability is absent; v0.2 "
        "`Ctrl×Mem = sqrt(Control × Memory)` is shown alongside for comparison). Raw metrics remain the primary record._",
    ]
    return "\n".join(lines) + "\n"


def render_markdown(
    models: dict[str, dict],
    title: str = "WorldLoop leaderboard",
    bootstrap_n: int = 2000,
    bootstrap_seed: int = 0,
    multiseed_groups: dict[str, list[tuple[str, dict]]] | None = None,
    strict_integrity: bool = False,
) -> str:
    """Render a Markdown leaderboard directly from in-memory ``metrics.json`` dicts."""
    groups: list[tuple[str, list[tuple[str, dict]]]] = []
    if multiseed_groups:
        for name, seed_list in multiseed_groups.items():
            groups.append((name, seed_list))
    for name, m in models.items():
        if multiseed_groups and name in multiseed_groups:
            continue
        groups.append((name, [(name, m)]))
    data = build_report_data(
        groups,
        title=title,
        bootstrap_n=bootstrap_n,
        bootstrap_seed=bootstrap_seed,
        strict_integrity=strict_integrity,
    )
    return _render_from_data(data)


def _load_meta_freeze_flags(run_dir: pathlib.Path, metrics: dict) -> dict[str, dict]:
    """Read ``intentional_freeze`` from sibling ``<case_id>/meta.json`` for legacy ``metrics.json``."""
    meta_by_id: dict[str, dict] = {}
    for row in _per_case_list(metrics):
        cid = row.get("case_id")
        if not cid:
            continue
        mp = run_dir / str(cid) / "meta.json"
        if mp.is_file():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(m, dict):
                    meta_by_id[str(cid)] = m
            except Exception:  # noqa: BLE001
                pass
    return meta_by_id


def build_report(
    results: Iterable[str],
    out_path: str,
    title: str = "WorldLoop leaderboard",
    bootstrap_n: int = 2000,
    bootstrap_seed: int = 0,
    merge_seeds: bool = False,
    json_out: str | pathlib.Path | None = None,
    strict_integrity: bool = False,
) -> str:
    resolved = resolve_result_groups(results, merge_seeds=merge_seeds)
    groups: list[tuple[str, list[tuple[str, dict]]]] = []
    for name, dirs in resolved:
        seed_metrics: list[tuple[str, dict]] = []
        for d in dirs:
            p = d / "metrics.json"
            if not p.is_file():
                continue
            raw = json.loads(p.read_text(encoding="utf-8"))
            agg = raw.get("aggregate") if isinstance(raw, dict) else None
            if isinstance(agg, dict) and not isinstance(agg.get("frame_integrity"), dict):
                meta_by_id = _load_meta_freeze_flags(d, raw)
                agg["frame_integrity"] = summarize_frame_integrity(_per_case_list(raw), meta_by_id=meta_by_id)
            seed_metrics.append((d.name, raw))
        if seed_metrics:
            groups.append((name, seed_metrics))

    data = build_report_data(
        groups,
        title=title,
        bootstrap_n=bootstrap_n,
        bootstrap_seed=bootstrap_seed,
        strict_integrity=strict_integrity,
    )
    md = _render_from_data(data)
    out_p = pathlib.Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(md, encoding="utf-8")
    if json_out is not None:
        export_report_json(data, json_out)
    return str(out_p)
