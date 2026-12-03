"""Submission integrity verifier (``worldloop verify <run_dir_or_metrics>``).

Validates a third-party or local WorldLoop evaluation submission before inclusion on a
leaderboard:
  1. Strict RFC 8259 JSON syntax (rejects bare ``NaN`` / ``Infinity``)
  2. Schema & required fields (``per_case``, ``aggregate.per_protocol``, unique case IDs)
  3. Non-NaN & bounded numeric metrics across ``per_case`` and ``aggregate``
  4. Case coverage & counterfactual group completeness (when ``--cases`` is provided)
  5. Frame-integrity anti-cheat audit (fails on flagged rewound/replayed frames)
  6. Provenance & per-case ``meta.json`` presence
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any

from .metrics.protocol import summarize_frame_integrity

_BOUNDED_01_KEYS = (
    "flow_cos",
    "flow_gain_score",
    "axis_purity",
    "revisit_dino_norm",
    "revisit_ssim_norm",
    "permanence_dino_norm",
)
_REQUIRED_META_KEYS = ("case_id", "protocol", "model", "n_frames", "fps", "wall_seconds")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON numeric constant: {token!r}")


def _find_non_finite(obj: Any, path: str = "$", out: list[str] | None = None, limit: int = 20) -> list[str]:
    if out is None:
        out = []
    if len(out) >= limit:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            _find_non_finite(v, f"{path}.{k}", out, limit)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _find_non_finite(v, f"{path}[{i}]", out, limit)
    elif isinstance(obj, float) and not math.isfinite(obj):
        out.append(f"{path}={obj!r}")
    return out


def _add_check(checks: list[dict], name: str, status: str, detail: str, **extra: Any) -> None:
    entry: dict[str, Any] = {"name": name, "status": status, "detail": detail}
    entry.update(extra)
    checks.append(entry)


def verify_submission(
    target: str | pathlib.Path,
    *,
    cases_path: str | pathlib.Path | None = None,
    allow_unverified_integrity: bool = False,
    require_meta: bool = False,
) -> dict[str, Any]:
    """Validate a run directory or ``metrics.json`` file and return a structured report."""
    p = pathlib.Path(target)
    run_dir: pathlib.Path | None
    if p.is_dir():
        run_dir = p
        metrics_path = p / "metrics.json"
    else:
        run_dir = p.parent if p.name == "metrics.json" and any((p.parent / x / "meta.json").is_file() for x in ()) else None
        metrics_path = p
        # Detect if parent directory looks like a run dir containing per-case subdirs
        if p.is_file() and p.parent.is_dir():
            has_case_meta = any(
                (child / "meta.json").is_file()
                for child in p.parent.iterdir()
                if child.is_dir()
            )
            if has_case_meta:
                run_dir = p.parent

    checks: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "metrics_path": str(metrics_path),
        "run_dir": str(run_dir) if run_dir is not None else None,
        "n_cases": 0,
        "protocols": {},
        "integrity_status": "UNVERIFIED",
    }

    # 1. File existence & strict JSON parse
    if not metrics_path.is_file():
        _add_check(checks, "json_load", "fail", f"metrics file not found: {metrics_path}")
        return _finalize(target, checks, summary)

    try:
        raw_text = metrics_path.read_text(encoding="utf-8")
        data = json.loads(raw_text, parse_constant=_reject_json_constant)
    except Exception as exc:  # noqa: BLE001
        _add_check(checks, "json_load", "fail", f"invalid strict RFC 8259 JSON: {exc}")
        return _finalize(target, checks, summary)

    if not isinstance(data, dict):
        _add_check(checks, "json_load", "fail", f"expected top-level JSON object, got {type(data).__name__}")
        return _finalize(target, checks, summary)
    _add_check(checks, "json_load", "pass", f"strict RFC 8259 JSON parsed ({len(raw_text)} bytes)")

    # 2. Schema & required fields
    per_case_raw = data.get("per_case")
    agg = data.get("aggregate")
    schema_errs: list[str] = []
    if not isinstance(per_case_raw, list) or len(per_case_raw) == 0:
        schema_errs.append("missing or empty 'per_case' list")
        per_case: list[dict] = []
    else:
        per_case = [r for r in per_case_raw if isinstance(r, dict)]
        if len(per_case) != len(per_case_raw):
            schema_errs.append("non-object entries inside 'per_case'")

    if not isinstance(agg, dict):
        schema_errs.append("missing or non-object 'aggregate'")
        agg = {}
    elif not isinstance(agg.get("per_protocol"), dict) or not agg.get("per_protocol"):
        schema_errs.append("missing or empty 'aggregate.per_protocol'")

    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    missing_case_fields: list[str] = []
    proto_counts: dict[str, int] = {}
    for idx, row in enumerate(per_case):
        cid = row.get("case_id")
        proto = row.get("protocol")
        nf = row.get("n_frames")
        if not cid or not proto or not isinstance(nf, (int, float)) or int(nf) <= 0:
            missing_case_fields.append(str(cid or f"index_{idx}"))
        if cid:
            cid_s = str(cid)
            if cid_s in seen_ids:
                dup_ids.append(cid_s)
            seen_ids.add(cid_s)
        if proto:
            proto_counts[str(proto)] = proto_counts.get(str(proto), 0) + 1

    if missing_case_fields:
        schema_errs.append(f"cases missing required fields (case_id/protocol/n_frames>0): {missing_case_fields[:5]}")
    if dup_ids:
        schema_errs.append(f"duplicate case_id entries: {sorted(set(dup_ids))[:5]}")

    summary["n_cases"] = len(per_case)
    summary["protocols"] = dict(sorted(proto_counts.items()))
    summary["protocol_version"] = agg.get("protocol_version")
    summary["seeds"] = agg.get("seeds")

    if schema_errs:
        _add_check(checks, "schema", "fail", "; ".join(schema_errs))
    else:
        _add_check(checks, "schema", "pass", f"{len(per_case)} unique cases across {len(proto_counts)} protocol(s)")

    # 3. Non-NaN & bounded numeric metrics
    non_finite = _find_non_finite(data)
    out_of_range: list[str] = []
    for row in per_case:
        cid = str(row.get("case_id") or "?")
        for k in _BOUNDED_01_KEYS:
            v = row.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if fv < -1e-4 or fv > 1.0 + 1e-4:
                    out_of_range.append(f"{cid}.{k}={fv:.4f}")
    if non_finite or out_of_range:
        parts = []
        if non_finite:
            parts.append(f"non-finite values: {non_finite[:5]}")
        if out_of_range:
            parts.append(f"out-of-[0,1] bounds: {out_of_range[:5]}")
        _add_check(checks, "numeric_sanity", "fail", "; ".join(parts))
    else:
        _add_check(checks, "numeric_sanity", "pass", "all numeric metrics finite and within valid bounds")

    # 4. Case coverage against cases.json (optional)
    if cases_path is not None:
        cp = pathlib.Path(cases_path)
        if not cp.is_file():
            _add_check(checks, "case_coverage", "fail", f"cases manifest not found: {cp}")
        else:
            manifest = json.loads(cp.read_text(encoding="utf-8"))
            exp_cases = manifest.get("cases") or []
            exp_ids = [str(c["case_id"]) for c in exp_cases if isinstance(c, dict) and c.get("case_id")]
            exp_set = set(exp_ids)
            missing = sorted(exp_set - seen_ids)
            extra = sorted(seen_ids - exp_set)
            cf_groups_exp: dict[str, set[str]] = {}
            for c in exp_cases:
                g = (c.get("tags") or {}).get("group")
                if g:
                    cf_groups_exp.setdefault(str(g), set()).add(str(c["case_id"]))
            cf_agg = agg.get("counterfactual") if isinstance(agg.get("counterfactual"), dict) else {}
            missing_cf_groups = sorted(g for g in cf_groups_exp if g not in cf_agg)

            cov_errs: list[str] = []
            if missing:
                cov_errs.append(f"missing {len(missing)}/{len(exp_ids)} expected cases (e.g. {missing[:5]})")
            if missing_cf_groups:
                cov_errs.append(f"missing {len(missing_cf_groups)} counterfactual group(s) in aggregate: {missing_cf_groups[:5]}")

            summary["expected_cases"] = len(exp_ids)
            summary["missing_cases"] = missing
            if cov_errs:
                _add_check(checks, "case_coverage", "fail", "; ".join(cov_errs), missing=missing)
            elif extra:
                _add_check(
                    checks,
                    "case_coverage",
                    "warn",
                    f"all {len(exp_ids)} expected cases present (+{len(extra)} extra case(s))",
                    extra=extra,
                )
            else:
                _add_check(checks, "case_coverage", "pass", f"100% coverage ({len(exp_ids)}/{len(exp_ids)} cases)")

    # 5. Load sibling meta.json files (if run_dir exists) for provenance & intentional_freeze
    meta_by_id: dict[str, dict] = {}
    meta_missing: list[str] = []
    meta_invalid: list[str] = []
    if run_dir is not None:
        for cid in sorted(seen_ids):
            mp = run_dir / cid / "meta.json"
            if not mp.is_file():
                meta_missing.append(cid)
                continue
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                if not isinstance(m, dict):
                    meta_invalid.append(f"{cid}: non-object meta.json")
                    continue
                meta_by_id[cid] = m
                absent = [k for k in _REQUIRED_META_KEYS if m.get(k) is None]
                if absent:
                    meta_invalid.append(f"{cid}: missing {absent}")
            except Exception as exc:  # noqa: BLE001
                meta_invalid.append(f"{cid}: {exc}")

    # 6. Frame-integrity anti-cheat audit
    agg_fi = agg.get("frame_integrity")
    if isinstance(agg_fi, dict) and agg_fi.get("status") in ("PASS", "FLAGGED", "UNVERIFIED"):
        fi = dict(agg_fi)
    else:
        fi = summarize_frame_integrity(per_case, meta_by_id=meta_by_id)
    summary["integrity_status"] = fi.get("status", "UNVERIFIED")
    summary["frame_integrity"] = fi

    fi_status = fi.get("status")
    if fi_status == "PASS":
        _add_check(
            checks,
            "frame_integrity",
            "pass",
            f"PASS ({fi.get('n_checked')}/{fi.get('n_cases')} cases checked, 0 flagged, "
            f"max_rewound_ratio={float(fi.get('max_rewound_frame_ratio') or 0.0):.3f})",
        )
    elif fi_status == "FLAGGED":
        _add_check(
            checks,
            "frame_integrity",
            "fail",
            f"FLAGGED ({fi.get('n_flagged')}/{fi.get('n_checked')} cases replayed frames during motion: "
            f"{(fi.get('flagged_cases') or [])[:5]})",
            flagged_cases=fi.get("flagged_cases") or [],
        )
    else:
        status_unv = "warn" if allow_unverified_integrity else "fail"
        _add_check(
            checks,
            "frame_integrity",
            status_unv,
            "UNVERIFIED: no frame_integrity signals present in aggregate or per_case",
        )

    # 7. Provenance & meta presence
    prov_warnings: list[str] = []
    prov_errors: list[str] = []
    if not agg.get("protocol_version"):
        prov_warnings.append("missing aggregate.protocol_version")
    if not agg.get("cost"):
        prov_warnings.append("missing aggregate.cost")
    if run_dir is None:
        if require_meta:
            prov_errors.append("standalone metrics.json has no run directory / per-case meta.json (--require-meta)")
        else:
            prov_warnings.append("standalone metrics.json (per-case meta.json not inspected)")
    else:
        if meta_invalid:
            prov_errors.append(f"invalid meta.json in {len(meta_invalid)} case(s): {meta_invalid[:3]}")
        if meta_missing:
            msg = f"missing meta.json for {len(meta_missing)}/{len(seen_ids)} case(s): {meta_missing[:5]}"
            if require_meta or len(meta_by_id) > 0:
                prov_errors.append(msg)
            else:
                prov_warnings.append(msg)

    if prov_errors:
        _add_check(checks, "provenance_meta", "fail", "; ".join(prov_errors))
    elif prov_warnings:
        _add_check(checks, "provenance_meta", "warn", "; ".join(prov_warnings))
    else:
        _add_check(
            checks,
            "provenance_meta",
            "pass",
            f"protocol={agg.get('protocol_version')}, seeds={agg.get('seeds')}, "
            f"meta.json verified ({len(meta_by_id)}/{len(seen_ids)})",
        )

    return _finalize(target, checks, summary)


def _finalize(target: str | pathlib.Path, checks: list[dict], summary: dict) -> dict[str, Any]:
    n_fail = sum(1 for c in checks if c["status"] == "fail")
    n_warn = sum(1 for c in checks if c["status"] == "warn")
    n_pass = sum(1 for c in checks if c["status"] == "pass")
    return {
        "ok": n_fail == 0,
        "target": str(target),
        "counts": {"pass": n_pass, "warn": n_warn, "fail": n_fail},
        "summary": summary,
        "checks": checks,
    }


def format_verification_report(result: dict[str, Any]) -> str:
    verdict = "VERIFIED" if result["ok"] else "FAILED"
    lines = [f"[verify] {verdict}: {result['target']}"]
    for c in result["checks"]:
        tag = c["status"].upper().ljust(4)
        lines.append(f"  [{tag}] {c['name']}: {c['detail']}")
    cnt = result["counts"]
    lines.append(f"[verify] summary: {cnt['pass']} pass, {cnt['warn']} warn, {cnt['fail']} fail")
    return "\n".join(lines)
