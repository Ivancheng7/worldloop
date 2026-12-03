"""Command line interface: generate cases, run a model, score, report."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import cv2
import numpy as np

from . import __version__
from . import cases as C
from .metrics.protocol import (
    aggregate_metrics,
    load_frames,
    score_case,
    score_counterfactual,
    score_paired_divergence,
    summarize_frame_integrity,
)
from .runner import parse_shard, run_case, slice_shard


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


def _select_diverse_indices(panos: list[dict], k: int, preferred_proto: str | None = None) -> list[int]:
    """Deterministically choose ``k`` well-spread panorama indices across the list."""
    n = len(panos)
    if k <= 0 or n == 0:
        return []
    k = min(k, n)
    pref = (
        [i for i, p in enumerate(panos) if isinstance(p, dict) and preferred_proto in (p.get("recommended_protocols") or [])]
        if preferred_proto
        else []
    )
    pool = pref if len(pref) >= k else list(range(n))
    pos = np.linspace(0, len(pool) - 1, k)
    chosen = sorted({pool[int(round(x))] for x in pos})
    for idx in pool:
        if len(chosen) >= k:
            break
        if idx not in chosen:
            chosen.append(idx)
    return sorted(chosen[:k])


def cmd_gen_cases(args) -> int:
    pano_meta = json.loads(pathlib.Path(args.panos).read_text(encoding="utf-8"))
    all_panos = pano_meta["panoramas"]
    preset = getattr(args, "preset", None)
    if getattr(args, "mini", False) and preset is None:
        preset = "mini"
    pano_slugs = getattr(args, "pano_slugs", None)

    out_dir = args.out
    protocols = args.protocols
    cf_scenes = args.cf_scenes
    drift_scenes = getattr(args, "drift_scenes", None)
    n_panos = args.n_panos
    drift_indices: list[int] | None = None
    cf_indices: list[int] | None = None

    if preset == "mini":
        if out_dir is None:
            out_dir = "cases_mini"
        if protocols is None:
            protocols = ["loop360", "occlusion", "pitch_ud", "null_action"]
        if cf_scenes is None:
            cf_scenes = 1
        if drift_scenes is None:
            drift_scenes = 1
        if pano_slugs:
            panos = _resolve_pano_slugs(all_panos, pano_slugs)
        else:
            limit = n_panos if n_panos is not None else 4
            panos = C.select_mini_panos(all_panos, target_scenes=limit)
        drift_indices = _select_diverse_indices(panos, drift_scenes, preferred_proto="drift")
        cf_indices = _select_diverse_indices(panos, cf_scenes, preferred_proto="counterfactual")
    elif preset == "v0.3":
        if out_dir is None:
            out_dir = "cases_v03"
        if protocols is None:
            protocols = ["loop360", "occlusion", "pitch_ud", "null_action"]
        if cf_scenes is None:
            cf_scenes = 8
        if drift_scenes is None:
            drift_scenes = 6
        if pano_slugs:
            panos = _resolve_pano_slugs(all_panos, pano_slugs)
        else:
            core_pool = [p for p in all_panos if p.get("split") != "v03_ood"]
            limit = n_panos if n_panos is not None else 20
            panos = core_pool[:limit]
        drift_indices = _select_diverse_indices(panos, drift_scenes, preferred_proto="drift")
        cf_indices = _select_diverse_indices(panos, cf_scenes, preferred_proto="counterfactual")
    elif preset == "v0.3-ood":
        if out_dir is None:
            out_dir = "cases_v03_ood"
        if protocols is None:
            protocols = ["loop360", "occlusion", "pitch_ud", "null_action"]
        if cf_scenes is None:
            cf_scenes = 2
        if drift_scenes is None:
            drift_scenes = 2
        if pano_slugs:
            panos = _resolve_pano_slugs(all_panos, pano_slugs)
        else:
            ood_pool = [p for p in all_panos if p.get("split") == "v03_ood"]
            if not ood_pool:
                ood_pool = all_panos[20:24] if len(all_panos) > 20 else all_panos[-4:]
            limit = n_panos if n_panos is not None else len(ood_pool)
            panos = ood_pool[:limit]
        drift_indices = _select_diverse_indices(panos, drift_scenes, preferred_proto="drift")
        cf_indices = _select_diverse_indices(panos, cf_scenes, preferred_proto="counterfactual")
    else:
        if out_dir is None:
            out_dir = "cases"
        if protocols is None:
            protocols = ["loop360", "occlusion", "null_action"]
        if cf_scenes is None:
            cf_scenes = 2
        if drift_scenes is None:
            drift_scenes = 1
        if n_panos is None:
            n_panos = 8
        if pano_slugs:
            panos = _resolve_pano_slugs(all_panos, pano_slugs)
        else:
            panos = all_panos[:n_panos]

    manifest = C.build_case_set(
        panos,
        out_dir,
        protocols=protocols,
        counterfactual_scenes=cf_scenes,
        drift_scenes=drift_scenes,
        width=args.width,
        height=args.height,
        fps=args.fps,
        drift_indices=drift_indices,
        cf_indices=cf_indices,
    )
    print(f"[gen-cases] {manifest['n_cases']} cases -> {out_dir}")
    return 0


def _resolve_pano_slugs(all_panos: list[dict], pano_slugs: str) -> list[dict]:
    wanted = [s.strip() for s in pano_slugs.split(",") if s.strip()]
    by_slug = {(p.get("slug") or pathlib.Path(p["path"]).stem): p for p in all_panos}
    missing = [s for s in wanted if s not in by_slug]
    if missing:
        raise SystemExit(f"unknown panorama slug(s): {missing}; available: {sorted(by_slug)}")
    return [by_slug[s] for s in wanted]


def _build_model(name: str, case: dict, args):
    if name == "oracle":
        from .adapters.oracle import OracleModel

        return OracleModel(case["pano"], fov_deg=np.degrees(case["fov"]), width=case["width"],
                           height=case["height"], fps=case["fps"])
    if name == "yume":
        from .adapters.yume import YumeModel

        return YumeModel(weights=args.weights, steps=args.steps, python=args.model_python,
                         resolution=args.resolution)
    if name == "static":
        from .adapters.static import StaticModel

        return StaticModel(fps=case["fps"])
    if name == "wan":
        from .adapters.wan_t2v import WanT2VBaseline

        # weights=None -> the adapter's local default (models/Wan2.1-T2V-1.3B-Diffusers)
        return WanT2VBaseline(model_id=args.weights, steps=args.steps)
    if name in ("matrix_game_3_5", "matrix_game"):
        from .adapters.matrix_game_space import MatrixGameSpace

        return MatrixGameSpace(steps=args.steps)
    raise SystemExit(f"unknown model {name!r}")


def cmd_run(args) -> int:
    manifest = json.loads(pathlib.Path(args.cases).read_text(encoding="utf-8"))
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    case_list = manifest["cases"]
    if getattr(args, "mini", False):
        case_list = C.select_mini_cases(case_list)
    if args.panos:
        wanted = {p.strip() for p in args.panos.split(",") if p.strip()}
        case_list = [c for c in case_list if (c.get("tags") or {}).get("pano_slug") in wanted]
    if args.cases_filter:
        case_list = [c for c in case_list if args.cases_filter in c["case_id"]]
    if getattr(args, "shard", None):
        try:
            case_list = slice_shard(case_list, args.shard)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    if args.max_cases:
        case_list = case_list[: args.max_cases]
    shard_note = f" (shard {args.shard})" if getattr(args, "shard", None) else ""
    print(f"[run] {len(case_list)} cases{shard_note}")

    cases_dir = pathlib.Path(args.cases_dir) if args.cases_dir else pathlib.Path(args.cases).parent
    model = None
    last_pano = None
    try:
        for case in case_list:
            cdir = out / case["case_id"]
            if (cdir / "meta.json").exists() and not args.force:
                continue
            start = cv2.imread(str(cases_dir / "start" / f"{case['case_id']}.png"))
            if start is None:
                raise FileNotFoundError(f"missing start image for {case['case_id']}")
            if model is None:
                model = _build_model(args.model, case, args)
                last_pano = case.get("pano")
            elif args.model == "oracle":
                if case.get("pano") != last_pano:
                    if hasattr(model, "set_pano"):
                        model.set_pano(case["pano"])
                    else:
                        model = _build_model(args.model, case, args)
                    last_pano = case.get("pano")
            elif args.model == "static":
                model.native_fps = float(case["fps"])
            prompt = args.prompt
            if not prompt:
                slug = (case.get("tags") or {}).get("pano_slug", "indoor scene")
                prompt = f"First-person perspective of a {slug.replace('_', ' ')}."
            meta = run_case(model, case, start, out, prompt=prompt, seed=args.seed)
            print(f"[run] {case['case_id']} {meta['n_frames']}f {meta['wall_seconds']:.1f}s")
    finally:
        if model is not None and hasattr(model, "shutdown"):
            model.shutdown()
    return 0


def cmd_score(args) -> int:
    manifest = json.loads(pathlib.Path(args.cases).read_text(encoding="utf-8"))
    case_list = manifest["cases"]
    shard_spec = getattr(args, "shard", None)
    shard_info: tuple[int, int] | None = None
    if shard_spec:
        try:
            shard_info = parse_shard(shard_spec)
            case_list = slice_shard(case_list, shard_spec)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    by_id = {c["case_id"]: c for c in case_list}
    cases_dir = pathlib.Path(args.cases_dir) if args.cases_dir else pathlib.Path(args.cases).parent
    root = pathlib.Path(args.results)
    scores = []
    meta_by_id: dict[str, dict] = {}
    seeds: set[int] = set()
    for cid, case in by_id.items():
        cdir = root / cid
        if not (cdir / "frames").is_dir():
            continue
        frames = load_frames(cdir)
        if not frames:
            continue
        meta_path = cdir / "meta.json"
        meta = None
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_by_id[cid] = meta
            if isinstance(meta.get("seed"), int) and not isinstance(meta.get("seed"), bool):
                seeds.add(int(meta["seed"]))
        start_img = cv2.imread(str(cases_dir / "start" / f"{cid}.png"))
        sc = score_case(case, frames, start_image=start_img, device=args.device, meta=meta)
        if isinstance(meta, dict) and bool(meta.get("intentional_freeze")):
            sc["intentional_freeze"] = True
        scores.append(sc)
        print(f"[score] {cid} ok")

    agg = aggregate_metrics(scores)
    agg["protocol_version"] = __version__
    if seeds:
        agg["seeds"] = sorted(seeds)
    if shard_info is not None:
        agg["shard"] = {"index": shard_info[0], "total": shard_info[1]}

    fi = summarize_frame_integrity(scores, meta_by_id=meta_by_id)
    agg["frame_integrity"] = fi
    if fi["n_flagged"] > 0:
        print(
            f"[score] WARNING: {fi['n_flagged']} case(s) repeat a frame while the commanded camera "
            "is still moving — the rollout exporter dropped motion, so these numbers measure "
            "the exporter rather than the model:"
        )
        for d in fi.get("flagged_details") or []:
            print(
                f"[score]   {d['case_id']}: rewound_motion={d['rewound_motion_deg']:.1f} deg "
                f"({100.0 * float(d.get('rewound_motion_ratio') or 0.0):.1f}% of commanded), "
                f"{d.get('rewound_frames')} replayed frames, longest_identical_run={d.get('max_identical_run')}"
            )
    cf = score_counterfactual(root, by_id, device=args.device)
    if cf:
        agg["counterfactual"] = cf
    pd = score_paired_divergence(root, by_id, device=args.device)
    if pd:
        agg["paired_divergence"] = pd

    cost_rows: list[tuple[dict, dict]] = []
    for cid in by_id:
        meta = meta_by_id.get(cid)
        if meta is None:
            m = root / cid / "meta.json"
            if m.exists():
                meta = json.loads(m.read_text(encoding="utf-8"))
        if isinstance(meta, dict):
            cost_rows.append((meta, meta.get("cost") or {}))
    if cost_rows:
        cost_dicts = [c for _, c in cost_rows if isinstance(c, dict)]
        keys = sorted({k for c in cost_dicts for k in c} - {"n_steps", "total_latency_s", "total_video_s", "s_per_video_s", "realtime_factor"})
        cost_agg: dict[str, float] = {}
        for k in keys:
            vals = [float(c[k]) for c in cost_dicts if isinstance(c.get(k), (int, float)) and not isinstance(c.get(k), bool)]
            if vals:
                cost_agg[k] = float(np.mean(vals))

        # Duration-weighted normalized timing across heterogeneous 2s/4s/18s rollouts
        tot_lat = 0.0
        tot_vid = 0.0
        fallback_spv: list[float] = []
        fallback_rtf: list[float] = []
        for meta, c in cost_rows:
            vid_s = c.get("total_video_s")
            if not isinstance(vid_s, (int, float)) or vid_s <= 0:
                vid_s = meta.get("video_seconds")
            if not isinstance(vid_s, (int, float)) or vid_s <= 0:
                nf = meta.get("n_frames")
                fps = meta.get("fps")
                if isinstance(nf, (int, float)) and isinstance(fps, (int, float)) and fps > 0:
                    vid_s = float(nf) / float(fps)
            lat_s = c.get("total_latency_s")
            if not isinstance(lat_s, (int, float)) or lat_s < 0:
                lat_s = meta.get("wall_seconds")
            if isinstance(vid_s, (int, float)) and vid_s > 0 and isinstance(lat_s, (int, float)) and lat_s >= 0:
                tot_vid += float(vid_s)
                tot_lat += float(lat_s)
            if isinstance(c.get("s_per_video_s"), (int, float)) and c["s_per_video_s"] >= 0:
                fallback_spv.append(float(c["s_per_video_s"]))
            if isinstance(c.get("realtime_factor"), (int, float)) and c["realtime_factor"] > 0:
                fallback_rtf.append(float(c["realtime_factor"]))

        if tot_vid > 0.0:
            cost_agg["total_video_s"] = float(tot_vid)
            cost_agg["total_latency_s"] = float(tot_lat)
            cost_agg["s_per_video_s"] = float(tot_lat / tot_vid)
            cost_agg["realtime_factor"] = float(tot_vid / max(tot_lat, 1e-6))
        else:
            if fallback_spv:
                cost_agg["s_per_video_s"] = float(np.mean(fallback_spv))
            if fallback_rtf:
                cost_agg["realtime_factor"] = float(np.mean(fallback_rtf))
                cost_agg.setdefault("s_per_video_s", float(1.0 / cost_agg["realtime_factor"]))

        if cost_agg:
            agg["cost"] = cost_agg

    explicit_out = getattr(args, "out", None)
    if explicit_out:
        out = pathlib.Path(explicit_out)
    elif shard_info is not None:
        out = root / f"metrics.shard_{shard_info[0]}_of_{shard_info[1]}.json"
    else:
        out = root / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = _sanitize_json({"per_case": scores, "aggregate": agg})
    out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[score] -> {out}")
    return 0


def cmd_report(args) -> int:
    from .report import build_report

    path = build_report(
        args.results,
        args.out,
        bootstrap_n=getattr(args, "bootstrap_n", 2000),
        bootstrap_seed=getattr(args, "bootstrap_seed", 0),
        merge_seeds=bool(getattr(args, "merge_seeds", False)),
        json_out=getattr(args, "json_out", None),
        strict_integrity=bool(getattr(args, "strict_integrity", False)),
    )
    print(f"[report] -> {path}")
    return 0


def cmd_calibrate(args) -> int:
    from .calibrate import run_calibrate

    return run_calibrate(args)


def cmd_verify(args) -> int:
    from .verify import format_verification_report, verify_submission

    result = verify_submission(
        args.target,
        cases_path=getattr(args, "cases", None),
        allow_unverified_integrity=bool(getattr(args, "allow_unverified_integrity", False)),
        require_meta=bool(getattr(args, "require_meta", False)),
    )
    if getattr(args, "json", False):
        print(json.dumps(_sanitize_json(result), indent=2, allow_nan=False))
    else:
        print(format_verification_report(result))
    return 0 if result["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    from .calibrate import add_calibrate_args
    from .viz.cli import add_viz_subparser

    ap = argparse.ArgumentParser("worldloop")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen-cases")
    g.add_argument("--panos", default="data/panos/panos.json")
    g.add_argument("--preset", choices=["v0.3", "v0.3-ood", "mini"], default=None,
                   help="named case-set preset (v0.3: 20 scenes / 110 cases; v0.3-ood: 4 scenes / 24 cases; mini: 4 balanced scenes / 20 cases)")
    g.add_argument("--mini", action="store_true", help="shorthand for --preset mini (WorldLoop-Mini: ~20 balanced cases)")
    g.add_argument("--n-panos", type=int, default=None)
    g.add_argument("--pano-slugs", default=None, help="comma separated panorama slugs to include")
    g.add_argument("--out", default=None)
    g.add_argument("--protocols", nargs="*", default=None)
    g.add_argument("--cf-scenes", type=int, default=None)
    g.add_argument("--drift-scenes", type=int, default=None)
    g.add_argument("--width", type=int, default=1280)
    g.add_argument("--height", type=int, default=720)
    g.add_argument("--fps", type=float, default=8.0)
    g.set_defaults(func=cmd_gen_cases)

    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--cases", default="cases/cases.json")
    r.add_argument("--cases-dir", default=None)
    r.add_argument("--out", required=True)
    r.add_argument("--cases-filter", default=None)
    r.add_argument("--panos", default=None, help="comma separated pano slugs")
    r.add_argument("--mini", action="store_true", help="run WorldLoop-Mini deterministic ~20-case balanced subset")
    r.add_argument("--shard", default=None, help="1-indexed deterministic shard slice 'k/N' (e.g. '1/4'..'4/4')")
    r.add_argument("--max-cases", type=int, default=None)
    r.add_argument("--weights", default=None)
    r.add_argument("--steps", type=int, default=6)
    r.add_argument("--device", default="cuda")
    r.add_argument("--model-python", default=None, help="interpreter that runs the model subprocess")
    r.add_argument("--resolution", default="704x1280", help="native generation resolution (HxW)")
    r.add_argument("--prompt", default="")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--force", action="store_true")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("score")
    s.add_argument("--results", required=True)
    s.add_argument("--cases", default="cases/cases.json")
    s.add_argument("--cases-dir", default=None)
    s.add_argument("--shard", default=None, help="1-indexed deterministic shard slice 'k/N' (e.g. '1/4'..'4/4')")
    s.add_argument("--out", default=None, help="optional output path for metrics JSON (defaults to <results>/metrics.json)")
    s.add_argument("--device", default="cuda")
    s.set_defaults(func=cmd_score)

    p = sub.add_parser("report")
    p.add_argument("--results", nargs="*", required=True)
    p.add_argument("--out", default="docs/RESULTS.md")
    p.add_argument("--bootstrap-n", type=int, default=2000, help="number of stratified bootstrap replicates (0 to disable)")
    p.add_argument("--bootstrap-seed", type=int, default=0, help="RNG seed for stratified bootstrap")
    p.add_argument("--merge-seeds", action="store_true", help="group sibling *_seedN / *_sN directories under one model")
    p.add_argument("--strict-integrity", action="store_true", help="exclude/disqualify runs flagged by frame_integrity from main rankings")
    p.add_argument("--json-out", default=None, help="optional path to export structured JSON report")
    p.set_defaults(func=cmd_report)

    cal = sub.add_parser("calibrate", help="calibrate model camera turn gain against analytic optical flow")
    add_calibrate_args(cal)
    cal.set_defaults(func=cmd_calibrate)

    ver = sub.add_parser("verify", help="validate third-party submission integrity and schema")
    ver.add_argument("target", help="path to run directory or metrics.json file")
    ver.add_argument("--cases", default=None, help="optional cases.json to verify 100%% case coverage")
    ver.add_argument("--json", action="store_true", help="emit machine-readable RFC 8259 JSON report")
    ver.add_argument("--allow-unverified-integrity", action="store_true", help="treat missing frame_integrity signals as warn instead of fail")
    ver.add_argument("--require-meta", action="store_true", help="require per-case meta.json provenance files")
    ver.set_defaults(func=cmd_verify)

    add_viz_subparser(sub)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
