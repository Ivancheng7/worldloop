"""One-command Showcase Pack generator and CLI subparser for ``worldloop viz``."""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any, Mapping, Sequence

from .data import load_runs, select_smoking_gun_cases
from .html_report import generate_html_report
from .video import generate_comparison_video


def generate_showcase_pack(
    run_dirs: str | pathlib.Path | Mapping[str, str | pathlib.Path] | Sequence[str | pathlib.Path | tuple[str, str | pathlib.Path]],
    out_dir: str | pathlib.Path,
    *,
    cases_json: str | pathlib.Path | None = None,
    title: str = "WorldLoop Diagnostic Report",
    report_name: str = "report.html",
    formats: Sequence[str] = ("gif", "mp4"),
    max_cases: int = 4,
    protocols: Sequence[str] | None = None,
    embed_thumbnails: bool = True,
    gif_panel_width: int = 340,
    mp4_panel_width: int = 480,
    max_gif_frames: int = 48,
    cols: int | None = None,
) -> dict[str, Any]:
    """Generate a full diagnostic pack: interactive HTML report + top failure comparison GIFs/MP4s.

    Auto-discovers overlapping cases across ``run_dirs``, picks the highest-contrast
    failure case per protocol, renders side-by-side comparison videos, and links them
    inside the standalone HTML diagnostic report.
    """
    out_p = pathlib.Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    runs = load_runs(run_dirs)
    smoking_guns = select_smoking_gun_cases(runs, max_cases=max_cases, protocols=protocols)

    videos: list[dict[str, Any]] = []
    comparison_media: dict[str, dict[str, str]] = {}

    norm_formats = [f.lower().lstrip(".") for f in formats if f]
    for sg in smoking_guns:
        cid = sg["case_id"]
        proto = sg["protocol"]
        comparison_media[cid] = {}
        for fmt in norm_formats:
            if fmt not in ("gif", "mp4"):
                continue
            fname = f"compare_{proto}_{cid}.{fmt}"
            dest = out_p / fname
            try:
                info = generate_comparison_video(
                    run_dirs,
                    cid,
                    dest,
                    cases_json=cases_json,
                    panel_width=gif_panel_width if fmt == "gif" else mp4_panel_width,
                    cols=cols,
                    max_frames=max_gif_frames if fmt == "gif" else None,
                    title="WorldLoop",
                )
                videos.append(info)
                comparison_media[cid][fmt] = fname
            except FileNotFoundError:
                # Rollout media not present on disk for this case; skip video gracefully
                continue

    report_path = generate_html_report(
        run_dirs,
        out_p / report_name,
        cases_json=cases_json,
        title=title,
        embed_thumbnails=embed_thumbnails,
        max_smoking_guns=max(max_cases, len(smoking_guns)),
        comparison_media=comparison_media,
    )

    return {
        "out_dir": str(out_p),
        "report_path": report_path,
        "smoking_guns": smoking_guns,
        "videos": videos,
    }


def _configure_viz_subparsers(viz_parser: argparse.ArgumentParser) -> None:
    sub = viz_parser.add_subparsers(dest="viz_cmd", required=True)

    # ---- report ---------------------------------------------------------
    rp = sub.add_parser("report", help="Generate standalone single-page HTML diagnostic report")
    rp.add_argument("--results", nargs="+", required=True, help="One or more run dirs (supports label=path)")
    rp.add_argument("--out", default="results/viz/report.html", help="Output .html path")
    rp.add_argument("--cases", default=None, help="Optional path to cases.json")
    rp.add_argument("--title", default="WorldLoop Diagnostic Report", help="Report title")
    rp.add_argument("--no-thumbnails", action="store_true", help="Disable base64 JPEG filmstrip thumbnails")
    rp.add_argument("--max-smoking-guns", type=int, default=5, help="Max auto-selected smoking-gun cards")
    rp.set_defaults(func=run_viz_command)

    # ---- compare --------------------------------------------------------
    cp = sub.add_parser("compare", help="Generate side-by-side multi-model comparison GIF or MP4")
    cp.add_argument("--results", nargs="+", required=True, help="One or more run dirs (supports label=path)")
    cp.add_argument("--case", required=True, help="Target case_id to compare")
    cp.add_argument("--out", required=True, help="Output .gif or .mp4 path")
    cp.add_argument("--cases", default=None, help="Optional path to cases.json")
    cp.add_argument("--width", type=int, default=None, help="Per-panel width in pixels")
    cp.add_argument("--height", type=int, default=None, help="Per-panel height in pixels")
    cp.add_argument("--cols", type=int, default=None, help="Grid columns (auto by default)")
    cp.add_argument("--fps", type=float, default=None, help="Output framerate")
    cp.add_argument("--max-frames", type=int, default=None, help="Optional cap on rendered frames")
    cp.add_argument("--title", default="WorldLoop", help="HUD banner brand title")
    cp.set_defaults(func=run_viz_command)

    # ---- showcase -------------------------------------------------------
    sp = sub.add_parser("showcase", help="One-command pack: HTML report + auto-selected comparison GIFs & MP4s")
    sp.add_argument("--results", nargs="+", required=True, help="One or more run dirs (supports label=path)")
    sp.add_argument("--out-dir", default="results/viz", help="Output directory for report and videos")
    sp.add_argument("--cases", default=None, help="Optional path to cases.json")
    sp.add_argument("--title", default="WorldLoop Diagnostic Report", help="Report title")
    sp.add_argument("--report-name", default="report.html", help="Filename for the generated HTML report")
    sp.add_argument("--formats", nargs="+", default=["gif", "mp4"], choices=["gif", "mp4"], help="Comparison video formats")
    sp.add_argument("--max-cases", type=int, default=4, help="Max showcase failure cases to render")
    sp.add_argument("--protocols", nargs="*", default=None, help="Optional subset of protocols to showcase")
    sp.add_argument("--no-thumbnails", action="store_true", help="Disable base64 filmstrip thumbnails in HTML")
    sp.add_argument("--gif-width", type=int, default=340, help="Per-panel width for GIFs")
    sp.add_argument("--mp4-width", type=int, default=480, help="Per-panel width for MP4s")
    sp.add_argument("--max-gif-frames", type=int, default=48, help="Max frames per GIF (keeps GIFs compact)")
    sp.add_argument("--cols", type=int, default=None, help="Grid columns for comparison videos")
    sp.set_defaults(func=run_viz_command)


def add_viz_subparser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Attach the ``viz`` command group to an existing ``worldloop`` CLI subparser."""
    viz_p = subparsers.add_parser(
        "viz",
        help="Generate interactive HTML diagnostic reports and side-by-side comparison GIF/MP4 videos",
    )
    _configure_viz_subparsers(viz_p)
    viz_p.set_defaults(func=run_viz_command)
    return viz_p


def run_viz_command(args: argparse.Namespace) -> int:
    """Execute a parsed ``viz`` CLI command (``report``, ``compare``, or ``showcase``)."""
    subcmd = getattr(args, "viz_cmd", None)
    if subcmd == "report":
        path = generate_html_report(
            args.results,
            args.out,
            cases_json=args.cases,
            title=args.title,
            embed_thumbnails=not bool(args.no_thumbnails),
            max_smoking_guns=int(args.max_smoking_guns),
        )
        print(f"[viz report] -> {path}")
        return 0

    if subcmd == "compare":
        info = generate_comparison_video(
            args.results,
            args.case,
            args.out,
            cases_json=args.cases,
            panel_width=args.width,
            panel_height=args.height,
            cols=args.cols,
            fps=args.fps,
            max_frames=args.max_frames,
            title=args.title,
        )
        kb = info["bytes"] / 1024.0
        print(
            f"[viz compare] -> {info['output_path']} "
            f"({info['width']}x{info['height']}, {info['n_frames']}f @ {info['fps']}fps, {kb:.1f} KB)"
        )
        return 0

    if subcmd == "showcase":
        pack = generate_showcase_pack(
            args.results,
            args.out_dir,
            cases_json=args.cases,
            title=args.title,
            report_name=args.report_name,
            formats=args.formats,
            max_cases=int(args.max_cases),
            protocols=args.protocols,
            embed_thumbnails=not bool(args.no_thumbnails),
            gif_panel_width=int(args.gif_width),
            mp4_panel_width=int(args.mp4_width),
            max_gif_frames=int(args.max_gif_frames),
            cols=args.cols,
        )
        print(f"[viz showcase] report -> {pack['report_path']}")
        for v in pack["videos"]:
            print(
                f"[viz showcase] video  -> {v['output_path']} "
                f"({v['width']}x{v['height']}, {v['n_frames']}f, {v['bytes'] / 1024.0:.1f} KB)"
            )
        return 0

    raise SystemExit(f"Unknown viz subcommand: {subcmd!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m worldloop.viz",
        description="WorldLoop visual diagnostics: standalone HTML reports & multi-model comparison GIF/MP4 generator",
    )
    _configure_viz_subparsers(ap)
    args = ap.parse_args(argv)
    return run_viz_command(args)


if __name__ == "__main__":
    sys.exit(main())
