"""WorldLoop visual diagnostics: HTML diagnostic reports & multi-model comparison GIF/MP4 videos."""

from __future__ import annotations

from .charts import (
    svg_drift_decay_chart,
    svg_gain_calibration_chart,
    svg_memory_floor_chart,
    svg_protocol_bars,
    svg_radar_chart,
)
from .cli import add_viz_subparser, generate_showcase_pack, main, run_viz_command
from .data import (
    ModelRun,
    audit_frame_integrity,
    compute_pillar_scores,
    diagnose_model,
    extract_filmstrip_b64,
    load_model_run,
    load_runs,
    overlapping_cases,
    resolve_run_specs,
    select_smoking_gun_cases,
)
from .html_report import generate_html_report
from .video import generate_comparison_video

__all__ = [
    "ModelRun",
    "add_viz_subparser",
    "audit_frame_integrity",
    "compute_pillar_scores",
    "diagnose_model",
    "extract_filmstrip_b64",
    "generate_comparison_video",
    "generate_html_report",
    "generate_showcase_pack",
    "load_model_run",
    "load_runs",
    "main",
    "overlapping_cases",
    "resolve_run_specs",
    "run_viz_command",
    "select_smoking_gun_cases",
    "svg_drift_decay_chart",
    "svg_gain_calibration_chart",
    "svg_memory_floor_chart",
    "svg_protocol_bars",
    "svg_radar_chart",
]
