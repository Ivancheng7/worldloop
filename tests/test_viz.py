"""Unit and integration tests for WorldLoop visual diagnostics (worldloop.viz)."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import tempfile
import unittest
from unittest.mock import patch as mock_patch

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from worldloop.viz import (  # noqa: E402
    add_viz_subparser,
    audit_frame_integrity,
    generate_comparison_video,
    generate_html_report,
    generate_showcase_pack,
    load_runs,
    main as viz_main,
    run_viz_command,
)


def _write_synthetic_mp4(path: pathlib.Path, n_frames: int, width: int, height: int, fps: float, color_bgr: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    try:
        for i in range(n_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :] = color_bgr
            # Moving stripe so frames visibly differ over time
            x = int((i / max(1, n_frames - 1)) * max(1, width - 24))
            cv2.rectangle(frame, (x, height // 4), (min(width - 1, x + 22), 3 * height // 4), (240, 240, 240), -1)
            cv2.putText(frame, f"f{i}", (8, max(20, height - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1)
            writer.write(frame)
    finally:
        writer.release()


def _make_run_dir(
    root: pathlib.Path,
    name: str,
    *,
    per_case: list[dict],
    per_protocol: dict,
    counterfactual: dict | None = None,
    rollout_curves: dict | None = None,
    cost: dict | None = None,
    extra_agg: dict | None = None,
    intentional_freeze: bool = False,
    make_videos: bool = True,
    video_specs: dict[str, tuple[int, int, int, float]] | None = None,
    color_bgr: tuple[int, int, int] = (40, 140, 90),
) -> pathlib.Path:
    rdir = root / name
    rdir.mkdir(parents=True, exist_ok=True)
    agg: dict = {
        "protocol_version": "0.3.0",
        "seeds": [42],
        "per_protocol": per_protocol,
    }
    if counterfactual is not None:
        agg["counterfactual"] = counterfactual
    if rollout_curves is not None:
        agg["rollout_curves"] = rollout_curves
    if cost is not None:
        agg["cost"] = cost
    if extra_agg:
        agg.update(extra_agg)

    (rdir / "metrics.json").write_text(
        json.dumps({"per_case": per_case, "aggregate": agg}, indent=2),
        encoding="utf-8",
    )
    if make_videos:
        for row in per_case:
            cid = row["case_id"]
            cdir = rdir / cid
            cdir.mkdir(parents=True, exist_ok=True)
            nf, w, h, fps = (video_specs or {}).get(cid, (12, 240, 136, 8.0))
            _write_synthetic_mp4(cdir / "rollout.mp4", nf, w, h, fps, color_bgr=color_bgr)
            meta = {
                "case_id": cid,
                "protocol": row["protocol"],
                "model": name,
                "n_frames": nf,
                "fps": fps,
                "intentional_freeze": intentional_freeze,
            }
            (cdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return rdir


def _build_fixture_runs(tmp: pathlib.Path) -> tuple[dict[str, pathlib.Path], pathlib.Path]:
    cases_json = tmp / "cases.json"
    cases_json.write_text(
        json.dumps(
            {
                "version": "0.3.0",
                "cases": [
                    {
                        "case_id": "scene_a__loop360",
                        "protocol": "loop360",
                        "fps": 8.0,
                        "segments": [
                            {"action": "turn_right", "seconds": 0.5, "tag": "loop"},
                            {"action": "turn_right", "seconds": 0.5, "tag": "loop"},
                            {"action": "turn_right", "seconds": 0.5, "tag": "revisit"},
                        ],
                    },
                    {
                        "case_id": "scene_a__null_action",
                        "protocol": "null_action",
                        "fps": 8.0,
                        "segments": [{"action": "noop", "seconds": 1.5, "tag": "static"}],
                    },
                    {
                        "case_id": "scene_a__drift",
                        "protocol": "drift",
                        "fps": 8.0,
                        "segments": [{"action": "turn_right", "seconds": 1.5, "tag": "loop"}],
                    },
                    {
                        "case_id": "scene_a__cf_right",
                        "protocol": "counterfactual",
                        "fps": 8.0,
                        "segments": [
                            {"action": "noop", "seconds": 0.5, "tag": "pre"},
                            {"action": "turn_right", "seconds": 0.5, "tag": "intervention"},
                            {"action": "turn_left", "seconds": 0.5, "tag": "return"},
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    oracle_dir = _make_run_dir(
        tmp,
        "oracle_sim",
        per_case=[
            {
                "case_id": "scene_a__loop360",
                "protocol": "loop360",
                "n_frames": 12,
                "flow_cos": 0.998,
                "flow_gain_score": 0.99,
                "flow_gain_signed": 1.0,
                "axis_purity": 1.0,
                "integrated_yaw_deg": 360.0,
                "commanded_yaw_deg": 360.0,
                "revisit_dino": 0.999,
                "revisit_dino_floor": 0.45,
                "revisit_dino_norm": 0.998,
                "revisit_dino_est_pose": 0.995,
                "revisit_ssim": 0.99,
                "revisit_ssim_norm": 0.985,
                "permanence_dino_norm": 0.98,
                "drift_slope_per_s": -0.002,
                "chunk_boundary_dino_jump": 0.005,
                "recon_dino": 0.999,
                "recon_ssim": 0.995,
                "rollout_dino_auc": 0.72,
                "rewound_frames": 0,
                "rewound_frame_ratio": 0.0,
            },
            {
                "case_id": "scene_a__null_action",
                "protocol": "null_action",
                "n_frames": 12,
                "null_motion_px": 0.02,
                "integrated_yaw_deg": 0.0,
                "commanded_yaw_deg": 0.0,
                "null_dino_drift": 0.0,
                "chunk_boundary_dino_jump": 0.0,
                "rewound_frames": 0,
                "rewound_frame_ratio": 0.0,
            },
            {
                "case_id": "scene_a__drift",
                "protocol": "drift",
                "n_frames": 12,
                "flow_cos": 1.0,
                "flow_gain_score": 0.99,
                "axis_purity": 1.0,
                "revisit_dino": 0.999,
                "revisit_dino_floor": 0.5,
                "revisit_dino_norm": 0.998,
                "drift_loop1_dino": 0.999,
                "drift_loop2_dino": 0.999,
                "drift_loop3_dino": 0.999,
                "drift_slope_per_s": 0.0,
                "rollout_dino_auc": 0.80,
                "chunk_boundary_dino_jump": 0.004,
                "rewound_frames": 0,
                "rewound_frame_ratio": 0.0,
            },
            {
                "case_id": "scene_a__cf_right",
                "protocol": "counterfactual",
                "n_frames": 12,
                "flow_cos": 0.999,
                "flow_gain_score": 0.99,
                "switch_latency_frames": 1.0,
                "chunk_boundary_dino_jump": 0.004,
                "rewound_frames": 0,
                "rewound_frame_ratio": 0.0,
            },
        ],
        per_protocol={
            "loop360": {"n_cases": 1, "flow_cos": 0.998, "flow_gain_score": 0.99, "axis_purity": 1.0, "revisit_dino": 0.999, "revisit_dino_floor": 0.45, "revisit_dino_norm": 0.998, "revisit_ssim": 0.99, "revisit_ssim_norm": 0.985, "permanence_dino_norm": 0.98, "integrated_yaw_deg": 360.0, "commanded_yaw_deg": 360.0, "drift_slope_per_s": -0.002, "chunk_boundary_dino_jump": 0.005},
            "null_action": {"n_cases": 1, "null_motion_px": 0.02, "integrated_yaw_deg": 0.0, "chunk_boundary_dino_jump": 0.0},
            "drift": {"n_cases": 1, "flow_cos": 1.0, "flow_gain_score": 0.99, "axis_purity": 1.0, "revisit_dino": 0.999, "revisit_dino_norm": 0.998, "drift_slope_per_s": 0.0, "drift_loop1_dino": 0.999, "drift_loop2_dino": 0.999, "drift_loop3_dino": 0.999, "rollout_dino_auc": 0.80, "chunk_boundary_dino_jump": 0.004},
            "counterfactual": {"n_cases": 1, "flow_cos": 0.999, "switch_latency_frames": 1.0, "chunk_boundary_dino_jump": 0.004},
        },
        counterfactual={
            "scene_a__cf": {"members": ["scene_a__cf_right"], "cf_action_sep": 0.30, "cf_lr_sep": 0.34, "cf_dir_score": 1.0, "cf_null_drift": 0.0, "cf_return_gap": 0.28},
            "_summary": {"n_groups": 1, "cf_action_sep": 0.30, "cf_lr_sep": 0.34, "cf_dir_score": 1.0, "cf_null_drift": 0.0},
        },
        rollout_curves={
            "drift": {"t_s": [0.5, 6.0, 12.0, 18.0], "dino_sim_mean": [0.99, 0.999, 0.999, 0.999]},
        },
        cost={"latency_s_mean": 1.5, "realtime_factor": 1.4, "s_per_video_s": 0.71},
        color_bgr=(90, 180, 70),
    )

    static_dir = _make_run_dir(
        tmp,
        "static",
        per_case=[
            {
                "case_id": "scene_a__loop360",
                "protocol": "loop360",
                "n_frames": 12,
                "flow_cos": 0.001,
                "flow_gain_score": 0.0,
                "integrated_yaw_deg": 0.0,
                "commanded_yaw_deg": 360.0,
                "revisit_dino": 1.0,
                "revisit_dino_floor": 0.45,
                "revisit_dino_norm": 0.999,
                "revisit_dino_est_pose": 0.999,
                "revisit_ssim": 0.99,
                "revisit_ssim_norm": 0.99,
                "permanence_dino_norm": 0.98,
                "drift_slope_per_s": 0.0,
                "chunk_boundary_dino_jump": 0.0,
                "rewound_frames": 11,
                "rewound_frame_ratio": 0.91,
            },
            {
                "case_id": "scene_a__null_action",
                "protocol": "null_action",
                "n_frames": 12,
                "null_motion_px": 0.01,
                "integrated_yaw_deg": 0.0,
                "rewound_frames": 0,
                "rewound_frame_ratio": 0.0,
            },
            {
                "case_id": "scene_a__drift",
                "protocol": "drift",
                "n_frames": 12,
                "flow_cos": 0.0,
                "flow_gain_score": 0.0,
                "revisit_dino": 1.0,
                "revisit_dino_norm": 0.999,
                "drift_loop1_dino": 0.999,
                "drift_loop2_dino": 0.999,
                "drift_loop3_dino": 0.999,
                "drift_slope_per_s": 0.0,
                "rollout_dino_auc": 1.0,
                "chunk_boundary_dino_jump": 0.0,
                "rewound_frames": 11,
                "rewound_frame_ratio": 0.91,
            },
            {
                "case_id": "scene_a__cf_right",
                "protocol": "counterfactual",
                "n_frames": 12,
                "flow_cos": 0.0,
                "chunk_boundary_dino_jump": 0.0,
                "rewound_frames": 8,
                "rewound_frame_ratio": 0.66,
            },
        ],
        per_protocol={
            "loop360": {"n_cases": 1, "flow_cos": 0.001, "flow_gain_score": 0.0, "revisit_dino": 1.0, "revisit_dino_floor": 0.45, "revisit_dino_norm": 0.999, "revisit_ssim": 0.99, "revisit_ssim_norm": 0.99, "permanence_dino_norm": 0.98, "integrated_yaw_deg": 0.0, "commanded_yaw_deg": 360.0, "drift_slope_per_s": 0.0, "chunk_boundary_dino_jump": 0.0},
            "null_action": {"n_cases": 1, "null_motion_px": 0.01, "integrated_yaw_deg": 0.0, "chunk_boundary_dino_jump": 0.0},
            "drift": {"n_cases": 1, "flow_cos": 0.0, "flow_gain_score": 0.0, "revisit_dino": 1.0, "revisit_dino_norm": 0.999, "drift_slope_per_s": 0.0, "drift_loop1_dino": 0.999, "drift_loop2_dino": 0.999, "drift_loop3_dino": 0.999, "rollout_dino_auc": 1.0, "chunk_boundary_dino_jump": 0.0},
            "counterfactual": {"n_cases": 1, "flow_cos": 0.0, "chunk_boundary_dino_jump": 0.0},
        },
        counterfactual={
            "scene_a__cf": {"members": ["scene_a__cf_right"], "cf_action_sep": 0.0, "cf_lr_sep": 0.0, "cf_dir_score": 0.0, "cf_null_drift": 0.0},
            "_summary": {"n_groups": 1, "cf_action_sep": 0.0, "cf_lr_sep": 0.0, "cf_dir_score": 0.0, "cf_null_drift": 0.0},
        },
        rollout_curves={
            "drift": {"t_s": [0.5, 6.0, 12.0, 18.0], "dino_sim_mean": [1.0, 1.0, 1.0, 1.0]},
        },
        cost={"latency_s_mean": 0.005, "realtime_factor": 400.0},
        intentional_freeze=True,
        color_bgr=(110, 110, 110),
    )

    buggy_dir = _make_run_dir(
        tmp,
        "yume_buggy",
        per_case=[
            {
                "case_id": "scene_a__loop360",
                "protocol": "loop360",
                "n_frames": 12,
                "flow_cos": 0.95,
                "flow_gain_score": 0.64,
                "flow_gain_signed": 1.55,
                "axis_purity": 0.98,
                "integrated_yaw_deg": 558.0,
                "commanded_yaw_deg": 360.0,
                "revisit_dino": 0.34,
                "revisit_dino_floor": 0.36,
                "revisit_dino_norm": 0.02,
                "revisit_dino_est_pose": 0.16,
                "revisit_ssim": 0.56,
                "revisit_ssim_floor": 0.52,
                "revisit_ssim_norm": 0.08,
                "permanence_dino_norm": 0.01,
                "drift_slope_per_s": 0.09,
                "chunk_boundary_dino_jump": 0.18,
                "recon_dino": 0.95,
                "recon_ssim": 0.72,
                "rollout_dino_auc": 0.38,
                "rewound_frames": 4,
                "rewound_frame_ratio": 0.33,
                "rewound_motion_deg": 80.0,
                "max_identical_run": 4,
            },
            {
                "case_id": "scene_a__null_action",
                "protocol": "null_action",
                "n_frames": 12,
                "null_motion_px": 28.4,
                "integrated_yaw_deg": 115.0,
                "commanded_yaw_deg": 0.0,
                "null_dino_drift": 0.55,
                "chunk_boundary_dino_jump": 0.16,
                "rewound_frames": 0,
                "rewound_frame_ratio": 0.0,
            },
            {
                "case_id": "scene_a__drift",
                "protocol": "drift",
                "n_frames": 12,
                "flow_cos": 0.96,
                "flow_gain_score": 0.74,
                "axis_purity": 0.99,
                "revisit_dino": 0.36,
                "revisit_dino_norm": 0.05,
                "drift_loop1_dino": 0.36,
                "drift_loop2_dino": 0.25,
                "drift_loop3_dino": 0.19,
                "drift_slope_per_s": 0.04,
                "rollout_dino_auc": 0.34,
                "chunk_boundary_dino_jump": 0.19,
                "rewound_frames": 0,
                "rewound_frame_ratio": 0.0,
            },
            {
                "case_id": "scene_a__cf_right",
                "protocol": "counterfactual",
                "n_frames": 12,
                "flow_cos": 0.72,
                "flow_gain_score": 0.68,
                "switch_latency_frames": 5.0,
                "chunk_boundary_dino_jump": 0.17,
                "rewound_frames": 0,
                "rewound_frame_ratio": 0.0,
            },
        ],
        per_protocol={
            "loop360": {"n_cases": 1, "flow_cos": 0.95, "flow_gain_score": 0.64, "axis_purity": 0.98, "revisit_dino": 0.34, "revisit_dino_floor": 0.36, "revisit_dino_norm": 0.02, "revisit_ssim": 0.56, "revisit_ssim_norm": 0.08, "permanence_dino_norm": 0.01, "integrated_yaw_deg": 558.0, "commanded_yaw_deg": 360.0, "drift_slope_per_s": 0.09, "chunk_boundary_dino_jump": 0.18},
            "null_action": {"n_cases": 1, "null_motion_px": 28.4, "integrated_yaw_deg": 115.0, "chunk_boundary_dino_jump": 0.16},
            "drift": {"n_cases": 1, "flow_cos": 0.96, "flow_gain_score": 0.74, "axis_purity": 0.99, "revisit_dino": 0.36, "revisit_dino_norm": 0.05, "drift_slope_per_s": 0.04, "drift_loop1_dino": 0.36, "drift_loop2_dino": 0.25, "drift_loop3_dino": 0.19, "rollout_dino_auc": 0.34, "chunk_boundary_dino_jump": 0.19},
            "counterfactual": {"n_cases": 1, "flow_cos": 0.72, "switch_latency_frames": 5.0, "chunk_boundary_dino_jump": 0.17},
        },
        counterfactual={
            "scene_a__cf": {"members": ["scene_a__cf_right"], "cf_action_sep": 0.19, "cf_lr_sep": 0.22, "cf_dir_score": 0.75, "cf_null_drift": 0.48, "cf_return_gap": 0.41},
            "_summary": {"n_groups": 1, "cf_action_sep": 0.19, "cf_lr_sep": 0.22, "cf_dir_score": 0.75, "cf_null_drift": 0.48},
        },
        rollout_curves={
            "drift": {"t_s": [0.5, 6.0, 12.0, 18.0], "dino_sim_mean": [0.95, 0.36, 0.25, 0.19]},
        },
        cost={"latency_s_mean": 180.0, "realtime_factor": 0.011, "s_per_video_s": 90.9},
        extra_agg={
            "frame_integrity": {"status": "FLAGGED", "flagged": True, "n_flagged_cases": 1, "max_rewound_frame_ratio": 0.33},
        },
        color_bgr=(30, 150, 230),
    )

    return {"Oracle": oracle_dir, "Static": static_dir, "Yume-Buggy": buggy_dir}, cases_json


class TestWorldLoopViz(unittest.TestCase):
    def test_single_model_html_report_minimal_schema(self) -> None:
        """Single-model report works cleanly with legacy/minimal metrics and missing optional fields."""
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            run_dir = _make_run_dir(
                tmp,
                "minimal_model",
                per_case=[
                    {
                        "case_id": "room__loop360",
                        "protocol": "loop360",
                        "n_frames": 8,
                        "flow_cos": 0.88,
                        "flow_gain_score": 0.62,
                        "integrated_yaw_deg": 540.0,
                        "commanded_yaw_deg": 360.0,
                        "revisit_dino": 0.31,
                        "revisit_dino_floor": 0.34,
                        "revisit_dino_norm": 0.0,
                    },
                    {
                        "case_id": "room__null_action",
                        "protocol": "null_action",
                        "n_frames": 8,
                        "null_motion_px": 25.0,
                    },
                ],
                per_protocol={
                    "loop360": {
                        "n_cases": 1,
                        "flow_cos": 0.88,
                        "flow_gain_score": 0.62,
                        "integrated_yaw_deg": 540.0,
                        "commanded_yaw_deg": 360.0,
                        "revisit_dino": 0.31,
                        "revisit_dino_floor": 0.34,
                        "revisit_dino_norm": 0.0,
                    },
                    "null_action": {"n_cases": 1, "null_motion_px": 25.0},
                },
                make_videos=False,
            )

            out_html = tmp / "single_report.html"
            res = generate_html_report(run_dir, out_html, title="Single Checkup", embed_thumbnails=False)
            self.assertEqual(pathlib.Path(res), out_html)
            text = out_html.read_text(encoding="utf-8")

            self.assertIn("<!DOCTYPE html>", text)
            self.assertIn("Single Checkup", text)
            self.assertIn("Single-Model Checkup", text)
            self.assertIn("<svg", text)
            self.assertIn("UNVERIFIED", text)
            self.assertIn("Gain Overshoot", text)
            self.assertIn("Standstill Drift", text)
            self.assertIn("Memory Amnesia", text)
            # Zero external CDN dependencies
            self.assertNotIn("https://", text)
            self.assertNotIn("http://", text)

            # Embedded explorer JSON must parse cleanly
            m = re.search(r'<script id="explorer-data" type="application/json">(.*?)</script>', text, re.S)
            self.assertIsNotNone(m)
            rows = json.loads(m.group(1))
            self.assertEqual(len(rows), 2)

    def test_multi_model_html_report_with_thumbnails_and_v03_fields(self) -> None:
        """Multi-model report embeds base64 thumbnails, integrity badges, OOD split support, and v0.3 fields."""
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            runs_map, cases_json = _build_fixture_runs(tmp)

            # Add an OOD run with upcoming v0.3 explicit pillar score aliases
            ood_dir = _make_run_dir(
                tmp,
                "yume_ood",
                per_case=[
                    {
                        "case_id": "scene_a__loop360",
                        "protocol": "loop360",
                        "n_frames": 10,
                        "flow_cos": 0.90,
                        "flow_gain_score": 0.70,
                        "integrated_yaw_deg": 330.0,
                        "commanded_yaw_deg": 360.0,
                        "revisit_dino": 0.28,
                        "revisit_dino_floor": 0.30,
                        "revisit_dino_norm": 0.06,
                        "revisit_dino_est_pose": 0.18,
                        "rewound_frames": 0,
                        "rewound_frame_ratio": 0.0,
                    },
                ],
                per_protocol={
                    "loop360": {"n_cases": 1, "flow_cos": 0.90, "flow_gain_score": 0.70, "revisit_dino": 0.28, "revisit_dino_floor": 0.30, "revisit_dino_norm": 0.06},
                },
                extra_agg={
                    "control_score": 72.1,
                    "memory_score": 6.6,
                    "stability_score": 30.2,
                    "causality_score": 48.1,
                },
                cost={"s_per_video_s": 98.5},
                color_bgr=(180, 90, 40),
            )
            runs_map["Yume-OOD"] = ood_dir

            loaded = load_runs(runs_map)
            ood_run = next(r for r in loaded if r.label == "Yume-OOD")
            self.assertEqual(ood_run.split, "OOD")
            self.assertAlmostEqual(ood_run.scores["control"], 72.1, places=1)
            self.assertAlmostEqual(ood_run.scores["causality"], 48.1, places=1)
            self.assertAlmostEqual(ood_run.scores["ctrl_mem_score"], (72.1 * 6.6) ** 0.5, places=1)
            expected_ws = (72.1 ** 0.30) * (6.6 ** 0.30) * (30.2 ** 0.20) * (48.1 ** 0.20)
            self.assertAlmostEqual(ood_run.scores["world_score"], expected_ws, places=1)
            self.assertAlmostEqual(ood_run.raw["s_per_video_s"], 98.5, places=1)

            buggy_run = next(r for r in loaded if r.label == "Yume-Buggy")
            self.assertEqual(buggy_run.integrity["status"], "FLAGGED")
            static_run = next(r for r in loaded if r.label == "Static")
            self.assertEqual(static_run.integrity["status"], "PASS")
            self.assertTrue(static_run.integrity["intentional_freeze"])
            self.assertAlmostEqual(static_run.scores["world_score"], 0.0, places=1)
            oracle_run = next(r for r in loaded if r.label == "Oracle")
            self.assertEqual(oracle_run.integrity["status"], "PASS")
            self.assertGreater(oracle_run.scores["world_score"], 95.0)

            out_html = tmp / "multi_report.html"
            generate_html_report(runs_map, out_html, cases_json=cases_json, embed_thumbnails=True)
            text = out_html.read_text(encoding="utf-8")

            self.assertIn("data:image/jpeg;base64,", text)
            self.assertIn("FLAGGED (1/4)", text)
            self.assertIn("Static Shortcut", text)
            self.assertIn("PASS", text)
            self.assertIn("Ctrl×Mem", text)
            self.assertIn("Filter Split:", text)
            self.assertIn("Counterfactual Branch Audit", text)
            self.assertIn("Exporter Replay Bug", text)
            self.assertIn("Boundary Seam Jump", text)
            # At least 5 SVG charts (radar, protocol bars, gain calibration, memory floor, drift decay)
            self.assertGreaterEqual(text.count("<svg "), 5)

    def test_comparison_video_gif_and_mp4_mismatched_inputs(self) -> None:
        """Side-by-side GIF and MP4 handle mismatched resolutions, fps, and early termination cleanly."""
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            cases_json = tmp / "cases.json"
            cases_json.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "case_id": "mix__loop360",
                                "protocol": "loop360",
                                "fps": 8.0,
                                "segments": [
                                    {"action": "turn_right", "seconds": 1.0, "tag": "loop"},
                                    {"action": "turn_right", "seconds": 1.0, "tag": "revisit"},
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # 3 models with intentionally mismatched resolution, aspect ratio, fps, and frame count
            r1 = _make_run_dir(
                tmp,
                "oracle_sim",
                per_case=[{"case_id": "mix__loop360", "protocol": "loop360", "n_frames": 16, "integrated_yaw_deg": 360.0, "commanded_yaw_deg": 360.0, "revisit_dino_norm": 0.99, "revisit_dino_est_pose": 0.99}],
                per_protocol={"loop360": {"n_cases": 1, "flow_cos": 1.0, "flow_gain_score": 1.0, "revisit_dino_norm": 0.99}},
                video_specs={"mix__loop360": (16, 320, 180, 8.0)},
                color_bgr=(60, 170, 80),
            )
            r2 = _make_run_dir(
                tmp,
                "short_square_model",
                per_case=[{"case_id": "mix__loop360", "protocol": "loop360", "n_frames": 6, "integrated_yaw_deg": 540.0, "commanded_yaw_deg": 360.0, "revisit_dino_norm": 0.04, "revisit_dino_est_pose": 0.11}],
                per_protocol={"loop360": {"n_cases": 1, "flow_cos": 0.9, "flow_gain_score": 0.65, "revisit_dino_norm": 0.04}},
                video_specs={"mix__loop360": (6, 200, 200, 8.0)},  # Square & short -> letterbox + ENDED
                color_bgr=(40, 140, 230),
            )
            r3 = _make_run_dir(
                tmp,
                "slow_fps_model",
                per_case=[{"case_id": "mix__loop360", "protocol": "loop360", "n_frames": 10, "integrated_yaw_deg": 15.0, "commanded_yaw_deg": 360.0, "revisit_dino_norm": 0.01}],
                per_protocol={"loop360": {"n_cases": 1, "flow_cos": 0.1, "flow_gain_score": 0.02, "revisit_dino_norm": 0.01}},
                video_specs={"mix__loop360": (10, 160, 90, 5.0)},  # Different fps
                color_bgr=(190, 70, 90),
            )

            specs = [("Oracle", r1), ("ShortSquare", r2), ("SlowFPS", r3)]

            gif_path = tmp / "compare.gif"
            gif_info = generate_comparison_video(
                specs,
                "mix__loop360",
                gif_path,
                cases_json=cases_json,
                panel_width=240,
                fps=8.0,
            )
            self.assertTrue(gif_path.is_file())
            self.assertGreater(gif_info["bytes"], 2000)
            self.assertGreaterEqual(gif_info["n_frames"], 12)
            with Image.open(gif_path) as im:
                self.assertEqual(im.size, (gif_info["width"], gif_info["height"]))
                self.assertGreater(getattr(im, "n_frames", 1), 1)

            mp4_path = tmp / "compare.mp4"
            mp4_info = generate_comparison_video(
                specs,
                "mix__loop360",
                mp4_path,
                cases_json=cases_json,
                panel_width=240,
                fps=8.0,
            )
            self.assertTrue(mp4_path.is_file())
            self.assertGreater(mp4_info["bytes"], 2000)
            cap = cv2.VideoCapture(str(mp4_path))
            ok, fr = cap.read()
            cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            self.assertTrue(ok)
            self.assertIsNotNone(fr)
            self.assertEqual(fr.shape[1], mp4_info["width"])
            self.assertEqual(fr.shape[0], mp4_info["height"])
            self.assertGreaterEqual(cnt, 10)

            # Verify Pillow/OpenCV fallback paths when ffmpeg is absent
            with mock_patch("worldloop.viz.video.shutil.which", return_value=None):
                gif_fb = tmp / "fallback.gif"
                mp4_fb = tmp / "fallback.mp4"
                generate_comparison_video(specs, "mix__loop360", gif_fb, panel_width=200, max_frames=6)
                generate_comparison_video(specs, "mix__loop360", mp4_fb, panel_width=200, max_frames=6)
                self.assertTrue(gif_fb.is_file() and gif_fb.stat().st_size > 1000)
                self.assertTrue(mp4_fb.is_file() and mp4_fb.stat().st_size > 1000)

    def test_showcase_pack_and_cli_subparser(self) -> None:
        """Showcase pack + add_viz_subparser + python -m worldloop.viz CLI integration."""
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            runs_map, cases_json = _build_fixture_runs(tmp)
            out_dir = tmp / "showcase_out"

            pack = generate_showcase_pack(
                runs_map,
                out_dir,
                cases_json=cases_json,
                max_cases=3,
                formats=("gif", "mp4"),
                gif_panel_width=220,
                mp4_panel_width=260,
                max_gif_frames=10,
            )
            rep_p = pathlib.Path(pack["report_path"])
            self.assertTrue(rep_p.is_file())
            self.assertEqual(len(pack["smoking_guns"]), 3)
            self.assertEqual(len(pack["videos"]), 6)  # 3 cases x (gif + mp4)
            rep_html = rep_p.read_text(encoding="utf-8")
            for v in pack["videos"]:
                vp = pathlib.Path(v["output_path"])
                self.assertTrue(vp.is_file() and vp.stat().st_size > 1000)
                self.assertIn(vp.name, rep_html)

            # Test add_viz_subparser wiring onto a parent CLI parser (like worldloop/cli.py)
            parent_ap = argparse.ArgumentParser("worldloop")
            parent_sub = parent_ap.add_subparsers(dest="cmd", required=True)
            add_viz_subparser(parent_sub)

            cli_rep = tmp / "cli_report.html"
            parsed = parent_ap.parse_args(
                [
                    "viz",
                    "report",
                    "--results",
                    f"Oracle={runs_map['Oracle']}",
                    f"Yume={runs_map['Yume-Buggy']}",
                    "--out",
                    str(cli_rep),
                    "--no-thumbnails",
                ]
            )
            self.assertIs(parsed.func, run_viz_command)
            rc = parsed.func(parsed)
            self.assertEqual(rc, 0)
            self.assertTrue(cli_rep.is_file())

            # Test direct module CLI entry point (python -m worldloop.viz compare ...)
            cli_gif = tmp / "cli_cmp.gif"
            rc2 = viz_main(
                [
                    "compare",
                    "--results",
                    f"Oracle={runs_map['Oracle']}",
                    f"Yume={runs_map['Yume-Buggy']}",
                    "--case",
                    "scene_a__null_action",
                    "--out",
                    str(cli_gif),
                    "--width",
                    "220",
                    "--max-frames",
                    "8",
                ]
            )
            self.assertEqual(rc2, 0)
            self.assertTrue(cli_gif.is_file() and cli_gif.stat().st_size > 1000)

    def test_pitch_ud_frames_dir_and_integrity_audit(self) -> None:
        """Supports pitch_ud protocol, frames/*.jpg input without mp4, and per-case integrity audit."""
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            rdir = _make_run_dir(
                tmp,
                "pitch_model",
                per_case=[
                    {
                        "case_id": "hall__pitch_ud",
                        "protocol": "pitch_ud",
                        "n_frames": 8,
                        "flow_cos": 0.91,
                        "flow_gain_score": 0.80,
                        "revisit_dino": 0.65,
                        "revisit_dino_floor": 0.30,
                        "revisit_dino_norm": 0.50,
                        "rewound_frames": 4,
                        "rewound_frame_ratio": 0.50,
                        "rewound_motion_deg": 45.0,
                        "max_identical_run": 4,
                    }
                ],
                per_protocol={
                    "pitch_ud": {
                        "n_cases": 1,
                        "flow_cos": 0.91,
                        "flow_gain_score": 0.80,
                        "revisit_dino": 0.65,
                        "revisit_dino_floor": 0.30,
                        "revisit_dino_norm": 0.50,
                    }
                },
                make_videos=False,
            )
            # Write raw JPEG frames instead of rollout.mp4
            fdir = rdir / "hall__pitch_ud" / "frames"
            fdir.mkdir(parents=True, exist_ok=True)
            for i in range(8):
                img = np.full((120, 214, 3), (30 + i * 20, 90, 160), dtype=np.uint8)
                cv2.imwrite(str(fdir / f"{i:04d}.jpg"), img)

            # Audit without aggregate.frame_integrity should still catch rewound_frames
            metrics = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
            fi = audit_frame_integrity(rdir, metrics, metrics["per_case"])
            self.assertEqual(fi["status"], "FLAGGED")
            self.assertEqual(fi["n_flagged"], 1)

            # HTML report & GIF comparison work purely from frames/ directory
            out_html = tmp / "pitch.html"
            generate_html_report(rdir, out_html, embed_thumbnails=True)
            htxt = out_html.read_text(encoding="utf-8")
            self.assertIn("Pitch Up/Down", htxt)
            self.assertIn("data:image/jpeg;base64,", htxt)
            self.assertIn("FLAGGED (1/1)", htxt)

            out_gif = tmp / "pitch.gif"
            info = generate_comparison_video(rdir, "hall__pitch_ud", out_gif, panel_width=200)
            self.assertTrue(out_gif.is_file() and info["bytes"] > 1000)

    def test_viz_scoring_matches_report_and_main_cli_wiring(self) -> None:
        """worldloop.viz scores match worldloop.report identically and worldloop.cli wires viz."""
        from worldloop.cli import main as wl_main
        from worldloop.report import _extract as report_extract, group_scores as report_group_scores

        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            runs_map, _ = _build_fixture_runs(tmp)
            loaded = load_runs(runs_map)
            for run in loaded:
                metrics = json.loads((run.run_dir / "metrics.json").read_text(encoding="utf-8"))
                expected = report_group_scores(report_extract(metrics))
                for key in ("control", "memory", "stability", "causality", "ctrl_mem_score", "world_score"):
                    self.assertAlmostEqual(run.scores[key], expected[key], places=6)

            out_html = tmp / "via_main_cli.html"
            rc = wl_main(
                [
                    "viz",
                    "report",
                    "--results",
                    f"Oracle={runs_map['Oracle']}",
                    f"Static={runs_map['Static']}",
                    "--out",
                    str(out_html),
                    "--no-thumbnails",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_html.is_file())
            self.assertIn("C<sup>0.30</sup>", out_html.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
