"""Unit and integration tests for WorldLoop P0/P1/P2 engineering cleanup items."""

from __future__ import annotations

import inspect
import io
import json
import math
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch as mock_patch

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldloop import actions as A  # noqa: E402
from worldloop import cases as C  # noqa: E402
from worldloop import cli  # noqa: E402
from worldloop import report as R  # noqa: E402
from worldloop import runner as RUN  # noqa: E402
from worldloop import verify as V  # noqa: E402
from worldloop.adapters.base import ClosedLoopModel, StepRecord  # noqa: E402
from worldloop.adapters.oracle import OracleModel  # noqa: E402
from worldloop.adapters.static import StaticModel  # noqa: E402
from worldloop.adapters.wan_t2v import WanT2VBaseline  # noqa: E402
from worldloop.metrics import features as F  # noqa: E402
from worldloop.metrics import protocol as P  # noqa: E402
from worldloop.pano import PanoCamera, load_pano, render, rotation_flow_forward  # noqa: E402


def _make_pano(width: int = 512, height: int = 256, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 2 * math.pi, width, endpoint=False, dtype=np.float32)
    ys = np.linspace(0, math.pi, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    # Asymmetric landmarks around the azimuth so 0 deg and 180 deg look strongly distinct
    r = 127.5 + 85.0 * np.sin(1.0 * gx + 0.2) * np.sin(gy) + 35.0 * np.cos(4.0 * gx + seed)
    g = 127.5 + 85.0 * np.cos(1.0 * gx - 0.5) * np.sin(2.0 * gy) + 35.0 * np.sin(5.0 * gx)
    b = 127.5 + 85.0 * np.sin(2.0 * gx + 1.1) * np.cos(1.5 * gy)
    pano = np.stack([b, g, r], axis=-1).clip(0, 255).astype(np.uint8)
    for _ in range(50):
        cx = int(rng.integers(16, width - 16))
        cy = int(rng.integers(16, height - 16))
        rad = int(rng.integers(6, 18))
        color = tuple(int(v) for v in rng.integers(15, 245, size=3))
        cv2.circle(pano, (cx, cy), rad, color, -1)
    return pano


def _fast_embed(images: list[np.ndarray], device: str = "cuda", img_size: int = 518) -> np.ndarray:
    if not images:
        return np.zeros((0, 192), dtype=np.float32)
    vecs = []
    for im in images:
        small = cv2.resize(im, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        v = small.reshape(-1) - float(small.mean())
        n = float(np.linalg.norm(v))
        vecs.append(v / (n if n > 1e-6 else 1.0))
    return np.stack(vecs, axis=0)


class TestCleanupP0P1P2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="worldloop_cleanup_test_")
        cls.root = pathlib.Path(cls._tmp.name)
        cls.panos: list[pathlib.Path] = []
        for i in range(6):
            p = cls.root / f"scene_{i:02d}.jpg"
            cv2.imwrite(str(p), _make_pano(seed=50 + i))
            cls.panos.append(p)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    # -------------------------------------------------------------- P0 #4: Over-rotation floor fix
    def test_overrotation_negative_pair_floor_excludes_revisit_contamination(self) -> None:
        """Over-rotating 1.5x (540 deg on loop360) wraps through 360 deg inside commanded [120, 240] deg.

        Without estimated-pose filtering, frames near 360 deg (exact revisit!) pollute the
        negative-pair floor and artificially inflate ``revisit_dino_floor``.
        """
        pano0 = cv2.imread(str(self.panos[0]))
        case, start = C.build_case(
            "scene_00__loop360",
            "loop360",
            str(self.panos[0]),
            C.PROTOCOLS["loop360"],  # 48 frames @ 8 fps, commanded 360 deg
            width=160,
            height=120,
            fps=8.0,
        )
        cdict = case.to_dict()
        start_cam = PanoCamera(yaw=float(cdict["start_yaw"]), pitch=0.0, fov=cdict["fov"], width=160, height=120)

        # 1.5x over-rotation -> 540 deg over 48 frames (11.25 deg/frame).
        # At frame 31 (commanded 240 deg), actual yaw is 360 deg (wrapped 0 deg = anchor revisit!).
        gain = 1.5
        step_rad = math.radians(60.0 * gain / 8.0)
        cams_over = [
            PanoCamera(yaw=float(cdict["start_yaw"]) + (k + 1) * step_rad, pitch=0.0, fov=cdict["fov"], width=160, height=120)
            for k in range(48)
        ]
        frames = []
        for idx, cam in enumerate(cams_over):
            fr = render(pano0, cam)
            fr[0, 0, 2] = idx
            frames.append(fr)

        start_tagged = start.copy()
        start_tagged[0, 0, 2] = 255

        def _overrot_flow(prev: np.ndarray, nxt: np.ndarray, device: str = "cuda") -> np.ndarray:
            tag = int(prev[0, 0, 2])
            c0 = start_cam if tag == 255 else cams_over[tag]
            c1 = cams_over[0] if tag == 255 else cams_over[tag + 1]
            return np.nan_to_num(rotation_flow_forward(c0, c1), nan=0.0).astype(np.float32)

        # Compare fixed estimated-pose filtered floor vs naive commanded-only floor (zero-flow fallback)
        zero_flow = np.zeros((120, 160, 2), dtype=np.float32)
        with mock_patch.object(P, "dino_embed", side_effect=_fast_embed), mock_patch.object(
            P, "lpips_dist", return_value=0.05
        ):
            with mock_patch.object(P, "raft_flow", side_effect=_overrot_flow):
                sc_fixed = P.score_case(cdict, frames, start_image=start_tagged, device="cpu", flow_stride=2)
            with mock_patch.object(P, "raft_flow", return_value=zero_flow):
                sc_naive = P.score_case(cdict, frames, start_image=start_tagged, device="cpu", flow_stride=2)

        self.assertAlmostEqual(sc_fixed["integrated_yaw_deg"], 540.0, delta=3.0)
        self.assertEqual(sc_fixed["revisit_floor_source"], "cmd_and_est_pose")
        self.assertGreater(sc_fixed["revisit_floor_excluded_overrot"], 4)
        # Excluding the revisit-contaminated frames must drop the negative floor markedly
        self.assertGreater(sc_naive["revisit_dino_floor"], 0.10)
        self.assertLess(sc_fixed["revisit_dino_floor"], 0.02)
        self.assertLess(sc_fixed["revisit_dino_floor"], sc_naive["revisit_dino_floor"] - 0.10)
        self.assertLess(sc_fixed["revisit_ssim_floor"], sc_naive["revisit_ssim_floor"] - 0.02)

        # Graceful fallback for slow under-rotation (0.4x on occlusion -> max 48 deg < 90 deg threshold)
        occ_case, occ_start = C.build_case(
            "scene_00__occlusion",
            "occlusion",
            str(self.panos[0]),
            C.PROTOCOLS["occlusion"],
            width=160,
            height=120,
            fps=8.0,
        )
        occ_dict = occ_case.to_dict()
        occ_cams, _ = P._cams(occ_dict)
        slow_cams = [
            PanoCamera(
                yaw=float(occ_dict["start_yaw"]) + 0.4 * (c.yaw - float(occ_dict["start_yaw"])),
                pitch=0.0,
                fov=occ_dict["fov"],
                width=160,
                height=120,
            )
            for c in occ_cams
        ]
        slow_frames = []
        for idx, c in enumerate(slow_cams):
            fr = render(pano0, c)
            fr[0, 0, 2] = idx
            slow_frames.append(fr)
        occ_start_t = occ_start.copy()
        occ_start_t[0, 0, 2] = 255

        def _slow_flow(prev: np.ndarray, nxt: np.ndarray, device: str = "cuda") -> np.ndarray:
            tag = int(prev[0, 0, 2])
            c0 = PanoCamera(yaw=float(occ_dict["start_yaw"]), pitch=0.0, fov=occ_dict["fov"], width=160, height=120) if tag == 255 else slow_cams[tag]
            c1 = slow_cams[0] if tag == 255 else slow_cams[tag + 1]
            return np.nan_to_num(rotation_flow_forward(c0, c1), nan=0.0).astype(np.float32)

        with mock_patch.object(P, "raft_flow", side_effect=_slow_flow), mock_patch.object(
            P, "dino_embed", side_effect=_fast_embed
        ), mock_patch.object(P, "lpips_dist", return_value=0.05):
            sc_slow = P.score_case(occ_dict, slow_frames, start_image=occ_start_t, device="cpu", flow_stride=2)
        self.assertEqual(sc_slow["revisit_floor_source"], "est_max_sep_fallback")
        self.assertIn("revisit_dino_floor", sc_slow)
        self.assertIn("revisit_dino_norm", sc_slow)

    # -------------------------------------------------------------- P0 #3a: 4-pillar World Score
    def test_four_pillar_world_score_reference_profiles_and_monotonicity(self) -> None:
        oracle = R.group_scores(
            {
                "flow_cos": 0.998,
                "axis_purity": 1.0,
                "switch_latency_frames": 1.0,
                "flow_gain_score": 0.985,
                "revisit_dino_norm": 0.999,
                "revisit_ssim_norm": 0.982,
                "permanence_dino_norm": 0.980,
                "null_motion_px": 0.023,
                "drift_slope_per_s": -0.006,
                "chunk_boundary_dino_jump": 0.009,
                "cf_action_sep": 0.263,
                "cf_lr_sep": 0.318,
                "cf_dir_score": 1.0,
                "cf_null_drift": 0.0,
            }
        )
        static = R.group_scores(
            {
                "flow_cos": 0.002,
                "flow_gain_score": 0.0,
                "revisit_dino_norm": 0.998,
                "revisit_ssim_norm": 0.982,
                "permanence_dino_norm": 0.980,
                "null_motion_px": 0.023,
                "drift_slope_per_s": 0.0,
                "chunk_boundary_dino_jump": 0.0,
                "cf_action_sep": 0.0,
                "cf_lr_sep": 0.0,
                "cf_dir_score": 0.0,
                "cf_null_drift": 0.0,
            }
        )
        wan = R.group_scores(
            {
                "flow_cos": 0.121,
                "axis_purity": 0.609,
                "flow_gain_score": 0.005,
                "revisit_dino_norm": 0.017,
                "revisit_ssim_norm": 0.080,
                "permanence_dino_norm": 0.016,
                "null_motion_px": 1.09,
                "drift_slope_per_s": 0.027,
                "chunk_boundary_dino_jump": 0.196,
                "cf_action_sep": 0.0,
                "cf_lr_sep": 0.0,
                "cf_dir_score": 0.0,
                "cf_null_drift": 0.810,
            }
        )
        yume = R.group_scores(
            {
                "flow_cos": 0.970,
                "axis_purity": 0.997,
                "switch_latency_frames": 5.0,
                "flow_gain_score": 0.714,
                "revisit_dino_norm": 0.050,
                "revisit_ssim_norm": 0.093,
                "permanence_dino_norm": 0.014,
                "null_motion_px": 42.13,
                "drift_slope_per_s": 0.077,
                "chunk_boundary_dino_jump": 0.032,
                "cf_action_sep": 0.212,
                "cf_lr_sep": 0.256,
                "cf_dir_score": 0.764,
                "cf_null_drift": 0.540,
            }
        )

        # Reference sanity bounds
        self.assertGreaterEqual(oracle["world_score"], 95.0)
        self.assertLessEqual(oracle["world_score"], 100.0)
        self.assertEqual(static["world_score"], 0.0)
        self.assertEqual(wan["world_score"], 0.0)
        self.assertGreater(yume["world_score"], 15.0)
        self.assertLess(yume["world_score"], 35.0)
        # v0.2 comparison score preserved
        self.assertAlmostEqual(
            oracle["ctrl_mem_score"],
            math.sqrt(oracle["control"] * oracle["memory"]),
            places=5,
        )

        # Stability & Causality must genuinely affect world_score (unlike v0.2)
        base = {
            "flow_cos": 0.8,
            "axis_purity": 0.9,
            "flow_gain_score": 0.8,
            "revisit_dino_norm": 0.6,
            "revisit_ssim_norm": 0.6,
            "permanence_dino_norm": 0.6,
            "null_motion_px": 0.5,
            "drift_slope_per_s": 0.005,
            "chunk_boundary_dino_jump": 0.01,
            "cf_action_sep": 0.25,
            "cf_lr_sep": 0.25,
            "cf_dir_score": 0.9,
            "cf_null_drift": 0.05,
        }
        s_good = R.group_scores(base)
        s_bad_stab = R.group_scores({**base, "null_motion_px": 7.5, "drift_slope_per_s": 0.045, "chunk_boundary_dino_jump": 0.14})
        s_bad_caus = R.group_scores({**base, "cf_dir_score": 0.1, "cf_null_drift": 0.8})
        self.assertLess(s_bad_stab["world_score"], s_good["world_score"] - 20.0)
        self.assertLess(s_bad_caus["world_score"], s_good["world_score"] - 20.0)
        # v0.2 ctrl_mem_score is unchanged across stability/causality perturbations
        self.assertAlmostEqual(s_bad_stab["ctrl_mem_score"], s_good["ctrl_mem_score"], places=5)

        # Legacy dict with ONLY control + memory falls back cleanly to sqrt(C * M)
        leg = R.group_scores({"flow_cos": 0.8, "revisit_dino": 0.5})
        self.assertAlmostEqual(leg["world_score"], math.sqrt(80.0 * 50.0), places=4)

    # -------------------------------------------------------------- P1 #1 + P1 #3: v0.3 metrics & case weighting
    def test_case_weighted_protocol_aggregation_and_surfaced_v03_metrics(self) -> None:
        per_case = []
        # 6 loop360 + 6 occlusion at flow_cos=0.90, plus 1 drift at flow_cos=0.20
        for i in range(6):
            per_case.append(
                {
                    "case_id": f"s{i}__loop360",
                    "protocol": "loop360",
                    "n_frames": 48,
                    "flow_cos": 0.90,
                    "flow_gain_score": 0.80,
                    "axis_purity": 0.98,
                    "revisit_dino_norm": 0.60,
                    "revisit_dino_est_pose": 0.72,
                    "revisit_ssim_est_pose": 0.65,
                    "revisit_ssim_norm": 0.55,
                    "permanence_dino_norm": 0.50,
                    "recon_dino": 0.96,
                    "recon_ssim": 0.85,
                    "rollout_dino_auc": 0.74,
                    "flow_cos_decay_slope": -0.005,
                    "drift_slope_per_s": 0.01,
                    "chunk_boundary_dino_jump": 0.02,
                    "rewound_frames": 0,
                    "rewound_frame_ratio": 0.0,
                    "dup_ratio": 0.0,
                }
            )
            per_case.append(
                {
                    "case_id": f"s{i}__occlusion",
                    "protocol": "occlusion",
                    "n_frames": 48,
                    "flow_cos": 0.90,
                    "flow_gain_score": 0.80,
                    "axis_purity": 0.98,
                    "revisit_dino_norm": 0.60,
                    "revisit_dino_est_pose": 0.72,
                    "revisit_ssim_est_pose": 0.65,
                    "revisit_ssim_norm": 0.55,
                    "permanence_dino_norm": 0.50,
                    "recon_dino": 0.96,
                    "recon_ssim": 0.85,
                    "rollout_dino_auc": 0.74,
                    "flow_cos_decay_slope": -0.005,
                    "drift_slope_per_s": 0.01,
                    "chunk_boundary_dino_jump": 0.02,
                    "rewound_frames": 0,
                    "rewound_frame_ratio": 0.0,
                    "dup_ratio": 0.0,
                }
            )
        # Single drift case (must get 1/13 weight, NOT 1/3!)
        per_case.append(
            {
                "case_id": "s0__drift",
                "protocol": "drift",
                "n_frames": 144,
                "flow_cos": 0.20,
                "flow_gain_score": 0.20,
                "axis_purity": 0.98,
                "revisit_dino_norm": 0.10,
                "revisit_dino_est_pose": 0.25,
                "revisit_ssim_est_pose": 0.20,
                "revisit_ssim_norm": 0.10,
                "recon_dino": 0.96,
                "recon_ssim": 0.85,
                "rollout_dino_auc": 0.40,
                "flow_cos_decay_slope": -0.020,
                "drift_loop1_dino": 0.55,
                "drift_loop2_dino": 0.42,
                "drift_loop3_dino": 0.31,
                "drift_slope_per_s": 0.03,
                "chunk_boundary_dino_jump": 0.04,
                "rewound_frames": 0,
                "rewound_frame_ratio": 0.0,
                "dup_ratio": 0.0,
            }
        )
        agg = P.aggregate_metrics(per_case)
        agg["cost"] = {"latency_s_mean": 100.0, "s_per_video_s": 35.0, "realtime_factor": 1.0 / 35.0, "peak_vram_gb": 12.0}
        metrics = {"per_case": per_case, "aggregate": agg}

        row = R._extract(metrics)
        expected_flow_cos = (12 * 0.90 + 1 * 0.20) / 13.0
        # Equal protocol weighting would have been (0.90 + 0.90 + 0.20) / 3 = 0.6667!
        self.assertAlmostEqual(row["flow_cos"], expected_flow_cos, places=5)
        self.assertGreater(row["flow_cos"], 0.84)

        # Surfaced v0.3 metrics extracted
        self.assertAlmostEqual(row["revisit_dino_est_pose"], (12 * 0.72 + 0.25) / 13.0, places=5)
        self.assertAlmostEqual(row["rollout_dino_auc"], (12 * 0.74 + 0.40) / 13.0, places=5)
        self.assertAlmostEqual(row["recon_dino"], 0.96, places=5)
        self.assertAlmostEqual(row["recon_ssim"], 0.85, places=5)
        self.assertAlmostEqual(row["drift_loop1_dino"], 0.55, places=5)
        self.assertAlmostEqual(row["drift_loop2_dino"], 0.42, places=5)
        self.assertAlmostEqual(row["drift_loop3_dino"], 0.31, places=5)
        self.assertAlmostEqual(row["s_per_video_s"], 35.0, places=5)

        # Also verify legacy metrics.json without per_case weights by per_protocol[p]["n_cases"]
        legacy_no_pc = {"aggregate": agg}
        self.assertAlmostEqual(R._extract(legacy_no_pc)["flow_cos"], expected_flow_cos, places=5)

        # Render markdown + JSON export
        data = R.build_report_data([("demo_model", [("demo_model", metrics)])], bootstrap_n=200, bootstrap_seed=3)
        md = R._render_from_data(data)
        self.assertIn("## Diagnostics & Long-Horizon Decay (v0.3)", md)
        self.assertIn("Revisit DINO (est. pose)", md)
        self.assertIn("Rollout DINO AUC", md)
        self.assertIn("Drift loop 1", md)
        self.assertIn("Recon DINO", md)
        self.assertIn("s/vid-s", md)
        self.assertEqual(data["aggregation_weighting"], "case_weighted")
        pillars = data["models"]["demo_model"]["pillars"]
        for pk in ("control_score", "memory_score", "stability_score", "causality_score", "ctrl_mem_score", "world_score"):
            self.assertIn(pk, pillars)

    # -------------------------------------------------------------- P1 #2: frame_integrity anti-cheat loop
    def test_frame_integrity_persisted_and_strict_gating(self) -> None:
        clean_cases = [
            {
                "case_id": "s0__loop360",
                "protocol": "loop360",
                "n_frames": 48,
                "flow_cos": 0.9,
                "revisit_dino_norm": 0.8,
                "dup_frames": 0,
                "dup_ratio": 0.0,
                "max_identical_run": 1,
                "rewound_frames": 0,
                "rewound_frame_ratio": 0.0,
                "rewound_motion_deg": 0.0,
                "rewound_motion_ratio": 0.0,
            }
        ]
        flagged_cases = [
            {
                "case_id": "s0__loop360",
                "protocol": "loop360",
                "n_frames": 48,
                "flow_cos": 0.9,
                "revisit_dino_norm": 0.8,
                "dup_frames": 15,
                "dup_ratio": 15 / 48,
                "max_identical_run": 8,
                "rewound_frames": 12,
                "rewound_frame_ratio": 0.25,
                "rewound_motion_deg": 90.0,
                "rewound_motion_ratio": 0.25,
            }
        ]
        frozen_cases = [{**flagged_cases[0], "intentional_freeze": True}]
        unverified_cases = [{"case_id": "s0__loop360", "protocol": "loop360", "n_frames": 48, "flow_cos": 0.9, "revisit_dino_norm": 0.8}]

        fi_pass = P.summarize_frame_integrity(clean_cases)
        fi_flag = P.summarize_frame_integrity(flagged_cases)
        fi_froz = P.summarize_frame_integrity(frozen_cases)
        fi_unv = P.summarize_frame_integrity(unverified_cases)

        self.assertEqual(fi_pass["status"], "PASS")
        self.assertTrue(fi_pass["passed"])
        self.assertEqual(fi_flag["status"], "FLAGGED")
        self.assertFalse(fi_flag["passed"])
        self.assertEqual(fi_flag["flagged_cases"], ["s0__loop360"])
        self.assertAlmostEqual(fi_flag["flag_rate"], 1.0, places=5)
        self.assertEqual(fi_froz["status"], "PASS")
        self.assertEqual(fi_froz["n_intentional_freeze"], 1)
        self.assertEqual(fi_unv["status"], "UNVERIFIED")
        self.assertFalse(fi_unv["checked"])

        m_clean = {"per_case": clean_cases, "aggregate": {**P.aggregate_metrics(clean_cases), "frame_integrity": fi_pass}}
        m_flag = {"per_case": flagged_cases, "aggregate": {**P.aggregate_metrics(flagged_cases), "frame_integrity": fi_flag}}
        m_unv = {"per_case": unverified_cases, "aggregate": P.aggregate_metrics(unverified_cases)}

        md_warn = R.render_markdown({"good": m_clean, "bad": m_flag, "old": m_unv}, bootstrap_n=0)
        self.assertIn("> [!WARNING]", md_warn)
        self.assertIn("PASS", md_warn)
        self.assertIn("FLAGGED (1/1)", md_warn)
        self.assertIn("UNVERIFIED", md_warn)

        data_strict = R.build_report_data(
            [("good", [("good", m_clean)]), ("bad", [("bad", m_flag)])],
            bootstrap_n=0,
            strict_integrity=True,
        )
        self.assertIn("good", data_strict["models"])
        self.assertNotIn("bad", data_strict["models"])
        self.assertIn("bad", data_strict["disqualified_models"])
        md_strict = R._render_from_data(data_strict)
        self.assertIn("## Disqualified runs (`--strict-integrity`)", md_strict)

    # -------------------------------------------------------------- P1 #4: Wan meta(), normalized RTF, calibrate CLI
    def test_wan_meta_chunk_boundaries_and_normalized_timing(self) -> None:
        class _FakeWanPipe:
            def __call__(self, **kwargs):
                nf, h, w = kwargs["num_frames"], kwargs["height"], kwargs["width"]
                arr = np.full((1, nf, h, w, 3), 0.5, dtype=np.float32)
                return SimpleNamespace(frames=arr)

        wan = WanT2VBaseline(
            model_id="fake/wan-1.3b",
            steps=2,
            width=128,
            height=80,
            out_width=160,
            out_height=120,
            device="cpu",
            max_frames=81,
            verbose=False,
            _pipe=_FakeWanPipe(),
        )
        start = np.full((120, 160, 3), 100, dtype=np.uint8)
        wan.reset(start, prompt="corridor", seed=7)
        # 18s drift -> 289 frames -> split into 4 clips of 73 frames (total 292 frames)
        wan.step("turn_right", 18.0)
        m = wan.meta()
        self.assertEqual(m["adapter_class"], "WanT2VBaseline")
        self.assertEqual(m["native_fps"], 16.0)
        self.assertEqual(m["n_clips"], 4)
        self.assertEqual(m["frames_generated"], 292)
        self.assertEqual([c["frame_start"] for c in m["chunks"]], [0, 73, 146, 219])
        self.assertFalse(m["action_conditioned"])

        # _chunk_boundary_indices must map those 3 internal sub-clip starts onto 144 frames @ 8fps (~36, 72, 108)
        drift_case, _ = C.build_case(
            "scene_00__drift", "drift", str(self.panos[0]), C.PROTOCOLS["drift"], width=160, height=120, fps=8.0
        )
        cdict = drift_case.to_dict()
        _, tl = P._cams(cdict)
        bounds = P._chunk_boundary_indices(cdict, tl, 144, meta={"adapter": m})
        self.assertEqual(bounds, [36, 72, 108])

        # Normalized timing: heterogeneous 2s, 4s, 18s steps at exact constant 10 s/vid-s rate
        class _DummyTimed(ClosedLoopModel):
            name = "timed"
            native_fps = 8.0

            def reset(self, image, prompt="", seed=0):
                self.records.clear()

            def step(self, action, seconds):
                return []

        dm = _DummyTimed()
        dm.records = [
            StepRecord("turn_right", 2.0, 16, latency_s=20.0),
            StepRecord("noop", 4.0, 32, latency_s=40.0),
            StepRecord("turn_right", 18.0, 144, latency_s=180.0),
        ]
        cs = dm.cost_summary()
        # Raw latency_s_mean is distorted (80 s), whereas s_per_video_s is exact 10.0 s/vid-s!
        self.assertAlmostEqual(cs["latency_s_mean"], 80.0, places=5)
        self.assertAlmostEqual(cs["s_per_video_s"], 10.0, places=5)
        self.assertAlmostEqual(cs["realtime_factor"], 0.1, places=5)
        self.assertAlmostEqual(cs["total_video_s"], 24.0, places=5)
        self.assertAlmostEqual(cs["total_latency_s"], 240.0, places=5)

    def test_calibrate_cli_subcommand_oracle_check(self) -> None:
        out_dir = self.root / "cli_cal"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(
                [
                    "calibrate",
                    "--oracle-check",
                    "--include-null",
                    "--no-plot",
                    "--configs",
                    "omit",
                    "3,3",
                    "--pano",
                    str(self.panos[0]),
                    "--out",
                    str(out_dir),
                ]
            )
        self.assertEqual(rc, 0)
        cal_json = out_dir / "calibration.json"
        self.assertTrue(cal_json.is_file())
        parsed = json.loads(cal_json.read_text(encoding="utf-8"))
        self.assertEqual(len(parsed["results"]), 2)
        self.assertIn("flow_gain_score", parsed["results"][0])
        self.assertGreater(parsed["results"][0]["flow_cos"], 0.95)

    # -------------------------------------------------------------- P2: Pinned RAFT weights & batching
    def test_raft_pinned_weights_and_batched_equivalence(self) -> None:
        from torchvision.models.optical_flow import Raft_Large_Weights

        self.assertEqual(F.RAFT_WEIGHTS_NAME, "C_T_SKHT_V2")
        self.assertIs(F._raft_weights(), Raft_Large_Weights.C_T_SKHT_V2)
        code_lines = [ln for ln in inspect.getsource(F).splitlines() if not ln.lstrip().startswith("#")]
        self.assertNotIn("Raft_Large_Weights.DEFAULT", "\n".join(code_lines))

        pano = cv2.imread(str(self.panos[0]))
        pairs = []
        for k in range(5):
            c0 = PanoCamera(yaw=k * 0.15, pitch=0.0, fov=math.radians(70.0), width=160, height=128)
            c1 = c0.with_pose(yaw=c0.yaw + math.radians(7.5))
            pairs.append((render(pano, c0), render(pano, c1)))

        # Empty input safety
        self.assertEqual(F.raft_flow_batch([], device="cpu"), [])

        # Batch size 2 over 5 pairs exercises full batches [2, 2] + trailing partial batch [1]
        batched = F.raft_flow_batch(pairs, device="cpu", max_side=160, batch_size=2)
        single = [F.raft_flow(a, b, device="cpu", max_side=160) for a, b in pairs]
        self.assertEqual(len(batched), 5)
        for fb, fs in zip(batched, single):
            self.assertEqual(fb.shape, fs.shape)
            np.testing.assert_allclose(fb, fs, atol=1e-3, rtol=1e-3)

        # Heterogeneous resolution pair batch safety
        c_small = PanoCamera(yaw=0.0, pitch=0.0, fov=math.radians(70.0), width=128, height=96)
        mixed_pairs = [pairs[0], (render(pano, c_small), render(pano, c_small.with_pose(yaw=0.1)))]
        mixed_out = F.raft_flow_batch(mixed_pairs, device="cpu", max_side=160, batch_size=8)
        self.assertEqual(mixed_out[0].shape, (128, 160, 2))
        self.assertEqual(mixed_out[1].shape, (96, 128, 2))

    # -------------------------------------------------------------- P2: POSIX paths
    def test_posix_paths_in_generated_and_existing_cases(self) -> None:
        win_style = str(self.panos[0]).replace("/", "\\")
        self.assertEqual(load_pano(win_style).shape[2], 3)
        case, _ = C.build_case("s0__null", "null_action", win_style, C.PROTOCOLS["null_action"], width=128, height=96, fps=4.0)
        self.assertNotIn("\\", case.pano)

        out_dir = self.root / "posix_cases"
        manifest = C.build_case_set(
            [{"path": win_style}],
            out_dir,
            protocols=["null_action"],
            counterfactual_scenes=0,
            drift_scenes=0,
            width=128,
            height=96,
            fps=4.0,
        )
        for p_ent in manifest["panos"]:
            self.assertNotIn("\\", p_ent["path"])
        for c_ent in manifest["cases"]:
            self.assertNotIn("\\", c_ent["pano"])

        # Existing repo cases*.json files must have zero backslashes
        for rel in ("cases/cases.json", "cases_ood/cases.json", "cases_v03/cases.json", "cases_v03_ood/cases.json"):
            fp = ROOT / rel
            if fp.is_file():
                d = json.loads(fp.read_text(encoding="utf-8"))
                for p_ent in d.get("panos") or []:
                    self.assertNotIn("\\", str(p_ent.get("path", "")), f"backslash in {rel}")
                for c_ent in d.get("cases") or []:
                    self.assertNotIn("\\", str(c_ent.get("pano", "")), f"backslash in {rel}")

    # -------------------------------------------------------------- P2: --shard & WorldLoop-Mini
    def test_sharding_and_worldloop_mini(self) -> None:
        # parse_shard validation
        self.assertEqual(RUN.parse_shard("1/4"), (1, 4))
        self.assertEqual(RUN.parse_shard("4/4"), (4, 4))
        for bad in ("0/4", "5/4", "1/0", "bad", "1/2/3"):
            with self.assertRaises(ValueError):
                RUN.parse_shard(bad)

        # slice_shard disjoint exact cover across 11 cases into 4 shards
        dummy_cases = [{"case_id": f"case_{i:02d}"} for i in reversed(range(11))]
        shards = [RUN.slice_shard(dummy_cases, f"{k}/4") for k in range(1, 5)]
        self.assertEqual([len(s) for s in shards], [3, 3, 3, 2])
        flat_ids = [c["case_id"] for s in shards for c in s]
        self.assertEqual(flat_ids, sorted(c["case_id"] for c in dummy_cases))

        # WorldLoop-Mini preset: 6 panos (3 indoor + 3 outdoor) -> 4 balanced scenes (2 in + 2 out) -> 20 cases
        panos_meta = []
        for idx, p in enumerate(self.panos):
            panos_meta.append(
                {
                    "slug": p.stem,
                    "path": str(p),
                    "environment": "indoor" if idx < 3 else "outdoor",
                    "recommended_protocols": ["loop360", "occlusion", "pitch_ud", "counterfactual", "drift"],
                }
            )
        pjson = self.root / "panos_mini.json"
        pjson.write_text(json.dumps({"panoramas": panos_meta}), encoding="utf-8")

        mini_dir = self.root / "cases_mini_test"
        rc = cli.main(
            [
                "gen-cases",
                "--panos",
                str(pjson),
                "--mini",
                "--out",
                str(mini_dir),
                "--width",
                "160",
                "--height",
                "120",
                "--fps",
                "4.0",
            ]
        )
        self.assertEqual(rc, 0)
        m_mini = json.loads((mini_dir / "cases.json").read_text(encoding="utf-8"))
        self.assertEqual(m_mini["n_cases"], 20)
        envs = [p["environment"] for p in m_mini["panos"]]
        self.assertEqual(envs.count("indoor"), 2)
        self.assertEqual(envs.count("outdoor"), 2)
        protos = {c["protocol"] for c in m_mini["cases"]}
        self.assertEqual(protos, {"loop360", "occlusion", "pitch_ud", "null_action", "drift", "counterfactual"})

        # Run sharded 1/2 + 2/2 and score sharded 1/2
        rdir = self.root / "sharded_run"
        self.assertEqual(
            cli.main(["run", "--model", "oracle", "--cases", str(mini_dir / "cases.json"), "--shard", "1/2", "--max-cases", "2", "--out", str(rdir)]),
            0,
        )
        self.assertEqual(
            cli.main(["run", "--model", "oracle", "--cases", str(mini_dir / "cases.json"), "--shard", "2/2", "--max-cases", "2", "--out", str(rdir)]),
            0,
        )
        with mock_patch.object(P, "raft_flow", return_value=np.zeros((120, 160, 2), dtype=np.float32)), mock_patch.object(
            P, "dino_embed", side_effect=_fast_embed
        ), mock_patch.object(P, "lpips_dist", return_value=0.01):
            self.assertEqual(
                cli.main(["score", "--results", str(rdir), "--cases", str(mini_dir / "cases.json"), "--shard", "1/2", "--device", "cpu"]),
                0,
            )
        shard_metrics = rdir / "metrics.shard_1_of_2.json"
        self.assertTrue(shard_metrics.is_file())
        parsed_s = json.loads(shard_metrics.read_text(encoding="utf-8"))
        self.assertEqual(parsed_s["aggregate"]["shard"], {"index": 1, "total": 2})
        self.assertEqual(parsed_s["aggregate"]["frame_integrity"]["status"], "PASS")
        self.assertIn("s_per_video_s", parsed_s["aggregate"]["cost"])

        # select_mini_cases on a larger manifest keeps CF triplet intact
        full_dir = self.root / "full_for_mini"
        m_full = C.build_case_set(
            panos_meta,
            full_dir,
            protocols=["loop360", "occlusion", "pitch_ud", "null_action"],
            counterfactual_scenes=2,
            drift_scenes=2,
            width=128,
            height=96,
            fps=4.0,
        )
        mini_subset = C.select_mini_cases(m_full["cases"], target_scenes=4)
        self.assertEqual(len(mini_subset), 20)
        cf_in_mini = [c for c in mini_subset if c["protocol"] == "counterfactual"]
        self.assertEqual(len(cf_in_mini), 3)

    # -------------------------------------------------------------- P2: worldloop verify
    def test_verify_cli_and_audit_rules(self) -> None:
        cdir = self.root / "ver_cases"
        rdir = self.root / "ver_run"
        C.build_case_set(
            [{"path": str(self.panos[0])}],
            cdir,
            protocols=["occlusion", "null_action"],
            counterfactual_scenes=0,
            drift_scenes=0,
            width=160,
            height=120,
            fps=4.0,
        )
        self.assertEqual(
            cli.main(["run", "--model", "oracle", "--cases", str(cdir / "cases.json"), "--out", str(rdir)]),
            0,
        )
        with mock_patch.object(P, "raft_flow", return_value=np.zeros((120, 160, 2), dtype=np.float32)), mock_patch.object(
            P, "dino_embed", side_effect=_fast_embed
        ), mock_patch.object(P, "lpips_dist", return_value=0.01):
            self.assertEqual(
                cli.main(["score", "--results", str(rdir), "--cases", str(cdir / "cases.json"), "--device", "cpu"]),
                0,
            )

        # 1. Valid run dir + cases -> exit 0 & valid JSON
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_ok = cli.main(["verify", str(rdir), "--cases", str(cdir / "cases.json"), "--require-meta", "--json"])
        self.assertEqual(rc_ok, 0)
        ver_json = json.loads(buf.getvalue())
        self.assertTrue(ver_json["ok"])
        self.assertEqual(ver_json["summary"]["integrity_status"], "PASS")

        # 2. Missing case coverage -> exit 1
        partial_path = self.root / "partial_metrics.json"
        orig = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
        partial = {"per_case": orig["per_case"][:1], "aggregate": orig["aggregate"]}
        partial_path.write_text(json.dumps(partial), encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            rc_cov = cli.main(["verify", str(partial_path), "--cases", str(cdir / "cases.json")])
        self.assertEqual(rc_cov, 1)

        # 3. Flagged frame_integrity -> exit 1
        flagged_path = self.root / "flagged_metrics.json"
        flagged = json.loads(json.dumps(orig))
        flagged["aggregate"]["frame_integrity"]["status"] = "FLAGGED"
        flagged["aggregate"]["frame_integrity"]["n_flagged"] = 1
        flagged["aggregate"]["frame_integrity"]["flagged_cases"] = [orig["per_case"][0]["case_id"]]
        flagged_path.write_text(json.dumps(flagged), encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            rc_flag = cli.main(["verify", str(flagged_path)])
        self.assertEqual(rc_flag, 1)

        # 4. Non-standard NaN JSON -> exit 1
        nan_path = self.root / "nan_metrics.json"
        nan_path.write_text('{"per_case": [{"case_id": "a", "protocol": "loop360", "n_frames": 10, "flow_cos": NaN}], "aggregate": {"per_protocol": {"loop360": {"flow_cos": 0.5}}}}', encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            rc_nan = cli.main(["verify", str(nan_path)])
        self.assertEqual(rc_nan, 1)

        # 5. Unverified integrity fails by default, passes with --allow-unverified-integrity
        unv_path = self.root / "unv_metrics.json"
        unv = {
            "per_case": [{"case_id": "a__loop360", "protocol": "loop360", "n_frames": 10, "flow_cos": 0.9}],
            "aggregate": {"per_protocol": {"loop360": {"flow_cos": 0.9}}},
        }
        unv_path.write_text(json.dumps(unv), encoding="utf-8")
        res_unv_strict = V.verify_submission(unv_path)
        res_unv_allow = V.verify_submission(unv_path, allow_unverified_integrity=True)
        self.assertFalse(res_unv_strict["ok"])
        self.assertTrue(res_unv_allow["ok"])


if __name__ == "__main__":
    unittest.main()
