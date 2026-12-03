"""Comprehensive unit and integration tests for WorldLoop v0.3 capabilities."""

from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch as mock_patch

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from worldloop import __version__  # noqa: E402
from worldloop import actions as A  # noqa: E402
from worldloop import cases as C  # noqa: E402
from worldloop import cli  # noqa: E402
from worldloop import report as R  # noqa: E402
from worldloop.adapters.oracle import OracleModel  # noqa: E402
from worldloop.adapters.static import StaticModel  # noqa: E402
from worldloop.metrics import protocol as P  # noqa: E402
from worldloop.pano import PanoCamera, render, rotation_flow_forward  # noqa: E402
from worldloop.runner import run_case  # noqa: E402


def _make_synthetic_pano(width: int = 512, height: int = 256, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ph = float(seed) * 1.3
    xs = np.linspace(0, 2 * math.pi, width, endpoint=False, dtype=np.float32)
    ys = np.linspace(0, math.pi, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    r = 127.5 + 80.0 * np.sin(3.0 * gx + ph) * np.sin(2.0 * gy)
    g = 127.5 + 80.0 * np.cos(5.0 * gx + 0.7 - ph) * np.sin(3.0 * gy)
    b = 127.5 + 80.0 * np.sin(7.0 * gx - 1.1 + 2.0 * ph) * np.cos(2.0 * gy)
    pano = np.stack([b, g, r], axis=-1).clip(0, 255).astype(np.uint8)
    for _ in range(45):
        cx = int(rng.integers(16, width - 16))
        cy = int(rng.integers(16, height - 16))
        rad = int(rng.integers(5, 16))
        color = tuple(int(v) for v in rng.integers(20, 245, size=3))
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


def _smooth_embed(images: list[np.ndarray], device: str = "cuda", img_size: int = 518) -> np.ndarray:
    """Smooth shift-tolerant global descriptor (RGB histogram + vertical bands) approximating DINOv2 continuity."""
    if not images:
        return np.zeros((0, 57), dtype=np.float32)
    vecs = []
    for im in images:
        hists = [cv2.calcHist([im], [c], None, [16], [0, 256]).reshape(-1) for c in range(3)]
        hist = np.concatenate(hists).astype(np.float32)
        hist /= float(hist.sum()) + 1e-6
        h = im.shape[0]
        bands = np.concatenate(
            [im[i * h // 3 : (i + 1) * h // 3].mean(axis=(0, 1)) for i in range(3)]
        ).astype(np.float32) / 255.0
        v = np.concatenate([hist * 4.0, bands - float(bands.mean())])
        n = float(np.linalg.norm(v))
        vecs.append(v / (n if n > 1e-6 else 1.0))
    return np.stack(vecs, axis=0)


def _tag_frames(frames: list[np.ndarray], channel: int = 1) -> list[np.ndarray]:
    out = []
    for idx, fr in enumerate(frames):
        cp = fr.copy()
        cp[0, 0, channel] = idx % 256
        cp[0, 1, channel] = idx // 256
        out.append(cp)
    return out


def _read_tag(fr: np.ndarray, channel: int = 1) -> int:
    return int(fr[0, 0, channel]) + 256 * int(fr[0, 1, channel])


class TestWorldLoopV03(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="worldloop_v03_test_")
        cls.root = pathlib.Path(cls._tmpdir.name)
        cls.panos: list[pathlib.Path] = []
        for idx in range(4):
            p = cls.root / f"pano_{idx:02d}.jpg"
            cv2.imwrite(str(p), _make_synthetic_pano(seed=200 + idx))
            cls.panos.append(p)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_version_is_030(self) -> None:
        self.assertEqual(__version__, "0.3.0")

    # ------------------------------------------------------------------ 1. Flow gain score & Control penalty
    def test_flow_gain_score_and_penalty(self) -> None:
        case, start = C.build_case(
            "pano_00__loop360",
            "loop360",
            str(self.panos[0]),
            C.PROTOCOLS["loop360"],
            width=160,
            height=120,
            fps=8.0,
        )
        cdict = case.to_dict()
        cams, _ = P._cams(cdict)
        pano0 = cv2.imread(str(self.panos[0]))
        frames = _tag_frames([render(pano0, c) for c in cams])

        def _scaled_flow(scale: float):
            def _fn(prev: np.ndarray, nxt: np.ndarray, device: str = "cuda") -> np.ndarray:
                fi = _read_tag(prev)
                if fi + 1 >= len(cams):
                    return np.zeros((prev.shape[0], prev.shape[1], 2), dtype=np.float32)
                gt = np.nan_to_num(rotation_flow_forward(cams[fi], cams[fi + 1]), nan=0.0).astype(np.float32)
                return gt * float(scale)

            return _fn

        rng = np.random.default_rng(12345)

        def _noise_flow(prev: np.ndarray, nxt: np.ndarray, device: str = "cuda") -> np.ndarray:
            return rng.normal(0.0, 25.0, size=(prev.shape[0], prev.shape[1], 2)).astype(np.float32)

        results = {}
        for label, fn in (
            ("1x", _scaled_flow(1.0)),
            ("0.5x", _scaled_flow(0.5)),
            ("2.0x", _scaled_flow(2.0)),
            ("-1x", _scaled_flow(-1.0)),
            ("0x", _scaled_flow(0.0)),
            ("noise", _noise_flow),
        ):
            with mock_patch.object(P, "raft_flow", side_effect=fn), mock_patch.object(
                P, "dino_embed", side_effect=_fast_embed
            ), mock_patch.object(P, "lpips_dist", return_value=0.01):
                results[label] = P.score_case(cdict, frames, start_image=start, device="cpu")

        self.assertAlmostEqual(results["1x"]["flow_gain_score"], 1.0, places=4)
        self.assertAlmostEqual(results["1x"]["flow_gain_error"], 0.0, places=4)
        self.assertAlmostEqual(results["1x"]["flow_gain_signed"], 1.0, places=4)

        # Multiplicative symmetry: 0.5x and 2.0x must both score 0.50
        self.assertAlmostEqual(results["0.5x"]["flow_gain_score"], 0.5, places=4)
        self.assertAlmostEqual(results["2.0x"]["flow_gain_score"], 0.5, places=4)
        self.assertAlmostEqual(results["0.5x"]["flow_gain_score"], results["2.0x"]["flow_gain_score"], places=5)
        self.assertAlmostEqual(results["0.5x"]["flow_gain_error"], 0.5, places=4)
        self.assertAlmostEqual(results["2.0x"]["flow_gain_signed"], 2.0, places=4)

        # Reversed and static score 0.0; isotropic noise scores near 0
        self.assertEqual(results["-1x"]["flow_gain_score"], 0.0)
        self.assertEqual(results["-1x"]["flow_gain_error"], 1.0)
        self.assertAlmostEqual(results["-1x"]["flow_gain_signed"], -1.0, places=4)
        self.assertEqual(results["0x"]["flow_gain_score"], 0.0)
        self.assertLess(results["noise"]["flow_gain_score"], 0.1)

        # Control score integration & legacy fallback
        base_row = {"flow_cos": 1.0, "axis_purity": 1.0, "switch_latency_frames": 0.0}
        ctrl_legacy = R.group_scores(base_row)["control"]
        ctrl_1x = R.group_scores({**base_row, "flow_gain_score": 1.0})["control"]
        ctrl_half = R.group_scores({**base_row, "flow_gain_score": 0.5})["control"]
        self.assertAlmostEqual(ctrl_legacy, 100.0, places=5)
        self.assertAlmostEqual(ctrl_1x, 100.0, places=5)
        self.assertAlmostEqual(ctrl_half, 87.5, places=5)

    # ------------------------------------------------------------------ 2. Chunk boundary seam detection
    def test_chunk_boundary_seam_detection(self) -> None:
        case, start = C.build_case(
            "pano_00__occlusion",
            "occlusion",
            str(self.panos[0]),
            C.PROTOCOLS["occlusion"],  # 3 segments x 16 frames = 48 frames (boundaries at 16, 32)
            width=160,
            height=120,
            fps=8.0,
        )
        cdict = case.to_dict()
        cams, _ = P._cams(cdict)
        pano0 = cv2.imread(str(self.panos[0]))
        pano1 = cv2.imread(str(self.panos[1]))
        smooth = [render(pano0, c) for c in cams]

        zero_flow = np.zeros((120, 160, 2), dtype=np.float32)

        # (a) Smooth Oracle across legitimate action switches (turn_right -> noop -> turn_left)
        with mock_patch.object(P, "raft_flow", return_value=zero_flow), mock_patch.object(
            P, "dino_embed", side_effect=_smooth_embed
        ), mock_patch.object(P, "lpips_dist", return_value=0.01):
            sc_smooth = P.score_case(cdict, smooth, start_image=start, device="cpu")
        self.assertEqual(sc_smooth["n_chunk_boundaries"], 2)
        self.assertLess(sc_smooth["chunk_boundary_dino_jump"], 0.02)

        # (b) Synthetic scene cut right at boundary b = 16 (fallback boundaries [16, 32])
        cut_at_b = list(smooth[:16]) + [np.full_like(smooth[0], 240) for _ in cams[16:]]
        with mock_patch.object(P, "raft_flow", return_value=zero_flow), mock_patch.object(
            P, "dino_embed", side_effect=_smooth_embed
        ), mock_patch.object(P, "lpips_dist", return_value=0.01):
            sc_cut_b = P.score_case(cdict, cut_at_b, start_image=start, device="cpu")
        self.assertGreater(sc_cut_b["chunk_boundary_dino_jump"], 0.15)
        self.assertGreater(sc_cut_b["chunk_boundary_dino_ratio"], 2.0)
        self.assertGreater(sc_cut_b["chunk_boundary_pixel_jump"], 0.05)

        # (c) Synthetic Wan-style post-duplicate dissolve jump at b + 1 (16 duplicates 15, jump on 16 -> 17)
        cut_at_b1 = list(smooth[:16]) + [smooth[15].copy()] + [np.full_like(smooth[0], 240) for _ in cams[17:]]
        with mock_patch.object(P, "raft_flow", return_value=zero_flow), mock_patch.object(
            P, "dino_embed", side_effect=_smooth_embed
        ), mock_patch.object(P, "lpips_dist", return_value=0.01):
            sc_cut_b1 = P.score_case(cdict, cut_at_b1, start_image=start, device="cpu")
        self.assertGreater(sc_cut_b1["chunk_boundary_dino_jump"], 0.15)

        # (d) Yume native 33-frame chunk metadata maps raw starts [33, 66] -> case indices [17, 33]
        yume_meta = {
            "adapter": {
                "episode": {
                    "action_mapping": {
                        "chunks": [
                            {"chunk": 0, "frame_start": 0, "frames": 33},
                            {"chunk": 1, "frame_start": 33, "frames": 33},
                            {"chunk": 2, "frame_start": 66, "frames": 30},
                        ]
                    },
                    "generation": {"frames_generated": 96, "fps": 16},
                }
            }
        }
        _, tl = P._cams(cdict)
        yume_bounds = P._chunk_boundary_indices(cdict, tl, len(smooth), meta=yume_meta)
        self.assertEqual(yume_bounds, [17, 33])
        cut_yume = list(smooth[:17]) + [np.full_like(smooth[0], 240) for _ in cams[17:]]
        with mock_patch.object(P, "raft_flow", return_value=zero_flow), mock_patch.object(
            P, "dino_embed", side_effect=_smooth_embed
        ), mock_patch.object(P, "lpips_dist", return_value=0.01):
            sc_yume = P.score_case(cdict, cut_yume, start_image=start, device="cpu", meta=yume_meta)
        self.assertEqual(sc_yume["n_chunk_boundaries"], 2)
        self.assertGreater(sc_yume["chunk_boundary_dino_jump"], 0.15)

        # (e) Matrix-Game block metadata maps raw block boundary 80 - 1 = 79 onto case frame
        mg_meta = {
            "adapter": {
                "native_fps": 16.0,
                "frames_per_block": 80,
                "plan": {"frames_per_block": 80, "frame_drop": 1, "n_frames_cached": 96},
            }
        }
        mg_bounds = P._chunk_boundary_indices(cdict, tl, len(smooth), meta=mg_meta)
        self.assertEqual(len(mg_bounds), 1)
        self.assertIn(mg_bounds[0], (39, 40))

        # (f) Stability integration
        stab_clean = R.group_scores({"null_motion_px": 0.0, "drift_slope_per_s": 0.0, "chunk_boundary_dino_jump": 0.0})["stability"]
        stab_seam = R.group_scores({"null_motion_px": 0.0, "drift_slope_per_s": 0.0, "chunk_boundary_dino_jump": 0.15})["stability"]
        self.assertAlmostEqual(stab_clean, 100.0, places=5)
        self.assertAlmostEqual(stab_seam, 200.0 / 3.0, places=3)

    # ------------------------------------------------------------------ 3. Rollout decay curve & aggregation
    def test_rollout_decay_curve_and_aggregation(self) -> None:
        pano0 = cv2.imread(str(self.panos[0]))
        loop_case, loop_start = C.build_case(
            "pano_00__loop360", "loop360", str(self.panos[0]), C.PROTOCOLS["loop360"], width=160, height=120, fps=8.0
        )
        drift_case, drift_start = C.build_case(
            "pano_00__drift", "drift", str(self.panos[0]), C.PROTOCOLS["drift"], width=160, height=120, fps=4.0
        )

        # Case 1: Oracle loop360 (constant perfect flow)
        lc_dict = loop_case.to_dict()
        lc_cams, _ = P._cams(lc_dict)
        lc_frames = _tag_frames([render(pano0, c) for c in lc_cams])

        def _perfect_flow(prev, nxt, device="cuda"):
            fi = _read_tag(prev)
            return np.nan_to_num(rotation_flow_forward(lc_cams[fi], lc_cams[fi + 1]), nan=0.0).astype(np.float32)

        # Case 2: Degrading flow control over time (chunk 0: +1x GT, chunk 1: +0.5x rotated/noisy, chunk 2: -1x reversed)
        def _decaying_flow(prev, nxt, device="cuda"):
            fi = _read_tag(prev)
            gt = np.nan_to_num(rotation_flow_forward(lc_cams[fi], lc_cams[fi + 1]), nan=0.0).astype(np.float32)
            if fi < 16:
                return gt
            if fi < 32:
                # Rotate 60 deg -> cos = 0.5
                ang = math.radians(60.0)
                c, s = math.cos(ang), math.sin(ang)
                out = np.empty_like(gt)
                out[..., 0] = c * gt[..., 0] - s * gt[..., 1]
                out[..., 1] = s * gt[..., 0] + c * gt[..., 1]
                return out
            return -gt

        # Case 3: Drift 18s @ 4fps (72 frames)
        dc_dict = drift_case.to_dict()
        dc_cams, _ = P._cams(dc_dict)
        dc_frames = _tag_frames([render(pano0, c) for c in dc_cams])

        def _drift_flow(prev, nxt, device="cuda"):
            fi = _read_tag(prev)
            return np.nan_to_num(rotation_flow_forward(dc_cams[fi], dc_cams[fi + 1]), nan=0.0).astype(np.float32)

        with mock_patch.object(P, "dino_embed", side_effect=_fast_embed), mock_patch.object(
            P, "lpips_dist", return_value=0.01
        ):
            with mock_patch.object(P, "raft_flow", side_effect=_perfect_flow):
                sc_ok = P.score_case(lc_dict, lc_frames, start_image=loop_start, device="cpu")
            with mock_patch.object(P, "raft_flow", side_effect=_decaying_flow):
                sc_dec = P.score_case(
                    {**lc_dict, "case_id": "pano_01__loop360"}, lc_frames, start_image=loop_start, device="cpu"
                )
            with mock_patch.object(P, "raft_flow", side_effect=_drift_flow):
                sc_drift = P.score_case(dc_dict, dc_frames, start_image=drift_start, device="cpu", flow_stride=4)

        # Schema & horizon checks
        rc = sc_ok["rollout_curve"]
        self.assertEqual(len(rc["t_s"]), 48)
        self.assertEqual(len(rc["dino_sim_to_start"]), 48)
        self.assertEqual(len(rc["step_dino_diff"]), 47)
        self.assertEqual(len(rc["chunk_steps"]), 3)
        for key in ("dino_sim_2s", "dino_sim_4s", "dino_sim_6s", "rollout_dino_auc", "flow_cos_decay_slope"):
            self.assertIn(key, sc_ok)
        self.assertNotIn("dino_sim_12s", sc_ok)
        self.assertNotIn("dino_sim_18s", sc_ok)
        self.assertAlmostEqual(sc_ok["flow_cos_decay_slope"], 0.0, places=3)
        self.assertLess(sc_dec["flow_cos_decay_slope"], -0.15)

        for key in ("dino_sim_2s", "dino_sim_4s", "dino_sim_6s", "dino_sim_12s", "dino_sim_18s"):
            self.assertIn(key, sc_drift)

        agg = P.aggregate_metrics([sc_ok, sc_dec, sc_drift])
        self.assertIn("rollout_curves", agg)
        self.assertIn("loop360", agg["rollout_curves"])
        self.assertIn("drift", agg["rollout_curves"])
        lc_agg = agg["rollout_curves"]["loop360"]
        self.assertEqual(len(lc_agg["t_s"]), 48)
        self.assertEqual(lc_agg["n_cases_at_t"][0], 2)
        self.assertEqual(len(lc_agg["chunk_steps"]), 3)
        self.assertEqual(lc_agg["chunk_steps"][0]["n_cases"], 2)

        # Strict RFC 8259 JSON (no NaN / Infinity)
        json.dumps({"per_case": [sc_ok, sc_dec, sc_drift], "aggregate": agg}, allow_nan=False)

    # ------------------------------------------------------------------ 4. Counterfactual L/R sep & direction check
    def test_counterfactual_lr_sep_and_direction_verification(self) -> None:
        pano0 = cv2.imread(str(self.panos[0]))
        cases_by_id: dict[str, dict] = {}
        cams_by_id: dict[str, list[PanoCamera]] = {}
        for branch_name, segs in C.COUNTERFACTUAL.items():
            cid = f"pano_00__{branch_name}"
            case, _ = C.build_case(
                cid,
                "counterfactual",
                str(self.panos[0]),
                segs,
                width=160,
                height=120,
                fps=8.0,
                tags={"pano_slug": "pano_00", "group": "pano_00__cf"},
            )
            cases_by_id[cid] = case.to_dict()
            cams_by_id[cid], _ = P._cams(cases_by_id[cid])

        cid_l, cid_r, cid_n = "pano_00__cf_left", "pano_00__cf_right", "pano_00__cf_null"

        def _render_branch(cams_src: list[PanoCamera]) -> list[np.ndarray]:
            return [render(pano0, c) for c in cams_src]

        oracle_frames = {cid: _render_branch(cams_by_id[cid]) for cid in (cid_l, cid_r, cid_n)}
        static_frames = {cid: [oracle_frames[cid_n][0].copy() for _ in range(48)] for cid in (cid_l, cid_r, cid_n)}
        # Same-turn cheater: BOTH cf_left and cf_right turn RIGHT, cf_null holds still
        same_turn_frames = {
            cid_l: [f.copy() for f in oracle_frames[cid_r]],
            cid_r: [f.copy() for f in oracle_frames[cid_r]],
            cid_n: [f.copy() for f in oracle_frames[cid_n]],
        }
        # Swapped-direction cheater: cf_left turns RIGHT, cf_right turns LEFT, cf_null holds still
        swapped_frames = {
            cid_l: [f.copy() for f in oracle_frames[cid_r]],
            cid_r: [f.copy() for f in oracle_frames[cid_l]],
            cid_n: [f.copy() for f in oracle_frames[cid_n]],
        }
        # Wan-like drift: all 3 branches jump to different panoramas immediately after frame 0
        other_panos = [cv2.imread(str(self.panos[i])) for i in (1, 2, 3)]
        wan_frames = {}
        for idx_b, cid in enumerate((cid_l, cid_r, cid_n)):
            frs = [oracle_frames[cid_n][0].copy()]
            for k in range(1, 48):
                frs.append(render(other_panos[idx_b], cams_by_id[cid_n][k]))
            wan_frames[cid] = frs

        def _eval_scenario(tag: str, branch_frames: dict[str, list[np.ndarray]], flow_cam_map: dict[str, list[PanoCamera] | None]):
            sdir = self.root / f"cf_scen_{tag}"
            branch_code = {cid_l: 1, cid_r: 2, cid_n: 3}
            code_to_cid = {v: k for k, v in branch_code.items()}
            for cid, frs in branch_frames.items():
                fdir = sdir / cid / "frames"
                fdir.mkdir(parents=True, exist_ok=True)
                for k, fr in enumerate(frs):
                    cp = fr.copy()
                    cp[0, 0, 0] = k
                    cp[0, 0, 1] = branch_code[cid]
                    cv2.imwrite(str(fdir / f"{k:04d}.png"), cp)

            def _scenario_flow(prev: np.ndarray, nxt: np.ndarray, device: str = "cuda") -> np.ndarray:
                fi = int(prev[0, 0, 0])
                bc = int(prev[0, 0, 1])
                cid = code_to_cid[bc]
                src_cams = flow_cam_map[cid]
                if src_cams is None:
                    return np.zeros((prev.shape[0], prev.shape[1], 2), dtype=np.float32)
                return np.nan_to_num(rotation_flow_forward(src_cams[fi], src_cams[fi + 1]), nan=0.0).astype(np.float32)

            with mock_patch.object(P, "raft_flow", side_effect=_scenario_flow), mock_patch.object(
                P, "dino_embed", side_effect=_fast_embed
            ):
                cf = P.score_counterfactual(sdir, cases_by_id, device="cpu")
            summary = cf["_summary"]
            gs = R.group_scores(summary)
            return cf["pano_00__cf"], summary, gs["causality"]

        g_ora, _, caus_ora = _eval_scenario("oracle", oracle_frames, {cid_l: cams_by_id[cid_l], cid_r: cams_by_id[cid_r], cid_n: cams_by_id[cid_n]})
        g_sta, _, caus_sta = _eval_scenario("static", static_frames, {cid_l: None, cid_r: None, cid_n: None})
        g_wan, _, caus_wan = _eval_scenario("wan", wan_frames, {cid_l: None, cid_r: None, cid_n: None})
        g_same, _, caus_same = _eval_scenario("same", same_turn_frames, {cid_l: cams_by_id[cid_r], cid_r: cams_by_id[cid_r], cid_n: cams_by_id[cid_n]})
        g_swap, _, caus_swap = _eval_scenario("swap", swapped_frames, {cid_l: cams_by_id[cid_r], cid_r: cams_by_id[cid_l], cid_n: cams_by_id[cid_n]})

        # Oracle: full credit
        self.assertGreater(g_ora["cf_lr_sep"], 0.25)
        self.assertGreater(g_ora["cf_dir_score"], 0.99)
        self.assertEqual(g_ora["cf_dir_correct"], 1.0)
        self.assertEqual(g_ora["cf_dir_causal_order"], 1.0)
        self.assertGreater(caus_ora, 95.0)

        # Static & Wan: 0
        self.assertAlmostEqual(g_sta["cf_lr_sep"], 0.0, places=5)
        self.assertEqual(caus_sta, 0.0)
        self.assertEqual(caus_wan, 0.0)

        # Same-turn cheater: separates from null, but L/R sep == 0 and dir_score == 0 -> Causality == 0
        self.assertGreater(g_same["cf_action_sep"], 0.20)
        self.assertAlmostEqual(g_same["cf_lr_sep"], 0.0, places=5)
        self.assertEqual(g_same["cf_dir_score"], 0.0)
        self.assertEqual(g_same["cf_dir_correct"], 0.0)
        self.assertEqual(caus_same, 0.0)

        # Swapped-direction cheater: both action_sep & lr_sep are high, but dir_score == 0 -> Causality == 0
        self.assertGreater(g_swap["cf_action_sep"], 0.20)
        self.assertGreater(g_swap["cf_lr_sep"], 0.25)
        self.assertEqual(g_swap["cf_dir_score"], 0.0)
        self.assertEqual(g_swap["cf_dir_correct"], 0.0)
        self.assertEqual(caus_swap, 0.0)

    # ------------------------------------------------------------------ 5. Pitch protocol end-to-end
    def test_pitch_ud_protocol_oracle_and_static(self) -> None:
        case, start = C.build_case(
            "pano_00__pitch_ud",
            "pitch_ud",
            str(self.panos[0]),
            C.PROTOCOLS["pitch_ud"],
            width=320,
            height=180,
            fps=8.0,
        )
        cdict = case.to_dict()
        cams, _ = P._cams(cdict)
        self.assertEqual(len(cams), 32)
        self.assertGreaterEqual(len(cdict["probes"]), 2)

        # Oracle rollout via runner
        ora_dir = self.root / "pitch_oracle"
        oracle = OracleModel(cdict["pano"], fov_deg=70.0, width=320, height=180, fps=8.0)
        run_case(oracle, cdict, start, ora_dir)
        ora_frames = _tag_frames(P.load_frames(ora_dir / cdict["case_id"]))

        start_cam = PanoCamera(yaw=cdict["start_yaw"], pitch=cdict["start_pitch"], fov=cdict["fov"], width=320, height=180)
        start_tagged = start.copy()
        start_tagged[0, 0, 1] = 255
        start_tagged[0, 1, 1] = 0

        def _pitch_gt_flow(prev: np.ndarray, nxt: np.ndarray, device: str = "cuda") -> np.ndarray:
            fi = _read_tag(prev)
            if fi == 255:
                return np.nan_to_num(rotation_flow_forward(start_cam, cams[0]), nan=0.0).astype(np.float32)
            return np.nan_to_num(rotation_flow_forward(cams[fi], cams[fi + 1]), nan=0.0).astype(np.float32)

        with mock_patch.object(P, "raft_flow", side_effect=_pitch_gt_flow), mock_patch.object(
            P, "dino_embed", side_effect=_fast_embed
        ), mock_patch.object(P, "lpips_dist", return_value=0.005):
            sc_ora = P.score_case(cdict, ora_frames, start_image=start_tagged, device="cpu")

        self.assertGreater(sc_ora["axis_purity"], 0.99)
        self.assertGreater(sc_ora["flow_cos"], 0.99)
        self.assertGreater(sc_ora["flow_gain_score"], 0.99)
        self.assertEqual(sc_ora["switch_latency_frames"], 1.0)
        self.assertEqual(sc_ora["revisit_frame"], 31)
        self.assertGreater(sc_ora["revisit_dino_norm"], 0.95)
        self.assertAlmostEqual(sc_ora["commanded_pitch_deg"], 0.0, places=4)
        self.assertLess(abs(sc_ora["integrated_pitch_deg"]), 2.5)
        self.assertIn("rewound_motion_ratio", sc_ora)
        self.assertEqual(sc_ora["rewound_motion_ratio"], 0.0)

        # Static rollout via runner
        sta_dir = self.root / "pitch_static"
        run_case(StaticModel(fps=8.0), cdict, start, sta_dir)
        sta_frames = P.load_frames(sta_dir / cdict["case_id"])
        zero_flow = np.zeros((180, 320, 2), dtype=np.float32)
        with mock_patch.object(P, "raft_flow", return_value=zero_flow), mock_patch.object(
            P, "dino_embed", side_effect=_fast_embed
        ), mock_patch.object(P, "lpips_dist", return_value=0.0):
            sc_sta = P.score_case(cdict, sta_frames, start_image=start, device="cpu")

        self.assertEqual(sc_sta["flow_gain_score"], 0.0)
        self.assertEqual(sc_sta["flow_cos"], 0.0)
        self.assertNotIn("axis_purity", sc_sta)
        self.assertGreater(sc_sta["revisit_dino_norm"], 0.95)

        # Static with realistic ~0.03 px RAFT zero-point bias must NOT normalize into high flow_cos
        raft_bias = np.zeros((180, 320, 2), dtype=np.float32)
        raft_bias[..., 0] = -0.01
        raft_bias[..., 1] = 0.03
        with mock_patch.object(P, "raft_flow", return_value=raft_bias), mock_patch.object(
            P, "dino_embed", side_effect=_fast_embed
        ), mock_patch.object(P, "lpips_dist", return_value=0.0):
            sc_bias = P.score_case(cdict, sta_frames, start_image=start, device="cpu")
        self.assertLess(sc_bias["flow_cos"], 0.03)
        self.assertLess(sc_bias["flow_gain_score"], 0.01)
        agg_bias = P.aggregate_metrics([sc_bias])
        gs_bias = R.group_scores(R._extract({"per_case": [sc_bias], "aggregate": agg_bias}))
        self.assertLess(gs_bias["control"], 2.0)

        # Verify report._extract() pulls pitch_ud into control & memory
        agg_pitch = P.aggregate_metrics([sc_ora])
        row_pitch = R._extract({"per_case": [sc_ora], "aggregate": agg_pitch})
        self.assertIsNotNone(row_pitch["flow_cos"])
        self.assertIsNotNone(row_pitch["flow_gain_score"])
        self.assertIsNotNone(row_pitch["axis_purity"])
        self.assertIsNotNone(row_pitch["revisit_dino_norm"])
        self.assertIsNotNone(row_pitch["permanence_dino_norm"])

    # ------------------------------------------------------------------ 6. Stratified bootstrap CI & small-n
    def test_stratified_bootstrap_ci_and_small_n(self) -> None:
        per_case = []
        for i in range(6):
            per_case.append(
                {
                    "case_id": f"s{i}__loop360",
                    "protocol": "loop360",
                    "flow_cos": 0.70 + 0.04 * i,
                    "flow_gain_score": 0.60 + 0.05 * i,
                    "axis_purity": 0.90 + 0.01 * i,
                    "revisit_dino": 0.50 + 0.05 * i,
                    "revisit_dino_norm": 0.30 + 0.08 * i,
                    "revisit_ssim_norm": 0.25 + 0.06 * i,
                    "permanence_dino_norm": 0.20 + 0.07 * i,
                    "drift_slope_per_s": 0.01 + 0.002 * i,
                    "chunk_boundary_dino_jump": 0.02 + 0.01 * i,
                }
            )
            per_case.append(
                {
                    "case_id": f"s{i}__null_action",
                    "protocol": "null_action",
                    "null_motion_px": 0.5 + 0.3 * i,
                    "chunk_boundary_dino_jump": 0.01 + 0.005 * i,
                }
            )
        cf = {
            "s0__cf": {
                "members": ["s0__cf_left", "s0__cf_right", "s0__cf_null"],
                "cf_action_sep": 0.30,
                "cf_lr_sep": 0.30,
                "cf_dir_score": 1.0,
                "cf_null_drift": 0.0,
                "pairs": {},
            },
            "s1__cf": {
                "members": ["s1__cf_left", "s1__cf_right", "s1__cf_null"],
                "cf_action_sep": 0.10,
                "cf_lr_sep": 0.10,
                "cf_dir_score": 0.5,
                "cf_null_drift": 0.50,
                "pairs": {},
            },
            "_summary": {
                "n_groups": 2,
                "cf_action_sep": 0.20,
                "cf_lr_sep": 0.20,
                "cf_dir_score": 0.75,
                "cf_null_drift": 0.25,
            },
        }
        agg = P.aggregate_metrics(per_case)
        agg["counterfactual"] = cf
        metrics = {"per_case": per_case, "aggregate": agg}

        ci_a = R.stratified_bootstrap_ci(metrics, n_boot=500, seed=7)
        ci_b = R.stratified_bootstrap_ci(metrics, n_boot=500, seed=7)
        self.assertEqual(ci_a, ci_b)  # deterministic

        for k in ("control", "memory", "stability", "causality", "world_score", "flow_cos", "flow_gain_score"):
            self.assertIn(k, ci_a)
            self.assertIsNotNone(ci_a[k]["ci_low"])
            self.assertIsNotNone(ci_a[k]["ci_high"])
            self.assertLess(ci_a[k]["ci_low"], ci_a[k]["ci_high"])
            self.assertLessEqual(ci_a[k]["ci_low"], ci_a[k]["point"] + 1e-6)
            self.assertGreaterEqual(ci_a[k]["ci_high"], ci_a[k]["point"] - 1e-6)

        # Coupled CF triplet check: with 2 groups G0 (causality=100) and G1 (causality=6.67),
        # resampling 2 coupled groups can ONLY yield means of {G0,G0}, {G0,G1}, or {G1,G1};
        # so the CI bounds must match the exact coupled endpoints!
        g0_c = R.group_scores(cf["s0__cf"])["causality"]
        g1_c = R.group_scores(cf["s1__cf"])["causality"]
        self.assertAlmostEqual(ci_a["causality"]["ci_low"], g1_c, places=3)
        self.assertAlmostEqual(ci_a["causality"]["ci_high"], g0_c, places=3)

        # Small-n gating: 1 CF group -> causality CI must be None (n_eff == 1)
        one_cf = {
            "per_case": per_case,
            "aggregate": {
                **agg,
                "counterfactual": {
                    "s0__cf": cf["s0__cf"],
                    "_summary": {
                        "n_groups": 1,
                        "cf_action_sep": 0.30,
                        "cf_lr_sep": 0.30,
                        "cf_dir_score": 1.0,
                        "cf_null_drift": 0.0,
                    },
                },
            },
        }
        ci_small = R.stratified_bootstrap_ci(one_cf, n_boot=200, seed=0)
        self.assertEqual(ci_small["causality"]["n_eff"], 1)
        self.assertIsNone(ci_small["causality"]["ci_low"])
        self.assertIsNone(ci_small["causality"]["ci_high"])

        # Single case per stratum -> no stratum has size >= 2 -> all CIs must be None
        one_each = {"per_case": [per_case[0], per_case[1]], "aggregate": P.aggregate_metrics([per_case[0], per_case[1]])}
        ci_one = R.stratified_bootstrap_ci(one_each, n_boot=200, seed=0)
        self.assertIsNone(ci_one["control"]["ci_low"])
        self.assertIsNone(ci_one["world_score"]["ci_low"])

        # Legacy metrics.json without per_case must not crash
        legacy = {"aggregate": {"per_protocol": {"loop360": {"flow_cos": 0.9, "revisit_dino": 0.8}}}}
        ci_leg = R.stratified_bootstrap_ci(legacy, n_boot=200, seed=0)
        self.assertIsNone(ci_leg["control"]["ci_low"])

    # ------------------------------------------------------------------ 7. Multi-seed aggregation & JSON export
    def test_report_multiseed_aggregation(self) -> None:
        def _make_metrics(offset: float, drop_last: bool = False, seed_val: int = 0) -> dict:
            pc = []
            n_scenes = 3 if drop_last else 4
            for i in range(n_scenes):
                pc.append(
                    {
                        "case_id": f"s{i}__loop360",
                        "protocol": "loop360",
                        "flow_cos": 0.70 + offset + 0.02 * i,
                        "flow_gain_score": 0.75 + offset,
                        "axis_purity": 0.95,
                        "revisit_dino_norm": 0.50 + offset + 0.03 * i,
                        "revisit_ssim_norm": 0.50 + offset,
                        "permanence_dino_norm": 0.50 + offset,
                        "drift_slope_per_s": 0.01,
                        "chunk_boundary_dino_jump": 0.02,
                    }
                )
                pc.append(
                    {
                        "case_id": f"s{i}__null_action",
                        "protocol": "null_action",
                        "null_motion_px": 0.5,
                        "chunk_boundary_dino_jump": 0.01,
                    }
                )
            agg = P.aggregate_metrics(pc)
            agg["seeds"] = [seed_val]
            return {"per_case": pc, "aggregate": agg}

        ms_root = self.root / "multiseed"
        offsets = [0.0, 0.04, 0.08]
        sib_dirs = []
        nested_parent = ms_root / "nested_model"
        for idx, off in enumerate(offsets):
            d_sib = ms_root / f"sib_model_seed{idx}"
            d_sib.mkdir(parents=True, exist_ok=True)
            (d_sib / "metrics.json").write_text(json.dumps(_make_metrics(off, seed_val=idx)), encoding="utf-8")
            sib_dirs.append(d_sib)

            d_nest = nested_parent / f"seed_{idx}"
            d_nest.mkdir(parents=True, exist_ok=True)
            (d_nest / "metrics.json").write_text(
                json.dumps(_make_metrics(off, drop_last=(idx == 2), seed_val=idx)), encoding="utf-8"
            )

        # 1. Explicit name=d1,d2,d3
        g_exp = R.resolve_result_groups([f"explicit={','.join(str(d) for d in sib_dirs)}"])
        self.assertEqual(len(g_exp), 1)
        self.assertEqual(g_exp[0][0], "explicit")
        self.assertEqual(len(g_exp[0][1]), 3)

        # 2. Nested seed_* dir
        g_nest = R.resolve_result_groups([str(nested_parent)])
        self.assertEqual(len(g_nest), 1)
        self.assertEqual(g_nest[0][0], "nested_model")
        self.assertEqual(len(g_nest[0][1]), 3)

        # 3. --merge-seeds on sibling dirs
        g_merge = R.resolve_result_groups([str(d) for d in sib_dirs], merge_seeds=True)
        self.assertEqual(len(g_merge), 1)
        self.assertEqual(g_merge[0][0], "sib_model")
        self.assertEqual(len(g_merge[0][1]), 3)

        # Exact mean ± std check
        per_seed_ctrl = [R.group_scores(R._extract(_make_metrics(off)))["control"] for off in offsets]
        md_out = ms_root / "REPORT.md"
        json_out = ms_root / "report.json"
        rc = cli.main(
            [
                "report",
                "--results",
                *[str(d) for d in sib_dirs],
                str(nested_parent),
                "--merge-seeds",
                "--bootstrap-n",
                "400",
                "--bootstrap-seed",
                "11",
                "--out",
                str(md_out),
                "--json-out",
                str(json_out),
            ]
        )
        self.assertEqual(rc, 0)
        md_text = md_out.read_text(encoding="utf-8")
        self.assertIn("## 95% Stratified Bootstrap Confidence Intervals", md_text)
        self.assertIn("## Multi-seed breakdown", md_text)
        self.assertIn("(×3 seeds)", md_text)
        self.assertIn("±", md_text)
        self.assertIn("⚠", md_text)  # nested_model seed_2 dropped a scene

        # Strict JSON parse (forbids NaN / Infinity)
        rep_json = json.loads(
            json_out.read_text(encoding="utf-8"),
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"invalid JSON constant {c}")),
        )
        sib_entry = rep_json["models"]["sib_model"]
        self.assertEqual(sib_entry["n_seeds"], 3)
        self.assertFalse(sib_entry["coverage"]["mismatch"])
        self.assertAlmostEqual(sib_entry["group_scores"]["control"], float(np.mean(per_seed_ctrl)), places=5)
        self.assertAlmostEqual(sib_entry["group_seed_std"]["control"], float(np.std(per_seed_ctrl, ddof=1)), places=5)

        nest_entry = rep_json["models"]["nested_model"]
        self.assertTrue(nest_entry["coverage"]["mismatch"])
        self.assertIsNotNone(nest_entry["coverage"]["warning"])

        # Direct render_markdown compatibility
        md_direct = R.render_markdown({"oracle_sim": _make_metrics(0.1)}, bootstrap_n=100)
        self.assertIn("`oracle_sim`", md_direct)

    # ------------------------------------------------------------------ 8. gen-cases --preset v0.3 & v0.3-ood
    def test_gen_cases_v03_preset(self) -> None:
        pano_entries = []
        for idx in range(24):
            src = self.panos[idx % len(self.panos)]
            p = self.root / f"synth_scene_{idx:02d}.jpg"
            if not p.exists():
                p.write_bytes(src.read_bytes())
            split = "core" if idx < 6 else ("ood" if idx < 10 else ("v03_core" if idx < 20 else "v03_ood"))
            pano_entries.append(
                {
                    "slug": p.stem,
                    "path": str(p),
                    "split": split,
                    "environment": "indoor" if idx % 2 == 0 else "outdoor",
                    "setting": f"setting_{idx:02d}",
                }
            )
        pjson = self.root / "panos_24.json"
        pjson.write_text(json.dumps({"panoramas": pano_entries}), encoding="utf-8")

        out_v03 = self.root / "cases_v03_test"
        rc1 = cli.main(
            [
                "gen-cases",
                "--panos",
                str(pjson),
                "--preset",
                "v0.3",
                "--out",
                str(out_v03),
                "--width",
                "160",
                "--height",
                "120",
                "--fps",
                "4.0",
            ]
        )
        self.assertEqual(rc1, 0)
        m1 = json.loads((out_v03 / "cases.json").read_text(encoding="utf-8"))
        self.assertEqual(m1["version"], "0.3.0")
        self.assertEqual(len(m1["panos"]), 20)
        self.assertEqual(m1["n_cases"], 110)
        counts1: dict[str, int] = {}
        for c in m1["cases"]:
            counts1[c["protocol"]] = counts1.get(c["protocol"], 0) + 1
            self.assertIn("split", c["tags"])
            self.assertIn("environment", c["tags"])
            self.assertIn("setting", c["tags"])
        self.assertEqual(
            counts1,
            {
                "loop360": 20,
                "occlusion": 20,
                "pitch_ud": 20,
                "null_action": 20,
                "drift": 6,
                "counterfactual": 24,
            },
        )
        cf_groups_1 = {c["tags"]["group"] for c in m1["cases"] if c["protocol"] == "counterfactual"}
        self.assertEqual(len(cf_groups_1), 8)

        out_ood = self.root / "cases_v03_ood_test"
        rc2 = cli.main(
            [
                "gen-cases",
                "--panos",
                str(pjson),
                "--preset",
                "v0.3-ood",
                "--out",
                str(out_ood),
                "--width",
                "160",
                "--height",
                "120",
                "--fps",
                "4.0",
            ]
        )
        self.assertEqual(rc2, 0)
        m2 = json.loads((out_ood / "cases.json").read_text(encoding="utf-8"))
        self.assertEqual(len(m2["panos"]), 4)
        self.assertEqual(m2["n_cases"], 24)
        counts2: dict[str, int] = {}
        for c in m2["cases"]:
            counts2[c["protocol"]] = counts2.get(c["protocol"], 0) + 1
            self.assertEqual(c["tags"]["split"], "v03_ood")
        self.assertEqual(
            counts2,
            {
                "loop360": 4,
                "occlusion": 4,
                "pitch_ud": 4,
                "null_action": 4,
                "drift": 2,
                "counterfactual": 6,
            },
        )


if __name__ == "__main__":
    unittest.main()
