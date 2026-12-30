"""Unit tests for L2 SlidingDoorEnterDetector, L3 ElevatorStickerClassifier, and dynamic HUD bars."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from floor_reasoner.elevator_door_detector import (
    ElevatorStickerClassifier,
    SlidingDoorEnterDetector,
)
from floor_reasoner.visual_sign_spotter import SpottedSign, SpotterFrameResult, VisualSignSpotter


def _make_cabin_cloud(front_range_m: float, wall_range_m: float = 0.90) -> np.ndarray:
    """Synthetic 72-sector ring cloud: front 30 deg doorway at `front_range_m`, other walls fixed."""
    pts = []
    for deg in range(-180, 180, 2):
        rad = np.radians(deg)
        r = front_range_m if (-15 <= deg <= 15) else wall_range_m
        for z in (0.1, 0.4, 0.7, 1.0):
            pts.append([r * np.cos(rad), r * np.sin(rad), z])
    return np.asarray(pts, dtype=np.float64)


def test_l2_sliding_door_enter_pass_on_stationary_close() -> None:
    det = SlidingDoorEnterDetector(
        drop_thresh_m=1.5, r_open_min_m=3.5, r_closed_max_m=2.5, static_stab_max_m=0.45, max_robot_dxy_m=0.8
    )
    open_cloud = _make_cabin_cloud(front_range_m=4.0, wall_range_m=0.90)
    closed_cloud = _make_cabin_cloud(front_range_m=0.70, wall_range_m=0.92)

    for i in range(15):
        det.update_scan(stamp_s=100.0 + i * 0.2, xyz_world_rel=open_cloud, odom_xy=(0.0, 0.0))
    for i in range(15):
        det.update_scan(stamp_s=103.2 + i * 0.2, xyz_world_rel=closed_cloud, odom_xy=(0.01, -0.01))

    res = det.evaluate_enter(t_now_s=106.0, t_open_anchor_s=103.0)
    assert res["triggered"] is True
    assert res["delta_r_m"] == pytest.approx(3.3, abs=0.15)
    assert res["static_stab_m"] < 0.10
    assert res["robot_dxy_m"] < 0.05


def test_l2_sliding_door_rejects_walking_entry_dxy_2p1m() -> None:
    """Reproduces 145004_w04 walking boarding negative (dxy=2.12 m >= 0.80 m)."""
    det = SlidingDoorEnterDetector(max_robot_dxy_m=0.8)
    open_cloud = _make_cabin_cloud(front_range_m=4.0, wall_range_m=0.90)
    closed_cloud = _make_cabin_cloud(front_range_m=0.70, wall_range_m=0.90)

    for i in range(10):
        det.update_scan(stamp_s=100.0 + i * 0.2, xyz_world_rel=open_cloud, odom_xy=(0.0, 0.0))
    for i in range(10):
        det.update_scan(stamp_s=102.5 + i * 0.2, xyz_world_rel=closed_cloud, odom_xy=(2.12, 0.0))

    res = det.evaluate_enter(t_now_s=104.3, t_open_anchor_s=102.2)
    assert res["triggered"] is False
    assert res["reason"] == "robot_moved"
    assert res["robot_dxy_m"] == pytest.approx(2.12, abs=0.05)


def test_l2_sliding_door_rejects_corridor_and_wall_park() -> None:
    det = SlidingDoorEnterDetector()
    # Constant static wall park (no localized drop)
    park_cloud = _make_cabin_cloud(front_range_m=0.85, wall_range_m=0.85)
    for i in range(25):
        det.update_scan(stamp_s=50.0 + i * 0.2, xyz_world_rel=park_cloud, odom_xy=(0.0, 0.0))
    res_park = det.evaluate_enter(t_now_s=54.8, t_open_anchor_s=52.0)
    assert res_park["triggered"] is False

    # Global corridor shift (all walls moved 2m -> fails static_stab_max_m <= 0.45)
    det.clear()
    far_corr = _make_cabin_cloud(front_range_m=4.2, wall_range_m=3.0)
    near_corr = _make_cabin_cloud(front_range_m=0.8, wall_range_m=0.8)
    for i in range(10):
        det.update_scan(stamp_s=60.0 + i * 0.2, xyz_world_rel=far_corr, odom_xy=(0.0, 0.0))
    for i in range(10):
        det.update_scan(stamp_s=62.5 + i * 0.2, xyz_world_rel=near_corr, odom_xy=(0.1, 0.0))
    res_corr = det.evaluate_enter(t_now_s=64.3, t_open_anchor_s=62.2)
    assert res_corr["triggered"] is False


def test_l3_sticker_classifier_strict_lexicon() -> None:
    clf = ElevatorStickerClassifier()
    # Positive door stickers (exact phrases observed in 143512_w03 & 145004_w05..w10)
    for phrase in (["请勿靠门"], ["请勿推门"], ["小孩乘梯大人陪同"], ["请勿扒门"]):
        out = clf.classify_texts(phrase)
        assert out["matched"] is True, phrase

    # Negative distractors observed in 145004_w02/w03/w04/w08 (MUST NOT match!)
    for neg in (["泊寓", "欢迎回家", "WELCOME"], ["HME"], ["Supreme", "PORT", "BOSE"], ["城市青年", "EL", "OME"], ["预防基孔肯雅热"]):
        out = clf.classify_texts(neg)
        assert out["matched"] is False, neg

    # Extra configurable keyword works when explicitly passed
    clf_ext = ElevatorStickerClassifier(extra_keywords=("特种设备",))
    assert clf_ext.classify_texts(["特种设备使用标志"])["matched"] is True
    assert clf.classify_texts(["特种设备使用标志"])["matched"] is False


def test_hud_dynamic_candidate_floors_includes_4f() -> None:
    sprt_4f = {
        "state": "LOCKED",
        "locked_floor": 4,
        "num_independent_signs": 2,
        "inferred_grammar": "F_RR",
        "posterior_top3": [(4, 0.9975), (9, 0.0005), (1, 0.0003)],
        "floor_posterior": {1: 0.0003, 2: 0.0, 3: 0.0, 4: 0.9975, 9: 0.0005},
    }
    cols = VisualSignSpotter._resolve_candidate_floors(sprt_4f, candidate_floors=None)
    assert 4 in cols
    assert len(cols) == 3

    canvas = np.full((778, 960, 3), 200, dtype=np.uint8)
    det = SpottedSign(
        raw_text="435", normalized_text="435", ocr_score=0.99,
        bbox=[(500, 200), (580, 200), (580, 240), (500, 240)],
        center_uv=(540.0, 220.0), char_height_px=28.0,
        estimated_depth_m=2.2, estimated_z_m=1.29, accepted=True, sign_category="ROOM",
    )
    hud = VisualSignSpotter.draw_hud_overlay(
        canvas, SpotterFrameResult(False, None, 0.0, 100.0, 10.0, [det]), sprt_status=sprt_4f
    )
    assert hud.shape == canvas.shape
