"""Unit & contract tests for the FAST-LIVO2 handhold-rig floor-inference adapter."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from floor_reasoner.fastlivo2_handhold_adapter import (
    HandholdUndistorter,
    debayer_to_bgr,
    estimate_sensor_height_above_floor,
    load_handhold_calibration,
    parse_livox_custom_msg,
    refine_detections_with_handhold_3d,
)
from floor_reasoner.visual_sign_spotter import SpottedSign, SpotterFrameResult


def test_handhold_calibration_extrinsics_and_pitch() -> None:
    calib = load_handhold_calibration()
    assert calib.cam_model.lower() == "pinhole"
    assert (calib.image_width, calib.image_height) == (1280, 1024)
    # Rcl / Pcl must be proper SO(3) with camera pitched ~18.9 deg UP above Mid-360 xy plane
    det = float(np.linalg.det(calib.T_cam_lidar[:3, :3]))
    assert abs(det - 1.0) < 1e-6
    assert 15.0 <= calib.optical_axis_pitch_up_deg <= 23.0
    assert 48.0 <= calib.hfov_deg <= 58.0
    assert 38.0 <= calib.vfov_deg <= 48.0
    # T_imu_cam roundtrip sanity
    eye = calib.T_imu_cam @ calib.T_cam_imu
    assert np.allclose(eye, np.eye(4), atol=1e-9)


def test_debayer_gbrg8_and_pinhole_undistort() -> None:
    calib = load_handhold_calibration()
    undist = HandholdUndistorter(calib, out_width=960, out_height=768)
    raw = np.full((1024, 1280), 120, dtype=np.uint8)
    bgr = debayer_to_bgr(raw.tobytes(), 1280, 1024, "bayer_gbrg8")
    assert bgr is not None and bgr.shape == (1024, 1280, 3)
    out = undist.undistort_bgr(bgr)
    assert out.shape == (768, 960, 3)
    assert out.dtype == np.uint8
    assert debayer_to_bgr(b"\x00" * 10, 1280, 1024, "bayer_gbrg8") is None


def test_parse_livox_custom_msg_filters_blind_and_nan() -> None:
    pts = [
        SimpleNamespace(x=0.05, y=0.0, z=0.0),      # blind (<0.30m)
        SimpleNamespace(x=float("nan"), y=1.0, z=0.0),
        SimpleNamespace(x=2.5, y=0.2, z=1.1),       # valid
        SimpleNamespace(x=3.0, y=-0.4, z=0.8),      # valid
    ]
    msg = SimpleNamespace(points=pts)
    arr = parse_livox_custom_msg(msg, min_range_m=0.30)
    assert arr.shape == (2, 3)
    assert arr.dtype == np.float32
    assert np.allclose(arr[0], [2.5, 0.2, 1.1], atol=1e-5)


def test_3d_height_gate_with_handhold_18p9deg_upward_tilt() -> None:
    calib = load_handhold_calibration()
    undist = HandholdUndistorter(calib, out_width=960, out_height=768)
    cam = undist.pinhole_camera

    # Create a real 3D sign point at x_lidar=3.0 m, z_lidar=1.1 m above sensor -> z_world = 0.43 + 1.1 = 1.53 m
    p_lidar = np.array([[3.0, 0.0, 1.10]], dtype=np.float64)
    p_cam = (p_lidar @ calib.T_cam_lidar[:3, :3].T) + calib.T_cam_lidar[:3, 3]
    u = float(cam.fx * (p_cam[0, 0] / p_cam[0, 2]) + cam.cx)
    v = float(cam.fy * (p_cam[0, 1] / p_cam[0, 2]) + cam.cy)
    # Cluster of 6 LiDAR points on the doorplate
    cloud = np.repeat(p_lidar, 6, axis=0).astype(np.float32)

    sign = SpottedSign(
        raw_text="201",
        normalized_text="201",
        ocr_score=0.98,
        bbox=[(u - 15, v - 12), (u + 15, v - 12), (u + 15, v + 12), (u - 15, v + 12)],
        center_uv=(u, v),
        char_height_px=24.0,
        estimated_depth_m=0.0,
        estimated_z_m=0.0,
        accepted=True,
        sign_category="ROOM",
    )
    fr = SpotterFrameResult(
        detections=[sign],
        frame_gated=False,
        gate_reason=None,
        sharpness_score=200.0,
        angular_speed_rad_s=0.0,
        inference_ms=10.0,
    )
    out = refine_detections_with_handhold_3d(
        fr, undist, lidar_xyz=cloud, odom_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        sensor_height_above_floor_m=0.43, min_sign_z_m=1.10, max_sign_z_m=2.35,
    )
    assert out.detections[0].accepted is True
    assert abs(out.detections[0].estimated_z_m - 1.53) < 0.12

    # Same sign if camera is handheld at 1.25 m puts it at 2.35+ (check ceiling rejection when higher)
    p_high = np.array([[3.0, 0.0, 1.45]], dtype=np.float64)
    p_cam_h = (p_high @ calib.T_cam_lidar[:3, :3].T) + calib.T_cam_lidar[:3, 3]
    uh = float(cam.fx * (p_cam_h[0, 0] / p_cam_h[0, 2]) + cam.cx)
    vh = float(cam.fy * (p_cam_h[0, 1] / p_cam_h[0, 2]) + cam.cy)
    sign_h = SpottedSign(
        raw_text="202", normalized_text="202", ocr_score=0.98,
        bbox=[(uh - 15, vh - 12), (uh + 15, vh - 12), (uh + 15, vh + 12), (uh - 15, vh + 12)],
        center_uv=(uh, vh), char_height_px=24.0, estimated_depth_m=0.0, estimated_z_m=0.0,
        accepted=True, sign_category="ROOM",
    )
    out_h = refine_detections_with_handhold_3d(
        SpotterFrameResult(
            detections=[sign_h],
            frame_gated=False,
            gate_reason=None,
            sharpness_score=200.0,
            angular_speed_rad_s=0.0,
            inference_ms=10.0,
        ),
        undist, lidar_xyz=np.repeat(p_high, 6, axis=0).astype(np.float32),
        odom_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        sensor_height_above_floor_m=1.25, min_sign_z_m=1.10, max_sign_z_m=2.35,
    )
    assert out_h.detections[0].accepted is False
    assert out_h.detections[0].reject_reason is not None and "height" in out_h.detections[0].reject_reason


def test_estimate_sensor_height_above_floor() -> None:
    calib = load_handhold_calibration()
    xs = np.linspace(1.2, 4.0, 15)
    ys = np.linspace(-1.5, 1.5, 15)
    gx, gy = np.meshgrid(xs, ys)
    gz = np.full_like(gx, -1.25)
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype(np.float32)
    h = estimate_sensor_height_above_floor(pts, calib, (0.0, 0.0, 0.0, 1.0))
    assert h is not None and math.isclose(h, 1.25, abs_tol=0.10)
