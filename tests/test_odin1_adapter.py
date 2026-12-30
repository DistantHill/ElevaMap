"""Unit tests for Odin1 calibration loader, 19-byte cloud_raw parser, FishPoly undistorter,
monotonic elevator tracker, and 3D ray + LiDAR + IMU height projection."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from floor_reasoner.odin1_calib_loader import (
    ODIN1_CLOUD_RAW_DTYPE,
    Odin1Undistorter,
    load_odin1_calibration,
    parse_odin1_cloud_raw,
    refine_detections_with_odin1_3d,
    stamp_to_sec,
)
from floor_reasoner.visual_sign_spotter import SpottedSign, SpotterFrameResult, VisualSignSpotter
from ros.odin1_floor_submap_manager import (
    AsyncOCRWorker,
    CabinEnclosureGate,
    MonotonicElevatorTracker,
    StairTransitTracker,
    compute_cabin_enclosure,
)


def test_load_odin1_calib_and_fishpoly_roundtrip() -> None:
    calib = load_odin1_calibration()
    assert calib.cam_model == "FishPoly"
    assert calib.image_width == 1600
    assert calib.image_height == 1296
    assert calib.T_cam_lidar.shape == (4, 4)
    # Check SO(3) orthogonality after projection
    R = calib.T_cam_lidar[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-9)

    # Check exact SE(3) inverse chain
    assert np.allclose(calib.T_cam_lidar @ calib.T_lidar_cam, np.eye(4), atol=1e-9)
    assert np.allclose(calib.T_imu_cam @ calib.T_cam_imu, np.eye(4), atol=1e-9)

    # Check cam2world <-> world2cam FishPoly roundtrip across wide FOV points
    rng = np.random.default_rng(7)
    uv_samples = np.column_stack(
        [
            rng.uniform(220.0, 1380.0, size=30),
            rng.uniform(180.0, 1120.0, size=30),
        ]
    )
    rays = calib.cam2world(uv_samples, iterations=8)
    uv_reproj = calib.world2cam(rays)
    max_err_px = float(np.max(np.linalg.norm(uv_reproj - uv_samples, axis=1)))
    assert max_err_px < 0.05, f"FishPoly roundtrip max error too large: {max_err_px} px"


def test_odin1_undistorter_geometry_and_output_shape() -> None:
    calib = load_odin1_calibration()
    undist = Odin1Undistorter(calib=calib, out_width=960, out_height=778, sensor_height_m=0.43)
    raw = np.zeros((1296, 1600, 3), dtype=np.uint8)
    raw[600:700, 750:850] = (255, 255, 255)
    out = undist.undistort_bgr(raw)
    assert out.shape == (778, 960, 3)
    assert out.dtype == np.uint8
    assert float(out.mean()) > 1.0
    # Optical axis +Z_cam should point roughly along +X_imu (level within +-5 deg)
    assert abs(math.degrees(undist.pinhole_camera.camera_pitch_rad)) < 5.0


def test_parse_19_byte_odin1_cloud_raw_and_cabin_enclosure() -> None:
    assert ODIN1_CLOUD_RAW_DTYPE.itemsize == 19
    n = 120
    rec = np.zeros((n,), dtype=ODIN1_CLOUD_RAW_DTYPE)
    # 100 valid close cabin points (r ~ 1.4m)
    rec["x"][:100] = 1.2
    rec["y"][:100] = 0.5
    rec["z"][:100] = 0.3
    rec["intensity"][:100] = 180
    rec["confidence"][:100] = 120
    rec["offset_time"][:100] = np.linspace(0.0, 0.095, 100, dtype=np.float32)
    # 10 low-confidence noise points (must be filtered out)
    rec["x"][100:110] = 9.0
    rec["confidence"][100:110] = 10
    # 10 NaN points (must be filtered out)
    rec["x"][110:120] = np.nan
    rec["confidence"][110:120] = 200

    parsed = parse_odin1_cloud_raw(rec.tobytes(), point_step=19, num_points=n, min_confidence=35)
    assert parsed["xyz"].shape == (100, 3)
    assert float(parsed["offset_time"].min()) == pytest.approx(0.0, abs=1e-6)
    assert float(parsed["offset_time"].max()) == pytest.approx(0.095, abs=1e-5)

    enc = compute_cabin_enclosure(parsed["xyz"], currently_in_cabin=False)
    assert enc["in_cabin"] is True
    assert enc["transition"] == "ENTERED"
    assert enc["close_ratio"] == pytest.approx(1.0)

    # Wide corridor points -> exits cabin
    corridor_xyz = np.column_stack(
        [np.linspace(2.8, 6.5, 100), np.zeros(100), np.zeros(100)]
    ).astype(np.float32)
    enc_out = compute_cabin_enclosure(corridor_xyz, currently_in_cabin=True)
    assert enc_out["in_cabin"] is False
    assert enc_out["transition"] == "EXITED"


def test_monotonic_elevator_tracker_uses_header_stamps_only() -> None:
    tracker = MonotonicElevatorTracker(still_hold_s=0.40)
    # Odin1 boot monotonic clock (~1845s, NOT Unix epoch 1.79e9!)
    t = 1845.0
    dt = 0.01  # 100 Hz
    g = np.array([0.0, 0.0, 9.81])
    zero_w = np.zeros(3)

    # 1. Verify stamp_to_sec precision
    msg_stamp = SimpleNamespace(sec=1845, nanosec=250_000_000)
    assert stamp_to_sec(msg_stamp) == pytest.approx(1845.25, abs=1e-9)

    # 2. Stationary inside sealed cabin -> CABIN_STATIONARY event
    ev = None
    for _ in range(90):
        t += dt
        out = tracker.update(t, g, zero_w, "ACTIVE_MAPPING", in_closed_cabin=True, cabin_rearmed=True)
        if out is not None:
            ev = out
            break
    assert ev is not None and ev["event"] == "CABIN_STATIONARY"

    # 3. Elevator accelerates UP (+0.6 m/s^2 for 1.5s) with slow yaw rotation (+0.1 rad/s)
    state = "CABIN_STOPPED_LIVO"
    move_ev = None
    for _ in range(150):
        t += dt
        out = tracker.update(
            t,
            np.array([0.0, 0.0, 9.81 + 0.6]),
            np.array([0.0, 0.0, 0.10]),
            state,
            in_closed_cabin=True,
            cabin_rearmed=False,
        )
        if out is not None and out["event"] == "ELEVATOR_MOVING":
            move_ev = out
            state = "ELEVATOR_MOVING"
    assert move_ev is not None and move_ev["dir"] == "UP"

    # 4. Cruise (2.0s) then decelerate (-0.6 m/s^2 for 1.5s) then stop (1.2s)
    stop_ev = None
    for seg_accel, steps in [(0.0, 200), (-0.6, 150), (0.0, 120)]:
        for _ in range(steps):
            t += dt
            out = tracker.update(
                t,
                np.array([0.0, 0.0, 9.81 + seg_accel]),
                zero_w,
                state,
                in_closed_cabin=True,
                cabin_rearmed=False,
            )
            if out is not None and out["event"] == "ELEVATOR_STOPPED":
                stop_ev = out
                break
        if stop_ev is not None:
            break
    assert stop_ev is not None
    assert stop_ev["dir"] == "UP"
    assert stop_ev["ride_duration_s"] > 3.5
    assert math.degrees(stop_ev["ride_dyaw_rad"]) == pytest.approx(8.5, abs=1.5)


def test_refine_detections_with_odin1_3d_lidar_depth() -> None:
    calib = load_odin1_calibration()
    undist = Odin1Undistorter(calib=calib, out_width=960, out_height=778, sensor_height_m=0.43)
    cam = undist.pinhole_camera

    # Create a 3D wall cluster in LiDAR frame at x=2.0m ahead, y=0.0, z=+1.08m above sensor -> 1.51m above floor
    xs = np.full((25,), 2.0)
    ys = np.linspace(-0.20, 0.20, 25)
    zs = np.full((25,), 1.08)
    lidar_wall = np.column_stack([xs, ys, zs]).astype(np.float32)

    # Project nominal center (2.0, 0.0, 1.08) into undistorted camera pixel to construct matching OCR box
    p_cam = calib.T_cam_lidar[:3, :3] @ np.array([2.0, 0.0, 1.08]) + calib.T_cam_lidar[:3, 3]
    uc = cam.fx * (p_cam[0] / p_cam[2]) + cam.cx
    vc = cam.fy * (p_cam[1] / p_cam[2]) + cam.cy

    det_door = SpottedSign(
        raw_text="201",
        normalized_text="201",
        ocr_score=0.99,
        bbox=[(uc - 30, vc - 15), (uc + 30, vc - 15), (uc + 30, vc + 15), (uc - 30, vc + 15)],
        center_uv=(uc, vc),
        char_height_px=24.0,
        estimated_depth_m=0.0,
        estimated_z_m=0.0,
        accepted=True,
        reject_reason=None,
        sign_category="ROOM",
    )
    frame_res = SpotterFrameResult(
        frame_gated=False,
        gate_reason=None,
        angular_speed_rad_s=0.02,
        sharpness_score=120.0,
        inference_ms=40.0,
        detections=[det_door],
    )
    out = refine_detections_with_odin1_3d(
        frame_res, undist, lidar_xyz=lidar_wall, sensor_height_above_floor_m=0.43
    )
    assert out.detections[0].accepted is True
    assert out.detections[0].estimated_depth_m == pytest.approx(2.0, abs=0.08)
    assert out.detections[0].estimated_z_m == pytest.approx(1.51, abs=0.08)

    # Low electrical box number at z=-0.02m relative to sensor -> 0.41m above floor -> REJECTED!
    p_cam_low = calib.T_cam_lidar[:3, :3] @ np.array([2.0, 0.0, -0.02]) + calib.T_cam_lidar[:3, 3]
    ul = cam.fx * (p_cam_low[0] / p_cam_low[2]) + cam.cx
    vl = cam.fy * (p_cam_low[1] / p_cam_low[2]) + cam.cy
    lidar_low = np.column_stack([xs, ys, np.full((25,), -0.02)]).astype(np.float32)
    det_low = SpottedSign(
        raw_text="308",
        normalized_text="308",
        ocr_score=0.98,
        bbox=[(ul - 30, vl - 15), (ul + 30, vl - 15), (ul + 30, vl + 15), (ul - 30, vl + 15)],
        center_uv=(ul, vl),
        char_height_px=24.0,
        estimated_depth_m=0.0,
        estimated_z_m=0.0,
        accepted=True,
        reject_reason=None,
        sign_category="ROOM",
    )
    low_res = SpotterFrameResult(
        frame_gated=False,
        gate_reason=None,
        angular_speed_rad_s=0.02,
        sharpness_score=120.0,
        inference_ms=40.0,
        detections=[det_low],
    )
    out_low = refine_detections_with_odin1_3d(
        low_res, undist, lidar_xyz=lidar_low, sensor_height_above_floor_m=0.43
    )
    assert out_low.detections[0].accepted is False
    assert out_low.detections[0].estimated_z_m == pytest.approx(0.41, abs=0.08)
    assert "height_out_of_bounds" in (out_low.detections[0].reject_reason or "")


def test_async_ocr_worker_1slot_latest_frame_wins_and_sleep() -> None:
    import time

    seen_ids: list[int] = []
    started_first = __import__("threading").Event()
    release_first = __import__("threading").Event()

    def slow_proc(job: dict) -> dict:
        jid = job["id"]
        if jid == 0:
            started_first.set()
            release_first.wait(timeout=2.0)
        return {"id": jid}

    def on_res(job: dict, out: dict) -> None:
        seen_ids.append(out["id"])

    worker = AsyncOCRWorker(process_fn=slow_proc, on_result=on_res)
    try:
        # 1. Non-blocking submit of frame 0, wait until worker is actively processing frame 0
        t0 = time.perf_counter()
        worker.submit({"id": 0})
        assert (time.perf_counter() - t0) < 0.02
        assert started_first.wait(timeout=1.0)

        # 2. Rapidly submit frames 1..5 while worker is blocked on 0 -> 1-slot MUST overwrite 1..4!
        t1 = time.perf_counter()
        for k in range(1, 6):
            worker.submit({"id": k})
        assert (time.perf_counter() - t1) < 0.02
        assert worker.dropped_count == 4

        # 3. Release frame 0 -> worker should process ONLY frame 5 next (skipping stale 1..4!)
        release_first.set()
        deadline = time.monotonic() + 2.0
        while len(seen_ids) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert seen_ids == [0, 5]
        assert worker.processed_count == 2

        # 4. Idle sleep: zero spurious wakeups when no new jobs arrive (e.g. LOCKED)
        time.sleep(0.15)
        assert worker.processed_count == 2
        assert worker.busy is False
    finally:
        worker.stop(timeout_s=2.0)
    assert not worker.thread.is_alive()


def test_hud_label_deoverlap_non_intersecting_and_in_bounds() -> None:
    img_w, img_h = 960, 778
    placed: list[tuple[int, int, int, int]] = []
    protected = [(10, 10, 280, 180)]
    # 5 detections clustered tightly at the same distant corridor pixel (matching 401/429/433-450!)
    for _ in range(5):
        r = VisualSignSpotter._place_label_rect(
            preferred_xy=(320, 90),
            box_w=135,
            box_h=24,
            placed=placed,
            img_w=img_w,
            img_h=img_h,
            protected=protected,
        )
        assert 4 <= r[0] < r[2] <= img_w - 4
        assert 4 <= r[1] < r[3] <= img_h - 4
        # Verify zero overlap against protected SPRT panel
        for ob in protected:
            assert r[2] <= ob[0] or ob[2] <= r[0] or r[3] <= ob[1] or ob[3] <= r[1]

    # Verify pairwise zero overlap across all placed label rects
    for i in range(len(placed)):
        for j in range(i + 1, len(placed)):
            a, b = placed[i], placed[j]
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1], (
                f"Labels overlap: {a} vs {b}"
            )

    # Smoke-render full HUD overlay with clustered detections
    canvas = np.full((img_h, img_w, 3), 200, dtype=np.uint8)
    dets = [
        SpottedSign(
            raw_text=txt,
            normalized_text=txt,
            ocr_score=0.95,
            bbox=[(320, 90), (370, 90), (370, 112), (320, 112)],
            center_uv=(345.0, 101.0),
            char_height_px=18.0,
            estimated_depth_m=2.5,
            estimated_z_m=1.70,
            accepted=acc,
            reject_reason=None if acc else "non_doorplate_pattern",
            sign_category="ROOM" if acc else "DISTRACTOR",
        )
        for txt, acc in [("401", True), ("429", True), ("433-450", False), ("399", False)]
    ]
    res = SpotterFrameResult(False, None, 0.01, 100.0, 12.0, dets)
    sprt_st = {
        "state": "LOCKED",
        "locked_floor": 4,
        "num_independent_signs": 2,
        "inferred_grammar": "F_RR",
        "floor_posterior": {1: 0.0, 2: 0.0, 3: 0.001, 4: 0.999},
    }
    hud = VisualSignSpotter.draw_hud_overlay(canvas, res, sprt_status=sprt_st, candidate_floors=(1, 2, 3, 4))
    assert hud.shape == canvas.shape


def test_cabin_enclosure_hold_rejects_short_doorway_spike() -> None:
    gate = CabinEnclosureGate(hold_enter_s=3.0)
    cabin_xyz = np.column_stack(
        [np.full(100, 1.2), np.linspace(-0.4, 0.4, 100), np.full(100, 0.2)]
    ).astype(np.float32)
    open_xyz = np.column_stack(
        [np.linspace(3.0, 6.0, 100), np.zeros(100), np.zeros(100)]
    ).astype(np.float32)

    # 2.6 s narrow doorway spike MUST NOT trigger in_cabin
    for i in range(27):
        res = gate.update(cabin_xyz, stamp_s=100.0 + i * 0.1)
        assert res["raw_candidate"] is True
        assert res["in_cabin"] is False
    out_open = gate.update(open_xyz, stamp_s=102.7)
    assert out_open["in_cabin"] is False
    assert gate.rejected_short_spikes == 1

    # Sustained >= 3.5 s cabin wait MUST enter cleanly at 3.0 s
    entered_t = None
    for i in range(36):
        t = 110.0 + i * 0.1
        res = gate.update(cabin_xyz, stamp_s=t)
        if res["transition"] == "ENTERED":
            entered_t = t
    assert entered_t is not None and (entered_t - 110.0) == pytest.approx(3.0, abs=0.11)
    assert gate.in_cabin is True


def test_stair_transit_tracker_ignores_flat_tilt_and_detects_real_stairs() -> None:
    tr = StairTransitTracker(floor_delta_m=2.2)
    # 1. Flat 34m corridor with 4-deg tilt (|vz| <= 0.05 m/s) -> ZERO transit, eff_z stays ~0
    t = 0.0
    for i in range(100):
        t += 0.1
        z_tilt = 0.04 * t
        out = tr.update(t, z_tilt)
        assert out["in_stair_transit"] is False
        assert out["plateau_transition"] is None
    assert abs(tr.effective_floor_z) < 0.05

    # 2. Real stair climb +4.0 m at +0.22 m/s then level plateau 2.0 s
    z_cur = 4.0
    saw_transit = False
    plateau_ev = None
    for _ in range(180):  # 18 s climb ~ +3.96 m
        t += 0.1
        z_cur += 0.022
        out = tr.update(t, z_cur)
        if out["in_stair_transit"]:
            saw_transit = True
    assert saw_transit is True
    for _ in range(30):  # 3 s level plateau
        t += 0.1
        out = tr.update(t, z_cur)
        if out["plateau_transition"] is not None:
            plateau_ev = out["plateau_transition"]
    assert plateau_ev is not None
    assert plateau_ev["dir"] == "UP"
    assert plateau_ev["dz_m"] > 3.0
    assert tr.in_stair_transit is False


def test_async_ocr_worker_generation_guard_drops_stale_epoch_result() -> None:
    import threading
    import time

    state = {"submap_index": 1, "epoch": 1, "applied": [], "stale_dropped": 0}
    started = threading.Event()
    release = threading.Event()

    def slow_proc(job: dict) -> dict:
        started.set()
        release.wait(timeout=2.0)
        return {"text": job["text"]}

    def on_res(job: dict, out: dict) -> None:
        if job["submap_index"] != state["submap_index"] or job["sprt_epoch"] != state["epoch"]:
            state["stale_dropped"] += 1
            return
        state["applied"].append(out["text"])

    worker = AsyncOCRWorker(process_fn=slow_proc, on_result=on_res)
    try:
        worker.submit({"submap_index": 1, "sprt_epoch": 1, "text": "3F"})
        assert started.wait(timeout=1.0)
        # Simulate stair Z reset bumping epoch before in-flight OCR returns
        state["epoch"] = 2
        release.set()
        deadline = time.monotonic() + 2.0
        while worker.processed_count < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert state["stale_dropped"] == 1
        assert state["applied"] == []
    finally:
        worker.stop(timeout_s=2.0)
