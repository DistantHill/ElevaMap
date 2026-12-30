#!/usr/bin/env python3
"""Direct offline ROS 2 bag evaluator for FAST-LIVO2 handhold floor-inference (MCAP / sqlite3).

Reads `/mid360/camera/image`, `/livox/lidar`, `/livox/imu`, and `/aft_mapped_to_init` directly via
`rosbag2_py` (zero DDS drops, faster than real-time), evaluating:
  - Debayer (`bayer_gbrg8`) + MV-CU013 pinhole undistortion latency
  - RapidOCR + 3D LiDAR-fused height gating (`z in [1.10, 2.35] m`)
  - Cabin enclosure & elevator trigger timeline
  - SPRT deferred floor-binding transitions & saved HUD hit PNGs
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from floor_reasoner.fastlivo2_handhold_adapter import (  # noqa: E402
    HandholdUndistorter,
    estimate_sensor_height_above_floor,
    load_handhold_calibration,
    parse_livox_custom_msg,
    refine_detections_with_handhold_3d,
    stamp_to_sec,
)
from floor_reasoner.sprt_floor_reasoner import SPRTFloorReasoner  # noqa: E402
from floor_reasoner.visual_sign_spotter import VisualSignSpotter  # noqa: E402
from ros.odin1_floor_submap_manager import (  # noqa: E402
    MonotonicElevatorTracker,
    compute_cabin_enclosure,
)


def detect_storage_id(bag_dir: Path) -> str:
    meta = bag_dir / "metadata.yaml"
    if meta.is_file():
        with meta.open("r", encoding="utf-8") as f:
            info = yaml.safe_load(f) or {}
        sid = (info.get("rosbag2_bagfile_information") or {}).get("storage_identifier")
        if sid:
            return str(sid)
    if any(bag_dir.glob("*.mcap")):
        return "mcap"
    return "sqlite3"


def main() -> int:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    ap = argparse.ArgumentParser(description="Offline FAST-LIVO2 handhold bag floor evaluator")
    ap.add_argument("bag_dir", help="Path to bag directory containing metadata.yaml")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--camera-yaml", default="")
    ap.add_argument("--livo-yaml", default="")
    ap.add_argument("--sensor-height-m", type=float, default=0.43)
    ap.add_argument("--auto-sensor-height", action="store_true")
    ap.add_argument("--ocr-stride-s", type=float, default=0.5, help="Sample 1 image every N seconds (bag time)")
    ap.add_argument("--max-duration-s", type=float, default=0.0)
    ap.add_argument("--max-hud-pngs", type=int, default=20)
    ap.add_argument("--ocr-width", type=int, default=960)
    ap.add_argument("--ocr-height", type=int, default=768)
    ap.add_argument("--allow-relock-after-climb", action="store_true")
    args = ap.parse_args()

    bag_path = Path(args.bag_dir)
    if (bag_path / "bag" / "metadata.yaml").is_file():
        bag_path = bag_path / "bag"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    storage_id = detect_storage_id(bag_path)

    calib = load_handhold_calibration(args.camera_yaml, args.livo_yaml)
    undist = HandholdUndistorter(calib, out_width=args.ocr_width, out_height=args.ocr_height)
    undist.pinhole_camera.camera_height_m = args.sensor_height_m
    spotter = VisualSignSpotter(camera=undist.pinhole_camera)
    reasoner = SPRTFloorReasoner(
        min_floor=1, max_floor=12, max_room=40,
        lock_posterior_thresh=0.90, min_independent_signs=2, min_sign_displacement_m=0.45,
    )
    tracker = MonotonicElevatorTracker()

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_path), storage_id=storage_id),
        rosbag2_py.ConverterOptions("", ""),
    )
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    want = [
        t for t in ("/aft_mapped_to_init", "/livox/lidar", "/livox/imu", "/mid360/camera/image")
        if t in types
    ]
    reader.set_filter(rosbag2_py.StorageFilter(topics=want))
    cls_map = {t: get_message(types[t]) for t in want}

    t_start: Optional[float] = None
    last_ocr_t = -1e18
    latest_cloud: Optional[np.ndarray] = None
    latest_odom_xyz = (0.0, 0.0, 0.0)
    latest_odom_quat = (0.0, 0.0, 0.0, 1.0)
    sensor_h = float(args.sensor_height_m)
    in_cabin = False
    cabin_rearmed = True
    fsm_state = "ACTIVE_MAPPING"
    locked_floor: Optional[int] = None
    locked_z: Optional[float] = None
    floor_history: Dict[int, List[str]] = {}

    counts = {"odom": 0, "lidar": 0, "imu": 0, "image": 0, "ocr_evals": 0}
    remap_ms_list: List[float] = []
    ocr_ms_list: List[float] = []
    hits: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    odom_z_min, odom_z_max = 1e9, -1e9
    hud_saved = 0
    wall0 = time.monotonic()

    while reader.has_next():
        topic, data, _ = reader.read_next()
        msg = deserialize_message(data, cls_map[topic])
        st = stamp_to_sec(msg.header.stamp)
        if t_start is None:
            t_start = st
        rel_t = st - t_start
        if args.max_duration_s > 0 and rel_t > args.max_duration_s:
            break

        if topic == "/aft_mapped_to_init":
            counts["odom"] += 1
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            latest_odom_xyz = (float(p.x), float(p.y), float(p.z))
            latest_odom_quat = (float(q.x), float(q.y), float(q.z), float(q.w))
            odom_z_min = min(odom_z_min, latest_odom_xyz[2])
            odom_z_max = max(odom_z_max, latest_odom_xyz[2])
            if (
                args.allow_relock_after_climb
                and locked_floor is not None
                and locked_z is not None
                and abs(latest_odom_xyz[2] - locked_z) >= 2.0
            ):
                direction = "UP" if latest_odom_xyz[2] > locked_z else "DOWN"
                events.append({"event": "CLIMB_RESET", "rel_t_s": round(rel_t, 2), "dir": direction, "odom_z": round(latest_odom_xyz[2], 3)})
                reasoner.reset(
                    f_prev=locked_floor,
                    elevator_dir=direction,
                    prev_floor_texts=floor_history.get(locked_floor),
                    cross_floor_history=floor_history,
                )
                locked_floor = None
                locked_z = None

        elif topic == "/livox/lidar":
            counts["lidar"] += 1
            latest_cloud = parse_livox_custom_msg(msg)
            if args.auto_sensor_height and (counts["lidar"] % 20 == 1):
                he = estimate_sensor_height_above_floor(latest_cloud, calib, latest_odom_quat)
                if he is not None:
                    sensor_h = 0.7 * sensor_h + 0.3 * he
            enc = compute_cabin_enclosure(latest_cloud, currently_in_cabin=in_cabin)
            trans = enc.get("transition")
            if trans == "ENTER":
                in_cabin = True
                events.append({"event": "CABIN_ENTER", "rel_t_s": round(rel_t, 2), **enc})
            elif trans == "EXIT":
                in_cabin = False
                cabin_rearmed = True
                if fsm_state == "CABIN_STOPPED_LIVO":
                    fsm_state = "ACTIVE_MAPPING"
                events.append({"event": "CABIN_EXIT", "rel_t_s": round(rel_t, 2), **enc})

        elif topic == "/livox/imu":
            counts["imu"] += 1
            a = msg.linear_acceleration
            g = msg.angular_velocity
            ev = tracker.update(
                stamp_s=st,
                accel_xyz=np.array([float(a.x), float(a.y), float(a.z)], dtype=np.float64),
                gyro_xyz=np.array([float(g.x), float(g.y), float(g.z)], dtype=np.float64),
                state=fsm_state,
                in_closed_cabin=in_cabin,
                cabin_rearmed=cabin_rearmed,
            )
            if ev is not None:
                ev_cp = dict(ev)
                ev_cp["rel_t_s"] = round(rel_t, 2)
                events.append(ev_cp)
                if ev["event"] == "CABIN_STATIONARY":
                    cabin_rearmed = False
                    fsm_state = "CABIN_STOPPED_LIVO"
                elif ev["event"] == "ELEVATOR_MOVING":
                    fsm_state = "ELEVATOR_MOVING"
                elif ev["event"] == "ELEVATOR_STOPPED":
                    fsm_state = "ACTIVE_MAPPING"
                    reasoner.reset(
                        f_prev=locked_floor,
                        elevator_dir=ev.get("dir"),
                        prev_floor_texts=floor_history.get(locked_floor) if locked_floor is not None else None,
                        cross_floor_history=floor_history,
                    )
                    locked_floor = None
                    locked_z = None

        elif topic == "/mid360/camera/image":
            counts["image"] += 1
            if (st - last_ocr_t) < args.ocr_stride_s:
                continue
            last_ocr_t = st
            t0 = time.perf_counter()
            frame_bgr = undist.decode_and_undistort_ros_image(
                bytes(msg.data), int(msg.width), int(msg.height), str(msg.encoding)
            )
            remap_ms_list.append((time.perf_counter() - t0) * 1000.0)
            if frame_bgr is None:
                continue
            counts["ocr_evals"] += 1
            res = spotter.spot(frame_bgr, angular_vel_rad_s=tracker.latest_omega_norm, enable_height_filter=False)
            res = refine_detections_with_handhold_3d(
                frame_result=res,
                undistorter=undist,
                lidar_xyz=latest_cloud,
                odom_quat_xyzw=latest_odom_quat,
                sensor_height_above_floor_m=sensor_h,
                min_sign_z_m=1.10,
                max_sign_z_m=2.35,
            )
            if not res.frame_gated:
                ocr_ms_list.append(float(res.inference_ms))
            if not res.frame_gated and res.detections:
                ordered = sorted(res.detections, key=lambda d: d.estimated_depth_m)
                sprt_st = reasoner.update_from_spotted_signs(
                    ordered, odom_xy=(latest_odom_xyz[0], latest_odom_xyz[1]), timestamp=st
                )
                hit_entry = {
                    "rel_t_s": round(rel_t, 2),
                    "odom_xyz": [round(v, 3) for v in latest_odom_xyz],
                    "sensor_h_m": round(sensor_h, 3),
                    "accepted": [d.normalized_text for d in res.accepted_signs],
                    "detections": [d.to_dict() for d in res.detections],
                    "sprt_state": sprt_st["state"],
                    "locked_floor": sprt_st["locked_floor"],
                    "max_posterior": round(float(sprt_st["max_posterior"]), 4),
                    "grammar": sprt_st["inferred_grammar"],
                }
                hits.append(hit_entry)
                if sprt_st["state"] == "LOCKED" and locked_floor is None:
                    locked_floor = int(sprt_st["locked_floor"])
                    locked_z = latest_odom_xyz[2]
                    floor_history[locked_floor] = list(sprt_st["independent_sign_texts"])
                    events.append(
                        {
                            "event": "FLOOR_LOCKED",
                            "rel_t_s": round(rel_t, 2),
                            "floor": locked_floor,
                            "posterior": sprt_st["max_posterior"],
                            "grammar": sprt_st["inferred_grammar"],
                            "signs": sprt_st["independent_sign_texts"],
                        }
                    )
                if hud_saved < args.max_hud_pngs and (res.accepted_signs or len(res.detections) >= 1):
                    hud = spotter.draw_hud_overlay(frame_bgr, res, sprt_status=sprt_st)
                    tag = "LOCKED" if sprt_st["state"] == "LOCKED" else "HIT"
                    out_png = out_dir / f"hh_{hud_saved:02d}_t{int(rel_t):03d}s_{tag}.png"
                    cv2.imwrite(str(out_png), hud)
                    hud_saved += 1

    summary = {
        "bag_dir": str(bag_path),
        "storage_id": storage_id,
        "wall_elapsed_s": round(time.monotonic() - wall0, 2),
        "counts": counts,
        "odom_z_span_m": [round(odom_z_min, 3), round(odom_z_max, 3)] if counts["odom"] > 0 else None,
        "final_sensor_height_m": round(sensor_h, 3),
        "camera_pitch_up_deg": round(calib.optical_axis_pitch_up_deg, 2),
        "camera_fov_deg": [round(calib.hfov_deg, 1), round(calib.vfov_deg, 1)],
        "remap_median_ms": round(float(np.median(remap_ms_list)), 2) if remap_ms_list else None,
        "ocr_median_ms": round(float(np.median(ocr_ms_list)), 2) if ocr_ms_list else None,
        "num_hit_frames": len(hits),
        "hud_pngs_saved": hud_saved,
        "events": events,
        "final_sprt": reasoner.get_status(),
        "hits_sample": hits[:40],
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "hits_sample"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
