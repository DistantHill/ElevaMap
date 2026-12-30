#!/usr/bin/env python3
"""Process-Level FAST-LIVO2 (handhold-rig) Multi-Floor Submap Manager & SPRT Deferred Binder.

Targeted adaptation of `odin1_floor_submap_manager.py` for the `handhold-rig` sensor kit
(Livox Mid-360 + Hikrobot MV-CU013-A0UC + `FAST-LIVO2` Opt A-D2):
  - Image stream: `/mid360/camera/image` raw `bayer_gbrg8` (`1280x1024`, RELIABLE QoS) ->
    single-pass debayer + radtan pinhole undistort (`960x768`) inside `AsyncOCRWorker`.
  - LiDAR stream: `/livox/lidar` (`livox_ros_driver2/msg/CustomMsg`) parsed into (N, 3) float32
    for 3D elevator cabin enclosure detection and OCR ROI optical depth fusion.
  - IMU stream: `/livox/imu` (`m/s^2`, `rad/s`, Unix epoch timestamps).
  - Odometry: `/aft_mapped_to_init` (`camera_init -> aft_mapped`).
  - Modes:
      * `--odom-source fastlivo2_passive` (default): attaches read-only to live/replayed
        `/aft_mapped_to_init` (zero subprocess lifecycle interference with `fastlivo_walk.sh`).
      * `--odom-source fastlivo2_managed`: spawns `parameter_blackboard` + `fastlivo_mapping`
        directly (`start_new_session=True`) with `pcd_save.streaming_en:=true` and per-submap
        `pcd_save.submap_dir:=.../submap_XX`, sending pre-accel `SIGINT` to flush Opt A chunks.
  - Generation guard (`submap_index`): discards any in-flight async OCR result whose job was
    captured before an elevator cut or submap switch.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from floor_reasoner.fastlivo2_handhold_adapter import (  # noqa: E402
    HandholdCalibration,
    HandholdUndistorter,
    estimate_sensor_height_above_floor,
    load_handhold_calibration,
    parse_livox_custom_msg,
    refine_detections_with_handhold_3d,
    stamp_to_sec,
)
from floor_reasoner.elevator_door_detector import (  # noqa: E402
    ElevatorStickerClassifier,
    SlidingDoorEnterDetector,
    quat_xyzw_to_rot,
)
from floor_reasoner.sprt_floor_reasoner import SPRTFloorReasoner  # noqa: E402
from floor_reasoner.visual_sign_spotter import VisualSignSpotter  # noqa: E402
from ros.odin1_floor_submap_manager import (  # noqa: E402
    AsyncOCRWorker,
    CabinEnclosureGate,
    MonotonicElevatorTracker,
    StairTransitTracker,
    quat_to_rpy,
    wrap_pi,
    write_submap_manifest,
)

# Double parameters required by FAST-LIVO2 ROS 2 port (prevents integer-for-double launch throws)
_FL2_DOUBLE_PARAMS = {
    "time_offset.exposure_time_init",
    "time_offset.img_time_offset",
    "time_offset.imu_time_offset",
    "time_offset.lidar_time_offset",
    "vio.inv_expo_cov",
    "imu.gyr_cov",
    "imu.acc_cov",
    "imu.b_acc_cov",
    "imu.b_gyr_cov",
    "preprocess.blind",
    "preprocess.filter_size_surf",
    "pcd_save.filter_size_pcd",
    "extrin_calib.extrinsic_T",
    "extrin_calib.extrinsic_R",
    "extrin_calib.Pcl",
    "extrin_calib.Rcl",
    "debug.plot_time",
    "publish.blind_rgb_points",
    "lio.voxel_size",
    "lio.min_eigen_value",
    "lio.sigma_num",
    "lio.beam_err",
    "lio.dept_err",
    "local_map.sliding_thresh",
}


def _flatten_yaml(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten_yaml(v, key + "."))
        else:
            out[key] = v
    return out


def _as_double(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return float(v)
    if isinstance(v, list):
        return [_as_double(x) for x in v]
    return v


def write_ros2_params_file(livo_yaml_path: str, cam_yaml_path: str, out_yaml: Path, submap_dir: Path) -> Path:
    """Materialize a ROS 2 `--params-file` YAML for direct `fastlivo_mapping` invocation."""
    with open(livo_yaml_path, "r", encoding="utf-8") as f:
        raw_livo = yaml.safe_load(f) or {}
    with open(cam_yaml_path, "r", encoding="utf-8") as f:
        raw_cam = yaml.safe_load(f) or {}

    flat_livo = {
        k: (_as_double(v) if k in _FL2_DOUBLE_PARAMS else v)
        for k, v in _flatten_yaml(raw_livo).items()
    }
    flat_livo["pcd_save.streaming_en"] = True
    flat_livo["pcd_save.submap_dir"] = str(submap_dir)
    flat_cam = _flatten_yaml(raw_cam)
    for k in ("scale", "cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_d0", "cam_d1", "cam_d2", "cam_d3"):
        if k in flat_cam:
            flat_cam[k] = _as_double(flat_cam[k])
    flat_livo.update(flat_cam)
    flat_livo.update({("camera." + (k[4:] if k.startswith("cam_") else k)): v for k, v in flat_cam.items()})

    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    with out_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump({"laserMapping": {"ros__parameters": flat_livo}}, f, sort_keys=False)
    return out_yaml



def parse_pointcloud2_xyz(msg: Any) -> np.ndarray:
    """Zero-copy numpy XYZ extractor for sensor_msgs/msg/PointCloud2 (skips empty/non-finite frames)."""
    point_step = int(getattr(msg, "point_step", 0))
    raw = getattr(msg, "data", b"")
    n_bytes = len(raw)
    if point_step <= 0 or n_bytes <= 0 or (n_bytes % point_step) != 0:
        return np.empty((0, 3), dtype=np.float32)
    n_pts = n_bytes // point_step
    offs = {f.name: int(f.offset) for f in msg.fields}
    if not ("x" in offs and "y" in offs and "z" in offs):
        return np.empty((0, 3), dtype=np.float32)
    x = np.ndarray((n_pts,), dtype="<f4", buffer=raw, offset=offs["x"], strides=(point_step,))
    y = np.ndarray((n_pts,), dtype="<f4", buffer=raw, offset=offs["y"], strides=(point_step,))
    z = np.ndarray((n_pts,), dtype="<f4", buffer=raw, offset=offs["z"], strides=(point_step,))
    xyz = np.column_stack((x, y, z)).astype(np.float32, copy=True)
    finite = np.isfinite(xyz).all(axis=1)
    if not np.all(finite):
        xyz = xyz[finite]
    return xyz


def run_ros2_handhold_manager(args: argparse.Namespace) -> int:
    import rclpy
    from livox_ros_driver2.msg import CustomMsg
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage, Image, Imu, PointCloud2
    from std_msgs.msg import String

    class HandholdFloorSubmapManager(Node):
        def __init__(self) -> None:
            super().__init__("handhold_floor_submap_manager")
            self.odom_source: str = args.odom_source
            self.maps_dir = Path(args.maps_dir)
            self.maps_dir.mkdir(parents=True, exist_ok=True)
            self.manifest_path = self.maps_dir / "submap_manifest.json"
            self.floor_height_m = float(args.floor_height_m)
            self.initial_floor = int(args.initial_floor)
            self.gravity_init_hold_s = float(args.gravity_init_hold_s)
            self.sensor_height_m = float(args.sensor_height_m)
            self.auto_sensor_height = bool(args.auto_sensor_height)
            self.ocr_period_s = 1.0 / max(0.2, float(args.ocr_hz))

            self.calib: HandholdCalibration = load_handhold_calibration(
                camera_yaml=args.camera_yaml,
                livo_yaml=args.livo_yaml,
            )
            self.undistorter = HandholdUndistorter(
                self.calib,
                out_width=args.ocr_width,
                out_height=args.ocr_height,
            )
            self.undistorter.pinhole_camera.camera_height_m = self.sensor_height_m
            self.spotter = VisualSignSpotter(camera=self.undistorter.pinhole_camera)
            self.reasoner = SPRTFloorReasoner(
                min_floor=args.min_floor,
                max_floor=args.max_floor,
                max_room=args.max_room,
                lock_posterior_thresh=0.90,
                min_independent_signs=2,
                min_sign_displacement_m=0.45,
            )
            self.imu_tracker = MonotonicElevatorTracker()

            self._state_lock = threading.Lock()
            self._hud_pub_lock = threading.Lock()
            self.lifecycle_state = "ACTIVE_MAPPING"
            self.binding_state = "PENDING" if args.start_pending else "LOCKED"
            self.current_floor: Optional[int] = None if args.start_pending else self.initial_floor
            self.prev_locked_floor: int = self.initial_floor
            self.floor_text_memory: Dict[int, List[str]] = {}
            self.submap_index = 1
            self.submap_entries: List[Dict[str, Any]] = []
            self.blackboard_proc: Optional[subprocess.Popen[Any]] = None
            self.fastlio_proc: Optional[subprocess.Popen[Any]] = None
            self.submap_start_stamp_s: Optional[float] = None
            self.init_hold_start_wall: Optional[float] = None

            self.latest_cloud_xyz: Optional[np.ndarray] = None
            self.latest_cloud_stamp_s: Optional[float] = None
            self.latest_odom_xyz = (0.0, 0.0, 0.0)
            self.latest_odom_quat = (0.0, 0.0, 0.0, 1.0)
            self.latest_odom_stamp_s: Optional[float] = None
            self.latest_imu_stamp_s: Optional[float] = None
            self.latest_img_stamp_s: Optional[float] = None
            self.in_closed_cabin = False
            self.cabin_rearmed = True
            self.cabin_raw_candidate = False
            self.cabin_hold_elapsed_s = 0.0
            self.cabin_gate = CabinEnclosureGate(hold_enter_s=float(args.cabin_hold_s))
            self.stair_tracker = StairTransitTracker(floor_delta_m=2.2)
            self.floor_zone_transitions: List[Dict[str, Any]] = []
            self.enable_l2_door: bool = bool(args.enable_l2_door and not args.disable_l2_door)
            self.enable_l3_sticker_ocr: bool = bool(
                args.enable_l3_sticker_ocr and not args.disable_l3_sticker_ocr
            )
            self.l2_door_detector = SlidingDoorEnterDetector(
                drop_thresh_m=float(args.l2_door_drop_m),
                r_open_min_m=3.5,
                r_closed_max_m=2.5,
                static_stab_max_m=float(args.l2_static_stab_m),
                static_min_frac=0.60,
                max_robot_dxy_m=float(args.l2_max_dxy_m),
            )
            self.l3_sticker_clf = ElevatorStickerClassifier(ocr_engine=self.spotter._ocr_engine)
            self.elevator_confirm_events: List[Dict[str, Any]] = []
            self._cabin_enter_open_anchor_s: Optional[float] = None
            self._active_elev_confirm_ev: Optional[Dict[str, Any]] = None
            self._elev_cut_done_this_cabin: bool = False
            self._l2_hit_in_cabin: Optional[Dict[str, Any]] = None
            self._l3_hit_in_cabin: Optional[Dict[str, Any]] = None
            self._l3_shots_in_cabin: int = 0
            self._l3_last_shot_s: float = -1e9
            self.stale_gen_dropped: int = 0
            self._latest_raw_img_meta: Optional[Dict[str, Any]] = None
            self._latest_undist_stamp_s: float = 0.0
            self.last_cabin_metrics: Dict[str, Any] = {
                "in_cabin": False,
                "close_ratio": 0.0,
                "p95_range_m": 0.0,
            }
            self.handover_yaw_rad = 0.0
            self.last_elevator_dir: Optional[str] = None
            self.event_log: List[Dict[str, Any]] = []

            self.odom_count = 0
            self.cloud_count = 0
            self.imu_count = 0
            self.img_count = 0
            self.ocr_runs = 0
            self.ocr_sleeping = False
            self.last_ocr_submit_wall = 0.0
            self.last_img_enq_ms = 0.0
            self.img_enq_max_ms = 0.0
            self.ocr_latencies_ms: deque[float] = deque(maxlen=120)
            self.latest_spot_summary: Dict[str, Any] = {}
            self.start_wall = time.monotonic()

            if self.binding_state == "PENDING":
                self.reasoner.reset(
                    f_prev=None,
                    elevator_dir=None,
                    cross_floor_history=self.floor_text_memory,
                )

            self.ocr_worker = AsyncOCRWorker(
                process_fn=self._worker_process_ocr,
                on_result=self._worker_on_ocr_result,
            )

            self.pub_status = self.create_publisher(String, "/handhold_floor_manager/status", 10)
            self.pub_hud_comp = self.create_publisher(
                CompressedImage, "/handhold_floor_manager/hud/compressed", 2
            )

            reliable_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
                depth=5,
            )
            imu_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
                depth=200,
            )
            self.create_subscription(Odometry, args.odom_topic, self.cb_odom, reliable_qos)
            if args.lidar_type == "custommsg":
                self.create_subscription(CustomMsg, args.lidar_topic, self.cb_lidar_custom, reliable_qos)
            else:
                self.create_subscription(PointCloud2, args.lidar_topic, self.cb_lidar_pc2, reliable_qos)
            self.create_subscription(Imu, args.imu_topic, self.cb_imu, imu_qos)
            self.create_subscription(Image, args.image_topic, self.cb_image, reliable_qos)

            self.create_timer(0.5, self.on_status_timer)
            if self.odom_source == "fastlivo2_managed":
                self._start_managed_blackboard()
                time.sleep(2.0)
                self._spawn_fastlio_submap()

            self.get_logger().info(
                f"[HH-FLOOR-MGR] Ready (mode={self.odom_source}, odom={args.odom_topic}, "
                f"cam={self.calib.image_width}x{self.calib.image_height}->{args.ocr_width}x{args.ocr_height} "
                f"pitch_up={self.calib.optical_axis_pitch_up_deg:.1f}deg, "
                f"sensor_h={self.sensor_height_m:.2f}m auto={self.auto_sensor_height}, "
                f"ocr=async_1slot@{1.0/self.ocr_period_s:.1f}Hz, binding={self.binding_state})"
            )

        def _start_managed_blackboard(self) -> None:
            if self.blackboard_proc is not None and self.blackboard_proc.poll() is None:
                return
            with open(self.calib.camera_yaml_path, "r", encoding="utf-8") as f:
                cam = yaml.safe_load(f) or {}
            args_list = [
                "ros2",
                "run",
                "demo_nodes_cpp",
                "parameter_blackboard",
                "--ros-args",
                "-r",
                "__node:=parameter_blackboard",
            ]
            for k, v in cam.items():
                args_list.extend(["-p", f"{k}:={v}"])
            self.blackboard_proc = subprocess.Popen(
                args_list,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

        def _spawn_fastlio_submap(self) -> None:
            if self.odom_source != "fastlivo2_managed":
                return
            self._stop_fastlio_submap(reason="replace_before_spawn")
            sub_dir = self.maps_dir / f"submap_{self.submap_index:02d}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            params_yaml = write_ros2_params_file(
                self.calib.livo_yaml_path,
                self.calib.camera_yaml_path,
                self.maps_dir / f"fastlivo_params_{self.submap_index:02d}.yaml",
                sub_dir,
            )
            log_path = self.maps_dir / f"fastlivo_submap_{self.submap_index:02d}.log"
            log_f = log_path.open("w", encoding="utf-8")
            cmd = [
                args.fastlio_binary,
                "--ros-args",
                "-r",
                "__node:=laserMapping",
                "--params-file",
                str(params_yaml),
            ]
            self.fastlio_proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.submap_start_stamp_s = self.latest_imu_stamp_s
            self.get_logger().info(
                f"[HH-FLOOR-MGR] Spawned fastlivo_mapping submap #{self.submap_index} "
                f"(PID={self.fastlio_proc.pid}, submap_dir={sub_dir})"
            )

        def _stop_fastlio_submap(self, reason: str) -> None:
            proc = self.fastlio_proc
            if proc is None:
                return
            pid = proc.pid
            sub_dir = self.maps_dir / f"submap_{self.submap_index:02d}"
            t0 = time.monotonic()
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(pid), signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(pid), signal.SIGTERM)
                        proc.wait(timeout=3.0)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        try:
                            os.killpg(os.getpgid(pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
            flush_ms = (time.monotonic() - t0) * 1000.0
            entry = {
                "submap_index": self.submap_index,
                "pid": pid,
                "reason": reason,
                "returncode": proc.returncode,
                "submap_dir": str(sub_dir),
                "has_stream_manifest": (sub_dir / "submap_manifest.json").is_file(),
                "floor_label": f"{self.current_floor}F" if self.current_floor is not None else None,
                "binding_state": self.binding_state,
                "z_floor_m": (
                    round((self.current_floor - 1) * self.floor_height_m, 3)
                    if self.current_floor is not None
                    else None
                ),
                "start_stamp_s": self.submap_start_stamp_s,
                "end_stamp_s": self.latest_imu_stamp_s,
                "handover_yaw_deg": round(math.degrees(self.handover_yaw_rad), 3),
                "stop_flush_ms": round(flush_ms, 1),
                "wall_time": round(time.time(), 3),
            }
            self.submap_entries.append(entry)
            write_submap_manifest(
                self.manifest_path,
                self.submap_entries,
                {
                    "sensor": "jetson_handhold_mid360_mv_cu013",
                    "odom_source": self.odom_source,
                    "floor_height_m": self.floor_height_m,
                    "livo_yaml": self.calib.livo_yaml_path,
                    "camera_yaml": self.calib.camera_yaml_path,
                    "floor_zone_transitions": self.floor_zone_transitions,
                    "elevator_confirm_events": self.elevator_confirm_events,
                },
            )
            self.fastlio_proc = None

        def _ocr_needed_now(self) -> Tuple[bool, bool]:
            need_passive_1f = (
                self.binding_state == "LOCKED"
                and self.current_floor == self.initial_floor
                and len(self.floor_text_memory.get(self.initial_floor, [])) < 2
                and self.lifecycle_state == "ACTIVE_MAPPING"
                and not self.in_closed_cabin
            )
            need_pending = (
                self.binding_state == "PENDING"
                and self.lifecycle_state == "ACTIVE_MAPPING"
                and not self.in_closed_cabin
            )
            return need_pending, need_passive_1f

        def _execute_l2l3_elevator_cut(
            self,
            stamp_s: float,
            trigger: str,
            l2_info: Optional[Dict[str, Any]] = None,
            l3_info: Optional[Dict[str, Any]] = None,
        ) -> None:
            with self._state_lock:
                if self._active_elev_confirm_ev is not None:
                    ev = self._active_elev_confirm_ev
                    if l2_info is not None and not ev.get("delta_r_m"):
                        ev["delta_r_m"] = l2_info.get("delta_r_m")
                        ev["static_stab_m"] = l2_info.get("static_stab_m")
                        ev["robot_dxy_m"] = l2_info.get("robot_dxy_m")
                    if l3_info is not None and not ev.get("matched_texts"):
                        ev["matched_texts"] = l3_info.get("matched_texts")
                        ev["matched_keywords"] = l3_info.get("matched_keywords")
                    if self._l2_hit_in_cabin is not None and self._l3_hit_in_cabin is not None:
                        ev["trigger"] = "L2+L3"
                    return
                ev = {
                    "event": "ELEVATOR_CONFIRMED",
                    "trigger": trigger,
                    "stamp_s": round(float(stamp_s), 3),
                    "submap_index_before": self.submap_index,
                    "delta_r_m": l2_info.get("delta_r_m") if l2_info else None,
                    "static_stab_m": l2_info.get("static_stab_m") if l2_info else None,
                    "robot_dxy_m": l2_info.get("robot_dxy_m") if l2_info else None,
                    "matched_texts": l3_info.get("matched_texts") if l3_info else [],
                    "matched_keywords": l3_info.get("matched_keywords") if l3_info else [],
                    "outcome": "cut_pre_accel",
                }
                self.elevator_confirm_events.append(ev)
                self.event_log.append(ev)
                self._active_elev_confirm_ev = ev
                self._elev_cut_done_this_cabin = True
            self.get_logger().info(
                f"[HH-FLOOR-MGR] >>> ELEVATOR_CONFIRMED trigger={ev['trigger']} "
                f"stamp={stamp_s:.2f}s dR={ev['delta_r_m']} stab={ev['static_stab_m']} "
                f"matched={ev['matched_texts']}"
            )
            if self.lifecycle_state == "ACTIVE_MAPPING":
                self.prev_locked_floor = self.current_floor
                _, _, yaw = quat_to_rpy(*self.latest_odom_quat)
                self.handover_yaw_rad = yaw
                self.ocr_sleeping = True
                self.ocr_worker.clear_pending()
                self.imu_tracker.ride_dyaw_rad = 0.0
                self.imu_tracker.integrating_ride_yaw = True
                self.imu_tracker.active_since_s = None
                if self.odom_source == "fastlivo2_managed":
                    self._stop_fastlio_submap(reason=f"elevator_{trigger.lower()}_pre_accel")
                self.lifecycle_state = "CABIN_STOPPED_LIVO"

        def _submit_l3_sticker_job(self, stamp_s: float) -> None:
            if not self.enable_l3_sticker_ocr or self._l3_shots_in_cabin >= 3:
                return
            if self._latest_raw_img_meta is None:
                return
            self._l3_shots_in_cabin += 1
            self._l3_last_shot_s = float(stamp_s)
            job = {
                "mode": "l3_sticker",
                "raw_meta": dict(self._latest_raw_img_meta),
                "img_stamp_s": float(self._latest_undist_stamp_s or stamp_s),
                "submap_gen": self.submap_index,
                "sprt_epoch": self.reasoner.epoch,
            }
            self.ocr_worker.submit(job)

        def cb_odom(self, msg: Odometry) -> None:
            self.odom_count += 1
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            self.latest_odom_xyz = (float(p.x), float(p.y), float(p.z))
            self.latest_odom_quat = (float(q.x), float(q.y), float(q.z), float(q.w))
            self.latest_odom_stamp_s = stamp_to_sec(msg.header.stamp)
            st_out = self.stair_tracker.update(stamp_s=self.latest_odom_stamp_s, z_m=float(p.z))
            with self._state_lock:
                if self.lifecycle_state == "ACTIVE_MAPPING":
                    reset_ev = self.reasoner.notify_odom_z(
                        st_out["effective_floor_z"],
                        is_in_stair_transit=st_out["in_stair_transit"],
                    )
                    if reset_ev is not None:
                        self.binding_state = self.reasoner.state
                        self.current_floor = None
                        self.ocr_sleeping = False
                        self.ocr_worker.clear_pending()
                        rec = {**reset_ev, "stamp_s": round(self.latest_odom_stamp_s, 3)}
                        self.floor_zone_transitions.append(rec)
                        self.event_log.append(rec)
                    pt = st_out.get("plateau_transition")
                    if pt is not None:
                        rec = {**pt, "stamp_s": round(self.latest_odom_stamp_s, 3)}
                        self.floor_zone_transitions.append(rec)
                        self.event_log.append(rec)

        def _ingest_body_xyz(self, xyz: np.ndarray, stamp_s: float) -> None:
            self.latest_cloud_xyz = xyz
            self.latest_cloud_stamp_s = stamp_s

        def cb_lidar_custom(self, msg: CustomMsg) -> None:
            self.cloud_count += 1
            xyz = parse_livox_custom_msg(msg, stride=3)
            self._handle_body_cloud(xyz, stamp_to_sec(msg.header.stamp))

        def cb_lidar_pc2(self, msg: PointCloud2) -> None:
            self.cloud_count += 1
            xyz_raw = parse_pointcloud2_xyz(msg)
            if xyz_raw.shape[0] == 0:
                return
            frame_id = (msg.header.frame_id or "").strip().lstrip("/")
            if frame_id in ("camera_init", "world", "odom", "map"):
                R_wb = quat_xyzw_to_rot(self.latest_odom_quat)
                t_wb = self.latest_odom_xyz.astype(np.float64)
                xyz = (R_wb.T @ (xyz_raw.astype(np.float64) - t_wb).T).T.astype(np.float32)
            else:
                xyz = xyz_raw
            self._handle_body_cloud(xyz, stamp_to_sec(msg.header.stamp))

        def _handle_body_cloud(self, xyz: np.ndarray, stamp_s: float) -> None:
            self._ingest_body_xyz(xyz, stamp_s)

            if self.auto_sensor_height and (self.cloud_count % 20 == 1):
                h_est = estimate_sensor_height_above_floor(xyz, self.calib, self.latest_odom_quat)
                if h_est is not None:
                    self.sensor_height_m = 0.7 * self.sensor_height_m + 0.3 * h_est

            stamp_s = self.latest_cloud_stamp_s
            if self.enable_l2_door and xyz.shape[0] >= 60:
                R_wb = quat_xyzw_to_rot(self.latest_odom_quat)
                xyz_wrel = (R_wb @ xyz.astype(np.float64).T).T
                self.l2_door_detector.update_scan(
                    stamp_s=stamp_s,
                    xyz_world_rel=xyz_wrel,
                    odom_xy=(float(self.latest_odom_xyz[0]), float(self.latest_odom_xyz[1])),
                )
            enc = self.cabin_gate.update(xyz, stamp_s=stamp_s)
            self.last_cabin_metrics = enc
            self.cabin_raw_candidate = bool(enc["raw_candidate"])
            self.cabin_hold_elapsed_s = float(enc["hold_elapsed_s"])
            self.in_closed_cabin = bool(enc["in_cabin"])
            if enc["transition"] == "ENTERED":
                self._cabin_enter_open_anchor_s = enc["enter_started_s"]
                self._elev_cut_done_this_cabin = False
                self._active_elev_confirm_ev = None
                self._l2_hit_in_cabin = None
                self._l3_hit_in_cabin = None
                self._l3_shots_in_cabin = 0
                self._l3_last_shot_s = -1e9
                self.event_log.append(
                    {
                        "event": "CABIN_ENTER",
                        "stamp_s": stamp_s,
                        "close_ratio": enc["close_ratio"],
                        "p95_range_m": enc["p95_range_m"],
                        "hold_elapsed_s": enc["hold_elapsed_s"],
                    }
                )
                if self.enable_l2_door:
                    l2_res = self.l2_door_detector.evaluate_enter(
                        t_now_s=stamp_s, t_open_anchor_s=self._cabin_enter_open_anchor_s
                    )
                    if l2_res.get("triggered"):
                        self._l2_hit_in_cabin = l2_res
                        self._execute_l2l3_elevator_cut(stamp_s, "L2_enter", l2_info=l2_res)
                self._submit_l3_sticker_job(stamp_s)
            elif self.in_closed_cabin:
                if self.enable_l2_door and self._l2_hit_in_cabin is None:
                    l2_res = self.l2_door_detector.evaluate_enter(
                        t_now_s=stamp_s, t_open_anchor_s=self._cabin_enter_open_anchor_s
                    )
                    if l2_res.get("triggered"):
                        self._l2_hit_in_cabin = l2_res
                        self._execute_l2l3_elevator_cut(stamp_s, "L2_enter", l2_info=l2_res)
                if self.enable_l3_sticker_ocr and (stamp_s - self._l3_last_shot_s) >= 1.5:
                    self._submit_l3_sticker_job(stamp_s)
            elif enc["transition"] == "EXITED":
                self.cabin_rearmed = True
                if self._active_elev_confirm_ev is not None and self.lifecycle_state == "CABIN_STOPPED_LIVO":
                    self._active_elev_confirm_ev["outcome"] = "doors_reopened_no_ride"
                self._active_elev_confirm_ev = None
                self.event_log.append(
                    {
                        "event": "CABIN_EXIT",
                        "stamp_s": stamp_s,
                        "close_ratio": enc["close_ratio"],
                        "p95_range_m": enc["p95_range_m"],
                    }
                )
                if self.lifecycle_state == "CABIN_STOPPED_LIVO" and self.odom_source == "fastlivo2_managed":
                    self.submap_index += 1
                    self._spawn_fastlio_submap()
                    self.lifecycle_state = "GRAVITY_INIT_HOLD"
                    self.init_hold_start_wall = time.monotonic()

        def cb_imu(self, msg: Imu) -> None:
            self.imu_count += 1
            st = stamp_to_sec(msg.header.stamp)
            self.latest_imu_stamp_s = st
            a = msg.linear_acceleration
            g = msg.angular_velocity
            ev = self.imu_tracker.update(
                stamp_s=st,
                accel_xyz=np.array([float(a.x), float(a.y), float(a.z)], dtype=np.float64),
                gyro_xyz=np.array([float(g.x), float(g.y), float(g.z)], dtype=np.float64),
                state=self.lifecycle_state,
                in_closed_cabin=self.in_closed_cabin,
                cabin_rearmed=self.cabin_rearmed,
            )
            if ev is None:
                return
            if ev["event"] == "CABIN_STATIONARY":
                self.cabin_rearmed = False
                self.ocr_sleeping = True
                self.ocr_worker.clear_pending()
                _, _, yaw = quat_to_rpy(*self.latest_odom_quat)
                self.handover_yaw_rad = yaw
                self.event_log.append(ev)
                if self.odom_source == "fastlivo2_managed":
                    self._stop_fastlio_submap(reason="in_cabin_stationary_pre_accel")
                self.lifecycle_state = "CABIN_STOPPED_LIVO"
                self.get_logger().info("[HH-FLOOR-MGR] Cabin stationary pre-accel -> CABIN_STOPPED_LIVO")
            elif ev["event"] == "ELEVATOR_MOVING":
                self.last_elevator_dir = ev.get("dir")
                self.ocr_sleeping = True
                self.ocr_worker.clear_pending()
                self.lifecycle_state = "ELEVATOR_MOVING"
                self.event_log.append(ev)
                self.get_logger().info(f"[HH-FLOOR-MGR] >>> ELEVATOR_MOVING ({self.last_elevator_dir})")
            elif ev["event"] == "ELEVATOR_STOPPED":
                self.last_elevator_dir = ev.get("dir")
                self.handover_yaw_rad = wrap_pi(self.handover_yaw_rad + float(ev.get("dyaw_rad", 0.0)))
                self.event_log.append(ev)
                with self._state_lock:
                    self.binding_state = "PENDING"
                    self.current_floor = None
                    self.ocr_sleeping = False
                    self.ocr_worker.clear_pending()
                    self.reasoner.reset(
                        f_prev=self.prev_locked_floor,
                        elevator_dir=self.last_elevator_dir,
                        prev_floor_texts=self.floor_text_memory.get(self.prev_locked_floor),
                        cross_floor_history=self.floor_text_memory,
                    )
                if self.odom_source == "fastlivo2_managed":
                    self.submap_index += 1
                    self._spawn_fastlio_submap()
                    self.lifecycle_state = "GRAVITY_INIT_HOLD"
                    self.init_hold_start_wall = time.monotonic()
                else:
                    self.lifecycle_state = "ACTIVE_MAPPING"
                self.get_logger().info(
                    f"[HH-FLOOR-MGR] <<< ELEVATOR_STOPPED (dir={self.last_elevator_dir}) -> PENDING"
                )

        def cb_image(self, msg: Image) -> None:
            self.img_count += 1
            img_stamp = stamp_to_sec(msg.header.stamp)
            self.latest_img_stamp_s = img_stamp
            if self.enable_l3_sticker_ocr and (
                self.in_closed_cabin or self.cabin_raw_candidate or self.img_count % 5 == 1
            ):
                self._latest_raw_img_meta = {
                    "raw_bytes": bytes(msg.data),
                    "width": int(msg.width),
                    "height": int(msg.height),
                    "encoding": str(msg.encoding),
                    "stamp_s": img_stamp,
                }
                self._latest_undist_stamp_s = img_stamp
            if self.ocr_sleeping and not args.force_ocr_benchmark:
                return
            t0 = time.perf_counter()
            need_pending, need_passive_1f = self._ocr_needed_now()
            if not (need_pending or need_passive_1f or args.force_ocr_benchmark):
                if self.binding_state == "LOCKED":
                    self.ocr_sleeping = True
                    self.ocr_worker.clear_pending()
                return
            now_mono = time.monotonic()
            if (now_mono - self.last_ocr_submit_wall) < self.ocr_period_s:
                return
            self.last_ocr_submit_wall = now_mono
            self.ocr_sleeping = False
            self.latest_img_stamp_s = stamp_to_sec(msg.header.stamp)
            with self._state_lock:
                gen_idx = self.submap_index
            job = {
                "raw_bytes": bytes(msg.data),
                "width": int(msg.width),
                "height": int(msg.height),
                "encoding": str(msg.encoding),
                "img_stamp_s": self.latest_img_stamp_s,
                "omega_norm": float(self.imu_tracker.latest_omega_norm),
                "lidar_xyz": None if self.latest_cloud_xyz is None else self.latest_cloud_xyz.copy(),
                "odom_quat": self.latest_odom_quat,
                "odom_xy": (float(self.latest_odom_xyz[0]), float(self.latest_odom_xyz[1])),
                "sensor_height_m": float(self.sensor_height_m),
                "submap_gen": gen_idx,
                "sprt_epoch": self.reasoner.epoch,
                "effective_floor_z": float(self.stair_tracker.effective_floor_z),
                "in_stair_transit": bool(self.stair_tracker.in_stair_transit),
            }
            self.ocr_worker.submit(job)
            enq_ms = (time.perf_counter() - t0) * 1000.0
            self.last_img_enq_ms = enq_ms
            if enq_ms > self.img_enq_max_ms:
                self.img_enq_max_ms = enq_ms

        def _worker_process_ocr(self, job: Dict[str, Any]) -> Dict[str, Any]:
            t0 = time.perf_counter()
            if job.get("mode") == "l3_sticker":
                rm = job.get("raw_meta")
                if rm is None:
                    return {"mode": "l3_sticker", "skipped": True}
                bgr = self.undistorter.decode_and_undistort_ros_image(
                    rm["raw_bytes"], rm["width"], rm["height"], rm["encoding"]
                )
                if bgr is None:
                    return {"mode": "l3_sticker", "skipped": True}
                return {"mode": "l3_sticker", "l3": self.l3_sticker_clf.classify_image(bgr)}
            frame_bgr = self.undistorter.decode_and_undistort_ros_image(
                job["raw_bytes"], job["width"], job["height"], job["encoding"]
            )
            if frame_bgr is None:
                return {"skipped": True}
            remap_ms = (time.perf_counter() - t0) * 1000.0
            spot_res = self.spotter.spot(
                frame_bgr,
                angular_vel_rad_s=job["omega_norm"],
                enable_height_filter=False,
            )
            spot_res = refine_detections_with_handhold_3d(
                frame_result=spot_res,
                undistorter=self.undistorter,
                lidar_xyz=job["lidar_xyz"],
                odom_quat_xyzw=job["odom_quat"],
                sensor_height_above_floor_m=job["sensor_height_m"],
                min_sign_z_m=1.10,
                max_sign_z_m=2.35,
            )
            return {"frame_bgr": frame_bgr, "spot_res": spot_res, "remap_ms": remap_ms}

        def _worker_on_ocr_result(self, job: Dict[str, Any], out: Dict[str, Any]) -> None:
            if out.get("skipped") or "error" in out:
                if "error" in out:
                    self.get_logger().warn(f"[HH-FLOOR-MGR] Async OCR error: {out['error']}")
                return
            if out.get("mode") == "l3_sticker":
                l3 = out["l3"]
                with self._state_lock:
                    if int(job.get("submap_gen", -1)) != self.submap_index:
                        self.stale_gen_dropped += 1
                        return
                    if not self.in_closed_cabin:
                        return
                if l3.get("triggered"):
                    self._l3_hit_in_cabin = l3
                    self._execute_l2l3_elevator_cut(
                        float(job["img_stamp_s"]), "L3_sticker", l3_info=l3
                    )
                return
            frame_bgr = out["frame_bgr"]
            spot_res = out["spot_res"]
            with self._state_lock:
                if (
                    int(job.get("submap_gen", -1)) != self.submap_index
                    or int(job.get("sprt_epoch", -1)) != self.reasoner.epoch
                ):
                    self.stale_gen_dropped += 1
                    return
                self.ocr_runs += 1
                if not spot_res.frame_gated:
                    self.ocr_latencies_ms.append(float(spot_res.inference_ms))
                self.latest_spot_summary = {
                    "frame_gated": spot_res.frame_gated,
                    "gate_reason": spot_res.gate_reason,
                    "sharpness": round(spot_res.sharpness_score, 2),
                    "inference_ms": round(spot_res.inference_ms, 2),
                    "remap_ms": round(float(out.get("remap_ms", 0.0)), 2),
                    "accepted_texts": [d.normalized_text for d in spot_res.accepted_signs],
                    "detections": [d.to_dict() for d in spot_res.detections],
                }
                if not spot_res.frame_gated and spot_res.detections:
                    ordered = sorted(spot_res.detections, key=lambda d: d.estimated_depth_m)
                    need_pending, need_passive_1f = self._ocr_needed_now()
                    if need_passive_1f:
                        mem = self.floor_text_memory.setdefault(self.initial_floor, [])
                        for d in ordered:
                            if d.accepted and d.normalized_text and d.normalized_text not in mem:
                                mem.append(d.normalized_text)
                    elif need_pending:
                        st = self.reasoner.update_from_spotted_signs(
                            ordered,
                            odom_xy=job["odom_xy"],
                            timestamp=job["img_stamp_s"],
                            odom_z=job.get("effective_floor_z"),
                            is_in_stair_transit=bool(job.get("in_stair_transit", False)),
                        )
                        if st["state"] == "PENDING_TRANSIT":
                            self.binding_state = "PENDING_TRANSIT"
                        if st["state"] == "LOCKED" and st["locked_floor"] is not None:
                            self.binding_state = "LOCKED"
                            self.current_floor = int(st["locked_floor"])
                            self.prev_locked_floor = self.current_floor
                            self.floor_text_memory[self.current_floor] = list(
                                st["independent_sign_texts"]
                            )
                            self.ocr_sleeping = True
                            self.ocr_worker.clear_pending()
                            self.event_log.append(
                                {
                                    "event": "FLOOR_LOCKED",
                                    "floor": self.current_floor,
                                    "stamp_s": job["img_stamp_s"],
                                    "posterior": st["max_posterior"],
                                    "grammar": st["inferred_grammar"],
                                    "signs": st["independent_sign_texts"],
                                }
                            )
                sprt_snapshot = self.reasoner.get_status()

            if self.pub_hud_comp.get_subscription_count() > 0:
                hud = self.spotter.draw_hud_overlay(frame_bgr, spot_res, sprt_status=sprt_snapshot)
                ok, jpg = cv2.imencode(".jpg", hud, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                if ok:
                    cmsg = CompressedImage()
                    cmsg.header.stamp = self.get_clock().now().to_msg()
                    cmsg.format = "jpeg"
                    cmsg.data = jpg.tobytes()
                    with self._hud_pub_lock:
                        self.pub_hud_comp.publish(cmsg)

        def on_status_timer(self) -> None:
            if (
                self.lifecycle_state == "GRAVITY_INIT_HOLD"
                and self.init_hold_start_wall is not None
                and (time.monotonic() - self.init_hold_start_wall) >= self.gravity_init_hold_s
            ):
                self.lifecycle_state = "ACTIVE_MAPPING"
            payload = self.build_summary()
            msg = String()
            msg.data = json.dumps(payload, ensure_ascii=False)
            self.pub_status.publish(msg)
            if args.max_runtime_s > 0.0 and (time.monotonic() - self.start_wall) >= args.max_runtime_s:
                raise SystemExit(0)

        def build_summary(self) -> Dict[str, Any]:
            with self._state_lock:
                med_ms = float(np.median(self.ocr_latencies_ms)) if self.ocr_latencies_ms else None
                return {
                    "odom_source": self.odom_source,
                    "lifecycle_state": self.lifecycle_state,
                    "binding_state": self.binding_state,
                    "current_floor": self.current_floor,
                    "submap_index": self.submap_index,
                    "sensor_height_m": round(self.sensor_height_m, 3),
                    "ocr_sleeping": self.ocr_sleeping,
                    "ocr_mode": "async_1slot_worker",
                    "counts": {
                        "odom": self.odom_count,
                        "lidar": self.cloud_count,
                        "imu": self.imu_count,
                        "image": self.img_count,
                        "ocr_runs": self.ocr_runs,
                        "ocr_submitted": self.ocr_worker.submitted_count,
                        "ocr_processed": self.ocr_worker.processed_count,
                        "ocr_dropped_overwritten": self.ocr_worker.dropped_count,
                    },
                    "enqueue_last_ms": round(self.last_img_enq_ms, 3),
                    "enqueue_max_ms": round(self.img_enq_max_ms, 3),
                    "ocr_median_ms": round(med_ms, 2) if med_ms is not None else None,
                    "latest_odom_xyz": [round(v, 4) for v in self.latest_odom_xyz],
                    "cabin_enclosure": self.last_cabin_metrics,
                    "latest_spotter": self.latest_spot_summary,
                    "sprt": self.reasoner.get_status(),
                    "cabin_hold_s": float(args.cabin_hold_s),
                    "cabin_rejected_short_spikes": int(self.cabin_gate.rejected_short_spikes),
                    "stale_gen_dropped": int(self.stale_gen_dropped),
                    "floor_zone_transitions": self.floor_zone_transitions,
                    "elevator_confirm_events": self.elevator_confirm_events,
                    "events": self.event_log,
                    "submap_entries": self.submap_entries,
                    "manifest_path": str(self.manifest_path),
                }

        def shutdown(self) -> None:
            self.ocr_worker.stop(timeout_s=3.0)
            self._stop_fastlio_submap(reason="manager_shutdown")
            if self.blackboard_proc is not None and self.blackboard_proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self.blackboard_proc.pid), signal.SIGINT)
                    self.blackboard_proc.wait(timeout=3.0)
                except Exception:
                    pass
            summary = self.build_summary()
            out_json = Path(args.summary_json) if args.summary_json else (self.maps_dir / "summary.json")
            out_json.parent.mkdir(parents=True, exist_ok=True)
            with out_json.open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

    rclpy.init()
    node = HandholdFloorSubmapManager()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    except Exception as exc:
        if exc.__class__.__name__ != "ExternalShutdownException":
            raise
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FAST-LIVO2 handhold-rig Floor Submap Manager")
    p.add_argument(
        "--odom-source",
        choices=("fastlivo2_passive", "fastlivo2_managed"),
        default="fastlivo2_passive",
    )
    p.add_argument("--odom-topic", default="/aft_mapped_to_init")
    p.add_argument(
        "--lidar-type",
        choices=("pointcloud2", "custommsg"),
        default="pointcloud2",
        help="Default pointcloud2 avoids ~129 ms Python CustomMsg deserialization overhead.",
    )
    p.add_argument("--lidar-topic", default="/cloud_registered")
    p.add_argument("--imu-topic", default="/livox/imu")
    p.add_argument("--image-topic", default="/mid360/camera/image")
    p.add_argument(
        "--fastlio-binary",
        default=os.environ.get("FASTLIVO_BIN", "fastlivo_mapping"),
    )
    p.add_argument("--camera-yaml", default="")
    p.add_argument("--livo-yaml", default="")
    p.add_argument("--maps-dir", default=str(Path.home() / "workspace" / "floor_vision_lab" / "results" / "handhold_submaps"))
    p.add_argument("--floor-height-m", type=float, default=3.20)
    p.add_argument("--initial-floor", type=int, default=1)
    p.add_argument("--min-floor", type=int, default=1)
    p.add_argument("--max-floor", type=int, default=12)
    p.add_argument("--max-room", type=int, default=40)
    p.add_argument("--gravity-init-hold-s", type=float, default=3.0)
    p.add_argument("--sensor-height-m", type=float, default=1.20)
    p.add_argument("--auto-sensor-height", action="store_true")
    p.add_argument("--ocr-width", type=int, default=960)
    p.add_argument("--ocr-height", type=int, default=768)
    p.add_argument("--ocr-hz", type=float, default=2.0)
    p.add_argument("--start-pending", action="store_true")
    p.add_argument("--force-ocr-benchmark", action="store_true")
    p.add_argument("--cabin-hold-s", type=float, default=3.0)
    p.add_argument("--enable-l2-door", action="store_true", default=True)
    p.add_argument("--disable-l2-door", action="store_true")
    p.add_argument("--enable-l3-sticker-ocr", action="store_true", default=True)
    p.add_argument("--disable-l3-sticker-ocr", action="store_true")
    p.add_argument("--l2-door-drop-m", type=float, default=1.5)
    p.add_argument("--l2-static-stab-m", type=float, default=0.45)
    p.add_argument("--l2-max-dxy-m", type=float, default=0.8)
    p.add_argument("--max-runtime-s", type=float, default=0.0)
    p.add_argument("--summary-json", default="")
    return p


if __name__ == "__main__":
    raise SystemExit(run_ros2_handhold_manager(build_arg_parser().parse_args()))
