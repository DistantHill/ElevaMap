"""FAST-LIVO2 handhold-rig Calibration Loader, Bayer/Pinhole Undistorter & 3D Sign Back-Projector.

Authoritative contract verified against the handheld Mid-360/Hikrobot rig (`2026-12-29`):
  - Camera: Hikrobot MV-CU013-A0UC + MVL-HF0628M-6MPE (6 mm), `1280x1024`, raw `bayer_gbrg8`
    on `/mid360/camera/image` (RELIABLE QoS), Unix epoch mid-exposure timestamps.
    Calibration YAML: `camera_mv_cu013.yaml` (`Pinhole`, radtan `k1, k2, p1, p2`, `k3 = 0`).
  - LiDAR: Livox Mid-360 on `/livox/lidar` (`livox_ros_driver2/msg/CustomMsg`).
  - IMU: Mid-360 IMU on `/livox/imu` (`m/s^2`, `rad/s`, Unix epoch timestamps).
  - Extrinsics (`handhold_extrinsics_example.yaml` or `FASTLIVO2_CONFIG_YAML` from external GPL-2.0 FAST-LIVO2 fork):
      * `extrinsic_T` / `extrinsic_R`: `T_imu_lidar` (`imu <- lidar`, fixed inside Mid-360).
      * `Rcl` / `Pcl`: `T_cam_lidar` (`camera <- lidar`, optical axis ~18.9 deg UP above lidar xy).
      * `T_imu_cam = T_imu_lidar @ inv(T_cam_lidar)`.
  - Odometry: `/aft_mapped_to_init` (`camera_init -> aft_mapped`, gravity-aligned when
    `uav.gravity_align_en: true`, `imu.gravity_est_en: false`).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from .odin1_calib_loader import (
    project_to_so3,
    quat_xyzw_to_rotmat,
    refine_detections_with_odin1_3d,
    se3_inverse,
    stamp_to_sec,
)
from .visual_sign_spotter import CameraGeometry, SpotterFrameResult

# Matches `jetson_viz_helper.py` verified Hikrobot Bayer -> BGR mapping
BAYER8_TO_BGR: Dict[str, int] = {
    "bayer_gbrg8": cv2.COLOR_BAYER_GR2BGR,
    "bayer_rggb8": cv2.COLOR_BAYER_BG2BGR,
    "bayer_bggr8": cv2.COLOR_BAYER_RG2BGR,
    "bayer_grbg8": cv2.COLOR_BAYER_GB2BGR,
}


@dataclass
class HandholdCalibration:
    """Parsed pinhole camera intrinsics and Mid-360/Hikrobot extrinsics."""

    camera_yaml_path: str
    livo_yaml_path: str
    cam_model: str
    image_width: int
    image_height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0
    T_cam_lidar: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    T_imu_lidar: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def dist_coeffs(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3], dtype=np.float64)

    @property
    def T_lidar_cam(self) -> np.ndarray:
        return se3_inverse(self.T_cam_lidar)

    @property
    def T_imu_cam(self) -> np.ndarray:
        return self.T_imu_lidar @ self.T_lidar_cam

    @property
    def T_cam_imu(self) -> np.ndarray:
        return se3_inverse(self.T_imu_cam)

    @property
    def optical_axis_pitch_up_deg(self) -> float:
        """Camera optical +Z axis elevation above Mid-360 xy plane (+deg = pitched UP)."""
        z_in_lidar = self.T_lidar_cam[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        horiz = math.hypot(float(z_in_lidar[0]), float(z_in_lidar[1]))
        return math.degrees(math.atan2(float(z_in_lidar[2]), max(horiz, 1e-12)))

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan((0.5 * self.image_width) / self.fx))

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan((0.5 * self.image_height) / self.fy))


def _default_yaml_candidates(rel_names: List[str]) -> List[Path]:
    root = Path(__file__).resolve().parents[1]
    out: List[Path] = []
    for n in rel_names:
        out.append(root / "configs" / n)
        out.append(root.parent / "configs" / n)
    return out


def load_handhold_calibration(
    camera_yaml: str = "",
    livo_yaml: str = "",
) -> HandholdCalibration:
    """Load MV-CU013 camera YAML + FAST-LIVO2 YAML (extrinsic_T/R, Rcl/Pcl)."""
    env_cfg_dir = os.environ.get("HANDHOLD_CONFIG_DIR", "").strip()
    env_cam = os.environ.get("HANDHOLD_CAMERA_YAML", "").strip()
    env_livo = os.environ.get("FASTLIVO2_CONFIG_YAML", "").strip()
    cam_candidates = (
        [Path(camera_yaml)]
        if camera_yaml
        else ([Path(env_cam)] if env_cam else [])
        + ([Path(env_cfg_dir) / "camera_mv_cu013.yaml"] if env_cfg_dir else [])
        + _default_yaml_candidates(["camera_mv_cu013.yaml"])
    )
    livo_candidates = (
        [Path(livo_yaml)]
        if livo_yaml
        else ([Path(env_livo)] if env_livo else [])
        + ([Path(env_cfg_dir) / "handhold_extrinsics_example.yaml"] if env_cfg_dir else [])
        + _default_yaml_candidates(["handhold_extrinsics_example.yaml"])
    )

    cam_path = next((p for p in cam_candidates if p.is_file()), None)
    livo_path = next((p for p in livo_candidates if p.is_file()), None)
    if cam_path is None:
        raise FileNotFoundError(f"MV-CU013 camera YAML not found in {[str(p) for p in cam_candidates]}")
    if livo_path is None:
        raise FileNotFoundError(f"FAST-LIVO2 handhold YAML not found in {[str(p) for p in livo_candidates]}")

    with cam_path.open("r", encoding="utf-8") as f:
        cam_cfg = yaml.safe_load(f) or {}
    with livo_path.open("r", encoding="utf-8") as f:
        livo_cfg = yaml.safe_load(f) or {}

    ext = livo_cfg.get("extrin_calib") or {}
    R_cl = np.asarray(ext["Rcl"], dtype=np.float64).reshape(3, 3)
    P_cl = np.asarray(ext["Pcl"], dtype=np.float64).reshape(3)
    T_cam_lidar = np.eye(4, dtype=np.float64)
    T_cam_lidar[:3, :3] = project_to_so3(R_cl)
    T_cam_lidar[:3, 3] = P_cl

    R_il = np.asarray(ext["extrinsic_R"], dtype=np.float64).reshape(3, 3)
    t_il = np.asarray(ext["extrinsic_T"], dtype=np.float64).reshape(3)
    T_imu_lidar = np.eye(4, dtype=np.float64)
    T_imu_lidar[:3, :3] = project_to_so3(R_il)
    T_imu_lidar[:3, 3] = t_il

    return HandholdCalibration(
        camera_yaml_path=str(cam_path),
        livo_yaml_path=str(livo_path),
        cam_model=str(cam_cfg.get("cam_model", "Pinhole")),
        image_width=int(cam_cfg["cam_width"]),
        image_height=int(cam_cfg["cam_height"]),
        fx=float(cam_cfg["cam_fx"]),
        fy=float(cam_cfg["cam_fy"]),
        cx=float(cam_cfg["cam_cx"]),
        cy=float(cam_cfg["cam_cy"]),
        k1=float(cam_cfg.get("cam_d0", 0.0)),
        k2=float(cam_cfg.get("cam_d1", 0.0)),
        p1=float(cam_cfg.get("cam_d2", 0.0)),
        p2=float(cam_cfg.get("cam_d3", 0.0)),
        k3=float(cam_cfg.get("cam_d4", 0.0)),
        T_cam_lidar=T_cam_lidar,
        T_imu_lidar=T_imu_lidar,
    )


def debayer_to_bgr(data_bytes: bytes, width: int, height: int, encoding: str) -> Optional[np.ndarray]:
    """Convert raw ROS `sensor_msgs/Image` bytes (Hikrobot Bayer8/mono/RGB/BGR) into BGR uint8."""
    enc = str(encoding).strip().lower()
    buf = np.frombuffer(data_bytes, dtype=np.uint8)
    px = int(width) * int(height)
    if enc in BAYER8_TO_BGR:
        if buf.size < px:
            return None
        raw = buf[:px].reshape((height, width))
        return cv2.cvtColor(raw, BAYER8_TO_BGR[enc])
    if enc in ("mono8", "8uc1"):
        if buf.size < px:
            return None
        raw = buf[:px].reshape((height, width))
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    if enc == "bgr8":
        if buf.size < px * 3:
            return None
        return buf[: px * 3].reshape((height, width, 3)).copy()
    if enc == "rgb8":
        if buf.size < px * 3:
            return None
        return cv2.cvtColor(buf[: px * 3].reshape((height, width, 3)), cv2.COLOR_RGB2BGR)
    if enc == "bgra8":
        if buf.size < px * 4:
            return None
        return cv2.cvtColor(buf[: px * 4].reshape((height, width, 4)), cv2.COLOR_BGRA2BGR)
    if enc == "rgba8":
        if buf.size < px * 4:
            return None
        return cv2.cvtColor(buf[: px * 4].reshape((height, width, 4)), cv2.COLOR_RGBA2BGR)
    return None


class HandholdUndistorter:
    """Precomputed radtan pinhole undistortion + resize LUT for Hikrobot MV-CU013-A0UC.

    Exposes `.calib` and `.pinhole_camera` matching `Odin1Undistorter` so 3D LiDAR-depth
    and gravity-aligned height gating can reuse `refine_detections_with_odin1_3d()` verbatim.
    """

    def __init__(
        self,
        calib: HandholdCalibration,
        out_width: int = 960,
        out_height: int = 768,
        alpha: float = 0.0,
    ) -> None:
        self.calib = calib
        self.out_width = int(out_width)
        self.out_height = int(out_height)
        sx = float(self.out_width) / float(calib.image_width)
        sy = float(self.out_height) / float(calib.image_height)

        new_K, _ = cv2.getOptimalNewCameraMatrix(
            calib.K,
            calib.dist_coeffs,
            (calib.image_width, calib.image_height),
            float(alpha),
            (calib.image_width, calib.image_height),
        )
        # Scale target K into (out_width, out_height) in a single remap pass (zero extra resize).
        self.K_out = np.array(
            [
                [new_K[0, 0] * sx, 0.0, new_K[0, 2] * sx],
                [0.0, new_K[1, 1] * sy, new_K[1, 2] * sy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.map_x, self.map_y = cv2.initUndistortRectifyMap(
            calib.K,
            calib.dist_coeffs,
            np.eye(3, dtype=np.float64),
            self.K_out,
            (self.out_width, self.out_height),
            cv2.CV_32FC1,
        )
        self.pinhole_camera = CameraGeometry(
            fx=float(self.K_out[0, 0]),
            fy=float(self.K_out[1, 1]),
            cx=float(self.K_out[0, 2]),
            cy=float(self.K_out[1, 2]),
            camera_height_m=1.20,
            camera_pitch_rad=-math.radians(calib.optical_axis_pitch_up_deg),
        )

    def undistort_bgr(self, raw_bgr: np.ndarray) -> np.ndarray:
        """Apply single-pass pinhole undistort + resize to BGR image."""
        return cv2.remap(
            raw_bgr,
            self.map_x,
            self.map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )

    def decode_and_undistort_ros_image(
        self,
        data_bytes: bytes,
        width: int,
        height: int,
        encoding: str,
    ) -> Optional[np.ndarray]:
        """Debayer raw `/mid360/camera/image` and undistort in one call."""
        bgr = debayer_to_bgr(data_bytes, width, height, encoding)
        if bgr is None:
            return None
        return self.undistort_bgr(bgr)


def parse_livox_custom_msg(
    msg: Any,
    min_range_m: float = 0.30,
    max_range_m: float = 80.0,
    stride: int = 1,
) -> np.ndarray:
    """Parse `livox_ros_driver2/msg/CustomMsg` into finite valid (N, 3) float32 xyz in lidar frame."""
    pts = getattr(msg, "points", None)
    if not pts:
        return np.empty((0, 3), dtype=np.float32)
    step = max(1, int(stride))
    sub = pts[::step] if step > 1 else pts
    arr = np.array([(p.x, p.y, p.z) for p in sub], dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return np.empty((0, 3), dtype=np.float32)
    finite = np.isfinite(arr).all(axis=1)
    r2 = arr[:, 0] * arr[:, 0] + arr[:, 1] * arr[:, 1] + arr[:, 2] * arr[:, 2]
    valid = finite & (r2 >= min_range_m * min_range_m) & (r2 <= max_range_m * max_range_m)
    return arr[valid]


def parse_livox_custom_points_list(
    xyz_array: np.ndarray,
    min_range_m: float = 0.30,
    max_range_m: float = 80.0,
) -> np.ndarray:
    """Filter an already-extracted (N, 3) array by finiteness and range."""
    arr = np.asarray(xyz_array, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3 or arr.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)
    arr = arr[:, :3]
    finite = np.isfinite(arr).all(axis=1)
    r2 = arr[:, 0] * arr[:, 0] + arr[:, 1] * arr[:, 1] + arr[:, 2] * arr[:, 2]
    valid = finite & (r2 >= min_range_m * min_range_m) & (r2 <= max_range_m * max_range_m)
    return arr[valid]


def estimate_sensor_height_above_floor(
    lidar_xyz: np.ndarray,
    calib: HandholdCalibration,
    odom_quat_xyzw: Optional[Tuple[float, float, float, float]] = None,
    min_height_m: float = 0.30,
    max_height_m: float = 1.85,
) -> Optional[float]:
    """Estimate sensor height above local floor plane from gravity-aligned Mid-360 points."""
    if lidar_xyz is None or lidar_xyz.shape[0] < 100:
        return None
    R_il = calib.T_imu_lidar[:3, :3]
    t_il = calib.T_imu_lidar[:3, 3]
    R_wi = (
        quat_xyzw_to_rotmat(*odom_quat_xyzw)
        if odom_quat_xyzw is not None
        else np.eye(3, dtype=np.float64)
    )
    pts_imu = (lidar_xyz.astype(np.float64) @ R_il.T) + t_il[None, :]
    pts_lvl = pts_imu @ R_wi.T
    horiz = np.hypot(pts_lvl[:, 0], pts_lvl[:, 1])
    z = pts_lvl[:, 2]
    mask = (horiz >= 0.8) & (horiz <= 5.5) & (z <= -min_height_m) & (z >= -max_height_m)
    if int(np.sum(mask)) < 40:
        return None
    # Floor returns cluster near lowest 10th percentile of below-sensor points
    floor_z = float(np.percentile(z[mask], 10.0))
    return float(np.clip(-floor_z, min_height_m, max_height_m))


def refine_detections_with_handhold_3d(
    frame_result: SpotterFrameResult,
    undistorter: HandholdUndistorter,
    lidar_xyz: Optional[np.ndarray] = None,
    odom_quat_xyzw: Optional[Tuple[float, float, float, float]] = None,
    sensor_height_above_floor_m: float = 0.43,
    min_sign_z_m: float = 1.10,
    max_sign_z_m: float = 2.35,
) -> SpotterFrameResult:
    """Reuse Odin1's exact gravity-aligned LiDAR ROI depth + 3D height gate on MV-CU013 + Mid-360."""
    return refine_detections_with_odin1_3d(
        frame_result=frame_result,
        undistorter=undistorter,  # type: ignore[arg-type]
        lidar_xyz=lidar_xyz,
        odom_quat_xyzw=odom_quat_xyzw,
        sensor_height_above_floor_m=sensor_height_above_floor_m,
        min_sign_z_m=min_sign_z_m,
        max_sign_z_m=max_sign_z_m,
    )


__all__ = [
    "BAYER8_TO_BGR",
    "HandholdCalibration",
    "HandholdUndistorter",
    "debayer_to_bgr",
    "estimate_sensor_height_above_floor",
    "load_handhold_calibration",
    "parse_livox_custom_msg",
    "parse_livox_custom_points_list",
    "refine_detections_with_handhold_3d",
    "stamp_to_sec",
]
