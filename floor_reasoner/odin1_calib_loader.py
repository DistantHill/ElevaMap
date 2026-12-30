"""Manifold Tech Odin1 Calibration Loader, FishPoly Undistorter & 3D Sign Back-Projector.

Authoritative contract verified against `odin_ros_driver` C++ source on `jetson`:
  - `include/polynomial_camera.hpp`: `FishPoly` equidistant-polynomial fisheye model
    (`thetad = theta + k2*theta^2 + ... + k7*theta^7`, `A11=fx`, `A12=skew`, `A22=fy`, `u0=cx`, `v0=cy`).
  - `include/host_sdk_sample.h` (`loadCameraParams` & `buildUndistortMap`):
    - Canonical calibration path: `~/.ros/odin_ros_driver/calib.yaml` (overridable via `ODIN_CALIB_DIR`).
    - `Tcl_0` is `T_cam_lidar` (4x4 row-major): transforms 3D points from `lidar` frame
      (`+X` fwd, `+Y` left, `+Z` up) to `camera` optical frame (`+X` right, `+Y` down, `+Z` fwd).
    - `T_il` is `T_imu_lidar` (`imu <- lidar`), default identity rotation with translation
      `[0.00347, 0.03447, 0.02174]` m (and dynamically refineable from `/odin1/odometry` or
      `/odin1/wiwc` `twist.covariance[0..15]`, or `FAST-LIO2` `odin1.yaml` extrinsics).
    - `T_imu_cam = T_imu_lidar @ inv(T_cam_lidar)` (`imu <- camera`).
  - 19-byte packed `/odin1/cloud_raw` (`PointCloud2`):
    `x (<f4 @0), y (<f4 @4), z (<f4 @8), intensity (u1 @12), confidence (<u2 @13), offset_time (<f4 @15)`.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from .visual_sign_spotter import CameraGeometry, SpottedSign, SpotterFrameResult, VisualSignSpotter

# Authoritative 19-byte packed PointCloud2 layout of `/odin1/cloud_raw`
ODIN1_CLOUD_RAW_DTYPE = np.dtype(
    {
        "names": ["x", "y", "z", "intensity", "confidence", "offset_time"],
        "formats": ["<f4", "<f4", "<f4", "u1", "<u2", "<f4"],
        "offsets": [0, 4, 8, 12, 13, 15],
        "itemsize": 19,
    }
)

# Default T_imu_lidar from `odin_ros_driver/include/host_sdk_sample.h:1923`
DEFAULT_T_IMU_LIDAR = np.array(
    [
        [1.0, 0.0, 0.0, 0.00347],
        [0.0, 1.0, 0.0, 0.03447],
        [0.0, 0.0, 1.0, 0.02174],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def se3_inverse(T: np.ndarray) -> np.ndarray:
    """Exact rigid-body SE(3) inverse without numerical drift."""
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -(R.T @ t)
    return inv


def project_to_so3(R: np.ndarray) -> np.ndarray:
    """Project a near-orthogonal 3x3 matrix (e.g. 5-decimal YAML print) onto exact SO(3)."""
    u, _, vt = np.linalg.svd(R)
    R_orth = u @ vt
    if np.linalg.det(R_orth) < 0.0:
        u[:, -1] *= -1.0
        R_orth = u @ vt
    return R_orth


def quat_xyzw_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert ROS quaternion (x, y, z, w) to 3x3 rotation matrix."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def stamp_to_sec(stamp_msg: Any) -> float:
    """Extract float64 seconds from a ROS 2 builtin_interfaces/Time header stamp.

    CRITICAL for Odin1: Odin1 stamps use internal device monotonic boot time (~1845s),
    NOT Unix epoch time. Always compute dt strictly between consecutive header stamps!
    """
    return float(stamp_msg.sec) + float(stamp_msg.nanosec) * 1e-9


@dataclass
class Odin1Calibration:
    """Parsed camera intrinsics (`FishPoly`) and `lidar`/`imu`/`camera` extrinsics for Odin1."""

    calib_path: str
    cam_model: str
    image_width: int
    image_height: int
    fx: float
    fy: float
    cx: float
    cy: float
    skew: float
    k_poly: Tuple[float, float, float, float, float, float]  # (k2, k3, k4, k5, k6, k7)
    p1: float = 0.0
    p2: float = 0.0
    max_incident_angle_deg: float = 120.0
    T_cam_lidar: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    T_imu_lidar: np.ndarray = field(default_factory=lambda: DEFAULT_T_IMU_LIDAR.copy())

    @property
    def T_lidar_cam(self) -> np.ndarray:
        return se3_inverse(self.T_cam_lidar)

    @property
    def T_imu_cam(self) -> np.ndarray:
        return self.T_imu_lidar @ self.T_lidar_cam

    @property
    def T_cam_imu(self) -> np.ndarray:
        return se3_inverse(self.T_imu_cam)

    def thetad_from_theta(self, theta: np.ndarray) -> np.ndarray:
        """Vectorized FishPoly radial polynomial: theta + sum_{m=2}^7 k_m * theta^m."""
        k2, k3, k4, k5, k6, k7 = self.k_poly
        # Horner's method: theta * (1 + theta * (k2 + theta * (k3 + ...)))
        return theta * (
            1.0
            + theta * (k2 + theta * (k3 + theta * (k4 + theta * (k5 + theta * (k6 + theta * k7)))))
        )

    def world2cam(self, xyz_cam: np.ndarray) -> np.ndarray:
        """Project 3D point(s) in camera optical frame (..., 3) to distorted pixel coords (..., 2)."""
        pts = np.asarray(xyz_cam, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts[None, :]
        x = pts[:, 0]
        y = pts[:, 1]
        z = pts[:, 2]
        r = np.hypot(x, y)
        if abs(self.k_poly[0]) <= 1e-7 and all(abs(k) <= 1e-9 for k in self.k_poly):
            inv_z = np.where(np.abs(z) > 1e-9, 1.0 / z, 0.0)
            xn = x * inv_z
            yn = y * inv_z
            u = self.fx * xn + self.skew * yn + self.cx
            v = self.fy * yn + self.cy
        else:
            theta = np.arctan2(r, z)
            thetad = self.thetad_from_theta(theta)
            scale = np.where(r > 1e-8, thetad / np.maximum(r, 1e-12), 1.0)
            xd = x * scale
            yd = y * scale
            u = self.fx * xd + self.skew * yd + self.cx
            v = self.fy * yd + self.cy
        uv = np.column_stack([u, v])
        return uv[0] if single else uv

    def cam2world(self, uv_dist: np.ndarray, iterations: int = 7) -> np.ndarray:
        """Back-project distorted pixel(s) (..., 2) to unit 3D ray(s) in camera optical frame."""
        uv = np.asarray(uv_dist, dtype=np.float64)
        single = uv.ndim == 1
        if single:
            uv = uv[None, :]
        y = (uv[:, 1] - self.cy) / self.fy
        x = (uv[:, 0] - self.cx - y * self.skew) / self.fx

        if abs(self.k_poly[0]) > 1e-7 or any(abs(k) > 1e-9 for k in self.k_poly):
            thetad = np.hypot(x, y)
            theta = thetad.copy()
            k2, k3, k4, k5, k6, k7 = self.k_poly
            for _ in range(iterations):
                # Explicit polynomial matching polynomial_camera.hpp:58
                t2 = theta * theta
                t3 = t2 * theta
                t4 = t3 * theta
                t5 = t4 * theta
                t6 = t5 * theta
                denom = 1.0 + k2 * theta + k3 * t2 + k4 * t3 + k5 * t4 + k6 * t5 + k7 * t6
                theta = thetad / np.where(np.abs(denom) > 1e-6, denom, 1.0)
            scale = np.where(thetad > 1e-8, np.tan(theta) / np.maximum(thetad, 1e-12), 1.0)
            x = x * scale
            y = y * scale

        rays = np.column_stack([x, y, np.ones_like(x)])
        norms = np.linalg.norm(rays, axis=1, keepdims=True)
        rays = rays / np.maximum(norms, 1e-12)
        return rays[0] if single else rays

    def update_extrinsics_from_odom_covariance(
        self,
        pose_cov: Optional[Sequence[float]] = None,
        twist_cov: Optional[Sequence[float]] = None,
    ) -> bool:
        """Optionally refresh T_cam_lidar & T_imu_lidar from Odin1 Odometry/WIWC covariance arrays."""
        updated = False
        if pose_cov is not None and len(pose_cov) >= 16:
            T_cl = np.asarray(pose_cov[:16], dtype=np.float64).reshape((4, 4)).copy()
            T_cl[3, :] = [0.0, 0.0, 0.0, 1.0]
            if np.linalg.norm(T_cl - np.eye(4)) > 1e-4 and abs(np.linalg.det(T_cl[:3, :3]) - 1.0) < 0.05:
                T_cl[:3, :3] = project_to_so3(T_cl[:3, :3])
                self.T_cam_lidar = T_cl
                updated = True
        if twist_cov is not None and len(twist_cov) >= 16:
            T_il = np.asarray(twist_cov[:16], dtype=np.float64).reshape((4, 4)).copy()
            T_il[3, :] = [0.0, 0.0, 0.0, 1.0]
            if np.linalg.norm(T_il - np.eye(4)) > 1e-4 and abs(np.linalg.det(T_il[:3, :3]) - 1.0) < 0.05:
                T_il[:3, :3] = project_to_so3(T_il[:3, :3])
                self.T_imu_lidar = T_il
                updated = True
        return updated


def resolve_default_odin1_calib_path(explicit_path: Optional[str] = None) -> Path:
    """Resolve Odin1 calib.yaml path following odin_calib_path.h priority + bundled fallback."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    if os.environ.get("ODIN_CALIB_DIR"):
        candidates.append(Path(os.environ["ODIN_CALIB_DIR"]) / "calib.yaml")
    if os.environ.get("ROS_HOME"):
        candidates.append(Path(os.environ["ROS_HOME"]) / "odin_ros_driver" / "calib.yaml")
    candidates.extend(
        [
            Path.home() / ".ros" / "odin_ros_driver" / "calib.yaml",
            Path.home() / "workspace" / "deps" / "mainfold_ws" / "src" / "odin_ros_driver" / "config" / "calib.yaml",
            Path(__file__).resolve().parents[1] / "configs" / "odin1_calib_example.yaml",
        ]
    )
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Could not locate Odin1 calib.yaml in any candidate path: {[str(c) for c in candidates]}"
    )


def load_odin1_calibration(
    calib_path: Optional[str] = None,
    t_imu_lidar: Optional[np.ndarray] = None,
) -> Odin1Calibration:
    """Parse Odin1 `calib.yaml` (`FishPoly` + `Tcl_0`) into an `Odin1Calibration` instance."""
    resolved = resolve_default_odin1_calib_path(calib_path)
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "cam_0" not in raw or "Tcl_0" not in raw:
        raise ValueError(f"Invalid Odin1 calib.yaml structure in {resolved}")

    cam = raw["cam_0"]
    tcl_list = raw["Tcl_0"]
    if len(tcl_list) != 16:
        raise ValueError(f"Expected 16 elements in Tcl_0, got {len(tcl_list)}")

    T_cl = np.array([float(v) for v in tcl_list], dtype=np.float64).reshape((4, 4))
    T_cl[3, :] = [0.0, 0.0, 0.0, 1.0]
    T_cl[:3, :3] = project_to_so3(T_cl[:3, :3])

    # Also allow loading dynamic T_imu_lidar from bag/WIWC convention (4x4 row-major),
    # defaulting to driver static value from host_sdk_sample.h:2131.
    T_il = DEFAULT_T_IMU_LIDAR.copy() if t_imu_lidar is None else np.array(t_imu_lidar, dtype=np.float64).reshape((4, 4))

    return Odin1Calibration(
        calib_path=str(resolved),
        cam_model=str(cam.get("cam_model", "FishPoly")),
        image_width=int(cam["image_width"]),
        image_height=int(cam["image_height"]),
        fx=float(cam["A11"]),
        skew=float(cam.get("A12", 0.0)),
        fy=float(cam["A22"]),
        cx=float(cam["u0"]),
        cy=float(cam["v0"]),
        k_poly=(
            float(cam.get("k2", 0.0)),
            float(cam.get("k3", 0.0)),
            float(cam.get("k4", 0.0)),
            float(cam.get("k5", 0.0)),
            float(cam.get("k6", 0.0)),
            float(cam.get("k7", 0.0)),
        ),
        p1=float(cam.get("p1", 0.0)),
        p2=float(cam.get("p2", 0.0)),
        max_incident_angle_deg=float(cam.get("maxIncidentAngle", 120.0)),
        T_cam_lidar=T_cl,
        T_imu_lidar=T_il,
    )


class Odin1Undistorter:
    """Fast fixed-point `cv2.remap` undistorter + downsampler (`1600x1296 -> 960x778`)."""

    def __init__(
        self,
        calib: Odin1Calibration,
        out_width: int = 960,
        out_height: int = 778,
        focal_scale: float = 1.0,
        sensor_height_m: float = 0.43,
        nominal_char_height_m: float = 0.095,
    ) -> None:
        self.calib = calib
        self.out_width = int(out_width)
        self.out_height = int(out_height)
        sx = float(self.out_width) / float(calib.image_width)
        sy = float(self.out_height) / float(calib.image_height)

        self.fx_out = calib.fx * sx * float(focal_scale)
        self.fy_out = calib.fy * sy * float(focal_scale)
        self.cx_out = calib.cx * sx
        self.cy_out = calib.cy * sy

        # Derive camera pitch relative to IMU/LiDAR horizontal plane from T_imu_cam:
        # Optical forward axis +Z_cam in IMU frame (+X fwd, +Y left, +Z up):
        z_opt_in_imu = calib.T_imu_cam[:3, 2]
        # ROS FLU downward pitch convention (>0 = pitched down, <0 = pitched up)
        cam_pitch_rad = float(-math.asin(np.clip(z_opt_in_imu[2], -1.0, 1.0)))

        self.pinhole_camera = CameraGeometry(
            fx=self.fx_out,
            fy=self.fy_out,
            cx=self.cx_out,
            cy=self.cy_out,
            camera_height_m=float(sensor_height_m + calib.T_imu_cam[2, 3]),
            camera_pitch_rad=cam_pitch_rad,
            nominal_char_height_m=float(nominal_char_height_m),
        )

        # Build vectorized undistort + downsample LUT matching host_sdk_sample.h::buildUndistortMap()
        u_grid, v_grid = np.meshgrid(
            np.arange(self.out_width, dtype=np.float64),
            np.arange(self.out_height, dtype=np.float64),
        )
        x_norm = (u_grid - self.cx_out) / self.fx_out
        y_norm = (v_grid - self.cy_out) / self.fy_out
        # Remove skew so output frame is pure zero-skew rectilinear pinhole
        x_ray = x_norm - y_norm * (calib.skew / calib.fx)
        xyz_rays = np.stack([x_ray, y_norm, np.ones_like(x_ray)], axis=-1).reshape((-1, 3))
        uv_dist = calib.world2cam(xyz_rays).reshape((self.out_height, self.out_width, 2))
        map_x = uv_dist[:, :, 0].astype(np.float32)
        map_y = uv_dist[:, :, 1].astype(np.float32)
        self._map1, self._map2 = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)

    def undistort_bgr(self, raw_bgr: np.ndarray) -> np.ndarray:
        """Undistort & downsample a raw `1600x1296` FishPoly BGR frame to `(out_height, out_width)`."""
        if raw_bgr.shape[1] != self.calib.image_width or raw_bgr.shape[0] != self.calib.image_height:
            raw_bgr = cv2.resize(
                raw_bgr, (self.calib.image_width, self.calib.image_height), interpolation=cv2.INTER_LINEAR
            )
        return cv2.remap(raw_bgr, self._map1, self._map2, interpolation=cv2.INTER_LINEAR)

    def decode_and_undistort_compressed(self, jpeg_bytes: bytes) -> Optional[np.ndarray]:
        """Decode `/odin1/image/compressed` JPEG bytes in pure Python/OpenCV (no cv_bridge!) and undistort."""
        buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        if buf.size == 0:
            return None
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return self.undistort_bgr(bgr)

    def resize_already_undistorted(self, undist_bgr: np.ndarray) -> np.ndarray:
        """Downsample `/odin1/image/undistorted` (`1600x1296` rectilinear) to `(out_width, out_height)`."""
        if undist_bgr.shape[1] == self.out_width and undist_bgr.shape[0] == self.out_height:
            return undist_bgr
        return cv2.resize(undist_bgr, (self.out_width, self.out_height), interpolation=cv2.INTER_AREA)


def parse_odin1_cloud_raw(
    data_bytes: bytes,
    point_step: int = 19,
    num_points: Optional[int] = None,
    fields: Optional[Sequence[Any]] = None,
    min_confidence: int = 35,
    min_range_m: float = 0.15,
    max_range_m: float = 30.0,
) -> Dict[str, np.ndarray]:
    """Zero-copy structured parser for Odin1's 19-byte `/odin1/cloud_raw` PointCloud2 payload."""
    if not data_bytes or point_step <= 0:
        empty3 = np.zeros((0, 3), dtype=np.float32)
        empty1 = np.zeros((0,), dtype=np.float32)
        return {
            "xyz": empty3,
            "ranges": empty1,
            "intensity": np.zeros((0,), dtype=np.uint8),
            "confidence": np.zeros((0,), dtype=np.uint16),
            "offset_time": empty1,
        }

    total_n = len(data_bytes) // point_step
    if num_points is not None:
        total_n = min(total_n, int(num_points))

    if point_step == 19 and fields is None:
        dt = ODIN1_CLOUD_RAW_DTYPE
    elif fields is not None:
        fmap = {f.name: f.offset for f in fields}
        names = ["x", "y", "z"]
        formats = ["<f4", "<f4", "<f4"]
        offsets = [fmap["x"], fmap["y"], fmap["z"]]
        if "intensity" in fmap:
            names.append("intensity")
            formats.append("u1")
            offsets.append(fmap["intensity"])
        if "confidence" in fmap:
            names.append("confidence")
            formats.append("<u2")
            offsets.append(fmap["confidence"])
        if "offset_time" in fmap:
            names.append("offset_time")
            formats.append("<f4")
            offsets.append(fmap["offset_time"])
        dt = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": point_step})
    else:
        dt = np.dtype(
            {"names": ["x", "y", "z"], "formats": ["<f4", "<f4", "<f4"], "offsets": [0, 4, 8], "itemsize": point_step}
        )

    arr = np.frombuffer(data_bytes, dtype=dt, count=total_n)
    x = arr["x"]
    y = arr["y"]
    z = arr["z"]
    fin = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if "confidence" in dt.names and min_confidence > 0:
        fin = fin & (arr["confidence"] >= min_confidence)

    if not np.any(fin):
        empty3 = np.zeros((0, 3), dtype=np.float32)
        empty1 = np.zeros((0,), dtype=np.float32)
        return {
            "xyz": empty3,
            "ranges": empty1,
            "intensity": np.zeros((0,), dtype=np.uint8),
            "confidence": np.zeros((0,), dtype=np.uint16),
            "offset_time": empty1,
        }

    xf, yf, zf = x[fin], y[fin], z[fin]
    r = np.sqrt(xf * xf + yf * yf + zf * zf)
    rmask = (r >= min_range_m) & (r <= max_range_m)

    xyz = np.column_stack([xf[rmask], yf[rmask], zf[rmask]]).astype(np.float32)
    intens = arr["intensity"][fin][rmask] if "intensity" in dt.names else np.zeros((xyz.shape[0],), dtype=np.uint8)
    conf = arr["confidence"][fin][rmask] if "confidence" in dt.names else np.zeros((xyz.shape[0],), dtype=np.uint16)
    ot = arr["offset_time"][fin][rmask] if "offset_time" in dt.names else np.zeros((xyz.shape[0],), dtype=np.float32)

    return {
        "xyz": xyz,
        "ranges": r[rmask].astype(np.float32),
        "intensity": intens,
        "confidence": conf,
        "offset_time": ot,
    }


def refine_detections_with_odin1_3d(
    frame_result: SpotterFrameResult,
    undistorter: Odin1Undistorter,
    lidar_xyz: Optional[np.ndarray] = None,
    odom_quat_xyzw: Optional[Tuple[float, float, float, float]] = None,
    sensor_height_above_floor_m: float = 0.43,
    min_sign_z_m: float = 1.10,
    max_sign_z_m: float = 2.35,
) -> SpotterFrameResult:
    """Fuse undistorted pinhole rays with live `/odin1/cloud_raw` depth & 3D odometry attitude.

    1. Projects live `/odin1/cloud_raw` points into the undistorted pinhole image via `T_cam_lidar`
       to measure median optical depth `Z_cam` inside each OCR detection polygon (falling back to
       monocular glyph-scale depth when `<3` dToF points hit the sign ROI).
    2. Transforms the 3D sign center `P_cam -> P_imu` (`T_imu_cam`) and rotates by live gravity-aligned
       odometry orientation `R_odom_imu` (`FAST-LIO2` `/Odometry` or `/odin1/odometry`) so body roll/pitch
       is compensated 3D-exact: `z_above_floor = sensor_height_above_floor_m + (R_odom_imu @ P_imu)[2]`.
    3. Re-applies the `[min_sign_z_m, max_sign_z_m]` (`[1.10, 2.35] m`) physical height gate.
    """
    if frame_result.frame_gated or not frame_result.detections:
        return frame_result

    calib = undistorter.calib
    cam = undistorter.pinhole_camera
    R_odom_imu = (
        quat_xyzw_to_rotmat(*odom_quat_xyzw)
        if odom_quat_xyzw is not None
        else np.eye(3, dtype=np.float64)
    )

    # Pre-project valid front-hemisphere LiDAR points into undistorted pinhole pixels
    proj_u: Optional[np.ndarray] = None
    proj_v: Optional[np.ndarray] = None
    proj_z_cam: Optional[np.ndarray] = None
    if lidar_xyz is not None and lidar_xyz.shape[0] > 0:
        R_cl = calib.T_cam_lidar[:3, :3]
        t_cl = calib.T_cam_lidar[:3, 3]
        pts_cam = (lidar_xyz.astype(np.float64) @ R_cl.T) + t_cl[None, :]
        front = pts_cam[:, 2] > 0.30
        if np.any(front):
            pc = pts_cam[front]
            zc = pc[:, 2]
            proj_u = cam.fx * (pc[:, 0] / zc) + cam.cx
            proj_v = cam.fy * (pc[:, 1] / zc) + cam.cy
            proj_z_cam = zc

    T_ic = calib.T_imu_cam
    R_ic = T_ic[:3, :3]
    t_ic = T_ic[:3, 3]

    for det in frame_result.detections:
        uc, vc = det.center_uv
        xn = (uc - cam.cx) / cam.fx
        yn = (vc - cam.cy) / cam.fy

        z_opt: Optional[float] = None
        if proj_u is not None and proj_v is not None and proj_z_cam is not None:
            xs = [p[0] for p in det.bbox]
            ys = [p[1] for p in det.bbox]
            pad_x = max(12.0, 0.35 * (max(xs) - min(xs)))
            pad_y = max(12.0, 0.35 * (max(ys) - min(ys)))
            in_roi = (
                (proj_u >= min(xs) - pad_x)
                & (proj_u <= max(xs) + pad_x)
                & (proj_v >= min(ys) - pad_y)
                & (proj_v <= max(ys) + pad_y)
            )
            if int(np.sum(in_roi)) >= 3:
                z_opt = float(np.median(proj_z_cam[in_roi]))

        if z_opt is None:
            z_opt = float(np.clip((cam.fy * cam.nominal_char_height_m) / max(det.char_height_px, 4.0), 0.45, 7.50))

        p_cam = np.array([xn * z_opt, yn * z_opt, z_opt], dtype=np.float64)
        p_imu = (R_ic @ p_cam) + t_ic
        p_gravity_aligned = R_odom_imu @ p_imu

        horiz_dist = float(math.hypot(p_gravity_aligned[0], p_gravity_aligned[1]))
        z_above_floor = float(sensor_height_above_floor_m + p_gravity_aligned[2])

        det.estimated_depth_m = horiz_dist
        det.estimated_z_m = z_above_floor

        # Re-evaluate height acceptance if text/semantic check previously passed (or only failed height)
        was_only_height_rej = det.reject_reason is not None and det.reject_reason.startswith("height_out_of_bounds")
        if det.reject_reason is None or was_only_height_rej:
            if min_sign_z_m <= z_above_floor <= max_sign_z_m:
                det.accepted = True
                det.reject_reason = None
                if det.sign_category == "DISTRACTOR":
                    det.sign_category = "ROOM"
            else:
                det.accepted = False
                det.sign_category = "DISTRACTOR"
                det.reject_reason = (
                    f"height_out_of_bounds(z={z_above_floor:.2f}m not in "
                    f"[{min_sign_z_m:.2f},{max_sign_z_m:.2f}])"
                )

    return frame_result
