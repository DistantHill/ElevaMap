#!/usr/bin/env python3
"""Process-Level Odin1 + FAST-LIO2 Multi-Floor Submap Manager & SPRT Deferred Binder.

Supports two live odometry/mapping backends on Jetson Orin Nano Super (ROS 2 Humble):
  1. `--odom-source fastlio2` (default):
     - Spawns `fastlio_mapping` (`odin1.yaml`) directly in an isolated session (`start_new_session=True`)
       with per-submap `-p pcd_save.file_path:=.../submap_XX.pcd`.
     - Sends `SIGINT` BEFORE elevator acceleration (sealed stationary cabin) so `fastlio_mapping`
       flushes a clean `.pcd` chunk with zero elevator `b_a` bias pollution and records an atomic
       `submap_manifest.json`.
     - Respawns on elevator stop with stationary gravity alignment hold (`gravity_init_hold_s=3.0`).
  2. `--odom-source odin1_internal`:
     - Passively subscribes to Odin1's built-in `/odin1/odometry` and `/odin1/cloud_slam` without
       spawning `fastlio_mapping`, while still running elevator enclosure detection, monotonic
       gyro yaw tracking, `RapidOCR` + 3D height projection, and SPRT deferred floor binding.

Safety & Odin1-specific guarantees:
  - Pure Python `struct`/`np.frombuffer` + `cv2.imdecode` parsing for `CompressedImage` and
    19-byte packed `/odin1/cloud_raw` (ZERO `cv_bridge` ABI coupling!).
  - Strict monotonic header timestamps (`msg.header.stamp.sec + nanosec * 1e-9`) for ALL `dt`
    integrations and event durations — NEVER mixes `time.time()` with Odin1 boot timestamps.
  - Zero Go2 motion commands published (strictly read-only perception & SLAM supervision).
  - Runs `RapidOCR` ONLY while `binding_state == PENDING` (or initial 1F baseline collection),
    putting OCR into 0% CPU/GPU `SLEEP` once `locked_floor` is committed (`>= 2` independent
    signs separated by `>= 0.45 m` AND `max P(F) >= 0.90`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from floor_reasoner.elevator_door_detector import (  # noqa: E402
    ElevatorStickerClassifier,
    SlidingDoorEnterDetector,
    quat_xyzw_to_rot,
)
from floor_reasoner.elevator_vz_fsm import VzVarianceElevatorFSM  # noqa: E402
from floor_reasoner.odin1_calib_loader import (  # noqa: E402
    Odin1Calibration,
    Odin1Undistorter,
    load_odin1_calibration,
    parse_odin1_cloud_raw,
    refine_detections_with_odin1_3d,
    stamp_to_sec,
)
from floor_reasoner.sprt_floor_reasoner import SPRTFloorReasoner  # noqa: E402
from floor_reasoner.visual_sign_spotter import VisualSignSpotter  # noqa: E402


def quat_to_rpy(qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float, float]:
    sinr = 2.0 * (qw * qx + qy * qz)
    cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr, cosr)
    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


def yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def compute_cabin_enclosure(
    xyz: np.ndarray,
    close_dist_m: float = 2.55,
    close_ratio_enter: float = 0.93,
    p95_enter_m: float = 2.38,
    close_ratio_exit: float = 0.84,
    p95_exit_m: float = 2.85,
    currently_in_cabin: bool = False,
) -> Dict[str, Any]:
    """Compute elevator cabin enclosure metrics from parsed Odin1 `cloud_raw` XYZ points."""
    if xyz.shape[0] < 60:
        return {
            "valid_points": int(xyz.shape[0]),
            "close_ratio": 0.0,
            "p95_range_m": 10.0,
            "in_cabin": currently_in_cabin,
            "transition": None,
        }
    r = np.sqrt(np.sum(xyz.astype(np.float64) ** 2, axis=1))
    valid = r > 0.25
    n_valid = int(np.sum(valid))
    if n_valid < 60:
        return {
            "valid_points": n_valid,
            "close_ratio": 0.0,
            "p95_range_m": 10.0,
            "in_cabin": currently_in_cabin,
            "transition": None,
        }
    rv = r[valid]
    close_ratio = float(np.mean(rv <= close_dist_m))
    p95 = float(np.percentile(rv, 95))
    in_cabin = currently_in_cabin
    transition = None
    if not currently_in_cabin and close_ratio > close_ratio_enter and p95 < p95_enter_m:
        in_cabin = True
        transition = "ENTERED"
    elif currently_in_cabin and (close_ratio < close_ratio_exit or p95 > p95_exit_m):
        in_cabin = False
        transition = "EXITED"
    return {
        "valid_points": n_valid,
        "close_ratio": close_ratio,
        "p95_range_m": p95,
        "in_cabin": in_cabin,
        "raw_candidate": bool(close_ratio > close_ratio_enter and p95 < p95_enter_m),
        "transition": transition,
    }


class CabinEnclosureGate:
    """Stateful LiDAR cabin enclosure detector with monotonic entry hold hysteresis."""

    def __init__(
        self,
        close_dist_m: float = 2.55,
        close_ratio_enter: float = 0.93,
        p95_enter_m: float = 2.38,
        close_ratio_exit: float = 0.84,
        p95_exit_m: float = 2.85,
        hold_enter_s: float = 3.0,
    ) -> None:
        self.close_dist_m = float(close_dist_m)
        self.close_ratio_enter = float(close_ratio_enter)
        self.p95_enter_m = float(p95_enter_m)
        self.close_ratio_exit = float(close_ratio_exit)
        self.p95_exit_m = float(p95_exit_m)
        self.hold_enter_s = float(hold_enter_s)
        self.in_cabin: bool = False
        self._enter_since_s: Optional[float] = None
        self.hold_elapsed_s: float = 0.0
        self.raw_candidate: bool = False
        self.rejected_short_spikes: int = 0

    def update(self, xyz: np.ndarray, stamp_s: float) -> Dict[str, Any]:
        raw = compute_cabin_enclosure(
            xyz,
            close_dist_m=self.close_dist_m,
            close_ratio_enter=self.close_ratio_enter,
            p95_enter_m=self.p95_enter_m,
            close_ratio_exit=self.close_ratio_exit,
            p95_exit_m=self.p95_exit_m,
            currently_in_cabin=False,
        )
        raw_cand = bool(raw["raw_candidate"])
        self.raw_candidate = raw_cand
        transition = None

        if not self.in_cabin:
            if raw_cand:
                if self._enter_since_s is None:
                    self._enter_since_s = float(stamp_s)
                self.hold_elapsed_s = max(0.0, float(stamp_s) - self._enter_since_s)
                if self.hold_elapsed_s >= self.hold_enter_s:
                    self.in_cabin = True
                    transition = "ENTERED"
            else:
                if self._enter_since_s is not None and self.hold_elapsed_s > 0.0:
                    self.rejected_short_spikes += 1
                self._enter_since_s = None
                self.hold_elapsed_s = 0.0
        else:
            if raw["valid_points"] >= 60 and (
                raw["close_ratio"] < self.close_ratio_exit or raw["p95_range_m"] > self.p95_exit_m
            ):
                self.in_cabin = False
                transition = "EXITED"
                self._enter_since_s = None
                self.hold_elapsed_s = 0.0

        return {
            "valid_points": raw["valid_points"],
            "close_ratio": raw["close_ratio"],
            "p95_range_m": raw["p95_range_m"],
            "raw_candidate": raw_cand,
            "hold_elapsed_s": round(self.hold_elapsed_s, 3),
            "enter_started_s": self._enter_since_s,
            "in_cabin": self.in_cabin,
            "transition": transition,
        }


class StairTransitTracker:
    """Rolling odom-Z stair climb tracker immune to slow flat-corridor gravity tilt.

    Uses a 2.0 s vertical-velocity window (`|vz| > climb_vz_enter_m_s`, default 0.12 m/s,
    well above Bag-1 flat-loop tilt max |vz|=0.073 m/s and well below Bag-2 stair |vz|=0.21-0.23 m/s).
    Accumulates `effective_floor_z` only during active vertical climb/descent so flat walking
    with ~4 deg initial gravity tilt does not falsely reset a locked floor.
    """

    def __init__(
        self,
        climb_vz_enter: float = 0.12,
        climb_vz_exit: float = 0.08,
        plateau_hold_s: float = 1.5,
        floor_delta_m: float = 2.2,
    ) -> None:
        self.climb_vz_enter = float(climb_vz_enter)
        self.climb_vz_exit = float(climb_vz_exit)
        self.plateau_hold_s = float(plateau_hold_s)
        self.floor_delta_m = float(floor_delta_m)
        self._win: deque = deque(maxlen=80)
        self._last_stamp_s: Optional[float] = None
        self._last_z: Optional[float] = None
        self.effective_floor_z: float = 0.0
        self.floor_anchor_z: float = 0.0
        self.vz_m_s: float = 0.0
        self.in_stair_transit: bool = False
        self._level_since_s: Optional[float] = None

    def reset_anchor(self, z_m: Optional[float] = None) -> None:
        if z_m is not None:
            self.effective_floor_z = float(z_m)
        self.floor_anchor_z = self.effective_floor_z
        self.in_stair_transit = False
        self._level_since_s = None

    def update(self, stamp_s: float, z_m: float) -> Dict[str, Any]:
        ts = float(stamp_s)
        z = float(z_m)
        if self._last_stamp_s is None or self._last_z is None:
            self._last_stamp_s = ts
            self._last_z = z
            self._win.append((ts, z))
            return {
                "effective_floor_z": self.effective_floor_z,
                "vz_m_s": 0.0,
                "in_stair_transit": False,
                "plateau_transition": None,
            }

        dt = ts - self._last_stamp_s
        dz_step = z - self._last_z
        self._last_stamp_s = ts
        self._last_z = z
        if dt <= 0.0 or dt > 1.0:
            self._win.clear()
            self._win.append((ts, z))
            return {
                "effective_floor_z": self.effective_floor_z,
                "vz_m_s": self.vz_m_s,
                "in_stair_transit": self.in_stair_transit,
                "plateau_transition": None,
            }

        self._win.append((ts, z))
        while len(self._win) > 2 and (ts - self._win[0][0]) > 2.2:
            self._win.popleft()
        win_dt = ts - self._win[0][0]
        if win_dt >= 0.8:
            self.vz_m_s = (z - self._win[0][1]) / win_dt
        else:
            self.vz_m_s = dz_step / max(dt, 1e-3)

        # Accumulate tilt-free elevation during active climb/descent
        active_climb = abs(self.vz_m_s) >= (
            self.climb_vz_exit if self.in_stair_transit else self.climb_vz_enter
        )
        if active_climb:
            self.effective_floor_z += dz_step
            self.in_stair_transit = True
            self._level_since_s = None
        else:
            if abs(self.vz_m_s) < self.climb_vz_exit:
                if self._level_since_s is None:
                    self._level_since_s = ts
            else:
                self._level_since_s = None

        plateau_ev = None
        if self.in_stair_transit:
            level_dur = (ts - self._level_since_s) if self._level_since_s is not None else 0.0
            if level_dur >= self.plateau_hold_s:
                dz_anchor = self.effective_floor_z - self.floor_anchor_z
                if abs(dz_anchor) >= self.floor_delta_m:
                    plateau_ev = {
                        "stamp_s": ts,
                        "from_eff_z_m": round(self.floor_anchor_z, 3),
                        "to_eff_z_m": round(self.effective_floor_z, 3),
                        "dz_m": round(dz_anchor, 3),
                        "dir": "UP" if dz_anchor > 0 else "DOWN",
                    }
                    self.floor_anchor_z = self.effective_floor_z
                self.in_stair_transit = False
                self._level_since_s = None

        return {
            "effective_floor_z": self.effective_floor_z,
            "vz_m_s": self.vz_m_s,
            "in_stair_transit": self.in_stair_transit,
            "plateau_transition": plateau_ev,
        }


class MonotonicElevatorTracker:
    """Pitch-invariant IMU elevator state tracker driven strictly by message header stamps."""

    def __init__(self, still_hold_s: float = 0.40, accel_thresh: float = 0.13) -> None:
        self.still_hold_s = float(still_hold_s)
        self.accel_thresh = float(accel_thresh)
        self.a_win: deque = deque(maxlen=40)
        self.g_vec: Optional[np.ndarray] = None
        self.g_hat: Optional[np.ndarray] = None
        self.az_lpf: float = 0.0
        self.latest_omega_norm: float = 0.0
        self.last_stamp_s: Optional[float] = None
        self.still_since_s: Optional[float] = None
        self.active_since_s: Optional[float] = None
        self.quiet_since_s: Optional[float] = None
        self.integrating_ride_yaw: bool = False
        self.ride_dyaw_rad: float = 0.0
        self.move_az_buf: List[Tuple[float, float]] = []
        self.last_elevator_dir: Optional[str] = None
        self.last_ride_duration_s: float = 0.0
        self.last_zupt_dz_m: float = 0.0
        self.last_dt_s: float = 0.0
        self.samples_processed: int = 0

    def update(
        self,
        stamp_s: float,
        accel_xyz: np.ndarray,
        gyro_xyz: np.ndarray,
        state: str,
        in_closed_cabin: bool,
        cabin_rearmed: bool,
    ) -> Optional[Dict[str, Any]]:
        """Process one IMU sample using strictly monotonic `stamp_s` (NEVER wall clock!).

        Returns an event dict (`CABIN_STATIONARY`, `ELEVATOR_MOVING`, `ELEVATOR_STOPPED`)
        when a lifecycle transition fires, else `None`.
        """
        self.samples_processed += 1
        if self.last_stamp_s is None:
            self.last_stamp_s = float(stamp_s)
            return None
        dt = float(stamp_s) - self.last_stamp_s
        self.last_stamp_s = float(stamp_s)
        if dt <= 0.0 or dt > 0.25:
            return None
        self.last_dt_s = dt

        a = np.asarray(accel_xyz, dtype=np.float64)
        w = np.asarray(gyro_xyz, dtype=np.float64)
        w_norm = float(np.linalg.norm(w))
        a_norm = float(np.linalg.norm(a))
        if not (math.isfinite(w_norm) and math.isfinite(a_norm)):
            return None
        self.latest_omega_norm = w_norm
        self.a_win.append(a)

        a_std = (
            float(np.std(np.linalg.norm(np.asarray(self.a_win), axis=1)))
            if len(self.a_win) >= 15
            else 1.0
        )
        is_still = (w_norm < 0.12) and (a_std < 0.15) and (abs(a_norm - 9.81) < 0.30)

        if state != "ELEVATOR_MOVING" and is_still and len(self.a_win) >= 20:
            g_cur = np.median(np.asarray(self.a_win), axis=0)
            self.g_vec = g_cur if self.g_vec is None else (0.95 * self.g_vec + 0.05 * g_cur)
            self.g_hat = self.g_vec / np.linalg.norm(self.g_vec)

        if self.g_hat is None or self.g_vec is None:
            return None

        if self.integrating_ride_yaw:
            omega_up = float(np.dot(w, self.g_hat))
            self.ride_dyaw_rad = wrap_pi(self.ride_dyaw_rad + omega_up * dt)

        az_dyn = float(np.dot(a - self.g_vec, self.g_hat))
        alpha = min(1.0, dt / 0.12)
        self.az_lpf = (1.0 - alpha) * self.az_lpf + alpha * az_dyn

        if state == "ACTIVE_MAPPING":
            if in_closed_cabin and cabin_rearmed and is_still:
                if self.still_since_s is None:
                    self.still_since_s = stamp_s
                elif (stamp_s - self.still_since_s) >= self.still_hold_s:
                    self.g_vec = np.median(np.asarray(self.a_win), axis=0)
                    self.g_hat = self.g_vec / np.linalg.norm(self.g_vec)
                    self.az_lpf = 0.0
                    self.ride_dyaw_rad = 0.0
                    self.integrating_ride_yaw = True
                    self.active_since_s = None
                    return {"event": "CABIN_STATIONARY", "stamp_s": stamp_s}
            else:
                self.still_since_s = None

        elif state == "CABIN_STOPPED_LIVO":
            if abs(self.az_lpf) > self.accel_thresh and w_norm < 0.30:
                if self.active_since_s is None:
                    self.active_since_s = stamp_s
                elif (stamp_s - self.active_since_s) > 0.14:
                    self.last_elevator_dir = "UP" if self.az_lpf > 0.0 else "DOWN"
                    self.move_az_buf = [(stamp_s - 0.14, 0.0), (stamp_s, az_dyn)]
                    self._live_vz_est = 0.5 * az_dyn * 0.14
                    self.quiet_since_s = None
                    return {
                        "event": "ELEVATOR_MOVING",
                        "dir": self.last_elevator_dir,
                        "az_lpf": self.az_lpf,
                        "stamp_s": stamp_s,
                    }
            else:
                self.active_since_s = None

        elif state == "ELEVATOR_MOVING":
            self.move_az_buf.append((stamp_s, az_dyn))
            # Estimate signed vertical velocity from accumulated dynamic acceleration so
            # constant-speed cruise (a_z ≈ 0, v_z != 0) does NOT falsely trigger ELEVATOR_STOPPED!
            if len(self.move_az_buf) >= 2:
                prev_t, prev_az = self.move_az_buf[-2]
                seg_dt = max(0.0, stamp_s - prev_t)
                if seg_dt < 0.25:
                    self._live_vz_est = getattr(self, "_live_vz_est", 0.0) + 0.5 * (prev_az + az_dyn) * seg_dt
            else:
                self._live_vz_est = 0.0
            quiet_accel = abs(self.az_lpf) < 0.06 and w_norm < 0.14
            quiet_vel = abs(getattr(self, "_live_vz_est", 0.0)) < 0.15
            if quiet_accel and quiet_vel:
                if self.quiet_since_s is None:
                    self.quiet_since_s = stamp_s
                elif (stamp_s - self.quiet_since_s) > 0.75:
                    self._live_vz_est = 0.0
                    return self._finalize_ride(stamp_s)
            elif quiet_accel:
                # Fallback if cruise lasts > 2.2s with persistent bias drift (real elevators decelerate within ~10s,
                # whereas stationary IMU after stop has tiny vel drift)
                if self.quiet_since_s is None:
                    self.quiet_since_s = stamp_s
                elif (stamp_s - self.quiet_since_s) > 2.50:
                    self._live_vz_est = 0.0
                    return self._finalize_ride(stamp_s)
            else:
                self.quiet_since_s = None

        return None

    def _finalize_ride(self, stamp_s: float) -> Dict[str, Any]:
        t_tot = 0.0
        dz_est = 0.0
        if len(self.move_az_buf) >= 20:
            ts = np.array([p[0] for p in self.move_az_buf], dtype=np.float64)
            azs = np.array([p[1] for p in self.move_az_buf], dtype=np.float64)
            dts = np.diff(ts)
            t_tot = float(ts[-1] - ts[0])
            if t_tot > 1.0:
                v_raw = np.zeros_like(ts)
                v_raw[1:] = np.cumsum(0.5 * (azs[:-1] + azs[1:]) * dts)
                bias_corr = v_raw[-1] / t_tot
                v_zupt = v_raw - bias_corr * (ts - ts[0])
                dz_est = float(np.sum(0.5 * (v_zupt[:-1] + v_zupt[1:]) * dts))
                if abs(float(np.mean(v_zupt))) > 0.02:
                    self.last_elevator_dir = "UP" if float(np.mean(v_zupt)) > 0.0 else "DOWN"
        self.move_az_buf = []
        self.last_ride_duration_s = round(t_tot, 3)
        self.last_zupt_dz_m = round(dz_est, 3)
        self.integrating_ride_yaw = False
        return {
            "event": "ELEVATOR_STOPPED",
            "dir": self.last_elevator_dir,
            "ride_duration_s": self.last_ride_duration_s,
            "zupt_dz_m": self.last_zupt_dz_m,
            "ride_dyaw_rad": self.ride_dyaw_rad,
            "stamp_s": stamp_s,
        }


def write_submap_manifest(manifest_path: Path, entries: List[Dict[str, Any]], metadata: Dict[str, Any]) -> None:
    """Atomically write submap_manifest.json via temp-file + os.replace."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "updated_wall_time": round(time.time(), 3),
        "metadata": metadata,
        "submaps": entries,
    }
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def count_pcd_points(pcd_path: Path) -> int:
    """Fast header-only PCD point counter (no full cloud load)."""
    if not pcd_path.is_file():
        return 0
    try:
        with pcd_path.open("rb") as fh:
            for _ in range(32):
                line = fh.readline()
                if not line:
                    break
                text = line.decode("ascii", errors="ignore").strip()
                if text.startswith("POINTS "):
                    return int(text.split()[1])
                if text.startswith("DATA "):
                    break
    except Exception:
        return 0
    return 0


class AsyncOCRWorker:
    """Bounded 1-slot latest-frame-wins daemon background worker for RapidOCR + 3D height gating.

    Guarantees:
      - `submit(...)` never blocks `rclpy.spin` (pure single-slot overwrite under lock).
      - When sleeping (no active frames submitted, e.g. `binding_state == LOCKED` or inside
        moving elevator), worker blocks on `threading.Event.wait()` with 0% CPU/GPU polling.
      - Clean deterministic `stop()` wakes & joins the daemon thread.
    """

    def __init__(
        self,
        process_fn: Any,
        on_result: Any,
    ) -> None:
        self._process_fn = process_fn
        self._on_result = on_result
        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_job: Optional[Dict[str, Any]] = None
        self.submitted_count: int = 0
        self.dropped_count: int = 0
        self.processed_count: int = 0
        self.busy: bool = False
        self.thread = threading.Thread(
            target=self._run_loop, name="async_ocr_worker", daemon=True
        )
        self.thread.start()

    def submit(self, job: Dict[str, Any]) -> bool:
        """Non-blocking latest-frame-wins enqueue. Returns True if an older pending job was replaced."""
        if self._stop_event.is_set():
            return False
        replaced = False
        with self._lock:
            self.submitted_count += 1
            if self._pending_job is not None:
                self.dropped_count += 1
                replaced = True
            self._pending_job = job
            self._wake_event.set()
        return replaced

    def clear_pending(self) -> None:
        """Drop any queued stale frame immediately (e.g. upon floor lock or cabin entry)."""
        with self._lock:
            if self._pending_job is not None:
                self.dropped_count += 1
                self._pending_job = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            # Block cleanly with zero polling while idle / LOCKED
            self._wake_event.wait()
            if self._stop_event.is_set():
                break
            with self._lock:
                job = self._pending_job
                self._pending_job = None
                if self._pending_job is None:
                    self._wake_event.clear()
            if job is None:
                continue
            self.busy = True
            try:
                result = self._process_fn(job)
                self.processed_count += 1
                if not self._stop_event.is_set() and self._on_result is not None:
                    self._on_result(job, result)
            except Exception as exc:
                if self._on_result is not None:
                    self._on_result(job, {"error": repr(exc)})
            finally:
                self.busy = False

    def stop(self, timeout_s: float = 3.0) -> None:
        self._stop_event.set()
        self.clear_pending()
        self._wake_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=timeout_s)


def run_ros2_manager(args: argparse.Namespace) -> int:
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage, Image, Imu, PointCloud2
    from std_msgs.msg import String

    class Odin1FloorSubmapManager(Node):
        def __init__(self) -> None:
            super().__init__("odin1_floor_submap_manager")
            self.odom_source: str = args.odom_source
            self.fastlio_binary: str = args.fastlio_binary
            self.fastlio_config: str = args.fastlio_config
            self.maps_dir: Path = Path(args.maps_dir)
            self.maps_dir.mkdir(parents=True, exist_ok=True)
            self.manifest_path: Path = self.maps_dir / "submap_manifest.json"
            self.floor_height_m: float = float(args.floor_height_m)
            self.initial_floor: int = int(args.initial_floor)
            self.gravity_init_hold_s: float = float(args.gravity_init_hold_s)
            self.sensor_height_m: float = float(args.sensor_height_m)
            self.ocr_period_s: float = 1.0 / max(0.2, float(args.ocr_hz))
            self.use_undistorted_topic: bool = bool(args.use_undistorted_topic)
            self.max_runtime_s: float = float(args.max_runtime_s)
            self.start_wall = time.monotonic()

            # Load authoritative Odin1 calibration & FishPoly undistorter
            self.calib: Odin1Calibration = load_odin1_calibration(args.calib_yaml or None)
            self.undistorter = Odin1Undistorter(
                calib=self.calib,
                out_width=int(args.ocr_width),
                out_height=int(args.ocr_height),
                sensor_height_m=self.sensor_height_m,
            )
            self.spotter = VisualSignSpotter(
                camera=self.undistorter.pinhole_camera,
                min_sign_z_m=1.10,
                max_sign_z_m=2.35,
                max_angular_vel_rad_s=0.35,
                min_laplacian_var=12.0,
                max_room_number=int(args.max_room),
                min_char_height_px=8.0,
            )
            self.reasoner = SPRTFloorReasoner(
                min_floor=int(args.min_floor),
                max_floor=int(args.max_floor),
                max_room=int(args.max_room),
                lock_posterior_thresh=0.90,
                min_independent_signs=2,
                min_sign_displacement_m=0.45,
            )
            if args.start_pending:
                self.binding_state = "PENDING"
                self.current_floor: Optional[int] = None
                self.prev_locked_floor: Optional[int] = self.initial_floor
                self.reasoner.reset(f_prev=self.initial_floor, elevator_dir=None)
                self.ocr_sleeping = False
            else:
                self.binding_state = "LOCKED"
                self.current_floor = self.initial_floor
                self.prev_locked_floor = self.initial_floor
                self.ocr_sleeping = False

            self.floor_text_memory: Dict[int, List[str]] = {self.initial_floor: []}
            self.lifecycle_state = "ACTIVE_MAPPING"
            self.submap_index = 0
            self.submap_entries: List[Dict[str, Any]] = []
            self.active_pcd_path: Optional[Path] = None
            self.active_submap_start_stamp_s: Optional[float] = None
            self.fastlio_proc: Optional[subprocess.Popen] = None
            self.fastlio_log_fp: Optional[Any] = None

            self.in_closed_cabin = False
            self.cabin_rearmed_after_exit = True
            self.cabin_close_ratio = 0.0
            self.cabin_p95_range_m = 10.0
            self.cabin_raw_candidate = False
            self.cabin_hold_elapsed_s = 0.0
            self.cabin_gate = CabinEnclosureGate(hold_enter_s=float(args.cabin_hold_s))
            self.elevator_imu_mode = str(args.elevator_imu_mode)
            self.vz_fsm = VzVarianceElevatorFSM(enable_lpf=True, tau_lpf_s=0.16)
            self.enable_l2_door = bool(args.enable_l2_door)
            self.enable_l3_sticker_ocr = bool(args.enable_l3_sticker_ocr)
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
            self._elev_cut_done_this_cabin: bool = False
            self._active_elev_confirm_ev: Optional[Dict[str, Any]] = None
            self._l2_hit_in_cabin: Optional[Dict[str, Any]] = None
            self._l3_hit_in_cabin: Optional[Dict[str, Any]] = None
            self._l3_shots_in_cabin: int = 0
            self._l3_last_shot_s: float = 0.0
            self._latest_comp_bytes: Optional[bytes] = None
            self._latest_comp_stamp_s: Optional[float] = None
            self._latest_undist_bgr: Optional[np.ndarray] = None
            self.stair_tracker = StairTransitTracker(floor_delta_m=2.2)
            self.floor_zone_transitions: List[Dict[str, Any]] = []
            self.stale_gen_dropped: int = 0
            self.imu_tracker = MonotonicElevatorTracker()
            self.init_hold_start_wall: Optional[float] = None

            self.latest_cloud_xyz: Optional[np.ndarray] = None
            self.latest_cloud_stamp_s: Optional[float] = None
            self.latest_odom_stamp_s: Optional[float] = None
            self.latest_odom_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
            self.latest_odom_quat: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
            self.latest_odom_yaw: float = 0.0
            self.handover_yaw: float = 0.0
            self.odom_count: int = 0
            self.cloud_raw_count: int = 0
            self.imu_count: int = 0
            self.img_count: int = 0
            self.ocr_runs: int = 0
            self.ocr_latencies_ms: List[float] = []
            self.last_ocr_submit_wall: float = 0.0
            self.last_img_enq_ms: float = 0.0
            self.img_enq_max_ms: float = 0.0
            self.latest_img_stamp_s: Optional[float] = None
            self.latest_spot_summary: Optional[Dict[str, Any]] = None
            self._state_lock = threading.Lock()
            self._hud_pub_lock = threading.Lock()
            self.calib_cov_updated: bool = False
            self.cloud_raw_min_offset_s: Optional[float] = None
            self.cloud_raw_max_offset_s: Optional[float] = None
            self.cloud_raw_valid_pts: int = 0
            self.ocr_worker = AsyncOCRWorker(
                process_fn=self._worker_process_ocr,
                on_result=self._worker_on_ocr_result,
            )

            # Dual QoS compatibility: Odin1 driver publishes RELIABLE; ros2 bag play also matches RELIABLE
            rel_qos = QoSProfile(
                depth=5,
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
            )
            be_qos = QoSProfile(
                depth=5,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
            )
            imu_qos = QoSProfile(
                depth=400,
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
            )

            self.pub_status = self.create_publisher(String, "/floor_slam/status_json", 10)
            self.pub_hud_comp = self.create_publisher(CompressedImage, "/floor_slam/hud/compressed", 3)

            self.create_subscription(PointCloud2, "/odin1/cloud_raw", self.cb_cloud_raw, rel_qos)
            self.create_subscription(Imu, "/odin1/imu", self.cb_imu, imu_qos)
            if self.use_undistorted_topic:
                self.create_subscription(Image, "/odin1/image/undistorted", self.cb_image_undist, rel_qos)
            else:
                self.create_subscription(CompressedImage, "/odin1/image/compressed", self.cb_image_comp, rel_qos)

            odom_topic = "/Odometry" if self.odom_source == "fastlio2" else "/odin1/odometry"
            self.odom_topic = odom_topic
            self.create_subscription(Odometry, odom_topic, self.cb_odom, rel_qos)
            if self.odom_source == "fastlio2":
                # Subscribe to /odin1/wiwc (dynamic T_il + T_cl from driver) and /odin1/odometry
                self.create_subscription(Odometry, "/odin1/wiwc", self.cb_odin1_ext_only, be_qos)
                self.create_subscription(Odometry, "/odin1/odometry", self.cb_odin1_ext_only, be_qos)

            self.create_timer(0.50, self.on_status_timer)

            if self.odom_source == "fastlio2":
                self._spawn_fastlio_submap()

            self.get_logger().info(
                f"[ODIN1-FLOOR-MGR] Started (odom_source={self.odom_source}, odom_topic={self.odom_topic}, "
                f"calib={self.calib.calib_path}, ocr={self.undistorter.out_width}x{self.undistorter.out_height} "
                f"@ {1.0/self.ocr_period_s:.1f}Hz, binding={self.binding_state})"
            )

        def _spawn_fastlio_submap(self) -> None:
            self._stop_fastlio_submap(reason="respawn_cleanup")
            self.submap_index += 1
            pcd_path = self.maps_dir / f"submap_{self.submap_index:02d}.pcd"
            log_path = self.maps_dir / f"fastlio_submap_{self.submap_index:02d}.log"
            cmd = [
                self.fastlio_binary,
                "--ros-args",
                "--params-file",
                self.fastlio_config,
                "-p",
                f"pcd_save.file_path:={str(pcd_path)}",
            ]
            self.fastlio_log_fp = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(
                cmd,
                stdout=self.fastlio_log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            time.sleep(0.35)
            if proc.poll() is not None:
                raise RuntimeError(
                    f"Fail-closed: fastlio_mapping exited early (rc={proc.returncode}), check {log_path}"
                )
            child_pgid = os.getpgid(proc.pid)
            assert child_pgid != os.getpgrp(), "Child PGID must be isolated from manager PGID!"

            self.fastlio_proc = proc
            self.active_pcd_path = pcd_path
            self.active_submap_start_stamp_s = self.imu_tracker.last_stamp_s
            self.stair_tracker.reset_anchor(0.0)
            self.get_logger().info(
                f"[ODIN1-FLOOR-MGR] Spawned fastlio_mapping submap #{self.submap_index} "
                f"(PID={proc.pid}, PGID={child_pgid}, pcd={pcd_path})"
            )

        def _stop_fastlio_submap(self, reason: str) -> None:
            if self.fastlio_proc is None:
                return
            proc = self.fastlio_proc
            pid = proc.pid
            t_stop_start = time.monotonic()
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(pid), signal.SIGINT)
                except ProcessLookupError:
                    pass
                while proc.poll() is None and (time.monotonic() - t_stop_start) < 6.0:
                    time.sleep(0.08)
                if proc.poll() is None:
                    try:
                        os.killpg(os.getpgid(pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    time.sleep(0.4)
            rc = proc.poll()
            if self.fastlio_log_fp is not None:
                try:
                    self.fastlio_log_fp.close()
                except Exception:
                    pass
                self.fastlio_log_fp = None

            pcd_path = self.active_pcd_path
            pcd_pts = count_pcd_points(pcd_path) if pcd_path is not None else 0
            pcd_bytes = pcd_path.stat().st_size if (pcd_path is not None and pcd_path.is_file()) else 0
            floor_num = self.current_floor
            z_floor_m = (
                round((floor_num - 1) * self.floor_height_m, 3) if floor_num is not None else None
            )
            entry = {
                "submap_index": self.submap_index,
                "pid": pid,
                "reason": reason,
                "returncode": rc,
                "pcd_path": str(pcd_path) if pcd_path is not None else None,
                "pcd_points": pcd_pts,
                "pcd_bytes": pcd_bytes,
                "floor_label": floor_num,
                "binding_state": self.binding_state,
                "z_floor_m": z_floor_m,
                "start_stamp_s": self.active_submap_start_stamp_s,
                "end_stamp_s": self.imu_tracker.last_stamp_s,
                "handover_yaw_deg": round(math.degrees(self.latest_odom_yaw), 3),
                "wall_time": round(time.time(), 3),
                "stop_flush_ms": round((time.monotonic() - t_stop_start) * 1000.0, 1),
            }
            self.submap_entries.append(entry)
            write_submap_manifest(
                self.manifest_path,
                self.submap_entries,
                metadata={
                    "odom_source": self.odom_source,
                    "odom_topic": self.odom_topic,
                    "calib_path": self.calib.calib_path,
                    "floor_height_m": self.floor_height_m,
                    "fastlio_config": self.fastlio_config if self.odom_source == "fastlio2" else None,
                    "floor_zone_transitions": self.floor_zone_transitions,
                    "elevator_confirm_events": self.elevator_confirm_events,
                },
            )
            self.get_logger().info(
                f"[ODIN1-FLOOR-MGR] Stopped submap #{self.submap_index} (PID={pid}, rc={rc}, "
                f"reason={reason}, pcd_pts={pcd_pts}, bytes={pcd_bytes}, flush={entry['stop_flush_ms']}ms)"
            )
            self.fastlio_proc = None

        def _execute_l2l3_elevator_cut(
            self,
            stamp_s: float,
            trigger: str,
            l2_info: Optional[Dict[str, Any]] = None,
            l3_info: Optional[Dict[str, Any]] = None,
        ) -> None:
            """Reversible pre-acceleration submap cut confirmed by L2 door and/or L3 sticker."""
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
                self._active_elev_confirm_ev = ev
                self._elev_cut_done_this_cabin = True

            self.get_logger().info(
                f"[ODIN1-FLOOR-MGR] >>> ELEVATOR_CONFIRMED trigger={ev['trigger']} "
                f"stamp={stamp_s:.2f}s dR={ev['delta_r_m']} stab={ev['static_stab_m']} "
                f"matched={ev['matched_texts']}"
            )
            if self.lifecycle_state == "ACTIVE_MAPPING":
                self.prev_locked_floor = self.current_floor
                self.handover_yaw = self.latest_odom_yaw
                self.imu_tracker.ride_dyaw_rad = 0.0
                self.imu_tracker.integrating_ride_yaw = True
                self.imu_tracker.active_since_s = None
                if self.odom_source == "fastlio2":
                    self._stop_fastlio_submap(reason=f"elevator_{trigger.lower()}_pre_accel")
                self.lifecycle_state = "CABIN_STOPPED_LIVO"

        def _submit_l3_sticker_job(self, stamp_s: float) -> None:
            if not self.enable_l3_sticker_ocr:
                return
            if self._l3_shots_in_cabin >= 3:
                return
            if self._latest_comp_bytes is None and self._latest_undist_bgr is None:
                return
            self._l3_shots_in_cabin += 1
            self._l3_last_shot_s = float(stamp_s)
            job = {
                "mode": "l3_sticker",
                "compressed_bytes": self._latest_comp_bytes,
                "undist_bgr": None if self._latest_undist_bgr is None else self._latest_undist_bgr.copy(),
                "img_stamp_s": float(self._latest_comp_stamp_s or stamp_s),
                "submap_index": self.submap_index,
                "sprt_epoch": self.reasoner.epoch,
            }
            self.ocr_worker.submit(job)

        def cb_cloud_raw(self, msg: PointCloud2) -> None:
            self.cloud_raw_count += 1
            parsed = parse_odin1_cloud_raw(
                data_bytes=bytes(msg.data),
                point_step=int(msg.point_step),
                num_points=int(msg.width * msg.height),
                fields=msg.fields,
                min_confidence=35,
            )
            xyz = parsed["xyz"]
            stamp_s = stamp_to_sec(msg.header.stamp)
            self.latest_cloud_xyz = xyz
            self.latest_cloud_stamp_s = stamp_s
            self.cloud_raw_valid_pts = int(xyz.shape[0])
            ot = parsed["offset_time"]
            if ot.size > 0:
                self.cloud_raw_min_offset_s = float(np.min(ot))
                self.cloud_raw_max_offset_s = float(np.max(ot))

            if self.enable_l2_door and xyz.shape[0] >= 60:
                R_wb = quat_xyzw_to_rot(self.latest_odom_quat)
                xyz_wrel = (R_wb @ xyz[::6].astype(np.float64).T).T
                self.l2_door_detector.update_scan(
                    stamp_s=stamp_s,
                    xyz_world_rel=xyz_wrel,
                    odom_xy=(float(self.latest_odom_xyz[0]), float(self.latest_odom_xyz[1])),
                )

            enc = self.cabin_gate.update(xyz, stamp_s=stamp_s)
            self.cabin_close_ratio = enc["close_ratio"]
            self.cabin_p95_range_m = enc["p95_range_m"]
            self.cabin_raw_candidate = enc["raw_candidate"]
            self.cabin_hold_elapsed_s = enc["hold_elapsed_s"]
            self.in_closed_cabin = enc["in_cabin"]
            if enc["transition"] == "ENTERED":
                self._cabin_enter_open_anchor_s = enc["enter_started_s"]
                self._elev_cut_done_this_cabin = False
                self._active_elev_confirm_ev = None
                self._l2_hit_in_cabin = None
                self._l3_hit_in_cabin = None
                self._l3_shots_in_cabin = 0
                self._l3_last_shot_s = 0.0
                self.get_logger().info(
                    f"[ODIN1-FLOOR-MGR] Cabin ENTERED after hold={enc['hold_elapsed_s']:.2f}s "
                    f"(close_ratio={enc['close_ratio']:.3f}, p95={enc['p95_range_m']:.2f}m)"
                )
                if self.enable_l2_door:
                    l2_res = self.l2_door_detector.evaluate_enter(
                        t_now_s=stamp_s, t_open_anchor_s=self._cabin_enter_open_anchor_s
                    )
                    if l2_res.get("triggered"):
                        self._l2_hit_in_cabin = l2_res
                        self._execute_l2l3_elevator_cut(stamp_s, "L2_enter", l2_info=l2_res)
                # Always fire 1 on-demand L3 shot on cabin entry (even when OCR is sleeping!)
                self._submit_l3_sticker_job(stamp_s)

            elif self.in_closed_cabin and self.lifecycle_state in ("ACTIVE_MAPPING", "CABIN_STOPPED_LIVO"):
                # Retry L2 briefly (door finishes closing within ~2s) and up to 3 L3 shots (1.5s spacing)
                if (
                    self.enable_l2_door
                    and self._l2_hit_in_cabin is None
                    and self._cabin_enter_open_anchor_s is not None
                    and (stamp_s - self._cabin_enter_open_anchor_s) <= 8.0
                ):
                    l2_res = self.l2_door_detector.evaluate_enter(
                        t_now_s=stamp_s, t_open_anchor_s=self._cabin_enter_open_anchor_s
                    )
                    if l2_res.get("triggered"):
                        self._l2_hit_in_cabin = l2_res
                        self._execute_l2l3_elevator_cut(stamp_s, "L2_enter", l2_info=l2_res)
                if (
                    self.enable_l3_sticker_ocr
                    and self._l3_hit_in_cabin is None
                    and self._l3_shots_in_cabin < 3
                    and (stamp_s - self._l3_last_shot_s) >= 1.5
                ):
                    self._submit_l3_sticker_job(stamp_s)

            elif enc["transition"] == "EXITED":
                self.cabin_rearmed_after_exit = True
                if self._active_elev_confirm_ev is not None and self.lifecycle_state == "CABIN_STOPPED_LIVO":
                    self._active_elev_confirm_ev["outcome"] = "doors_reopened_no_ride"
                self._active_elev_confirm_ev = None
                if self.lifecycle_state == "CABIN_STOPPED_LIVO" and self.odom_source == "fastlio2":
                    self.get_logger().info(
                        "[ODIN1-FLOOR-MGR] Cabin EXITED without elevator ride -> resuming FAST-LIO2 submap"
                    )
                    self._spawn_fastlio_submap()
                    self.lifecycle_state = "GRAVITY_INIT_HOLD"
                    self.init_hold_start_wall = time.monotonic()

        def _handle_elevator_moving_event(self, stamp_s: float, ev: Dict[str, Any], source: str) -> None:
            if self.lifecycle_state == "ACTIVE_MAPPING":
                self.prev_locked_floor = self.current_floor
                self.handover_yaw = self.latest_odom_yaw
                if self.odom_source == "fastlio2":
                    self._stop_fastlio_submap(reason=f"elevator_{source}_moving")
            self.lifecycle_state = "ELEVATOR_MOVING"
            self.get_logger().info(
                f"[ODIN1-FLOOR-MGR] >>> ELEVATOR_MOVING ({source}) dir={ev.get('dir')} stamp={stamp_s:.2f}s"
            )

        def _handle_elevator_stopped_event(self, stamp_s: float, ev: Dict[str, Any], source: str) -> None:
            self.handover_yaw = wrap_pi(self.handover_yaw + float(ev.get("ride_dyaw_rad", 0.0)))
            prev_f = self.prev_locked_floor
            prev_texts = self.floor_text_memory.get(prev_f, []) if prev_f is not None else []
            dur_s = float(ev.get("ride_duration_s", 0.0))
            self.reasoner.reset(
                f_prev=prev_f,
                elevator_dir=ev.get("dir"),
                prev_floor_texts=prev_texts,
                ride_duration_s=dur_s if dur_s > 1.0 else None,
                cross_floor_history=self.floor_text_memory,
            )
            self.binding_state = "PENDING"
            self.current_floor = None
            self.ocr_sleeping = False
            self.ocr_worker.clear_pending()
            self.cabin_rearmed_after_exit = False
            self.get_logger().info(
                f"[ODIN1-FLOOR-MGR] >>> ELEVATOR_STOPPED ({source}) dir={ev.get('dir')} "
                f"dz={ev.get('zupt_dz_m')}m dur={dur_s:.2f}s"
            )
            if self.odom_source == "fastlio2":
                self._spawn_fastlio_submap()
                self.lifecycle_state = "GRAVITY_INIT_HOLD"
                self.init_hold_start_wall = time.monotonic()
            else:
                self.lifecycle_state = "ACTIVE_MAPPING"

        def cb_imu(self, msg: Imu) -> None:
            self.imu_count += 1
            stamp_s = stamp_to_sec(msg.header.stamp)
            a = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
            w = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])

            if self.elevator_imu_mode in ("vz_fsm", "hybrid_or"):
                vz_ev = self.vz_fsm.update(
                    stamp_s=stamp_s,
                    accel_xyz=a,
                    gyro_xyz=w,
                    in_cabin=self.in_closed_cabin,
                )
                if self.elevator_imu_mode == "vz_fsm":
                    if vz_ev is not None:
                        if vz_ev["event"] == "ELEVATOR_MOVING":
                            self._handle_elevator_moving_event(stamp_s, vz_ev, "vz_fsm")
                        elif vz_ev["event"] == "ELEVATOR_STOPPED":
                            self._handle_elevator_stopped_event(stamp_s, vz_ev, "vz_fsm")
                    return
                if vz_ev is not None and self.elevator_imu_mode == "hybrid_or":
                    if vz_ev["event"] == "ELEVATOR_MOVING" and self.lifecycle_state != "ELEVATOR_MOVING":
                        self._handle_elevator_moving_event(stamp_s, vz_ev, "vz_fsm")
                        return
                    elif vz_ev["event"] == "ELEVATOR_STOPPED" and self.lifecycle_state == "ELEVATOR_MOVING":
                        self._handle_elevator_stopped_event(stamp_s, vz_ev, "vz_fsm")
                        return

            ev = self.imu_tracker.update(
                stamp_s=stamp_s,
                accel_xyz=a,
                gyro_xyz=w,
                state=self.lifecycle_state,
                in_closed_cabin=self.in_closed_cabin,
                cabin_rearmed=self.cabin_rearmed_after_exit,
            )
            if ev is None:
                return
            kind = ev["event"]
            if kind == "CABIN_STATIONARY":
                self.prev_locked_floor = self.current_floor
                self.handover_yaw = self.latest_odom_yaw
                if self.odom_source == "fastlio2":
                    self._stop_fastlio_submap(reason="in_cabin_stationary_pre_accel")
                self.lifecycle_state = "CABIN_STOPPED_LIVO"
                self.get_logger().info(f"[ODIN1-FLOOR-MGR] Cabin sealed & stationary @ stamp={stamp_s:.3f}s")
            elif kind == "ELEVATOR_MOVING":
                self._handle_elevator_moving_event(stamp_s, ev, "legacy_astd")
            elif kind == "ELEVATOR_STOPPED":
                self._handle_elevator_stopped_event(stamp_s, ev, "legacy_astd")

        def cb_odin1_ext_only(self, msg: Odometry) -> None:
            if not self.calib_cov_updated:
                self.calib_cov_updated = self.calib.update_extrinsics_from_odom_covariance(
                    pose_cov=msg.pose.covariance, twist_cov=msg.twist.covariance
                )

        def cb_odom(self, msg: Odometry) -> None:
            self.odom_count += 1
            stamp_s = stamp_to_sec(msg.header.stamp)
            self.latest_odom_stamp_s = stamp_s
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            self.latest_odom_xyz = (float(p.x), float(p.y), float(p.z))
            self.latest_odom_quat = (float(q.x), float(q.y), float(q.z), float(q.w))
            _, _, yaw = quat_to_rpy(q.x, q.y, q.z, q.w)
            self.latest_odom_yaw = yaw
            if self.odom_source == "odin1_internal" and not self.calib_cov_updated:
                self.calib_cov_updated = self.calib.update_extrinsics_from_odom_covariance(
                    pose_cov=msg.pose.covariance, twist_cov=msg.twist.covariance
                )

            st_out = self.stair_tracker.update(stamp_s=stamp_s, z_m=float(p.z))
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
                        self.floor_zone_transitions.append(
                            {
                                "submap_index": self.submap_index,
                                "reason": "stairs_z_reset",
                                **reset_ev,
                            }
                        )
                        self.get_logger().info(
                            f"[ODIN1-FLOOR-MGR] STAIRS_Z_RESET dz={reset_ev['dz_m']:+.2f}m "
                            f"epoch={reset_ev['epoch']} cleared={reset_ev['cleared_signs']}"
                        )
                    elif st_out["plateau_transition"] is not None:
                        pt = st_out["plateau_transition"]
                        self.floor_zone_transitions.append(
                            {
                                "submap_index": self.submap_index,
                                "reason": "stair_plateau_settled",
                                "floor_label": self.current_floor,
                                "binding_state": self.binding_state,
                                **pt,
                            }
                        )
                        self.get_logger().info(
                            f"[ODIN1-FLOOR-MGR] Stair plateau settled dz={pt['dz_m']:+.2f}m "
                            f"(eff_z={pt['to_eff_z_m']:+.2f}m, binding={self.binding_state})"
                        )
                    elif (
                        self.binding_state in ("PENDING", "PENDING_TRANSIT")
                        and self.reasoner.state != self.binding_state
                    ):
                        self.binding_state = self.reasoner.state

        def _ocr_needed_now(self) -> Tuple[bool, bool]:
            """Return (need_pending, need_passive_1f)."""
            need_passive_1f = (
                self.binding_state == "LOCKED"
                and self.current_floor == self.initial_floor
                and len(self.floor_text_memory.get(self.initial_floor, [])) < 2
                and not self.in_closed_cabin
            )
            need_pending = (
                self.binding_state in ("PENDING", "PENDING_TRANSIT")
                and self.lifecycle_state == "ACTIVE_MAPPING"
                and not self.in_closed_cabin
            )
            return need_pending, need_passive_1f

        def _submit_raw_image_to_worker(
            self,
            *,
            compressed_bytes: Optional[bytes],
            undist_bgr: Optional[np.ndarray],
            img_stamp_s: float,
        ) -> None:
            t_enq0 = time.perf_counter()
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
            self.latest_img_stamp_s = img_stamp_s
            with self._state_lock:
                job_epoch = self.reasoner.epoch
                job_submap = self.submap_index
                job_eff_z = float(self.stair_tracker.effective_floor_z)
                job_transit = bool(self.stair_tracker.in_stair_transit)
            job = {
                "compressed_bytes": compressed_bytes,
                "undist_bgr": undist_bgr,
                "img_stamp_s": img_stamp_s,
                "omega_norm": float(self.imu_tracker.latest_omega_norm),
                "lidar_xyz": None if self.latest_cloud_xyz is None else self.latest_cloud_xyz.copy(),
                "odom_quat": self.latest_odom_quat,
                "odom_xy": (float(self.latest_odom_xyz[0]), float(self.latest_odom_xyz[1])),
                "odom_eff_z": job_eff_z,
                "in_stair_transit": job_transit,
                "submap_index": job_submap,
                "sprt_epoch": job_epoch,
                "need_pending": need_pending,
                "need_passive_1f": need_passive_1f,
            }
            self.ocr_worker.submit(job)
            enq_ms = (time.perf_counter() - t_enq0) * 1000.0
            self.last_img_enq_ms = enq_ms
            if enq_ms > self.img_enq_max_ms:
                self.img_enq_max_ms = enq_ms

        def cb_image_comp(self, msg: CompressedImage) -> None:
            # Pure non-blocking handoff: JPEG decode + FishPoly remap + RapidOCR ALL run in background thread!
            self.img_count += 1
            raw_b = bytes(msg.data)
            stamp_s = stamp_to_sec(msg.header.stamp)
            self._latest_comp_bytes = raw_b
            self._latest_comp_stamp_s = stamp_s
            if self.ocr_sleeping and not args.force_ocr_benchmark:
                return
            self._submit_raw_image_to_worker(
                compressed_bytes=raw_b,
                undist_bgr=None,
                img_stamp_s=stamp_s,
            )

        def cb_image_undist(self, msg: Image) -> None:
            self.img_count += 1
            if self.ocr_sleeping and not args.force_ocr_benchmark:
                return
            need_pending, need_passive_1f = self._ocr_needed_now()
            if not (need_pending or need_passive_1f or args.force_ocr_benchmark):
                if self.binding_state == "LOCKED":
                    self.ocr_sleeping = True
                return
            if (time.monotonic() - self.last_ocr_submit_wall) < self.ocr_period_s:
                return
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            if arr.size != msg.height * msg.width * 3:
                return
            im = arr.reshape((msg.height, msg.width, 3)).copy()
            if msg.encoding == "rgb8":
                im = im[:, :, ::-1]
            self._submit_raw_image_to_worker(
                compressed_bytes=None,
                undist_bgr=im,
                img_stamp_s=stamp_to_sec(msg.header.stamp),
            )

        def _worker_process_ocr(self, job: Dict[str, Any]) -> Dict[str, Any]:
            """Runs in daemon worker thread — NEVER blocks rclpy.spin callbacks."""
            t0 = time.perf_counter()
            if job["compressed_bytes"] is not None:
                frame_bgr = self.undistorter.decode_and_undistort_compressed(job["compressed_bytes"])
            elif job["undist_bgr"] is not None:
                frame_bgr = self.undistorter.resize_already_undistorted(job["undist_bgr"])
            else:
                frame_bgr = None
            if frame_bgr is None:
                return {"skipped": True}
            remap_ms = (time.perf_counter() - t0) * 1000.0
            if job.get("mode") == "l3_sticker":
                l3_out = self.l3_sticker_clf.classify_image(frame_bgr)
                return {"mode": "l3_sticker", "l3_out": l3_out, "remap_ms": remap_ms}
            spot_res = self.spotter.spot(
                frame_bgr,
                angular_vel_rad_s=job["omega_norm"],
                enable_height_filter=False,
            )
            spot_res = refine_detections_with_odin1_3d(
                frame_result=spot_res,
                undistorter=self.undistorter,
                lidar_xyz=job["lidar_xyz"],
                odom_quat_xyzw=job["odom_quat"],
                sensor_height_above_floor_m=self.sensor_height_m,
                min_sign_z_m=1.10,
                max_sign_z_m=2.35,
            )
            return {"frame_bgr": frame_bgr, "spot_res": spot_res, "remap_ms": remap_ms}

        def _worker_on_ocr_result(self, job: Dict[str, Any], out: Dict[str, Any]) -> None:
            if out.get("skipped") or "error" in out:
                if "error" in out:
                    self.get_logger().warn(f"[ODIN1-FLOOR-MGR] Async OCR error: {out['error']}")
                return
            if out.get("mode") == "l3_sticker":
                l3_out = out["l3_out"]
                self.get_logger().info(
                    f"[ODIN1-FLOOR-MGR] L3 sticker shot matched={l3_out.get('matched')} "
                    f"hits={l3_out.get('matched_texts')} raw={l3_out.get('raw_texts', [])[:6]} "
                    f"({l3_out.get('inference_ms')}ms)"
                )
                if l3_out.get("matched") and self.in_closed_cabin:
                    self._l3_hit_in_cabin = l3_out
                    trig = "L2+L3" if self._l2_hit_in_cabin is not None else "L3_sticker"
                    self._execute_l2l3_elevator_cut(
                        float(job.get("img_stamp_s") or 0.0),
                        trig,
                        l2_info=self._l2_hit_in_cabin,
                        l3_info=l3_out,
                    )
                return
            frame_bgr = out["frame_bgr"]
            spot_res = out["spot_res"]
            with self._state_lock:
                # Generation guard: drop stale in-flight OCR result if submap or SPRT epoch changed
                if (
                    job.get("submap_index") != self.submap_index
                    or job.get("sprt_epoch") != self.reasoner.epoch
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
                    "num_detections": len(spot_res.detections),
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
                            odom_z=job.get("odom_eff_z"),
                            timestamp=job["img_stamp_s"],
                            is_in_stair_transit=bool(self.stair_tracker.in_stair_transit),
                        )
                        self.binding_state = st["state"]
                        if st["state"] == "LOCKED" and st["locked_floor"] is not None:
                            self.current_floor = int(st["locked_floor"])
                            self.prev_locked_floor = self.current_floor
                            self.floor_text_memory[self.current_floor] = list(
                                st["independent_sign_texts"]
                            )
                            self.ocr_sleeping = True
                            self.ocr_worker.clear_pending()
                sprt_snapshot = self.reasoner.get_status()

            if self.pub_hud_comp.get_subscription_count() > 0:
                hud = self.spotter.draw_hud_overlay(
                    frame_bgr, spot_res, sprt_status=sprt_snapshot
                )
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
                self.get_logger().info("[ODIN1-FLOOR-MGR] Gravity init hold complete.")

            with self._state_lock:
                med_ms = float(np.median(self.ocr_latencies_ms)) if self.ocr_latencies_ms else None
                ocr_runs_snap = self.ocr_runs
                spot_snap = self.latest_spot_summary
                sprt_snap = self.reasoner.get_status()
            payload = {
                "odom_source": self.odom_source,
                "odom_topic": self.odom_topic,
                "lifecycle_state": self.lifecycle_state,
                "binding_state": self.binding_state,
                "current_floor": self.current_floor,
                "submap_index": self.submap_index,
                "fastlio_pid": self.fastlio_proc.pid if self.fastlio_proc is not None else None,
                "ocr_sleeping": self.ocr_sleeping,
                "ocr_mode": "async_1slot_worker",
                "ocr_worker_stats": {
                    "submitted": self.ocr_worker.submitted_count,
                    "processed": self.ocr_worker.processed_count,
                    "dropped_overwritten": self.ocr_worker.dropped_count,
                    "stale_gen_dropped": self.stale_gen_dropped,
                    "enqueue_last_ms": round(self.last_img_enq_ms, 3),
                    "enqueue_max_ms": round(self.img_enq_max_ms, 3),
                },
                "counts": {
                    "odom": self.odom_count,
                    "cloud_raw": self.cloud_raw_count,
                    "imu": self.imu_count,
                    "image": self.img_count,
                    "ocr_runs": ocr_runs_snap,
                },
                "cloud_raw_valid_pts": self.cloud_raw_valid_pts,
                "cloud_raw_offset_time_range_s": [
                    self.cloud_raw_min_offset_s,
                    self.cloud_raw_max_offset_s,
                ],
                "latest_stamps_s": {
                    "odom": self.latest_odom_stamp_s,
                    "cloud_raw": self.latest_cloud_stamp_s,
                    "imu": self.imu_tracker.last_stamp_s,
                    "image": self.latest_img_stamp_s,
                },
                "latest_odom_xyz": [round(v, 4) for v in self.latest_odom_xyz],
                "cabin_enclosure": {
                    "in_cabin": self.in_closed_cabin,
                    "raw_candidate": self.cabin_raw_candidate,
                    "hold_elapsed_s": round(self.cabin_hold_elapsed_s, 3),
                    "rejected_short_spikes": self.cabin_gate.rejected_short_spikes,
                    "close_ratio": round(self.cabin_close_ratio, 4),
                    "p95_range_m": round(self.cabin_p95_range_m, 3),
                },
                "stair_transit": {
                    "in_stair_transit": self.stair_tracker.in_stair_transit,
                    "effective_floor_z_m": round(self.stair_tracker.effective_floor_z, 3),
                    "floor_anchor_z_m": round(self.stair_tracker.floor_anchor_z, 3),
                    "vz_m_s": round(self.stair_tracker.vz_m_s, 3),
                    "zone_transitions": len(self.floor_zone_transitions),
                },
                "elevator_confirm": {
                    "count": len(self.elevator_confirm_events),
                    "elevator_imu_mode": self.elevator_imu_mode,
                    "vz_fsm_phase": self.vz_fsm.phase,
                    "vz_fsm_rides": self.vz_fsm.rides_completed,
                    "enable_l2_door": self.enable_l2_door,
                    "enable_l3_sticker_ocr": self.enable_l3_sticker_ocr,
                    "latest": self.elevator_confirm_events[-1] if self.elevator_confirm_events else None,
                },
                "ocr_median_ms": round(med_ms, 2) if med_ms is not None else None,
                "latest_spotter": spot_snap,
                "sprt": sprt_snap,
            }
            self.pub_status.publish(String(data=json.dumps(payload, ensure_ascii=False)))

            # Also test wall-clock elapsed vs max_runtime_s
            if self.max_runtime_s > 0.0 and (time.monotonic() - self.start_wall) >= self.max_runtime_s:
                if args.summary_json:
                    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
                    # Stop worker + fastlio cleanly first so manifest + PCD counts are finalized inside summary
                    self.ocr_worker.stop(timeout_s=3.0)
                    self._stop_fastlio_submap(reason="max_runtime_completed")
                    payload["submap_entries"] = self.submap_entries
                    payload["manifest_path"] = str(self.manifest_path)
                    payload["fastlio_pid"] = None
                    Path(args.summary_json).write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                raise SystemExit(0)

        def shutdown(self) -> None:
            self.ocr_worker.stop(timeout_s=3.0)
            self._stop_fastlio_submap(reason="manager_shutdown")

    from rclpy.executors import ExternalShutdownException

    rclpy.init()
    node = Odin1FloorSubmapManager()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, ExternalShutdownException):
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Odin1 + FAST-LIO2 Process-Level Multi-Floor Submap Manager")
    p.add_argument(
        "--odom-source",
        choices=("fastlio2", "odin1_internal"),
        default="fastlio2",
        help="Use managed FAST-LIO2 subprocess (default) or passive /odin1/odometry.",
    )
    p.add_argument(
        "--fastlio-binary",
        default=str(Path.home() / "workspace/SLAM/fastlio_ws/install/fast_lio/lib/fast_lio/fastlio_mapping"),
    )
    p.add_argument(
        "--fastlio-config",
        default=str(Path.home() / "workspace/SLAM/fastlio_ws/install/fast_lio/share/fast_lio/config/odin1.yaml"),
    )
    p.add_argument("--calib-yaml", default="", help="Override path to Odin1 calib.yaml.")
    p.add_argument("--maps-dir", default=str(PROJECT_ROOT / "results/live_submaps"))
    p.add_argument("--floor-height-m", type=float, default=3.20)
    p.add_argument("--initial-floor", type=int, default=1)
    p.add_argument("--min-floor", type=int, default=1)
    p.add_argument("--max-floor", type=int, default=12)
    p.add_argument("--max-room", type=int, default=40)
    p.add_argument("--gravity-init-hold-s", type=float, default=3.0)
    p.add_argument("--cabin-hold-s", type=float, default=3.0)
    p.add_argument(
        "--elevator-imu-mode",
        choices=("legacy_astd", "vz_fsm", "hybrid_or"),
        default="legacy_astd",
        help="Elevator IMU detector mode (default legacy_astd keeps raw a_std<0.15 untouched).",
    )
    p.add_argument("--enable-l2-door", action="store_true", default=True)
    p.add_argument("--disable-l2-door", action="store_false", dest="enable_l2_door")
    p.add_argument("--enable-l3-sticker-ocr", action="store_true", default=True)
    p.add_argument("--disable-l3-sticker-ocr", action="store_false", dest="enable_l3_sticker_ocr")
    p.add_argument("--l2-door-drop-m", type=float, default=1.5)
    p.add_argument("--l2-static-stab-m", type=float, default=0.45)
    p.add_argument("--l2-max-dxy-m", type=float, default=0.8)
    p.add_argument("--sensor-height-m", type=float, default=0.43)
    p.add_argument("--ocr-width", type=int, default=960)
    p.add_argument("--ocr-height", type=int, default=778)
    p.add_argument("--ocr-hz", type=float, default=2.0)
    p.add_argument("--use-undistorted-topic", action="store_true")
    p.add_argument("--start-pending", action="store_true")
    p.add_argument("--force-ocr-benchmark", action="store_true")
    p.add_argument("--max-runtime-s", type=float, default=0.0)
    p.add_argument("--summary-json", default="")
    return p


if __name__ == "__main__":
    raise SystemExit(run_ros2_manager(build_arg_parser().parse_args()))
