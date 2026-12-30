"""Vertical-Velocity Variance Elevator FSM (`IDLE -> ACCEL -> CONST -> DECEL -> STOP_CHECK -> STOPPED`).

Clean Python re-implementation inspired by the state-machine concept in Elevator-LIO
(Zhang et al., 2026; arXiv:2605.24495), adapted for both handheld Mid-360 and legged-robot
Odin1 rigs with:
  1. Gravity-aligned 1D vertical acceleration `a_z` (supports `R(quat) @ acc - g` OR
     gravity-vector alignment during cabin wait, auto-scaling `g` vs `m/s^2` units).
  2. Optional 1st-order low-pass filter (`tau_lpf_s`) on `a_z` to reject rigid chassis
     vibration spikes (e.g., Unitree Go2 orig-mount `±30 m/s^2` spikes).
  3. Rolling `v_z` variance (`WindowVariance`) driving explicit phase transitions:
       IDLE -> ACCEL -> CONST -> DECEL -> STOP_CHECK -> STOPPED
     with `DECEL` / short-ride support (handles 1-floor rides without long constant cruise).
  4. Waiting-ZUPT velocity drift clamping while `IDLE` + linear endpoint zero-velocity
     correction (`ZUPT`) on ride completion producing both `raw_dz_m` and `zupt_dz_m`.
  5. Strict monotonic header-timestamp integration (`dt <= 0.25 s`, NEVER wall clock!).

Note: `MonotonicElevatorTracker` (raw `a_std < 0.15`) in `ros/odin1_floor_submap_manager.py`
is intentionally kept UNTOUCHED as the default baseline (`--elevator-imu-mode legacy_astd`).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

G_MPS2 = 9.81


def _quat_xyzw_to_rot(q: Sequence[float]) -> np.ndarray:
    qx, qy, qz, qw = [float(v) for v in q]
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


class WindowVariance:
    """O(1) sliding-window variance tracker over vertical velocity `v_z`."""

    def __init__(self, window_s: float = 0.60, min_samples: int = 12) -> None:
        self.window_s = float(window_s)
        self.min_samples = int(min_samples)
        self._buf: Deque[Tuple[float, float]] = deque()
        self._sum: float = 0.0
        self._sq_sum: float = 0.0

    def update(self, stamp_s: float, value: float) -> float:
        ts = float(stamp_s)
        val = float(value)
        self._buf.append((ts, val))
        self._sum += val
        self._sq_sum += val * val
        cutoff = ts - self.window_s
        while len(self._buf) > 2 and self._buf[0][0] < cutoff:
            _, old = self._buf.popleft()
            self._sum -= old
            self._sq_sum -= old * old
        n = len(self._buf)
        if n < self.min_samples:
            return 0.0
        mean = self._sum / float(n)
        var = (self._sq_sum / float(n)) - (mean * mean)
        return max(0.0, var)

    def clear(self) -> None:
        self._buf.clear()
        self._sum = 0.0
        self._sq_sum = 0.0


class VzVarianceElevatorFSM:
    """Gravity-aligned 1D vertical-velocity variance FSM with waiting-ZUPT & endpoint ZUPT.

    Phases:
      - `IDLE`: waiting inside cabin (`v_z` clamped smoothly toward `0` when `|a_z|` small).
      - `ACCEL`: `|v_z| > vel_thresh` AND `var(v_z) > var_high` (starts ride buffer).
      - `CONST`: `|v_z| > vel_thresh` AND `var(v_z) < var_low` (cruise phase).
      - `DECEL`: `var(v_z) > var_high` after `CONST` (or direct short-ride reversal).
      - `STOP_CHECK`: `var(v_z) < var_low` AND `|v_z| < stop_vel_protect` for `stop_hold_s`.
      - Emits `ELEVATOR_STOPPED` event once `STOP_CHECK` holds >= `stop_hold_s` and resets to `IDLE`.
    """

    PHASES = ("IDLE", "ACCEL", "CONST", "DECEL", "STOP_CHECK")

    def __init__(
        self,
        tau_lpf_s: float = 0.16,
        enable_lpf: bool = True,
        var_window_s: float = 0.70,
        vel_thresh_m_s: float = 0.20,
        stop_vel_protect_m_s: float = 0.55,
        var_high: float = 0.0030,
        var_low: float = 0.0020,
        stop_hold_s: float = 1.50,
        min_ride_dur_s: float = 2.50,
        waiting_az_thresh: float = 0.16,
        waiting_vz_thresh: float = 0.22,
        acc_in_g: Optional[bool] = None,
        g_norm_m_s2: float = G_MPS2,
        az_clip_m_s2: float = 4.0,
        wz_quiet_thresh: float = 0.35,
    ) -> None:
        self.tau_lpf_s = float(tau_lpf_s)
        self.enable_lpf = bool(enable_lpf)
        self.var_window_s = float(var_window_s)
        self.vel_thresh_m_s = float(vel_thresh_m_s)
        self.stop_vel_protect_m_s = float(stop_vel_protect_m_s)
        self.var_high = float(var_high)
        self.var_low = float(var_low)
        self.stop_hold_s = float(stop_hold_s)
        self.min_ride_dur_s = float(min_ride_dur_s)
        self.waiting_az_thresh = float(waiting_az_thresh)
        self.waiting_vz_thresh = float(waiting_vz_thresh)
        self.acc_in_g = acc_in_g
        self.g_norm_m_s2 = float(g_norm_m_s2)
        self.az_clip_m_s2 = float(az_clip_m_s2)
        self.wz_quiet_thresh = float(wz_quiet_thresh)

        self.phase: str = "IDLE"
        self.last_stamp_s: Optional[float] = None
        self.g_vec: Optional[np.ndarray] = None
        self.g_hat: Optional[np.ndarray] = None
        self._g_vec_in_cabin: bool = False
        self._g_init_buf: Deque[Tuple[float, np.ndarray]] = deque(maxlen=400)
        self._norm_probe_buf: Deque[float] = deque(maxlen=40)
        self._auto_scale: Optional[float] = (self.g_norm_m_s2 if acc_in_g is True else (1.0 if acc_in_g is False else None))

        self.az_lpf: float = 0.0
        self.vz_est: float = 0.0
        self.vz_var: float = 0.0
        self._var_tracker = WindowVariance(window_s=self.var_window_s, min_samples=10)
        self._stop_hold_elapsed_s: float = 0.0
        self._accel_start_s: Optional[float] = None
        self._decel_peak_v: float = 0.0
        self._ride_buf: List[Tuple[float, float]] = []
        self._waiting_pre_buf: Deque[Tuple[float, float]] = deque(maxlen=2000)
        self._raw_az_ma_buf: Deque[Tuple[float, float]] = deque()
        self._raw_w_ma_buf: Deque[Tuple[float, np.ndarray]] = deque()
        self._w_ma_norm: float = 0.0
        self._ride_dyaw_rad: float = 0.0
        self._in_cabin_prev: bool = False
        self.az_bias_est: float = 0.0
        self.last_ride: Optional[Dict[str, Any]] = None
        self.rides_completed: int = 0
        self.last_accel_norm_mps2: float = 0.0

    def reset_ride_state(self) -> None:
        self.phase = "IDLE"
        self.vz_est = 0.0
        self.vz_var = 0.0
        self._var_tracker.clear()
        self._stop_hold_elapsed_s = 0.0
        self._accel_start_s = None
        self._decel_peak_v = 0.0
        self._ride_buf.clear()
        self._ride_dyaw_rad = 0.0

    def _scale_accel(self, acc_raw: np.ndarray) -> np.ndarray:
        if self._auto_scale is not None:
            return acc_raw * self._auto_scale
        an = float(np.linalg.norm(acc_raw))
        if math.isfinite(an) and an > 0.1:
            self._norm_probe_buf.append(an)
        if len(self._norm_probe_buf) >= 15:
            med = float(np.median(self._norm_probe_buf))
            self._auto_scale = self.g_norm_m_s2 if (0.5 < med < 1.5) else 1.0
            return acc_raw * self._auto_scale
        # Immediate heuristic prior to 15 samples
        return acc_raw * (self.g_norm_m_s2 if (0.5 < an < 1.5) else 1.0)

    def update(
        self,
        stamp_s: float,
        accel_xyz: Sequence[float],
        gyro_xyz: Sequence[float],
        in_cabin: bool,
        odom_quat_xyzw: Optional[Sequence[float]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Process one IMU sample using strictly monotonic `stamp_s`.

        Returns an event dict on phase transitions (`ELEVATOR_MOVING`, `ELEVATOR_STOPPED`,
        or `CABIN_EXITED_IDLE`), else `None`.
        """
        ts = float(stamp_s)
        if self.last_stamp_s is None:
            self.last_stamp_s = ts
            return None
        dt = ts - self.last_stamp_s
        self.last_stamp_s = ts
        if dt <= 0.0 or dt > 0.25:
            return None

        a_raw = np.asarray(accel_xyz, dtype=np.float64)
        w = np.asarray(gyro_xyz, dtype=np.float64)
        if not (np.all(np.isfinite(a_raw)) and np.all(np.isfinite(w))):
            return None
        a = self._scale_accel(a_raw)
        a_norm = float(np.linalg.norm(a))
        w_norm = float(np.linalg.norm(w))
        self.last_accel_norm_mps2 = a_norm

        # Smooth gyro magnitude/vector over the same 0.16 s window so high-freq chassis
        # vibration does not block IDLE->ACCEL on legged robots (e.g. Go2 orig-mount @ 400 Hz).
        if self.enable_lpf and self.tau_lpf_s > 0.0:
            win_cut_w = ts - max(0.08, self.tau_lpf_s)
            self._raw_w_ma_buf.append((ts, w))
            while len(self._raw_w_ma_buf) > 1 and self._raw_w_ma_buf[0][0] < win_cut_w:
                self._raw_w_ma_buf.popleft()
            w_mean = np.mean(np.asarray([v for _, v in self._raw_w_ma_buf], dtype=np.float64), axis=0)
            w_eff_norm = float(np.linalg.norm(w_mean))
        else:
            w_eff_norm = w_norm
        self._w_ma_norm = w_eff_norm

        # Fresh cabin entry resets ride/filter buffers; preserve an in-cabin-calibrated g_vec
        # when its magnitude is healthy (prevents rapid back-to-back rides like Dormitory2 from
        # re-bootstrapping g_vec mid-acceleration while still rejecting walking-era pollution!).
        if not self._in_cabin_prev and in_cabin:
            self._in_cabin_prev = True
            keep_g = (
                self.g_vec is not None
                and self._g_vec_in_cabin
                and abs(float(np.linalg.norm(self.g_vec)) - self.g_norm_m_s2) <= 0.22
            )
            if not keep_g:
                self.g_vec = None
                self.g_hat = None
                self._g_vec_in_cabin = False
            self._g_init_buf.clear()
            self._raw_az_ma_buf.clear()
            self._raw_w_ma_buf.clear()
            self._waiting_pre_buf.clear()
            self.az_lpf = 0.0
            self.az_bias_est = 0.0
            self.reset_ride_state()

        # Update gravity estimate ONLY inside cabin when truly stationary (never pollute with
        # corridor walking outside cabin or absorb elevator accel into g_vec!).
        # Require a continuous quiet time span (>= 0.40 s, rate-independent across 100-400 Hz).
        if in_cabin and self.phase == "IDLE":
            if w_eff_norm >= 0.25:
                if self.g_vec is None:
                    self._g_init_buf.clear()
            elif w_eff_norm < 0.15 and abs(a_norm - self.g_norm_m_s2) < 0.35 and (
                self.g_vec is None or abs(self.az_lpf) < 0.14
            ):
                self._g_init_buf.append((ts, a))
                while self._g_init_buf and (ts - self._g_init_buf[0][0]) > 0.80:
                    self._g_init_buf.popleft()
                if len(self._g_init_buf) >= 15 and (ts - self._g_init_buf[0][0]) >= 0.40:
                    arr_g = np.asarray([v for _, v in self._g_init_buf], dtype=np.float64)
                    norms_g = np.linalg.norm(arr_g, axis=1)
                    g_med = np.median(arr_g, axis=0)
                    gn = float(np.linalg.norm(g_med))
                    if abs(gn - self.g_norm_m_s2) <= 0.35 and float(np.std(norms_g)) <= 0.45:
                        if self.g_vec is None:
                            self.g_vec = g_med
                            self._g_vec_in_cabin = True
                            self._raw_az_ma_buf.clear()
                            self._waiting_pre_buf.clear()
                        else:
                            alpha_g = min(0.05, dt / 10.0)
                            self.g_vec = (1.0 - alpha_g) * self.g_vec + alpha_g * g_med
                        gn_cur = float(np.linalg.norm(self.g_vec))
                        if gn_cur > 1.0:
                            self.g_hat = self.g_vec / gn_cur
            elif self.g_vec is None and w_eff_norm < 0.25 and abs(a_norm - self.g_norm_m_s2) < 1.5:
                # Bootstrap initial g_vec even under high-freq rigid vibration spikes
                self._g_init_buf.append((ts, a))
                while self._g_init_buf and (ts - self._g_init_buf[0][0]) > 0.80:
                    self._g_init_buf.popleft()
                if len(self._g_init_buf) >= 15 and (ts - self._g_init_buf[0][0]) >= 0.40:
                    arr_g = np.asarray([v for _, v in self._g_init_buf], dtype=np.float64)
                    norms_g = np.linalg.norm(arr_g, axis=1)
                    g_med = np.median(arr_g, axis=0)
                    gn = float(np.linalg.norm(g_med))
                    if abs(gn - self.g_norm_m_s2) <= 0.35 and float(np.std(norms_g)) <= 1.20:
                        self.g_vec = g_med
                        self.g_hat = g_med / gn
                        self._g_vec_in_cabin = True
                        self._raw_az_ma_buf.clear()
                        self._waiting_pre_buf.clear()

        # Compute gravity-aligned dynamic vertical acceleration a_z [m/s^2]
        if odom_quat_xyzw is not None:
            R_wb = _quat_xyzw_to_rot(odom_quat_xyzw)
            az_raw = float((R_wb @ a)[2]) - self.g_norm_m_s2
        elif self.g_vec is not None and self.g_hat is not None:
            az_raw = float(np.dot(a - self.g_vec, self.g_hat))
        else:
            return None

        # Pre-average raw dynamic acceleration over 0.16 s window when LPF enabled:
        # soft-limits extreme outliers (>12 m/s^2) to prevent burst drift while preserving
        # zero-mean cancellation of Go2 rigid chassis vibration spikes!
        if self.enable_lpf and self.tau_lpf_s > 0.0:
            self._raw_az_ma_buf.append((ts, float(np.clip(az_raw, -12.0, 12.0))))
            win_cut = ts - max(0.08, self.tau_lpf_s)
            while len(self._raw_az_ma_buf) > 1 and self._raw_az_ma_buf[0][0] < win_cut:
                self._raw_az_ma_buf.popleft()
            az_ma = sum(v for _, v in self._raw_az_ma_buf) / float(len(self._raw_az_ma_buf))
            self.az_lpf = float(np.clip(az_ma, -self.az_clip_m_s2, self.az_clip_m_s2))
        else:
            self.az_lpf = float(np.clip(az_raw, -self.az_clip_m_s2, self.az_clip_m_s2))

        # Detect cabin exit while riding/waiting
        ev_out: Optional[Dict[str, Any]] = None
        if self._in_cabin_prev and not in_cabin:
            if self.phase in ("ACCEL", "CONST", "DECEL", "STOP_CHECK") and self._ride_buf:
                # Finalize ride gracefully if elevator stopped right as doors opened
                ev_out = self._finalize_ride(ts, reason="cabin_exit_finalize")
            else:
                self.reset_ride_state()
                ev_out = {"event": "CABIN_EXITED_IDLE", "stamp_s": round(ts, 3)}
            self._in_cabin_prev = False
            return ev_out
        if not self._in_cabin_prev and in_cabin:
            # Already cleared stale walking g_vec above; wait until fresh g_vec ready
            pass
        self._in_cabin_prev = bool(in_cabin)

        if not in_cabin:
            self.vz_est = 0.0
            self.vz_var = 0.0
            self._var_tracker.clear()
            self._waiting_pre_buf.clear()
            return None

        # Bias-compensated dynamic acceleration
        az_eff = self.az_lpf - self.az_bias_est
        self._waiting_pre_buf.append((ts, az_eff))

        # Integrate 1D vertical velocity
        self.vz_est += az_eff * dt
        if self.g_hat is not None and self.phase != "IDLE":
            self._ride_dyaw_rad += float(np.dot(w, self.g_hat)) * dt

        # Waiting-ZUPT velocity drift clamp in IDLE (rate-independent, gated on raw LPF a_z
        # so smooth elevator S-curve ramps can never be chased by az_bias_est!)
        if (
            self.phase == "IDLE"
            and self._w_ma_norm < self.wz_quiet_thresh
            and abs(self.az_lpf) < min(self.waiting_az_thresh, 0.12)
            and abs(self.vz_est) < self.waiting_vz_thresh
        ):
            alpha_b = min(0.02, dt / 15.0)
            self.az_bias_est = float(np.clip((1.0 - alpha_b) * self.az_bias_est + alpha_b * self.az_lpf, -0.15, 0.15))
            self.vz_est *= math.exp(-dt / 0.08)

        self.vz_var = self._var_tracker.update(ts, self.vz_est)
        abs_v = abs(self.vz_est)

        if self.phase != "IDLE":
            self._ride_buf.append((ts, az_eff))

        # --- Explicit Phase FSM: IDLE -> ACCEL -> CONST -> DECEL -> STOP_CHECK -> STOPPED ---
        if self.phase == "IDLE":
            # Reject high-rotation cabin boarding/turning (using vibration-smoothed gyro!)
            if self._w_ma_norm >= self.wz_quiet_thresh:
                self.vz_est *= math.exp(-dt / 0.04)
                self._waiting_pre_buf.clear()
                return None
            if abs_v > self.vel_thresh_m_s and self.vz_var > self.var_high:
                self.phase = "ACCEL"
                self._accel_start_s = ts
                self._decel_peak_v = abs_v
                # Seed ride buffer with full pre-trigger ramp (~1.8 s) so S-curve onset is preserved!
                self._ride_buf = [it for it in self._waiting_pre_buf if (ts - it[0]) <= 1.80]
                if not self._ride_buf:
                    self._ride_buf = [(ts, az_eff)]
                self._ride_dyaw_rad = 0.0
                return {
                    "event": "ELEVATOR_MOVING",
                    "phase": "ACCEL",
                    "dir": "UP" if self.vz_est > 0.0 else "DOWN",
                    "vz_m_s": round(self.vz_est, 3),
                    "vz_var": round(self.vz_var, 5),
                    "stamp_s": round(ts, 3),
                }

        # Detect transition from ACCEL -> CONST, or directly to DECEL if short ride
        elif self.phase == "ACCEL":
            self._decel_peak_v = max(self._decel_peak_v, abs_v)
            if abs_v > self.vel_thresh_m_s and self.vz_var < self.var_low:
                self.phase = "CONST"
            elif self._accel_start_s is not None and (ts - self._accel_start_s) > 1.0 and abs_v < 0.78 * self._decel_peak_v:
                # Short 1-floor ride decelerates before entering a steady CONST cruise
                self.phase = "DECEL"
            elif self._accel_start_s is not None and (ts - self._accel_start_s) > 1.2 and self.vz_var < self.var_low and abs_v <= self.vel_thresh_m_s:
                # False brief bump inside cabin -> return cleanly to IDLE
                self.reset_ride_state()

        elif self.phase == "CONST":
            self._decel_peak_v = max(self._decel_peak_v, abs_v)
            if self.vz_var > self.var_high:
                self.phase = "DECEL"

        elif self.phase == "DECEL":
            if self.vz_var < self.var_low and abs_v < self.stop_vel_protect_m_s:
                self.phase = "STOP_CHECK"
                self._stop_hold_elapsed_s = 0.0

        elif self.phase == "STOP_CHECK":
            if self.vz_var < self.var_low and abs_v < self.stop_vel_protect_m_s:
                self._stop_hold_elapsed_s += dt
                if self._stop_hold_elapsed_s >= self.stop_hold_s:
                    return self._finalize_ride(ts, reason="stop_check_hold")
            else:
                # Velocity variance spiked again (e.g. multi-stop ride continues)
                self.phase = "DECEL" if abs_v < self.stop_vel_protect_m_s else "ACCEL"
                self._stop_hold_elapsed_s = 0.0

        return None

    def _finalize_ride(self, stamp_s: float, reason: str) -> Optional[Dict[str, Any]]:
        buf = self._ride_buf
        if len(buf) < 15:
            self.reset_ride_state()
            return None

        # Trim leading/trailing quiet zero-accel wait samples so ZUPT slope
        # strictly spans the active S-curve ride!
        start_idx = 0
        while start_idx < len(buf) - 10 and abs(buf[start_idx][1]) < 0.05:
            start_idx += 1
        end_idx = len(buf)
        while end_idx > start_idx + 10 and abs(buf[end_idx - 1][1]) < 0.04:
            end_idx -= 1
        buf_trim = buf[start_idx:end_idx] if (end_idx - start_idx) >= 15 else buf

        ts_arr = np.array([p[0] for p in buf_trim], dtype=np.float64)
        az_arr = np.array([p[1] for p in buf_trim], dtype=np.float64)
        dur_s = float(ts_arr[-1] - ts_arr[0])
        if dur_s < self.min_ride_dur_s:
            self.reset_ride_state()
            return None

        dts = np.diff(ts_arr)
        v_raw = np.zeros_like(ts_arr)
        v_raw[1:] = np.cumsum(0.5 * (az_arr[:-1] + az_arr[1:]) * dts)
        raw_dz_m = float(np.sum(0.5 * (v_raw[:-1] + v_raw[1:]) * dts))

        bias_slope = v_raw[-1] / dur_s
        v_zupt = v_raw - bias_slope * (ts_arr - ts_arr[0])
        zupt_dz_m = float(np.sum(0.5 * (v_zupt[:-1] + v_zupt[1:]) * dts))
        v_peak = float(np.max(np.abs(v_zupt)))
        # Reject micro-bumps with tiny displacement
        if abs(zupt_dz_m) < 1.5 and v_peak < 0.30:
            self.reset_ride_state()
            return None

        direction = "UP" if zupt_dz_m > 0.0 else "DOWN"
        # Confidence combines smoothness of endpoint drift correction + peak speed
        drift_ratio = abs(v_raw[-1]) / max(v_peak, 0.25)
        conf = float(np.clip(1.0 - 0.55 * drift_ratio, 0.10, 0.99))
        dyaw = math.atan2(math.sin(self._ride_dyaw_rad), math.cos(self._ride_dyaw_rad))
        if reason == "cabin_exit_finalize" and (conf < 0.35 or abs(dyaw) > 1.2):
            self.reset_ride_state()
            return None

        ev = {
            "event": "ELEVATOR_STOPPED",
            "reason": reason,
            "dir": direction,
            "ride_duration_s": round(dur_s, 3),
            "raw_dz_m": round(raw_dz_m, 3),
            "zupt_dz_m": round(zupt_dz_m, 3),
            "estimated_dz_m": round(zupt_dz_m, 3),
            "v_peak_m_s": round(v_peak, 3),
            "v_end_drift_m_s": round(float(v_raw[-1]), 3),
            "ride_dyaw_rad": round(dyaw, 5),
            "confidence": round(conf, 3),
            "stamp_s": round(float(stamp_s), 3),
        }
        self.last_ride = ev
        self.rides_completed += 1
        self.reset_ride_state()
        return ev
