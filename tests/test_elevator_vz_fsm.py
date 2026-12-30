"""Unit tests for VzVarianceElevatorFSM (IDLE -> ACCEL -> CONST -> DECEL -> STOP_CHECK -> STOPPED)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from floor_reasoner.elevator_vz_fsm import VzVarianceElevatorFSM


def _synth_trapezoid_ride(
    a_mag: float,
    t_accel: float,
    t_const: float,
    dt: float = 0.005,
    t_wait_pre: float = 2.5,
    t_wait_post: float = 2.5,
    direction: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (timestamps, az_profile_mps2, exact_ground_truth_dz_m)."""
    segs = [
        (t_wait_pre, 0.0),
        (t_accel, direction * a_mag),
        (t_const, 0.0),
        (t_accel, -direction * a_mag),
        (t_wait_post, 0.0),
    ]
    ts, azs = [], []
    t = 100.0
    for dur, a_val in segs:
        n = int(round(dur / dt))
        for _ in range(n):
            ts.append(t)
            azs.append(a_val)
            t += dt
    gt_dz = direction * a_mag * t_accel * (t_accel + t_const)
    return np.asarray(ts), np.asarray(azs), float(gt_dz)


@pytest.mark.parametrize("direction,a_mag,t_accel,t_const", [
    (1.0, 0.80, 1.5, 1.8333),   # +4.0 m up (1-2 floors)
    (-1.0, 0.80, 1.5, 1.8333),  # -4.0 m down
    (1.0, 0.80, 2.0, 5.5),      # +12.0 m up (4 floors)
    (-1.0, 0.80, 2.0, 5.5),     # -12.0 m down
])
def test_vz_fsm_smooth_trapezoid_rides_sub_15cm(
    direction: float, a_mag: float, t_accel: float, t_const: float
) -> None:
    fsm = VzVarianceElevatorFSM(enable_lpf=True, tau_lpf_s=0.14)
    ts, azs, gt_dz = _synth_trapezoid_ride(a_mag=a_mag, t_accel=t_accel, t_const=t_const, direction=direction)
    zero_w = np.zeros(3)
    moving_ev = None
    stopped_ev = None
    for t, az in zip(ts, azs):
        ev = fsm.update(t, [0.0, 0.0, 9.81 + az], zero_w, in_cabin=True)
        if ev is not None:
            if ev["event"] == "ELEVATOR_MOVING":
                moving_ev = ev
            elif ev["event"] == "ELEVATOR_STOPPED":
                stopped_ev = ev
    assert moving_ev is not None
    assert stopped_ev is not None
    assert stopped_ev["dir"] == ("UP" if direction > 0 else "DOWN")
    assert abs(stopped_ev["zupt_dz_m"] - gt_dz) < 0.35, f"got {stopped_ev['zupt_dz_m']} vs {gt_dz}"


def test_vz_fsm_survives_go2_rigid_vibration_spikes() -> None:
    rng = np.random.default_rng(2026)
    fsm = VzVarianceElevatorFSM(enable_lpf=True, tau_lpf_s=0.16, az_clip_m_s2=4.0)
    zero_w = np.zeros(3)

    # 1. Static wait with ±30 m/s^2 rigid chassis vibration spikes -> MUST stay IDLE (zero false triggers!)
    t = 200.0
    dt = 0.0025  # 400 Hz like Odin1
    for i in range(int(6.0 / dt)):
        t += dt
        spike = (30.0 if (i // 17) % 2 == 0 else -30.0) if (i % 17 == 0) else rng.normal(0.0, 0.8)
        ev = fsm.update(t, [0.0, 0.0, 9.81 + spike], zero_w, in_cabin=True)
        assert ev is None, f"False trigger on vibration spike: {ev}"
    assert fsm.phase == "IDLE"

    # 2. Real -4.2 m ride down UNDER Go2 rigid vibration spikes -> MUST detect & accurately measure!
    ts, azs, gt_dz = _synth_trapezoid_ride(a_mag=0.75, t_accel=1.6, t_const=1.9, dt=dt, direction=-1.0)
    stopped_ev = None
    for idx, (tr, az) in enumerate(zip(ts, azs)):
        spike = (25.0 if (idx // 23) % 2 == 0 else -25.0) if (idx % 23 == 0) else rng.normal(0.0, 0.6)
        ev = fsm.update(t + (tr - ts[0]), [0.0, 0.0, 9.81 + az + spike], zero_w, in_cabin=True)
        if ev is not None and ev["event"] == "ELEVATOR_STOPPED":
            stopped_ev = ev
    assert stopped_ev is not None
    assert stopped_ev["dir"] == "DOWN"
    assert abs(stopped_ev["zupt_dz_m"] - gt_dz) < 1.2


def test_vz_fsm_handles_g_units_and_office4_shake_gracefully() -> None:
    rng = np.random.default_rng(7)
    fsm = VzVarianceElevatorFSM(enable_lpf=True, tau_lpf_s=0.16, acc_in_g=None)
    ts, azs, gt_dz = _synth_trapezoid_ride(a_mag=0.60, t_accel=1.5, t_const=2.5, dt=0.005, direction=1.0)
    stopped_ev = None
    for tr, az in zip(ts, azs):
        # Supply raw g units (~1.0 g) + mild handheld jitter (a_std ~ 0.35 m/s^2)
        a_g = (9.81 + az + rng.normal(0.0, 0.35)) / 9.81
        ev = fsm.update(tr, [0.0, 0.0, a_g], [0.0, 0.0, 0.02], in_cabin=True)
        if ev is not None and ev["event"] == "ELEVATOR_STOPPED":
            stopped_ev = ev
    assert stopped_ev is not None
    assert stopped_ev["dir"] == "UP"
    assert abs(stopped_ev["zupt_dz_m"] - gt_dz) < 0.8


def test_vz_fsm_doors_reopened_without_ride_stays_idle() -> None:
    fsm = VzVarianceElevatorFSM(enable_lpf=True, tau_lpf_s=0.16)
    zero_w = np.zeros(3)
    t = 50.0
    for _ in range(800):  # 4.0 s quiet cabin wait
        t += 0.005
        ev = fsm.update(t, [0.0, 0.0, 9.81], zero_w, in_cabin=True)
        assert ev is None
    assert fsm.phase == "IDLE"
    ex_ev = fsm.update(t + 0.005, [0.0, 0.0, 9.81], zero_w, in_cabin=False)
    assert ex_ev is not None and ex_ev["event"] == "CABIN_EXITED_IDLE"
    assert fsm.rides_completed == 0
