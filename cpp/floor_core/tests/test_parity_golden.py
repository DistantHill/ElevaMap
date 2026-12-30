#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Copyright (c) 2026 DistantHill
"""Golden-trace parity check comparing C++20 floor_core CLI against Python floor_reasoner."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _fmt_opt(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, float):
        return f"{val:.17g}"
    return str(val)


def _run_cli(cli_path: Path, mode: str, lines: Sequence[str]) -> List[Dict[str, Any]]:
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    proc = subprocess.run(
        [str(cli_path), mode],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    out_lines = [ln for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    return [json.loads(ln) for ln in out_lines]


def _update_max_diff(acc: Dict[str, float], key: str, a: float, b: float) -> None:
    if not (math.isfinite(a) and math.isfinite(b)):
        raise AssertionError(f"Non-finite value for {key}: py={a}, cpp={b}")
    d = abs(a - b)
    if d > acc.get(key, 0.0):
        acc[key] = d


def _compare_sprt_status(
    py_st: Dict[str, Any], cpp_st: Dict[str, Any], label: str, max_diffs: Dict[str, float]
) -> None:
    assert py_st["state"] == cpp_st["state"], f"{label}: state py={py_st['state']} cpp={cpp_st['state']}"
    assert py_st["epoch"] == cpp_st["epoch"], f"{label}: epoch py={py_st['epoch']} cpp={cpp_st['epoch']}"
    assert py_st["locked_floor"] == cpp_st["locked_floor"], (
        f"{label}: locked_floor py={py_st['locked_floor']} cpp={cpp_st['locked_floor']}"
    )
    assert py_st["inferred_grammar"] == cpp_st["inferred_grammar"], (
        f"{label}: inferred_grammar py={py_st['inferred_grammar']} cpp={cpp_st['inferred_grammar']}"
    )
    assert py_st["num_independent_signs"] == cpp_st["num_independent_signs"], label
    assert py_st["num_room_signs"] == cpp_st["num_room_signs"], label
    assert py_st["num_explicit_signs"] == cpp_st["num_explicit_signs"], label
    assert py_st["conflict_veto"] == cpp_st["conflict_veto"], label
    assert py_st["is_in_stair_transit"] == cpp_st["is_in_stair_transit"], label
    assert py_st["independent_sign_texts"] == cpp_st["independent_sign_texts"], label

    py_fp = py_st["floor_posterior"]
    cpp_fp = {int(k): float(v) for k, v in cpp_st["floor_posterior"].items()}
    assert set(py_fp.keys()) == set(cpp_fp.keys()), f"{label}: floor_posterior keys mismatch"
    for fl, pv in py_fp.items():
        _update_max_diff(max_diffs, "sprt_floor_posterior", float(pv), cpp_fp[fl])

    py_best = py_st["best_floor_estimate"]
    cpp_best = cpp_st["best_floor_estimate"]
    py_sorted = sorted(py_fp.values(), reverse=True)
    is_unique_top = len(py_sorted) < 2 or (py_sorted[0] - py_sorted[1]) > 1e-12
    if is_unique_top:
        assert py_best == cpp_best, (
            f"{label}: best_floor_estimate py={py_best} cpp={cpp_best}"
        )
    else:
        assert abs(py_fp[py_best] - py_fp[cpp_best]) <= 1e-12, (
            f"{label}: tied top mismatch py={py_best}({py_fp[py_best]}) cpp={cpp_best}({py_fp[cpp_best]})"
        )

    py_gp = py_st["grammar_posterior_full"]
    cpp_gp = {k: float(v) for k, v in cpp_st["grammar_posterior"].items()}
    assert set(py_gp.keys()) == set(cpp_gp.keys()), f"{label}: grammar_posterior keys mismatch"
    for gn, pv in py_gp.items():
        _update_max_diff(max_diffs, "sprt_grammar_posterior", float(pv), cpp_gp[gn])


def run_sprt_parity(cli_path: Path, sprt_cls: Any, norm_fn: Any, tol: float) -> Dict[str, float]:
    max_diffs: Dict[str, float] = {}

    norm_samples = [
        " 201 ",
        "a-201",
        "地下一层",
        "负二层",
        "三层",
        "12 层",
        "B·2",
        "F•3",
        "8_101",
        "0层",
        "",
    ]
    norm_cmds = [f"NORM\t{s}" for s in norm_samples]
    norm_out = _run_cli(cli_path, "sprt", norm_cmds)
    assert len(norm_out) == len(norm_samples)
    for raw, row in zip(norm_samples, norm_out):
        py_v = norm_fn(raw)
        assert py_v == row["value"], f"normalize_sign_text({raw!r}): py={py_v!r} cpp={row['value']!r}"

    scenarios: List[Dict[str, Any]] = [
        {
            "name": "recorded_pattern_3f_336_lock",
            "init": dict(min_floor=-2, max_floor=35, include_zero_floor=False, f_prev=None, elevator_dir=None, prev_floor_texts=[]),
            "ops": [
                ("UPDATE", "3F", (0.0, 0.0), 0.1, 1.55, False, 10.0),
                ("UPDATE", "336", (2.1, 0.4), 0.1, 1.58, False, 14.5),
            ],
        },
        {
            "name": "recorded_pattern_single_3f_pending",
            "init": dict(min_floor=-2, max_floor=35, include_zero_floor=False, f_prev=None, elevator_dir=None, prev_floor_texts=[]),
            "ops": [
                ("UPDATE", "3F", (0.5, 0.2), 0.0, 1.60, False, 5.0),
                ("UPDATE", "3F", (0.7, 0.2), 0.0, 1.60, False, 6.0),
            ],
        },
        {
            "name": "cross_floor_8xxx_up_duration",
            "init": dict(min_floor=-2, max_floor=35, include_zero_floor=False, f_prev=1, elevator_dir="UP", prev_floor_texts=["8101", "8102"], ride_duration_s=6.5),
            "ops": [
                ("UPDATE", "8201", (1.5, 3.0), None, 1.52, False, 1.0),
                ("UPDATE", "8202", (1.5, 5.0), None, 1.54, False, 3.0),
            ],
        },
        {
            "name": "down_direction_and_ocr_confusion",
            "init": dict(min_floor=-2, max_floor=35, include_zero_floor=False, f_prev=5, elevator_dir="DOWN", prev_floor_texts=["501", "502"], ride_duration_s=None),
            "ops": [
                ("UPDATE", "3O1", (0.0, 0.0), 0.0, 1.5, False, 2.0),
                ("UPDATE", "302", (0.0, 0.2), 0.0, 1.5, False, 2.5),  # blocked by disp gate
                ("UPDATE", "302", (0.0, 1.2), 0.0, 1.5, False, 3.5),
            ],
        },
        {
            "name": "stairs_z_reset_3f_to_405",
            "init": dict(min_floor=1, max_floor=12, include_zero_floor=False, f_prev=None, elevator_dir=None, prev_floor_texts=[]),
            "ops": [
                ("UPDATE", "3F", (3.6, -2.1), 0.14, 1.55, False, 1.0),
                ("ODOM_Z", 4.13, False),
                ("UPDATE", "405", (1.9, 4.9), 4.13, 1.55, False, 8.0),
            ],
        },
        {
            "name": "same_elevation_conflict_veto",
            "init": dict(min_floor=1, max_floor=12, include_zero_floor=False, f_prev=None, elevator_dir=None, prev_floor_texts=[]),
            "ops": [
                ("UPDATE", "3F", (0.0, 0.0), 0.0, 1.55, False, 1.0),
                ("UPDATE", "405", (3.0, 0.0), 0.0, 1.55, False, 3.0),
            ],
        },
        {
            "name": "mid_stairs_pending_transit_settle",
            "init": dict(min_floor=1, max_floor=12, include_zero_floor=False, f_prev=None, elevator_dir=None, prev_floor_texts=[]),
            "ops": [
                ("UPDATE", "2F", (0.5, 0.5), 1.6, 1.55, True, 1.0),
                ("UPDATE", "201", (1.5, 1.5), 2.4, 1.55, True, 2.0),
                ("ODOM_Z", 3.4, False),
            ],
        },
        {
            "name": "ff_rr_highrise_and_no_dir_prior",
            "init": dict(min_floor=-2, max_floor=35, include_zero_floor=False, f_prev=14, elevator_dir=None, prev_floor_texts=["1401", "1402"]),
            "ops": [
                ("UPDATE", "1501", (0.0, 0.0), 0.0, 1.55, False, 1.0),
                ("UPDATE", "1502", (2.0, 0.0), 0.0, 1.55, False, 2.0),
            ],
        },
        {
            "name": "basement_and_separate_ground_floor",
            "init": dict(min_floor=-2, max_floor=12, include_zero_floor=False, f_prev=None, elevator_dir=None, prev_floor_texts=[], has_separate_ground_floor=True),
            "ops": [
                ("UPDATE", "地下一层", (0.0, 0.0), 0.0, 1.55, False, 1.0),
                ("UPDATE", "B1", (2.0, 0.0), 0.0, 1.55, False, 2.0),  # lexical dedup
                ("UPDATE", "LG1", (2.0, 0.0), 0.0, 1.55, False, 3.0),
            ],
        },
        {
            "name": "a_prefix_hyphen_and_indel_obs",
            "init": dict(min_floor=-2, max_floor=35, include_zero_floor=False, f_prev=1, elevator_dir="UP", prev_floor_texts=["A101", "A102"]),
            "ops": [
                ("UPDATE", "A-201", (0.0, 0.0), 0.0, 1.55, False, 1.0),
                ("UPDATE", "A202X", (2.0, 0.0), 0.0, 1.55, False, 2.0),
            ],
        },
    ]

    for sc in scenarios:
        cfg = sc["init"]
        extra_kwargs: Dict[str, Any] = {}
        if cfg.get("has_separate_ground_floor"):
            from floor_reasoner.sprt_floor_reasoner import ExplicitFloorGrammar

            extra_kwargs["explicit_grammar"] = ExplicitFloorGrammar(has_separate_ground_floor=True)
        py_r = sprt_cls(
            f_prev=cfg["f_prev"],
            elevator_dir=cfg["elevator_dir"],
            prev_floor_texts=cfg["prev_floor_texts"] or None,
            ride_duration_s=cfg.get("ride_duration_s"),
            min_floor=cfg["min_floor"],
            max_floor=cfg["max_floor"],
            include_zero_floor=cfg["include_zero_floor"],
            **extra_kwargs,
        )

        prev_txt_arg = ",".join(cfg["prev_floor_texts"]) if cfg["prev_floor_texts"] else "-"
        cmds = [
            "\t".join(
                [
                    "INIT",
                    str(cfg["min_floor"]),
                    str(cfg["max_floor"]),
                    _fmt_opt(cfg["include_zero_floor"]),
                    "0.9",
                    "2",
                    "0.45",
                    "2.2",
                    _fmt_opt(cfg["f_prev"]),
                    _fmt_opt(cfg["elevator_dir"]),
                    prev_txt_arg,
                    _fmt_opt(cfg.get("ride_duration_s")),
                    _fmt_opt(cfg.get("has_separate_ground_floor", False)),
                ]
            )
        ]
        st_init = dict(py_r.get_status())
        st_init["grammar_posterior_full"] = py_r.get_grammar_posterior()
        py_outputs: List[Tuple[str, Dict[str, Any]]] = [("INIT", st_init)]

        for op in sc["ops"]:
            if op[0] == "UPDATE":
                _, raw_text, xy, oz, zh, transit, ts = op
                ox, oy = (xy[0], xy[1]) if xy is not None else (None, None)
                cmds.append(
                    "\t".join(
                        [
                            "UPDATE",
                            raw_text,
                            _fmt_opt(ox),
                            _fmt_opt(oy),
                            _fmt_opt(oz),
                            _fmt_opt(zh),
                            _fmt_opt(transit),
                            _fmt_opt(ts),
                        ]
                    )
                )
                st_upd = dict(
                    py_r.update(
                        raw_text=raw_text,
                        odom_xy=xy,
                        odom_z=oz,
                        z_height_m=zh,
                        timestamp=ts,
                        is_in_stair_transit=transit,
                    )
                )
                st_upd["grammar_posterior_full"] = py_r.get_grammar_posterior()
                py_outputs.append(("UPDATE", st_upd))
            elif op[0] == "ODOM_Z":
                _, z_val, transit = op
                cmds.append("\t".join(["ODOM_Z", _fmt_opt(z_val), _fmt_opt(transit), "1"]))
                ev = py_r.notify_odom_z(z_val, is_in_stair_transit=transit)
                py_outputs.append(("ODOM_Z", {"reset": ev is not None, "event": ev, "state": py_r.state, "epoch": py_r.epoch}))
                st_after = dict(py_r.get_status())
                st_after["grammar_posterior_full"] = py_r.get_grammar_posterior()
                py_outputs.append(("STATUS", st_after))

        cpp_outputs = _run_cli(cli_path, "sprt", cmds)
        assert len(cpp_outputs) == len(py_outputs), f"{sc['name']}: len mismatch"
        for idx, ((tag, py_obj), cpp_obj) in enumerate(zip(py_outputs, cpp_outputs)):
            label = f"{sc['name']}[{idx}:{tag}]"
            assert tag == cpp_obj["tag"], label
            if tag == "ODOM_Z":
                assert py_obj["reset"] == cpp_obj["reset"], label
                assert py_obj["state"] == cpp_obj["state"], label
                assert py_obj["epoch"] == cpp_obj["epoch"], label
                if py_obj["reset"]:
                    assert py_obj["event"]["dir"] == cpp_obj["dir"], label
                    assert py_obj["event"]["cleared_signs"] == cpp_obj["cleared_signs"], label
                    _update_max_diff(max_diffs, "sprt_reset_dz", round(cpp_obj["dz_m"], 3), py_obj["event"]["dz_m"])
            else:
                _compare_sprt_status(py_obj, cpp_obj, label, max_diffs)

    for k, v in max_diffs.items():
        assert v < tol, f"SPRT parity {k} exceeded tol={tol}: max_diff={v}"
    return max_diffs


def _synth_trapezoid(
    a_mag: float,
    t_accel: float,
    t_const: float,
    dt: float,
    direction: float,
    t_start: float = 100.0,
) -> List[Tuple[float, float]]:
    segs = [
        (2.5, 0.0),
        (t_accel, direction * a_mag),
        (t_const, 0.0),
        (t_accel, -direction * a_mag),
        (2.5, 0.0),
    ]
    samples: List[Tuple[float, float]] = []
    t = t_start
    for dur, a_val in segs:
        n = int(round(dur / dt))
        for _ in range(n):
            samples.append((t, a_val))
            t += dt
    return samples


def run_vz_parity(cli_path: Path, fsm_cls: Any, tol: float) -> Dict[str, float]:
    import random

    max_diffs: Dict[str, float] = {}
    cases: List[Dict[str, Any]] = []

    # 1. Smooth UP and DOWN rides
    for name, direction, a_mag, t_accel, t_const in [
        ("smooth_up_4m", 1.0, 0.80, 1.5, 1.8333),
        ("smooth_down_4m", -1.0, 0.80, 1.5, 1.8333),
        ("smooth_up_12m", 1.0, 0.80, 2.0, 5.5),
        ("smooth_down_12m", -1.0, 0.80, 2.0, 5.5),
    ]:
        rows = [
            (t, 0.0, 0.0, 9.81 + az, 0.0, 0.0, 0.0, True, None)
            for t, az in _synth_trapezoid(a_mag, t_accel, t_const, 0.005, direction)
        ]
        cases.append({"name": name, "cfg": (True, 0.14, None, 4.0), "rows": rows})

    # 2. Vibration spikes (static + down ride)
    rng = random.Random(2026)
    vib_rows = []
    t = 200.0
    dt = 0.0025
    for i in range(int(6.0 / dt)):
        t += dt
        spike = (30.0 if (i // 17) % 2 == 0 else -30.0) if (i % 17 == 0) else rng.gauss(0.0, 0.8)
        vib_rows.append((t, 0.0, 0.0, 9.81 + spike, 0.0, 0.0, 0.0, True, None))
    ride_d = _synth_trapezoid(0.75, 1.6, 1.9, dt, -1.0, t_start=0.0)
    for idx, (tr, az) in enumerate(ride_d):
        spike = (25.0 if (idx // 23) % 2 == 0 else -25.0) if (idx % 23 == 0) else rng.gauss(0.0, 0.6)
        vib_rows.append((t + tr, 0.0, 0.0, 9.81 + az + spike, 0.0, 0.0, 0.0, True, None))
    cases.append({"name": "vibration_spikes_down", "cfg": (True, 0.16, None, 4.0), "rows": vib_rows})

    # 3. Auto-scaled g units + handheld jitter
    rng_g = random.Random(7)
    g_rows = []
    for tr, az in _synth_trapezoid(0.60, 1.5, 2.5, 0.005, 1.0):
        a_g = (9.81 + az + rng_g.gauss(0.0, 0.35)) / 9.81
        g_rows.append((tr, 0.0, 0.0, a_g, 0.0, 0.0, 0.02, True, None))
    cases.append({"name": "g_units_jitter_up", "cfg": (True, 0.16, None, 4.0), "rows": g_rows})

    # 4. Door reopen idle exit + quaternion-assisted short ride
    door_rows = [(50.0 + 0.005 * (i + 1), 0.0, 0.0, 9.81, 0.0, 0.0, 0.0, True, None) for i in range(800)]
    door_rows.append((54.005, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0, False, None))
    cases.append({"name": "door_reopen_idle", "cfg": (True, 0.16, False, 4.0), "rows": door_rows})

    # 5. Tilted quaternion path (roll = 0.25 rad)
    roll = 0.25
    qx, qy, qz, qw = math.sin(roll / 2.0), 0.0, 0.0, math.cos(roll / 2.0)
    quat_rows = []
    for tr, az in _synth_trapezoid(0.80, 1.5, 2.0, 0.005, 1.0):
        a_tot = 9.81 + az
        # Body vector such that Rx(roll) @ a_body == [0, 0, a_tot]
        quat_rows.append((tr, 0.0, math.sin(roll) * a_tot, math.cos(roll) * a_tot, 0.0, 0.0, 0.01, True, (qx, qy, qz, qw)))
    cases.append({"name": "odom_quat_up", "cfg": (True, 0.16, False, 4.0), "rows": quat_rows})

    for case in cases:
        enable_lpf, tau_lpf_s, acc_in_g, az_clip = case["cfg"]
        py_fsm = fsm_cls(
            enable_lpf=enable_lpf,
            tau_lpf_s=tau_lpf_s,
            acc_in_g=acc_in_g,
            az_clip_m_s2=az_clip,
        )
        cmds = ["\t".join(["INIT", _fmt_opt(enable_lpf), _fmt_opt(tau_lpf_s), _fmt_opt(acc_in_g), _fmt_opt(az_clip)])]
        py_events: List[Dict[str, Any]] = []
        for ts, ax, ay, az, gx, gy, gz, in_cabin, quat in case["rows"]:
            ev = py_fsm.update(ts, [ax, ay, az], [gx, gy, gz], in_cabin=in_cabin, odom_quat_xyzw=quat)
            if ev is not None:
                py_events.append(ev)
            parts = [
                "STEP",
                f"{ts:.17g}",
                f"{ax:.17g}",
                f"{ay:.17g}",
                f"{az:.17g}",
                f"{gx:.17g}",
                f"{gy:.17g}",
                f"{gz:.17g}",
                "1" if in_cabin else "0",
            ]
            if quat is not None:
                parts.extend([f"{v:.17g}" for v in quat])
            cmds.append("\t".join(parts))
        cmds.append("SUMMARY")

        out = _run_cli(cli_path, "vz", cmds)
        cpp_events = [r for r in out if r["tag"] == "EVENT"]
        cpp_sum = next(r for r in out if r["tag"] == "SUMMARY")

        assert len(cpp_events) == len(py_events), (
            f"{case['name']}: event count py={len(py_events)} cpp={len(cpp_events)}"
        )
        for idx, (pe, ce) in enumerate(zip(py_events, cpp_events)):
            label = f"{case['name']}[ev{idx}]"
            assert pe["event"] == ce["event"], f"{label}: event mismatch"
            assert abs(pe["stamp_s"] - round(ce["stamp_s"], 3)) <= 1e-12, label
            if pe["event"] == "ELEVATOR_MOVING":
                assert pe["dir"] == ce["dir"], label
                _update_max_diff(max_diffs, "vz_moving_vz_rounded", pe["vz_m_s"], round(ce["vz_m_s"], 3))
                _update_max_diff(max_diffs, "vz_moving_var_rounded", pe["vz_var"], round(ce["vz_var"], 5))
            elif pe["event"] == "ELEVATOR_STOPPED":
                assert pe["dir"] == ce["dir"], label
                assert pe["reason"] == ce["reason"], label
                _update_max_diff(max_diffs, "vz_ride_duration_rounded", pe["ride_duration_s"], round(ce["ride_duration_s"], 3))
                _update_max_diff(max_diffs, "vz_raw_dz_rounded", pe["raw_dz_m"], round(ce["raw_dz_m"], 3))
                _update_max_diff(max_diffs, "vz_zupt_dz_rounded", pe["zupt_dz_m"], round(ce["zupt_dz_m"], 3))
                _update_max_diff(max_diffs, "vz_v_peak_rounded", pe["v_peak_m_s"], round(ce["v_peak_m_s"], 3))
                _update_max_diff(max_diffs, "vz_v_end_drift_rounded", pe["v_end_drift_m_s"], round(ce["v_end_drift_m_s"], 3))
                _update_max_diff(max_diffs, "vz_dyaw_rounded", pe["ride_dyaw_rad"], round(ce["ride_dyaw_rad"], 5))
                _update_max_diff(max_diffs, "vz_confidence_rounded", pe["confidence"], round(ce["confidence"], 3))

        assert py_fsm.phase == cpp_sum["phase"], f"{case['name']}: phase mismatch"
        assert py_fsm.rides_completed == cpp_sum["rides_completed"], f"{case['name']}: rides_completed mismatch"
        _update_max_diff(max_diffs, "vz_final_az_lpf", py_fsm.az_lpf, cpp_sum["az_lpf"])
        _update_max_diff(max_diffs, "vz_final_vz_est", py_fsm.vz_est, cpp_sum["vz_est"])
        _update_max_diff(max_diffs, "vz_final_vz_var", py_fsm.vz_var, cpp_sum["vz_var"])
        _update_max_diff(max_diffs, "vz_final_az_bias_est", py_fsm.az_bias_est, cpp_sum["az_bias_est"])

    for k, v in max_diffs.items():
        assert v < tol, f"VzFSM parity {k} exceeded tol={tol}: max_diff={v}"
    return max_diffs


def main() -> int:
    parser = argparse.ArgumentParser(description="Golden-trace parity check for floor_core C++20 vs Python floor_reasoner.")
    parser.add_argument("--cli", type=Path, required=True, help="Path to compiled floor_core_parity_cli binary.")
    parser.add_argument(
        "--floor-reasoner-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
        help="Repository root containing floor_reasoner/.",
    )
    parser.add_argument("--tol", type=float, default=1e-6, help="Maximum allowed absolute error.")
    args = parser.parse_args()

    cli_path = args.cli.resolve()
    root = args.floor_reasoner_root.resolve()
    if not cli_path.is_file():
        print(f"ERROR: CLI binary not found: {cli_path}", file=sys.stderr)
        return 1
    if not (root / "floor_reasoner" / "sprt_floor_reasoner.py").is_file():
        print(f"ERROR: floor_reasoner package not found under: {root}", file=sys.stderr)
        return 1

    sys.path.insert(0, str(root))
    from floor_reasoner.elevator_vz_fsm import VzVarianceElevatorFSM
    from floor_reasoner.sprt_floor_reasoner import SPRTFloorReasoner, normalize_sign_text

    sprt_diffs = run_sprt_parity(cli_path, SPRTFloorReasoner, normalize_sign_text, args.tol)
    vz_diffs = run_vz_parity(cli_path, VzVarianceElevatorFSM, args.tol)

    print("SPRT parity max |delta|:")
    for k, v in sorted(sprt_diffs.items()):
        print(f"  {k}: {v:.3e}")
    print("VzFSM parity max |delta|:")
    for k, v in sorted(vz_diffs.items()):
        print(f"  {k}: {v:.3e}")
    overall_max = max(list(sprt_diffs.values()) + list(vz_diffs.values()) + [0.0])
    print(f"PARITY PASS: overall max |delta| = {overall_max:.3e} < {args.tol:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
