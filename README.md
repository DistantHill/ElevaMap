<div align="center">

<h1>ElevaMap</h1>

<p>Barometer-free floor semantics and elevator-robust Z tracking for multi-floor LiDAR-inertial SLAM</p>

<p>
  <a href="cpp/floor_core/README.md"><img src="https://img.shields.io/badge/Core-C%2B%2B20%20Zero%20Deps-1D5B9B?style=flat-square" alt="Core C++20 Zero Deps"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Supervisor-Python%203.10%2B-1D5B9B?style=flat-square" alt="Supervisor Python 3.10+"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/ROS%202-Humble-1D5B9B?style=flat-square" alt="ROS 2 Humble"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Tests-CTest%202%20%7C%20Pytest%2047-1F7A5C?style=flat-square" alt="Tests CTest 2 | Pytest 47"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.1-64748B?style=flat-square" alt="License MITNC-1.1"></a>
</p>

<p>Edge perception is implemented and bag-validated. Cloud navigation via <code>LingBot-Map</code> V1 and <code>LingBot-Navi</code> is planned.</p>

<p>
  <a href="#multi-floor-results">Results</a> &middot;
  <a href="#overview">Overview</a> &middot;
  <a href="#benchmarks">Benchmarks</a> &middot;
  <a href="#companion-repos">Companion Repos</a> &middot;
  <a href="#roadmap">Roadmap</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#limitations">Limitations</a> &middot;
  <a href="#license">License</a>
</p>

</div>

---

## Multi-Floor Results

### Real-World Indoor Run

<p align="center">
  <img src="docs/media/hero_real.gif" alt="Real-world single Odin1 indoor run showing dynamic 1F-5F SPRT floor locking, closed-cabin elevator transition, and Z-axis point-cloud map" width="100%">
</p>

Single Odin1 recording `20261228_143512` running the full floor-semantics stack end to end: dynamic `1F–5F` SPRT posteriors lock `4F`, a closed-cabin elevator ride down is tracked by `L2`, `L3`, and `VzFSM` at `-4.34 m` against a `-4.22 m` reference, and the system re-locks `3F` for `2` of `2` floors locked. Watch the [full real-world MP4](https://github.com/DistantHill/ElevaMap/releases/download/v1.0.0/hero_real.mp4).

### Gazebo 3-Floor Simulation

<p align="center">
  <img src="docs/media/hero_sim.gif" alt="Gazebo 3-floor corridor simulation passing 6/6 multi-floor verification checks with sequential floor locking and Z-axis alignment" width="100%">
</p>

Headless Gazebo 3-floor corridor simulation: **6 of 6 verification checks passed**, locking `2F` and `3F` in sequence with Z-axis alignment. Watch the [full simulation MP4](https://github.com/DistantHill/ElevaMap/releases/download/v1.0.0/hero_sim.mp4).

<details>
<summary>Run details</summary>

- Real-world run `odin1/20261228_143512`: single bag, single clock, progressing from uniform `8.3%` across `1F–5F` to `3F` `PENDING` at `93.7%`, stair Z-reset up, `4F` `TRANSIT` at `97.4%`, `LOCKED 4F` at `99.9%` under `F_RR`, closed-elevator `w02` ride down with `L2`, `L3`, and `VzFSM` `zupt_dz = -4.336 m` vs `-4.217 m` reference, and `LOCKED 3F` at `99.9%`.
- Replay settings disclosed: `ocr_stride_s = 0.35`, `min_laplacian_var = 12.0`, and `max_angular_vel_rad_s = 2.5 rad/s`; under the default `0.35 rad/s` gate, Go2 trot body oscillation filtered `180` of `246` OCR frames. Vending signage is blurred; no GPS or site names appear.
- Simulation run `case1_standard`: clean headless re-run under loopback DDS isolation, max `|Z_err|` `0.120 m`, locking `2F` and `3F` under grammar `F_RR`. It is separate from Benchmark 2; `fastlivo_mapping` logged expected `rc=-11` SIGSEGV exits during `in_cabin_stationary_pre_accel` submap cuts.

</details>

---

## Overview

ElevaMap tells a LiDAR-inertial SLAM stack which floor it is on, without a barometer. It reads doorplate numbers from RGB frames with zero-training OCR and accumulates them with a sequential probability ratio test. When an elevator ride changes the floor, it cuts a new submap. Rides are detected from LiDAR geometry, door and sticker cues, and an optional IMU vertical-velocity state machine that keeps the Z axis consistent across rides. ElevaMap is read-only: it supervises SLAM and publishes floor labels and submap manifests, never locomotion commands.

The core math also ships as a clean-room, zero-dependency C++20 reference library. The live robot supervisor is Python on ROS 2 Humble. A cloud layer combining `LingBot-Map` V1 and `LingBot-Navi` is planned and not implemented. The license, `MITNC-1.1`, is source-available and not OSI-approved open source; it excludes the parties named in Section 2 of [LICENSE](LICENSE).

<p align="center">
  <img src="docs/media/system_overview_io.png" alt="ElevaMap inputs, ROS 2 Python and C++20 hub, and implemented versus planned outputs" width="100%">
</p>

Inputs, hub, and outputs overview. Cards marked **NOW** reflect implemented edge capabilities validated on recorded bags, simulation, or unit and parity tests; **PLANNED** cards mark next-stage cloud semantic navigation that is not yet implemented.

### At a Glance

- **C++20 reference core:** `3,402` of `3,402` unit checks pass; golden-trace parity max delta vs Python is `8.549e-15`.
- **Gazebo 3-floor simulation:** `6` of `6` verification checks pass in all `3` archived cases.
- **Real Odin1 replay, Benchmark 3:** sequence `143512` moves from misbinding `3F` to `LOCKED 4F` with `1` submap cut after fixes.
- **9 real elevator rides, Benchmark 6:** `L3` and `VzFSM` each hit `8` of `9` rides with `0` non-ride hits; `hybrid_or` hits `9` of `9` with `2` non-ride hits.
- **Vs `Elevator-LIO`, Benchmark 5:** `VzFSM` detects `45` of `66` rides against `59` of `66` for C++ `Elevator-LIO`, while running IMU-only on rigid-mount Odin1 sequences where raw `a_std` never fires.

### Glossary

| Term | Meaning |
|---|---|
| `L1` | `CabinEnclosureGate`, LiDAR close-range enclosure ratio hold for at least `3.0 s` |
| `L2` | `SlidingDoorEnterDetector`, localized LiDAR sliding-door close while stationary |
| `L3` | `ElevatorStickerClassifier`, on-demand cabin-entry OCR for elevator safety stickers; up to `3` shots spaced `1.5 s` |
| `a_std` | Windowed accelerometer standard deviation; `legacy_astd` stillness threshold is `< 0.15 m/s²` |
| `VzFSM` | `VzVarianceElevatorFSM`, opt-in gravity-aligned 1D vertical-velocity state machine |
| `F_RR` | Three-digit doorplate grammar: floor digit followed by two-digit room number |
| Misbinding | Committing a floor lock to the wrong floor index |

### Repository Layers

| Layer | Path | Runtime Scope | Key Contents |
|---|---|---|---|
| Core C++20 | `cpp/floor_core/` | ROS-free | `sprt.hpp`, `elevator_vz_fsm.hpp`, `gravity_level.hpp`, CTest parity |
| Core Python | `floor_reasoner/`, `tests/` | ROS-free | `SPRTFloorReasoner`, OCR spotter, elevator gates, `VzFSM`, 47 pytest |
| Simulation | `sim/` | Asset gen | `gazebo_signs/`, `generate_doorplate_textures.py` |
| ROS 2 Wrapper | `ros/` | ROS 2 Humble | `handhold_floor_submap_manager.py`, `odin1_floor_submap_manager.py`, `run_handhold_floor_manager.sh` |
| Offline Eval CLI | `tools/` | Optional `rosbag2_py` | `eval_handhold_bag.py` |

Reference calibration examples reside under `configs/`, including `configs/odin1_calib_example.yaml` and the minimal numeric extrinsics snapshot `configs/handhold_extrinsics_example.yaml`.

### Sensor Support Matrix

| Rig | Sensors | Geometry Backend | OCR Image Source | Validation Status |
|---|---|---|---|---|
| Odin1 + Jetson Orin Nano | dToF + 400 Hz IMU + FishPoly 1600x1296 | `odin1-fast-lio` LIO-only, or `/odin1/odometry` | `/odin1/image/compressed` into ElevaMap | Deployed and MCAP-verified |
| Mid-360 + Global-Shutter RGB | Livox Mid-360 + `bayer_gbrg8` camera | External `FAST-LIVO2` fork | `/mid360/camera/image` into ElevaMap | Adapter unit-tested; no real-bag floor lock |
| Gazebo 3-Floor Sim | Simulated LiDAR + IMU + RGB doorplates | `FAST-LIVO2` with `streaming_en` | Simulated RGB into ElevaMap | Sim-only, 6/6 per case |

Floor recognition always runs inside **ElevaMap**, not inside `odin1-fast-lio`. `odin1-fast-lio` is a geometry-only LIO backend: LiDAR and IMU in, odometry out, with no VIO and no floor detection. The Odin1 RGB stream `/odin1/image/compressed` goes straight into ElevaMap for OCR and SPRT, so a single Odin1 runs the full floor stack. `FAST-LIVO2` streaming submap export defaults to `streaming_en: false` and has no real-bag run yet.

---

## System Pipeline

```mermaid
flowchart LR
    subgraph EDGE["Edge Stack — Implemented"]
        direction TB
        SL["LiDAR + IMU topics\nMid-360 / Odin1 cloud_raw + imu"] --> O["FAST-LIVO2 / odin1-fast-lio\nexternal GPL-2.0 geometry backends"]
        SC["RGB camera topic\n/odin1/image/compressed or /mid360/camera/image"] --> V["Async RapidOCR\n3D height 1.10-2.35 m"]
        SL --> G["L1 / L2 / L3 + opt-in VzFSM\nread-only elevator gates"]
        V --> R["Python floor_reasoner\nSPRT deferred lock"]
        G --> M["Submap Supervisor\nmanifest + cut trigger"]
        O --> M
        R --> M
        C["cpp/floor_core\nC++20 reference, zero deps"]
    end

    subgraph CLOUD["Cloud Semantics — Planned, Not Implemented"]
        direction TB
        LM["LingBot-Map V1\nApache-2.0 metric map"]
        LN["Persistent LingBot-Navi\nFastAPI / WebSocket target 1-2 s"]
        M2["Map2SLAM optional fallback\nApache-2.0, sm_89 only"]
    end

    subgraph DOWN["Downstream Execution"]
        direction TB
        GZ["Gazebo 3-Floor Sim\nmapping live, cloud nav planned"]
        GP["Go2 Pro Dry-Run\nplanned, arm_motors=false"]
    end

    M -. "planned per-floor memory.npz" .-> LM
    M -. "planned" .-> LN
    M -. "optional fallback" .-> M2
    LM -.-> LN
    LN -. "planned waypoints / frontiers" .-> GZ
    LN -. "planned read-only overlay" .-> GP

    classDef impl fill:#EFF6FF,stroke:#1D5B9B,stroke-width:1.6px,color:#1E293B;
    classDef core fill:#ECFDF5,stroke:#1F7A5C,stroke-width:1.6px,color:#1E293B;
    classDef plan fill:#F8FAFC,stroke:#64748B,stroke-width:1.4px,stroke-dasharray:5 4,color:#334155;
    class SL,SC,O,G,V,R,M impl;
    class C core;
    class LM,LN,M2,GZ,GP plan;
```

See the [Glossary](#glossary) for `L1`, `L2`, `L3`, `a_std`, and `VzFSM`.

1. **Perception and gating:** motion, angular-velocity, text-pattern, and `1.10–2.35 m` 3D mounting-height gates filter `RapidOCR` detections, while `L1`, `L2`, and on-demand `L3` trigger pre-acceleration submap cuts with zero idle OCR load.
2. **Deferred SPRT binding:** `SPRTFloorReasoner` maintains a joint posterior over floors and pluggable grammars `F_RR`, `FF_RR`, `P_F_RR`, and `EXPLICIT`, requiring at least two spatially deduplicated signs and `max P >= 0.90` before locking.
3. **Opt-in `VzFSM` mode:** in the Odin1 supervisor, `--elevator-imu-mode legacy_astd` preserves raw `a_std < 0.15 m/s²` cabin stillness as the default; opt-in `vz_fsm` and `hybrid_or` add gravity-aligned vertical-velocity variance tracking with endpoint ZUPT for rigid-mount vibration.
4. **Planned cloud boundary:** dashed cloud and Go2 Pro nodes illustrate the planned Roadmap architecture and are not yet implemented.

---

## Benchmarks

### 1. Synthetic 600-Episode Monte Carlo System Ablation

| OCR Noise % | Method | Misbinding Rate % ↓ | Mean Doors ↓ | Prefix 8xxx Acc % ↑ |
|---:|---|---:|---:|---:|
| 0 | Single-Frame Greedy | 81.0 | — | <15.0 |
| 0 | Deferred SPRT No Prior | 7.5 | — | — |
| 0 | Full System | **0.0** | **2.00** | **100.0** |
| 10 | Full System | **0.5** | **2.15** | **100.0** |
| 20 | Full System | **2.5** | **2.44** | **95.0** |

Synthetic Monte Carlo simulation with `200` trials per noise level, not a robot measurement. Full System adds height and text-pattern gating, a grammar prior, and deferred SPRT; `Mean Doors` counts independent doors observed before locking, and `Prefix 8xxx Acc` measures accuracy on `8`-prefixed room numbers such as `8101`. A dash means the baseline did not record that metric.

### 2. Archived 3-Floor Gazebo Simulation Cases

| Case | Scenario | Max Abs Z Err m ↓ | Verdict Checks ↑ |
|---|---|---:|---:|
| `case1_standard` | `F_RR` | 0.075 | **6/6** |
| `case2_prefix8` | `P_F_RR` | 0.078 | **6/6** |
| `case3_distractors` | Distractor Reject | 0.121 | **6/6** |

Each row is an independent archived GUI run over floor slabs at `0.00`, `+3.20`, and `+6.40 m`, read from `demo_metrics.json`. In `case1_standard`, `fastlivo_mapping` exited with `rc=-11` SIGSEGV during shutdown. The fresh headless simulation run above is reported separately.

<details>
<summary>Point totals and JSON details</summary>

- `case1_standard`: `686,638` total points, split `237,463` on `1F`, `288,016` on `2F`, and `161,159` on `3F`.
- `case2_prefix8`: `127,595` total points, split `45,187` on `1F`, `48,222` on `2F`, and `34,186` on `3F`; `1F` OCR memory recorded `3102` and `8101`, and `B201` was read as `8201`.
- `case3_distractors`: `120,074` total points, split `40,761` on `1F`, `44,067` on `2F`, and `35,246` on `3F`.
- Point counts are not summed across rows because each case is an independent run.
- Both `case2_prefix8` and `case3_distractors` store verdict flags under the typoed JSON key `"verdict_ checks"`; all six checks are `true` in every case.

</details>

### 3. Real Go2 Odin1 MCAP Verification — Baseline vs Fixes

| Sequence | Dur min | Metric | Baseline | After Fixes |
|---|---:|---|---:|---:|
| `142901` | 4.8 | Doorway `in_cabin` FP ↓ | 1 | **0** |
| `142901` | 4.8 | SPRT Lock | LOCKED 3F | LOCKED 3F |
| `142901` | 4.8 | SPRT Posterior ↑ | 0.9989 | 0.9989 |
| `142901` | 4.8 | Max Enqueue Latency ms ↓ | 5.26 | **1.87** |
| `142901` | 4.8 | Finite PCD Points | 4.86M | 4.86M |
| `143512` | 6.0 | Corridor `in_cabin` FP ↓ | 4 | **0** |
| `143512` | 6.0 | SPRT Outcome | Misbind 3F | **LOCKED 4F** |
| `143512` | 6.0 | SPRT Posterior ↑ | 0.9263 | **0.9975** |
| `143512` | 6.0 | Submap Cuts ↑ | 0 | **1** |
| `145004` | 16.1 | Distractors Rejected | 149 | — |
| `145004` | 16.1 | SPRT Outcome | PENDING | Uncut Ride Diverged |

Replay of real Go2 Odin1 MCAP bags before and after the `L2` and `L3` door and sticker supervision, stair Z-reset, and cabin hysteresis fixes. Sequence `143512` locks `4F` and cuts the submap once, while `145004` still diverges on an uncut ride at `868.7 s`. Benchmark 6 replays the same Odin1 bags offline at `1 Hz` and leaves `143512` in `PENDING`.

<details>
<summary>Reproducibility details</summary>

- Baseline `142901` SE3 RMSE against Odin1 odometry was `0.149 m`.
- In `143512`, `LOCKED 4F` used doors `405` and `435`, splitting cleanly into `submap_01` at `4.55M` finite points and `submap_02` at `606k` finite points; baseline `a_std > 0.5` produced zero cuts.
- In `145004`, baseline rejected `149` of `149` distractors with posteriors `2F: 0.57` and `3F: 0.43`.

</details>

### 4. 4-Layer Elevator Recognition Cascade Probe

| Stage | TP ↑ | FP ↓ | FN ↓ | TN ↑ | Precision % ↑ | Recall % ↑ | F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L1` raw >= 1.5 s | 7 | 11 | 0 | 0 | 38.9 | 100.0 | 0.560 |
| `L1` hold >= 3.0 s | 7 | 6 | 0 | 5 | 53.8 | 100.0 | 0.700 |
| `L1` + 3D Box/Ceil | 0 | **0** | 7 | **11** | 0.0 | 0.0 | 0.000 |
| `L1` + `L2` Door Close | 6 | 1 | 1 | 10 | 85.7 | 85.7 | 0.857 |
| `L1` + `L2` dxy < 0.8 m | 6 | **0** | 1 | **11** | **100.0** | 85.7 | **0.923** |
| `L1` + `L3` Strict OCR | 6 | **0** | 1 | **11** | **100.0** | 85.7 | **0.923** |

Small-sample probe over `18` visually verified forward-facing Odin1 dToF windows, with `7` rides and `11` non-rides. The 3D box and ceiling check scores `0` of `7` because the dToF cone faces forward; on 360-degree Mid-360 scans it hit `46` of `61`. Side-wall ride `145004_w08` is missed by `L2` and `L3` and recovered by `VzFSM` at `+4.117 m` against a `+4.01 m` reference.

<details>
<summary>Subset notes</summary>

On an earlier `13`-clip Mid-360 subset, the 3D box and ceiling check hit `36` of `46` windows, or `78.3%`, compared with `46` of `61`, or `75.4%`, across all clips.

</details>

### 5. Public `Elevator-LIO` 20-Bag Ablation vs Lightweight `VzFSM`

`Elevator-LIO` leads on round-trip metric closure; `VzFSM` is IMU-only and works on rigid-mount Odin1 sequences where raw `a_std` never fires.

| Config | Rides Hit of 66 ↑ | Ride Rate % ↑ | Median Err m ↓ | MAE m ↓ | Odin1 Hits of 7 ↑ | Odin1 FP of 2 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| A. Legacy Ours | — | — | 0.374 | — | 0 | — |
| B. `Elevator-LIO` | **59** | **89.4** | **0.012** | — | — | — |
| C1. `VzFSM` no-LPF | 36 | 54.5 | 0.102 | **0.132** | **7** | **0** |
| C2. `VzFSM` LPF 0.16 s | 45 | 68.2 | 0.085 | 0.223 | **7** | **0** |
| D. Full Fusion | 45 | 68.2 | 0.266 | — | **7** | — |

Evaluated on `20` public `Elevator-LIO` clips with `66` reference rides; `Dormitory4.bag` is excluded from the denominator because upstream `auto_door` diverged. The Odin1 columns evaluate `100 Hz` cabin slices from the 3-bag Benchmark 3 subset spanning `7` rides and `2` negative windows, whereas Benchmark 6 evaluates all `6` bags at `400 Hz` across `9` rides. Error definitions differ by row family: B reports round-trip median net delta Z, C1 and C2 report per-ride median and MAE, and A and D report per-sequence `net_dz` error median. Compare error values within one definition family only.

<details>
<summary>Clip divergences, camera bags, and auxiliary counts</summary>

- `Dormitory4.bag`: upstream `auto_door` diverged to `-816,743.96 m` with zero self-exit commits; our pipeline detected `L1=5`, `L2=4`, and `Vz=3` rides at `5.96`, `-63.403`, and `-6.008 m`.
- Across all `20` clips, upstream `Elevator-LIO@61e1546` experienced `n_diverged_true = 3` under `auto_door`: `Mall1` at `-12.47 m` with `2/7` auto vs `7/7` and `+0.0009 m` manual flag, `Campus1` at `-56,833.86 m` with `0/2` auto vs `2/2` and `+0.0998 m` manual flag, and `Dormitory4` with no manual flag.
- Legacy Ours recorded `14` stationary and `58` ZUPT windows; Full Fusion recorded `L1=61` with `46/61` on 360-degree scans and `L2/3=11`.
- Only `2` of `20` clips include cameras: `Mall2.bag` at luma `29.7` spotted `B2` at `z=1.59 m`, `P=98.5%`, `EXPLICIT`, rejected `50` distractors, and stayed `PENDING 1/2`; `Office3.bag` at luma `101.0` across `5,516` frames rejected `11/11` blurred low-height safety stickers with zero false locks.

</details>

### 6. Self-Recorded Go2 Dual-Jetson Paired Bags

Machine-readable summary: [`docs/benchmarks/self_5pairs_combined_summary.json`](docs/benchmarks/self_5pairs_combined_summary.json). All recall values below span a small sample of `n = 9` real elevator rides.

#### Mid-360 Recorded `FAST-LIVO2` vs Upstream `Elevator-LIO`

| Sequence | Scenario | Dur s | `FAST-LIVO2` Status | `FAST-LIVO2` Net ΔZ m | `Elevator-LIO` Rate Hz | `Elevator-LIO` Status | `Elevator-LIO` Net ΔZ m | `in_ele` s | Exit Commits |
|---|---|---:|---|---:|---:|---|---:|---:|---:|
| `142901` | Flat 3F | 290 | Converged | -0.258 | 2.0 | False cabin lock | -1.901 | 280.6 | 0 |
| `143512` | Stairs and elev | 361 | Converged | 2.748 | 2.0 | Diverged | -493356.8 | 69.3 | 0 |
| `161815` | Flat and stairs | 225 | Diverged in bag | -95375.6 | 2.0 | False cabin lock | -2.158 | 221.7 | 0 |
| `162341` | Stairs and elev | 295 | Diverged in bag | -1003553.8 | 2.0 | Diverged | -89591.5 | 262.2 | 0 |
| `164609` | Multi-floor drop | 598 | Missed drop | 6.355 | 1.0 | Converged | -4.892 | 55.2 | 1 |

Upstream `Elevator-LIO@61e1546` replayed on self-recorded Mid-360 IMU bags using `m/s²` at `205–209 Hz`. Sequence `143512` contains a real `2.73 s` IMU and LiDAR blackout; `FAST-LIVO2` stayed converged while `Elevator-LIO` jumped at `41.2 s` and diverged. Only `164609` produced an `Elevator-LIO` exit commit.

<details>
<summary>Gap and fallback details</summary>

- In `143512`, the raw Mid-360 MCAP blackout spans `t_rel = 39.96–42.69 s`, matching a `40.90–43.60 s` `FAST-LIVO2` odometry gap.
- Sequence `162341` has zero bag gaps with max `dt = 0.104 s`, yet `Elevator-LIO` diverged at `t = 185.4 s`.
- Sequence `164609` dropped `10.55%` of frames at rate `2.0`, so rate `1.0` auto-fallback is reported with exit commit `ΔZ = -9.557 m`.

</details>

#### Single Odin1 Replay Across Paired Sequences and `145004`

| Sequence | Dur s | Net ΔZ m | Z Span m | Legacy | `L2` | `L3` | `VzFSM` | SPRT Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `142901` | 289.4 | 0.035 | 0.203 | 0 | 0 | 0 | 0 | LOCKED 3F |
| `143512` | 361.3 | -0.209 | 4.624 | 0 | 1 | 1 | 1 | PENDING |
| `161815` | 224.4 | 0.017 | 1.069 | 0 | 1 | 0 | 0 | PENDING |
| `162341` | 294.6 | -0.006 | 5.529 | 0 | 2 | 1 | 1 | PENDING |
| `164609` | 597.6 | -0.517 | 14.556 | 0 | 1 | 1 | 0 | PENDING |
| `145004` | 964.9 | 14.069 | 24.255 | 0 | 5 | 5 | 6 | PENDING |

Same bags as Benchmark 3, replayed offline at `1 Hz` on `floor_vision_lab@9eef641`, so Benchmarks 3 and 6 are not independent. Sequence `143512` stays `PENDING` at `1 Hz` here but locks `4F` at `2 Hz` in Benchmark 3.

<details>
<summary>Median `a_std`, stair resets, and per-sequence notes</summary>

- Median `a_std` values in `m/s²`: `142901` `0.591`, `143512` `0.594`, `161815` `0.442`, `162341` `0.160`, `164609` `0.250`, and `145004` `0.520`.
- Stair Z resets: `142901` `0`, `143512` `2`, `161815` `0`, `162341` `1`, `164609` `2`, and `145004` `1`.
- `142901` locked `3F` from `3F` and `336` at `99.77%` confidence; `143512` locked `4F` at `99.75%` under `2 Hz` live replay in Benchmark 3.
- `161815` includes one borderline doorway `L2` false positive at stability `0.445/0.45`; `162341` includes one lobby-wait `L2` hit; `164609` `VzFSM` detected motion without finalizing stop.
- `145004` contains `6` real rides, including side-wall ride `w05` recovered by `VzFSM` at `+4.19 m` against a `+4.02 m` reference.

</details>

#### Single-Odin1 Recall Across `n = 9` Real Elevator Rides

| Detector | True Rides Hit ↑ | Total Rides | Recall % ↑ | Non-Ride Hits ↓ | Divergences ↓ |
|---|---:|---:|---:|---:|---:|
| `legacy_astd` | 0 | 9 | 0.0 | **0** | **0** |
| `L2` | 8 | 9 | 88.9 | 2 | **0** |
| `L3` | 8 | 9 | 88.9 | **0** | **0** |
| `VzFSM` 400 Hz | 8 | 9 | 88.9 | **0** | **0** |
| `hybrid_or` | **9** | 9 | **100.0** | 2 | **0** |

Nine real rides from `6` rigid-mount Odin1 bags. Median `a_std` exceeded `0.15 m/s²` in every bag, so `legacy_astd` never fires; `hybrid_or` is the logical OR of `L2`, `L3`, and `VzFSM`, and both non-ride hits originate from `L2`.

<details>
<summary>Window hold note</summary>

Even `162341_w02`, with `50.7%` of samples below `0.15 m/s²`, failed the continuous `0.40 s` hold required by `legacy_astd`.

</details>

---

## Diagnostic Figures

<details>
<summary>Expand simulation and hardware diagnostic figures</summary>

<br>

![SPRT ablation and 3-floor global Z profile](docs/assets/sprt_ablation_and_multifloor_z_light.png)

![Gazebo and RViz2 3-floor split-screen demo](docs/assets/demo_vnc_split_screen_3floor.png)

![Before vs after stair reset and cabin hysteresis](docs/assets/fix_before_after_light.png)

![4-layer elevator recognition cascade probe](docs/assets/elevator_cascade_l2l3_light.png)

![4-way fusion ablation across 20 Elevator-LIO clips and Go2 Odin1](docs/assets/fusion_ablation_light.png)

![5 self-recorded dual-Jetson paired bags comparing Odin1 and Mid-360](docs/assets/self_5pairs_comparison_light.png)

| Case 1: Blank Wall PENDING | Case 1: 2nd Door LOCKED 2F | Case 2: Prefix 8202 | Case 3: Distractors Rejected |
|---|---|---|---|
| ![Case 1 blank wall pending](docs/assets/demo_case1_blank_wall_pending.png) | ![Case 1 second door locked](docs/assets/demo_case1_second_door_locked.png) | ![Case 2 prefix 8 locked](docs/assets/demo_case2_prefix8_locked.png) | ![Case 3 distractors rejected](docs/assets/demo_case3_distractors_rejected.png) |

| Go2 Odin1 4F Lock | `Mall2.bag` Dark B2 LED | `Office3.bag` Blurred Sticker |
|---|---|---|
| ![Go2 Odin1 4F locked HUD](docs/assets/bag2_l2l3_locked_4f_hud.png) | ![Mall2 dark B2 HUD](docs/assets/mall2_hud_04_t128s.png) | ![Office3 blurred sticker rejected HUD](docs/assets/office3_hud_sample.png) |

</details>

---

## Companion Repos

Because licenses differ across components, GPL-2.0 and GPLv3 repositories live separately and are never vendored or submoduled into this `MITNC-1.1` tree. See [`docs/companion_repos.md`](docs/companion_repos.md) for provenance, ownership, and SPDX details.

| Repository | License | Role | Upstream Base |
|---|---|---|---|
| [`DistantHill/ElevaMap`](https://github.com/DistantHill/ElevaMap/tree/v1.0.0) | `MITNC-1.1` | Umbrella supervisor, `floor_reasoner`, `cpp/floor_core`, benchmarks | This repository |
| [`DistantHill/FAST-LIVO2`](https://github.com/DistantHill/FAST-LIVO2/tree/v1.0.0) | `GPL-2.0-only` | Online 2-DOF gravity prior, canonical Mid-360 YAML | `Robotic-Developer-Road/FAST-LIVO2` |
| [`DistantHill/rpg_vikit`](https://github.com/DistantHill/rpg_vikit/tree/v1.0.0) | `GPLv3` + NC notice | Companion vision utilities required by `FAST-LIVO2` | `Robotic-Developer-Road/rpg_vikit` |
| [`DistantHill/mid360-handhold-kit`](https://github.com/DistantHill/mid360-handhold-kit/tree/v1.0.0) | Mixed `GPL-2.0-only` / `MIT` | Driver and ROS stack, separate `MIT` sync-board firmware, `MIT` IDL stub | Standalone release |
| [`DistantHill/odin1-fast-lio`](https://github.com/DistantHill/odin1-fast-lio/tree/v1.0.0) | `GPL-2.0-only` | Geometry-only `LID_TYPE=5` LIO backend; no VIO or OCR | `hku-mars/FAST_LIO` |

`rpg_vikit` carries unresolved upstream license inconsistencies and a non-commercial README notice, so no commercial-use clearance is promised. `mid360-handhold-kit` supersedes the archived `mid360_agras_t100_lidar_driver` fork and keeps `GPL-2.0-only` packages separate from the `MIT` sync-board firmware.

### Related Work

[`EasyNavigation/StrataSLAM`](https://github.com/EasyNavigation/StrataSLAM) is an `Apache-2.0` multi-floor 3D SLAM stack for ROS 2 producing per-floor and global point clouds. The table below summarizes architectural scope differences neutrally across the two projects.

| Dimension | `EasyNavigation/StrataSLAM` | `ElevaMap` |
|---|---|---|
| Release and License | `v1.3.2`, `Apache-2.0` | `MITNC-1.1` source-available |
| Core Stack | ROS-free C++17, GTSAM, `small_gicp` | Python supervisor, C++20 reference |
| Floor Fusion | 4-DoF `SE(2)×ℝ` geometry | Visual OCR and deferred SPRT |
| Barometer | Optional barometer sensor | Barometer-free |
| Sensor Inputs | 3D LiDAR, RGB-D, 2D laser, IMU, GNSS | 3D LiDAR, IMU, monocular RGB |
| Elevator Handling | Floor manager, `mark_floor_change` | L1–L3 gates, opt-in `VzFSM` |
| Floor Semantics | Not provided | Zero-training doorplate OCR and SPRT |
| Cloud-Edge Navigation | Not provided, local Nav2 TF | Planned `LingBot-Map` V1 and `LingBot-Navi` |

`StrataSLAM` capabilities are verified at release `v1.3.2`, `main@b8bd4ea0`.

---

## Roadmap

Everything below is planned. No cloud-navigation result is claimed.

- **Stage 1, selected next step:** a Gazebo multi-floor elevator corridor paired with a persistent cloud `LingBot-Navi` FastAPI and WebSocket service targeting `1–2 s` query latency against `74–113 s` for the current cold CLI. It also covers a Web and Foxglove UI, Go2 Pro deployment readiness, and a `LoRA` fine-tuning audit via `lora.py`; upstream omits `train.py`.
- **Stage 2:** real dual-Jetson MCAP bags converted into metric per-floor `memory_{1F,2F,...}.npz` maps for `LingBot-Navi`, then Gazebo and Nav2 closed-loop execution and a Go2 Pro read-only dry run with `arm_motors:=false` and no `/lowcmd` publication.
- **Optional fallback:** `Map2SLAM` for offline mapping on `sm_89` GPUs.

`LingBot-Navi` will offer three interaction modes: language semantic inspection, image-goal navigation, and partial-memory frontier exploration.

### Planned External Dependencies

| Component | License | GPU Arch | PyTorch / Stack | RTX 5090 Smoke Test | Latency s ↓ | Peak VRAM GiB ↓ |
|---|---|---|---|---|---:|---:|
| `LingBot-Map` V1 | `Apache-2.0` | `RTX 5090 sm_120` | `torch 2.8.0+cu128` | PASS | 12.54 | 6.57 |
| `LingBot-Navi` | `Apache-2.0` | `RTX 5090 sm_120` | `torch 2.8.0+cu128` | PASS | 74.03–113.32 | — |
| `Map2SLAM` | `Apache-2.0` | `RTX 5090 sm_120` | `torch 2.5.1+cu121` | FAIL | — | — |

`LingBot-Map v2` is `CC BY-NC 4.0`, a non-commercial research reference only; it is not a dependency and no weights are bundled. `LingBot-Navi` latency reflects a cold CLI call that reloads `16.1 GB` of weights and a `5.5 GB` scene point cloud per invocation.

<details>
<summary>CUDA architecture and extension notes</summary>

- `LingBot-Navi` built `gsplat 1.5.3` and `nvdiffrast 0.4.0` for `sm_120`; verify extension rebuilds when switching to `sm_89`.
- `Map2SLAM` fails on `sm_120` with missing CUDA kernel images because `torch 2.5.1+cu121` targets `sm_50..sm_90` and `SageAttention 2.2.0` is compiled for `sm_89`; it runs directly on RTX 4090 and 4090D `sm_89` GPUs.

</details>

---

## Quick Start

### Python Core and Unit Tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -v tests/
```

Expected: `47 passed`.

### C++20 `floor_core` Reference Library and Parity Test

```bash
cmake -S cpp/floor_core -B cpp/floor_core/build -DCMAKE_BUILD_TYPE=Release \
  -DFLOOR_REASONER_ROOT="$PWD"
cmake --build cpp/floor_core/build -j
ctest --test-dir cpp/floor_core/build --output-on-failure
```

Expected: `2` of `2` tests pass with `-DFLOOR_REASONER_ROOT` set, or `1` of `1` standalone. Compiler warnings are zero under `-Wall -Wextra -Wpedantic`, and golden-trace parity stays at `8.549e-15`.

### ROS 2 Humble Edge Supervisor

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --no-deps rapidocr_onnxruntime==1.4.4 Shapely==1.8.5.post1 pyclipper==1.4.0 tqdm

.venv/bin/python ros/odin1_floor_submap_manager.py \
  --odom-source fastlio2 \
  --maps-dir ./results/live_submaps \
  --start-pending \
  --cabin-hold-s 3.0 \
  --enable-l2-door \
  --enable-l3-sticker-ocr \
  --elevator-imu-mode legacy_astd
```

`--odom-source fastlio2` spawns the managed `fastlio_mapping` subprocess from `odin1-fast-lio` with `odin1.yaml`; use `--odom-source odin1_internal` to subscribe passively to `/odin1/odometry`. In `ros/odin1_floor_submap_manager.py`, pass `--elevator-imu-mode vz_fsm` or `--elevator-imu-mode hybrid_or` to enable `VzFSM` on rigid-mount Odin1 rigs; handheld Mid-360 `VzFSM` is evaluated through the `floor_reasoner` and `floor_core` libraries and benchmarks, not a handhold CLI flag. Use `--system-site-packages` on Jetson ROS 2 Humble hosts to preserve the system `numpy==1.21.5` and `aiortc` ABI.

### Offline Bag Evaluation and Simulation

```bash
python3 tools/eval_handhold_bag.py /path/to/bag_dir --out-dir ./results/eval_out --ocr-stride-s 0.5
```

`tools/eval_handhold_bag.py` requires optional `rosbag2_py` and evaluates Mid-360 recordings offline. The Gazebo 3-floor simulation launch package is not bundled in this repository; only procedural doorplate assets and generator live under `sim/`.

---

## Limitations

- **Floor-lock evidence:** real floor locks come from two Odin1 bags: `142901` locking `3F`, and `143512` locking `4F` at `2 Hz` in Benchmark 3 and locking both `4F` and `3F` at `0.35 s` stride with `max_angular_vel_rad_s = 2.5 rad/s` in the real-world run above, while remaining `PENDING` under `1 Hz` replay in Benchmark 6. Sequence `145004` stays `PENDING` and diverges on an uncut ride, and no real Mid-360 recording locked a floor. Ride samples are small at `n = 9` and `n = 18`.
- **Metric Z accuracy:** `Elevator-LIO` closes round trips at `0.012 m` median; `VzFSM` is IMU-only and has a `0.085 m` per-ride median.
- **Handheld shaking:** `VzFSM` declines to bootstrap gravity under continuous `0.6–2.1 rad/s` rotation, hitting `0` of `2` on `Office3` and `0` of `2` on `Office4`.
- **Mirrored and atrium lobbies:** `CabinEnclosureGate` missed entries in `Campus1` and `Campus2`, which blocks downstream `VzFSM` triggers.
- **Pending field checks:** damped-mount A/B testing against the rigid-mount `a_std` baseline of `0.160–0.594 m/s²`, live `400 Hz` Jetson submap-splitting for `hybrid_or`, single-Odin1 downstream integration, and narrow-corridor gate hardening remain pending.

---

## Acknowledgments

- [`EasyNavigation/StrataSLAM`](https://github.com/EasyNavigation/StrataSLAM), `Apache-2.0`, inspired the 4-layer separation between ROS-free core, simulation assets, ROS 2 wrappers, and offline CLI tools, as well as the inputs-hub-outputs overview layout.
- *Elevator-LIO*, Zhang et al., 2026, `arXiv:2605.24495`, for the public multi-floor elevator benchmark and the vertical-velocity variance concept behind our clean-room `VzFSM` implementation.
- [`RapidAI/RapidOCR`](https://github.com/RapidAI/RapidOCR) for the `PP-OCRv4` ONNX inference engine.

## License

ElevaMap publishes no locomotion commands. `floor_reasoner/elevator_vz_fsm.py` and `cpp/floor_core/include/floor_core/elevator_vz_fsm.hpp` are clean-room implementations with zero GPL source code copied.

Released under the [MIT + No Capture License, `MITNC-1.1`](LICENSE), SPDX identifier `LicenseRef-MITNC-1.1`. This is a **source-available** license and **not** OSI-approved open source; it grants use, copy, modify, publish, distribute, sublicense, and sell rights except to Excluded Parties defined in Section 2 of [`LICENSE`](LICENSE). External repositories listed in [`docs/companion_repos.md`](docs/companion_repos.md) retain their own licenses.
