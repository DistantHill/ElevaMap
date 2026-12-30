<div align="center">

<h1>ElevaMap</h1>

<p>From drifting point clouds to floor-aware semantic maps and cloud-guided navigation</p>

<p>
  <a href="cpp/floor_core/README.md"><img src="https://img.shields.io/badge/Core-C%2B%2B20%20Zero%20Deps-1D5B9B?style=flat-square" alt="Core C++20 Zero Deps"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Supervisor-Python%203.10%2B-1D5B9B?style=flat-square" alt="Supervisor Python 3.10+"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/ROS%202-Humble-1D5B9B?style=flat-square" alt="ROS 2 Humble"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Tests-CTest%202%20%7C%20Pytest%2047-1F7A5C?style=flat-square" alt="Tests CTest 2 | Pytest 47"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.1-64748B?style=flat-square" alt="License MITNC-1.1"></a>
</p>

<p>
  <a href="#hero-runs">Hero Runs</a> &middot;
  <a href="#benchmarks">Benchmarks</a> &middot;
  <a href="#companion-repos">Companion Repos</a> &middot;
  <a href="#roadmap">Roadmap</a> &middot;
  <a href="#quick-start">Quick Start</a>
</p>

</div>

---

## Hero Runs

<h4 align="center"><code>REAL</code> &mdash; Mid-360 + Global-Shutter RGB Indoor Multi-Floor Run</h4>

<p align="center">
  <img src="docs/media/hero_real.gif" alt="ElevaMap REAL hero run: single-clock Mid-360 and RGB indoor stairs, 4F corridor OCR, and closed-cabin elevator ride" width="100%">
</p>

<sub><b>REAL</b> single-bag, single-clock capture <code>20261228_143512</code>: <code>360.2 s</code> recorded, rendered up to <code>318.0 s</code> to exclude post-run footage, with vending-machine posters and site-name signage blurred and redacted, and no GPS or site names displayed. Recorded on 2026-12-28 at 14:35, <b>before</b> the online 2-DOF gravity prior and Opt A&ndash;D2 commit in the external <code>FAST-LIVO2</code> fork; trajectory leveling shown is <b>offline pure-gravity pose-graph</b> leveling, shifting median tilt from <code>0.9&deg;</code> to <code>0.8&deg;</code> and <code>&Delta;Z_net</code> from <code>+2.748 m</code> raw to <code>+2.734 m</code> leveled across the <code>3F</code> and <code>4F</code> slabs separated by <code>+2.9 m</code>, with <code>201,124</code> voxel-thinned points cached up to <code>318 s</code>. Explicitly discloses a real <code>2.70 s</code> odometry blackout from <code>40.90&ndash;43.60 s</code> and a closed-cabin elevator ride from <code>292.0&ndash;304.0 s</code>. Dense <code>floor_reasoner</code> evaluation across <code>650</code> frames at <code>0.5 s</code> stride logged <code>25</code> OCR hit frames including <code>411.421</code> and <code>401-403</code>, <code>0</code> cabin-enclosure triggers, and final state <code>PENDING</code> at uniform <code>P_max = 0.083</code> with zero fabricated detections or locks. Streaming submap export in <code>FAST-LIVO2</code> defaults to <code>streaming_en: false</code> and is simulation-validated only, with zero real-bag streaming runs yet. Preview GIF: <code>960&times;405</code>, <code>9 FPS</code>, <code>79</code> frames, <code>8.78 s</code>, <code>1.82 MiB</code>; <a href="https://github.com/DistantHill/ElevaMap/releases/download/v1.0.0/hero_real.mp4">full MP4</a>: <code>1280&times;540</code>, <code>951.5 KB</code>.</sub>

<br>

<h4 align="center"><code>SIM</code> &mdash; Headless Gazebo 3-Floor L-Corridor Simulation</h4>

<p align="center">
  <img src="docs/media/hero_sim.gif" alt="ElevaMap SIM hero run: Gazebo 3-floor L-corridor with deferred SPRT floor locking and Z-up point-cloud accumulation" width="100%">
</p>

<sub><b>SIM</b> clean headless single-clock Gazebo <code>case1_standard</code> re-run under loopback DDS isolation: <code>242.02 s</code> simulated time and <code>279.66 s</code> wall time, yielding <code>131,288</code> band-filtered mapped points across <code>1F</code> <code>43,948</code>, <code>2F</code> <code>49,185</code>, and <code>3F</code> <code>38,155</code>, with raw final snapshot total <code>131,629</code> points. Slab <code>z_p05</code> values are <code>0.015 m</code>, <code>3.204 m</code>, and <code>6.442 m</code> with <code>max |Z_err| = 0.120 m</code> and <code>6/6</code> verdict checks passed, locking <code>2F</code> on doors <code>201</code> and <code>202</code> at <code>P = 0.999376</code> and <code>3F</code> on doors <code>301</code> and <code>302</code> at <code>P = 0.999320</code> under grammar <code>F_RR</code>. During submap cuts on <code>in_cabin_stationary_pre_accel</code> SIGINT stops, <code>fastlivo_mapping</code> logged expected <code>rc=-11</code> SIGSEGV exits. This fresh headless capture is reported separately from the archived 3-case GUI benchmark table below. Preview GIF: <code>960&times;405</code>, <code>9 FPS</code>, <code>128</code> colors, <code>1.75 MiB</code>; <a href="https://github.com/DistantHill/ElevaMap/releases/download/v1.0.0/hero_sim.mp4">full MP4</a>: <code>1280&times;540</code>, <code>15 FPS</code>, <code>8.80 s</code>, <code>886.0 KB</code>.</sub>

---

## Overview

ElevaMap is a source-available, barometer-free, read-only perception and multi-floor SLAM supervision framework for ROS 2 Humble. It binds metric LiDAR-inertial submaps to semantic floor indices using zero-training visual doorplate OCR, pluggable-grammar Bayesian Sequential Probability Ratio Testing, LiDAR-and-sticker elevator gating, and an opt-in gravity-aligned vertical-velocity state machine. It publishes zero locomotion commands.

<p align="center">
  <img src="docs/media/system_overview_io.png" alt="ElevaMap inputs, ROS 2 Python and C++20 hub, and implemented versus planned outputs" width="100%">
</p>

<sub>Inputs, hub, and outputs overview. Cards marked <b>NOW</b> reflect implemented edge capabilities validated on recorded bags, simulation, or unit and parity tests; <b>PLANNED</b> cards mark next-stage cloud semantic navigation not yet implemented.</sub>

- **Python Core & ROS 2 Wrapper** &mdash; ROS-free `floor_reasoner/` implements asynchronous OCR gating, `SPRTFloorReasoner`, `CabinEnclosureGate`, `SlidingDoorEnterDetector`, `ElevatorStickerClassifier`, opt-in `VzVarianceElevatorFSM`, and sensor adapters; `ros/` hosts the process-isolated submap supervisor nodes; `sim/` holds procedural doorplate assets and generator; `tools/` holds offline bag evaluation CLI.
- **C++20 Reference Core** &mdash; `cpp/floor_core/` provides a clean-room, zero-dependency, header-only C++20 implementation of sequential floor inference, `VzVarianceElevatorFSM`, and `SO(3)` 2-DOF gravity alignment under `LicenseRef-MITNC-1.1`. It passes `3,402/3,402` unit checks and Python golden-trace parity at max absolute delta `8.549e-15`; Python remains the live robot supervisor.
- **External SLAM & Driver Ecosystem** &mdash; GPL-2.0 and upstream-licensed odometry, driver, and math forks live in separate repositories listed in [Companion Repos](#companion-repos) and are linked rather than vendored or submoduled into this `MITNC-1.1` tree.

### Repository Layers

| Layer | Path | Runtime Scope | Key Contents |
|---|---|---|---|
| Core C++20 | `cpp/floor_core/` | ROS-free | `sprt.hpp`, `elevator_vz_fsm.hpp`, `gravity_level.hpp`, CTest parity |
| Core Python | `floor_reasoner/`, `tests/` | ROS-free | `SPRTFloorReasoner`, OCR spotter, elevator gates, `VzFSM`, 47 pytest |
| Simulation | `sim/` | Asset gen | `gazebo_signs/`, `generate_doorplate_textures.py` |
| ROS 2 Wrapper | `ros/` | ROS 2 Humble | `handhold_floor_submap_manager.py`, `odin1_floor_submap_manager.py`, `run_handhold_floor_manager.sh` |
| Offline Eval CLI | `tools/` | Optional `rosbag2_py` | `eval_handhold_bag.py` |

<sub>Reference calibration examples reside under <code>configs/</code>, including <code>configs/odin1_calib_example.yaml</code> and minimal extrinsics snapshot <code>configs/handhold_extrinsics_example.yaml</code>.</sub>

### Sensor Support Matrix

| Rig | Sensors | SLAM Backend | Validation Status |
|---|---|---|---|
| Odin1 + Jetson Orin Nano | dToF + 400 Hz IMU + FishPoly 1600x1296 | Managed `odin1-fast-lio` or `/odin1/odometry` | Deployed and MCAP-verified |
| Mid-360 + Global-Shutter RGB | Livox Mid-360 + `bayer_gbrg8` camera | External `FAST-LIVO2` fork | Adapter verified, Pytest 47/47 |
| Gazebo 3-Floor Sim | Simulated LiDAR + IMU + RGB doorplates | `FAST-LIVO2` with `streaming_en` | Sim-only, 6/6 per case |

<sub><code>FAST-LIVO2</code> streaming submap export defaults to <code>streaming_en: false</code> and has zero real-bag runs to date.</sub>

---

## System Pipeline

```mermaid
flowchart LR
    subgraph EDGE["Edge Stack — Implemented"]
        direction TB
        S["Mid-360 / Odin1\n+ IMU + Camera"] --> O["FAST-LIVO2 / odin1-fast-lio\nexternal GPL-2.0 repos"]
        S --> G["L1 / L2 / L3 + opt-in VzFSM\nread-only elevator gates"]
        S --> V["Async RapidOCR\n3D height 1.10-2.35 m"]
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
    class S,O,G,V,R,M impl;
    class C core;
    class LM,LN,M2,GZ,GP plan;
```

1. **Perception & Gating** &mdash; Motion-blur, angular-velocity, semantic-regex, and 3D mounting-height gates filter raw `RapidOCR` detections on `1.10&ndash;2.35 m` corridors while `CabinEnclosureGate`, `SlidingDoorEnterDetector`, and on-demand `ElevatorStickerClassifier` trigger pre-acceleration submap cuts without idle OCR load.
2. **Deferred SPRT Binding** &mdash; `SPRTFloorReasoner` updates a joint posterior over floors and naming grammars `F_RR`, `FF_RR`, `P_F_RR`, and `EXPLICIT`, requiring at least two spatially deduplicated independent signs and `max P >= 0.90` before locking.
3. **Opt-In Vertical-Velocity FSM** &mdash; `--elevator-imu-mode legacy_astd` preserves raw `a_std < 0.15 m/s²` cabin stillness as the default; opt-in `vz_fsm` and `hybrid_or` modes add gravity-aligned 1D vertical-velocity variance tracking with endpoint ZUPT for rigid-mount vibration.
4. **C++20 Parity Core & Planned Cloud Layer** &mdash; `cpp/floor_core/` mirrors the SPRT, `VzVarianceElevatorFSM`, and `SO(3)` leveling math with zero external dependencies. Dashed cloud and Go2 Pro nodes illustrate the planned Roadmap architecture and are not yet implemented.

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

<sub>Synthetic <code>600</code>-episode Monte Carlo simulation with <code>200</code> trials per noise level; not a physical robot measurement. Full System combines height and regex gating, grammar prior, and deferred SPRT. Dashes mark metrics not recorded for the baseline configurations in the archived ablation.</sub>

### 2. Archived 3-Floor Gazebo Simulation Cases

| Case | Scenario | Total pts | 1F pts | 2F pts | 3F pts | Max Abs Z Err m ↓ | Verdict Checks ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| `case1_standard` | `F_RR` | 686,638 | 237,463 | 288,016 | 161,159 | **0.075** | **6/6** |
| `case2_prefix8` | `P_F_RR` | 127,595 | 45,187 | 48,222 | 34,186 | 0.078 | **6/6** |
| `case3_distractors` | Distractor Reject | 120,074 | 40,761 | 44,067 | 35,246 | 0.121 | **6/6** |

<sub>Archived GUI Gazebo 3-floor L-corridor runs across <code>0.00 / +3.20 / +6.40 m</code> floor slabs, reported per case directly from <code>demo_metrics.json</code>. Each case is an independent simulation run, so point totals are not summed across rows. All three cases pass <code>6/6</code> verdict checks after normalizing the raw JSON key typo <code>"verdict_ checks"</code> in <code>case2_prefix8</code> and <code>case3_distractors</code>. <code>case1_standard</code> logged <code>rc=-11</code> SIGSEGV on <code>fastlivo_mapping</code> shutdown during <code>in_cabin_stationary_pre_accel</code> stop; <code>case2_prefix8</code> OCR memory recorded <code>3102</code>, <code>8101</code>, and <code>B201</code> read as <code>8201</code>. The fresh headless <code>hero_sim.gif</code> re-run above is tracked separately at <code>131,288</code> band-filtered points and <code>0.120 m</code> max error.</sub>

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

<sub>Real Go2 Odin1 MCAP replay comparing baseline gating against L2/L3 door-close and sticker-OCR supervision plus stair Z-reset and cabin hysteresis fixes. Baseline <code>142901</code> SE3 RMSE against Odin1 odometry was <code>0.149 m</code>. In <code>143512</code>, <code>LOCKED 4F</code> used doors <code>405</code> and <code>435</code>, and the submap cut split cleanly into <code>submap_01</code> with <code>4.55M</code> finite points and <code>submap_02</code> with <code>606k</code> finite points; baseline <code>a_std &gt; 0.5</code> produced zero cuts. In <code>145004</code>, baseline rejected <code>149/149</code> distractors with <code>2F: 0.57</code> and <code>3F: 0.43</code>, while the uncut rigid-mount ride diverged at <code>868.7 s</code>. Prior commit hashes from an unmerged branch are omitted because they are unreachable from this repository history. Sequences <code>142901</code>, <code>143512</code>, and <code>145004</code> overlap with Table 6 below.</sub>

### 4. 4-Layer Elevator Recognition Cascade Probe

| Stage | TP ↑ | FP ↓ | FN ↓ | TN ↑ | Precision % ↑ | Recall % ↑ | F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L1` raw >= 1.5 s | **7** | 11 | **0** | 0 | 38.9 | **100.0** | 0.560 |
| `L1` hold >= 3.0 s | **7** | 6 | **0** | 5 | 53.8 | **100.0** | 0.700 |
| `L1` + 3D Box/Ceil | 0 | **0** | 7 | **11** | 0.0 | 0.0 | 0.000 |
| `L1` + `L2` Door Close | 6 | 1 | 1 | 10 | 85.7 | 85.7 | 0.857 |
| `L1` + `L2` dxy < 0.8 m | 6 | **0** | 1 | **11** | **100.0** | 85.7 | **0.923** |
| `L1` + `L3` Strict OCR | 6 | **0** | 1 | **11** | **100.0** | 85.7 | **0.923** |

<sub>Small-sample probe over <code>n = 18</code> visually verified forward-facing Odin1 dToF windows. Forward narrow-cone dToF causes 360-degree box/ceiling checks to score <code>0/7</code> hits, whereas 360-degree Mid-360 scans achieve <code>46/61</code> at <code>75.4%</code> and <code>36/46</code> at <code>78.3%</code> on the initial 13-clip subset. Side-wall ride <code>145004_w08</code> with <code>+4.01 m</code> reference delta is missed by <code>L2_enter</code> and <code>L3</code> alone and recovered by <code>VzVarianceElevatorFSM</code> at <code>+4.117 m</code>.</sub>

### 5. Public `Elevator-LIO` 20-Bag Ablation vs Lightweight `VzVarianceElevatorFSM`

On pure round-trip metric vertical closure, upstream C++ `Elevator-LIO` leads substantially at `59/66` rides and `0.012 m` median error. The lightweight, IMU-only `VzVarianceElevatorFSM` recovers `45/66` rides without LiDAR ZUPT while generalizing to rigid-mount Go2 Odin1 sequences where raw `a_std < 0.15 m/s²` triggers zero times.

| Config | Rides Hit ↑ | Ref Rides | Ride Rate % ↑ | Median Err m ↓ | MAE m ↓ | Odin1 Hits of 7 ↑ | Odin1 FP of 2 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. Legacy Ours | — | 66 | — | 0.374 | — | 0 | — |
| B. `Elevator-LIO` | **59** | 66 | **89.4** | **0.012** | — | N/A | N/A |
| C1. `VzFSM` no-LPF | 36 | 66 | 54.5 | 0.102 | **0.132** | **7** | **0** |
| C2. `VzFSM` LPF 0.16 s | 45 | 66 | 68.2 | 0.085 | 0.223 | **7** | **0** |
| D. Full Fusion | 45 | 66 | 68.2 | 0.266 | — | **7** | — |

<sub>Evaluated on <code>20/20</code> <code>Elevator-LIO</code> clips against <code>66</code> reference rides; <code>Dormitory4.bag</code> is excluded from the reference denominator because upstream <code>auto_door</code> diverged to <code>-816,743.96 m</code> with zero self-exit commits while our pipeline detected <code>L1=5</code>, <code>L2=4</code>, and <code>Vz=3</code> rides at <code>5.96</code>, <code>-63.403</code>, and <code>-6.008 m</code>. Across <code>20/20</code> clips, upstream <code>Elevator-LIO@61e1546</code> experienced <code>n_diverged_true = 3</code> under <code>auto_door</code>: <code>Mall1</code> at <code>-12.47 m</code> with <code>2/7</code> auto vs <code>7/7</code> and <code>+0.0009 m</code> manual flag, <code>Campus1</code> at <code>-56,833.86 m</code> with <code>0/2</code> auto vs <code>2/2</code> and <code>+0.0998 m</code> manual flag, and <code>Dormitory4</code> with no manual flag. Error definitions follow the archived ablation: <code>B</code> reports round-trip median net delta Z, <code>C1</code> and <code>C2</code> report per-ride median and MAE, and <code>A</code> and <code>D</code> report sequence <code>net_dz</code> error median. Legacy Ours recorded <code>14</code> stationary and <code>58</code> ZUPT windows; Full Fusion recorded <code>L1=61</code> with <code>46/61</code> on 360-degree scans and <code>L2/3=11</code>. Only <code>2/20</code> bags carry cameras: <code>Mall2.bag</code> at luma <code>29.7</code> spotted <code>B2</code> at <code>z=1.59 m</code>, <code>P=98.5%</code>, <code>EXPLICIT</code>, rejected <code>50</code> distractors, and stayed <code>PENDING 1/2</code>; <code>Office3.bag</code> at luma <code>101.0</code> across <code>5,516</code> frames rejected <code>11/11</code> blurred low-height safety stickers with zero false locks.</sub>

### 6. Self-Recorded Go2 Dual-Jetson Paired Bags

Machine-readable summary: [`docs/benchmarks/self_5pairs_combined_summary.json`](docs/benchmarks/self_5pairs_combined_summary.json). All recall values below span a small sample of `n = 9` real elevator rides.

#### Mid-360 Recorded `FAST-LIVO2` vs Upstream `Elevator-LIO`

| Sequence | Scenario | Dur s | FL2 Status | FL2 Net ΔZ m | EL Rate Hz | EL Status | EL Net ΔZ m | EL `in_ele` s | EL Exits ↓ |
|---|---|---:|---|---:|---:|---|---:|---:|---:|
| `142901` | Flat 3F | 290 | Converged | -0.258 | 2.0 | FP stuck | -1.901 | 280.6 | 0 |
| `143512` | Stairs and elev | 361 | Converged | 2.748 | 2.0 | Diverged | -493356.8 | 69.3 | 0 |
| `161815` | Flat and stairs | 225 | Pre-diverged | -95375.6 | 2.0 | FP stuck | -2.158 | 221.7 | 0 |
| `162341` | Stairs and elev | 295 | Pre-diverged | -1003553.8 | 2.0 | Diverged | -89591.5 | 262.2 | 0 |
| `164609` | Multi-floor drop | 598 | Missed drop | 6.355 | 1.0 | Converged | -4.892 | 55.2 | **1** |

<sub>Upstream <code>Elevator-LIO@61e1546</code> replay on self-recorded Mid-360 IMU bags using <code>m/s^2</code> at <code>205&ndash;209 Hz</code>. Raw <code>143512</code> Mid-360 MCAP contains a real <code>2.73 s</code> IMU and LiDAR blackout from <code>t_rel=39.96&ndash;42.69 s</code>, corresponding to the <code>40.90&ndash;43.60 s</code> odometry gap shown in the <code>REAL</code> hero run above; <code>FAST-LIVO2</code> stayed converged while <code>Elevator-LIO</code> jumped at <code>t=41.2 s</code> and diverged. <code>162341</code> has zero bag gaps with max <code>dt=0.104 s</code> yet diverged at <code>t=185.4 s</code>. <code>164609</code> dropped <code>10.55%</code> of frames at rate <code>2.0</code>, so rate <code>1.0</code> auto-fallback is shown with exit commit <code>&Delta;Z=-9.557 m</code>.</sub>

#### Single Odin1 Replay Across Paired Sequences and `145004`

| Sequence | Dur s | Net ΔZ m | Z Span m | `a_std` Med m/s² | Legacy Hits | `L2_enter` Hits | `L3` Hits | `VzFSM` Stops | Stair Z Resets | SPRT Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `142901` | 289.4 | 0.035 | 0.203 | 0.591 | 0 | 0 | 0 | 0 | 0 | LOCKED 3F |
| `143512` | 361.3 | -0.209 | 4.624 | 0.594 | 0 | 1 | 1 | 1 | 2 | PENDING |
| `161815` | 224.4 | 0.017 | 1.069 | 0.442 | 0 | 1 | 0 | 0 | 0 | PENDING |
| `162341` | 294.6 | -0.006 | 5.529 | 0.160 | 0 | 2 | 1 | 1 | 1 | PENDING |
| `164609` | 597.6 | -0.517 | 14.556 | 0.250 | 0 | 1 | 1 | 0 | 2 | PENDING |
| `145004` | 964.9 | 14.069 | 24.255 | 0.520 | 0 | 5 | 5 | 6 | 1 | PENDING |

<sub>Single-Odin1 replay at <code>floor_vision_lab@9eef641</code>. Sequences <code>142901</code>, <code>143512</code>, and especially <code>145004</code> overlap with Table 3 above under a separate replay configuration, so the two tables are not independent datasets. <code>142901</code> locked <code>3F</code> from <code>3F</code> and <code>336</code> at <code>99.77%</code> confidence; <code>143512</code> stayed <code>PENDING</code> at <code>1 Hz</code> offline replay whereas <code>2 Hz</code> live replay in Table 3 locked <code>4F</code> at <code>99.75%</code>. <code>161815</code> includes one borderline doorway <code>L2_enter</code> false positive at stability <code>0.445/0.45</code>; <code>162341</code> includes one lobby-wait <code>L2_enter</code> hit; <code>164609</code> <code>VzFSM</code> detected motion without finalizing stop. <code>145004</code> contains <code>6</code> real rides, including side-wall ride <code>w05</code> recovered by <code>VzFSM</code> at <code>+4.19 m</code> vs <code>+4.02 m</code> reference.</sub>

#### Single-Odin1 Recall Across `n = 9` Real Elevator Rides

| Detector | True Rides Hit ↑ | Total Rides | Recall % ↑ | Non-Ride Hits ↓ | Divergences ↓ |
|---|---:|---:|---:|---:|---:|
| `legacy_astd` | 0 | 9 | 0.0 | **0** | **0** |
| `L2_enter` | 8 | 9 | 88.9 | 2 | **0** |
| `L3` sticker OCR | 8 | 9 | 88.9 | **0** | **0** |
| `VzVarianceElevatorFSM` 400 Hz | 8 | 9 | 88.9 | **0** | **0** |
| `hybrid_or` | **9** | 9 | **100.0** | 2 | **0** |

<sub>Small-sample result across <code>n = 9</code> real rides in the <code>6</code> rigid-mount Go2 Odin1 bags listed above. Every bag recorded median <code>a_std</code> above <code>0.15 m/s^2</code>; even <code>162341_w02</code> with <code>50.7%</code> of samples below <code>0.15</code> failed the continuous <code>0.40 s</code> hold. <code>hybrid_or</code> takes the logical OR of <code>L2_enter</code>, <code>L3</code>, and <code>VzFSM</code>; both non-ride hits originate solely from <code>L2_enter</code>.</sub>

---

## Diagnostic Figures

<details>
<summary><b>Expand Simulation and Hardware Diagnostic Figures</b></summary>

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

Because licenses differ across components, GPL-2.0 and GPLv3 repositories are maintained separately and never vendored or submoduled into this `MITNC-1.1` umbrella tree. Full provenance, SPDX aggregation details, and license boundaries live in [`docs/companion_repos.md`](docs/companion_repos.md).

| Repository | License | Role | Upstream Base |
|---|---|---|---|
| [`DistantHill/ElevaMap`](https://github.com/DistantHill/ElevaMap/tree/v1.0.0) | `MITNC-1.1` | Umbrella supervisor, `floor_reasoner`, `cpp/floor_core`, benchmarks | This repository |
| [`DistantHill/FAST-LIVO2`](https://github.com/DistantHill/FAST-LIVO2/tree/v1.0.0) | `GPL-2.0-only` | Online 2-DOF gravity prior, Opt A&ndash;D2, canonical Mid-360 YAML | `Robotic-Developer-Road/FAST-LIVO2` |
| [`DistantHill/rpg_vikit`](https://github.com/DistantHill/rpg_vikit/tree/v1.0.0) | `GPLv3` + NC notice | Companion vision utilities required by `FAST-LIVO2` | `Robotic-Developer-Road/rpg_vikit` |
| [`DistantHill/mid360-handhold-kit`](https://github.com/DistantHill/mid360-handhold-kit/tree/v1.0.0) | Mixed `GPL-2.0-only` / `MIT` | Driver and ROS stack, separate `MIT` sync-board firmware, `MIT` IDL stub | Standalone release |
| [`DistantHill/odin1-fast-lio`](https://github.com/DistantHill/odin1-fast-lio/tree/v1.0.0) | `GPL-2.0-only` | Standalone `LID_TYPE=5` Odin1 parser and `MIT` `livox_interfaces` | `hku-mars/FAST_LIO` |

<sub><code>rpg_vikit</code> carries unresolved upstream license inconsistencies across <code>GPLv3</code>, <code>GPL-2.0-only</code> <code>FAST-LIVO2</code>, and an upstream README non-commercial notice; no commercial-use clearance is promised. <code>mid360-handhold-kit</code> supersedes the archived <code>mid360_agras_t100_lidar_driver</code> fork, keeps <code>GPL-2.0-only</code> driver/ROS packages separate from <code>MIT</code> <code>firmware/sync_board</code> program aggregation, and notes same-author ownership across <code>DistantHill</code> and <code>AkiyamaYukina</code>.</sub>

### Related Work

[`EasyNavigation/StrataSLAM`](https://github.com/EasyNavigation/StrataSLAM) is an `Apache-2.0` multi-floor 3D SLAM stack for ROS 2 producing per-floor and global point clouds. The table below summarizes architectural scope differences neutrally across the two projects.

| Dimension | `EasyNavigation/StrataSLAM` | `ElevaMap` |
|---|---|---|
| Release and License | `v1.3.2`, `Apache-2.0` | `MITNC-1.1` source-available |
| Core Stack | ROS-free C++17, GTSAM, `small_gicp` | Python supervisor, C++20 reference |
| Floor Fusion | 4-DoF `SE(2)×ℝ` geometry | Visual OCR and deferred SPRT |
| Barometer | Optional barometer sensor | Barometer-free |
| Sensor Inputs | 3D LiDAR, RGB-D, 2D laser, IMU, GNSS | 3D LiDAR, IMU, monocular RGB |
| Elevator Handling | Floor manager, `mark_floor_change` | L1&ndash;L3 gates, opt-in `VzFSM` |
| Floor Semantics | None | Zero-training doorplate OCR and SPRT |
| Cloud-Edge Navigation | None, local Nav2 TF | Planned `LingBot-Map` V1 and `LingBot-Navi` |

<sub><code>EasyNavigation/StrataSLAM</code> capabilities verified from release <code>v1.3.2</code> at <code>main@b8bd4ea0</code>. ElevaMap focuses on barometer-free visual-semantic floor locking, lightweight <code>VzVarianceElevatorFSM</code> elevator detection on rigid-mount quadruped and handhold rigs without requiring a full LiDAR-odometry stack, a clean-room zero-dependency C++20 core, and planned cloud-edge semantic navigation.</sub>

- *Elevator-LIO*, Zhang et al., 2026, `arXiv:2605.24495` &mdash; public benchmark and conceptual inspiration for the clean-room vertical-velocity variance state machine in `floor_reasoner/elevator_vz_fsm.py`; no GPL source code is copied.
- [`RapidAI/RapidOCR`](https://github.com/RapidAI/RapidOCR) &mdash; `PP-OCRv4` ONNX runtime powering zero-training visual doorplate and safety-sticker detection.

---

## Roadmap

**Planned &mdash; Not Implemented.** The items below define the next-stage cloud-semantics and mobile-robot architecture; no end-to-end cloud-navigation results are claimed in this README.

> **Terminology note:** **Roadmap Plan A** and **Roadmap Plan B** below select the staged engineering carrier path and are distinct from downstream user interaction **Modes A, B, and C** &mdash; language semantic inspection, image-goal navigation, and partial-memory frontier exploration.

- **Roadmap Plan A &mdash; Selected Next Step, Planned, Not Implemented:** Gazebo multi-floor elevator corridor simulation paired with a persistent cloud `LingBot-Navi` FastAPI/WebSocket service targeting `1&ndash;2 s` query latency versus `74&ndash;113 s` cold CLI startup, Web and Foxglove UI, Go2 Pro deployment readiness, and corner-case `LoRA` fine-tuning audit via `lora.py` &mdash; noting upstream omitted `train.py`.
- **Roadmap Plan B &mdash; Planned, Not Implemented:** Real dual-Jetson MCAP bags converted into metric per-floor `memory_{1F,2F,...}.npz` maps fed to persistent cloud `LingBot-Navi`, local Web console, Gazebo/Nav2 closed-loop execution, and Go2 Pro read-only dry-run with `arm_motors:=false` and zero `/lowcmd` publication.
- **Optional Fallback:** `Map2SLAM` for offline metric mapping on compatible `sm_89` GPUs.

### Planned External Dependencies & GPU Compatibility

| Component | License | GPU Arch | PyTorch / Stack | Status | Latency s ↓ | Peak VRAM GiB ↓ |
|---|---|---|---|---|---:|---:|
| `LingBot-Map` V1 | `Apache-2.0` | `RTX 5090 sm_120` | `torch 2.8.0+cu128` | PASS | 12.54 | 6.57 |
| `LingBot-Navi` | `Apache-2.0` | `RTX 5090 sm_120` | `torch 2.8.0+cu128` | PASS | 74.03&ndash;113.32 | — |
| `Map2SLAM` | `Apache-2.0` | `RTX 5090 sm_120` | `torch 2.5.1+cu121` | FAIL | — | — |
| `LingBot-Map` v2 | `CC BY-NC 4.0` | Reference only | Not a dependency | Ref Only | — | — |

<sub><code>LingBot-Map</code> V1, <code>LingBot-Navi</code>, and <code>Map2SLAM</code> are <code>Apache-2.0</code>. <code>LingBot-Map v2</code> is <code>CC BY-NC 4.0</code> &mdash; <b>research reference only, not a dependency, non-commercial</b>; no weights are bundled. <code>LingBot-Navi</code> timing reflects cold CLI demo calls reloading <code>16.1 GB</code> weights and <code>5.5 GB</code> scene point cloud per invocation, with <code>gsplat 1.5.3</code> and <code>nvdiffrast 0.4.0</code> compiled for <code>sm_120</code>; verify extension rebuilds if moving to <code>sm_89</code>. <code>Map2SLAM</code> fails on <code>sm_120</code> with missing CUDA kernel images because <code>torch 2.5.1+cu121</code> targets <code>sm_50..sm_90</code> and <code>SageAttention 2.2.0</code> is compiled for <code>sm_89</code>; it runs directly on RTX 4090 and 4090D <code>sm_89</code> GPUs.</sub>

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

Expected: `2/2` tests passed with `-DFLOOR_REASONER_ROOT` set, or `1/1` standalone unit test without it, with zero compiler warnings under `-Wall -Wextra -Wpedantic` and Python golden-trace parity max delta `8.549e-15`.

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

Pass `--elevator-imu-mode vz_fsm` or `--elevator-imu-mode hybrid_or` to enable the opt-in `VzVarianceElevatorFSM` on rigid-mount quadruped rigs or handheld Mid-360 deployments. Use `--system-site-packages` on Jetson ROS 2 Humble hosts to preserve the system `numpy==1.21.5` and `aiortc` ABI.

---

## Limitations & Pending Hardware Validation

- **Metric Z accuracy vs C++ LiDAR-inertial ZUPT:** Upstream C++ `Elevator-LIO` achieves tighter round-trip closure at `0.012 m` median than IMU-only `VzVarianceElevatorFSM`.
- **Continuous rapid rotation:** `VzVarianceElevatorFSM` intentionally declines to bootstrap gravity under continuous `0.6&ndash;2.1 rad/s` handheld shaking, recording `0/2` on `Office3` and `0/2` on `Office4`.
- **Mirrored and atrium lobbies:** `CabinEnclosureGate` missed entries in `Campus1` with `L1=0` and `Campus2` with `L1=1`, gating downstream `VzFSM` triggers.
- **Pending field checks:** Damped-mount A/B testing against the rigid-mount baseline median `a_std` of `0.160&ndash;0.594 m/s^2`, live `400 Hz` online Jetson submap-splitting validation for `hybrid_or`, single-Odin1 downstream integration, and optional narrow-corridor gate hardening for 360-degree Mid-360 `Elevator-LIO` runs remain pending.

---

## Safety & Attribution

- Read-only perception and SLAM supervision: publishes zero robot locomotion commands; kinematic and hysteresis gates use strictly monotonic sensor header timestamps.
- `floor_reasoner/elevator_vz_fsm.py` and `cpp/floor_core/include/floor_core/elevator_vz_fsm.hpp` are clean-room implementations inspired by the vertical-velocity variance state-machine concept in *Elevator-LIO*; zero GPL source code is copied.

## Acknowledgments

- [`EasyNavigation/StrataSLAM`](https://github.com/EasyNavigation/StrataSLAM), `Apache-2.0`, inspired the 4-layer separation between ROS-free core, simulation assets, ROS 2 wrappers, and offline CLI tools, as well as the inputs-hub-outputs overview diagram layout.
- *Elevator-LIO*, Zhang et al., 2026, `arXiv:2605.24495`, for the public multi-floor elevator benchmark and vertical-velocity variance concept.
- [`RapidAI/RapidOCR`](https://github.com/RapidAI/RapidOCR) for the `PP-OCRv4` ONNX inference engine.

## License

Released under the [MIT + No Capture License, `MITNC-1.1`](LICENSE), SPDX identifier `LicenseRef-MITNC-1.1`. This is a **source-available** license and **not** OSI-approved open source; it grants use, copy, modify, publish, distribute, sublicense, and sell rights except to Excluded Parties defined in Section 2 of [`LICENSE`](LICENSE). External repositories listed in [`docs/companion_repos.md`](docs/companion_repos.md) retain their own licenses.
