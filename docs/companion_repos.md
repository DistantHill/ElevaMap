# Companion Repositories and License Boundaries

ElevaMap follows a **multi-repository topology**. Because component licenses are incompatible inside a single source tree, GPL-2.0 and GPLv3 projects are maintained in separate external repositories and are **never vendored or added as Git submodules** inside the `MITNC-1.1` umbrella repository.

---

## Ecosystem Summary

| Repository | License | Role | Upstream Origin | Streaming Status |
|---|---|---|---|---|
| [`DistantHill/ElevaMap`](https://github.com/DistantHill/ElevaMap/tree/v1.0.0) | `LicenseRef-MITNC-1.1` | Umbrella supervisor, `floor_reasoner`, `cpp/floor_core`, benchmarks | Original repository | N/A |
| [`DistantHill/FAST-LIVO2`](https://github.com/DistantHill/FAST-LIVO2/tree/v1.0.0) | `GPL-2.0-only` | Online 2-DOF gravity prior, Opt A&ndash;D2, canonical Mid-360 runtime configs | `Robotic-Developer-Road/FAST-LIVO2` | `streaming_en: false` default, sim-only |
| [`DistantHill/rpg_vikit`](https://github.com/DistantHill/rpg_vikit/tree/v1.0.0) | `GPLv3` + NC notice | Vision utilities required to build `FAST-LIVO2` | `Robotic-Developer-Road/rpg_vikit` | N/A |
| [`DistantHill/mid360-handhold-kit`](https://github.com/DistantHill/mid360-handhold-kit/tree/v1.0.0) | Mixed `GPL-2.0-only` / `MIT` | Mid-360 driver and ROS stack, sync-board firmware, IDL stub | Standalone release | N/A |
| [`DistantHill/odin1-fast-lio`](https://github.com/DistantHill/odin1-fast-lio/tree/v1.0.0) | `GPL-2.0-only` | Standalone `LID_TYPE=5` Odin1 parser, launch, configs, `livox_interfaces` | `hku-mars/FAST_LIO` | N/A |

<sub>Umbrella code is source-available and not OSI-approved open source. All external repositories should be pinned by release tag once tagged, rather than floating branch heads or rewritten commit hashes.</sub>

---

## Per-Repository Scope and Provenance

### 1. `ElevaMap` Umbrella

- **License:** `MIT + No Capture License`, `MITNC-1.1`, `LicenseRef-MITNC-1.1` &mdash; source-available, not OSI-approved open source. Section 2 reserves text/data mining and excludes specific AI entities defined as Excluded Parties.
- **Contents:** ROS-free Python `floor_reasoner/` core library, `ros/` submap-supervisor wrappers, `sim/` procedural doorplate assets and generator, `tools/` offline bag evaluation CLI, example configs `configs/odin1_calib_example.yaml` and minimal `configs/handhold_extrinsics_example.yaml`, clean-room zero-dependency C++20 `cpp/floor_core/`, unit and golden-trace parity tests, and reproducible benchmark documentation.
- **Boundary:** Full `GPL-2.0-only` `FAST-LIVO2` YAML configs are intentionally excluded from this umbrella repository and reside in the external `FAST-LIVO2` fork.

### 2. `FAST-LIVO2` Fork

- **Upstream:** `Robotic-Developer-Road/FAST-LIVO2`, branch `humble`.
- **License:** `GPL-2.0-only`. Upstream carries a stale `<license>BSD</license>` tag in `package.xml`, which is corrected to `GPL-2.0-only` in the fork.
- **Additions:** Online 2-DOF gravity prior, Opt A&ndash;D2 adjustments, and canonical Mid-360 runtime configurations including `handhold_opt_ad.yaml`.
- **Streaming Disclosure:** `streaming_en` defaults to `false` in runtime configs. Streaming submap output has zero real-bag runs to date and is **simulation-validated only**.
- **Timeline Note:** The real-world demo capture `20261228_143512` predates the online 2-DOF gravity prior and Opt A&ndash;D2 commit, so its leveling curve reflects offline pure-gravity pose-graph leveling rather than the online prior.

### 3. `rpg_vikit` Fork

- **Upstream:** `Robotic-Developer-Road/rpg_vikit`, branch `main`.
- **License Status:** Upstream contains **no root `LICENSE` file**. Individual `vikit_common` and `vikit_ros` `package.xml` manifests declare `GPLv3`, `vikit_py/package.xml` declares `TODO: License declaration`, and the upstream README adds a Usage Policy restricting software to educational and research purposes only with no commercial use.
- **Disclosure:** No new license is added by the fork. The combination of `GPLv3` `rpg_vikit`, `GPL-2.0-only` `FAST-LIVO2`, and the upstream non-commercial Usage Policy represents unresolved upstream license inconsistencies; **no commercial-use clearance is promised**.

### 4. `mid360-handhold-kit` Standalone Release

- **Origin:** Standalone release superseding the archived `DistantHill/mid360_agras_t100_lidar_driver` fork; both `DistantHill` and `AkiyamaYukina` are owned by the same author, and `README.en.md` / `docs/SOURCE` attribution is preserved.
- **Delta Scope:** Minimal driver and FOV tool adjustments across `mid360_agras.h`, `mid360_agras.cpp`, `mid360_agras_node.cpp`, and `mid360_fov.py`, totaling `178` insertions and `26` deletions across `4` files, each marked with GPLv2 Section 2a modified-by notices. Stale `FAST-LIVO2` diff patches are removed in favor of the dedicated forks.
- **License Breakdown by Directory:**

| Component Path | License | Notes |
|---|---|---|
| `driver/linux`, `mid360_agras_ros`, `mid360_sync_ros`, `tools/`, `mid360_slam_config` | `GPL-2.0-only` | Derived from `AkiyamaYukina` upstream; gravity prior lives in `FAST-LIVO2`, not here |
| `software/driver/firmware/sync_board`, `software/firmware` | `MIT` | Separate-program aggregation; no `AkiyamaYukina` lineage |
| Third-party firmware dependencies | `Apache-2.0` / `MIT` / BSD / `GPL-3.0` + runtime exc. | CMSIS `Apache-2.0`, TinyUSB `MIT`, `newlib-nano` BSD-style, `libgcc` `GPL-3.0` with GCC Runtime Exception |
| `livox_ros_driver2` IDL stub | `MIT` | Interface definitions only |

<sub>The vendor hardware kit snapshot lacked Git history, so exact upstream commit provenance for bundled kit additions cannot be verified from Git metadata.</sub>

### 5. `odin1-fast-lio`

- **Upstream Origin:** Standalone repository created from a clean working-tree export rather than rewriting legacy history, based on `hku-mars/FAST_LIO` (`GPL-2.0-only`).
- **Base Difference Note:** Prior to the Odin1 parser commit, `16` files diverged from `hku-mars/FAST_LIO@cc3c9e8b`, including build/package metadata, preprocessing headers, launch files, and flat YAML configs; therefore it is published as a standalone repository with a prominent `GPL-2.0-only` upstream attribution notice.
- **Scope — Geometry-Only LIO, No VIO / No Floor Detection:** Although Odin1 hardware includes a built-in RGB camera, `odin1-fast-lio` consumes only `/odin1/cloud_raw` and `/odin1/imu` for LiDAR-inertial odometry and submap flushes (we do not run a custom VIO on Odin1; VIO runs only in `FAST-LIVO2` for Mid-360 + global-shutter RGB). All Odin1 visual floor recognition consumes `/odin1/image/compressed` directly inside **`ElevaMap`** (`ros/odin1_floor_submap_manager.py` + `floor_reasoner/`). A single Odin1 sensor therefore runs the full OCR + SPRT floor-binding pipeline end to end.
- **Additions & Exclusions:** Adds `LID_TYPE=5` Odin1 point parsing, launch files, configs, and fixes `fast_lio/package.xml` from `BSD` to `GPL-2.0-only`. Excludes unrelated perception workspaces, neural weights, `aloam_velodyne`, recorded bags, and build artifacts.
- **Bundled `livox_interfaces`:** Matches `Livox-SDK/livox_ros2_driver` verbatim and is distributed under `MIT` (`Copyright 2019 Livox`); upstream `LICENSE.txt` retains a stale ROS 1 path reference `livox_ros_driver/msg/` from copy-paste.

---

## Dependency Manifest Policy

Workspace `mapping.repos` files should reference each external fork by **immutable release tag** rather than floating branch names or unpushed SHAs:

- Pin `https://github.com/DistantHill/FAST-LIVO2.git` at tag `v1.0.0`
- Pin `https://github.com/DistantHill/rpg_vikit.git` at tag `v1.0.0`
- Pin `https://github.com/DistantHill/odin1-fast-lio.git` at tag `v1.0.0`
- Pin `https://github.com/DistantHill/mid360-handhold-kit.git` at tag `v1.0.0`
- Pin `hku-mars/FAST_LIO` ROS 2 mirror at tag or `cc3c9e8b` where unmodified upstream is required.
- Never place `MITNC-1.1` umbrella files inside any GPL repository, and never place GPL sources inside the `ElevaMap` umbrella tree.
