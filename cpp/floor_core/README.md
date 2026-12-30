# floor_core

Clean-room, zero-dependency, header-only C++20 reference library for sequential floor inference, vertical-velocity elevator ride detection, and 2-DOF accelerometer gravity alignment.

License: `LicenseRef-MITNC-1.1`, source-available (not OSI-approved open source; excludes Section 2 AI Excluded Parties under No Capture).

## Status

Python `floor_reasoner/` remains the live supervisor. `cpp/floor_core/` is a standalone clean-room reference and accelerator core validated by unit tests and Python golden-trace parity checks; it is not deployed as a real-time robot runtime.

## Headers

- `include/floor_core/sprt.hpp` — `BinaryLogOddsSprt`, `LogOddsSprt`, OCR character-confusion tables, pluggable room and explicit floor grammars, and `SPRTFloorReasoner` matching `floor_reasoner/sprt_floor_reasoner.py`.
- `include/floor_core/elevator_vz_fsm.hpp` — `WindowVariance` and `VzVarianceElevatorFSM` matching `floor_reasoner/elevator_vz_fsm.py`, including moving-average low-pass filtering, waiting-ZUPT clamping, endpoint ZUPT integration, and high-level semantic state mapping `CRUISE`, `RIDE_UP`, `RIDE_DOWN`, and `EXIT_SETTLE`.
- `include/floor_core/gravity_level.hpp` — pure SO(3) 2-DOF roll/pitch accelerometer gravity-alignment helpers and bounded `GravityWindowEstimator` producing minimal-arc tilt quaternions aligned to `[0, 0, 1]`.

## Build and Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

To run the Python golden-trace parity test directly against the repository's `floor_reasoner/` package:

```bash
python3 tests/test_parity_golden.py --cli build/floor_core_parity_cli --floor-reasoner-root ../.. --tol 1e-6
```
