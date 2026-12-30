#!/usr/bin/env bash
# Launch FAST-LIVO2 handhold floor-inference submap manager with FastDDS large-data env.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -n "${HANDHOLD_ENV_SH:-}" ] && [ -f "${HANDHOLD_ENV_SH}" ]; then
  # shellcheck disable=SC1091
  source "${HANDHOLD_ENV_SH}"
else
  source /opt/ros/humble/setup.bash
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
fi

PY_BIN="${ROOT_DIR}/.venv/bin/python"
if [ ! -x "$PY_BIN" ]; then
  PY_BIN="$(command -v python3)"
fi

exec "$PY_BIN" "${ROOT_DIR}/ros/handhold_floor_submap_manager.py" "$@"
