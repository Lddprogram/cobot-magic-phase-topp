#!/usr/bin/env bash
set -eo pipefail
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${COBOT_CAMERA_SETUP:?Set COBOT_CAMERA_SETUP to the camera workspace setup.bash}"
: "${COBOT_DRIVER_SETUP:?Set COBOT_DRIVER_SETUP to the driver workspace setup.bash}"
: "${COBOT_LEGACY_ROOT:?Set COBOT_LEGACY_ROOT to the installed robot support workspace}"
: "${COBOT_LEFT_REFERENCE:?Set COBOT_LEFT_REFERENCE to a local left-reference JSON}"
: "${COBOT_RETURN_POSE:?Set COBOT_RETURN_POSE to a local return-pose JSON}"
launch_args=("$@")
set --
source "${COBOT_ROS_SETUP:-/opt/ros/noetic/setup.bash}"
source "$COBOT_CAMERA_SETUP"
source "$COBOT_DRIVER_SETUP"
export PYTHONNOUSERSITE=1
exec "${COBOT_ROBOT_PYTHON:-python3}" -B "$scripts/robot_profile.py" \
    --host "${COBOT_POLICY_HOST:-127.0.0.1}" --port "${COBOT_POLICY_PORT:-18014}" \
    --action-horizon "${PI05_ACTION_HORIZON:-27}" --return-seconds "${PI05_RETURN_SECONDS:-3}" \
    --legacy-root "$COBOT_LEGACY_ROOT" --left-reference "$COBOT_LEFT_REFERENCE" \
    --return-pose "$COBOT_RETURN_POSE" \
    --output-dir "${COBOT_OUTPUT_ROOT:-$PWD/results}/upstream-$(date +%Y%m%d-%H%M%S)-$$" \
    "${launch_args[@]}"
