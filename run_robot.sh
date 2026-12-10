#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python}"
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$project_root"
# Deliberately require explicit --robot live to move hardware.
exec "$python_bin" -B -m robot_dog_vision.robot.runner --source camera "$@"
