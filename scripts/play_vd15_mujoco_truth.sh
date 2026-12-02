#!/usr/bin/env bash
# Truth commands only. Use deploy_vd15_vision.sh for the dual-camera simulation.
set -euo pipefail
vd15_truth_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
vd15_truth_python="${VD15_MUJOCO_PYTHON:-/home/dong/anaconda3/envs/crack_vision/bin/python}"
if [[ ! -x "$vd15_truth_python" ]]; then
  printf 'VD15 MuJoCo Python not found: %s\n' "$vd15_truth_python" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$vd15_truth_python" -c 'import mujoco, torch, numpy, yaml'
exec "$vd15_truth_python" -B "$vd15_truth_dir/play_vd15_mujoco_truth.py" "$@"
