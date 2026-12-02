#!/usr/bin/env bash
# Truth commands only. Use deploy_vd16_vision.sh for dual-camera simulation.
set -euo pipefail
vd16_truth_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
vd16_truth_python="${VD16_MUJOCO_PYTHON:-/home/dong/anaconda3/envs/crack_vision/bin/python}"
if [[ ! -x "$vd16_truth_python" ]]; then
  printf 'VD16 MuJoCo Python not found: %s\n' "$vd16_truth_python" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$vd16_truth_python" -c 'import mujoco, torch, numpy, yaml'
exec "$vd16_truth_python" -B "$vd16_truth_dir/play_vd16_mujoco_truth.py" "$@"
