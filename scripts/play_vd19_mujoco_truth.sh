#!/usr/bin/env bash
# Local CPU motion diagnosis, not robot control or visual deployment.
set -euo pipefail
vd19_truth_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
vd19_truth_python="${VD19_MUJOCO_PYTHON:-/home/dong/anaconda3/envs/crack_vision/bin/python}"
if [[ ! -x "$vd19_truth_python" ]]; then
  printf 'VD19 MuJoCo Python not found: %s\n' "$vd19_truth_python" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$vd19_truth_python" -c 'import mujoco, torch, numpy, yaml'
exec "$vd19_truth_python" -B "$vd19_truth_dir/play_vd19_mujoco_truth.py" "$@"
