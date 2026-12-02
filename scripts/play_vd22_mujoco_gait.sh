#!/usr/bin/env bash
# Local CPU MuJoCo gait/hold only. No dual-camera or robot control.
set -euo pipefail
vd22_mj_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
vd22_mj_python="${VD22_MUJOCO_PYTHON:-/home/dong/anaconda3/envs/crack_vision/bin/python}"
if [[ ! -x "$vd22_mj_python" ]]; then
  printf 'VD22 MuJoCo Python not found: %s\n' "$vd22_mj_python" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec "$vd22_mj_python" -B "$vd22_mj_dir/play_vd22_mujoco_gait.py" "$@"
