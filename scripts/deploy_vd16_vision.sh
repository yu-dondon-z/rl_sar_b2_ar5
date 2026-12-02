#!/usr/bin/env bash
# Local MuJoCo dual-camera candidate, never a hardware launch.
set -euo pipefail
vd16_vision_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
vd16_vision_python="${VD16_VISION_PYTHON:-/home/dong/anaconda3/envs/crack_vision/bin/python}"
if [[ ! -x "$vd16_vision_python" ]]; then
  printf 'VD16 vision Python not found: %s\n' "$vd16_vision_python" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$vd16_vision_python" -c 'import mujoco, torch, cv2, numpy, yaml'
exec "$vd16_vision_python" -B "$vd16_vision_dir/deploy_vd16_vision.py" "$@"
