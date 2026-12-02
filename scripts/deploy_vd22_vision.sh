#!/usr/bin/env bash
# Local MuJoCo rendered dual-camera candidate. Never starts robot I/O.
set -euo pipefail
vd22_vision_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
vd22_vision_python="${VD22_VISION_PYTHON:-/home/dong/anaconda3/envs/crack_vision/bin/python}"
if [[ ! -x "$vd22_vision_python" ]]; then
  printf 'VD22 vision Python not found: %s\n' "$vd22_vision_python" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$vd22_vision_python" -c 'import mujoco, torch, cv2, numpy, yaml'
exec "$vd22_vision_python" -B "$vd22_vision_dir/deploy_vd22_vision.py" "$@"
