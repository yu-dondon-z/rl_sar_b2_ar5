#!/usr/bin/env bash
# Local MuJoCo pure-vision PI closed-loop deployment for VF2 (B2 + ROKAE AR5 19-DOF, 74-D obs).
# Never uses privileged ground truth for commands; never starts real robot I/O.
set -euo pipefail
vf2_vision_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
vf2_vision_python="${VF2_VISION_PYTHON:-/home/dong/anaconda3/envs/crack_vision/bin/python}"
if [[ ! -x "$vf2_vision_python" ]]; then
  printf 'VF2 vision Python not found: %s\n' "$vf2_vision_python" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$vf2_vision_python" -c 'import mujoco, torch, cv2, numpy, yaml'
exec "$vf2_vision_python" -B "$vf2_vision_dir/deploy_vf2_vision.py" "$@"
