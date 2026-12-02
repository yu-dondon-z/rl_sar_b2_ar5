#!/usr/bin/env bash
# Local MuJoCo pure-vision closed-loop deployment for VE1 (B2 + ROKAE AR5 19-DOF).
# Never uses privileged ground truth for commands; never starts real robot I/O.
set -euo pipefail
ve1_vision_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ve1_vision_python="${VE1_VISION_PYTHON:-/home/dong/anaconda3/envs/crack_vision/bin/python}"
if [[ ! -x "$ve1_vision_python" ]]; then
  printf 'VE1 vision Python not found: %s\n' "$ve1_vision_python" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$ve1_vision_python" -c 'import mujoco, torch, cv2, numpy, yaml'
exec "$ve1_vision_python" -B "$ve1_vision_dir/deploy_ve1_vision.py" "$@"
