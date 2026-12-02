#!/usr/bin/env bash
# Local MuJoCo pure-vision PI closed-loop deployment for VF3 (decoupled leg 66->12 / arm 74->7).
# Never uses privileged ground truth for commands; never starts real robot I/O.
set -euo pipefail
vf3_vision_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
vf3_vision_python="${VF3_VISION_PYTHON:-/home/dong/anaconda3/envs/crack_vision/bin/python}"
if [[ ! -x "$vf3_vision_python" ]]; then
  printf 'VF3 vision Python not found: %s\n' "$vf3_vision_python" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$vf3_vision_python" -c 'import mujoco, torch, cv2, numpy, yaml'
vf3_default_ckpt="/home/dong/b2_z1_VD2/releases/vf3_split_track_stop_current/model_750.pt"
exec "$vf3_vision_python" -B "$vf3_vision_dir/deploy_vf2_vision.py" \
  --checkpoint "$vf3_default_ckpt" "$@"
