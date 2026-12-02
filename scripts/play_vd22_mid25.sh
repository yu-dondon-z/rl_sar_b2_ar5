#!/usr/bin/env bash
# Simulation-only mid25 candidate, no cameras or robot IO.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ck='/home/dong/b2_z1_VD2/logs/rsl_rl/b2_z1_vd22_staged_amp/2026-11-20_10-10-56_auto_mid25_32b24ff90d1e/model_999.pt'
exec bash "$here/play_vd22_mujoco_gait.sh" --mid25 move --checkpoint "$ck" --output-root "$here/../outputs/vd22_mid25_mujoco_no_vision" "$@"
