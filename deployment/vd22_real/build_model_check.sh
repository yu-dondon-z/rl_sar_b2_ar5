#!/usr/bin/env bash
# Pure model checker, linked to the installed controller's model library.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
controller_root="${1:-/home/unitree/z1_controller}"
arch="$(uname -m)"
vendor_lib="$controller_root/lib/libZ1_${arch}.so"
test -f "$controller_root/include/model/ArmModel.h"
test -f "$vendor_lib"
mkdir -p build/bin
g++ -std=c++17 -O2 check_z1_model.cpp -I"$controller_root/include" \
  -I/usr/include/eigen3 "$vendor_lib" -pthread \
  -Wl,-rpath,"$controller_root/lib" -o build/bin/check_z1_model
printf 'Built model-only checker: %s\n' "$PWD/build/bin/check_z1_model"
