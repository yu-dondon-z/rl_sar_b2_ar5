#!/usr/bin/env python3
"""Run a local VD22 gait/hold sample without replacing any deployment actor."""
from play_vd12_mujoco import main

if __name__ == '__main__':
    raise SystemExit(main(version=22))
