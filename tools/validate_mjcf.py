#!/usr/bin/env python3
"""Check that MJCF files load in MuJoCo (and take one physics step).

    pip install mujoco
    python3 tools/validate_mjcf.py scene.xml [more.xml ...]

Exits with status 1 if any file fails to load.
"""
import sys

import mujoco

bad = 0
for path in sys.argv[1:]:
    try:
        model = mujoco.MjModel.from_xml_path(path)
        mujoco.mj_step(model, mujoco.MjData(model))
        print(f"ok    {path}  ({model.nbody - 1} bodies, {model.ngeom} geoms)")
    except Exception as e:  # MuJoCo raises ValueError for XML/compile errors
        bad += 1
        print(f"FAIL  {path}\n      {e}")
sys.exit(1 if bad or len(sys.argv) < 2 else 0)
