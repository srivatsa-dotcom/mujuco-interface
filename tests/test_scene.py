"""The training scene (mjpipe/scene.py) must equal the one the website builds (js/robot.js)."""
import json
import os
import subprocess

import mujoco
import numpy as np
import pytest

from mjpipe.scene import load_model, pd_gains, robot_mjcf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF = os.path.join(ROOT, "examples", "arm6.urdf")


def test_pd_gains_patterns():
    g = pd_gains(["shoulder_pan", "wrist_1"], {"*": [100, 5], "wrist_.*": [20, 1]})
    assert g == {"shoulder_pan": (100.0, 5.0), "wrist_1": (20.0, 1.0)}
    with pytest.raises(ValueError):
        pd_gains(["x"], {"y": [1, 1]})


def test_python_scene_equals_website_scene():
    spec = {"*": [100, 5], "wrist_.*": [20, 1]}
    m_py, _, lift = load_model(URDF, spec)
    assert m_py.nu == 6
    _, lift2 = robot_mjcf(URDF)
    assert lift == lift2
    pd = {m_py.actuator(i).name: [float(m_py.actuator_gainprm[i, 0]), float(-m_py.actuator_biasprm[i, 2])] for i in range(m_py.nu)}
    js = subprocess.run(["node", os.path.join(ROOT, "tests", "js_scene.mjs"), URDF, json.dumps(pd), repr(lift), "true"],
                        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    m_js = mujoco.MjModel.from_xml_string(js)
    for f in ["nq", "nv", "nu", "nbody", "ngeom", "njnt"]:
        assert getattr(m_py, f) == getattr(m_js, f), f
    for f in ["body_mass", "body_inertia", "body_pos", "body_quat", "jnt_range", "jnt_actfrcrange", "dof_damping",
              "actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange", "geom_size", "geom_friction"]:
        np.testing.assert_allclose(getattr(m_py, f), getattr(m_js, f), atol=1e-6, err_msg=f)
    assert m_py.opt.integrator == m_js.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
