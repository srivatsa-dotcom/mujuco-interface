"""The ROS node's policy loop (ros2/mjpipe_ros/runner.py, no ROS needed) against the training env, its safety
rules, and mjpipe validate on a run that is MuJoCo itself."""
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ros2", "mjpipe_ros"))
from mjpipe_ros.runner import PolicyRunner  # noqa: E402

from mjpipe.env import MjEnv  # noqa: E402
from mjpipe.rosgen import gen_gazebo  # noqa: E402
from mjpipe.task import load_task  # noqa: E402
from mjpipe.validate import run_mujoco, validate  # noqa: E402

ZOO = os.path.join(ROOT, "zoo", "arm6_reach")
SEMI = os.path.join(ROOT, "zoo", "semi_humanoid_reach")


def test_runner_drives_the_robot_like_training():
    env = MjEnv(load_task(os.path.join(ZOO, "task.yaml")), randomize=False)
    sess = ort.InferenceSession(os.path.join(ZOO, "policy.onnx"), providers=["CPUExecutionProvider"])
    r = PolicyRunner(os.path.join(ZOO, "policy.json"))
    obs, _ = env.reset(seed=3)
    q, qd = env.joint_state()
    r.set_state(env.policy["joints"][::-1], q[::-1], qd[::-1], now=0.0)   # joint_states in another order
    r.target[:] = env.target
    r.set_enabled(True)
    for k in range(100):
        a = sess.run(None, {"obs": obs[None]})[0][0]
        got, why = r.step(now=k * 0.02)
        assert why is None
        obs, *_ = env.step(a)
        np.testing.assert_allclose(got, env.joint_target, atol=1e-6)
        q, qd = env.joint_state()
        r.set_state(env.policy["joints"], q, qd, now=k * 0.02)
    assert np.linalg.norm(env.raw["ee_to_target"]) < 0.03


def test_runner_holds_pose_when_disabled_or_stale():
    r = PolicyRunner(os.path.join(ZOO, "policy.json"), state_timeout=0.1)
    assert r.step(0.0) == (None, "waiting for joint_states")
    q = np.array(r.policy["default_pose"])
    r.set_state(r.policy["joints"], q, np.zeros(6), now=0.0)
    t, why = r.step(0.0)
    assert "disabled" in why and np.allclose(t, q)
    r.set_enabled(True)
    t, why = r.step(0.05)
    assert why is None
    held, why = r.step(0.5)                       # no joint_states for 0.5 s
    assert "timed out" in why and np.allclose(held, t)
    with pytest.raises(KeyError):
        r.set_state(["shoulder_pan"], [0.0], [0.0], now=1.0)


@pytest.mark.parametrize("zoo", [ZOO, SEMI])
def test_validate_passes_when_gazebo_is_mujoco(tmp_path, zoo):
    b = str(tmp_path / "bundle")
    gen_gazebo(zoo, b)
    sched = json.load(open(os.path.join(b, "schedule.json")))
    sched["targets"] = sched["targets"][:3]
    json.dump(sched, open(os.path.join(b, "schedule.json"), "w"))
    run = run_mujoco(zoo, sched, json.load(open(os.path.join(zoo, "policy.json")))["default_pose"])
    json.dump(run, open(os.path.join(b, "gazebo_run.json"), "w"))
    r = validate(zoo, b)
    assert r["pass"] and r["ee_path_rms_diff_m"] < 1e-9 and r["gazebo"]["success_rate"] == 1.0
    assert "PASS" in open(os.path.join(b, "validate_report.md")).read()
