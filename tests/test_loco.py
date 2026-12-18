"""Walking: the env, the automatic task for an uploaded humanoid, and the GitHub job runner's task file."""
import json
import os

import numpy as np
import yaml

from mjpipe.jobrun import auto_task, prepare
from mjpipe.loco import LocoEnv
from mjpipe.task import load_task

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF = os.path.join(ROOT, "examples", "humanoid.urdf")


def test_stands_at_default_pose_and_falls_when_pushed_over():
    env = LocoEnv(load_task(os.path.join(ROOT, "examples", "humanoid_walk.yaml")), randomize=False, seed=0)
    obs, _ = env.reset(seed=0, options={"exact": True, "segments": [([0, 0, 0], 10)]})
    assert obs.shape == env.observation_space.shape and np.isfinite(obs).all()
    for _ in range(25):                                   # 0.5 s holding the default pose
        _, _, term, _, info = env.step(np.zeros(env.action_space.shape))
    assert not term and abs(info["height"] - env.policy["stand_height"]) < 0.05
    env.data.qvel[0] = 3.0                                # shove it
    env.data.qvel[4] = 8.0
    fell = any(env.step(np.zeros(env.action_space.shape))[2] for _ in range(100))
    assert fell


def test_jump_reference_rewards_the_crouch_at_its_time():
    task = load_task(os.path.join(ROOT, "examples", "humanoid_walk.yaml"))
    task.update(crouch_pose={"left_knee": 0.5}, jump_ref=[[0, 0], [0.3, 1], [1, 1]])
    env = LocoEnv(task, randomize=False, seed=0)
    env.reset(options={"exact": True})
    q = np.asarray(env.policy["default_pose"])
    env.jclock = 0.0
    assert env.jump_ref_reward(q) > 0.99                    # standing pose at the start of the jump
    env.jclock = 0.5
    assert abs(env.jump_ref_reward(q) - np.exp(-1)) < 1e-6  # crouch wanted (0.5 rad on the knee), standing is off
    assert env.policy["jump_clock"] == 1.2
    env.reset(options={"exact": True, "segments": [([0, 0, 1], 0.1), ([0, 0, 0], 5)]})
    clocks = [env.step(np.zeros(env.action_space.shape)) and env.raw["clock"].copy() for _ in range(70)]
    assert np.allclose(clocks[0], [np.sin(np.pi * 0.02 / 1.2), np.cos(np.pi * 0.02 / 1.2)])   # 1 step into the jump
    assert np.allclose(clocks[-1], [0, -1], atol=1e-9)                                        # after the clock ran out


def test_auto_task_finds_the_feet_and_leg_joints(tmp_path):
    t = auto_task(URDF)
    assert t["feet"] == ["left_foot", "right_foot"]
    assert "left_knee" in t["pd"] and "right_ankle_roll" in t["pd"] and "*" in t["pd"]
    assert t["pd"]["left_ankle_roll"][0] < t["pd"]["left_knee"][0]
    assert t["swing_pose"] == [{"left_knee": 0.34}, {"right_knee": 0.34}]   # bends the way its range allows
    assert t["default_pose"] == {"left_knee": 0.5, "left_ankle_pitch": -0.25, "left_hip_pitch": -0.25,
                                 "right_knee": 0.5, "right_ankle_pitch": -0.25, "right_hip_pitch": -0.25}   # crouch, feet flat
    (tmp_path / "robot").mkdir()
    (tmp_path / "robot" / "h.urdf").write_text(open(URDF).read())
    (tmp_path / "job.json").write_text(json.dumps({"robot": "robot/h.urdf", "task": {"train": {"steps": 1000}}}))
    task = load_task(prepare(str(tmp_path), str(tmp_path / "work")))
    assert task["task"] == "locomotion" and task["train"]["steps"] == 1000 and task["train"]["envs"] == 16
    (tmp_path / "job.json").write_text(json.dumps({"robot": "../../etc/passwd"}))
    try:
        prepare(str(tmp_path), str(tmp_path / "work"))
        raise AssertionError("a robot path outside the job was accepted")
    except ValueError:
        pass
