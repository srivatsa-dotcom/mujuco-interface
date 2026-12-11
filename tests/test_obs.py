"""Training-time and ROS-node observation building must give the same vector for the same state."""
import os

import numpy as np
import pytest

from mjpipe import obs as O
from mjpipe.env import MjEnv
from mjpipe.kinematics import fk
from mjpipe.task import load_task

TASK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "arm6_reach.yaml")


def ros_node_obs(policy, names, pos, vel, target, last_action, joint_target):
    """Exactly what mjpipe_ros/policy_node does with a JointState message."""
    q, qd = O.from_joint_state(policy, names, pos, vel)
    return O.build(policy, O.raw_terms(policy, q, qd, target, last_action, joint_target))


def test_env_and_ros_node_build_the_same_observation():
    env = MjEnv(load_task(TASK), randomize=False, seed=0)
    rng = np.random.default_rng(1)
    env.reset(seed=0)
    for _ in range(20):
        obs, *_ = env.step(rng.uniform(-1, 1, env.action_space.shape))
        q, qd = env.joint_state()
        perm = rng.permutation(len(q))                     # joint_states arrive in any order
        names = [env.policy["joints"][i] for i in perm] + ["some_gripper_joint"]
        node = ros_node_obs(env.policy, names, list(q[perm]) + [0.0], list(qd[perm]) + [0.0], env.target, env.last_action, env.joint_target)
        np.testing.assert_allclose(obs, node, atol=1e-6)


@pytest.mark.parametrize("task", ["arm6_reach.yaml", "semi_humanoid_reach.yaml"])
def test_fk_matches_mujoco(task):
    env = MjEnv(load_task(os.path.join(os.path.dirname(TASK), task)), randomize=False)
    rng = np.random.default_rng(2)
    lim = np.asarray(env.policy["joint_limits"])
    for _ in range(50):
        q = rng.uniform(lim[:, 0], lim[:, 1])
        env.data.qpos[env.qadr] = q
        import mujoco
        mujoco.mj_kinematics(env.model, env.data)
        np.testing.assert_allclose(fk(env.policy["kinematics"], dict(zip(env.policy["joints"], q))), env.ee_mujoco(), atol=1e-9)


def test_action_mapping_clips_to_limits():
    env = MjEnv(load_task(TASK), randomize=False)
    p = env.policy
    q = np.array([l[1] for l in p["joint_limits"]])
    t = O.action_to_target(p, np.full(len(q), 5.0), q)
    np.testing.assert_allclose(t, q)
