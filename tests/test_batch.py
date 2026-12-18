"""BatchLocoEnv must give the same observations, rewards and episodes as the LocoEnvs one by one."""
import os

import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from mjpipe.batch import BatchLocoEnv
from mjpipe.loco import LocoEnv
from mjpipe.task import load_task

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WALK = load_task(os.path.join(ROOT, "examples", "humanoid_walk.yaml"))


@pytest.mark.parametrize("extra", [{}, {"crouch_pose": {"left_knee": 0.5, "right_knee": 0.5}},
                                   {"crouch_pose": {"left_knee": 0.5}, "jump_ref": [[0, 0], [0.3, 1], [1, 1]]}],
                         ids=["walk", "crouch", "jump_ref"])
def test_batch_matches_one_by_one(extra):
    task = {**WALK, **extra, "episode_s": 1}            # short episodes, so the run has time-outs as well as falls
    fns = [lambda i=i: LocoEnv(task, randomize=True, seed=i) for i in range(6)]
    ref, bat = DummyVecEnv(fns), BatchLocoEnv(fns, threads=3)
    ref.seed(7), bat.seed(7)
    assert np.array_equal(ref.reset(), bat.reset())
    rng = np.random.default_rng(0)
    scale = np.array([0.05, 0.05, 0.3, 0.3, 1.0, 1.0])[:, None]   # calm envs reach the time limit, wild ones fall
    timeouts = falls = 0
    for step in range(400):
        a = rng.uniform(-1, 1, (6, ref.action_space.shape[0])) * scale
        o1, r1, d1, i1 = ref.step(a)
        o2, r2, d2, i2 = bat.step(a)
        np.testing.assert_allclose(o2, o1, atol=1e-5, err_msg=f"step {step}")
        np.testing.assert_allclose(r2, r1, atol=1e-6, err_msg=f"step {step}")
        assert np.array_equal(d1, d2), step
        for x, y in zip(i1, i2):
            assert x.keys() == y.keys() and x["fell"] == y["fell"] and x["command"] == y["command"], step
            assert x["TimeLimit.truncated"] == y["TimeLimit.truncated"], step
            timeouts, falls = timeouts + x["TimeLimit.truncated"], falls + x["fell"]
            if "terminal_observation" in x:
                np.testing.assert_allclose(y["terminal_observation"], x["terminal_observation"], atol=1e-5)
    assert timeouts and falls                            # both kinds of episode end, and the restarts after them
    bat.close()
