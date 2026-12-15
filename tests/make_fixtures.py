"""Writes tests/fixtures/arm6_obs.json: states and the observation/targets mjpipe builds for them.
tests/policy.test.js checks js/policy.js gives the same. Re-run after changing obs.py: python tests/make_fixtures.py"""
import json
import os

import numpy as np

from mjpipe import obs as O
from mjpipe.env import MjEnv
from mjpipe.task import load_task

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    env = MjEnv(load_task(os.path.join(ROOT, "examples", "arm6_reach.yaml")), randomize=False)
    p, rng, cases = env.policy, np.random.default_rng(3), []
    lim = np.asarray(p["joint_limits"])
    for _ in range(8):
        n = len(p["joints"])
        c = {"q": rng.uniform(lim[:, 0], lim[:, 1]), "qd": rng.normal(0, 2, n), "target": env.sample_target(),
             "last_action": rng.uniform(-1, 1, n), "joint_target": rng.uniform(lim[:, 0], lim[:, 1]),
             "action": rng.uniform(-1.5, 1.5, n)}
        c["obs"] = O.build(p, O.raw_terms(p, c["q"], c["qd"], c["target"], c["last_action"], c["joint_target"]))
        c["new_target"] = O.action_to_target(p, c["action"], c["joint_target"])
        cases.append({k: np.asarray(v).tolist() for k, v in c.items()})
    os.makedirs(os.path.join(ROOT, "tests", "fixtures"), exist_ok=True)
    p = {k: v for k, v in p.items() if k != "urdf_sha256"}   # keep the fixture stable across URDF edits
    with open(os.path.join(ROOT, "tests", "fixtures", "arm6_obs.json"), "w") as f:
        json.dump({"policy": p, "cases": cases}, f)

    # humanoid walking: states from a short random rollout, the observation loco.py builds for them
    from mjpipe.loco import LocoEnv
    env = LocoEnv(load_task(os.path.join(ROOT, "examples", "humanoid_walk.yaml")), randomize=False, seed=0)
    env.reset(seed=0)
    p, cases = env.policy, []
    for k in range(40):
        obs, _, _, _, info = env.step(rng.uniform(-1, 1, len(p["joints"])))
        if k % 5 == 4:
            d = env.data
            cases.append({"qpos": np.concatenate([d.qpos[:7], d.qpos[env.qadr]]).tolist(),
                          "qvel": np.concatenate([d.qvel[:6], d.qvel[env.vadr]]).tolist(),
                          "last_action": env.last_action.tolist(), "command": info["command"], "t": env.t, "obs": obs.tolist()})
    p = {k: v for k, v in p.items() if k != "urdf_sha256"}
    with open(os.path.join(ROOT, "tests", "fixtures", "humanoid_obs.json"), "w") as f:
        json.dump({"policy": p, "cases": cases}, f)
