"""Gymnasium env built from a task.yaml. Observations come from mjpipe.obs, the same code the ROS node runs."""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np

from . import obs as O
from .task import build


class MjEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task: dict, randomize: bool = True, seed: int | None = None):
        self.task = task
        self.model, self.xml, self.policy, _ = build(task)
        self.data = mujoco.MjData(self.model)
        m, p = self.model, self.policy
        m.opt.timestep = task["physics_dt"]
        self.substeps = round(1.0 / (task["control_hz"] * task["physics_dt"]))
        self.max_steps = round(task["episode_s"] * task["control_hz"])
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in p["joints"]])
        self.vadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in p["joints"]])
        kin = p["kinematics"]
        self.base_id, self.ee_ids = m.body(kin["base"]).id, [m.body(e["name"]).id for e in kin["ees"]]
        self.randomize = randomize
        self.nominal = {k: getattr(m, k).copy() for k in ("geom_friction", "body_mass", "actuator_gainprm", "actuator_biasprm")}
        n = len(p["joints"])
        nobs = sum(t["size"] for t in p["observation"])
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (nobs,), np.float32)
        self.np_random, _ = gym.utils.seeding.np_random(seed)

    # ---- state the robot would report: joint_states, plus the commanded target
    def joint_state(self):
        return self.data.qpos[self.qadr].copy(), self.data.qvel[self.vadr].copy()

    def observe(self, noise: bool = False) -> np.ndarray:
        q, qd = self.joint_state()
        if noise:
            nz = self.task.get("randomize", {}).get("obs_noise", {})
            q = q + self.np_random.normal(0, nz.get("joint_pos", 0), q.shape)
            qd = qd + self.np_random.normal(0, nz.get("joint_vel", 0), qd.shape)
        self.raw = O.raw_terms(self.policy, q, qd, self.target, self.last_action, self.joint_target)
        return O.build(self.policy, self.raw)

    def ee_mujoco(self) -> np.ndarray:
        """End effectors in the base frame as MuJoCo computes them (tests compare it with kinematics.fk)."""
        d = self.data
        R = d.xmat[self.base_id].reshape(3, 3)
        return np.concatenate([R.T @ (d.xpos[i] - d.xpos[self.base_id]) for i in self.ee_ids])

    def _domain_randomize(self):
        m, r, R = self.model, self.task.get("randomize", {}), self.np_random
        for k, v in self.nominal.items():
            getattr(m, k)[:] = v
        self.latency = 0
        if not self.randomize:
            return
        if "friction" in r:
            m.geom_friction[:, 0] *= R.uniform(*r["friction"])
        if "mass" in r:
            m.body_mass[:] *= R.uniform(*r["mass"], m.nbody)
        if "motor" in r:
            s = R.uniform(*r["motor"], m.nu)
            m.actuator_gainprm[:, 0] *= s
            m.actuator_biasprm[:, 1:3] *= s[:, None]
        if "latency_steps" in r:
            self.latency = int(R.integers(r["latency_steps"][0], r["latency_steps"][1] + 1))

    def sample_target(self):
        c = self.policy["commands"]["target"]
        return np.asarray(c["center"]) + self.np_random.uniform(-1, 1, c["size"]) * np.asarray(c["half_extent"])

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)
        self._domain_randomize()
        mujoco.mj_resetData(self.model, self.data)
        o = options or {}
        q0 = np.asarray(o["q"]) if "q" in o else np.asarray(self.policy["default_pose"]) + self.np_random.uniform(-0.1, 0.1, len(self.qadr))
        self.data.qpos[self.qadr] = q0
        self.data.ctrl[:] = self.joint_target = q0
        if "qd" in o:
            self.data.qvel[self.vadr] = o["qd"]
        mujoco.mj_forward(self.model, self.data)
        self.target = np.asarray(o["target"]) if "target" in o else self.sample_target()
        self.last_action = np.zeros(len(self.qadr))
        self.pending = [self.last_action] * self.latency
        self.steps = 0
        return self.observe(noise=self.randomize), {}

    def step(self, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        self.pending.append(action)
        applied = self.pending.pop(0)
        self.data.ctrl[:] = self.joint_target = O.action_to_target(self.policy, applied, self.joint_target)
        mujoco.mj_step(self.model, self.data, self.substeps)
        prev, self.last_action = self.last_action, action
        self.steps += 1
        obs = self.observe(noise=self.randomize)
        ds = np.linalg.norm(self.raw["ee_to_target"].reshape(-1, 3), axis=1)
        d = float(ds.max())                    # the worst hand decides success
        qd = self.raw["joint_vel"]
        reward = np.sum(-ds + 0.5 * (1 - np.tanh(ds / 0.05))) - 0.01 * np.sum((action - prev) ** 2) - 0.001 * np.sum(qd ** 2)
        info = {"distance": d, "success": d < self.task["success_m"]}
        bad = not np.isfinite(self.data.qpos).all()
        return obs, float(reward) - (10.0 if bad else 0.0), bad, self.steps >= self.max_steps, info
