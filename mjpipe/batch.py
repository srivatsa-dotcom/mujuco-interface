"""Many LocoEnvs stepped as one batch in one process: the physics on a thread pool (mj_step releases the GIL),
the observation and reward for all envs at once with numpy. Gives the same observations, rewards and episodes
as the LocoEnvs one by one (tests/test_batch.py); resets, randomization and new command segments, which are
rare, still run in each LocoEnv."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from . import obs as O
from .loco import foot_contacts, jump_ref_reward, ref_pose_reward


def quat_mats(q) -> np.ndarray:
    """(N, 4) quaternions -> (N, 3, 3) rotation matrices, as loco.quat_mat."""
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


class BatchLocoEnv(DummyVecEnv):
    """A VecEnv of LocoEnvs. Between resets, an env's step state lives in the arrays here, not in the LocoEnv."""

    def __init__(self, env_fns, threads: int | None = None):
        super().__init__(env_fns)
        e = self.envs[0]
        self.n = len(self.envs)
        self.threads = max(1, min(threads or os.cpu_count() or 1, self.n))
        self.pool = ThreadPoolExecutor(self.threads)
        self.chunks = [range(i, self.n, self.threads) for i in range(self.threads)]
        lat = e.task.get("randomize", {}).get("latency_steps", [0, 0])
        self.pending = np.zeros((self.n, lat[1] + 1, e.action_space.shape[0]))
        self.obs_terms = [(t["name"], np.asarray(t["offset"], float), t["scale"]) for t in e.policy["observation"]]
        self.ctrl = None
        n = self.n
        self.last_action, self.air = np.zeros((n, e.action_space.shape[0])), np.zeros((n, len(e.foot_bodies)))
        self.latency, self.steps = np.zeros(n, int), np.zeros(n, int)
        self.t, self.jump_t, self.since_jump, self.jump_peak, self.seg_peak, self.seg_left = np.zeros((6, n))
        self.flew, self.command = np.zeros(n, bool), np.zeros((n, 3))

    # ---- step state: copied from a LocoEnv after its reset
    def _load(self, i):
        e = self.envs[i]
        self.last_action[i], self.air[i], self.latency[i], self.steps[i] = e.last_action, e.air, e.latency, e.steps
        self.t[i], self.jump_t[i], self.since_jump[i], self.jump_peak[i] = e.t, e.jump_t, e.since_jump, e.jump_peak
        self.seg_peak[i], self.flew[i], self.seg_left[i], self.command[i] = e.seg_peak, e.flew, e.seg_left, e.command
        self.pending[i] = 0.0

    def reset(self):
        obs = super().reset()
        for i in range(self.n):
            self._load(i)
        return obs

    def _physics(self, idx):
        for i in idx:
            e = self.envs[i]
            e.data.ctrl[:] = self.ctrl[i]
            mujoco.mj_step(e.model, e.data, e.substeps)

    def step_wait(self):
        e0, n = self.envs[0], self.n
        p, w, dt, k = e0.policy, e0.w, e0.dt, np.arange(n)
        action = np.clip(np.asarray(self.actions, float), -1, 1)
        self.pending[k, self.latency] = action                 # the action applied `latency` steps from now
        applied = self.pending[:, 0].copy()
        self.pending[:, :-1] = self.pending[:, 1:]
        self.ctrl = O.action_to_target(p, applied, None)
        list(self.pool.map(self._physics, self.chunks))
        prev, self.last_action = self.last_action, action
        self.steps += 1
        self.t += dt

        # observation (LocoEnv.observe and loco.raw_terms, for all envs)
        qpos = np.array([np.concatenate([e.data.qpos[:7], e.data.qpos[e.qadr]]) for e in self.envs])
        qvel = np.array([np.concatenate([e.data.qvel[:6], e.data.qvel[e.vadr]]) for e in self.envs])
        finite = np.array([np.isfinite(e.data.qpos).all() for e in self.envs])
        touch = np.array([foot_contacts(e.model, e.data, e.foot_bodies) for e in self.envs])
        if e0.randomize:
            nz = e0.task.get("randomize", {}).get("obs_noise", {})
            nj = len(e0.qadr)
            for i, e in enumerate(self.envs):      # each env's own random stream, in LocoEnv's order
                qpos[i, 7:] += e.np_random.normal(0, nz.get("joint_pos", 0), nj)
                qvel[i, 6:] += e.np_random.normal(0, nz.get("joint_vel", 0), nj)
        R = quat_mats(qpos[:, 3:7])
        ph = 2 * np.pi * self.t / p["gait_period"]
        raw = {"base_height": qpos[:, 2:3], "gravity": -R[:, 2, :], "base_lin_vel": np.einsum("nij,ni->nj", R, qvel[:, 0:3]),
               "base_ang_vel": qvel[:, 3:6], "joint_pos": qpos[:, 7:], "joint_vel": qvel[:, 6:],
               "last_action": action, "command": self.command.copy(), "clock": np.stack([np.sin(ph), np.cos(ph)], -1)}
        obs = np.concatenate([(raw[name] - off) * sc for name, off, sc in self.obs_terms], 1).astype(np.float32)

        # reward (LocoEnv.step, for all envs)
        cmd = self.command.copy()
        v, wv, g, h = raw["base_lin_vel"], raw["base_ang_vel"], raw["gravity"], raw["base_height"][:, 0]
        jp = raw["joint_pos"]
        h0, jump = p["stand_height"], cmd[:, 2] > 0.5
        first = touch & (self.air > 0)
        moving = (np.abs(cmd[:, 0]) > 0.05) | (np.abs(cmd[:, 1]) > 0.05)
        self.jump_t = np.where(jump, self.jump_t + dt, 0.0)
        self.since_jump = np.where(jump, 0.0, self.since_jump + dt)
        windup = jump & (self.jump_t < 0.4) & bool(e0.crouch_pose.any()) & (not len(e0.jump_ref))
        airborne_ok = jump | (self.since_jump < 0.6)
        go = jump & ~windup
        swing = np.sin(2 * np.pi * self.t / p["gait_period"])
        swing = np.stack([swing > 0.2, swing < -0.2], -1)
        rew = {
            "track": np.exp(-(v[:, 0] - cmd[:, 0]) ** 2 / 0.25),
            "turn": np.exp(-(wv[:, 2] - cmd[:, 1]) ** 2 / 0.25),
            "alive": 1.0,
            "upright": -(g[:, 0] ** 2 + g[:, 1] ** 2),
            "height": np.where(jump, 0.0, -np.minimum(h - 0.95 * h0, 0.0) ** 2),
            "lateral": -v[:, 1] ** 2 - 0.05 * (wv[:, 0] ** 2 + wv[:, 1] ** 2),
            "vertical": np.where(airborne_ok, 0.0, -v[:, 2] ** 2),
            "air_time": np.where(moving, np.sum((self.air - 0.25) * first, 1),
                                 np.where(airborne_ok, 0.0, -np.sum(~touch, 1) * 0.5)),
            "action_rate": -np.sum((action - prev) ** 2, 1),
            "joint_vel": -np.sum(raw["joint_vel"] ** 2, 1),
            "crouch": np.where(windup, np.exp(-2 * np.linalg.norm(jp - e0.default - e0.crouch_pose, axis=1)), 0.0),
            "jump": np.where(go, np.clip(h - h0, 0, 0.3) / 0.3 + 0.3 * np.maximum(v[:, 2], 0.0), 0.0),
            "flight": np.where(go, (~touch.any(1) & (h > h0)).astype(float), 0.0),
            "gait": np.where(moving, np.mean(np.where(swing != touch, 1.0, -0.3), 1), 0.0),
            "ref_pose": np.where(moving, ref_pose_reward(e0, jp, self.t), 0.0),
            "jump_ref": jump_ref_reward(e0, jp, jump, self.jump_t, self.since_jump) if len(e0.jump_ref) else 0.0,
        }
        up = h - h0
        self.jump_peak = np.where(airborne_ok, np.maximum(self.jump_peak, up), self.jump_peak)
        self.seg_peak = np.where(airborne_ok, np.maximum(self.seg_peak, up), self.seg_peak)
        self.flew |= airborne_ok & ~touch.any(1) & (h > h0) & ~windup
        land_s = e0.task.get("land_s", 1.5)
        lands = (self.since_jump >= land_s) & (self.since_jump - dt < land_s)
        landed = np.where(lands, w["landed"] * np.where(self.flew, np.minimum(self.seg_peak, 0.15) / 0.15, -0.5), 0.0)
        self.seg_peak[lands], self.flew[lands] = 0.0, False
        self.air = np.where(touch, 0.0, self.air + dt)
        reward = sum(w[key] * x for key, x in rew.items()) * dt * 10 + landed
        fell = (h < 0.55 * h0) | (g[:, 2] > -0.6) | ~finite
        reward = reward - np.where(fell, w["fall"], 0.0)
        self.seg_left -= dt
        for i in np.flatnonzero(self.seg_left <= 0):           # new command segment, from that env's random stream
            e = self.envs[i]
            e.command = self.command[i].tolist()
            e.next_segment()
            self.command[i], self.seg_left[i] = e.command, e.seg_left
        trunc = self.steps >= e0.max_steps

        for i, e in enumerate(self.envs):
            d = e.data
            info = {"fell": bool(fell[i]), "x": float(d.qpos[0]), "y": float(d.qpos[1]), "height": float(h[i]),
                    "vx": float(v[i, 0]), "command": cmd[i].tolist(), "jump_peak": float(self.jump_peak[i]),
                    "TimeLimit.truncated": bool(trunc[i] and not fell[i])}
            self.buf_rews[i], self.buf_dones[i], self.buf_infos[i] = reward[i], fell[i] or trunc[i], info
            o = obs[i]
            if self.buf_dones[i]:
                info["terminal_observation"] = o
                o, self.reset_infos[i] = e.reset()
                self._load(i)
            self._save_obs(i, o)
        return self._obs_from_buf(), np.copy(self.buf_rews), np.copy(self.buf_dones), [dict(x) for x in self.buf_infos]

    def close(self):
        self.pool.shutdown()
        super().close()
