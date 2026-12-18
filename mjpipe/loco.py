"""Humanoid locomotion: one policy that follows a command [forward m/s, turn rad/s, jump 0/1].

The chat on the website turns "walk 3 m and jump" into a timed list of such commands; js/policy.js locoRaw is
the browser port of raw_terms below. The base is free (a freejoint), the legs are PD position servos.
"""
from __future__ import annotations

import hashlib

import gymnasium as gym
import mujoco
import numpy as np

from . import obs as O
from .env import MjEnv
from .scene import load_model, lowest_point, pd_gains


def quat_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def raw_terms(policy: dict, qpos, qvel, last_action, command, t: float) -> dict:
    """qpos/qvel: the freejoint (7 + 6 values) followed by the policy joints, in policy order."""
    qpos, qvel = np.asarray(qpos, float), np.asarray(qvel, float)
    R = quat_mat(qpos[3:7])
    # jump policies: t is the time since the jump command started, the clock runs half a turn and then stays
    ph = np.pi * min(t, policy["jump_clock"]) / policy["jump_clock"] if "jump_clock" in policy else 2 * np.pi * t / policy["gait_period"]
    return {"base_height": qpos[2:3], "gravity": R.T @ np.array([0.0, 0.0, -1.0]),
            "base_lin_vel": R.T @ qvel[0:3], "base_ang_vel": qvel[3:6],      # freejoint angular velocity is already local
            "joint_pos": qpos[7:], "joint_vel": qvel[6:], "last_action": np.asarray(last_action, float),
            "command": np.asarray(command, float), "clock": np.array([np.sin(ph), np.cos(ph)])}


def build(task: dict):
    model, xml, _ = load_model(task["robot"], task["pd"], fixed=False)
    joints = [model.actuator(i).name for i in range(model.nu)]
    jid = [model.joint(j).id for j in joints]
    dp = task.get("default_pose", {})
    if set(dp) - set(joints):
        raise ValueError(f"default_pose names unknown joints {sorted(set(dp) - set(joints))}")
    default = [float(dp.get(j, 0.0)) for j in joints]
    # standing height: put the default pose on the floor
    d = mujoco.MjData(model)
    d.qpos[[model.jnt_qposadr[i] for i in jid]] = default
    mujoco.mj_forward(model, d)
    feet = [model.body(f).id for f in task["feet"]]
    low = lowest_point_data(model, d, feet)
    stand = float(d.qpos[2] - low + 0.002)
    model.qpos0[2] = stand            # only the free base: hinge angles are measured from qpos0, so it must stay 0 there
    gains = pd_gains(joints, task["pd"])
    with open(task["robot"], "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    n, c = len(joints), task["commands"]
    policy = {
        "format": 1, "robot_class": task["class"], "task": "locomotion", "urdf_sha256": sha,
        "joints": joints, "control_hz": task["control_hz"],
        "action": {"type": "position", "mode": "absolute", "scale": task["action"]["scale"], "clip": 1.0, "size": n},
        "pd": {"kp": [gains[j][0] for j in joints], "kd": [gains[j][1] for j in joints]},
        "default_pose": default,
        "joint_limits": [model.jnt_range[i].tolist() if model.jnt_limited[i] else [-1e9, 1e9] for i in jid],
        "effort_limits": [model.jnt_actfrcrange[i].tolist() for i in jid],
        "base": model.body(model.jnt_bodyid[0]).name, "feet": task["feet"],
        "stand_height": stand, "gait_period": task.get("gait_period", 0.8),
        "jump_s": task.get("jump_s", 0.6), "physics_dt": task["physics_dt"],
        # [forward m/s in the base frame, turn rad/s, jump 0/1]
        "commands": {"velocity": {"size": 3, "names": ["forward", "turn", "jump"], "unit": ["m/s", "rad/s", "1"],
                                  "default": [0.0, 0.0, 0.0], "forward": c["forward"], "turn": c["turn"]}},
        "observation": [
            {"name": "base_height", "size": 1, "unit": "m", "offset": stand, "scale": 2.0},
            {"name": "gravity", "size": 3, "unit": "1", "offset": 0.0, "scale": 1.0},
            {"name": "base_lin_vel", "size": 3, "unit": "m/s", "offset": 0.0, "scale": 1.0},
            {"name": "base_ang_vel", "size": 3, "unit": "rad/s", "offset": 0.0, "scale": 0.25},
            {"name": "joint_pos", "size": n, "unit": "rad", "offset": default, "scale": 1.0},
            {"name": "joint_vel", "size": n, "unit": "rad/s", "offset": 0.0, "scale": 0.05},
            {"name": "last_action", "size": n, "unit": "1", "offset": 0.0, "scale": 1.0},
            {"name": "command", "size": 3, "unit": "mixed", "offset": 0.0, "scale": 1.0},
            {"name": "clock", "size": 2, "unit": "1", "offset": 0.0, "scale": 1.0},
        ],
    }
    if task.get("jump_ref"):
        policy["jump_clock"] = float(task["jump_ref"][-1][0]) + 0.2
    return model, xml, policy


def lowest_point_data(m, d, bodies) -> float:
    """Lowest point of the collision shapes of these bodies (the feet)."""
    col = ((m.geom_contype != 0) | (m.geom_conaffinity != 0)) & np.isin(m.geom_bodyid, bodies)
    low = np.inf
    for g in np.flatnonzero(col):
        a, x = m.geom_aabb[g], d.geom_xmat[g, 6:9]
        low = min(low, d.geom_xpos[g, 2] + x @ a[:3] - np.abs(x) @ a[3:])
    return float(low)


class LocoEnv(MjEnv):
    """Episodes are a few command segments: stand, walk/turn, or jump (flag on for jump_s, then stand)."""

    def __init__(self, task: dict, randomize: bool = True, seed: int | None = None):
        self.task = task
        self.model, self.xml, self.policy = build(task)
        m, p = self.model, self.policy
        self.data = mujoco.MjData(m)
        m.opt.timestep = task["physics_dt"]
        self.substeps = round(1.0 / (task["control_hz"] * task["physics_dt"]))
        self.dt = 1.0 / task["control_hz"]
        self.max_steps = round(task["episode_s"] * task["control_hz"])
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in p["joints"]])
        self.vadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in p["joints"]])
        self.foot_geoms = [np.flatnonzero(m.geom_bodyid == m.body(f).id) for f in p["feet"]]
        self.randomize = randomize
        self.nominal = {k: getattr(m, k).copy() for k in ("geom_friction", "body_mass", "actuator_gainprm", "actuator_biasprm")}
        n = len(p["joints"])
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (sum(t["size"] for t in p["observation"]),), np.float32)
        self.np_random, _ = gym.utils.seeding.np_random(seed)
        self.w = {"track": 2.0, "turn": 1.0, "alive": 0.2, "upright": 1.0, "height": 10.0, "lateral": 0.5,
                  "vertical": 0.5, "air_time": 1.0, "action_rate": 0.01, "joint_vel": 1e-4, "jump": 3.0, "flight": 2.0, "crouch": 1.5, "landed": 20.0, "fall": 5.0, "jump_ref": 3.0, "gait": 1.2, "ref_pose": 1.6, **task.get("reward", {})}
        # humanoid-gym style reference stepping: joint offsets for each foot's swing (task swing_pose, one dict per foot)
        self.crouch_pose = np.array([task.get("crouch_pose", {}).get(j, 0.0) for j in p["joints"]])   # jump wind-up, offsets
        # reference jump: [[seconds from the jump command, crouch amount]], the pose is default + amount * crouch_pose
        # (1 = full crouch, negative = legs stretched for the push-off); after the last key it holds the last amount
        self.jump_ref = np.array(task.get("jump_ref", []), float).reshape(-1, 2)
        self.swing_pose = np.array([[sp.get(j, 0.0) for j in p["joints"]] for sp in task.get("swing_pose", [{}] * len(p["feet"]))])

    def sample_segment(self):
        c, R = self.policy["commands"]["velocity"], self.np_random
        mix = self.task.get("command_mix", {"stand": 0.15, "walk": 0.65, "jump": 0.2})
        kind = R.choice(list(mix), p=np.array(list(mix.values())) / sum(mix.values()))
        if kind == "stand":
            return [0.0, 0.0, 0.0], R.uniform(2, 4)
        if kind == "jump":
            return [0.0, 0.0, 1.0], self.task.get("jump_s", 0.6)
        return [R.uniform(*c["forward"]), R.uniform(*c["turn"]) * (R.random() < 0.5), 0.0], R.uniform(2, 5)

    def foot_contacts(self) -> np.ndarray:
        d = self.data
        touch = np.zeros(len(self.foot_geoms), bool)
        for i in range(d.ncon):
            g = (d.contact[i].geom1, d.contact[i].geom2)
            for k, fg in enumerate(self.foot_geoms):
                touch[k] |= g[0] in fg or g[1] in fg
        return touch

    def ref_pose_reward(self, q) -> float:
        """humanoid-gym _reward_joint_pos: close to default pose + the swing offsets, scaled by the clock."""
        s = np.sin(2 * np.pi * self.t / self.policy["gait_period"])
        amount = np.array([max(s, 0.0), max(-s, 0.0)]) * (abs(s) >= 0.1)      # left swings on sin > 0; double support near 0
        d = np.linalg.norm(q - np.asarray(self.policy["default_pose"]) - amount @ self.swing_pose)
        return float(np.exp(-2 * d) - 0.2 * min(d, 0.5))

    def jump_ref_reward(self, q) -> float:
        amount = np.interp(self.jclock, self.jump_ref[:, 0], self.jump_ref[:, 1])
        return float(np.exp(-2 * np.linalg.norm(q - np.asarray(self.policy["default_pose"]) - amount * self.crouch_pose)))

    def swing(self) -> np.ndarray:
        s = np.sin(2 * np.pi * self.t / self.policy["gait_period"])
        return np.array([s > 0.2, s < -0.2])

    def observe(self, noise: bool = False) -> np.ndarray:
        d = self.data
        qpos = np.concatenate([d.qpos[:7], d.qpos[self.qadr]])
        qvel = np.concatenate([d.qvel[:6], d.qvel[self.vadr]])
        if noise:
            nz = self.task.get("randomize", {}).get("obs_noise", {})
            qpos[7:] += self.np_random.normal(0, nz.get("joint_pos", 0), len(self.qadr))
            qvel[6:] += self.np_random.normal(0, nz.get("joint_vel", 0), len(self.vadr))
        self.raw = raw_terms(self.policy, qpos, qvel, self.last_action, self.command,
                             self.jclock if "jump_clock" in self.policy else self.t)
        return O.build(self.policy, self.raw)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)
        self._domain_randomize()
        mujoco.mj_resetData(self.model, self.data)          # base at standing height; joints set below
        o = options or {}
        q0 = np.asarray(self.policy["default_pose"]) + (0 if o.get("exact") else self.np_random.uniform(-0.05, 0.05, len(self.qadr)))
        self.data.qpos[self.qadr] = q0
        self.data.ctrl[:] = q0
        mujoco.mj_forward(self.model, self.data)
        self.segments = list(o.get("segments", []))           # [(command, seconds)], else random
        self.command, self.seg_left = [0.0, 0.0, 0.0], 0.0
        self.next_segment()
        self.last_action = np.zeros(len(self.qadr))
        self.pending = [self.last_action] * self.latency
        self.air = np.zeros(len(self.foot_geoms))
        self.steps, self.t, self.jump_peak, self.since_jump, self.jump_t = 0, 0.0, 0.0, 1e9, 0.0
        self.seg_peak, self.flew = 0.0, False
        self.jclock = 1e9                                     # seconds since the last jump command started
        return self.observe(noise=self.randomize), {}

    def next_segment(self):
        if self.segments:
            self.command, self.seg_left = self.segments.pop(0)
        elif self.command[2]:                                 # after a jump: stand and land
            self.command, self.seg_left = [0.0, 0.0, 0.0], self.task.get("land_s", 1.5)
        else:
            self.command, self.seg_left = self.sample_segment()
        self.command = list(map(float, self.command))

    def step(self, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        self.pending.append(action)
        applied = self.pending.pop(0)
        self.data.ctrl[:] = O.action_to_target(self.policy, applied, None)
        mujoco.mj_step(self.model, self.data, self.substeps)
        prev, self.last_action = self.last_action, action
        self.steps += 1
        self.t += self.dt
        cmd = np.array(self.command)
        self.jclock = (0.0 if cmd[2] > 0.5 and self.jump_t == 0 else self.jclock) + self.dt   # js/app.js does the same
        obs = self.observe(noise=self.randomize)
        r, w = self.raw, self.w
        v, wv, g, h = r["base_lin_vel"], r["base_ang_vel"], r["gravity"], float(r["base_height"][0])
        h0, jump = self.policy["stand_height"], cmd[2] > 0.5
        touch = self.foot_contacts()
        first = touch & (self.air > 0)
        moving = abs(cmd[0]) > 0.05 or abs(cmd[1]) > 0.05
        self.jump_t = self.jump_t + self.dt if jump else 0.0       # time into the jump command
        self.since_jump = 0.0 if jump else self.since_jump + self.dt
        windup = jump and self.jump_t < 0.4 and self.crouch_pose.any() and not len(self.jump_ref)
        airborne_ok = jump or self.since_jump < 0.6           # still flying or landing: no stand penalties yet
        rew = {
            "track": np.exp(-(v[0] - cmd[0]) ** 2 / 0.25),      # wide enough that standing still is not the best bet
            "turn": np.exp(-(wv[2] - cmd[1]) ** 2 / 0.25),
            "alive": 1.0,
            "upright": -(g[0] ** 2 + g[1] ** 2),
            "height": 0.0 if jump else -min(h - 0.95 * h0, 0.0) ** 2,
            "lateral": -v[1] ** 2 - 0.05 * (wv[0] ** 2 + wv[1] ** 2),
            "vertical": 0.0 if airborne_ok else -v[2] ** 2,
            "air_time": float(np.sum((self.air - 0.25) * first)) if moving else 0.0 if airborne_ok else -float(np.sum(~touch)) * 0.5,
            "action_rate": -np.sum((action - prev) ** 2),
            "joint_vel": -np.sum(r["joint_vel"] ** 2),
            # a jump: wind up into the crouch pose first (if the task gives one), then go up
            "crouch": float(np.exp(-2 * np.linalg.norm(r["joint_pos"] - np.asarray(self.policy["default_pose"]) - self.crouch_pose))) if windup else 0.0,
            "jump": (np.clip(h - h0, 0, 0.3) / 0.3 + 0.3 * max(v[2], 0.0)) if jump and not windup else 0.0,
            "flight": float(not touch.any() and h > h0) if jump and not windup else 0.0,   # both feet off the ground, body up
            # stepping hint from the clock: while moving, the left foot swings when sin > 0.2, the right when sin < -0.2
            "gait": float(np.mean(np.where(self.swing() != touch, 1.0, -0.3))) if moving else 0.0,
            "ref_pose": self.ref_pose_reward(r["joint_pos"]) if moving else 0.0,
            "jump_ref": self.jump_ref_reward(r["joint_pos"]) if len(self.jump_ref) else 0.0,
        }
        if airborne_ok:
            self.jump_peak = max(self.jump_peak, h - h0)
            self.seg_peak = max(self.seg_peak, h - h0)
            self.flew |= bool(not touch.any() and h > h0 and not windup)
        landed = 0.0
        land_s = self.task.get("land_s", 1.5)
        if self.since_jump >= land_s and self.since_jump - self.dt < land_s:   # land_s after a jump command, still standing
            # the jump is only worth it if it lands: a bonus for the height reached, a penalty for not leaving the ground
            landed = self.w["landed"] * (min(self.seg_peak, 0.15) / 0.15 if self.flew else -0.5)
            self.seg_peak, self.flew = 0.0, False
        self.air = np.where(touch, 0.0, self.air + self.dt)
        reward = sum(w[k] * x for k, x in rew.items()) * self.dt * 10 + landed      # ~ +1 per good step
        fell = h < 0.55 * h0 or g[2] > -0.6 or not np.isfinite(self.data.qpos).all()
        self.seg_left -= self.dt
        if self.seg_left <= 0:
            self.next_segment()
        xy = self.data.qpos[:2]
        info = {"fell": bool(fell), "x": float(xy[0]), "y": float(xy[1]), "height": h, "vx": float(v[0]),
                "command": cmd.tolist(), "jump_peak": self.jump_peak}
        return obs, float(reward) - (self.w["fall"] if fell else 0.0), bool(fell), self.steps >= self.max_steps, info


def evaluate(env: LocoEnv, act, episodes: int = 10, seed: int = 1000) -> dict:
    """Fixed command script per episode: stand 1 s, walk 0.5 m/s 4 s, turn 2 s, jump, stand. act(obs) -> action."""
    js = env.task.get("jump_s", 0.6)
    script = [([0, 0, 0], 1.0), ([0.5, 0, 0], 4.0), ([0.3, 0.5, 0], 2.0), ([0, 0, 0], 1.0), ([0, 0, 1], js), ([0, 0, 0], 2.0)]
    if env.policy["commands"]["velocity"]["forward"][1] <= 0:          # a jump-only policy: three jumps
        script = [([0, 0, 0], 1.0)] + [([0, 0, 1], js), ([0, 0, 0], 2.0)] * 3
    falls, err, dist, peaks = 0, [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep, options={"segments": list(script), "exact": True})
        done = False
        while not done and env.steps < sum(s for _, s in script) * env.task["control_hz"]:
            obs, _, term, trunc, info = env.step(act(obs))
            done = term or trunc
            if not info["command"][2] and info["command"][0] > 0:
                err.append(abs(info["vx"] - info["command"][0]))
        falls += int(info["fell"])
        dist.append(info["x"])
        peaks.append(info["jump_peak"])
    return {"episodes": episodes, "fall_rate": falls / episodes, "forward_speed_error": float(np.mean(err)) if err else None,
            "distance_m": float(np.mean(dist)), "jump_height_m": float(np.mean(peaks))}
