"""task.yaml -> task dict, and the policy.json contract built from it."""
from __future__ import annotations

import hashlib
import os

import numpy as np
import yaml

from .kinematics import chain_from_urdf
from .scene import load_model, pd_gains

CLASSES = ("arm", "semi_humanoid", "humanoid")


def load_task(path: str) -> dict:
    with open(path) as f:
        t = yaml.safe_load(f)
    t["robot"] = os.path.join(os.path.dirname(os.path.abspath(path)), t["robot"])
    if t.get("class") not in CLASSES:
        raise ValueError(f"class must be one of {CLASSES}, got {t.get('class')!r}")
    if t.get("task") == "locomotion":
        if not t.get("feet") or "commands" not in t:
            raise ValueError("a locomotion task needs feet and commands")
    elif len(t.get("ee_links", [])) != len(t.get("targets", [])) or not t.get("ee_links"):
        raise ValueError("ee_links and targets must be lists of the same, non-zero length")
    if t.get("action", {}).get("type") != "position":
        raise ValueError("only position actions are implemented so far")
    return t


def make_env(task: dict, randomize: bool = True, seed: int | None = None):
    """The training env for this task: reach (env.MjEnv) or locomotion (loco.LocoEnv)."""
    if task.get("task") == "locomotion":
        from .loco import LocoEnv
        return LocoEnv(task, randomize, seed)
    from .env import MjEnv
    return MjEnv(task, randomize, seed)


def build(task: dict):
    """Compile the training model and write the contract for it. Returns (model, scene_xml, policy dict)."""
    model, xml, lift = load_model(task["robot"], task["pd"], task.get("fixed_base", True))
    joints = [model.actuator(i).name for i in range(model.nu)]
    jid = [model.joint(j).id for j in joints]
    limits = [model.jnt_range[i].tolist() if model.jnt_limited[i] else [-1e9, 1e9] for i in jid]
    dp = task.get("default_pose", {})
    unknown = set(dp) - set(joints)
    if unknown:
        raise ValueError(f"default_pose names unknown joints {sorted(unknown)}")
    default = [float(dp.get(j, 0.0)) for j in joints]
    gains = pd_gains(joints, task["pd"])
    with open(task["robot"], "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    n, k = len(joints), len(task["ee_links"])
    center = [v for t in task["targets"] for v in t["center"]]
    half = [v for t in task["targets"] for v in t["half_extent"]]
    policy = {
        "format": 1,
        "robot_class": task["class"], "task": task["task"], "urdf_sha256": sha,
        "joints": joints,
        "control_hz": task["control_hz"],
        "action": {"type": "position", "mode": task["action"].get("mode", "integrate"),
                   "scale": task["action"]["scale"], "clip": 1.0, "size": n},
        "pd": {"kp": [gains[j][0] for j in joints], "kd": [gains[j][1] for j in joints]},
        "default_pose": default,
        "joint_limits": limits,
        "effort_limits": [model.jnt_actfrcrange[i].tolist() for i in jid],
        "kinematics": chain_from_urdf(task["robot"], task["ee_links"]),
        # one xyz per end effector, in kinematics.ees order
        "commands": {"target": {"frame": "base", "unit": "m", "size": 3 * k, "default": center, "center": center, "half_extent": half}},
        # obs = concat((raw[name] - offset) * scale); units are those of raw: rad, rad/s, m
        "observation": [
            {"name": "joint_pos", "size": n, "unit": "rad", "offset": default, "scale": 1.0},
            {"name": "joint_vel", "size": n, "unit": "rad/s", "offset": 0.0, "scale": 0.1},
            {"name": "ee_pos", "size": 3 * k, "unit": "m", "offset": 0.0, "scale": 1.0},
            {"name": "target", "size": 3 * k, "unit": "m", "offset": 0.0, "scale": 1.0},
            {"name": "ee_to_target", "size": 3 * k, "unit": "m", "offset": 0.0, "scale": 1.0},
            {"name": "joint_target", "size": n, "unit": "rad", "offset": default, "scale": 1.0},
            {"name": "last_action", "size": n, "unit": "1", "offset": 0.0, "scale": 1.0},
        ],
    }
    return model, xml, policy, lift
