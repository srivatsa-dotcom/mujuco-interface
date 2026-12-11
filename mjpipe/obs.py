"""The one observation builder. Training (env.py), the ROS 2 node and the tests all call build();
js/policy.js is its port for the browser. Inputs are raw SI values; policy.json says how they are scaled."""
from __future__ import annotations

import numpy as np

from .kinematics import fk


def raw_terms(policy: dict, q, qd, target, last_action, joint_target) -> dict:
    """Raw (unscaled) values of every observation term from the robot state in policy joint order."""
    q, qd = np.asarray(q, float), np.asarray(qd, float)
    ee = fk(policy["kinematics"], dict(zip(policy["joints"], q)))
    target = np.asarray(target, float)
    return {"joint_pos": q, "joint_vel": qd, "ee_pos": ee, "target": target,
            "ee_to_target": target - ee, "last_action": np.asarray(last_action, float),
            "joint_target": np.asarray(joint_target, float)}


def build(policy: dict, raw: dict) -> np.ndarray:
    parts = []
    for t in policy["observation"]:
        v = (np.asarray(raw[t["name"]], float) - np.asarray(t["offset"], float)) * t["scale"]
        if v.shape != (t["size"],):
            raise ValueError(f"observation {t['name']} has shape {v.shape}, policy.json says {t['size']}")
        parts.append(v)
    return np.concatenate(parts).astype(np.float32)


def from_joint_state(policy: dict, names, position, velocity):
    """sensor_msgs/JointState fields -> q, qd in policy joint order. Missing joints raise."""
    idx = {n: i for i, n in enumerate(names)}
    missing = [j for j in policy["joints"] if j not in idx]
    if missing:
        raise KeyError(f"joint_states lacks {missing}")
    q = np.array([position[idx[j]] for j in policy["joints"]], float)
    qd = np.array([velocity[idx[j]] if len(velocity) else 0.0 for j in policy["joints"]], float)
    return q, qd


def action_to_target(policy: dict, action, prev_target) -> np.ndarray:
    """Policy output -> joint position targets. mode integrate: previous target + a * scale (zero action holds
    the pose); mode absolute: default pose + a * scale. Clipped to action clip and joint limits."""
    a = policy["action"]
    act = np.clip(np.asarray(action, float), -a["clip"], a["clip"])
    base = np.asarray(prev_target if a["mode"] == "integrate" else policy["default_pose"], float)
    lim = np.asarray(policy["joint_limits"], float)
    return np.clip(base + act * a["scale"], lim[:, 0], lim[:, 1])
