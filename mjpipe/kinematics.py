"""Forward kinematics from a URDF chain stored in policy.json, so the ROS node needs no MuJoCo. numpy only."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np


def _vec(s, n=3):
    return [float(v) for v in (s or " ".join(["0"] * n)).split()]


def chain_from_urdf(urdf_path: str, ee_links: list[str]) -> dict:
    """For each end effector, the joints from the root link down to it: [{joint, type, xyz, rpy, axis}], root first."""
    root = ET.parse(urdf_path).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    links = {l.get("name") for l in root.findall("link")}
    ees, bases = [], set()
    for ee in ee_links:
        if ee not in links:
            raise ValueError(f"end effector {ee} is not a link of {urdf_path}")
        base, chain = _chain(by_child, ee)
        bases.add(base)
        ees.append({"name": ee, "chain": chain})
    if len(bases) != 1:
        raise ValueError(f"end effectors hang from different roots: {sorted(bases)}")
    return {"base": bases.pop(), "ees": ees}


def _chain(by_child, link):
    chain = []
    while link in by_child:
        j = by_child[link]
        o = j.find("origin")
        a = j.find("axis")
        chain.append({"joint": j.get("name"), "type": j.get("type"),
                      "xyz": _vec(o.get("xyz") if o is not None else None),
                      "rpy": _vec(o.get("rpy") if o is not None else None),
                      "axis": _vec(a.get("xyz") if a is not None else "1 0 0")})
        link = j.find("parent").get("link")
    return link, chain[::-1]


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, q):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def fk(kin: dict, q_by_name: dict) -> np.ndarray:
    """End-effector positions in the base link frame, concatenated: [x1 y1 z1 x2 y2 z2 ...]."""
    return np.concatenate([_fk(e["chain"], q_by_name) for e in kin["ees"]])


def _fk(chain, q_by_name):
    R, p = np.eye(3), np.zeros(3)
    for j in chain:
        p = p + R @ np.asarray(j["xyz"])
        R = R @ _rpy(*j["rpy"])
        q = q_by_name.get(j["joint"], 0.0)
        if j["type"] in ("revolute", "continuous"):
            R = R @ _axis_angle(j["axis"], q)
        elif j["type"] == "prismatic":
            p = p + R @ (np.asarray(j["axis"]) * q)
    return p
