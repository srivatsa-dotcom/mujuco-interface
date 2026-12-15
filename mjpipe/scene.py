"""Robot (URDF) -> MuJoCo scene for training: the Python twin of js/robot.js prepareUrdf + buildScene(pd).

tests/test_scene.py checks that this and the website build the same model.
"""
from __future__ import annotations

import os
import re
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

COMPILER = dict(discardvisual="false", fusestatic="false", balanceinertia="true",
                boundmass="0.001", boundinertia="0.000001", strippath="false")
FLOOR = ('<light name="sun" type="directional" pos="0 0 5" dir="-0.3 0.2 -1" diffuse="0.8 0.8 0.8"/>'
         '<geom name="floor" type="plane" size="0 0 0.05" rgba="0.08 0.13 0.26 1"/>')


def find_file(ref: str, paths: list[str]) -> str | None:
    """The file a URDF mesh path points to: the longest matching path ending (as js findFile)."""
    parts = [p for p in re.sub(r"^[a-z]+://", "", ref, flags=re.I).replace("\\", "/").split("/") if p]
    for k in range(len(parts), 0, -1):
        suf = "/" + "/".join(parts[-k:]).lower()
        for p in paths:
            if ("/" + p.replace("\\", "/").lower()).endswith(suf):
                return p
    return None


def prepare_urdf(urdf_path: str) -> str:
    """URDF text with mesh paths made absolute and MuJoCo's compiler settings added (as js prepareUrdf)."""
    root = ET.parse(urdf_path).getroot()
    if root.tag != "robot":
        raise ValueError(f"{urdf_path} is not a URDF (root <{root.tag}>)")
    base = os.path.dirname(os.path.abspath(urdf_path))
    search = os.path.dirname(base)                     # the package folder usually sits one level up
    files = [os.path.relpath(os.path.join(d, f), search) for d, _, fs in os.walk(search) for f in fs]
    for m in root.iter("mesh"):
        found = find_file(m.get("filename", ""), files)
        if not found:
            raise FileNotFoundError(f"mesh {m.get('filename')} not found next to {urdf_path}")
        m.set("filename", os.path.join(search, found))
    mj = root.find("mujoco")
    if mj is None:
        mj = ET.Element("mujoco")
        root.insert(0, mj)
    comp = mj.find("compiler")
    if comp is None:
        comp = ET.SubElement(mj, "compiler")
    comp.attrib.update(COMPILER)
    return ET.tostring(root, encoding="unicode")


def robot_mjcf(urdf_path: str) -> tuple[str, float]:
    """MuJoCo's own conversion of the URDF to MJCF, and the lift that puts the robot on the floor."""
    m = mujoco.MjModel.from_xml_string(prepare_urdf(urdf_path))
    with tempfile.TemporaryDirectory() as d:
        mujoco.mj_saveLastXML(os.path.join(d, "robot.xml"), m)
        xml = open(os.path.join(d, "robot.xml")).read()
    return xml, 0.002 - lowest_point(m)


def lowest_point(m: mujoco.MjModel) -> float:
    """Lowest point of the collision shapes in the starting pose (as js lowestPoint)."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    col = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    use = col if col.any() else np.ones(m.ngeom, bool)
    low = np.inf
    for g in np.flatnonzero(use):
        a, x = m.geom_aabb[g], d.geom_xmat[g, 6:9]
        low = min(low, d.geom_xpos[g, 2] + x @ a[:3] - np.abs(x) @ a[3:])
    return float(low) if np.isfinite(low) else 0.0


def exclude_through_empty_links(root, bodies) -> None:
    """MuJoCo skips parent-child contacts only. URDFs often split a 2-axis joint with a link that has no collision shape
    (shin -> ankle_link -> foot): there the shin would collide with its own foot, so skip body-grandparent contacts too
    (as js buildScene)."""
    collides = lambda b: any(g.get("contype") != "0" or g.get("conaffinity") != "0" for g in b.findall("geom"))
    pairs = []
    def walk(b, parent, grand):
        if grand is not None and not collides(parent):
            pairs.append((grand.get("name"), b.get("name")))
        for c in b.findall("body"):
            walk(c, b, parent)
    for b in bodies:
        walk(b, None, None)
    pairs = [p for p in pairs if all(p)]
    if pairs:
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        for g, b in pairs:
            ET.SubElement(contact, "exclude", body1=g, body2=b)


def build_scene(robot_xml: str, pd: dict[str, tuple[float, float]], fixed: bool = True, lift: float = 0.0) -> str:
    """Robot MJCF + floor + PD position actuators with exactly these gains, no gravity compensation
    (as js buildScene with world 'empty' and pd)."""
    root = ET.fromstring(robot_xml)
    wb = root.find("worldbody")
    bodies = wb.findall("body")
    for b in bodies:
        p = [float(v) for v in b.get("pos", "0 0 0").split()]
        b.set("pos", f"{p[0]} {p[1]} {p[2] + lift}")
        if not fixed:
            b.insert(0, ET.Element("freejoint"))
    for e in ET.fromstring(f"<w>{FLOOR}</w>"):
        wb.append(e)
    exclude_through_empty_links(root, bodies)
    opt = root.find("option")
    if opt is None:
        opt = ET.Element("option")
        root.insert(list(root).index(wb), opt)
    opt.set("integrator", "implicitfast")
    act = ET.Element("actuator")
    for b in bodies:
        for j in b.iter("joint"):
            name, typ = j.get("name"), j.get("type", "hinge")
            if not name or typ not in ("hinge", "slide") or name not in pd:
                continue
            a = ET.SubElement(act, "position", kp=str(pd[name][0]), kv=str(pd[name][1]))
            if j.get("range"):
                a.set("ctrlrange", j.get("range"))
            a.set("name", name)
            a.set("joint", name)
    old = root.find("actuator")
    if old is not None:
        root.remove(old)
    root.append(act)
    return ET.tostring(root, encoding="unicode")


def pd_gains(joints: list[str], spec: dict) -> dict[str, tuple[float, float]]:
    """task.yaml pd section -> {joint: (kp, kd)}. Keys are regular expressions; the first full match wins, '*' is the default."""
    out = {}
    for j in joints:
        for pat, g in spec.items():
            if pat != "*" and re.fullmatch(pat, j):
                out[j] = tuple(map(float, g))
                break
        else:
            if "*" not in spec:
                raise ValueError(f"no PD gains for joint {j}")
            out[j] = tuple(map(float, spec["*"]))
    return out


def load_model(urdf_path: str, pd_spec: dict, fixed: bool = True) -> tuple[mujoco.MjModel, str, float]:
    """Compile the training scene. Returns the model, its MJCF (with absolute mesh paths) and the lift used."""
    robot_xml, lift = robot_mjcf(urdf_path)
    m0 = mujoco.MjModel.from_xml_string(robot_xml)
    joints = [m0.joint(i).name for i in range(m0.njnt) if int(m0.jnt_type[i]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))]
    xml = build_scene(robot_xml, pd_gains(joints, pd_spec), fixed, lift)
    return mujoco.MjModel.from_xml_string(xml), xml, lift
