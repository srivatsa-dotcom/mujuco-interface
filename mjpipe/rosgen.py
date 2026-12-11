"""mjpipe gen-ros / gen-gazebo: ROS 2 Humble + Gazebo Harmonic files from a run folder, read from policy.json only
(plus the URDF it was trained on, checked by hash)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from .task import load_task


def _load(run: str):
    with open(os.path.join(run, "policy.json")) as f:
        policy = json.load(f)
    task = load_task(os.path.join(run, "task.yaml"))
    with open(task["robot"], "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != policy["urdf_sha256"]:
            raise ValueError(f"{task['robot']} is not the URDF this policy was trained on (hash differs)")
    return policy, task


def gen_ros(run: str, out: str) -> list[str]:
    """controllers.yaml (pid_controller with the trained PD gains, 1 kHz) and policy_node.yaml."""
    policy, _ = _load(run)
    os.makedirs(out, exist_ok=True)
    j = policy["joints"]
    ctrl = {
        "controller_manager": {"ros__parameters": {
            "update_rate": 1000,
            "joint_state_broadcaster": {"type": "joint_state_broadcaster/JointStateBroadcaster"},
            "pid_controller": {"type": "pid_controller/PidController"}}},
        "pid_controller": {"ros__parameters": {
            "dof_names": j, "command_interface": "effort",
            "reference_and_state_interfaces": ["position", "velocity"],   # D on joint velocity, as MuJoCo's kv
            "gains": {n: {"p": kp, "i": 0.0, "d": kd} for n, kp, kd in zip(j, policy["pd"]["kp"], policy["pd"]["kd"])}}},
    }
    node = {"policy_node": {"ros__parameters": {"output": "pid_controller", "state_timeout": 0.1, "start_enabled": True}}}
    files = {"controllers.yaml": ctrl, "policy_node.yaml": node}
    for name, d in files.items():
        with open(os.path.join(out, name), "w") as f:
            yaml.safe_dump(d, f, sort_keys=False)
    shutil.copy(os.path.join(run, "policy.json"), out)
    shutil.copy(os.path.join(run, "policy.onnx"), out)
    return [*files, "policy.json", "policy.onnx"]


WORLD = """<?xml version="1.0"?>
<sdf version="1.9">
  <world name="mjpipe">
    <physics name="1ms" type="dart"><max_step_size>0.001</max_step_size><real_time_factor>1</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <gravity>0 0 -9.81</gravity>
    <light type="directional" name="sun"><direction>-0.3 0.2 -1</direction><diffuse>0.8 0.8 0.8 1</diffuse></light>
    <model name="ground"><static>true</static><link name="link">
      <collision name="c"><geometry><plane><normal>0 0 1</normal><size>50 50</size></plane></geometry></collision>
      <visual name="v"><geometry><plane><normal>0 0 1</normal><size>50 50</size></plane></geometry>
        <material><diffuse>0.08 0.13 0.26 1</diffuse></material></visual>
    </link></model>
  </world>
</sdf>
"""


def gazebo_urdf(urdf_path: str, policy: dict, lift: float, fixed: bool) -> str:
    """The URDF plus <ros2_control> (effort commands, trained default pose as start) and the gz_ros2_control plugin."""
    root = ET.parse(urdf_path).getroot()
    for m in root.iter("mesh"):
        if not m.get("filename", "").startswith(("package://", "file://", "model://")):
            m.set("filename", "file://" + os.path.join(os.path.dirname(os.path.abspath(urdf_path)), m.get("filename")))
    # shortcut: package:// meshes need GZ_SIM_RESOURCE_PATH set to the package's parent folder, documented in the README
    base = policy["kinematics"]["base"]
    if fixed:
        ET.SubElement(root, "link", name="world")
        j = ET.SubElement(root, "joint", name="mjpipe_world_fixed", type="fixed")
        ET.SubElement(j, "parent", link="world")
        ET.SubElement(j, "child", link=base)
        ET.SubElement(j, "origin", xyz=f"0 0 {lift}", rpy="0 0 0")
    rc = ET.SubElement(root, "ros2_control", name="GazeboSimSystem", type="system")
    ET.SubElement(ET.SubElement(rc, "hardware"), "plugin").text = "gz_ros2_control/GazeboSimSystem"
    for name, q0, (lo, hi) in zip(policy["joints"], policy["default_pose"], policy["effort_limits"]):
        j = ET.SubElement(rc, "joint", name=name)
        c = ET.SubElement(j, "command_interface", name="effort")
        ET.SubElement(c, "param", name="min").text = str(lo)
        ET.SubElement(c, "param", name="max").text = str(hi)
        ET.SubElement(ET.SubElement(j, "state_interface", name="position"), "param", name="initial_value").text = str(q0)
        ET.SubElement(j, "state_interface", name="velocity")
    p = ET.SubElement(ET.SubElement(root, "gazebo"), "plugin", filename="gz_ros2_control-system",
                      name="gz_ros2_control::GazeboSimROS2ControlPlugin")
    ET.SubElement(p, "parameters").text = "__CONTROLLERS__"     # the launch file puts the absolute path here
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def schedule(policy: dict, n: int = 8, segment_s: float = 3.0, seed: int = 7) -> dict:
    """The fixed target sequence validation plays in MuJoCo and in Gazebo."""
    c = policy["commands"]["target"]
    rng = np.random.default_rng(seed)
    targets = [(np.asarray(c["center"]) + rng.uniform(-1, 1, c["size"]) * np.asarray(c["half_extent"])).tolist() for _ in range(n)]
    return {"joints": policy["joints"], "rate_hz": policy["control_hz"], "segment_s": segment_s,
            "settle_target": c["default"], "targets": targets}


def gen_gazebo(run: str, out: str) -> list[str]:
    """gen_ros files + robot_gz.urdf, world.sdf, bridge.yaml and schedule.json, for gazebo.launch.py bundle:=out."""
    from .scene import robot_mjcf
    files = gen_ros(run, out)
    policy, task = _load(run)
    _, lift = robot_mjcf(task["robot"])
    fixed = task.get("fixed_base", True)
    with open(os.path.join(out, "robot_gz.urdf"), "w") as f:
        f.write(gazebo_urdf(task["robot"], policy, lift, fixed))
    with open(os.path.join(out, "world.sdf"), "w") as f:
        f.write(WORLD)
    with open(os.path.join(out, "bridge.yaml"), "w") as f:
        yaml.safe_dump([{"ros_topic_name": "/clock", "gz_topic_name": "/clock", "ros_type_name": "rosgraph_msgs/msg/Clock",
                         "gz_type_name": "gz.msgs.Clock", "direction": "GZ_TO_ROS"}], f, sort_keys=False)
    with open(os.path.join(out, "schedule.json"), "w") as f:
        json.dump(schedule(policy), f, indent=1)
    return files + ["robot_gz.urdf", "world.sdf", "bridge.yaml", "schedule.json"]
