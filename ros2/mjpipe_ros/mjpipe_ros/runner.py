"""The policy loop without ROS: joint states in, joint position targets out, with the safety rules.
policy_node.py wraps it; tests/test_runner.py checks it against the training env."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import onnxruntime as ort

from mjpipe import obs as O


class PolicyRunner:
    def __init__(self, policy_json: str, onnx: str | None = None, state_timeout: float = 0.1):
        with open(policy_json) as f:
            self.policy = json.load(f)
        if self.policy.get("format") != 1:
            raise ValueError(f"{policy_json} is not an mjpipe policy.json (format 1)")
        onnx = onnx or os.path.join(os.path.dirname(os.path.abspath(policy_json)), "policy.onnx")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(onnx, opts, providers=["CPUExecutionProvider"])
        self.n_obs = sum(t["size"] for t in self.policy["observation"])
        got = self.session.get_inputs()[0].shape[-1]
        if got != self.n_obs:
            raise ValueError(f"policy.onnx takes {got} inputs, policy.json describes {self.n_obs}")
        self.period = 1.0 / self.policy["control_hz"]
        self.state_timeout = state_timeout
        cmd = self.policy.get("commands", {}).get("target", {})
        self.target = np.asarray(cmd.get("default", [0.0, 0.0, 0.0]), float)
        self.enabled = False
        self.q = self.qd = self.joint_target = None
        self.state_time = -np.inf
        self.last_action = np.zeros(len(self.policy["joints"]))

    def set_state(self, names, position, velocity, now: float):
        self.q, self.qd = O.from_joint_state(self.policy, names, position, velocity)
        self.state_time = now

    def set_enabled(self, on: bool):
        if on and not self.enabled:
            self.joint_target = None          # restart from where the robot is, with no action history
            self.last_action[:] = 0
        self.enabled = on

    def step(self, now: float):
        """Joint position targets to send now (None until a joint state arrived), and why it holds, if it does."""
        if self.q is None:
            return None, "waiting for joint_states"
        if self.joint_target is None:
            self.joint_target = self.q.copy()
        if not self.enabled:
            return self.joint_target, "disabled: holding pose"
        if now - self.state_time > self.state_timeout:
            return self.joint_target, "joint_states timed out: holding pose"
        obs = O.build(self.policy, O.raw_terms(self.policy, self.q, self.qd, self.target, self.last_action, self.joint_target))
        a = self.session.run(None, {self.session.get_inputs()[0].name: obs[None]})[0][0].astype(float)
        if not np.all(np.isfinite(a)):
            self.enabled = False
            return self.joint_target, "policy output is not finite: disabled, holding pose"
        a = np.clip(a, -self.policy["action"]["clip"], self.policy["action"]["clip"])
        self.joint_target = O.action_to_target(self.policy, a, self.joint_target)
        self.last_action = a
        return self.joint_target, None


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t
