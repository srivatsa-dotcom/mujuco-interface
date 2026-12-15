"""mjpipe eval: run the exported policy.onnx (what gets deployed) in MuJoCo, write eval.json."""
from __future__ import annotations

import json
import os

import numpy as np
import onnxruntime as ort

from .env import MjEnv
from .task import load_task


def evaluate(run: str, episodes: int = 50, randomize: bool = False, seed: int = 1000) -> dict:
    task = load_task(os.path.join(run, "task.yaml"))
    if task.get("task") == "locomotion":
        from .loco import LocoEnv, evaluate as loco_eval
        sess = ort.InferenceSession(os.path.join(run, "policy.onnx"), providers=["CPUExecutionProvider"])
        r = loco_eval(LocoEnv(task, randomize=randomize, seed=seed), lambda o: sess.run(None, {"obs": o[None]})[0][0],
                      min(episodes, 10), seed)
        r["randomized"] = randomize
        with open(os.path.join(run, "eval.json"), "w") as f:
            json.dump(r, f, indent=1)
        return r
    env = MjEnv(task, randomize=randomize, seed=seed)
    with open(os.path.join(run, "policy.json")) as f:
        contract = json.load(f)
    if contract["joints"] != env.policy["joints"] or contract["urdf_sha256"] != env.policy["urdf_sha256"]:
        raise RuntimeError("policy.json does not match this robot")
    sess = ort.InferenceSession(os.path.join(run, "policy.onnx"), providers=["CPUExecutionProvider"])
    final, success, reach_t, rate, limit_hits = [], [], [], [], 0
    lim = np.asarray(contract["joint_limits"])
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        prev, t_hit = np.zeros(env.action_space.shape), None
        done = False
        while not done:
            a = sess.run(None, {"obs": obs[None]})[0][0]
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            rate.append(float(np.abs(np.clip(a, -1, 1) - prev).mean()))
            prev = np.clip(a, -1, 1)
            if info["success"] and t_hit is None:
                t_hit = env.steps / task["control_hz"]
            q, _ = env.joint_state()
            limit_hits += int(np.any((q < lim[:, 0] + 1e-3) | (q > lim[:, 1] - 1e-3)))
        final.append(info["distance"])
        success.append(info["success"])
        if t_hit is not None:
            reach_t.append(t_hit)
    r = {"episodes": episodes, "randomized": randomize,
         "success_rate": float(np.mean(success)),
         "final_distance_m": {"mean": float(np.mean(final)), "p95": float(np.percentile(final, 95))},
         "time_to_reach_s": float(np.mean(reach_t)) if reach_t else None,
         "mean_action_change": float(np.mean(rate)), "joint_limit_steps": limit_hits}
    with open(os.path.join(run, "eval.json"), "w") as f:
        json.dump(r, f, indent=1)
    return r
