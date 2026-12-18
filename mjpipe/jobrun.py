"""One training job from the website, run by .github/workflows/train.yml.

The site pushes a branch train/<id> holding job.json and robot/ (the URDF and its meshes). Each workflow run
trains for at most --minutes, then writes run/ (policy.onnx, policy.json, train_log.json, eval.json, status.json)
back to the branch; train.yml starts another run while status.json says done: false.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil

import mujoco
import numpy as np
import yaml

from .scene import load_model

KEEP = ("model.zip", "policy.json", "policy.onnx", "train_log.json", "eval.json", "task.yaml")
BASE = {"class": "humanoid", "task": "locomotion", "control_hz": 50, "physics_dt": 0.005, "gait_period": 0.8,
        "action": {"type": "position", "mode": "absolute", "scale": 0.25},
        "commands": {"forward": [0.0, 0.8], "turn": [-0.8, 0.8]}, "jump_s": 0.6, "episode_s": 10,
        "randomize": {"friction": [0.7, 1.3], "mass": [0.9, 1.1], "motor": [0.9, 1.1], "latency_steps": [0, 1],
                      "obs_noise": {"joint_pos": 0.01, "joint_vel": 0.2}},
        "train": {"algo": "PPO", "steps": 30_000_000, "envs": 64, "n_steps": 128, "torch_threads": 1, "batch_size": 4096, "epochs": 5,
                  "gamma": 0.99, "net": [256, 128], "log_std_init": -0.5}}


def auto_task(urdf: str) -> dict:
    """Guess feet and PD gains for a humanoid URDF: the lowest body on each side is a foot, joints between the
    base and a foot are legs (the last two of each leg are ankles), everything else gets softer gains."""
    m, _, _ = load_model(urdf, {"*": [1, 0]}, fixed=False)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    low = {}
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b == 0 or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        a, x = m.geom_aabb[g], d.geom_xmat[g, 6:9]
        low[b] = min(low.get(b, np.inf), d.geom_xpos[g, 2] + x @ a[:3] - np.abs(x) @ a[3:])
    root = int(m.jnt_bodyid[0])
    y = lambda b: (d.xmat[root].reshape(3, 3).T @ (d.xpos[b] - d.xpos[root]))[1]
    sides = [[b for b in low if y(b) > 0.01], [b for b in low if y(b) < -0.01]]
    if not all(sides):
        raise ValueError("could not find a left and a right foot (lowest bodies on each side)")
    feet = [min(s, key=low.get) for s in sides]
    mass = float(m.body_subtreemass[root])
    kp = float(np.clip(3.0 * mass, 20, 300))
    pd, legs, swing, default, crouch, slow = {}, set(), [], {}, {}, {}
    for f in feet:
        chain, b = [], f
        while b != root:
            chain += [m.joint(j).name for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])][::-1]
            b = int(m.body_parentid[b])
        for i, j in enumerate(chain):          # chain runs foot -> hip
            pd[re.escape(j)] = [kp / 2, kp / 64] if i < 2 else [kp, kp / 32]
            legs.add(j)
        # reference step: bend the knee in its bending direction (the larger side of its range)
        knee = [j for j in chain if "knee" in j.lower()]
        lo, hi = m.jnt_range[m.joint(knee[0]).id] if knee else (0, 0)
        sign = 1.0 if hi > -lo else -1.0
        swing.append({knee[0]: 0.34 * sign} if knee else {})
        if knee:   # a slight crouch: knee bent, hip and ankle (axes parallel to the knee's) take half each the other way
            k = chain.index(knee[0])
            ax = lambda j: d.xaxis[m.joint(j).id]
            par = lambda j: float(ax(j) @ ax(knee[0]))
            ankle = next((j for j in chain[:k][::-1] if abs(par(j)) > 0.99), None)
            hip = next((j for j in chain[k + 1:] if abs(par(j)) > 0.99), None)
            if ankle and hip:
                default[knee[0]] = 0.5 * sign
                default[ankle] = float(-0.25 * sign * np.sign(par(ankle)))
                default[hip] = float(-0.25 * sign * np.sign(par(hip)))
                crouch.update({knee[0]: 0.7 * sign, ankle: float(-0.35 * sign * np.sign(par(ankle))),
                               hip: float(-0.35 * sign * np.sign(par(hip)))})          # deeper, feet still flat
        for j in chain:                                  # joint damping caps speed at effort / damping
            jid = m.joint(j).id
            top = m.jnt_actfrcrange[jid][1] / m.dof_damping[m.jnt_dofadr[jid]] if m.dof_damping[m.jnt_dofadr[jid]] > 0 and m.jnt_actfrclimited[jid] else np.inf
            if top < 4:
                slow[j] = round(float(top), 2)
    pd["*"] = [kp / 4, kp / 128]
    return {"feet": [m.body(f).name for f in feet], "pd": pd, "default_pose": default, "swing_pose": swing, "crouch_pose": crouch,
            "warnings": [f"{j}: damping lets it turn at most {v} rad/s at full effort; running and jumping need about 5 or more. "
                         "Lower <dynamics damping> in the URDF." for j, v in slow.items()]}


def prepare(job_dir: str, run_dir: str) -> str:
    """job.json (+ robot/) -> run_dir/task.yaml. job.json: {"robot": "robot/x.urdf", "task": {...overrides}}."""
    job = json.load(open(os.path.join(job_dir, "job.json")))
    urdf = os.path.abspath(os.path.join(job_dir, job["robot"]))
    if not urdf.startswith(os.path.abspath(job_dir) + os.sep):
        raise ValueError("robot must be inside the job folder")
    task = {**BASE, **auto_task(urdf), **job.get("task", {}), "robot": urdf}
    task["train"] = {**BASE["train"], **job.get("task", {}).get("train", {})}
    k = float(task.pop("pd_scale", 1.0))            # stiffer servos, e.g. for jumping
    task["pd"] = {j: [g[0] * k, g[1] * k] for j, g in task["pd"].items()}
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "job_task.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(task, f, sort_keys=False)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", help="checkout of the train/<id> branch")
    ap.add_argument("--work", default="work", help="scratch run folder (checkpoints stay here)")
    ap.add_argument("--minutes", type=float, default=330)
    a = ap.parse_args(argv)
    from .train import train
    from .export import export
    from .evaluate import evaluate
    out = os.path.join(a.job, "run")
    os.makedirs(a.work, exist_ok=True)
    if os.path.exists(os.path.join(out, "model.zip")):          # a previous job's state
        for k in KEEP:
            if os.path.exists(os.path.join(out, k)):
                shutil.copy(os.path.join(out, k), a.work)
    status = {"state": "training"}
    try:
        task = prepare(a.job, a.work)
        log = train(task, a.work, resume=os.path.exists(os.path.join(a.work, "model.zip")), minutes=a.minutes)
        export(a.work)
        ev = evaluate(a.work, episodes=5)
        status = {"state": "done" if log["done"] else "training", "steps": log["steps"],
                  "warnings": yaml.safe_load(open(task)).get("warnings", []),
                  "target_steps": log["target_steps"], "minutes": log["minutes"], "eval": ev}
    except Exception as e:                                       # the site shows this to the user
        status = {"state": "failed", "error": f"{type(e).__name__}: {e}"[:2000]}
        raise
    finally:
        os.makedirs(out, exist_ok=True)
        for k in KEEP:
            if os.path.exists(os.path.join(a.work, k)):
                shutil.copy(os.path.join(a.work, k), out)
        with open(os.path.join(out, "status.json"), "w") as f:
            json.dump(status, f, indent=1)
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
