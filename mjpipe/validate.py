"""mjpipe validate: the same policy and target schedule in MuJoCo and in Gazebo; metrics and pass/fail as JSON + Markdown."""
from __future__ import annotations

import json
import os

import numpy as np
import onnxruntime as ort

from .env import MjEnv
from .kinematics import fk
from .task import load_task

# Pass when Gazebo reaches about as well as MuJoCo and follows the same path.
THRESHOLDS = {"gazebo_success_rate_min": 0.75, "success_rate_drop_max": 0.125,
              "gazebo_final_distance_mean_max_m": 0.05, "ee_path_rms_diff_max_m": 0.05}


def run_mujoco(run: str, sched: dict, q0, qd0=None) -> dict:
    task = load_task(os.path.join(run, "task.yaml"))
    env = MjEnv(task, randomize=False)
    sess = ort.InferenceSession(os.path.join(run, "policy.onnx"), providers=["CPUExecutionProvider"])
    obs, _ = env.reset(options={"q": q0, "qd": qd0 if qd0 is not None else np.zeros(len(q0)), "target": sched["targets"][0]})
    per = round(sched["segment_s"] * sched["rate_hz"])
    t, q, qd = [], [], []
    for k in range(per * len(sched["targets"])):
        env.target = np.asarray(sched["targets"][k // per])
        obs = env.observe()
        a = sess.run(None, {"obs": obs[None]})[0][0]
        env.step(a)                            # episode length does not apply here: we drive the env directly
        qq, vv = env.joint_state()
        t.append((k + 1) / sched["rate_hz"]); q.append(qq.tolist()); qd.append(vv.tolist())
    return {"source": "mujoco", "q0": list(q0), "qd0": list(qd0) if qd0 is not None else None, "t": t, "q": q, "qd": qd}


def metrics(policy: dict, sched: dict, traj: dict, success_m: float) -> dict:
    t, q = np.asarray(traj["t"]), np.asarray(traj["q"])
    kin, names = policy["kinematics"], policy["joints"]
    ee = np.array([fk(kin, dict(zip(names, qq))) for qq in q])
    seg = np.minimum((t // sched["segment_s"]).astype(int), len(sched["targets"]) - 1)
    err = (ee - np.asarray(sched["targets"])[seg]).reshape(len(ee), -1, 3)
    dist = np.linalg.norm(err, axis=2).max(1)        # the worst end effector
    final, reach = [], []
    for i in range(len(sched["targets"])):
        m = seg == i
        final.append(float(dist[m][-1]))
        hit = np.flatnonzero(dist[m] < success_m)
        reach.append(float(t[m][hit[0]] - i * sched["segment_s"]) if len(hit) else None)
    ok = [r for r in reach if r is not None]
    return {"success_rate": float(np.mean(np.asarray(final) < success_m)), "final_distance_m": final,
            "final_distance_mean_m": float(np.mean(final)), "time_to_reach_mean_s": float(np.mean(ok)) if ok else None,
            "ee": ee, "t": t, "q": q}


def validate(run: str, bundle: str, out: str | None = None) -> dict:
    with open(os.path.join(run, "policy.json")) as f:
        policy = json.load(f)
    with open(os.path.join(bundle, "schedule.json")) as f:
        sched = json.load(f)
    with open(os.path.join(bundle, "gazebo_run.json")) as f:
        gz = json.load(f)
    success_m = load_task(os.path.join(run, "task.yaml"))["success_m"]
    mj = run_mujoco(run, sched, gz["q0"], gz.get("qd0"))
    a, b = metrics(policy, sched, mj, success_m), metrics(policy, sched, gz, success_m)
    # compare on MuJoCo's time grid, inside the time Gazebo covered
    keep = a["t"] <= b["t"][-1]
    ee_gz = np.stack([np.interp(a["t"][keep], b["t"], b["ee"][:, i]) for i in range(b["ee"].shape[1])], 1)
    q_gz = np.stack([np.interp(a["t"][keep], b["t"], b["q"][:, i]) for i in range(b["q"].shape[1])], 1)
    ee_rms = float(np.sqrt(np.mean(np.sum((a["ee"][keep] - ee_gz).reshape(len(ee_gz), -1, 3) ** 2, 2))))   # per end effector
    q_rms = np.sqrt(np.mean((a["q"][keep] - q_gz) ** 2, 0))
    checks = {
        "gazebo_success_rate_min": b["success_rate"] >= THRESHOLDS["gazebo_success_rate_min"],
        "success_rate_drop_max": a["success_rate"] - b["success_rate"] <= THRESHOLDS["success_rate_drop_max"],
        "gazebo_final_distance_mean_max_m": b["final_distance_mean_m"] <= THRESHOLDS["gazebo_final_distance_mean_max_m"],
        "ee_path_rms_diff_max_m": ee_rms <= THRESHOLDS["ee_path_rms_diff_max_m"],
    }
    strip = lambda m: {k: v for k, v in m.items() if k not in ("ee", "t", "q")}
    report = {"policy": f"{policy['robot_class']}/{policy['task']}", "targets": len(sched["targets"]),
              "segment_s": sched["segment_s"], "mujoco": strip(a), "gazebo": strip(b),
              "ee_path_rms_diff_m": ee_rms, "joint_rms_diff_rad": dict(zip(policy["joints"], q_rms.round(4).tolist())),
              "thresholds": THRESHOLDS, "checks": checks, "pass": all(checks.values())}
    out = out or bundle
    with open(os.path.join(out, "validate_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(out, "validate_report.md"), "w") as f:
        f.write(markdown(report))
    return report


def markdown(r: dict) -> str:
    m, g = r["mujoco"], r["gazebo"]
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    lines = [f"# Sim-to-sim validation: {r['policy']}", "",
             f"**{'PASS' if r['pass'] else 'FAIL'}** · {r['targets']} targets, {r['segment_s']} s each", "",
             "| | MuJoCo | Gazebo Harmonic |", "|---|---|---|",
             f"| Targets reached | {m['success_rate']:.0%} | {g['success_rate']:.0%} |",
             f"| Mean final distance (m) | {f(m['final_distance_mean_m'])} | {f(g['final_distance_mean_m'])} |",
             f"| Mean time to reach (s) | {f(m['time_to_reach_mean_s'])} | {f(g['time_to_reach_mean_s'])} |", "",
             f"End-effector path difference (RMS): {r['ee_path_rms_diff_m']:.4f} m", "",
             "| Check | Threshold | Result |", "|---|---|---|"]
    lines += [f"| {k} | {r['thresholds'][k]} | {'pass' if v else 'FAIL'} |" for k, v in r["checks"].items()]
    lines += ["", "Joint RMS difference (rad): " + ", ".join(f"{k} {v}" for k, v in r["joint_rms_diff_rad"].items()), ""]
    return "\n".join(lines)
