"""mjpipe command line."""
from __future__ import annotations

import argparse
import json
import os


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mjpipe", description="URDF -> MuJoCo training -> ONNX + policy.json. CPU only.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train a policy for a task.yaml")
    t.add_argument("task")
    t.add_argument("--out", required=True, help="run folder (policy.json, model.zip, checkpoints)")
    t.add_argument("--steps", type=int)
    t.add_argument("--envs", type=int, help="parallel simulators, default: task.yaml or all cores")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--resume", action="store_true", help="continue from <out>/model.zip")
    t.add_argument("--finetune-from", help="start from this model.zip (e.g. a zoo policy)")
    t.add_argument("--minutes", type=float, help="stop after this much wall time (save, then --resume later)")
    e = sub.add_parser("export", help="write policy.onnx next to policy.json and check it matches torch")
    e.add_argument("run")
    v = sub.add_parser("eval", help="run policy.onnx in MuJoCo and write eval.json")
    v.add_argument("run")
    v.add_argument("--episodes", type=int, default=50)
    v.add_argument("--randomize", action="store_true", help="evaluate with domain randomization on")
    for name, help in (("gen-ros", "controllers.yaml and node parameters for ROS 2 Humble"),
                       ("gen-gazebo", "everything gen-ros makes, plus the Gazebo Harmonic robot, world and bridge")):
        g = sub.add_parser(name, help=help)
        g.add_argument("run")
        g.add_argument("--out", required=True)
    va = sub.add_parser("validate", help="compare MuJoCo with the Gazebo run recorded in <bundle>/gazebo_run.json")
    va.add_argument("run")
    va.add_argument("bundle", help="the gen-gazebo folder, after ros2 launch mjpipe_ros gazebo.launch.py record:=true")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        from .train import train
        r = train(a.task, a.out, a.steps, a.envs, a.seed, a.resume, a.finetune_from, a.minutes)
    elif a.cmd == "export":
        from .export import export
        r = export(a.run)
    elif a.cmd == "eval":
        from .evaluate import evaluate
        r = evaluate(a.run, a.episodes, a.randomize)
    elif a.cmd in ("gen-ros", "gen-gazebo"):
        from . import rosgen
        r = {"wrote": (rosgen.gen_ros if a.cmd == "gen-ros" else rosgen.gen_gazebo)(a.run, a.out), "out": a.out}
    else:
        from .validate import validate
        r = validate(a.run, a.bundle)
        print(open(os.path.join(a.bundle, "validate_report.md")).read())
        raise SystemExit(0 if r["pass"] else 1)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
