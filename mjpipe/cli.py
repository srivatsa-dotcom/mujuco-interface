"""mjpipe command line."""
from __future__ import annotations

import argparse
import json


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
    e = sub.add_parser("export", help="write policy.onnx next to policy.json and check it matches torch")
    e.add_argument("run")
    v = sub.add_parser("eval", help="run policy.onnx in MuJoCo and write eval.json")
    v.add_argument("run")
    v.add_argument("--episodes", type=int, default=50)
    v.add_argument("--randomize", action="store_true", help="evaluate with domain randomization on")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        from .train import train
        r = train(a.task, a.out, a.steps, a.envs, a.seed, a.resume, a.finetune_from)
    elif a.cmd == "export":
        from .export import export
        r = export(a.run)
    else:
        from .evaluate import evaluate
        r = evaluate(a.run, a.episodes, a.randomize)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
