"""A tiny training run exports to ONNX with the same outputs as torch, and eval reads it back."""
import json
import os

from mjpipe.evaluate import evaluate
from mjpipe.export import export
from mjpipe.train import train

TASK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "arm6_reach.yaml")


def test_train_export_eval(tmp_path):
    run = str(tmp_path / "run")
    log = train(TASK, run, steps=1024, envs=1)
    assert log["steps"] >= 1024 and os.path.exists(os.path.join(run, "policy.json"))
    r = export(run)
    assert r["max_abs_error"] < 1e-5 and r["outputs"] == 6
    e = evaluate(run, episodes=1)
    assert 0 <= e["success_rate"] <= 1
    train(TASK, run, steps=1024, envs=1, resume=True)
    assert json.load(open(os.path.join(run, "train_log.json")))["steps"] >= 2048
