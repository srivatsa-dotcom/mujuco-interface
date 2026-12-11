"""mjpipe export: the SB3 actor's mean action -> policy.onnx, checked against torch."""
from __future__ import annotations

import os

import numpy as np
import torch
from stable_baselines3 import PPO


class Actor(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.net, self.head = policy.mlp_extractor.policy_net, policy.action_net

    def forward(self, obs):
        return self.head(self.net(obs))


def export(run: str, check: int = 256) -> dict:
    model = PPO.load(os.path.join(run, "model.zip"), device="cpu")
    actor = Actor(model.policy).eval()
    n = model.observation_space.shape[0]
    path = os.path.join(run, "policy.onnx")
    torch.onnx.export(actor, torch.zeros(1, n), path, input_names=["obs"], output_names=["action"],
                      dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}}, opset_version=17, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(0, 1, (check, n)).astype(np.float32)
    with torch.no_grad():
        ref = actor(torch.from_numpy(x)).numpy()
        sb3 = model.policy._predict(torch.from_numpy(x), deterministic=True).numpy()
    got = sess.run(None, {"obs": x})[0]
    err = float(np.abs(got - ref).max())
    if err > 1e-5 or not np.allclose(ref, sb3, atol=1e-6):
        raise RuntimeError(f"ONNX output differs from torch (max error {err})")
    return {"onnx": path, "inputs": n, "outputs": int(got.shape[1]), "max_abs_error": err}
