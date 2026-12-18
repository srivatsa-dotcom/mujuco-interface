"""mjpipe train: Stable-Baselines3 PPO on CPU, parallel or batched envs, checkpoints, resume and fine-tune."""
from __future__ import annotations

import json
import os
import platform
import time

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from .task import load_task, make_env


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            return next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def _make(task, seed):
    def f():
        torch.set_num_threads(1)
        return make_env(task, randomize=True, seed=seed)
    return f


class Budget(BaseCallback):
    """Stops learn() after `minutes` of wall time (GitHub Actions jobs end at 6 h) and keeps the reward curve."""

    def __init__(self, minutes):
        super().__init__()
        self.end, self.curve = time.time() + minutes * 60 if minutes else None, []

    def _on_rollout_end(self):
        buf = self.model.ep_info_buffer
        if buf:
            self.curve.append([int(self.num_timesteps), round(float(sum(e["r"] for e in buf) / len(buf)), 3),
                               round(float(sum(e["l"] for e in buf) / len(buf)), 1)])

    def _on_step(self):
        return self.end is None or time.time() < self.end


def train(task_path: str, out: str, steps: int | None = None, envs: int | None = None, seed: int = 0,
          resume: bool = False, finetune_from: str | None = None, minutes: float | None = None) -> dict:
    task = load_task(task_path)
    cfg = task.get("train", {})
    steps = steps or cfg.get("steps", 1_000_000)
    envs = envs or cfg.get("envs", os.cpu_count())
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "task.yaml"), "w") as f:   # robot path made absolute so the run folder loads anywhere here
        yaml.safe_dump(task, f, sort_keys=False)
    probe = make_env(task, randomize=False)
    with open(os.path.join(out, "policy.json"), "w") as f:
        json.dump(probe.policy, f, indent=1)
    fns = [_make(task, seed + i) for i in range(envs)]
    if task.get("task") == "locomotion" and cfg.get("batched", True):
        from .batch import BatchLocoEnv     # one process, physics on threads: tests/test_batch.py, docs/cpu-training.md
        vec = BatchLocoEnv(fns)
    else:
        vec = (SubprocVecEnv if envs > 1 else DummyVecEnv)(fns)
    vec = VecMonitor(vec)
    last = os.path.join(out, "model.zip")
    torch.set_num_threads(cfg.get("torch_threads", max(1, (os.cpu_count() or 1) // 2)))
    if resume and os.path.exists(last):
        model = PPO.load(last, env=vec, device="cpu")
    elif finetune_from:
        model = PPO.load(finetune_from, env=vec, device="cpu")   # same obs/action sizes required
        model.num_timesteps = 0
    else:
        net = cfg.get("net", [128, 128])
        model = PPO("MlpPolicy", vec, device="cpu", seed=seed, verbose=1,
                    n_steps=cfg.get("n_steps", max(64, 4096 // envs)), batch_size=cfg.get("batch_size", 1024),
                    n_epochs=cfg.get("epochs", 5), learning_rate=3e-4,
                    gamma=cfg.get("gamma", 0.98), gae_lambda=0.95, ent_coef=0.0, clip_range=0.2, target_kl=0.05,
                    policy_kwargs=dict(net_arch=dict(pi=net, vf=net), log_std_init=cfg.get("log_std_init", -1.0)))
    log_path = os.path.join(out, "train_log.json")
    prev = json.load(open(log_path)) if resume and os.path.exists(log_path) else {}
    budget = Budget(minutes)
    t0 = time.time()
    left = steps - model.num_timesteps if resume else steps
    if left > 0:
        model.learn(left, reset_num_timesteps=not resume, progress_bar=False, callback=[budget,
                    CheckpointCallback(max(500_000 // envs, 1), os.path.join(out, "checkpoints"), name_prefix="ppo")])
    minutes = (time.time() - t0) / 60
    model.save(last)
    vec.close()
    log = {"steps": int(model.num_timesteps), "target_steps": steps, "done": int(model.num_timesteps) >= steps,
           "minutes": round(minutes + prev.get("minutes", 0), 2), "envs": envs,
           "curve": prev.get("curve", []) + budget.curve,
           "cpu": cpu_name(), "cores": os.cpu_count(),
           "torch": torch.__version__, "finetuned_from": finetune_from}
    with open(log_path, "w") as f:
        json.dump(log, f, indent=1)
    return log
