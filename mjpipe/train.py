"""mjpipe train: Stable-Baselines3 PPO on CPU, parallel envs, checkpoints, resume and fine-tune."""
from __future__ import annotations

import json
import os
import platform
import time

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from .env import MjEnv
from .task import load_task


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            return next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def _make(task, seed):
    def f():
        torch.set_num_threads(1)
        return MjEnv(task, randomize=True, seed=seed)
    return f


def train(task_path: str, out: str, steps: int | None = None, envs: int | None = None, seed: int = 0,
          resume: bool = False, finetune_from: str | None = None) -> dict:
    task = load_task(task_path)
    cfg = task.get("train", {})
    steps = steps or cfg.get("steps", 1_000_000)
    envs = envs or cfg.get("envs", os.cpu_count())
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "task.yaml"), "w") as f:   # robot path made absolute so the run folder loads anywhere here
        yaml.safe_dump(task, f, sort_keys=False)
    probe = MjEnv(task, randomize=False)
    with open(os.path.join(out, "policy.json"), "w") as f:
        json.dump(probe.policy, f, indent=1)
    vec = (SubprocVecEnv if envs > 1 else DummyVecEnv)([_make(task, seed + i) for i in range(envs)])
    vec = VecMonitor(vec)
    last = os.path.join(out, "model.zip")
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // 2))
    if resume and os.path.exists(last):
        model = PPO.load(last, env=vec, device="cpu")
    elif finetune_from:
        model = PPO.load(finetune_from, env=vec, device="cpu")   # same obs/action sizes required
        model.num_timesteps = 0
    else:
        model = PPO("MlpPolicy", vec, device="cpu", seed=seed, verbose=1,
                    n_steps=max(64, 4096 // envs), batch_size=1024, n_epochs=5, learning_rate=3e-4,
                    gamma=0.98, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2, target_kl=0.05,
                    policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-1.0))
    t0 = time.time()
    model.learn(steps, reset_num_timesteps=not resume, progress_bar=False,
                callback=CheckpointCallback(max(10_000 // envs, 1), os.path.join(out, "checkpoints"), name_prefix="ppo"))
    minutes = (time.time() - t0) / 60
    model.save(last)
    vec.close()
    log = {"steps": int(model.num_timesteps), "minutes": round(minutes, 2), "envs": envs,
           "cpu": cpu_name(), "cores": os.cpu_count(),
           "torch": torch.__version__, "finetuned_from": finetune_from}
    with open(os.path.join(out, "train_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    return log
