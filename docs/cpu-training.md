# Faster walking training on the CPU

**Status:** Phases 1 and 2 are built (`mjpipe/loco.py`, `mjpipe/batch.py`, `tests/test_batch.py`). Measured on 4 cores, walking task:

| Setup | Training steps/s | 1 M steps | Reward at 1 M steps (1 seed) |
|---|---|---|---|
| Before: 16 envs, one process each | 4,588 | 3.3 min | 35.1 |
| Batched, 16 envs (same PPO settings as before) | 6,571 | | |
| **Batched, 64 envs, `n_steps: 128` (new default)** | **9,763** | **1.7 min** | **32.5** |
| Batched, 128 envs | 11,514 | | |

The 64-env default collects the same 8,192 steps per update as before, as 64 × 128 instead of 16 × 512. Its reward at 1 M steps is within what one seed can tell apart. A full 30 M-step run with the new default has not been done yet.

Two changes from the plan below: the physics runs on a Python thread pool (`mj_step` releases the GIL; 45,400 control steps/s on 4 threads) instead of `mujoco.rollout`, because each env keeps its own `MjData`, so contacts and the existing randomization work unchanged. And `foot_contacts` compares arrays directly: `np.isin` was 5× slower for these few contacts.

The plan as written before the work:

Goal: train the humanoid walk/turn/jump policy (`examples/humanoid_walk.yaml`, 30 M steps) in much less wall time on a CPU, so anyone can train without a GPU: on a 4-core GitHub Actions runner, a laptop or a lab PC.

## Where the time goes today

Today's setup: Stable-Baselines3 PPO, `SubprocVecEnv` with one Python process per environment, and 16 environments on a 4-core runner.

Measured on 4 cores, MuJoCo 4.2, `humanoid_walk.yaml` (20 bodies, 27 geoms, all primitive shapes, 4 physics substeps per control step):

| Measurement | Control steps/s |
|---|---|
| `LocoEnv.step`, 1 core | 4,770 |
| Physics only (`mj_step`), 1 core | 22,300 |
| `LocoEnv.step` with vectorized `foot_contacts` | 5,665 (1.19×) |
| ... and solver iterations 100 → 10 | 5,708 (no real gain) |
| 64 envs stepped one by one | 19,054 |
| 64 envs, `mujoco.rollout` on 4 threads | 57,124 (3.0×) |
| **Full PPO training, 4 envs** (`SubprocVecEnv`, net [256, 128]) | 2,726 |
| **Full PPO training, 16 envs** (today's setting) | 4,822 |

With 16 envs, one cycle of 24,576 steps took 4.1 s to collect and 1.0 s for the PPO update: **collecting experience is 80% of training time.**

What this shows:

1. **Physics is only 21% of a step.** The rest is Python: building observations and rewards, and above all `foot_contacts`, which loops over the contacts in Python and costs almost as much as the physics.
2. **The physics itself scales across cores** once it runs in MuJoCo's C thread pool instead of one Python process per environment.
3. **The whole 4-core training loop runs at about the speed of one core stepping one environment** (4,822 vs 4,770 steps/s). The per-environment processes and the pipes between them use up the other three cores.
4. **The PPO update is not the bottleneck** (20%). If collection became free, the update alone would allow about 24,000 steps/s. That's the ceiling for Phase 2 without also changing the update.
5. At today's 4,822 steps/s, the 30 M-step walk task needs about 1.7 h of training on 4 cores.

## Plan

Phases are in order of gain per effort. Each phase ends with a check that the policy's behaviour is unchanged, and a speed measurement.

### Phase 0: measure (`mjpipe bench`)

- `mjpipe bench task.yaml` prints environment steps/s, the physics share, and end-to-end PPO steps/s for 1, cores and 2×cores environments.
- `train_log.json` already records `minutes` and `steps`. Add `steps_per_s` to it so every CI and Actions run tracks speed.
- Measured already, with a scratch script: see the table above. Updates are 20% of the time, so Phase 2 comes before any update tuning.

### Phase 1: cheap environment fixes (measured 1.19×, small diff)

- Vectorize `LocoEnv.foot_contacts`: take the contact geom pairs, map them to bodies (`model.geom_bodyid[data.contact.geom[:ncon]]`), and check them against the foot bodies with `np.isin`. Prototyped; matches the current function on 2000 out of 2000 random states.
- Convert `policy["default_pose"]` and the other per-step lists to numpy arrays once in `__init__`, not on every step.
- Keep `envs: 16` on 4 cores. Measured: 4 envs gave 2,726 steps/s, 16 gave 4,822. More environments than cores hide the pipe latency.

### Phase 2: a batched environment (physics 3.0×; the big change)

A `BatchLocoEnv(VecEnv)` holds N environments in one process:

- **Physics:** one `mujoco.rollout.rollout(models, datas, state, ctrl, nstep=substeps, persistent_pool=True)` call per control step for all N environments. It runs threaded in C, outside Python's GIL.
- **Domain randomization:** one `MjModel` per environment (friction, mass and motor gains as today), passed as the list of models. Latency stays a per-environment action queue.
- **Observations and rewards:** computed for all N at once with numpy arrays of shape (N, ...), with no per-environment Python loop. `raw_terms` and `obs.build` get batched versions.
- **Parity test, required:** for the same seed and the same actions, `BatchLocoEnv` must give the same observations, rewards and terminations as N separate `LocoEnv`s, within float tolerance, in the style of the existing `tests/test_obs.py`. The observation is the contract with the ROS node and the browser, so it must not drift.
- `train.py` uses `BatchLocoEnv` for locomotion tasks. `SubprocVecEnv` stays for reach tasks and as a fallback (`train.batched: false`).

Expected gain: collection today runs at about 6,000 steps/s; the physics alone can do 57,000. If batched collection reaches 20,000–30,000 steps/s, end-to-end training goes from about 4,800 to roughly 12,000–15,000 steps/s (2.5–3×), with the 1.0 s update per cycle as the limit. This is an estimate until the batched environment exists.

### Phase 3: fewer steps to learn to walk

The repo already has a reference gait (humanoid-gym-style `swing_pose` on a gait clock) and terminates episodes early on a fall. Add:

- **Symmetry:** the humanoid's left and right sides mirror each other (`left_*` and `right_*` joints). Add a mirror loss to PPO: the policy's action for a mirrored observation should be the mirrored action. This usually cuts the steps needed and gives a more even gait. The joint mapping comes from the names. Without a left/right pair, the loss is off.
- **Command curriculum:** start with forward speeds in [0, 0.3] m/s and widen the range toward the task's `commands.forward` as the tracking reward rises.
- **Check:** steps until the evaluation (`loco.evaluate`) reaches a 0% fall rate, with and without each change. Keep a change only if it reduces that number.

### Phase 4: use more free CPUs at once

Public repositories can run up to 20 GitHub Actions jobs at once for free.

- `train.yml` gets an optional `seeds` input that starts a matrix of runs with different seeds or reward weights. The site loads the run with the best evaluation.
- The runs don't share experience: this speeds up finding good settings, not a single run. Sharing experience across machines (for example with Ray) is out of scope until Phases 0–3 are done.

## Not doing

- **Emulating a GPU in software.** Emulation runs on the CPU, so it is always slower than the CPU itself.
- **MJX (JAX) on the CPU.** MJX is built for accelerators. On a CPU, MuJoCo's C engine with `rollout` is the fast path.
- **A new RL library.** SB3 PPO stays. Phase 2 plugs in as a `VecEnv`, and Phase 3's symmetry loss is a small PPO subclass.

## Order of work

1. Phase 0 (`mjpipe bench`, `steps_per_s` in `train_log.json`)
2. Phase 1 (one PR, with a test that `foot_contacts` gives the same result)
3. Phase 2 (one PR: `BatchLocoEnv`, parity test, bench numbers in the README's "Measured training time" table)
4. Phase 3 (one PR per change, each with steps-to-walk numbers)
5. Phase 4
