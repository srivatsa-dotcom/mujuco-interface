# URDF to MuJoCo

Upload a URDF robot, put it in a world, and simulate it with [MuJoCo](https://mujoco.org) in your browser. You can move its joints with sliders and download the result as an MJCF scene.

**Open it: https://srivatsa-dotcom.github.io/mujuco-interface/**

Everything runs in your browser. Your files are not uploaded anywhere, and there is nothing to install.

## How to use it

1. **Robot.** Drop your robot on the page, or use *Choose files*, *Choose folder* or a `.zip`. Include the mesh files: the easiest way is to choose the robot's ROS package folder. Paths like `package://my_robot/meshes/base.stl` are matched to the uploaded files by name. No robot to hand? Try the sample arm or rover.
2. **World.** Pick one of these:
   - an empty floor,
   - a room,
   - a table with objects,
   - a ramp with obstacles,
   - **a custom world**: your own MuJoCo `.xml` world file. Choose it together with any mesh or texture files it uses, or as a `.zip`. Start from [`examples/custom_world.xml`](examples/custom_world.xml). The robot stands at the origin, so leave room there. Angles in degrees are fine.
     Custom worlds are saved in your browser and listed under **My saved worlds** next time, on the same computer and browser. They are not uploaded anywhere.

   Then pick the base:
   - **Fixed** bolts the robot to the floor, which suits arms.
   - **Free** lets it fall and drive, which suits wheeled and legged robots.

   Robots with wheels start as Free.
3. **Joints.** Each joint gets a slider:
   - A joint with limits gets a position slider.
   - A continuous joint, such as a wheel, gets a speed slider.

   In the view, scroll zooms toward the point under the mouse, and a double-click orbits around the point you clicked. The button at the top left hides the side panel.

   The bar under the view has Pause, Reset, Focus robot and *Download MJCF*. The download is a zip of `scene.xml` and the meshes, which opens in MuJoCo's desktop `simulate` viewer.

## Tell the robot what to do (chat box)

The chat box at the top right takes tasks in a simple command language. Put one step per line, or separate steps with commas or "then":

```
shoulder pitch to 30 and elbow to -60 in 3 s
wait 1
wheel to 5          (every joint with "wheel" in its name)
stop                (all wheel speeds to 0)
home                (all joints back to the start)
```

- Angles are in degrees unless you write `rad`. Sliding joints are in metres, or `cm`/`mm`. Wheel joints take speeds.
- Each step takes 2 s unless you add `in N s`.
- Values outside the URDF limits are refused, with the allowed range.
- This is not AI: it understands these commands only, and always does the same thing.

**Export ROS 2 script** saves the last task as a Python script (rclpy) for the real robot. It sends the same waypoints at the same times:
- arm joints as a `JointTrajectory`, to a ros2_control joint_trajectory_controller;
- wheel speeds to a forward_command_controller.

Set the topic names at the top of the script to match your controllers. Then run it on the robot's computer.

How closely the real robot matches depends on how well the URDF's masses, limits and joint names match the real one. Try a slow run first (`SPEED = 0.5` in the script) with the emergency stop in reach.

## Walking humanoids: "walk 3 m and jump"

Load a humanoid URDF (free base, two legs) and type in the chat:

```
walk 3 m and jump
turn left 90, walk 1 m
stand 2
```

The chat understands `walk N m`, `turn [left|right] N` (degrees), `jump`, `stand N` and `wait N`, joined by "and", "then" or commas. It is a fixed command language, not an AI model: no API key is needed.

The robot needs a walking policy first. One policy learns all of it: it follows a command [forward speed, turn rate, jump]. The chat turns your words into a timed list of commands and watches the robot: "walk 3 m" walks at 0.5 m/s until the body has moved 3 m.

If the robot has no walking policy, the site trains one **on GitHub Actions in your own repository**, on the CPU:

1. Fork this repository and turn on GitHub Pages for it, or use the site from your own copy.
2. Make a [fine-grained token](https://github.com/settings/personal-access-tokens/new): only that repository, with **Actions** and **Contents** set to Read and write. Nothing else is needed: no AI model, no server.
3. In the site, press **Start training** under 3 · Policy and paste the token. It stays in your browser (localStorage) and is sent only to api.github.com. **Forget token** removes it.

The site pushes your robot files to a new branch `train/<name>-<id>` and starts [`.github/workflows/train.yml`](.github/workflows/train.yml). Each run trains for up to 5.5 hours (GitHub stops jobs at 6 h), saves its progress to the branch and starts the next run until the step budget is done. The site checks every minute, then loads `policy.onnx` and does what you asked. You can close the page: load the same robot later and it picks the job up again.

For your own URDF the job guesses the settings: the lowest body on each side is a foot, joints between the pelvis and a foot are legs (the last two are ankles), and the PD gains scale with the robot's mass. The default pose is the URDF's zero pose. For better results, write a task file like [`examples/humanoid_walk.yaml`](examples/humanoid_walk.yaml) and run `mjpipe train` yourself.


## Train a policy (mjpipe, CPU only)

`mjpipe` trains a policy for your robot in MuJoCo and exports it as `policy.onnx` plus `policy.json`. Everything runs on the CPU: no GPU, CUDA or JAX.

Install it with the CPU build of PyTorch (Python 3.10 or newer):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -e ".[train,test]"
```

Train, export and evaluate the 6-axis arm reaching for targets:

```bash
mjpipe train examples/arm6_reach.yaml --out runs/arm6_reach
```

```bash
mjpipe export runs/arm6_reach
```

```bash
mjpipe eval runs/arm6_reach --randomize
```

`train` uses every core (`--envs`). Walking tasks step all their envs in one process, the physics on a thread pool ([`mjpipe/batch.py`](mjpipe/batch.py), about 2× faster than one process per env; `train: {batched: false}` turns it off). It saves checkpoints, continues with `--resume` and fine-tunes with `--finetune-from zoo/arm6_reach/model.zip`. `export` checks that the ONNX file gives the same actions as PyTorch. `eval` runs the ONNX file, which is what gets deployed, and writes `eval.json`.

To watch a policy, open the site, load the robot, then **Load policy** and choose `policy.onnx` and `policy.json`. The page runs it with onnxruntime-web on the CPU. The **6-axis arm** and **two-armed torso** links load trained ones from [`zoo/`](zoo/).

Measured training time:

| Robot, task | Steps | CPU | Time | Result (50 episodes, randomized) |
|---|---|---|---|---|
| arm6, reach | 1 M | 4 cores, Intel Xeon 2.3 GHz | 6.3 min | 100% within 3 cm, mean error 4 mm, 0.4 s to reach |
| semi_humanoid, bimanual reach (9 joints, both hands) | 2 M | 4 cores, Intel Xeon 2.3 GHz | 14.1 min | 100% within 3 cm, mean error 8 mm, 0.4 s to reach |

Walking (`examples/humanoid_walk.yaml`), training speed on 4 cores: 4,588 steps/s with 16 envs in separate processes, 9,763 with 64 batched envs (the default), 11,514 with 128. 1 M steps took 3.3 min before and 1.7 min batched, with similar reward. Details: [`docs/cpu-training.md`](docs/cpu-training.md).

### policy.json, the contract

Everything after training reads only `policy.json`: the joint names in order, each observation term with its unit, offset and scale, the action type, scale and clipping, the control rate, PD gains, default pose, joint limits, the kinematic chain to the end effector, the robot class and task, and the SHA-256 of the URDF it was trained on.

The observation is built by one function, [`mjpipe/obs.py`](mjpipe/obs.py), in training and on the robot. [`js/policy.js`](js/policy.js) is its port for the browser. Tests check that all of them give the same vector for the same state: `tests/test_obs.py` (training env vs. a ROS `JointState` in any joint order) and `tests/policy.test.js` (browser vs. Python).

Actions are joint position targets: each step adds `action × scale` to the previous target, clipped to the joint limits. A zero action holds the pose.

### Run it with ROS 2 Humble and Gazebo Harmonic

Supported: ROS 2 Humble on Ubuntu 22.04 with Gazebo Harmonic, headless, on the CPU. This is not REP-2000's official pairing (Humble ships with Fortress), so Harmonic comes from the OSRF apt repository, and gz_ros2_control is built from source with `GZ_VERSION=harmonic`. [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs every step below on each push.

Install Harmonic and the ROS packages ([Gazebo's guide](https://gazebosim.org/docs/harmonic/ros_installation/)):

```bash
sudo apt-get install gz-harmonic ros-humble-ros-gzharmonic ros-humble-robot-state-publisher ros-humble-controller-manager ros-humble-joint-state-broadcaster ros-humble-pid-controller ros-humble-control-msgs
```

Build gz_ros2_control for Harmonic and the policy node in a workspace ([gz_ros2_control's guide](https://control.ros.org/humble/doc/gz_ros2_control/doc/index.html)):

```bash
mkdir -p ~/ws/src && cd ~/ws/src && git clone -b humble https://github.com/ros-controls/gz_ros2_control && ln -s /path/to/mujuco-interface/ros2/mjpipe_ros
```

```bash
cd ~/ws && export GZ_VERSION=harmonic && colcon build --packages-select gz_ros2_control mjpipe_ros
```

The node imports the observation code from mjpipe, so install mjpipe into ROS's Python (it needs only numpy and PyYAML there):

```bash
python3 -m pip install --user -U pip
```

```bash
python3 -m pip install --user -e /path/to/mujuco-interface onnxruntime "numpy<2"
```

Generate the Gazebo files from a run (or a zoo folder), launch, and compare with MuJoCo:

```bash
mjpipe gen-gazebo zoo/arm6_reach --out bundle
```

```bash
ros2 launch mjpipe_ros gazebo.launch.py bundle:=$PWD/bundle record:=true
```

```bash
mjpipe validate zoo/arm6_reach bundle
```

Results in CI for the zoo policies (8 targets, 3 s each; MuJoCo → Gazebo Harmonic + Humble):

| Policy | Targets reached (within 3 cm) | Mean final distance | Mean time to reach | Hand path difference (RMS) |
|---|---|---|---|---|
| arm6 reach | 8/8 → 8/8 | 3 mm → 6 mm | 0.40 s → 0.45 s | 10 mm |
| semi_humanoid bimanual reach | 8/8 → 8/8 | 6 mm → 16 mm | 0.43 s → 0.58 s | 14 mm |

Known difference: Gazebo enforces the URDF joint velocity limits and MuJoCo does not.

`validate` plays the same 8 targets from the same joint state in MuJoCo, and writes `bundle/validate_report.md` and `.json` with pass/fail checks. Leave out `record:=true` to just run the policy, add `gui:=true` to watch it, and send targets (x y z per end effector, in the base frame) with `ros2 topic pub /policy_node/target std_msgs/msg/Float64MultiArray "{data: [0.3, 0.0, 0.4]}"`.

The policy node is the same for every robot. It reads `policy.json`, subscribes to `/joint_states` and `~/target`, runs the ONNX file with onnxruntime on the CPU at the policy's rate, and publishes joint position targets:

- `output:=pid_controller` (default): to ros2_controllers' `pid_controller` with the trained PD gains on effort, at 1 kHz. `mjpipe gen-ros` writes its `controllers.yaml`. This matches training most closely.
- `output:=position_controller`: a `Float64MultiArray` for a robot whose drives do their own position control.

Safety: actions are clipped, and targets are kept inside the joint limits. If `/joint_states` stops for `state_timeout` (0.1 s) or the policy outputs NaN, the node holds the last target. `~/enable` (`std_srvs/SetBool`) switches the policy on and off; it starts disabled unless `start_enabled` is set. Ticks that run late are logged.

## What it supports

| | |
|---|---|
| Shapes | box, cylinder, sphere, and meshes in binary STL, ASCII STL, OBJ and COLLADA (`.dae`, converted to OBJ in the page) |
| Joints | revolute, continuous, prismatic; fixed joints are kept as rigid links |
| Not supported | `.xacro` files (run `xacro robot.urdf.xacro > robot.urdf` first), Gazebo `<gazebo>` plugins, `mimic` joints, textures |

A shape whose mesh file is missing is left out, and the page tells you which shapes these are.

## How it works

- [`js/robot.js`](js/robot.js) prepares the URDF. It points mesh paths at the uploaded files and adds MuJoCo compiler settings. It also builds the scene: the world, the base, and one actuator per joint. The file is pure and tested.
- [`js/app.js`](js/app.js) loads the [official MuJoCo WebAssembly build](https://www.npmjs.com/package/@mujoco/mujoco) (`@mujoco/mujoco` 4.1.0, about 6 MB). It lets MuJoCo convert the URDF to MJCF, then simulates the scene and draws it with three.js.

## Run it locally and test

The site needs no build step:

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000.

The site's tests run the sample robots through real MuJoCo in every world:

```bash
npm install
```

```bash
npm test
```

The Python tests (`pytest`) need the install above and Node.js, because they compare the training scene with the site's.

To check a downloaded scene with the MuJoCo Python package (`pip install mujoco`):

```bash
python3 tools/validate_mjcf.py scene.xml
```

## License

Apache-2.0. See [LICENSE](LICENSE). MuJoCo is Apache-2.0, by Google DeepMind.
