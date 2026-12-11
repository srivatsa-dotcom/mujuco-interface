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

The tests run the sample robots through real MuJoCo in every world:

```bash
npm install
```

```bash
npm test
```

To check a downloaded scene with the MuJoCo Python package (`pip install mujoco`):

```bash
python3 tools/validate_mjcf.py scene.xml
```

## License

Apache-2.0. See [LICENSE](LICENSE). MuJoCo is Apache-2.0, by Google DeepMind.
