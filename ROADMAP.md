# Roadmap

Ideas, roughly in order. Open an issue to discuss any of them.

- Drag objects and robot links with the mouse while the simulation runs.
- Keyboard driving for wheeled robots (arrow keys to speed sliders).
- Load MJCF scenes and MuJoCo Menagerie robots directly, not only URDF.
- Run xacro in the browser.
- `mimic` joints (as MuJoCo equality constraints) and URDF textures.
- More worlds, and placing several robots in one world.
- Show contact points and joint torques.

Training pipeline (mjpipe, CPU only):

- Semi-humanoid bimanual reach, then humanoid stand and walk, with zoo policies.
- Motion imitation from BVH clips.
- More tasks per robot class.
- More Gazebo and ROS 2 versions (Fortress, Jazzy) once someone needs them; today it is Humble + Harmonic.
- Running a policy on a real robot (`output:=position_controller` is the starting point).
