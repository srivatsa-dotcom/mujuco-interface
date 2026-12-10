# Roadmap

## Done
- Gazebo SDF and MuJoCo MJCF: open, edit in place, save in the same format
- SDF ↔ MJCF conversion with a list of what wasn't converted
- MuJoCo physics preview (official WebAssembly build)
- Code panel, templates, validation scripts

## Later
- **Mesh import (STL / OBJ / DAE)** for both formats, with guidance on convex decomposition for MuJoCo collisions (e.g. CoACD or V-HACD), since MuJoCo collides with the convex hull of each mesh.
- **URDF import** for robots, with links and joints mapped to SDF models and MJCF bodies.
- **Simulated lidar preview** with raycasts in the 3D view, and RPLIDAR / YDLIDAR presets (range, rate, angular resolution).
- **Wheeled-robot templates**: differential drive and skid steer, for Gazebo and MuJoCo.
- **Isaac Sim (USD) adapter.**

## Known gaps
- Walls, world merging and library models work for Gazebo worlds only.
- MJCF `<include>`, `<frame>` and `<replicate>` are not shown in the editor.
- In MJCF, the editor moves lights but doesn’t turn them. Edit a light’s `dir` in the XML.
- Mesh and texture files must be added with **Folder** for the physics preview to find them.
