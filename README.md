# World Editor for Gazebo and MuJoCo

Open a Gazebo world (`.world` / `.sdf`) or a MuJoCo scene (MJCF `.xml`) in your browser, edit it visually, and save it back in the same format. You can also convert between the two formats and run MuJoCo physics right in the page. MuJoCo has no scene editor of its own; this one fills that gap.

**Open it: https://srivatsa-dotcom.github.io/mujuco-interface/**

Everything runs in your browser. Nothing is uploaded, and there is nothing to install.

## Features

- **Both formats.** The editor detects SDF or MJCF when you open a file and shows the format next to the Scene list.
- **Edit visually.** Add boxes, cylinders and spheres. Select, move and rotate with the gizmo, type exact poses, and resize or recolour shapes. Delete, duplicate, undo, or edit an item's XML directly. Gazebo and MuJoCo use the same panels.
- **Nothing is lost on save.** Edits change only what you touched, in place. Plugins, sensors, actuators, `default` classes, comments and formatting stay as they were.
- **Convert.** *Export as MJCF* from a Gazebo world, or *Export as SDF* from a MuJoCo scene. Anything that could not be converted is listed before you download.
- **Code panel.** The `<>` button in the view shows the generated SDF or MJCF as you edit.
- **MuJoCo physics preview.** Play, Pause and Reset use the [official MuJoCo WebAssembly build](https://www.npmjs.com/package/@mujoco/mujoco), `@mujoco/mujoco` 4.1.0. It is downloaded (about 6 MB) the first time you press Play. Gazebo worlds have no physics preview.
- **Templates.** An empty room, a table with objects, and a ramp, for each simulator. They are on the start page and in [`examples/`](examples/).
- **Gazebo extras** (Gazebo worlds only for now):
  - a model/mesh library
  - drawing walls
  - merging worlds
  - resolving `model://` and `package://` paths from a folder you add

## Quick start

1. Open https://srivatsa-dotcom.github.io/mujuco-interface/ in Chrome or Edge. Other browsers work too, but download a copy instead of saving in place.
2. Drop a `.world`, `.sdf` or MuJoCo `.xml` file on the page, or pick a template.
3. Click an object to move it or change it. With **Live save** on, each edit is written to the file. Otherwise press **Save** or **Download**.
4. In a MuJoCo scene, press **Play**.

To show meshes and `model://` includes, add your workspace or models folder with **Folder**, or drop a `.zip`.

### Run it locally

The site is static files, so any web server works:

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000/. There is also a separate local editor, `sdf_world_editor.py`, for Gazebo worlds only, that edits a world file on disk:

```bash
python3 sdf_world_editor.py path/to/my.world
```

## Conversion limits

Conversion covers what both simulators share: rigid bodies, box, sphere, cylinder, capsule, ellipsoid and plane shapes, poses, colours, mass and diagonal inertia, sliding friction, static vs free bodies, lights, gravity and the ground plane. Everything else is listed as a warning and not converted:

| From | Not converted |
|---|---|
| SDF → MJCF | plugins, sensors, joints, `<include>`d models (except `ground_plane` and `sun`), mesh / heightmap / polyline shapes, physics and scene settings, actors, material scripts (grey is used), off-diagonal inertia |
| MJCF → SDF | actuators, sensors, tendons, equality, contact settings, keyframes, joints other than free joints, mesh / hfield shapes, sites and cameras, textures, `<option>` settings other than gravity |

More details:
- Each SDF link becomes one MuJoCo body. Each MuJoCo body becomes one SDF model with one link.
- Child bodies in MJCF are merged into their top-level body, so their joints are lost and reported.
- A visual and a collision with the same shape become one MuJoCo geom.
- Collision-only geoms go to MuJoCo group 3, which is hidden by default.
- MJCF sizes are half-lengths, and the converter halves and doubles them for you.
- Capsules and ellipsoids need SDF 1.8 (Gazebo Fortress or newer), so the export uses `version="1.8"` only when it contains one. Otherwise it writes SDF 1.6, which Gazebo Classic also reads.

## Validate exported files

MJCF, with MuJoCo's Python package (`pip install mujoco`):

```bash
python3 tools/validate_mjcf.py scene.xml
```

SDF, with whichever Gazebo tool you have: `gz sdf -k` (Garden and newer), `ign sdf -k` (Fortress) or `gzsdf check` (Classic):

```bash
tools/validate_sdf.sh world.sdf
```

## Library, saved worlds, walls and merging (Gazebo worlds)

- **Library** (left panel → Library): every folder, model and mesh you add is stored in your browser (IndexedDB) with a rendered picture, and is still there next time you open the page. Click a card to add it to the open world, or drag it into the view.
- **Saved worlds** (left panel → Worlds): every world you open, create or merge is kept with a picture and its latest edits. You can open, download, delete, or merge one into the world that is open. MuJoCo scenes are kept here too.
- **Draw walls**: Scene → Walls (or press `L`).
  - Click corners on the floor. Hold Shift for 15° steps.
  - Click the first corner to close a room, or press Enter to finish.
  - Thickness, height and colour are adjustable. Walls are written as one static model with a box per wall.
- **Merge worlds**: Worlds → Merge… copies another world's models, includes and lights into the open world.
  - You can add a move (X/Y/Z), a turn and a name prefix.
  - This is useful for stacking floors (e.g. Z = 3 m).
- **Broken poses**: models placed absurdly far away (for example `z = -7.5e8` in the AWS hospital world) are left out of *Fit all* and can be moved back with one click.

Storage is per browser and per device. Clearing site data in the browser removes the library.

## Development

```bash
npm install
```

```bash
npm test
```

`npm install` only installs the test dependency. The tests check both adapters with round trips (SDF → scene → SDF, MJCF → scene → MJCF), conversions both ways on every example, and the conversion warnings. If `pip install mujoco` is present, they also check that every exported MJCF file loads in MuJoCo. See [CONTRIBUTING.md](CONTRIBUTING.md) and [ROADMAP.md](ROADMAP.md).

## License

[Apache-2.0](LICENSE)
