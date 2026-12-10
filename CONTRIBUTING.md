# Contributing

Thanks for helping. Bug reports with the world or scene file that shows the problem are the most useful thing you can send.

## Layout

| Path | What it is |
|---|---|
| `gazebo_world_editor.html` | The whole editor: UI, 3D view (three.js), editing, saving. GitHub Pages serves it through `index.html`. |
| `js/xml.js` | XML and rotation helpers shared by the adapters. |
| `js/sdf_adapter.js` | SDF text ↔ neutral scene (the scene format is documented at the top of this file). |
| `js/mjcf_adapter.js` | MJCF text ↔ neutral scene, plus what the editor uses to show and edit MJCF in place. |
| `examples/` | Example worlds and scenes. They are also the start-page templates. |
| `tests/` | `node --test` tests for the adapters. |
| `tools/` | `validate_mjcf.py` and `validate_sdf.sh`. |
| `sdf_world_editor.py` | A separate local editor for Gazebo worlds (Python standard library only). |

## How editing works

The parsed XML document is the source of truth, and edits change it in place. Anything the editor doesn't understand is kept exactly as it was. The neutral scene in the adapters is used only for converting between formats. Please keep it that way: a feature that regenerates a whole file would drop users' plugins, actuators and comments.

## Rules of thumb

- No build step and no runtime npm dependencies: the site must keep working as plain files on GitHub Pages.
- Adapters stay pure: text in, text or scene out, no browser APIs except `DOMParser`.
- Anything a conversion can't carry over goes into `warnings`, never dropped silently.
- Add or update a test with each adapter change, and an example file if it helps.

## Checks before a pull request

```bash
npm install
```

```bash
npm test
```

```bash
python3 tools/validate_mjcf.py examples/*.xml
```

```bash
tools/validate_sdf.sh examples/*.world
```

`validate_sdf.sh` needs a Gazebo install; say in the pull request if you couldn't run it. Also open the editor locally (`python3 -m http.server`) and try what you changed with a Gazebo world and a MuJoCo scene.

## Adding a format

Add `js/<format>_adapter.js` with `toScene(text)` and `fromScene(scene) → { text, warnings }`, round-trip tests, and examples. Editing a format in place needs the editor-side functions that `mjcf_adapter.js` has (`entities`, `writePose`, `setGeom`, `setColor`) and a branch on `FMT` in the editor.
