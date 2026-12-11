import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DOMParser, XMLSerializer } from '@xmldom/xmldom';

// xmldom only warns on broken XML; treat every message as an error, like a browser would
globalThis.DOMParser = class { constructor(o = {}) { this.o = o; } parseFromString(s, t) { const h = this.o.errorHandler || (() => {}); return new DOMParser({ errorHandler: { warning: h, error: h, fatalError: h } }).parseFromString(s, t); } };
globalThis.XMLSerializer = XMLSerializer;
const { findFile, prepareUrdf, prepareWorld, buildScene, WORLDS, meshFormat } = await import('../js/robot.js');
const read = f => readFileSync(new URL(`../examples/${f}`, import.meta.url), 'utf8');

test('findFile matches package:// paths by their longest ending', () => {
  const paths = ['my_robot/meshes/base.STL', 'other/meshes/base.stl', 'my_robot/meshes/arm.dae'];
  assert.equal(findFile('package://my_robot/meshes/base.STL', paths), 'my_robot/meshes/base.STL');
  assert.equal(findFile('package://other/meshes/base.stl', paths), 'other/meshes/base.stl');
  assert.equal(findFile('meshes/arm.dae', paths), 'my_robot/meshes/arm.dae');
  assert.equal(findFile('package://x/hand.stl', paths), null);
});

test('meshFormat tells binary from ASCII STL', () => {
  const bin = new Uint8Array(84 + 50); new DataView(bin.buffer).setUint32(80, 1, true);
  assert.equal(meshFormat('a.stl', bin), 'ok');
  assert.equal(meshFormat('a.stl', new TextEncoder().encode('solid a\nendsolid a\n')), 'convert');
  assert.equal(meshFormat('a.dae'), 'convert');
  assert.equal(meshFormat('a.ply'), 'unsupported');
});

test('prepareUrdf renames found meshes and drops missing ones with a warning', () => {
  const urdf = `<robot name="r"><link name="a">
    <visual><geometry><mesh filename="package://r/meshes/a.stl"/></geometry></visual>
    <collision><geometry><mesh filename="package://r/meshes/missing.stl"/></geometry></collision></link></robot>`;
  const p = prepareUrdf(urdf, ['r/meshes/a.stl']);
  assert.equal(p.name, 'r');
  assert.deepEqual(p.meshes, [{ ref: 'package://r/meshes/a.stl', file: 'r/meshes/a.stl', as: 'mesh0_a.stl' }]);
  assert.match(p.urdf, /filename="mesh0_a.stl"/);
  assert.doesNotMatch(p.urdf, /<collision/);
  assert.match(p.warnings.join(), /missing.stl was not uploaded/);
  assert.match(p.warnings.join(), /no collision shapes/);
  assert.match(p.urdf, /fusestatic="false"/);
});

test('prepareUrdf refuses xacro and non-URDF files with a clear message', () => {
  assert.throws(() => prepareUrdf('<robot xmlns:xacro="http://ros.org/wiki/xacro"/>', []), /xacro/);
  assert.throws(() => prepareUrdf('<mujoco/>', []), /not a URDF/);
  assert.throws(() => prepareUrdf('<robot><link></robot>', []), /not valid XML/);
});

test('prepareWorld turns degrees into radians and renames the files it uses', () => {
  const w = prepareWorld(`<mujoco><compiler meshdir="meshes"/><asset><mesh name="m" file="rock.stl"/></asset>
    <worldbody><geom type="box" size="1 1 1" euler="0 90 0"/><body><joint range="-90 90"/><joint type="slide" range="-1 1"/></body></worldbody></mujoco>`, ['w/meshes/rock.stl']);
  assert.deepEqual(w.files, [{ file: 'w/meshes/rock.stl', as: 'world0_rock.stl' }]);
  assert.match(w.xml, /file="world0_rock.stl"/);
  assert.match(w.xml, /euler="0 1.5707963267948966 0"/);
  assert.match(w.xml, /range="-1.5707963267948966 1.5707963267948966"/);
  assert.match(w.xml, /range="-1 1"/);
  assert.doesNotMatch(prepareWorld('<mujoco><compiler angle="radian"/><worldbody><geom size="1" euler="0 1 0"/></worldbody></mujoco>', []).xml, /0\.01745/);
});

test('prepareWorld explains what is wrong with a bad world file', () => {
  assert.throws(() => prepareWorld('<robot/>', []), /must be a MuJoCo .xml file/);
  assert.throws(() => prepareWorld('<mujoco/>', []), /no <worldbody>/);
  assert.throws(() => prepareWorld('<mujoco><asset><mesh file="gone.stl"/></asset><worldbody/></mujoco>', []), /gone.stl, which was not uploaded/);
});

// The whole pipeline through real MuJoCo: URDF -> MJCF -> scene in each world -> simulate.
const mj = await (await import('@mujoco/mujoco')).default();
function compile(urdfText, world, fixed) {
  const p = prepareUrdf(urdfText, []);
  mj.FS.mkdirTree('/t'); mj.FS.writeFile('/t/robot.urdf', p.urdf);
  const m0 = mj.MjModel.from_xml_path('/t/robot.urdf');
  mj.mj_saveLastXML('/t/robot.xml', m0); m0.delete();
  const s = buildScene(new TextDecoder().decode(mj.FS.readFile('/t/robot.xml')), { world, fixed, lift: 0.1 });
  mj.FS.writeFile('/t/scene.xml', s.xml);
  return { ...s, model: mj.MjModel.from_xml_path('/t/scene.xml') };
}

const custom = prepareWorld(read('custom_world.xml'), []);
for (const [file, fixed] of [['arm.urdf', true], ['rover.urdf', false]]) for (const world of [...Object.keys(WORLDS), custom]) {
  test(`${file} runs in the ${world.xml ? 'custom' : world} world (${fixed ? 'fixed' : 'free'} base)`, () => {
    const { model, controls } = compile(read(file), world, fixed), data = new mj.MjData(model);
    assert.equal(model.nu, controls.length);
    assert.ok(controls.length >= 4);
    for (let i = 0; i < model.nu; i++) data.ctrl[i] = controls[i].kind === 'speed' ? 5 : controls[i].max / 2;
    for (let i = 0; i < 1000; i++) mj.mj_step(model, data);    // 2 s
    assert.ok(Array.from(data.qpos).every(Number.isFinite), 'simulation blew up');
    if (fixed) assert.ok(Math.abs(data.qpos[1] - controls[1].max / 2) < 0.1, `shoulder reached ${data.qpos[1]}`);
    else assert.ok(data.qpos[2] > 0 && data.qpos[2] < 0.5, `rover fell or flew: z=${data.qpos[2]}`);
    data.delete(); model.delete();
  });
}

test('the rover drives forward when its wheels spin', () => {
  const { model, controls } = compile(read('rover.urdf'), 'empty', false), data = new mj.MjData(model);
  for (let i = 0; i < model.nu; i++) data.ctrl[i] = controls[i].max / 2;
  for (let i = 0; i < 1500; i++) mj.mj_step(model, data);
  assert.ok(Math.abs(data.qpos[0]) > 0.3, `moved only ${data.qpos[0]} m`);
  data.delete(); model.delete();
});

// ---------------------------------------------------------------- the chat box's tasks
const { parseTask, schedule, targetsAt, rosScript } = await import('../js/task.js');
const armControls = () => compile(read('arm.urdf'), 'empty', true).controls;

test('parseTask reads joints, units, times, groups, wait and home', () => {
  const c = armControls(), d = Math.PI / 180;
  const s = parseTask('shoulder pitch to 30 and elbow to -0.5 rad in 3 s\nwait 1, home; base_yaw to 90 then stop', c);
  assert.deepEqual(s.map(x => x.duration), [3, 1, 2, 2, 0.5]);
  assert.equal(parseTask('home in 1 s', c)[0].duration, 1);
  assert.ok(Math.abs(s[0].targets.shoulder_pitch - 30 * d) < 1e-12);
  assert.equal(s[0].targets.elbow, -0.5);
  assert.deepEqual(s[1].targets, {});
  assert.deepEqual(Object.keys(s[2].targets).sort(), ['base_yaw', 'elbow', 'shoulder_pitch', 'wrist']);
  const rover = compile(read('rover.urdf'), 'empty', false).controls;
  assert.deepEqual(Object.keys(parseTask('wheel to 5', rover)[0].targets).length, 4);
});

test('parseTask explains mistakes instead of guessing', () => {
  const c = armControls();
  assert.throws(() => parseTask('knee to 45', c), /no joint called “knee”.*Joints: base_yaw/);
  assert.throws(() => parseTask('elbow to 200', c), /elbow can only go from -138° to 138°/);
  assert.throws(() => parseTask('dance', c), /don't understand “dance”/);
  assert.throws(() => parseTask('  ', c), /Type a task/);
});

test('schedule and targetsAt ramp in straight lines between steps', () => {
  const c = armControls(), s = schedule(parseTask('elbow to 1 rad in 2 s, wait 1', c), c, c.map(() => 0));
  assert.equal(s.total, 3);
  assert.ok(Math.abs(targetsAt(s, 1)[2] - 0.5) < 1e-12);
  assert.equal(targetsAt(s, 2.5)[2], 1);
  assert.equal(targetsAt(s, 99)[2], 1);
});

test('a task played in MuJoCo ends where the exported plan says', () => {
  const { model, controls } = compile(read('arm.urdf'), 'empty', true), data = new mj.MjData(model);
  const s = schedule(parseTask('shoulder pitch to 40 and elbow to -60 in 2 s, wrist to 90, wait 1', controls), controls, controls.map(c => c.value));
  while (data.time < s.total) { targetsAt(s, data.time).forEach((v, i) => { data.ctrl[i] = v; }); mj.mj_step(model, data); }
  const end = s.points.at(-1).values;
  for (let i = 0; i < 4; i++) assert.ok(Math.abs(data.qpos[i] - end[i]) < 0.03, `${controls[i].name}: ${data.qpos[i]} vs ${end[i]}`);
  data.delete(); model.delete();
});

test('rosScript holds the same waypoints and always stops the wheels', () => {
  const rover = compile(read('rover.urdf'), 'empty', false).controls;
  const py = rosScript(schedule(parseTask('wheel to 5 in 1 s, wait 2, stop', rover), rover, rover.map(() => 0)), rover, 'simple_rover', 'wheel to 5 in 1 s, wait 2, stop');
  assert.match(py, /VELOCITY_JOINTS = \["wheel_fl_joint","wheel_fr_joint","wheel_rl_joint","wheel_rr_joint"\]/);
  assert.match(py, /\(1, \[5, 5, 5, 5\]\)/);
  assert.match(py, /\(3.5, \[0, 0, 0, 0\]\)/);
  assert.match(py, /always stop the wheels/);
  const arm = armControls();
  assert.match(rosScript(schedule(parseTask('elbow to 1 rad', arm), arm, arm.map(() => 0)), arm, 'simple_arm', 'x'), /\(2, \[0, 0, 1, 0\]\)/);
});
