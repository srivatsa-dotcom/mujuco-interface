import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { DOMParser } from '@xmldom/xmldom';
globalThis.DOMParser = DOMParser;
const SDF = await import('../js/sdf_adapter.js');
const MJ = await import('../js/mjcf_adapter.js');
const X = await import('../js/xml.js');

const ex = f => readFileSync(new URL('../examples/' + f, import.meta.url), 'utf8');
const worlds = readdirSync(new URL('../examples/', import.meta.url)).filter(f => f.endsWith('.world'));
const mjcfs = readdirSync(new URL('../examples/', import.meta.url)).filter(f => f.endsWith('.xml'));

// scenes equal up to float noise; a quaternion and its negative are the same rotation; generated names don't count
function near(a, b, path = '') {
  if (Array.isArray(a) && a.length === 4 && /quat$/.test(path) && a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0) b = b.map(x => -x);
  if (typeof a === 'number') return assert.ok(Math.abs(a - b) < 1e-5, `${path}: ${a} != ${b}`);
  if (a === null || typeof a !== 'object') return assert.equal(a, b, path);
  for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) {
    if (k === 'warnings' || (k === 'name' && (!a[k] || !b[k]))) continue;
    near(a[k], b[k], `${path}.${k}`);
  }
}
const noGeomNames = s => ({ ...s, bodies: s.bodies.map(b => ({ ...b, geoms: b.geoms.map(g => ({ ...g, name: '' })) })) });
const sdf2sdf = t => SDF.toScene(SDF.fromScene(SDF.toScene(t)).text);
const mj2mj = t => MJ.toScene(MJ.fromScene(MJ.toScene(t)).text);

for (const f of worlds) {
  test(`SDF round trip: ${f}`, () => near(SDF.toScene(ex(f)), sdf2sdf(ex(f))));
  test(`SDF -> MJCF -> SDF keeps the scene: ${f}`, () => {
    const s = SDF.toScene(ex(f)), m = MJ.fromScene(s);
    // MJCF geom names are global, so repeated SDF names ("visual") are renamed, with a warning
    for (const w of m.warnings) assert.match(w, /was renamed .* \(MJCF geom names must be unique\)/);
    near(noGeomNames(s), noGeomNames(SDF.toScene(SDF.fromScene(MJ.toScene(m.text)).text)));
  });
}
for (const f of mjcfs) {
  test(`MJCF round trip: ${f}`, () => near(MJ.toScene(ex(f)), mj2mj(ex(f))));
  test(`MJCF -> SDF -> MJCF keeps the scene: ${f}`, () => {
    const s = MJ.toScene(ex(f));
    near(s, MJ.toScene(MJ.fromScene(SDF.toScene(SDF.fromScene(s).text)).text));
  });
}

test('converting lists what was left out instead of dropping it silently', () => {
  const w = SDF.toScene(ex('empty_room.world')).warnings.join('\n');
  assert.match(w, /<physics name="default_physics"> in the world was not converted/);
  assert.match(w, /<plugin name="gz::sim::systems::Physics"> in the world/);
  const s = SDF.toScene(`<sdf version="1.6"><world name="w"><include><uri>model://robot</uri></include>
    <model name="m"><joint name="j" type="revolute"/><link name="l"><sensor name="cam" type="camera"/>
    <visual name="v"><geometry><mesh><uri>model://m/a.dae</uri></mesh></geometry></visual></link></model></world></sdf>`);
  assert.deepEqual(s.warnings.sort(), ['<include> of model://robot was not converted (included model files are not read by the converter)', '<joint name="j"> in model "m" was not converted', '<sensor name="cam"> in link "m" was not converted',
    'mesh geometry (model://m/a.dae) in visual "v" of link "m" was not converted']);
  const m = MJ.toScene(`<mujoco><worldbody><body name="arm"><joint name="hinge"/><geom type="mesh" mesh="x"/></body></worldbody>
    <actuator><motor joint="hinge"/></actuator></mujoco>`);
  assert.deepEqual(m.warnings, ['<joint name="hinge"> in body "arm" was not converted', 'mesh geom in body "arm" was not converted', '<actuator> in the model was not converted']);
});

test('MJCF sizes are halved/doubled correctly and defaults apply', () => {
  const s = MJ.toScene(ex('table_objects.xml'));
  const table = s.bodies.find(b => b.name === 'table'), leg = table.geoms.find(g => g.name === 'leg1');
  assert.deepEqual([leg.type, leg.size, leg.friction], ['cylinder', [.03, .72], .8]);
  assert.deepEqual(table.geoms.find(g => g.name === 'top').size, [1.2, .8, .04]);
  const box = s.bodies.find(b => b.name === 'red_box');
  assert.equal(box.static, false); assert.equal(box.mass, .5);
  near(box.quat, X.rpyToQuat([0, 0, 23 * Math.PI / 180]), 'quat');   // euler is in degrees unless compiler angle="radian"
  assert.ok(table.static);
});

test('MJCF fromto capsule becomes pos + orientation + length', () => {
  const g = MJ.toScene(ex('ramp.xml')).bodies.find(b => b.name === 'roller').geoms[0];
  near(g.size, [.06, .6]); near(g.pos, [0, 0, 0]);
  near(X.qrot(g.quat, [0, 0, 1]).map(Math.abs), [0, 1, 0]);
});

test('MJCF orientation forms agree', () => {
  const body = a => MJ.toScene(`<mujoco><worldbody><body name="b" ${a}><geom size="1"/></body></worldbody></mujoco>`).bodies[0].quat;
  const want = X.qaxis([0, 0, 1], Math.PI / 2);
  near(body('euler="0 0 90"'), want, 'quat');
  near(body('axisangle="0 0 1 90"'), want, 'quat');
  near(body('xyaxes="0 1 0 -1 0 0"'), want, 'quat');
  near(body('quat="0.7071068 0 0 0.7071068"'), want, 'quat');
  near(MJ.toScene(`<mujoco><compiler angle="radian" eulerseq="XYZ"/><worldbody><body name="b" euler="0.3 0.2 0.1"><geom size="1"/></body></worldbody></mujoco>`).bodies[0].quat,
    X.rpyToQuat([.3, .2, .1]), 'quat');           // fixed-axis XYZ is SDF's roll-pitch-yaw
});

test('rpy <-> quaternion round trip', () => {
  for (const r of [[0, 0, 0], [.1, .2, .3], [-1, .5, 2.5], [3, -1.2, -3]]) near(X.quatToRpy(X.rpyToQuat(r)), r);
});

test('editing MJCF in place: pose, size, colour', () => {
  const doc = X.parseXml(ex('ramp.xml'));
  const ents = MJ.entities(doc, null, []);
  const roller = ents.find(e => e.name === 'roller');
  MJ.writePose(doc, roller.el, [1, 2, 3, 0, 0, Math.PI / 2]);
  assert.equal(roller.el.getAttribute('pos'), '1 2 3');
  near(X.quatToRpy(X.nums(roller.el.getAttribute('quat'), 4)), [0, 0, Math.PI / 2]);
  const cap = roller.children[0].el;
  MJ.setGeom(doc, cap, { length: 1 });            // fromto is replaced by pos/quat/size so the length can change
  assert.equal(cap.hasAttribute('fromto'), false);
  assert.equal(cap.getAttribute('size'), '0.06 0.5');
  MJ.setColor(cap, [1, 0, 0, 2]);
  assert.equal(cap.getAttribute('rgba'), '1 0 0 1');
  const again = MJ.entities(doc, null, []).find(e => e.name === 'roller');
  near(again.pose, [1, 2, 3, 0, 0, Math.PI / 2]);
  near(again.children[0].geom.length, 1);
  assert.throws(() => MJ.setGeom(doc, cap, { radius: -1 }), /greater than 0/);
  // the bodies keep their MuJoCo ids so the physics preview can move them
  assert.deepEqual(ents.filter(e => e.bodyId).map(e => e.bodyId), [1, 2]);
});

test('unknown files are refused clearly', () => {
  assert.throws(() => SDF.toScene('<robot name="r"/>'), /Not an SDF file/);
  assert.throws(() => MJ.toScene('<sdf/>'), /Not an MJCF file/);
  assert.throws(() => X.parseXml('<mujoco><worldbody></mujoco>'));
  assert.equal(X.detectFormat(X.parseXml('<mujoco/>')), 'mjcf');
  assert.equal(X.detectFormat(X.parseXml('<sdf/>')), 'sdf');
  assert.equal(X.detectFormat(X.parseXml('<robot/>')), null);
});
