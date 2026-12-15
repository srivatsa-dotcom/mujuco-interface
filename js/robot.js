// Pure steps that turn an uploaded URDF into a MuJoCo scene. No browser APIs except DOMParser
// (the tests provide it with @xmldom/xmldom), so everything here runs under `node --test`.

export function parseXml(text, what = 'file') {
  let err = null;
  // errorHandler is for xmldom in the tests; browsers ignore it and add a <parsererror> element instead
  const d = new DOMParser({ errorHandler: msg => { err = err || msg; } }).parseFromString(String(text).replace(/^[\uFEFF\s]+/, ''), 'application/xml');
  const pe = d.getElementsByTagName('parsererror')[0];
  if (pe || err || !d.documentElement) throw new Error(`This ${what} is not valid XML: ${String(pe ? (pe.querySelector && pe.querySelector('div') || pe).textContent : err).trim().split('\n')[0]}`);
  return d;
}
const els = (e, tag) => Array.from(e.getElementsByTagName(tag));
const kids = (e, tag) => { const o = []; for (let c = e.firstChild; c; c = c.nextSibling) if (c.nodeType === 1 && (!tag || c.tagName === tag)) o.push(c); return o; };
export const serialize = d => new XMLSerializer().serializeToString(d);

// The uploaded file a URDF mesh path points to: the longest matching path ending, so
// package://my_robot/meshes/base.stl finds my_robot/meshes/base.stl, meshes/base.stl or base.stl.
export function findFile(ref, paths) {
  const parts = ref.replace(/^[a-z]+:\/\//i, '').replace(/\\/g, '/').split('/').filter(Boolean);
  for (let k = parts.length; k >= 1; k--) {
    const suf = '/' + parts.slice(-k).join('/').toLowerCase();
    const hit = paths.find(p => ('/' + p.toLowerCase()).endsWith(suf));
    if (hit) return hit;
  }
  return null;
}

// MuJoCo reads binary STL and OBJ. Anything else (DAE, ASCII STL) is converted to OBJ in the browser first.
export const meshFormat = (path, bytes) => {
  const ext = path.split('.').pop().toLowerCase();
  if (ext === 'stl') return bytes && bytes.byteLength >= 84 && 84 + 50 * new DataView(bytes.buffer, bytes.byteOffset).getUint32(80, true) === bytes.byteLength ? 'ok' : 'convert';
  if (ext === 'obj') return 'ok';
  if (ext === 'dae') return 'convert';
  return 'unsupported';
};

// URDF text + the uploaded file paths -> the URDF MuJoCo will load, and the mesh files it needs.
// Meshes are renamed to flat, unique names because MuJoCo does not understand package:// paths.
export function prepareUrdf(text, paths) {
  if (/<xacro:|xmlns:xacro/.test(text)) throw new Error('This is a xacro file. Turn it into a URDF first: xacro robot.urdf.xacro > robot.urdf');
  const doc = parseXml(text, 'URDF'), robot = doc.documentElement;
  if (robot.tagName !== 'robot') throw new Error(`This is not a URDF file (its root is <${robot.tagName}>, not <robot>)`);
  const warnings = [], meshes = [], byRef = new Map();
  for (const m of els(robot, 'mesh')) {
    const ref = m.getAttribute('filename') || '', part = m.parentNode && m.parentNode.parentNode;   // <visual|collision><geometry><mesh>
    let mesh = byRef.get(ref);
    if (!mesh) {
      const file = findFile(ref, paths), ext = (file || ref).split('.').pop().toLowerCase();
      mesh = file && ['stl', 'obj', 'dae'].includes(ext) ? { ref, file, as: `mesh${meshes.length}_${file.split('/').pop().replace(/[^\w.-]/g, '_').replace(/\.\w+$/, '')}.${ext === 'stl' ? 'stl' : 'obj'}` } : null;
      if (mesh) meshes.push(mesh);
      else warnings.push(file ? `${ref}: MuJoCo can't read .${ext} meshes, so this shape was left out.` : `${ref} was not uploaded, so this shape was left out. Add the robot's mesh files or its package folder.`);
      byRef.set(ref, mesh);
    }
    if (mesh) m.setAttribute('filename', mesh.as);
    else if (part && part.parentNode) part.parentNode.removeChild(part);
  }
  if (!els(robot, 'collision').length) warnings.push('This robot has no collision shapes, so nothing stops it falling through the floor. Use “Fixed base”.');
  // keep visual shapes, keep the root link as its own body, and give massless links a tiny mass so they load
  let mj = kids(robot, 'mujoco')[0];
  if (!mj) { mj = doc.createElement('mujoco'); robot.insertBefore(mj, robot.firstChild); }
  let comp = kids(mj, 'compiler')[0];
  if (!comp) { comp = doc.createElement('compiler'); mj.appendChild(comp); }
  for (const [k, v] of Object.entries({ discardvisual: 'false', fusestatic: 'false', balanceinertia: 'true', boundmass: '0.001', boundinertia: '0.000001', strippath: 'false' })) comp.setAttribute(k, v);
  return { urdf: serialize(doc), name: robot.getAttribute('name') || 'robot', meshes, warnings };
}

// A custom world: a MuJoCo .xml file the user uploads, with any mesh or texture files it uses.
// Returns the world with file references renamed to flat names (like the robot's meshes) and angles in radians,
// so buildScene can merge it into the robot's scene.
export function prepareWorld(text, paths) {
  const doc = parseXml(text, 'world file'), root = doc.documentElement;
  if (root.tagName !== 'mujoco') throw new Error(`A custom world must be a MuJoCo .xml file (its root is <${root.tagName}>, not <mujoco>). See examples/custom_world.xml.`);
  if (!kids(root, 'worldbody').length) throw new Error('This world file has no <worldbody>, so there is nothing to add.');
  const comp = kids(root, 'compiler')[0], get = k => comp && comp.getAttribute(k) || '';
  // the robot's scene uses radians; MuJoCo files default to degrees
  // shortcut: converts euler, axisangle and hinge ranges only; eulerseq other than xyz is not handled
  if (get('angle') !== 'radian') {
    const rad = v => v.trim().split(/\s+/).map(Number);
    for (const e of els(root, '*')) {
      if (e.hasAttribute('euler')) e.setAttribute('euler', rad(e.getAttribute('euler')).map(x => x * Math.PI / 180).join(' '));
      if (e.hasAttribute('axisangle')) { const a = rad(e.getAttribute('axisangle')); a[3] *= Math.PI / 180; e.setAttribute('axisangle', a.join(' ')); }
      if (e.tagName === 'joint' && e.hasAttribute('range') && (e.getAttribute('type') || 'hinge') === 'hinge') e.setAttribute('range', rad(e.getAttribute('range')).map(x => x * Math.PI / 180).join(' '));
    }
  }
  const files = [], dirFor = { mesh: get('meshdir'), skin: get('meshdir'), texture: get('texturedir'), hfield: get('assetdir') };
  for (const e of els(root, '*')) {
    if (!e.hasAttribute('file') || !(e.tagName in dirFor)) continue;
    const dir = dirFor[e.tagName] || get('assetdir'), ref = (dir ? dir.replace(/\/?$/, '/') : '') + e.getAttribute('file'), file = findFile(ref, paths);
    if (!file) throw new Error(`The world uses ${ref}, which was not uploaded. Choose it together with the world file, or upload a .zip of the world folder.`);
    const ext = file.split('.').pop().toLowerCase(), base = file.split('/').pop().replace(/[^\w.-]/g, '_').replace(/\.\w+$/, '');
    const as = `world${files.length}_${base}.${ext === 'dae' ? 'obj' : ext}`;
    files.push({ file, as });
    e.setAttribute('file', as);
  }
  return { xml: serialize(doc), files };
}

// ---------------------------------------------------------------- worlds the robot can be put in
// MJCF fragments for the worldbody. The robot stands at the origin, facing +x. Orientations are quaternions
// so the robot's compiler settings (angle units) don't matter.
const FLOOR = `<light name="sun" type="directional" pos="0 0 5" dir="-0.3 0.2 -1" diffuse="0.8 0.8 0.8"/>
<geom name="floor" type="plane" size="0 0 0.05" rgba="0.08 0.13 0.26 1"/>`;
const wall = (n, x, y, sx, sy) => `<geom name="${n}" type="box" pos="${x} ${y} 0.5" size="${sx} ${sy} 0.5" rgba="0.72 0.74 0.77 1"/>`;
const free = (n, pos, geom) => `<body name="${n}" pos="${pos}"><freejoint/>${geom}</body>`;
export const WORLDS = {
  empty: { label: 'Empty floor', xml: FLOOR },
  room: { label: 'Room', xml: FLOOR + wall('wall_n', 0, 2.5, 2.55, 0.05) + wall('wall_s', 0, -2.5, 2.55, 0.05) + wall('wall_e', 2.5, 0, 0.05, 2.45) + wall('wall_w', -2.5, 0, 0.05, 2.45) },
  table: {
    label: 'Table with objects',
    xml: FLOOR + `<body name="table" pos="0.6 0 0">
<geom name="table_top" type="box" pos="0 0 0.4" size="0.3 0.45 0.02" rgba="0.62 0.47 0.32 1"/>
<geom type="cylinder" pos="0.26 0.41 0.19" size="0.02 0.19" rgba="0.3 0.3 0.3 1"/><geom type="cylinder" pos="-0.26 0.41 0.19" size="0.02 0.19" rgba="0.3 0.3 0.3 1"/>
<geom type="cylinder" pos="0.26 -0.41 0.19" size="0.02 0.19" rgba="0.3 0.3 0.3 1"/><geom type="cylinder" pos="-0.26 -0.41 0.19" size="0.02 0.19" rgba="0.3 0.3 0.3 1"/></body>` +
      free('cube', '0.5 0.15 0.45', '<geom type="box" size="0.025 0.025 0.025" mass="0.1" rgba="0.89 0.27 0.2 1"/>') +
      free('ball', '0.6 -0.1 0.45', '<geom type="sphere" size="0.03" mass="0.05" rgba="0.2 0.6 0.35 1"/>') +
      free('can', '0.7 0.05 0.47', '<geom type="cylinder" size="0.03 0.05" mass="0.1" rgba="0.2 0.4 0.85 1"/>'),
  },
  obstacles: {
    label: 'Ramp and obstacles',
    xml: FLOOR + `<geom name="ramp" type="box" pos="2 0 0.12" quat="0.9962 0 -0.0872 0" size="1 0.6 0.02" rgba="0.85 0.6 0.25 1"/>` +
      `<geom name="block_1" type="box" pos="1 1 0.1" size="0.1 0.1 0.1" rgba="0.72 0.74 0.77 1"/><geom name="block_2" type="box" pos="1.2 -1 0.15" size="0.15 0.15 0.15" rgba="0.72 0.74 0.77 1"/>` +
      `<geom name="pillar" type="cylinder" pos="-1 0.8 0.3" size="0.1 0.3" rgba="0.72 0.74 0.77 1"/>` +
      free('ball', '1 0 0.1', '<geom type="sphere" size="0.1" mass="0.3" rgba="0.89 0.27 0.2 1"/>'),
  },
};

// ---------------------------------------------------------------- robot MJCF + world -> the scene to simulate
// robotXml is what MuJoCo saved after loading the URDF. Adds the world, a free joint (if the base may move),
// gravity compensation (if fixed, like a real arm's controller) and one actuator per joint for the sliders.
// pd: { jointName: [kp, kd] } for a trained policy: plain PD position actuators with exactly these gains and no
// gravity compensation, as on a real robot (mjpipe/scene.py builds the same scene for training).
export function buildScene(robotXml, { world = 'empty', fixed = true, lift = 0, pd = null } = {}) {
  const doc = parseXml(robotXml, 'scene'), root = doc.documentElement, wb = kids(root, 'worldbody')[0];
  const robotBodies = kids(wb, 'body'), mass = b => { const i = kids(b, 'inertial')[0]; return (i ? Number(i.getAttribute('mass')) || 0 : 0) + kids(b, 'body').reduce((s, c) => s + mass(c), 0); };
  const total = robotBodies.reduce((s, b) => s + mass(b), 0);
  for (const b of robotBodies) {
    const p = (b.getAttribute('pos') || '0 0 0').split(/\s+/).map(Number);
    b.setAttribute('pos', `${p[0]} ${p[1]} ${p[2] + lift}`);
    if (!fixed) b.insertBefore(doc.createElement('freejoint'), b.firstChild);
    if (fixed && !pd) for (const x of [b, ...els(b, 'body')]) x.setAttribute('gravcomp', '1');
  }
  let opt = kids(root, 'option')[0];
  if (!opt) { opt = doc.createElement('option'); root.insertBefore(opt, wb); }
  if (typeof world === 'object') mergeWorld(doc, parseXml(world.xml, 'world file').documentElement, opt);
  else {
    const frag = parseXml(`<w>${(WORLDS[world] || WORLDS.empty).xml}</w>`).documentElement;
    for (const c of kids(frag)) wb.appendChild(doc.importNode(c, true));   // after the robot, so its joints come first in qpos
  }
  opt.setAttribute('integrator', 'implicitfast');           // stable with stiff actuators on light links
  // MuJoCo skips parent-child contacts only; a link with no collision shape between two bodies (shin -> ankle -> foot)
  // would let the shin hit its own foot, so skip body-grandparent contacts there too (as mjpipe/scene.py)
  const collides = b => kids(b, 'geom').some(g => g.getAttribute('contype') !== '0' || g.getAttribute('conaffinity') !== '0');
  const pairs = [], walk = (b, parent, grand) => {
    if (grand && !collides(parent) && grand.getAttribute('name') && b.getAttribute('name')) pairs.push([grand.getAttribute('name'), b.getAttribute('name')]);
    for (const c of kids(b, 'body')) walk(c, b, parent);
  };
  for (const b of robotBodies) walk(b, null, null);
  if (pairs.length) {
    let contact = kids(root, 'contact')[0];
    if (!contact) contact = root.appendChild(doc.createElement('contact'));
    for (const [g, b] of pairs) { const e = doc.createElement('exclude'); e.setAttribute('body1', g); e.setAttribute('body2', b); contact.appendChild(e); }
  }
  const controls = [], act = doc.createElement('actuator');
  for (const b of robotBodies) for (const j of els(b, 'joint')) {
    const type = j.getAttribute('type') || 'hinge', name = j.getAttribute('name');
    if (!name || (type !== 'hinge' && type !== 'slide')) continue;
    const body = j.parentNode, m = Math.max(.05, mass(body)), range = j.getAttribute('range');
    let a;
    if (pd) {
      if (!pd[name]) continue;
      a = doc.createElement('position'); a.setAttribute('kp', String(pd[name][0])); a.setAttribute('kv', String(pd[name][1]));
      const [lo, hi] = range ? range.split(/\s+/).map(Number) : [-1e6, 1e6];
      if (range) a.setAttribute('ctrlrange', range);
      controls.push({ name, kind: type === 'hinge' ? 'angle' : 'position', min: lo, max: hi, value: Math.min(hi, Math.max(lo, 0)) });
    } else if (range) {                                            // a limited joint: the slider sets its target position
      const [lo, hi] = range.split(/\s+/).map(Number);
      a = doc.createElement('position'); a.setAttribute('kp', String(+(Math.min(2000, 100 * m)).toFixed(3))); a.setAttribute('dampratio', '1');
      a.setAttribute('ctrlrange', `${lo} ${hi}`);
      controls.push({ name, kind: type === 'hinge' ? 'angle' : 'position', min: lo, max: hi, value: Math.min(hi, Math.max(lo, 0)) });
    } else {                                                // a continuous joint (a wheel): the slider sets its speed
      const vmax = type === 'hinge' ? 10 : 1;
      a = doc.createElement('velocity'); a.setAttribute('kv', String(+Math.max(.05, .5 * total).toFixed(3)));
      a.setAttribute('ctrlrange', `${-vmax} ${vmax}`);
      controls.push({ name, kind: 'speed', min: -vmax, max: vmax, value: 0 });
    }
    a.setAttribute('name', name); a.setAttribute('joint', name); act.appendChild(a);
  }
  const old = kids(root, 'actuator')[0];
  if (old) root.replaceChild(act, old); else if (controls.length) root.appendChild(act);
  return { xml: serialize(doc), controls, mass: total };
}

// Add a prepared custom world (see prepareWorld) to the scene: its assets, its settings and its bodies.
// Its default settings go in their own class, applied through a <frame>, so they don't change the robot.
function mergeWorld(doc, w, opt) {
  const root = doc.documentElement, wb = kids(root, 'worldbody')[0];
  const section = tag => kids(root, tag)[0] || root.insertBefore(doc.createElement(tag), wb);
  for (const a of kids(w, 'asset')) for (const c of kids(a)) section('asset').appendChild(doc.importNode(c, true));
  for (const o of kids(w, 'option')) for (let i = 0; i < o.attributes.length; i++) if (o.attributes[i].name !== 'integrator') opt.setAttribute(o.attributes[i].name, o.attributes[i].value);
  let holder = wb;
  const defs = kids(w, 'default');
  if (defs.length) {
    const cls = doc.createElement('default');
    cls.setAttribute('class', 'custom_world');
    for (const d of defs) for (const c of kids(d)) cls.appendChild(doc.importNode(c, true));
    section('default').appendChild(cls);
    holder = wb.appendChild(doc.createElement('frame'));
    holder.setAttribute('childclass', 'custom_world');
  }
  for (const b of kids(w, 'worldbody')) for (const c of kids(b)) holder.appendChild(doc.importNode(c, true));
}
