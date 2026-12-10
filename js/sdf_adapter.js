// SDF (Gazebo) <-> neutral scene, for converting between formats.
// The editor does not use this to edit SDF: it edits the XML in place, so nothing it doesn't understand is lost.
//
// The neutral scene (plain JSON, shared with mjcf_adapter.js):
//   { name, gravity: [3] | null,
//     lights: [{ name, type: 'directional'|'point'|'spot', pos, dir, diffuse: [3], castShadows }],
//     bodies: [{ name, pos, quat, static, mass, com, inertia: [ixx, iyy, izz] | null, geoms: [geom] }],
//     warnings: [string] }                         // what could not be converted
//   geom: { name, type: 'box'|'sphere'|'cylinder'|'capsule'|'ellipsoid'|'plane', size, pos, quat, rgba: [4],
//           friction: number | null, collide, visible }
//   size is in SDF terms: box [x, y, z] full lengths, sphere [r], cylinder/capsule [r, length], ellipsoid [rx, ry, rz],
//   plane [x, y]. Body poses are in the world frame, geom poses in the body frame. Quaternions are [w, x, y, z].
import { parseXml, els, el, txt, nums, fmt, fmtList, xmlEsc, QI, compose, pose6ToPQ, pqToPose6, qrot, qmul, quatZto, qnorm } from './xml.js';

const D2R = Math.PI / 180;
const ID = () => ({ pos: [0, 0, 0], quat: [...QI] });

function readPose(e) {
  const p = el(e, 'pose');
  if (!p || !p.textContent.trim()) return ID();
  const v = nums(p.textContent, 0, []);
  if (p.getAttribute('rotation_format') === 'quat_xyzw' && v.length >= 7) return { pos: v.slice(0, 3), quat: qnorm([v[6], v[3], v[4], v[5]]) };
  const s = [...v, 0, 0, 0, 0, 0, 0].slice(0, 6);
  if (/^(true|1)$/i.test(p.getAttribute('degrees') || '')) for (let i = 3; i < 6; i++) s[i] *= D2R;
  return pose6ToPQ(s);
}
const what = (e, where) => `<${e.tagName}${e.getAttribute('name') ? ` name="${e.getAttribute('name')}"` : ''}> in ${where} was not converted`;

function geometry(e, where, W) {
  const g = el(e, 'geometry'), s = g && els(g)[0];
  if (!s) return null;
  const t = s.tagName, n = (k, d) => Number(txt(s, k, d));
  if (t === 'box') return { type: t, size: nums(txt(s, 'size'), 3, [1, 1, 1]) };
  if (t === 'sphere') return { type: t, size: [n('radius', .5)] };
  if (t === 'cylinder' || t === 'capsule') return { type: t, size: [n('radius', .5), n('length', 1)] };
  if (t === 'ellipsoid') return { type: t, size: nums(txt(s, 'radii'), 3, [1, 1, 1]) };
  if (t === 'plane') return { type: t, size: nums(txt(s, 'size'), 2, [1, 1]), normal: nums(txt(s, 'normal'), 3, [0, 0, 1]) };
  W.push(`${t} geometry${t === 'mesh' ? ` (${txt(s, 'uri', '')})` : ''} in ${where} was not converted`);
  return null;
}
function rgbaOf(v, where, W) {
  const m = el(v, 'material'); if (!m) return null;
  const c = nums(txt(m, 'diffuse'), 3, null) ? nums(txt(m, 'diffuse')) : nums(txt(m, 'ambient'), 3, null);
  if (c) return [...c, 1].slice(0, 4);
  if (el(m, 'script')) W.push(`material script "${txt(el(m, 'script'), 'name', '')}" in ${where} was not converted (grey is used)`);
  return null;
}
const same = (a, b) => a.type === b.type && a.size.every((x, i) => Math.abs(x - b.size[i]) < 1e-9) &&
  a.pos.every((x, i) => Math.abs(x - b.pos[i]) < 1e-9) && a.quat.every((x, i) => Math.abs(x - b.quat[i]) < 1e-9);

function addModel(m, parent, prefix, inheritStatic, sc) {
  const W = sc.warnings, name = (prefix ? prefix + '_' : '') + (m.getAttribute('name') || 'model');
  const X = compose(parent, readPose(m)), isStatic = inheritStatic || /^(true|1)$/i.test(txt(m, 'static', 'false'));
  const links = els(m, 'link');
  for (const c of els(m)) {
    if (c.tagName === 'model') addModel(c, X, name, isStatic, sc);
    else if (!['link', 'pose', 'static'].includes(c.tagName)) W.push(what(c, `model "${name}"`));
  }
  for (const l of links) {
    const lname = links.length === 1 ? name : `${name}_${l.getAttribute('name') || 'link'}`, where = `link "${lname}"`;
    const body = { name: lname, ...compose(X, readPose(l)), static: isStatic, mass: null, com: [0, 0, 0], inertia: null, geoms: [] };
    for (const c of els(l)) if (!['visual', 'collision', 'inertial', 'pose'].includes(c.tagName)) W.push(what(c, where));
    const inl = el(l, 'inertial');
    if (inl) {
      body.mass = Number(txt(inl, 'mass', 1));
      const it = el(inl, 'inertia'), g = (k, d) => Number(txt(it, k, d));
      body.inertia = [g('ixx', 1), g('iyy', 1), g('izz', 1)];
      if (it && ['ixy', 'ixz', 'iyz'].some(k => g(k, 0) !== 0)) W.push(`off-diagonal inertia in ${where} was not converted`);
      const ip = readPose(inl); body.com = ip.pos;
      if (Math.abs(ip.quat[0]) < 1 - 1e-9) W.push(`rotated inertial frame in ${where} was not converted`);
    }
    const part = (e, kind) => {
      for (const c of els(e)) if (c.tagName === 'plugin') W.push(what(c, `${kind} "${e.getAttribute('name') || ''}" of ${where}`));
      const g = geometry(e, `${kind} "${e.getAttribute('name') || ''}" of ${where}`, W); if (!g) return null;
      const p = readPose(e);
      if (g.type === 'plane') { p.quat = qnorm(qmul(p.quat, quatZto(g.normal))); delete g.normal; }
      return { name: e.getAttribute('name') || '', ...g, ...p };
    };
    const cols = els(l, 'collision').map(c => {
      const g = part(c, 'collision'); if (!g) return null;
      const mu = txt(el(el(el(c, 'surface'), 'friction'), 'ode'), 'mu');
      return { ...g, friction: mu == null ? null : Number(mu) };
    }).filter(Boolean);
    for (const v of els(l, 'visual')) {
      const g = part(v, 'visual'); if (!g) continue;
      const rgba = rgbaOf(v, `visual "${g.name}" of ${where}`, W) || [.5, .5, .5, 1];
      const i = cols.findIndex(c => same(c, g));
      const c = i >= 0 ? cols.splice(i, 1)[0] : null;
      body.geoms.push({ ...g, rgba, friction: c ? c.friction : null, collide: !!c, visible: true });
    }
    for (const c of cols) body.geoms.push({ ...c, rgba: [.5, .5, .5, 1], collide: true, visible: false });
    sc.bodies.push(body);
  }
}
function light(e) {
  const p = readPose(e), dir = qrot(p.quat, nums(txt(e, 'direction'), 3, [0, 0, -1])), n = Math.hypot(...dir) || 1;
  return { name: e.getAttribute('name') || 'light', type: e.getAttribute('type') || 'point', pos: p.pos,
    dir: dir.map(x => x / n), diffuse: nums(txt(e, 'diffuse'), 3, [1, 1, 1]), castShadows: /^(true|1)$/i.test(txt(e, 'cast_shadows', 'false')) };
}

export function toScene(text) {
  const root = parseXml(text).documentElement;
  if (root.tagName !== 'sdf' && root.tagName !== 'world') throw new Error(`Not an SDF file (root is <${root.tagName}>)`);
  const world = root.tagName === 'world' ? root : el(root, 'world') || root;
  const sc = { name: world.getAttribute('name') || 'world', gravity: null, lights: [], bodies: [], warnings: [] };
  for (const c of els(world)) {
    const t = c.tagName;
    if (t === 'model') addModel(c, ID(), '', false, sc);
    else if (t === 'light') sc.lights.push(light(c));
    else if (t === 'gravity') sc.gravity = nums(c.textContent, 3, null);
    else if (t === 'include') {
      const uri = txt(c, 'uri', ''), p = readPose(c), low = uri.toLowerCase();
      if (low.includes('ground') && low.includes('plane'))
        sc.bodies.push({ name: txt(c, 'name', 'ground_plane'), ...p, static: true, mass: null, com: [0, 0, 0], inertia: null,
          geoms: [{ name: 'ground', type: 'plane', size: [100, 100], ...ID(), rgba: [.8, .8, .8, 1], friction: null, collide: true, visible: true }] });
      else if (/sun\/?$/.test(low))
        sc.lights.push({ name: txt(c, 'name', 'sun'), type: 'directional', pos: el(c, 'pose') ? p.pos : [0, 0, 10],
          dir: qrot(p.quat, [-.5, .1, -.9].map(x => x / Math.hypot(.5, .1, .9))), diffuse: [.8, .8, .8], castShadows: true });
      else sc.warnings.push(`<include> of ${uri} was not converted (included model files are not read by the converter)`);
    } else sc.warnings.push(what(c, 'the world'));
  }
  return sc;
}

// ---------------------------------------------------------------- scene -> SDF text
const GEOM = {
  box: s => `<box><size>${fmtList(s)}</size></box>`,
  sphere: s => `<sphere><radius>${fmt(s[0])}</radius></sphere>`,
  cylinder: s => `<cylinder><radius>${fmt(s[0])}</radius><length>${fmt(s[1])}</length></cylinder>`,
  capsule: s => `<capsule><radius>${fmt(s[0])}</radius><length>${fmt(s[1])}</length></capsule>`,
  ellipsoid: s => `<ellipsoid><radii>${fmtList(s)}</radii></ellipsoid>`,
  plane: s => `<plane><normal>0 0 1</normal><size>${fmtList(s)}</size></plane>`,
};
const poseXml = pq => `<pose>${fmtList(pqToPose6(pq))}</pose>`;
export function uniq(used, base) { let n = base, i = 1; while (used.has(n)) n = `${base}_${i++}`; used.add(n); return n; }

export function fromScene(sc) {
  const W = [], names = new Set();
  // capsule and ellipsoid need SDF 1.8 (Gazebo Fortress or newer); everything else stays 1.6 for Gazebo Classic too
  const ver = sc.bodies.some(b => b.geoms.some(g => g.type === 'capsule' || g.type === 'ellipsoid')) ? '1.8' : '1.6';
  const L = [`<?xml version="1.0" ?>`, `<sdf version="${ver}">`, `  <world name="${xmlEsc(sc.name || 'world')}">`];
  if (sc.gravity) L.push(`    <gravity>${fmtList(sc.gravity)}</gravity>`);
  for (const l of sc.lights) {
    L.push(`    <light name="${xmlEsc(uniq(names, l.name || 'light'))}" type="${l.type}">`,
      `      <cast_shadows>${l.castShadows ? 'true' : 'false'}</cast_shadows>`,
      `      <pose>${fmtList([...l.pos, 0, 0, 0])}</pose>`,
      `      <diffuse>${fmtList([...l.diffuse, 1])}</diffuse>`);
    if (l.type !== 'point') L.push(`      <direction>${fmtList(l.dir)}</direction>`);
    L.push(`    </light>`);
  }
  for (const b of sc.bodies) {
    L.push(`    <model name="${xmlEsc(uniq(names, b.name || 'model'))}">`, `      <static>${b.static ? 'true' : 'false'}</static>`,
      `      ${poseXml(b)}`, `      <link name="link">`);
    if (b.mass != null && b.mass > 0) {
      const I = b.inertia || [1, 1, 1];
      L.push(`        <inertial>`, `          <pose>${fmtList([...(b.com || [0, 0, 0]), 0, 0, 0])}</pose>`, `          <mass>${fmt(b.mass)}</mass>`,
        `          <inertia><ixx>${fmt(I[0])}</ixx><ixy>0</ixy><ixz>0</ixz><iyy>${fmt(I[1])}</iyy><iyz>0</iyz><izz>${fmt(I[2])}</izz></inertia>`, `        </inertial>`);
    }
    const parts = new Set();
    b.geoms.forEach((g, i) => {
      const base = g.name || `geom_${i}`, geo = `<geometry>${GEOM[g.type](g.size)}</geometry>`;
      if (g.collide) {
        const fr = g.friction == null ? '' : `<surface><friction><ode><mu>${fmt(g.friction)}</mu><mu2>${fmt(g.friction)}</mu2></ode></friction></surface>`;
        L.push(`        <collision name="${xmlEsc(uniq(parts, base + (g.visible ? '_collision' : '')))}">${poseXml(g)}${geo}${fr}</collision>`);
      }
      if (g.visible) {
        const c = fmtList(g.rgba);
        L.push(`        <visual name="${xmlEsc(uniq(parts, base))}">${poseXml(g)}${geo}<material><ambient>${c}</ambient><diffuse>${c}</diffuse></material></visual>`);
      }
    });
    L.push(`      </link>`, `    </model>`);
  }
  L.push(`  </world>`, `</sdf>`, '');
  return { text: L.join('\n'), warnings: W };
}
