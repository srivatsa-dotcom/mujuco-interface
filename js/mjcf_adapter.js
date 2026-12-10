// MuJoCo MJCF: neutral scene (see sdf_adapter.js) <-> MJCF text, plus what the editor needs to show and edit MJCF
// in place (it changes attributes on the parsed XML, so actuators, sensors, defaults etc. survive a save).
import { parseXml, els, el, nums, fmt, fmtList, xmlEsc, QI, qmul, qnorm, qaxis, qrot, quatFromMat, quatZto, compose, isIdentity, pqToPose6, pose6ToPQ } from './xml.js';
import { uniq } from './sdf_adapter.js';

const ORIENT = ['quat', 'axisangle', 'euler', 'xyaxes', 'zaxis'];
const ID = () => ({ pos: [0, 0, 0], quat: [...QI] });

// ---- compiler settings, default classes and assets that change how elements read
export function context(doc) {
  const root = doc.documentElement, C = { angle: 'degree', eulerseq: 'xyz', meshdir: '', defs: new Map(), materials: new Map(), meshes: new Map() };
  for (const c of els(root, 'compiler')) {
    for (const a of ['angle', 'eulerseq', 'meshdir']) if (c.hasAttribute(a)) C[a] = c.getAttribute(a);
    if (!C.meshdir && c.hasAttribute('assetdir')) C.meshdir = c.getAttribute('assetdir');
  }
  const walk = (d, parent) => { const n = { el: d, parent }; C.defs.set(d.getAttribute('class') || 'main', n); for (const k of els(d, 'default')) walk(k, n); };
  for (const d of els(root, 'default')) walk(d, null);
  for (const a of els(root, 'asset')) {
    for (const m of els(a, 'material')) C.materials.set(m.getAttribute('name'), nums(m.getAttribute('rgba'), 4, null));
    for (const m of els(a, 'mesh')) C.meshes.set(m.getAttribute('name') || (m.getAttribute('file') || '').replace(/^.*\//, '').replace(/\.[^.]*$/, ''),
      { file: m.getAttribute('file') || '', scale: nums(m.getAttribute('scale'), 3, [1, 1, 1]) });
  }
  return C;
}
// an attribute as MuJoCo sees it: on the element, else from its default class chain
export function attr(C, e, a) {
  if (e.hasAttribute(a)) return e.getAttribute(a);
  let cls = e.getAttribute('class');
  for (let p = e.parentNode; !cls && p && p.nodeType === 1; p = p.parentNode) cls = p.getAttribute('childclass');
  for (let d = C.defs.get(cls || 'main'); d; d = d.parent) { const t = el(d.el, e.tagName); if (t && t.hasAttribute(a)) return t.getAttribute(a); }
  return null;
}
function orient(C, e) {
  const deg = C.angle === 'radian' ? 1 : Math.PI / 180, g = a => attr(C, e, a);
  let v;
  if ((v = nums(g('quat'), 4, null))) return qnorm(v);
  if ((v = nums(g('axisangle'), 4, null))) return qaxis(v.slice(0, 3), v[3] * deg);
  if ((v = nums(g('euler'), 3, null))) {
    let q = [...QI];
    [...C.eulerseq].forEach((c, i) => { const ax = [0, 0, 0]; ax['xyz'.indexOf(c.toLowerCase())] = 1; const r = qaxis(ax, v[i] * deg); q = c === c.toLowerCase() ? qmul(q, r) : qmul(r, q); });
    return qnorm(q);
  }
  if ((v = nums(g('xyaxes'), 6, null))) {
    const nz = a => { const n = Math.hypot(...a) || 1; return a.map(x => x / n); };
    const x = nz(v.slice(0, 3)), y0 = v.slice(3), d = x[0] * y0[0] + x[1] * y0[1] + x[2] * y0[2], y = nz(y0.map((c, i) => c - d * x[i]));
    const z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
    return quatFromMat([[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]);
  }
  if ((v = nums(g('zaxis'), 3, null))) return quatZto(v);
  return [...QI];
}
const posOf = (C, e) => nums(attr(C, e, 'pos'), 3, [0, 0, 0]);

// a geom's type, pose and size in the neutral (SDF-style, full-length) form
export function geomSpec(C, g) {
  const type = attr(C, g, 'type') || 'sphere', s = nums(attr(C, g, 'size'), 0, []).concat([0, 0, 0]);
  let pos = posOf(C, g), quat = orient(C, g), half = s[1];
  const ft = nums(attr(C, g, 'fromto'), 6, null);
  if (ft && ['capsule', 'cylinder', 'box', 'ellipsoid'].includes(type)) {
    const d = [ft[3] - ft[0], ft[4] - ft[1], ft[5] - ft[2]];
    pos = [0, 1, 2].map(i => (ft[i] + ft[i + 3]) / 2); quat = quatZto(d); half = Math.hypot(...d) / 2;
    if (type === 'box' || type === 'ellipsoid') s[2] = half;
  }
  const size = { box: [s[0] * 2, s[1] * 2, s[2] * 2], sphere: [s[0]], cylinder: [s[0], half * 2], capsule: [s[0], half * 2],
    ellipsoid: [s[0], s[1], s[2]], plane: [s[0] * 2 || 100, s[1] * 2 || 100] }[type];   // plane size 0 means infinite in MuJoCo
  return { type, size: size || null, pos, quat, fromto: !!ft };
}
const vol = (t, s) => ({ box: s[0] * s[1] * s[2], sphere: 4 / 3 * Math.PI * s[0] ** 3, ellipsoid: 4 / 3 * Math.PI * s[0] * s[1] * s[2],
  cylinder: Math.PI * s[0] ** 2 * s[1], capsule: Math.PI * s[0] ** 2 * (s[1] + 4 / 3 * s[0]) }[t] || 0);
// diagonal inertia of a solid primitive about its own centre, in its own frame
const inertiaOf = (t, s, m) => {
  if (t === 'box') return [(s[1] ** 2 + s[2] ** 2) * m / 12, (s[0] ** 2 + s[2] ** 2) * m / 12, (s[0] ** 2 + s[1] ** 2) * m / 12];
  if (t === 'sphere') return [.4 * m * s[0] ** 2, .4 * m * s[0] ** 2, .4 * m * s[0] ** 2];
  if (t === 'ellipsoid') return [(s[1] ** 2 + s[2] ** 2) * m / 5, (s[0] ** 2 + s[2] ** 2) * m / 5, (s[0] ** 2 + s[1] ** 2) * m / 5];
  const r = s[0], l = s[1], a = m * (3 * r * r + l * l) / 12;        // shortcut: capsule treated as a cylinder of the same length, close enough for a converted inertia
  return [a, a, m * r * r / 2];
};

// ---------------------------------------------------------------- MJCF text -> neutral scene
const what = (e, where) => `<${e.tagName}${e.getAttribute('name') ? ` name="${e.getAttribute('name')}"` : ''}> in ${where} was not converted`;
function sceneGeom(C, g, rel, where, W) {
  const sp = geomSpec(C, g);
  if (!sp.size) { W.push(`${sp.type} geom${g.getAttribute('name') ? ` "${g.getAttribute('name')}"` : ''} in ${where} was not converted`); return null; }
  const mat = attr(C, g, 'material'), rgba = nums(g.getAttribute('rgba'), 4, null) || (mat && C.materials.get(mat)) || nums(attr(C, g, 'rgba'), 4, null) || [.5, .5, .5, 1];
  const fr = nums(attr(C, g, 'friction'), 1, null), ct = attr(C, g, 'contype'), ca = attr(C, g, 'conaffinity');
  return { name: g.getAttribute('name') || '', type: sp.type, size: sp.size, ...compose(rel, sp), rgba, friction: fr ? fr[0] : null,
    collide: !(ct === '0' && ca === '0'), visible: Number(attr(C, g, 'group') || 0) < 3,
    _mass: attr(C, g, 'mass') != null ? Number(attr(C, g, 'mass')) : Number(attr(C, g, 'density') || 1000) * vol(sp.type, sp.size) };
}
function addBody(C, b, sc, n) {
  const W = sc.warnings, name = b.getAttribute('name') || `body_${n}`, where = `body "${name}"`;
  const body = { name, pos: posOf(C, b), quat: orient(C, b), static: true, mass: null, com: [0, 0, 0], inertia: null, geoms: [] };
  const walk = (e, rel, top) => {
    for (const c of els(e)) {
      const t = c.tagName;
      if (t === 'geom') { const g = sceneGeom(C, c, rel, where, W); if (g) body.geoms.push(g); }
      else if (top && (t === 'freejoint' || (t === 'joint' && attr(C, c, 'type') === 'free'))) body.static = false;
      else if (top && t === 'inertial') {
        body.mass = Number(c.getAttribute('mass')); body.com = nums(c.getAttribute('pos'), 3, [0, 0, 0]);
        body.inertia = nums(c.getAttribute('diaginertia'), 3, null);
        if (!body.inertia) W.push(`full inertia of ${where} was not converted (computed from its shapes instead)`);
        if (!isIdentity(orient(C, c))) W.push(`rotated inertial frame of ${where} was not converted`);
      } else if (t === 'body') walk(c, compose(rel, { pos: posOf(C, c), quat: orient(C, c) }), false);   // child bodies are fixed to the top one
      else W.push(what(c, where));
    }
  };
  walk(b, ID(), true);
  if (!body.static && (body.mass == null || !body.inertia)) {          // what MuJoCo itself would compute from the shapes
    const gs = body.geoms.filter(g => g._mass > 0), m = gs.reduce((a, g) => a + g._mass, 0);
    if (m > 0) {
      const com = [0, 1, 2].map(i => gs.reduce((a, g) => a + g._mass * g.pos[i], 0) / m), I = [0, 0, 0];
      for (const g of gs) {
        const d = g.pos.map((x, i) => x - com[i]), gi = inertiaOf(g.type, g.size, g._mass);   // shortcut: ignores each shape's own rotation
        for (let i = 0; i < 3; i++) I[i] += gi[i] + g._mass * (d[(i + 1) % 3] ** 2 + d[(i + 2) % 3] ** 2);
      }
      if (body.mass == null) { body.mass = m; body.com = com; }
      body.inertia = I;
    }
  }
  body.geoms.forEach(g => delete g._mass);
  sc.bodies.push(body);
}
function sceneLight(C, l) {
  const type = l.getAttribute('type') || (/^true$/i.test(l.getAttribute('directional') || '') ? 'directional' : 'spot');
  const d = nums(l.getAttribute('dir'), 3, [0, 0, -1]), n = Math.hypot(...d) || 1;
  return { name: l.getAttribute('name') || 'light', type, pos: posOf(C, l), dir: d.map(x => x / n), diffuse: nums(attr(C, l, 'diffuse'), 3, [.7, .7, .7]),
    castShadows: (attr(C, l, 'castshadow') || 'true') !== 'false' };
}

export function toScene(text) {
  const doc = parseXml(text), root = doc.documentElement;
  if (root.tagName !== 'mujoco') throw new Error(`Not an MJCF file (root is <${root.tagName}>)`);
  const C = context(doc), sc = { name: root.getAttribute('model') || 'mujoco', gravity: null, lights: [], bodies: [], warnings: [] }, W = sc.warnings;
  let n = 0;
  for (const c of els(root)) {
    const t = c.tagName;
    if (t === 'option') {
      sc.gravity = nums(c.getAttribute('gravity'), 3, null);
      for (let i = 0; i < c.attributes.length; i++) { const a = c.attributes[i]; if (a.name !== 'gravity') W.push(`option ${a.name}="${a.value}" was not converted`); }
      for (const k of els(c)) W.push(what(k, '<option>'));
    } else if (t === 'asset') { for (const k of els(c)) if (k.tagName !== 'material' && k.tagName !== 'mesh') W.push(what(k, '<asset>')); }
    else if (t === 'worldbody') {
      for (const k of els(c)) {
        if (k.tagName === 'body') addBody(C, k, sc, ++n);
        else if (k.tagName === 'light') sc.lights.push(sceneLight(C, k));
        else if (k.tagName === 'geom') {
          const sg = sceneGeom(C, k, ID(), 'the worldbody', W); if (!sg) continue;
          const { _mass, ...g } = sg;
          sc.bodies.push({ name: g.name || `geom_${++n}`, pos: g.pos, quat: g.quat, static: true, mass: null, com: [0, 0, 0], inertia: null, geoms: [{ ...g, ...ID() }] });
        } else W.push(what(k, 'the worldbody'));
      }
    } else if (!['compiler', 'default', 'visual', 'statistic'].includes(t)) W.push(what(c, 'the model'));
  }
  return sc;
}

// ---------------------------------------------------------------- neutral scene -> MJCF text
export function mjSize(type, s) {
  return { box: s.map(x => x / 2), sphere: [s[0]], cylinder: [s[0], s[1] / 2], capsule: [s[0], s[1] / 2], ellipsoid: s, plane: [s[0] / 2, s[1] / 2, .1] }[type];
}
const pq = (p, q) => ` pos="${fmtList(p)}"` + (isIdentity(q) ? '' : ` quat="${fmtList(q)}"`);
export function fromScene(sc) {
  const W = [], bodies = new Set(), geoms = new Set(), lights = new Set();
  const L = [`<mujoco model="${xmlEsc(sc.name || 'scene')}">`];
  if (sc.gravity) L.push(`  <option gravity="${fmtList(sc.gravity)}"/>`);
  L.push(`  <worldbody>`);
  for (const l of sc.lights)
    L.push(`    <light name="${xmlEsc(uniq(lights, l.name || 'light'))}" type="${l.type}" pos="${fmtList(l.pos)}" dir="${fmtList(l.dir)}" diffuse="${fmtList(l.diffuse)}"${l.castShadows ? '' : ' castshadow="false"'}/>`);
  for (const b of sc.bodies) {
    L.push(`    <body name="${xmlEsc(uniq(bodies, b.name || 'body'))}"${pq(b.pos, b.quat)}>`);
    if (!b.static) {
      L.push(`      <freejoint/>`);
      if (b.mass > 0 && b.inertia && b.inertia.every(x => x > 0)) L.push(`      <inertial pos="${fmtList(b.com || [0, 0, 0])}" mass="${fmt(b.mass)}" diaginertia="${fmtList(b.inertia)}"/>`);
    }
    for (const g of b.geoms) {
      const gn = g.name && uniq(geoms, g.name), nm = gn ? ` name="${xmlEsc(gn)}"` : '';
      if (gn && gn !== g.name) W.push(`geom "${g.name}" in body "${b.name}" was renamed "${gn}" (MJCF geom names must be unique)`);
      const extra = (g.friction != null ? ` friction="${fmt(g.friction)} 0.005 0.0001"` : '') + (g.collide ? '' : ' contype="0" conaffinity="0"') + (g.visible ? '' : ' group="3"');
      L.push(`      <geom${nm} type="${g.type}" size="${fmtList(mjSize(g.type, g.size))}"${pq(g.pos, g.quat)} rgba="${fmtList(g.rgba)}"${extra}/>`);
    }
    L.push(`    </body>`);
  }
  L.push(`  </worldbody>`, `</mujoco>`, '');
  return { text: L.join('\n'), warnings: W };
}

// ---------------------------------------------------------------- what the editor shows and edits
const geomView = (type, s) => ({ box: { size: s }, sphere: { radius: s[0] }, cylinder: { radius: s[0], length: s[1] }, capsule: { radius: s[0], length: s[1] },
  ellipsoid: { radii: s }, plane: { normal: [0, 0, 1], size: s } }[type]);
// entities for the editor's 3D view and panels, the same shape the SDF side builds. resolve(file) -> {path, ext} | null
export function entities(doc, resolve, warnings) {
  const C = context(doc), wb = el(doc.documentElement, 'worldbody'), allBodies = Array.from(doc.getElementsByTagName('body'));
  const visual = g => {
    if (Number(attr(C, g, 'group') || 0) >= 3) return null;         // hidden in MuJoCo's viewer by default too (usually collision copies)
    const sp = geomSpec(C, g), mat = attr(C, g, 'material');
    const rgba = nums(g.getAttribute('rgba'), 4, null) || (mat && C.materials.get(mat)) || nums(attr(C, g, 'rgba'), 4, null) || [.5, .5, .5, 1];
    let geom = sp.size ? { type: sp.type, ...geomView(sp.type, sp.size) } : { type: sp.type };
    if (sp.type === 'mesh') {
      const m = C.meshes.get(attr(C, g, 'mesh')), file = m ? (C.meshdir ? C.meshdir.replace(/\/?$/, '/') : '') + m.file : '';
      const r = file && resolve ? resolve(file) : null;
      if (r) geom = { type: 'mesh', uri: file, path: r.path, ext: r.ext, scale: m.scale };
      else { geom = { type: 'placeholder', uri: file || attr(C, g, 'mesh') }; warnings.push(`Mesh not found: ${file || attr(C, g, 'mesh')}`); }
    }
    return { el: g, kind: 'visual', name: g.getAttribute('name') || '', pose: pqToPose6(sp), geom, color: rgba, colorExplicit: true, editable: true };
  };
  const body = b => {
    const n = { el: b, kind: 'model', name: b.getAttribute('name') || '', pose: pqToPose6({ pos: posOf(C, b), quat: orient(C, b) }),
      static: !els(b).some(k => k.tagName.endsWith('joint')), editable: true, children: [], bodyId: allBodies.indexOf(b) + 1 };
    for (const c of els(b)) { if (c.tagName === 'geom') { const v = visual(c); if (v) n.children.push(v); } else if (c.tagName === 'body') n.children.push(body(c)); }
    return n;
  };
  const out = [];
  for (const k of els(wb)) {
    if (k.tagName === 'body') out.push(body(k));
    else if (k.tagName === 'geom') {
      const v = visual(k); if (!v) continue;
      out.push({ el: k, kind: 'model', name: v.name, pose: v.pose, static: true, editable: true, children: [{ ...v, pose: [0, 0, 0, 0, 0, 0] }] });
    } else if (k.tagName === 'light') {
      const l = sceneLight(C, k);
      out.push({ el: k, kind: 'light', name: k.getAttribute('name') || '', pose: [...l.pos, 0, 0, 0], lightType: l.type, direction: l.dir, editable: true });
    }
  }
  return out;
}
// replace a geom's fromto with pos/quat/size, so it can be moved and resized like any other geom
function dropFromto(C, g) {
  if (!g.hasAttribute('fromto')) return;
  const sp = geomSpec(C, g);
  g.removeAttribute('fromto');
  g.setAttribute('size', fmtList(mjSize(sp.type, sp.size)));
  g.setAttribute('pos', fmtList(sp.pos)); ORIENT.forEach(a => g.removeAttribute(a)); g.setAttribute('quat', fmtList(sp.quat));
}
export function writePose(doc, e, pose) {
  const C = context(doc), { pos, quat } = pose6ToPQ(pose);
  e.setAttribute('pos', fmtList(pos));
  if (e.tagName === 'light') return;          // shortcut: a light is moved but not turned; edit its dir in the XML
  dropFromto(C, e);
  ORIENT.forEach(a => e.removeAttribute(a));
  if (!isIdentity(quat) || !isIdentity(orient(C, e))) e.setAttribute('quat', fmtList(quat));   // a default class may set an orientation
}
export function setGeom(doc, g, params) {
  const C = context(doc);
  if (attr(C, g, 'type') === 'mesh') throw new Error('In MJCF a mesh’s scale is set on its <mesh> asset. Edit it in the XML.');
  dropFromto(C, g);
  const sp = geomSpec(C, g), v = geomView(sp.type, sp.size);
  for (const [k, x] of Object.entries(params)) {
    if (!(k in v)) throw new Error(`${sp.type} has no ${k}`);
    const a = Array.isArray(x) ? x.map(Number) : [Number(x)];
    if (a.some(y => !(y > 0))) throw new Error(`${k} must be greater than 0`);
    v[k] = Array.isArray(x) ? a : a[0];
  }
  const full = { box: v.size, sphere: [v.radius], cylinder: [v.radius, v.length], capsule: [v.radius, v.length], ellipsoid: v.radii, plane: v.size }[sp.type];
  if (!full) throw new Error(`Edit the size of a ${sp.type} in the XML`);
  const s = mjSize(sp.type, full);
  if (sp.type === 'plane') s[2] = nums(attr(C, g, 'size'), 3, [0, 0, .1])[2] || .1;
  g.setAttribute('size', fmtList(s));
}
export const setColor = (g, rgba) => g.setAttribute('rgba', fmtList(rgba.map(x => Math.min(1, Math.max(0, x)))));
