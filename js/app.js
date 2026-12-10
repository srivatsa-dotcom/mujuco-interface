// Page logic: read the uploaded robot files, compile them with MuJoCo (WebAssembly), draw and simulate the scene.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { ColladaLoader } from 'three/addons/loaders/ColladaLoader.js';
import { OBJExporter } from 'three/addons/exporters/OBJExporter.js';
import { unzipSync, zipSync } from 'fflate';
import { prepareUrdf, prepareWorld, buildScene, meshFormat, WORLDS } from './robot.js';

const MUJOCO_URL = 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@4.1.0/mujoco.js';
const $ = s => document.querySelector(s);
const mjReady = import(MUJOCO_URL).then(m => m.default());   // about 6 MB, fetched while the user picks files
mjReady.catch(() => {});

// ------------------------------------------------------------------ state
let files = new Map();        // path -> File | Uint8Array, everything the user uploaded
let robot = null;             // { name, dir, robotXml, lift, warnings, links, joints }
let sim = null;               // { model, data, controls, meshes, nRobotBodies }
let running = true, world = 'empty', fixed = true, runId = 0;   // world: a WORLDS key, or the custom world object
let customWorld = null;        // { name, xml, files, bytes } from the world file the user chose

// ------------------------------------------------------------------ 3D view (z is up, like MuJoCo)
const view = $('#view');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
view.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b1631);   // navy
const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 200);
camera.up.set(0, 0, 1);
camera.position.set(1.6, -1.6, 1.2);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.target.set(0, 0, 0.3);
orbit.enableDamping = true;
orbit.zoomToCursor = true;                      // scroll zooms toward the mouse, so you can get close to any part
orbit.minDistance = 0.05;
orbit.maxDistance = 40;
// Zoom buttons: move the camera toward or away from the point it looks at.
function zoom(f) {
  const off = camera.position.clone().sub(orbit.target);
  off.setLength(THREE.MathUtils.clamp(off.length() * f, orbit.minDistance, orbit.maxDistance));
  camera.position.copy(orbit.target).add(off);
}
scene.add(new THREE.HemisphereLight(0xffffff, 0x9aa3ad, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.position.set(-3, 2, 6);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 0.5, far: 20 });
scene.add(sun);
const root = new THREE.Group();
scene.add(root);

function resize() {
  const r = view.getBoundingClientRect();
  renderer.setSize(r.width, r.height);
  camera.aspect = r.width / r.height;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view);

// One three.js mesh per MuJoCo geom, built from the compiled model so it matches what is simulated.
function geomMesh(m, g) {
  const s = m.geom_size.subarray(3 * g, 3 * g + 3);
  let geo;
  switch (m.geom_type[g]) {
    case 0: {                                                          // plane; size 0 means endless
      const w = s[0] > 0 ? 2 * s[0] : 30, h = s[1] > 0 ? 2 * s[1] : 30;
      geo = new THREE.PlaneGeometry(w, h);
      break;
    }
    case 2: geo = new THREE.SphereGeometry(s[0], 32, 16); break;
    case 3: geo = new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 24).rotateX(Math.PI / 2); break;
    case 4: geo = new THREE.SphereGeometry(1, 32, 16).scale(s[0], s[1], s[2]); break;
    case 5: geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 32).rotateX(Math.PI / 2); break;
    case 6: geo = new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]); break;
    case 7: {
      const id = m.geom_dataid[g], va = m.mesh_vertadr[id], vn = m.mesh_vertnum[id], fa = m.mesh_faceadr[id], fn = m.mesh_facenum[id];
      geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(m.mesh_vert.subarray(3 * va, 3 * (va + vn))), 3));
      geo.setIndex(Array.from(m.mesh_face.subarray(3 * fa, 3 * (fa + fn))));
      geo = geo.toNonIndexed();                                        // flat shading for CAD-style meshes
      geo.computeVertexNormals();
      break;
    }
    default: return null;                                              // height fields and SDFs are not drawn
  }
  const mat = m.geom_matid[g] >= 0 ? m.mat_rgba.subarray(4 * m.geom_matid[g], 4 * m.geom_matid[g] + 4) : m.geom_rgba.subarray(4 * g, 4 * g + 4);
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    color: new THREE.Color(mat[0], mat[1], mat[2]), roughness: 0.65, metalness: 0.05,
    transparent: mat[3] < 1, opacity: mat[3],
  }));
  mesh.castShadow = m.geom_type[g] !== 0;
  mesh.receiveShadow = true;
  mesh.matrixAutoUpdate = false;
  return mesh;
}

function buildMeshes(m) {
  root.clear();
  const meshes = [], hasVisual = new Set();
  for (let g = 0; g < m.ngeom; g++) if (m.geom_group[g] === 1) hasVisual.add(m.geom_bodyid[g]);
  for (let g = 0; g < m.ngeom; g++) {
    // a link's visual shapes are drawn instead of its collision shapes, when it has any
    if (hasVisual.has(m.geom_bodyid[g]) ? m.geom_group[g] !== 1 : m.geom_group[g] > 2) continue;
    const mesh = geomMesh(m, g);
    if (!mesh) continue;
    root.add(mesh);
    meshes.push([g, mesh]);
    if (m.geom_type[g] === 0) {
      const grid = new THREE.GridHelper(30, 60, 0x4a5f96, 0x2c4073);
      grid.rotation.x = Math.PI / 2;
      grid.position.z = 0.001;
      mesh.add(grid);
    }
  }
  return meshes;
}

function syncMeshes() {
  const d = sim.data;
  for (const [g, mesh] of sim.meshes) {
    const x = d.geom_xmat.subarray(9 * g, 9 * g + 9), p = d.geom_xpos.subarray(3 * g, 3 * g + 3);
    mesh.matrix.set(x[0], x[1], x[2], p[0], x[3], x[4], x[5], p[1], x[6], x[7], x[8], p[2], 0, 0, 0, 1);
    mesh.matrixWorldNeedsUpdate = true;
  }
}

// Point the camera at the robot.
function frameRobot() {
  const box = new THREE.Box3();
  for (const [g, mesh] of sim.meshes) {
    const b = sim.model.geom_bodyid[g];
    if (b > 0 && b < sim.nRobotBodies) box.expandByObject(mesh);
  }
  if (box.isEmpty()) return;
  const c = box.getCenter(new THREE.Vector3()), r = Math.max(0.25, box.getSize(new THREE.Vector3()).length());
  orbit.target.copy(c);
  camera.position.copy(c).add(new THREE.Vector3(1.3, -1.5, 0.9).multiplyScalar(r));
  camera.near = r / 100; camera.far = r * 200;
  camera.updateProjectionMatrix();
}

// Keep a free-base robot in view: move the camera along with its root body.
function follow() {
  if (fixed) return;
  const p = new THREE.Vector3().fromArray(sim.data.xpos, 3);
  if (sim.followed) { const d = p.clone().sub(sim.followed); camera.position.add(d); orbit.target.add(d); }
  sim.followed = p;
}

// ------------------------------------------------------------------ simulation loop
let last = performance.now();
renderer.setAnimationLoop(now => {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  if (sim && running) {
    const end = sim.data.time + dt;
    try { while (sim.data.time < end) sim.mj.mj_step(sim.model, sim.data); }
    catch (e) { running = false; showError('The simulation stopped: ' + e.message); }
    if (!Array.from(sim.data.qpos).every(Number.isFinite)) { running = false; showError('The simulation became unstable. Press Reset, or try a fixed base.'); }
    syncMeshes();
    follow();
    updateBar();
  }
  orbit.update();
  renderer.render(scene, camera);
});

// ------------------------------------------------------------------ reading the uploaded files
const isUrdf = p => /\.urdf$/i.test(p);
async function expand(list) {
  const next = new Map();
  for (const [path, f] of list) {
    if (/\.zip$/i.test(path)) {
      const z = unzipSync(new Uint8Array(await f.arrayBuffer()));
      for (const [p, bytes] of Object.entries(z)) if (!p.endsWith('/') && !p.startsWith('__MACOSX/')) next.set(p, bytes);
    } else next.set(path, f);
  }
  return next;
}
async function addFiles(list) {
  const next = await expand(list);
  const urdfs = [...next.keys()].filter(isUrdf);
  if (!urdfs.length && [...next.keys()].some(p => /\.xml$/i.test(p))) return pickWorld(list);   // a world file was dropped
  if (!urdfs.length) {
    const xacro = [...next.keys()].find(p => /\.xacro$/i.test(p));
    return showError(xacro ? `${xacro} is a xacro file. Turn it into a URDF first: xacro ${xacro.split('/').pop()} > robot.urdf` : 'No .urdf file found. Choose a .urdf file, the robot\'s folder, or a .zip of it.');
  }
  files = next;
  const pick = $('#urdfPick');
  pick.innerHTML = urdfs.map(p => `<option>${p.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</option>`).join('');
  pick.parentElement.hidden = urdfs.length < 2;
  await loadRobot(urdfs[0]);
}
const bytesOf = async f => f instanceof Uint8Array ? f : new Uint8Array(await f.arrayBuffer());

// Collect files from a drop, walking into folders.
async function dropped(dt) {
  const out = [], walk = (entry, prefix) => new Promise(res => {
    if (entry.isFile) entry.file(f => { out.push([prefix + f.name, f]); res(); }, res);
    else {
      const r = entry.createReader(), all = [];
      const more = () => r.readEntries(async es => {
        if (es.length) { all.push(...es); return more(); }
        for (const e of all) await walk(e, prefix + entry.name + '/');
        res();
      }, res);
      more();
    }
  });
  const entries = Array.from(dt.items || [], i => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  if (entries.length) for (const e of entries) await walk(e, '');
  else for (const f of dt.files) out.push([f.name, f]);
  return out;
}

// MuJoCo reads binary STL and OBJ: COLLADA becomes OBJ, text STL becomes binary STL (the file name stays).
function convertMesh(path, bytes) {
  if (/\.stl$/i.test(path)) {
    const pos = new STLLoader().parse(bytes.slice().buffer).getAttribute('position').array, n = pos.length / 9;
    if (!n) throw new Error(`${path} has no triangles that could be read.`);
    const out = new DataView(new ArrayBuffer(84 + 50 * n));
    out.setUint32(80, n, true);
    for (let t = 0; t < n; t++) for (let k = 0; k < 9; k++) out.setFloat32(84 + 50 * t + 12 + 4 * k, pos[9 * t + k], true);
    return new Uint8Array(out.buffer);
  }
  const obj3d = new ColladaLoader().parse(new TextDecoder().decode(bytes), '').scene;
  obj3d.rotation.set(0, 0, 0);                      // keep the file's own axes, as ROS tools do
  obj3d.updateMatrixWorld(true);
  const text = new OBJExporter().parse(obj3d);
  if (!/^f /m.test(text)) throw new Error(`${path} has no triangles that could be read.`);
  return new TextEncoder().encode(text);
}

// ------------------------------------------------------------------ robot -> MuJoCo
async function loadRobot(urdfPath) {
  const id = ++runId;
  setBusy('Loading MuJoCo…');
  try {
    const mj = await mjReady.catch(() => { throw new Error('MuJoCo could not be downloaded. Check your connection and reload the page.'); });
    setBusy('Reading the robot…');
    const text = new TextDecoder().decode(await bytesOf(files.get(urdfPath)));
    const p = prepareUrdf(text, [...files.keys()]);
    const dir = '/robot' + id;
    mj.FS.mkdirTree(dir);
    for (const mesh of p.meshes) {
      let bytes = await bytesOf(files.get(mesh.file));
      if (meshFormat(mesh.file, bytes) === 'convert') bytes = convertMesh(mesh.file, bytes);
      mj.FS.writeFile(`${dir}/${mesh.as}`, bytes);
    }
    mj.FS.writeFile(dir + '/robot.urdf', p.urdf);
    setBusy('Building the model…');
    const m0 = compile(mj, dir + '/robot.urdf', 'robot');
    const lift = 0.002 - lowestPoint(mj, m0);
    mj.mj_saveLastXML(dir + '/robot.xml', m0);
    const continuous = Array.from(m0.jnt_limited).some((l, j) => !l && m0.jnt_type[j] === 3);
    robot = { name: p.name, dir, robotXml: new TextDecoder().decode(mj.FS.readFile(dir + '/robot.xml')), lift, warnings: p.warnings, links: m0.nbody - 1, joints: m0.njnt, nRobotBodies: m0.nbody };
    m0.delete();
    if (id !== runId) return;
    setFixed(!continuous);                          // wheels usually mean a mobile robot
    await buildSim();
    frameRobot();
    showRobot();
  } catch (e) {
    if (id === runId) showError(friendly(e));
  } finally { if (id === runId) setBusy(null); }
}

function compile(mj, path, what) {
  try { return mj.MjModel.from_xml_path(path); }
  catch (e) { throw new Error(`MuJoCo could not load the ${what}: ${String(e.message || e).replace(/^MuJoCo Error:\s*/, '')}`); }
}
const friendly = e => String(e && e.message || e).replace(/^Error:\s*/, '');

// The lowest point of the robot's collision shapes (or of any shape, if it has none) in its starting pose.
function lowestPoint(mj, m) {
  const d = new mj.MjData(m);
  mj.mj_forward(m, d);
  let low = Infinity, anyCol = false;
  for (let g = 0; g < m.ngeom; g++) anyCol ||= m.geom_contype[g] || m.geom_conaffinity[g];
  for (let g = 0; g < m.ngeom; g++) {
    if (anyCol && !(m.geom_contype[g] || m.geom_conaffinity[g])) continue;
    const a = m.geom_aabb.subarray(6 * g, 6 * g + 6), x = d.geom_xmat.subarray(9 * g + 6, 9 * g + 9);   // row z of the rotation
    const z = d.geom_xpos[3 * g + 2] + x[0] * a[0] + x[1] * a[1] + x[2] * a[2] - Math.abs(x[0]) * a[3] - Math.abs(x[1]) * a[4] - Math.abs(x[2]) * a[5];
    low = Math.min(low, z);
  }
  d.delete();
  return Number.isFinite(low) ? low : 0;
}

async function buildSim() {
  if (!robot) return;
  const mj = await mjReady;
  if (typeof world === 'object') for (const [as, b] of Object.entries(world.bytes)) mj.FS.writeFile(`${robot.dir}/${as}`, b);
  const s = buildScene(robot.robotXml, { world, fixed, lift: robot.lift });
  mj.FS.writeFile(robot.dir + '/scene.xml', s.xml);
  const model = compile(mj, robot.dir + '/scene.xml', 'scene');
  if (sim) { sim.data.delete(); sim.model.delete(); }
  sim = { mj, model, data: new mj.MjData(model), controls: s.controls, xml: s.xml, nRobotBodies: robot.nRobotBodies };
  sim.meshes = buildMeshes(model);
  reset();
  renderJoints();
  hideError();
}

function reset() {
  sim.mj.mj_resetData(sim.model, sim.data);
  sim.controls.forEach((c, i) => { sim.data.ctrl[i] = c.value; });
  sim.mj.mj_forward(sim.model, sim.data);
  sim.followed = null;
  syncMeshes();
  updateBar();
}

// ------------------------------------------------------------------ panel
function setBusy(msg) {
  $('#busy').hidden = !msg;
  $('#busy span').textContent = msg || '';
}
function showError(msg) { $('#error').textContent = msg; $('#error').hidden = false; setBusy(null); }
function hideError() { $('#error').hidden = true; }

function showRobot() {
  $('#drop').hidden = true;
  $('#robotCard').hidden = false;
  $('#empty').hidden = true;
  $('#robotName').textContent = robot.name;
  $('#robotStats').textContent = `${robot.links} links · ${robot.joints} joints`;
  const w = $('#warnings');
  w.hidden = !robot.warnings.length;
  w.querySelector('summary').textContent = `${robot.warnings.length} ${robot.warnings.length === 1 ? 'note' : 'notes'} about this robot`;
  w.querySelector('ul').replaceChildren(...robot.warnings.map(t => Object.assign(document.createElement('li'), { textContent: t })));
  for (const el of document.querySelectorAll('.needs-robot')) el.disabled = false;
}

const icon = d => `<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">${d}</svg>`;
const ICON_PLAY = icon('<path d="M7 4.5v15l13-7.5z"/>'), ICON_PAUSE = icon('<rect x="6" y="4.5" width="4" height="15" rx="1"/><rect x="14" y="4.5" width="4" height="15" rx="1"/>');
const UNIT = { angle: ['°', 180 / Math.PI], position: [' m', 1], speed: [' rad/s', 1] };
function renderJoints() {
  const box = $('#joints');
  if (!sim.controls.length) { box.innerHTML = '<p class="muted">This robot has no movable joints.</p>'; return; }
  box.replaceChildren(...sim.controls.map((c, i) => {
    const [unit, k] = UNIT[c.kind], row = document.createElement('label');
    row.className = 'joint';
    row.innerHTML = `<span class="jname"></span><output></output><input type="range">`;
    row.querySelector('.jname').textContent = c.name;
    const input = row.querySelector('input'), out = row.querySelector('output');
    Object.assign(input, { min: c.min, max: c.max, step: (c.max - c.min) / 500, value: sim.data.ctrl[i] });
    const show = () => { out.textContent = (input.value * k).toFixed(c.kind === 'angle' ? 0 : 2) + (c.kind === 'speed' && c.max === 1 ? ' m/s' : unit); };
    input.oninput = () => { sim.data.ctrl[i] = +input.value; show(); };
    show();
    return row;
  }));
}
function centerJoints() {
  if (!sim) return;
  sim.controls.forEach((c, i) => { sim.data.ctrl[i] = c.value; });
  renderJoints();
}

function updateBar() {
  $('#time').textContent = sim ? sim.data.time.toFixed(2) + ' s' : '';
  const b = $('#bPlay');
  if (b.dataset.running !== String(running)) {   // only on change: updateBar runs every frame
    b.dataset.running = running;
    b.innerHTML = (running ? ICON_PAUSE : ICON_PLAY) + (running ? 'Pause' : 'Play');
  }
  $('#bPlay').setAttribute('aria-pressed', String(!running));
}

function setFixed(v) {
  fixed = v;
  for (const b of document.querySelectorAll('[name=base]')) b.checked = (b.value === 'fixed') === v;
}

// ------------------------------------------------------------------ wiring
$('#worlds').innerHTML = Object.entries(WORLDS).map(([k, w], i) =>
  `<label class="world"><input type="radio" name="world" value="${k}" ${i ? '' : 'checked'}><span class="thumb t-${k}"></span><span>${w.label}</span></label>`).join('') +
  `<label class="world custom"><input type="radio" name="world" value="custom"><span class="thumb t-custom"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 16V4M7 9l5-5 5 5M5 20h14"/></svg></span><span>Custom world<small>Your own MuJoCo .xml world</small></span></label>`;
const worldKey = () => typeof world === 'object' ? 'custom' : world;
function showWorld() {
  for (const r of document.querySelectorAll('[name=world]')) r.checked = r.value === worldKey();
  $('#customInfo').hidden = !customWorld;
  $('#customName').textContent = customWorld ? customWorld.name : '';
}
// Switch worlds; if the new one doesn't load, go back to the one before.
async function setWorld(next) {
  const prev = world;
  world = next;
  try { if (robot) await buildSim(); } catch (e) { world = prev; showError(friendly(e)); }
  showWorld();
  return world === next;
}
// Read a world file (or a folder/zip with one) and switch to it.
async function pickWorld(list) {
  const all = await expand(list), xmls = [...all.keys()].filter(p => /\.xml$/i.test(p));
  if (!xmls.length) return showError('No .xml world file found. Choose a MuJoCo .xml file and its meshes, or a .zip of the world folder.');
  let path = xmls[0], text = '';
  for (const p of xmls) { text = new TextDecoder().decode(await bytesOf(all.get(p))); path = p; if (/<worldbody/.test(text)) break; }
  const w = prepareWorld(text, [...all.keys()]);
  w.name = path.split('/').pop();
  w.bytes = {};
  for (const f of w.files) {
    let b = await bytesOf(all.get(f.file));
    if (meshFormat(f.file, b) === 'convert') b = convertMesh(f.file, b);
    w.bytes[f.as] = b;
  }
  hideError();
  if (await setWorld(w)) { customWorld = w; showWorld(); }   // keep the last world that worked
}
$('#worlds').onchange = e => {
  if (e.target.value !== 'custom') return setWorld(e.target.value);
  if (customWorld) setWorld(customWorld); else $('#worldInput').click();
};
$('#worldInput').onchange = e => {
  const l = Array.from(e.target.files, f => [f.webkitRelativePath || f.name, f]);
  e.target.value = '';
  if (l.length) pickWorld(l).catch(err => { showError(friendly(err)); showWorld(); });
};
$('#worldInput').oncancel = showWorld;              // closed the file chooser: keep the world that was selected
$('#bWorldFile').onclick = () => $('#worldInput').click();
$('#base').onchange = e => { fixed = e.target.value === 'fixed'; if (robot) buildSim().catch(err => showError(friendly(err))); };

const pickFiles = input => { const l = Array.from(input.files, f => [f.webkitRelativePath || f.name, f]); input.value = ''; if (l.length) addFiles(l).catch(e => showError(friendly(e))); };
$('#fileInput').onchange = e => pickFiles(e.target);
$('#folderInput').onchange = e => pickFiles(e.target);
$('#urdfPick').onchange = e => loadRobot(e.target.value);
$('#bChange').onclick = () => { $('#drop').hidden = false; $('#robotCard').hidden = true; };
for (const b of document.querySelectorAll('[data-sample]')) b.onclick = async () => {
  try {
    const r = await fetch('examples/' + b.dataset.sample);
    if (!r.ok) throw new Error(`Could not load the sample robot (${r.status}).`);
    await addFiles([[b.dataset.sample, new Uint8Array(await r.arrayBuffer())]]);
  } catch (e) { showError(friendly(e)); }
};

$('#bPlay').onclick = () => { running = !running; updateBar(); };
$('#bReset').onclick = () => { if (sim) { reset(); if (!fixed) frameRobot(); running = true; hideError(); updateBar(); } };
$('#bCenter').onclick = centerJoints;
$('#bFrame').onclick = () => sim && frameRobot();
$('#bZoomIn').onclick = () => zoom(0.75);
$('#bZoomOut').onclick = () => zoom(1 / 0.75);
$('#bDownload').onclick = () => {
  if (!sim) return;
  const out = { 'scene.xml': new TextEncoder().encode(sim.xml) };
  for (const f of sim.mj.FS.readdir(robot.dir)) if (/^(mesh|world)\d+_/.test(f)) out[f] = sim.mj.FS.readFile(`${robot.dir}/${f}`);
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob([zipSync(out)], { type: 'application/zip' })), download: `${robot.name}_${worldKey()}.zip` });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
addEventListener('keydown', e => {
  if (e.code === 'Space' && sim && !/INPUT|SELECT|BUTTON|TEXTAREA/.test(document.activeElement.tagName)) { e.preventDefault(); $('#bPlay').click(); }
});

// Drop anywhere on the page.
addEventListener('dragover', e => { e.preventDefault(); document.body.classList.add('dragging'); });
addEventListener('dragleave', e => { if (!e.relatedTarget) document.body.classList.remove('dragging'); });
addEventListener('drop', async e => {
  e.preventDefault();
  document.body.classList.remove('dragging');
  try { await addFiles(await dropped(e.dataTransfer)); } catch (err) { showError(friendly(err)); }
});
updateBar();
