// Page logic: read the uploaded robot files, compile them with MuJoCo (WebAssembly), draw and simulate the scene.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { ColladaLoader } from 'three/addons/loaders/ColladaLoader.js';
import { OBJExporter } from 'three/addons/exporters/OBJExporter.js';
import { unzipSync, zipSync } from 'fflate';
import { prepareUrdf, prepareWorld, buildScene, meshFormat, WORLDS } from './robot.js';
import { rawTerms, buildObs, actionToTarget } from './policy.js';
import { parseTask, schedule, targetsAt, rosScript } from './task.js';
import { parseMoves, makePlan, locoRaw, yawOf } from './loco.js';
import * as train from './train.js';

const MUJOCO_URL = 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@4.1.0/mujoco.js';
const $ = s => document.querySelector(s);
const mjReady = import(MUJOCO_URL).then(m => m.default());   // about 6 MB, fetched while the user picks files
mjReady.catch(() => {});

// ------------------------------------------------------------------ state
let files = new Map();        // path -> File | Uint8Array, everything the user uploaded
let robot = null;             // { name, dir, robotXml, lift, warnings, links, joints }
let sim = null;               // { model, data, controls, meshes, nRobotBodies }
let running = true, world = 'empty', fixed = true, runId = 0;   // world: a WORLDS key, or the custom world object
let task = null;              // the chat task playing now: { sched, t0, text }
let lastTask = null;          // the last task that finished, for the ROS 2 export
let pol = null;               // the trained policy playing: see loadPolicy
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
orbit.dampingFactor = .15;
orbit.enableZoom = false;           // zoom is handled below, as in the world editor: toward the point under the mouse
orbit.screenSpacePanning = true;
// ---- zoom: move the camera toward / away from whatever is under the mouse pointer (from the world editor)
const floorPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0), zRay = new THREE.Raycaster();
function cursorPoint(clientX, clientY) {
  const r = renderer.domElement.getBoundingClientRect();
  zRay.setFromCamera(new THREE.Vector2((clientX - r.left) / r.width * 2 - 1, -(clientY - r.top) / r.height * 2 + 1), camera);
  const h = zRay.intersectObjects(root.children, true).find(h => h.object.isMesh);
  if (h) return { p: h.point, real: true };
  const g = zRay.ray.intersectPlane(floorPlane, new THREE.Vector3());
  if (g && g.distanceTo(camera.position) < 2000) return { p: g, real: true };
  return { p: zRay.ray.at(Math.max(1, camera.position.distanceTo(orbit.target)), new THREE.Vector3()), real: false };
}
const zoomPending = new THREE.Vector3();            // movement still to be applied (smoothed over a few frames)
function zoomAt(clientX, clientY, amount) {          // amount > 0 = zoom in
  const { p, real } = cursorPoint(clientX, clientY);
  const dir = zRay.ray.direction.clone();
  const dist = camera.position.distanceTo(p) - zoomPending.dot(dir);              // distance left after pending moves
  const ref = Math.min(dist, Math.max(1, camera.position.distanceTo(orbit.target) * 1.5)); // don't leap when pointing at far walls
  let move = ref * (1 - Math.exp(-amount));
  if (amount > 0) move = real ? Math.min(move, Math.max(0, dist - .05)) : Math.max(move, .05);  // stop 5 cm before a surface
  zoomPending.addScaledVector(dir, move);
}
renderer.domElement.addEventListener('wheel', ev => {
  ev.preventDefault();                                // also stops trackpad pinch from zooming the whole page
  let dy = ev.deltaY * (ev.deltaMode === 1 ? 33 : ev.deltaMode === 2 ? 400 : 1);
  dy = Math.max(-120, Math.min(120, dy));             // one mouse-wheel notch ≈ 100
  zoomAt(ev.clientX, ev.clientY, -dy * (ev.ctrlKey ? .004 : .0011));
}, { passive: false });
// a touchpad pinch arrives as ctrl+wheel: outside the 3D view it would zoom the whole page, so ignore it there
// (Ctrl + / Ctrl - on the keyboard still zoom the page)
addEventListener('wheel', ev => { if (ev.ctrlKey) ev.preventDefault(); }, { passive: false });
// double-click: orbit around / zoom to the point you clicked
renderer.domElement.addEventListener('dblclick', ev => {
  const { p } = cursorPoint(ev.clientX, ev.clientY);
  zoomPending.set(0, 0, 0);
  const off = camera.position.clone().sub(orbit.target);
  orbit.target.copy(p); camera.position.copy(p).add(off.multiplyScalar(.5));
});
// zoom buttons: zoom toward the middle of the view
function zoom(amount) {
  const r = renderer.domElement.getBoundingClientRect();
  zoomAt(r.left + r.width / 2, r.top + r.height / 2, amount);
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
  zoomPending.set(0, 0, 0);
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
    if (pol) policyStep(end);
    else try { while (sim.data.time < end) { if (task) playTask(); sim.mj.mj_step(sim.model, sim.data); } }
    catch (e) { running = false; showError('The simulation stopped: ' + e.message); }
    if (!Array.from(sim.data.qpos).every(Number.isFinite)) { running = false; showError('The simulation became unstable. Press Reset, or try a fixed base.'); }
    syncMeshes();
    follow();
    updateBar();
  }
  if (zoomPending.lengthSq() > 1e-12) {
    const step = zoomPending.lengthSq() < 1e-6 ? zoomPending.clone() : zoomPending.clone().multiplyScalar(.22);
    camera.position.add(step); orbit.target.add(step); zoomPending.sub(step);
  }
  orbit.update();
  // adapt the clipping planes to the zoom level so close-ups don't get cut off
  const d = camera.position.distanceTo(orbit.target), near = Math.min(1, Math.max(.002, d / 400));
  if (Math.abs(near - camera.near) / near > .2) { camera.near = near; camera.far = Math.max(500, d * 100); camera.updateProjectionMatrix(); }
  renderer.render(scene, camera);
});

// ------------------------------------------------------------------ reading the uploaded files
const isUrdf = p => /\.urdf$/i.test(p);
async function expand(list) {
  const next = new Map();
  for (const [path, f] of list) {
    if (/\.zip$/i.test(path)) {
      const z = unzipSync(await bytesOf(f));
      for (const [p, bytes] of Object.entries(z)) if (!p.endsWith('/') && !p.startsWith('__MACOSX/')) next.set(p, bytes);
    } else next.set(path, f);
  }
  return next;
}
async function addFiles(list) {
  const next = await expand(list);
  const urdfs = [...next.keys()].filter(isUrdf);
  if (!urdfs.length && [...next.keys()].some(p => /\.xml$/i.test(p))) return pickWorld(list);   // a world file was dropped
  if (!urdfs.length && [...next.keys()].some(p => /\.onnx$/i.test(p))) return loadPolicy(list);   // a policy was dropped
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
  if (pol) stopPolicy(false);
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
    robot = { name: p.name, urdfPath, meshFiles: [...new Set(p.meshes.map(m => m.file))], dir, robotXml: new TextDecoder().decode(mj.FS.readFile(dir + '/robot.xml')), lift, warnings: p.warnings, links: m0.nbody - 1, joints: m0.njnt, nRobotBodies: m0.nbody };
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
  const pd = pol && Object.fromEntries(pol.json.joints.map((j, i) => [j, [pol.json.pd.kp[i], pol.json.pd.kd[i]]]));
  const s = buildScene(robot.robotXml, { world, fixed, lift: robot.lift, pd });
  mj.FS.writeFile(robot.dir + '/scene.xml', s.xml);
  const model = compile(mj, robot.dir + '/scene.xml', 'scene');
  if (sim) { sim.data.delete(); sim.model.delete(); }
  sim = { mj, model, data: new mj.MjData(model), controls: s.controls, xml: s.xml, nRobotBodies: robot.nRobotBodies };
  sim.meshes = buildMeshes(model);
  if (pol) bindPolicy();
  reset();
  renderJoints();
  hideError();
}

function reset() {
  sim.mj.mj_resetData(sim.model, sim.data);
  sim.controls.forEach((c, i) => { sim.data.ctrl[i] = c.value; });
  sim.mj.mj_forward(sim.model, sim.data);
  sim.followed = null;
  task = null;                                    // a reset or a new scene ends the task
  if (pol) policyReset();
  syncMeshes();
  updateBar();
}

// ------------------------------------------------------------------ policy player: policy.onnx + policy.json from mjpipe
// The scene gets the policy's PD gains (buildScene pd), and every 1/control_hz s of sim time the policy sees the
// observation js/policy.js builds (the same as in training) and sets the joint targets.
const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';   // CPU (wasm) build
const ortReady = () => import(ORT_URL).then(ort => {
  ort.env.wasm.wasmPaths = ORT_URL.replace(/[^/]+$/, '');
  ort.env.wasm.numThreads = 1;                    // GitHub Pages is not cross-origin isolated: no wasm threads
  return ort;
});

async function loadPolicy(list) {
  if (!robot) throw new Error('Load the robot first, then its policy.');
  const all = await expand(list);
  const find = re => [...all.keys()].find(p => re.test(p));
  const jp = find(/(^|\/)policy\.json$/i) || find(/\.json$/i), op = find(/\.onnx$/i);
  if (!jp || !op) throw new Error('A policy needs both policy.onnx and policy.json.');
  const json = JSON.parse(new TextDecoder().decode(await bytesOf(all.get(jp))));
  if (json.format !== 1 || !Array.isArray(json.joints) || !Array.isArray(json.observation)) throw new Error(`${jp} is not an mjpipe policy.json.`);
  const ctrlJoints = new Set(robotJointNames());
  const missing = json.joints.filter(j => !ctrlJoints.has(j));
  if (missing.length) throw new Error(`This policy is for another robot: ${robot.name} has no joint ${missing.join(', ')}.`);
  if (pol) stopPolicy(false);
  setBusy('Loading the policy…');
  try {
    const ort = await ortReady().catch(() => { throw new Error('The policy runtime could not be downloaded. Check your connection and reload the page.'); });
    const session = await ort.InferenceSession.create(await bytesOf(all.get(op)), { executionProviders: ['wasm'] });
    const n = json.observation.reduce((s, t) => s + t.size, 0);
    const c = json.commands?.target;
    pol = { ort, session, json, n, target: c ? [...c.default] : [0, 0, 0], range: c?.center && c.half_extent ? c : null, ctrl: null };
    pol.loco = json.task === 'locomotion';
    setFixed(!pol.loco);
    await buildSim();
  } catch (e) { pol = null; throw e; } finally { setBusy(null); }
  running = true;
  $('#joints').classList.add('locked');
  $('#bTarget').hidden = !pol.range;
  $('#bPolicyStop').hidden = false;
  $('#policyInfo').textContent = `Playing ${json.task} for ${json.robot_class} at ${json.control_hz} Hz.`;
  say('robot', `Policy loaded: ${json.task}, ${json.joints.length} joints at ${json.control_hz} Hz.` + (pol.range ? ' Press “New target” to move the goal.' : '')
    + (pol.loco ? (json.commands.velocity.forward[1] > 0 ? ' Tell it what to do, for example: walk 3 m and jump.' : ' Type “jump”.') : ''));
}
function robotJointNames() {
  return [...new DOMParser().parseFromString(robot.robotXml, 'text/xml').getElementsByTagName('joint')].map(j => j.getAttribute('name'));
}
// After buildSim: where each policy joint lives in qpos/qvel/ctrl.
function bindPolicy() {
  const m = sim.model, mj = sim.mj, J = mj.mjtObj.mjOBJ_JOINT.value;
  const ids = pol.json.joints.map(j => mj.mj_name2id(m, J, j));
  pol.qadr = ids.map(i => m.jnt_qposadr[i]);
  pol.vadr = ids.map(i => m.jnt_dofadr[i]);
  pol.ctrl = pol.json.joints.map(j => sim.controls.findIndex(c => c.name === j));
  pol.base = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY.value, pol.loco ? pol.json.base : pol.json.kinematics.base);
  if (pol.ctrl.includes(-1) || pol.base < 0) throw new Error('The scene does not match policy.json.');
  if (pol.loco) {
    if (m.jnt_type[0] !== 0) throw new Error('A walking policy needs a free base.');   // 0: mjJNT_FREE
    m.opt.timestep = pol.json.physics_dt;          // the time step it was trained with
  }
  pol.substeps = Math.max(1, Math.round(1 / (pol.json.control_hz * m.opt.timestep)));
  if (!pol.markers && !pol.loco) {
    const geo = new THREE.SphereGeometry(0.02, 20, 12), mat = new THREE.MeshStandardMaterial({ color: 0xd2b48c, emissive: 0x6b4f2a });
    pol.markers = pol.json.kinematics.ees.map(() => scene.add(new THREE.Mesh(geo, mat)).children.at(-1));
  }
}
function policyReset() {
  const d = sim.data, p = pol.json;
  p.default_pose.forEach((v, i) => { d.qpos[pol.qadr[i]] = v; d.qvel[pol.vadr[i]] = 0; d.ctrl[pol.ctrl[i]] = v; });
  sim.mj.mj_forward(sim.model, sim.data);
  if (pol.loco) d.qpos[2] = p.stand_height;        // the freejoint comes first: x y z, then the quaternion
  sim.mj.mj_forward(sim.model, sim.data);
  pol.jointTarget = [...p.default_pose];
  pol.t0 = d.time;
  pol.jclock = 1e9; pol.lastJump = 0;               // seconds since the last jump command started (mjpipe/loco.py jclock)
  pol.plan = null;
  pol.lastAction = p.joints.map(() => 0);
  pol.nextT = d.time;
  pol.busy = false;
  placeMarker();
}
function placeMarker() {
  if (!pol?.markers) return;   // walking policies have none
  const d = sim.data, b = pol.base, R = d.xmat.subarray(9 * b, 9 * b + 9);
  pol.markers.forEach((m, k) => {
    const t = pol.target.slice(3 * k, 3 * k + 3);
    m.position.set(...[0, 1, 2].map(i => d.xpos[3 * b + i] + R[3 * i] * t[0] + R[3 * i + 1] * t[1] + R[3 * i + 2] * t[2]));
  });
}
// Run physics up to sim time `end`, asking the policy for new joint targets every control period.
async function policyStep(end) {
  if (pol.busy) return;
  pol.busy = true;
  const me = pol, s = sim;
  try {
    while (s.data.time < end) {
      if (s.data.time >= me.nextT - 1e-9) {
        const q = me.qadr.map(a => s.data.qpos[a]), qd = me.vadr.map(a => s.data.qvel[a]);
        let raw;
        if (me.loco) {
          const qp = s.data.qpos, base = Array.from(qp.subarray(0, 7)), t = s.data.time - me.t0;
          let cmd = [0, 0, 0];
          if (me.plan) {
            cmd = me.plan.command({ x: base[0], y: base[1], z: base[2], yaw: yawOf(base.slice(3)), t });
            if (!cmd) { cmd = [0, 0, 0]; say('robot', 'Done.\n' + me.plan.log.join('\n')); me.plan = null; }
          }
          if (base[2] < 0.5 * me.json.stand_height && me.plan) { say('error', `It fell during “${me.plan.current?.text}”. More training may help.`); me.plan = null; }
          me.jclock = (cmd[2] && !me.lastJump ? 0 : me.jclock) + 1 / me.json.control_hz;
          me.lastJump = cmd[2];
          raw = locoRaw(me.json, [...base, ...q], [...Array.from(s.data.qvel.subarray(0, 6)), ...qd], me.lastAction, cmd, me.json.jump_clock ? me.jclock : t);
        } else raw = rawTerms(me.json, q, qd, me.target, me.lastAction, me.jointTarget);
        const obs = buildObs(me.json, raw);
        const out = await me.session.run({ obs: new me.ort.Tensor('float32', obs, [1, me.n]) });
        if (pol !== me || sim !== s) return;      // stopped or rebuilt while the policy was thinking
        const a = Array.from(out.action.data, v => Math.min(1, Math.max(-1, v)));
        me.jointTarget = actionToTarget(me.json, a, me.jointTarget);
        me.lastAction = a;
        me.jointTarget.forEach((v, i) => { s.data.ctrl[me.ctrl[i]] = v; });
        me.nextT += 1 / me.json.control_hz;
      }
      for (let k = 0; k < me.substeps && s.data.time < me.nextT - 1e-9; k++) s.mj.mj_step(s.model, s.data);
    }
  } catch (e) { running = false; showError('The policy stopped: ' + friendly(e)); }
  finally { if (pol === me) me.busy = false; }
}
function newTarget() {
  if (!pol?.range) return;
  pol.target = pol.range.center.map((c, i) => c + (Math.random() * 2 - 1) * pol.range.half_extent[i]);
  placeMarker();
}
function stopPolicy(rebuild = true) {
  if (pol?.markers) { pol.markers.forEach(m => scene.remove(m)); pol.markers[0].geometry.dispose(); pol.markers[0].material.dispose(); }
  pol = null;
  $('#joints').classList.remove('locked');
  $('#bTarget').hidden = $('#bPolicyStop').hidden = true;
  $('#policyInfo').textContent = 'Policy stopped. The joints are yours again.';
  if (rebuild && robot) buildSim().catch(e => showError(friendly(e)));
}
$('#bPolicy').onclick = () => $('#policyInput').click();
$('#policyInput').onchange = e => {
  const l = Array.from(e.target.files, f => [f.name, f]);
  e.target.value = '';
  if (l.length) loadPolicy(l).catch(err => showError(friendly(err)));
};
$('#bTarget').onclick = newTarget;
$('#bPolicyStop').onclick = () => stopPolicy();
for (const b of document.querySelectorAll('[data-policy]')) b.onclick = async () => {
  try {
    const get = async p => { const r = await fetch(p); if (!r.ok) throw new Error(`Could not load the sample (${r.status}).`); return new Uint8Array(await r.arrayBuffer()); };
    const zoo = 'zoo/' + b.dataset.policy;
    await addFiles([[b.dataset.robot, await get('examples/' + b.dataset.robot)]]);
    await loadPolicy([['policy.json', await get(zoo + '/policy.json')], ['policy.onnx', await get(zoo + '/policy.onnx')]]);
    newTarget();
  } catch (e) { showError(friendly(e)); }
};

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
  lastTask = null;
  $('#bExport').disabled = true;
  say('robot', `${robot.name} is ready. Its joints: ${sim.controls.map(c => c.name).join(', ') || 'none'}.`);
  if (store.get('trainJob:' + robot.name)) watchJob(robot.name);   // a training job started earlier for this robot
}

// ------------------------------------------------------------------ chat box: tasks in the command language (js/task.js)
function say(who, text) {
  const li = Object.assign(document.createElement('li'), { className: who, textContent: text });
  $('#chatLog').appendChild(li);
  li.scrollIntoView({ block: 'nearest' });
}
const fmt = (c, v) => c.kind === 'angle' ? `${(v * 180 / Math.PI).toFixed(0)}°` : `${+v.toFixed(3)} ${c.kind === 'speed' ? (c.max === 1 ? 'm/s' : 'rad/s') : 'm'}`;
function runTask(text) {
  if (!sim) return say('error', 'Load a robot first, then tell it what to do.');
  say('me', text);
  let moves;
  try { moves = parseMoves(text); } catch (e) { return say('error', friendly(e)); }
  if (moves) return runMoves(moves, text);
  let steps;
  try { steps = parseTask(text, sim.controls); } catch (e) { return say('error', friendly(e)); }
  const byName = Object.fromEntries(sim.controls.map(c => [c.name, c]));
  say('robot', steps.map((s, i) => `${i + 1}. ` + (Object.keys(s.targets).length
    ? Object.entries(s.targets).map(([n, v]) => `${n} → ${fmt(byName[n], v)}`).join(', ') : 'wait') + ` (${s.duration} s)`).join('\n'));
  if (pol) stopPolicy();
  task = { sched: schedule(steps, sim.controls, Array.from(sim.data.ctrl)), t0: sim.data.time, text, lastSync: 0 };
  running = true;
  updateBar();
}
// Walking commands: play them with the walking policy, or train one first on GitHub Actions.
let pendingMoves = null;
function runMoves(moves, text) {
  say('robot', moves.map((m, i) => `${i + 1}. ${m.kind}${m.kind === 'walk' ? ` ${m.amount} m` : m.kind === 'turn' ? ` ${Math.round(m.amount * 180 / Math.PI)}°` : m.kind === 'stand' ? ` ${m.amount} s` : ''}`).join('\n'));
  if (pol?.loco) {                                // starts from where the robot is now; Reset puts it back
    if (pol.json.commands.velocity.forward[1] <= 0 && moves.some(m => m.kind === 'walk' || m.kind === 'turn'))
      return say('error', 'This policy was trained only to jump. Train again with a walk command to walk.');
    pol.plan = makePlan(moves, pol.json);
    running = true;
    return;
  }
  pendingMoves = moves;
  pendingText = text;
  const slow = slowJoints();
  if (slow.length && moves.some(m => m.kind === 'jump'))
    say('error', `Warning: joint damping in this URDF limits ${slow.map(([j, v]) => `${j} to ${v} rad/s`).join(', ')} at full effort. A jump needs about 5 rad/s, so it can't leave the ground. Lower <dynamics damping> in the URDF (real motors are about 0.5–5), then upload it again.`);
  showTrain();
  const only = moves.every(m => m.kind === 'jump' || m.kind === 'stand');
  say('robot', `${robot.name} has no policy for this yet. ${only ? 'A jump policy (jump and land) trains in about 1–2 hours' : 'One policy learns to walk, turn and jump; it usually takes several hours'} on GitHub Actions (CPU). Connect GitHub in the panel (3 · Policy) and press “Start training”. I'll load it and do this when it is ready.`);
}
let pendingText = '';
// leg joints whose damping caps their speed (effort / damping) below 4 rad/s: [[name, rad/s]]
function slowJoints() {
  return [...new DOMParser().parseFromString(robot.robotXml, 'text/xml').getElementsByTagName('joint')].flatMap(j => {
    const d = Number(j.getAttribute('damping')), f = (j.getAttribute('actuatorfrcrange') || '').split(/\s+/).map(Number)[1];
    return d > 0 && f > 0 && f / d < 4 && /hip|knee|ankle|leg/i.test(j.getAttribute('name')) ? [[j.getAttribute('name'), +(f / d).toFixed(2)]] : [];
  });
}
// a job that learns only to jump and land: no walking commands, more jumps, 15 M steps (about 1.2 h on GitHub's runner);
// stiffer servos and twice the action range: a jump needs about twice body weight through the knees
// land_s: stand this long after each jump, and only then pay the landing bonus. jump_ref: the jump to follow, as
// [seconds, crouch amount]: crouch, stretch to push off, tuck in the air, absorb the landing, stand.
// With jump_ref the policy's clock counts from the jump command, so a jump does not depend on when it is asked for.
const JUMP_ONLY = { command_mix: { stand: 0.3, jump: 0.7 }, commands: { forward: [0, 0], turn: [0, 0] }, jump_s: 0.8,
                    land_s: 3.5, episode_s: 20,
                    jump_ref: [[0, 0], [0.3, 1], [0.4, 1], [0.47, -0.8], [0.65, -0.8], [0.8, 0.4], [1.1, 0.7], [1.6, 0.3], [2.2, 0]],
                    pd_scale: 2, action: { type: 'position', mode: 'absolute', scale: 0.5 }, train: { steps: 15000000 } };

// ------------------------------------------------------------------ training on GitHub Actions (js/train.js)
const store = { get: k => { try { return localStorage.getItem(k); } catch { return null; } },
                set: (k, v) => { try { v == null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch {} } };
function showTrain() {
  $('#trainBox').hidden = false;
  $('#ghRepo').value ||= store.get('ghRepo') || train.siteRepo() || '';
  $('#ghToken').value ||= store.get('ghToken') || '';
}
const trainInfo = t => { $('#trainInfo').textContent = t; };
$('#bForget').onclick = () => { store.set('ghToken', null); $('#ghToken').value = ''; trainInfo('Token removed from this browser.'); };
$('#bTrain').onclick = async () => {
  const token = $('#ghToken').value.trim(), repo = $('#ghRepo').value.trim();
  if (!robot) return trainInfo('Load a robot first.');
  if (!/^[\w.-]+\/[\w.-]+$/.test(repo)) return trainInfo('Repository: owner/repo, for example srivatsa-dotcom/mujuco-interface.');
  if (!token) return trainInfo('Paste a GitHub token first.');
  store.set('ghToken', token); store.set('ghRepo', repo);
  $('#bTrain').disabled = true;
  try {
    trainInfo('Uploading the robot…');
    // only the URDF and the meshes it uses: a package folder can hold large worlds
    const list = await Promise.all([robot.urdfPath, ...robot.meshFiles].map(async p => [p, await bytesOf(files.get(p))]));
    const jumpOnly = pendingMoves?.every(m => m.kind === 'jump' || m.kind === 'stand');
    const job = await train.start(token, repo, list, robot.urdfPath, pendingText || 'walk, turn and jump', jumpOnly ? JUMP_ONLY : {});
    store.set('trainJob:' + robot.name, JSON.stringify({ repo, job, text: pendingText }));
    say('robot', `Training started (${job}). I'll check every minute; you can close the page and load the same robot later.`);
    watchJob(robot.name);
  } catch (e) { trainInfo(friendly(e)); } finally { $('#bTrain').disabled = false; }
};
let watching = null;
async function watchJob(name) {
  clearTimeout(watching);
  const saved = JSON.parse(store.get('trainJob:' + name) || 'null'), token = store.get('ghToken');
  if (!saved || !token || robot?.name !== name) return;
  showTrain();
  try {
    const st = await train.status(token, saved.repo, saved.job);
    const pct = st.target_steps ? ` ${Math.floor(100 * st.steps / st.target_steps)}%` : '';
    trainInfo(`${saved.job}: ${st.state}${pct}${st.error ? ' — ' + st.error : ''}${st.warnings?.length ? ' — ' + st.warnings.join(' ') : ''}`);
    if (st.url) { const a = Object.assign(document.createElement('a'), { href: st.url, target: '_blank', rel: 'noopener', textContent: ' (see the job)' }); $('#trainInfo').append(a); }
    if (st.state === 'failed') { store.set('trainJob:' + name, null); return say('error', `Training failed: ${st.error || 'see the job on GitHub'}`); }
    if (st.state === 'done') {
      store.set('trainJob:' + name, null);
      await loadPolicy(await train.fetchPolicy(token, saved.repo, saved.job));
      const ev = st.eval || {};
      say('robot', `Training finished: ${st.steps} steps, ${Math.round(st.minutes)} min. Test: fell in ${Math.round(100 * (ev.fall_rate ?? 0))}% of runs, jumped ${Math.round(100 * (ev.jump_height_m ?? 0))} cm` + (pol.json.commands.velocity.forward[1] > 0 ? `, walked ${(ev.distance_m ?? 0).toFixed(1)} m.` : '.'));
      const moves = pendingMoves || (saved.text && parseMoves(saved.text));
      pendingMoves = null;
      if (moves) runMoves(moves, saved.text);
      return;
    }
  } catch (e) { trainInfo(friendly(e)); }
  watching = setTimeout(() => watchJob(name), 60_000);
}

// Called before every physics step: set the actuators to where the plan says they should be now.
function playTask() {
  const t = sim.data.time - task.t0;
  targetsAt(task.sched, t).forEach((v, i) => { sim.data.ctrl[i] = v; });
  if (t >= task.sched.total) { lastTask = task; $('#bExport').disabled = false; endTask(`Done in ${task.sched.total} s. Export it for the real robot with “Export ROS 2 script”.`); }
  else if (performance.now() - task.lastSync > 200) { task.lastSync = performance.now(); renderJoints(); }   // show the sliders moving
}
function endTask(msg) { task = null; renderJoints(); say('robot', msg); }

$('#chatForm').onsubmit = e => {
  e.preventDefault();
  const text = $('#chatText').value.trim();
  if (text) { runTask(text); $('#chatText').value = ''; }
};
$('#chatText').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('#chatForm').requestSubmit(); } };
$('#bExport').onclick = () => {
  if (!lastTask || !sim) return;
  const a = Object.assign(document.createElement('a'), {
    href: URL.createObjectURL(new Blob([rosScript(lastTask.sched, sim.controls, robot.name, lastTask.text)], { type: 'text/x-python' })),
    download: `${robot.name}_task.py`,
  });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
function setChat(open) {
  $('#chat').hidden = !open;
  $('#bChat').setAttribute('aria-expanded', String(open));
  try { localStorage.setItem('chatClosed', open ? '' : '1'); } catch {}
  if (open) $('#chatText').focus({ preventScroll: true });
}
$('#bChat').onclick = () => setChat($('#chat').hidden);
$('#bChatClose').onclick = () => setChat(false);
try { if (localStorage.getItem('chatClosed')) setChat(false); } catch {}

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
    input.oninput = () => { if (task) endTask('Stopped: you moved a slider.'); sim.data.ctrl[i] = +input.value; show(); };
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
  if (await setWorld(w)) {                                    // keep the last world that worked
    customWorld = w; showWorld();
    try { await saved('readwrite', s => s.put({ ...w, saved: Date.now() })); } catch { showError('This world works, but the browser would not save it for next time.'); }
    showSaved();
  }
}

// ---- worlds saved in this browser (IndexedDB), listed under "My worlds"
const db = new Promise((res, rej) => {
  const r = indexedDB.open('urdf-to-mujoco', 1);
  r.onupgradeneeded = () => r.result.createObjectStore('worlds', { keyPath: 'name' });   // same file name = updated world
  r.onsuccess = () => res(r.result);
  r.onerror = () => rej(r.error);
});
async function saved(mode, fn) {
  const tx = (await db).transaction('worlds', mode), req = fn(tx.objectStore('worlds'));
  return new Promise((res, rej) => { tx.oncomplete = () => res(req.result); tx.onerror = () => rej(tx.error); });
}
async function showSaved() {
  let list = [];
  try { list = (await saved('readonly', s => s.getAll())).sort((a, b) => b.saved - a.saved); } catch { /* storage blocked: no list */ }
  $('#savedWorlds').hidden = !list.length;
  $('#savedList').replaceChildren(...list.map(w => {
    const li = document.createElement('li');
    li.innerHTML = '<button class="link"></button><button class="del" aria-label="Delete">×</button>';
    li.firstChild.textContent = w.name;
    li.firstChild.title = 'Saved ' + new Date(w.saved).toLocaleString();
    li.firstChild.onclick = async () => { hideError(); if (await setWorld(w)) { customWorld = w; showWorld(); } };
    li.lastChild.setAttribute('aria-label', 'Delete ' + w.name);
    li.lastChild.onclick = async () => { if (confirm(`Delete the saved world ${w.name}?`)) { await saved('readwrite', s => s.delete(w.name)); showSaved(); } };
    return li;
  }));
}
showSaved();

// ---- hide or show the side panel
function setPanel(open) {
  document.body.classList.toggle('panel-closed', !open);
  $('#bPanel').setAttribute('aria-expanded', String(open));
  $('#bPanel').title = open ? 'Hide panel' : 'Show panel';
  try { localStorage.setItem('panelClosed', open ? '' : '1'); } catch {}
}
$('#bPanel').onclick = () => setPanel(document.body.classList.contains('panel-closed'));
try { if (localStorage.getItem('panelClosed')) setPanel(false); } catch {}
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
$('#bZoomIn').onclick = () => zoom(0.5);
$('#bZoomOut').onclick = () => zoom(-0.5);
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
