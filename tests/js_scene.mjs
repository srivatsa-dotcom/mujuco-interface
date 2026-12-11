// Builds the training scene the way the website does, for tests/test_scene.py:
//   node tests/js_scene.mjs robot.urdf '{"joint": [kp, kd]}' lift fixed  ->  scene MJCF on stdout
import { readFileSync } from 'node:fs';
import { DOMParser, XMLSerializer } from '@xmldom/xmldom';
globalThis.DOMParser = class { parseFromString(s, t) { return new DOMParser().parseFromString(s, t); } };
globalThis.XMLSerializer = XMLSerializer;
const { prepareUrdf, buildScene } = await import('../js/robot.js');
const [urdf, pd, lift, fixed] = process.argv.slice(2);
const mj = await (await import('@mujoco/mujoco')).default();
mj.FS.mkdirTree('/r');
mj.FS.writeFile('/r/robot.urdf', prepareUrdf(readFileSync(urdf, 'utf8'), []).urdf);
const m = mj.MjModel.from_xml_path('/r/robot.urdf');
mj.mj_saveLastXML('/r/robot.xml', m);
process.stdout.write(buildScene(new TextDecoder().decode(mj.FS.readFile('/r/robot.xml')), { fixed: fixed === 'true', lift: +lift, pd: JSON.parse(pd) }).xml);
