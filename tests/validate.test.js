// Exported MJCF must load in real MuJoCo. Needs `pip install mujoco`; skipped without it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { DOMParser } from '@xmldom/xmldom';
globalThis.DOMParser = DOMParser;
const SDF = await import('../js/sdf_adapter.js');
const MJ = await import('../js/mjcf_adapter.js');

const hasMujoco = spawnSync('python3', ['-c', 'import mujoco']).status === 0;
test('exported MJCF loads in MuJoCo', { skip: !hasMujoco && 'python mujoco not installed' }, () => {
  const dir = mkdtempSync(join(tmpdir(), 'mjcf-')), files = [];
  const exdir = new URL('../examples/', import.meta.url);
  for (const f of readdirSync(exdir)) {
    const text = readFileSync(new URL(f, exdir), 'utf8');
    const scene = f.endsWith('.world') ? SDF.toScene(text) : MJ.toScene(text);
    const out = join(dir, f.replace(/\.\w+$/, '') + (f.endsWith('.world') ? '.from_sdf.xml' : '.roundtrip.xml'));
    writeFileSync(out, MJ.fromScene(scene).text); files.push(out);
  }
  const r = spawnSync('python3', [new URL('../tools/validate_mjcf.py', import.meta.url).pathname, ...files], { encoding: 'utf8' });
  assert.equal(r.status, 0, r.stdout + r.stderr);
});
