import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { buildObs } from '../js/policy.js';
import { parseMoves, makePlan, locoRaw } from '../js/loco.js';

const { policy, cases } = JSON.parse(readFileSync(new URL('./fixtures/humanoid_obs.json', import.meta.url)));

test('browser walking observation equals training', () => {
  for (const c of cases) {
    const o = buildObs(policy, locoRaw(policy, c.qpos, c.qvel, c.last_action, c.command, c.t));
    o.forEach((v, i) => assert.ok(Math.abs(v - c.obs[i]) < 1e-4, `obs[${i}]: ${v} vs ${c.obs[i]}`));
  }
});

test('a jump policy clock counts from the jump command and stops after jump_clock', () => {
  const p = { jump_clock: 2.4, gait_period: 0.8 }, q = [0, 0, 1, 1, 0, 0, 0], v = [0, 0, 0, 0, 0, 0];
  const clock = t => locoRaw(p, q, v, [], [0, 0, 0], t).clock;
  assert.deepEqual(clock(0), [0, 1]);
  assert.ok(Math.abs(clock(1.2)[0] - 1) < 1e-12);           // half way: a quarter turn
  assert.deepEqual(clock(1e9), clock(2.4));                  // no jump yet = long after one
});

test('chat words become moves', () => {
  assert.deepEqual(parseMoves('walk for 3 meters and jump').map(m => [m.kind, m.amount]), [['walk', 3], ['jump', 1]]);
  assert.deepEqual(parseMoves('turn right 45, stand 2').map(m => [m.kind, +m.amount.toFixed(3)]), [['turn', -0.785], ['stand', 2]]);
  assert.equal(parseMoves('elbow to 45'), null);           // joint tasks stay with js/task.js
  assert.throws(() => parseMoves('walk back 2 m'), /forwards/);
  assert.throws(() => parseMoves('walk'), /How far/);
});

test('the plan walks until the distance is covered, then jumps, then ends', () => {
  const plan = makePlan(parseMoves('walk 1 m and jump'), policy);
  let x = 0, t = 0, cmd, seen = [];
  while ((cmd = plan.command({ x, y: 0, z: 0.7, yaw: 0, t })) && t < 60) { seen.push(cmd.join()); x += cmd[0] * 0.02; t += 0.02; }
  assert.ok(x >= 1 && x < 1.02, `walked ${x}`);
  assert.ok(seen.includes('0,0,1'));
  assert.equal(cmd, null);
  assert.equal(plan.log.length, 2);
});
