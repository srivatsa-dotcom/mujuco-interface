import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { rawTerms, buildObs, actionToTarget } from '../js/policy.js';

const { policy, cases } = JSON.parse(readFileSync(new URL('./fixtures/arm6_obs.json', import.meta.url)));
const close = (a, b, tol, what) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < tol, `${what}[${i}]: ${v} vs ${b[i]}`));

test('browser observation equals the training observation', () => {
  for (const c of cases) close(buildObs(policy, rawTerms(policy, c.q, c.qd, c.target, c.last_action, c.joint_target)), c.obs, 1e-5, 'obs');
});

test('browser action mapping equals training', () => {
  for (const c of cases) close(actionToTarget(policy, c.action, c.joint_target), c.new_target, 1e-9, 'target');
});
