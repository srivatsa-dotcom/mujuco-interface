// Browser port of mjpipe/obs.py + mjpipe/kinematics.py. tests/policy.test.js checks it against vectors
// written by the Python code (tests/fixtures/arm6_obs.json), so the player feeds the policy what training did.

const rpy = (r, p, y) => {
  const [cr, sr, cp, sp, cy, sy] = [Math.cos(r), Math.sin(r), Math.cos(p), Math.sin(p), Math.cos(y), Math.sin(y)];
  return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]];
};
const axisAngle = (axis, q) => {
  const n = Math.hypot(...axis), [x, y, z] = axis.map(v => v / n), s = Math.sin(q), c = 1 - Math.cos(q);
  const K = [[0, -z, y], [z, 0, -x], [-y, x, 0]];
  const KK = mul(K, K);
  return [0, 1, 2].map(i => [0, 1, 2].map(j => (i === j ? 1 : 0) + s * K[i][j] + c * KK[i][j]));
};
const mul = (A, B) => A.map(r => [0, 1, 2].map(j => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
const apply = (R, v) => R.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);

// End-effector positions in the base frame, concatenated: [x1, y1, z1, x2, ...].
export const fk = (kin, qByName) => kin.ees.flatMap(e => chainFk(e.chain, qByName));
function chainFk(chain, qByName) {
  let R = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], p = [0, 0, 0];
  for (const j of chain) {
    p = p.map((v, i) => v + apply(R, j.xyz)[i]);
    R = mul(R, rpy(...j.rpy));
    const q = qByName[j.joint] ?? 0;
    if (j.type === 'revolute' || j.type === 'continuous') R = mul(R, axisAngle(j.axis, q));
    else if (j.type === 'prismatic') p = p.map((v, i) => v + apply(R, j.axis.map(a => a * q))[i]);
  }
  return p;
}

export function rawTerms(policy, q, qd, target, lastAction, jointTarget) {
  const ee = fk(policy.kinematics, Object.fromEntries(policy.joints.map((j, i) => [j, q[i]])));
  return { joint_pos: q, joint_vel: qd, ee_pos: ee, target, ee_to_target: target.map((t, i) => t - ee[i]),
           last_action: lastAction, joint_target: jointTarget };
}

export function buildObs(policy, raw) {
  const out = [];
  for (const t of policy.observation) {
    const v = raw[t.name];
    if (!v || v.length !== t.size) throw new Error(`observation ${t.name} has ${v?.length} values, policy.json says ${t.size}`);
    v.forEach((x, i) => out.push((x - (Array.isArray(t.offset) ? t.offset[i] : t.offset)) * t.scale));
  }
  return Float32Array.from(out);
}

export function actionToTarget(policy, action, prevTarget) {
  const a = policy.action;
  const base = a.mode === 'integrate' ? prevTarget : policy.default_pose;
  return base.map((b, i) => {
    const [lo, hi] = policy.joint_limits[i];
    return Math.min(hi, Math.max(lo, b + Math.min(a.clip, Math.max(-a.clip, action[i])) * a.scale));
  });
}
