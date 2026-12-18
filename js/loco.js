// Walking robots: the chat's movement words and the observation of mjpipe/loco.py. Pure, no page access.
//
//   walk 3 m / walk 3 meters / walk forward 2    walk until the body has moved that far
//   turn 90 / turn left 90 / turn right 45       turn on the spot by that many degrees
//   jump                                          one jump, then stand to land
//   stand / stand 2 / wait 2                      stand still (1 s, or that many seconds)
// Steps are separated by "and", "then", "," or ";": "walk 3 meters and jump".

const WORDS = /^(walk|go|move|run|turn|rotate|jump|hop|stand|stop|wait)\b/;

// Text -> [{ kind: 'walk'|'turn'|'jump'|'stand', amount, text }], or null if the text is not about moving around.
export function parseMoves(text) {
  const parts = text.toLowerCase().split(/\n|[,;]|\bthen\b|\band\b/).map(s => s.trim().replace(/[.!]+$/, '')).filter(Boolean);
  if (!parts.length || !parts.every(p => WORDS.test(p.replace(/^(please|now)\s+/, '')))) return null;
  return parts.map(raw => {
    const p = raw.replace(/^(please|now)\s+/, ''), num = p.match(/(-?[\d.]+)/), n = num ? Number(num[1]) : null;
    if (/^(walk|go|move|run)/.test(p)) {
      if (/back/.test(p)) throw new Error('This policy only walks forwards. Turn 180 first, then walk.');
      const cm = /\bcm\b|centimet/.test(p) ? 0.01 : 1;
      if (!(n > 0)) throw new Error(`How far? Try “walk 3 m”.`);
      return { kind: 'walk', amount: n * cm, text: raw };
    }
    if (/^(turn|rotate)/.test(p)) {
      const deg = n ?? 90, sign = /right/.test(p) ? -1 : 1;
      return { kind: 'turn', amount: sign * deg * Math.PI / 180, text: raw };
    }
    if (/^(jump|hop)/.test(p)) return { kind: 'jump', amount: 1, text: raw };
    return { kind: 'stand', amount: n > 0 ? n : 1, text: raw };
  });
}

// Closed-loop player for the steps: every control period it returns the command [forward m/s, turn rad/s, jump].
// `pose` = { x, y, yaw, t } of the robot's base now. Returns null when every step is done.
export function makePlan(steps, policy) {
  const c = policy.commands.velocity, speed = Math.min(0.5, c.forward[1]), turn = Math.min(0.6, c.turn[1]);
  const jumpS = policy.jump_s ?? 0.6;
  let i = -1, start = null;
  const plan = { steps, current: null, log: [] };
  plan.command = pose => {
    for (;;) {
      if (start === null) {
        if (++i >= steps.length) { plan.current = null; return null; }
        start = { ...pose };
        plan.current = steps[i];
      }
      const s = steps[i], dt = pose.t - start.t;
      let cmd = null;
      if (s.kind === 'walk') {
        const d = Math.hypot(pose.x - start.x, pose.y - start.y);
        if (d < s.amount && dt < s.amount / speed * 3 + 5) cmd = [speed, 0, 0];
        else plan.log.push(`${s.text}: moved ${d.toFixed(2)} m in ${dt.toFixed(1)} s`);
      } else if (s.kind === 'turn') {
        start.turned = (start.turned ?? 0) + wrap(pose.yaw - (start.lastYaw ?? start.yaw));
        start.lastYaw = pose.yaw;
        if (Math.abs(start.turned) < Math.abs(s.amount) && dt < Math.abs(s.amount) / turn * 3 + 5) cmd = [0, Math.sign(s.amount) * turn, 0];
        else plan.log.push(`${s.text}: turned ${(start.turned * 180 / Math.PI).toFixed(0)}°`);
      } else if (s.kind === 'jump') {
        start.peak = Math.max(start.peak ?? 0, pose.z - start.z);
        if (dt < jumpS) cmd = [0, 0, 1];
        else if (dt < jumpS + 1.5) cmd = [0, 0, 0];
        else plan.log.push(`${s.text}: rose ${(start.peak * 100).toFixed(0)} cm`);
      } else if (dt < s.amount) cmd = [0, 0, 0];
      else plan.log.push(`${s.text}: done`);
      if (cmd) return cmd;
      start = null;
    }
  };
  return plan;
}
const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));

// quaternion (w x y z) -> rotation matrix rows
const quatMat = ([w, x, y, z]) => [
  [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];

// Port of mjpipe/loco.py raw_terms. qpos/qvel: the freejoint (7 + 6 values) then the policy joints.
// t: time since the policy started, or for a policy with jump_clock, since the last jump command started.
export function locoRaw(policy, qpos, qvel, lastAction, command, t) {
  const R = quatMat(qpos.slice(3, 7)), tr = v => [0, 1, 2].map(j => R[0][j] * v[0] + R[1][j] * v[1] + R[2][j] * v[2]);
  // jump policies: t is the time since the jump command started; the clock runs half a turn and then stays
  const ph = policy.jump_clock ? Math.PI * Math.min(t, policy.jump_clock) / policy.jump_clock : 2 * Math.PI * t / policy.gait_period;
  return { base_height: [qpos[2]], gravity: tr([0, 0, -1]), base_lin_vel: tr(qvel.slice(0, 3)), base_ang_vel: qvel.slice(3, 6),
           joint_pos: qpos.slice(7), joint_vel: qvel.slice(6), last_action: lastAction, command, clock: [Math.sin(ph), Math.cos(ph)] };
}
export const yawOf = ([w, x, y, z]) => Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
