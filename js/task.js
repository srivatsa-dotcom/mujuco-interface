// The chat box's command language: text -> a timed plan of joint targets that the simulation plays
// and that is exported, waypoint for waypoint, as a ROS 2 script for the real robot. Pure, no page access.
//
//   elbow to 45                 a joint to an angle (degrees), position (m) or speed (rad/s, m/s), in 2 s
//   elbow to 1.2 rad in 3 s     other units: rad, deg, m, cm, mm; "in N s" sets how long the move takes
//   shoulder pitch to 30 and elbow to -60     several joints in one step ("and")
//   wheel to 5                  every joint whose name contains "wheel"
//   wait 2                      hold for 2 seconds
//   home / stop                 all joints to their start position / all speeds to 0
// Steps go on separate lines, or are separated by "," ";" or "then".

const MOVE_TIME = 2;   // seconds a step takes without "in N s"
const norm = s => s.toLowerCase().replace(/[\s_-]+/g, '_');

function joints(name, controls) {
  const n = norm(name), exact = controls.filter(c => norm(c.name) === n);
  return exact.length ? exact : controls.filter(c => norm(c.name).includes(n));
}

function value(num, unit, c, jointName) {
  let v = Number(num);
  unit = (unit || '').toLowerCase();
  if (c.kind === 'angle') v *= unit.startsWith('rad') ? 1 : Math.PI / 180;
  else if (c.kind === 'position') v *= unit === 'cm' ? .01 : unit === 'mm' ? .001 : 1;
  const show = x => c.kind === 'angle' ? `${(x * 180 / Math.PI).toFixed(0)}°` : `${+x.toFixed(3)}${c.kind === 'speed' ? '' : ' m'}`;
  if (v < c.min - 1e-9 || v > c.max + 1e-9) throw new Error(`${jointName} can only go from ${show(c.min)} to ${show(c.max)}.`);
  return v;
}

// Text -> steps: [{ text, duration, targets: { jointName: value } }]. Throws a message that names the bad step.
export function parseTask(text, controls) {
  const parts = text.split(/\n|[,;]|\bthen\b/i).map(s => s.trim().replace(/[.!]+$/, '')).filter(Boolean);
  if (!parts.length) throw new Error('Type a task, for example: elbow to 45, wait 1, home');
  if (!controls.length) throw new Error('This robot has no joints to move.');
  return parts.map(part => {
    const t = part.toLowerCase();
    let m = t.match(/^(?:wait|pause|sleep)\s+([\d.]+)\s*(?:s|sec|secs|seconds?)?$/);
    if (m) return { text: part, duration: Number(m[1]), targets: {} };
    const tail = t.match(/\s+(?:in|over|for)\s+([\d.]+)\s*(?:s|sec|secs|seconds?)?$/);
    const body = tail ? t.slice(0, tail.index) : t;
    if (/^(home|reset|go home|center|centre)$/.test(body)) return { text: part, duration: tail ? Number(tail[1]) : MOVE_TIME, targets: Object.fromEntries(controls.map(c => [c.name, c.value])) };
    if (/^(stop|halt)$/.test(body)) return { text: part, duration: tail ? Number(tail[1]) : 0.5, targets: Object.fromEntries(controls.filter(c => c.kind === 'speed').map(c => [c.name, 0])) };
    const duration = tail ? Number(tail[1]) : MOVE_TIME;
    const targets = {};
    for (const move of body.split(/\s+and\s+/)) {
      m = move.match(/^(?:move\s+|set\s+|turn\s+|spin\s+)?(.+?)\s+(?:to|=|at)\s+(-?[\d.]+)\s*(°|deg|degrees?|rad|radians?|m|cm|mm|rad\/s|m\/s)?$/);
      if (!m) throw new Error(`I don't understand “${part}”. Try “elbow to 45”, “wait 1” or “home”.`);
      const found = joints(m[1], controls);
      if (!found.length) throw new Error(`There is no joint called “${m[1]}”. Joints: ${controls.map(c => c.name).join(', ')}.`);
      for (const c of found) targets[c.name] = value(m[2], m[3] === '°' ? 'deg' : m[3], c, c.name);
    }
    if (!(duration > 0)) throw new Error(`“${part}”: the time must be more than 0 seconds.`);
    return { text: part, duration, targets };
  });
}

// Steps -> a schedule: the target of every joint at the end of each step, starting from `start` (current values).
// Between waypoints the targets change in a straight line, in the simulation and on the real robot alike.
export function schedule(steps, controls, start) {
  let t = 0, at = controls.map((c, i) => start[i]);
  const points = [{ t: 0, values: at }];
  for (const s of steps) {
    at = controls.map((c, i) => c.name in s.targets ? s.targets[c.name] : at[i]);
    t += s.duration;
    points.push({ t, values: at });
  }
  return { points, total: t };
}

// The joint targets at time t of a schedule.
export function targetsAt(sched, t) {
  const p = sched.points;
  if (t >= sched.total) return p[p.length - 1].values;
  let i = 1;
  while (p[i].t < t) i++;
  const a = p[i - 1], b = p[i], f = b.t > a.t ? (t - a.t) / (b.t - a.t) : 1;
  return a.values.map((v, k) => v + (b.values[k] - v) * f);
}

// A ROS 2 (rclpy) script that sends the same schedule to the real robot through ros2_control:
// position joints as one JointTrajectory, speed joints (wheels) as timed Float64MultiArray commands.
export function rosScript(sched, controls, robotName, taskText) {
  const pos = controls.map((c, i) => [c, i]).filter(([c]) => c.kind !== 'speed');
  const vel = controls.map((c, i) => [c, i]).filter(([c]) => c.kind === 'speed');
  const f = x => +x.toFixed(5);
  const traj = sched.points.slice(1).map(p => `    (${f(p.t)}, [${pos.map(([, i]) => f(p.values[i])).join(', ')}]),`).join('\n');
  const speeds = sched.points.map(p => `    (${f(p.t)}, [${vel.map(([, i]) => f(p.values[i])).join(', ')}]),`).join('\n');
  return `#!/usr/bin/env python3
"""Play a task on the real ${robotName}, exactly as it ran in the MuJoCo simulation.

Task:
${taskText.split('\n').map(l => '    ' + l).join('\n')}

Made by URDF to MuJoCo. Needs ROS 2 and ros2_control on the robot, with:
  - a joint_trajectory_controller for the arm joints   (POSITION_TOPIC below)
  - a forward_command_controller for the wheel joints  (VELOCITY_TOPIC below)
Change the topic names to match your controllers, then run:  python3 ${robotName}_task.py

SAFETY: the robot moves from wherever it is now. Check the plan below, keep the
emergency stop in reach, and try it slowly first (SPEED below, e.g. 0.5 = half speed).
Joint values were checked against the URDF limits when the task was made.
"""
import time
import rclpy
from builtin_interfaces.msg import Duration
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

POSITION_TOPIC = '/joint_trajectory_controller/joint_trajectory'
VELOCITY_TOPIC = '/velocity_controller/commands'
SPEED = 1.0   # 1.0 = as in the simulation; smaller is slower

POSITION_JOINTS = ${JSON.stringify(pos.map(([c]) => c.name))}   # radians or metres
VELOCITY_JOINTS = ${JSON.stringify(vel.map(([c]) => c.name))}   # rad/s or m/s

# (seconds from start, joint targets) at the end of each step; targets change in a straight line between them
TRAJECTORY = [
${pos.length ? traj : ''}
]
WHEEL_SPEEDS = [
${vel.length ? speeds : ''}
]


def duration(seconds):
    return Duration(sec=int(seconds), nanosec=int((seconds % 1) * 1e9))


def speeds_at(t):
    for (t0, a), (t1, b) in zip(WHEEL_SPEEDS, WHEEL_SPEEDS[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
            return [x + (y - x) * f for x, y in zip(a, b)]
    return WHEEL_SPEEDS[-1][1]


def main():
    rclpy.init()
    node = rclpy.create_node('${robotName.replace(/\W/g, '_')}_task')
    pos_pub = node.create_publisher(JointTrajectory, POSITION_TOPIC, 10)
    vel_pub = node.create_publisher(Float64MultiArray, VELOCITY_TOPIC, 10)
    print('Plan:', *TRAJECTORY, *WHEEL_SPEEDS, sep='\\n  ')
    input('Press Enter to move the robot (Ctrl+C to cancel)... ')
    time.sleep(0.5)   # let the publishers connect

    if POSITION_JOINTS and TRAJECTORY:
        msg = JointTrajectory(joint_names=POSITION_JOINTS)
        msg.points = [JointTrajectoryPoint(positions=v, time_from_start=duration(t / SPEED)) for t, v in TRAJECTORY]
        pos_pub.publish(msg)

    total = ${f(sched.total)} / SPEED
    start = time.monotonic()
    try:
        while (t := time.monotonic() - start) < total:
            if VELOCITY_JOINTS:
                vel_pub.publish(Float64MultiArray(data=[v * SPEED for v in speeds_at(t * SPEED)]))
            time.sleep(0.02)
    finally:
        if VELOCITY_JOINTS:
            vel_pub.publish(Float64MultiArray(data=[0.0] * len(VELOCITY_JOINTS)))   # always stop the wheels
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
`;
}
