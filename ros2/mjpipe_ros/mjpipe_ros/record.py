"""Validation recorder: sends the targets of schedule.json to the policy node and records /joint_states.

Waits until the robot is still for `settle` s (the policy holds the first target), then plays the schedule
and writes {q0, t, q, qd} to `out`. mjpipe validate replays the same schedule in MuJoCo from q0."""
import json

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState


class Recorder(Node):
    def __init__(self):
        super().__init__("mjpipe_record")
        self.sched = json.load(open(self.declare_parameter("schedule", "").value))
        self.out = self.declare_parameter("out", "gazebo_run.json").value
        self.settle = self.declare_parameter("settle", 3.0).value
        self.joints = self.sched["joints"]
        self.pub = self.create_publisher(PointStamped, "/policy_node/target", 10)
        self.create_subscription(JointState, "/joint_states", self.on_state, 10)
        self.state, self.still_since, self.t0, self.rows = None, None, None, []
        self.create_timer(1.0 / self.sched["rate_hz"], self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_state(self, m):
        idx = {n: i for i, n in enumerate(m.name)}
        if all(j in idx for j in self.joints):
            self.state = ([m.position[idx[j]] for j in self.joints], [m.velocity[idx[j]] for j in self.joints])

    def send(self, p):
        m = PointStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.point.x, m.point.y, m.point.z = map(float, p)
        self.pub.publish(m)

    def tick(self):
        if self.state is None:
            return
        now, (q, qd) = self.now(), self.state
        if self.t0 is None:
            self.send(self.sched["settle_target"])
            if np.max(np.abs(qd)) > 0.02:
                self.still_since = None
            elif self.still_since is None:
                self.still_since = now
            elif now - self.still_since >= self.settle:
                self.t0, self.q0 = now, q
                self.get_logger().info("robot is still: playing the schedule")
            return
        t = now - self.t0
        seg = min(int(t // self.sched["segment_s"]), len(self.sched["targets"]) - 1)
        self.send(self.sched["targets"][seg])
        self.rows.append((t, q, qd))
        if t >= self.sched["segment_s"] * len(self.sched["targets"]):
            with open(self.out, "w") as f:
                json.dump({"source": "gazebo", "q0": self.q0, "t": [r[0] for r in self.rows],
                           "q": [r[1] for r in self.rows], "qd": [r[2] for r in self.rows]}, f)
            self.get_logger().info(f"wrote {self.out}")
            raise SystemExit


def main():
    rclpy.init()
    node = Recorder()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
