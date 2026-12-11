"""Generic policy node: policy.json + policy.onnx -> joint position targets for ros2_control.

Subscribes to /joint_states and ~/target (geometry_msgs/PointStamped, base frame). Publishes at control_hz to
  output:=pid_controller       control_msgs/MultiDOFCommand on /pid_controller/reference (PD from policy.json)
  output:=position_controller  std_msgs/Float64MultiArray on /position_controller/commands (robot's own PD)
Service ~/enable (std_srvs/SetBool). Holds the last target when disabled or when joint_states go stale."""
import rclpy
from control_msgs.msg import MultiDOFCommand
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import SetBool

from .runner import PolicyRunner, timed


class PolicyNode(Node):
    def __init__(self):
        super().__init__("policy_node")
        p = self.declare_parameter
        self.runner = PolicyRunner(p("policy", "").value, p("onnx", "").value or None, p("state_timeout", 0.1).value)
        self.output = p("output", "pid_controller").value
        if self.output == "pid_controller":
            self.pub = self.create_publisher(MultiDOFCommand, p("command_topic", "/pid_controller/reference").value, 10)
        elif self.output == "position_controller":
            self.pub = self.create_publisher(Float64MultiArray, p("command_topic", "/position_controller/commands").value, 10)
        else:
            raise ValueError("output must be pid_controller or position_controller")
        self.base = self.runner.policy["kinematics"]["base"]
        self.create_subscription(JointState, "/joint_states", self.on_state, 10)
        self.create_subscription(PointStamped, "~/target", self.on_target, 10)
        self.create_service(SetBool, "~/enable", self.on_enable)
        self.runner.set_enabled(p("start_enabled", False).value)
        self.overruns = 0
        self.last_tick = None
        self.create_timer(self.runner.period, self.tick)
        pol = self.runner.policy
        self.get_logger().info(f"{pol['task']} for {pol['robot_class']}: {len(pol['joints'])} joints at {pol['control_hz']} Hz, "
                               f"output {self.output}, {'enabled' if self.runner.enabled else 'disabled (call ~/enable)'}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_state(self, m: JointState):
        try:
            self.runner.set_state(m.name, m.position, m.velocity, self.now())
        except KeyError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)

    def on_target(self, m: PointStamped):
        if m.header.frame_id and m.header.frame_id != self.base:
            self.get_logger().warn(f"target frame {m.header.frame_id} ignored: targets are in {self.base}", throttle_duration_sec=5.0)
        self.runner.target[:] = (m.point.x, m.point.y, m.point.z)

    def on_enable(self, req, res):
        self.runner.set_enabled(req.data)
        res.success, res.message = True, "enabled" if req.data else "disabled: holding pose"
        self.get_logger().info(res.message)
        return res

    def tick(self):
        now = self.now()
        if self.last_tick is not None and now - self.last_tick > 1.5 * self.runner.period:
            self.overruns += 1
            self.get_logger().warn(f"control tick late by {(now - self.last_tick - self.runner.period) * 1e3:.1f} ms "
                                   f"({self.overruns} so far)", throttle_duration_sec=2.0)
        self.last_tick = now
        (target, why), dt = timed(lambda: self.runner.step(now))
        if dt > self.runner.period:
            self.overruns += 1
            self.get_logger().warn(f"policy step took {dt * 1e3:.1f} ms, over the {self.runner.period * 1e3:.0f} ms period", throttle_duration_sec=2.0)
        if why:
            self.get_logger().info(why, throttle_duration_sec=5.0)
        if target is None:
            return
        if self.output == "pid_controller":
            m = MultiDOFCommand()
            m.dof_names = list(self.runner.policy["joints"])
            m.values = [float(v) for v in target]
            m.values_dot = [0.0] * len(target)    # D acts on joint velocity, as in training
        else:
            m = Float64MultiArray(data=[float(v) for v in target])
        self.pub.publish(m)


def main():
    rclpy.init()
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
