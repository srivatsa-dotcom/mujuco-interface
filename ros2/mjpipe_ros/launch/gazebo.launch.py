"""Gazebo Harmonic (headless by default) + ros2_control + the policy node, from a folder made by
`mjpipe gen-gazebo <run> --out <bundle>`:  ros2 launch mjpipe_ros gazebo.launch.py bundle:=<bundle>
Add record:=true to play <bundle>/schedule.json and write <bundle>/gazebo_run.json for mjpipe validate."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def setup(ctx):
    b = os.path.abspath(LaunchConfiguration("bundle").perform(ctx))
    gui = LaunchConfiguration("gui").perform(ctx) == "true"
    record = LaunchConfiguration("record").perform(ctx) == "true"
    urdf = open(os.path.join(b, "robot_gz.urdf")).read().replace("__CONTROLLERS__", os.path.join(b, "controllers.yaml"))
    sim = {"use_sim_time": True}
    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(FindPackageShare("ros_gz_sim").perform(ctx), "launch", "gz_sim.launch.py")),
        launch_arguments=[("gz_args", f"-r -v 2 {'' if gui else '-s '}{os.path.join(b, 'world.sdf')}"), ("on_exit_shutdown", "true")])
    spawn = Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-topic", "robot_description", "-name", "robot"])
    controllers = Node(package="controller_manager", executable="spawner", output="screen",
                       arguments=["joint_state_broadcaster", "pid_controller"])
    policy = Node(package="mjpipe_ros", executable="policy_node", output="screen",
                  parameters=[os.path.join(b, "policy_node.yaml"), {"policy": os.path.join(b, "policy.json"), **sim}])
    nodes = [
        gz,
        Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[{"robot_description": urdf, **sim}]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", parameters=[{"config_file": os.path.join(b, "bridge.yaml"), **sim}]),
        spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[controllers])),
        RegisterEventHandler(OnProcessExit(target_action=controllers, on_exit=[policy])),
    ]
    if record:
        rec = Node(package="mjpipe_ros", executable="record", output="screen",
                   parameters=[{"schedule": os.path.join(b, "schedule.json"), "out": os.path.join(b, "gazebo_run.json"), **sim}])
        nodes += [RegisterEventHandler(OnProcessExit(target_action=controllers, on_exit=[rec])),
                  RegisterEventHandler(OnProcessExit(target_action=rec, on_exit=[Shutdown()]))]
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("bundle", description="folder made by mjpipe gen-gazebo"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("record", default_value="false"),
        OpaqueFunction(function=setup),
    ])
