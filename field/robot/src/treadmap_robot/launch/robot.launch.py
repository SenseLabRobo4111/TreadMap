"""Runs all day on the robot: the guard, the dead-man button of the gamepad and the watch on the load of the computer.

ros2 launch treadmap_robot robot.launch.py
ros2 launch treadmap_robot robot.launch.py keyboard:=true      the button is then started in a terminal of its own
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    gamepad = UnlessCondition(LaunchConfiguration("keyboard"))
    return LaunchDescription(
        [
            DeclareLaunchArgument("keyboard", default_value="false"),
            Node(package="treadmap_robot", executable="guard", output="screen", emulate_tty=True),
            Node(package="treadmap_robot", executable="load", output="log"),
            Node(package="joy", executable="joy_node", condition=gamepad, parameters=[{"autorepeat_rate": 20.0, "deadzone": 0.1}]),
            Node(package="treadmap_robot", executable="button", output="screen", condition=gamepad),
        ]
    )
