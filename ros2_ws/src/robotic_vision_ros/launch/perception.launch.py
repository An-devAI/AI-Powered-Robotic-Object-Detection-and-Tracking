from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_node(context):
    # Only explicit arguments override the YAML, including a custom params_file.
    overrides = {}
    for name in ("model_path", "image_topic", "device", "tracker", "classes"):
        value = LaunchConfiguration(name).perform(context)
        if value:
            overrides[name] = ParameterValue(value, value_type=str)
    return [
        Node(
            package="robotic_vision_ros",
            executable="vision_node",
            name="robotic_vision",
            output="screen",
            parameters=[
                LaunchConfiguration("params_file").perform(context),
                overrides,
            ],
        )
    ]


def generate_launch_description():
    share = get_package_share_directory("robotic_vision_ros")
    config = PathJoinSubstitution([share, "config", "perception.yaml"])
    arguments = [DeclareLaunchArgument("params_file", default_value=config)]
    arguments.extend(
        DeclareLaunchArgument(name, default_value="", description="Empty: use params_file value")
        for name in ("model_path", "image_topic", "device", "tracker", "classes")
    )
    return LaunchDescription([*arguments, OpaqueFunction(function=launch_node)])
