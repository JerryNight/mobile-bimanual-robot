"""Display the mobile bimanual robot model in RViz without simulation."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


# 显示时默认用收拢姿态（STOW），而不是 UR5e 全零位：
# 全零位下手臂会穿进底盘，而且左右只是旋转对称、看起来“一前一后”。
STOW_ZEROS = {
    'left_shoulder_pan_joint': -1.3,
    'left_shoulder_lift_joint': -0.17,
    'left_elbow_joint': 1.89,
    'left_wrist_1_joint': 0.13,
    'left_wrist_2_joint': -1.11,
    'left_wrist_3_joint': 1.2,
    'right_shoulder_pan_joint': -1.842,
    'right_shoulder_lift_joint': -2.972,
    'right_elbow_joint': -1.89,
    'right_wrist_1_joint': 3.012,
    'right_wrist_2_joint': 1.11,
    'right_wrist_3_joint': -0.854,
}


def generate_launch_description():
    package_share = get_package_share_directory('bimanual_description')
    xacro_file = os.path.join(
        package_share, 'urdf', 'bimanual_robot.urdf.xacro'
    )
    rviz_file = os.path.join(
        package_share, 'rviz', 'display_bimanual.rviz'
    )

    robot_description = ParameterValue(
        Command(['xacro ', xacro_file]),
        value_type=str,
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description}],
        output='screen',
    )

    joint_state_publisher_gui = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        parameters=[{'zeros': STOW_ZEROS}],
        output='screen',
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_file],
        condition=IfCondition(LaunchConfiguration('rviz')),
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='Whether to start RViz.',
        ),
        robot_state_publisher,
        joint_state_publisher_gui,
        rviz,
    ])
