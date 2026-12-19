"""Gazebo + MoveIt 一体化启动（双臂机器人）。

  1) 复用 bimanual_description/gazebo.launch.py：
     Gazebo、ros2_control（6 个控制器）、自动 STOW
  2) move_group：SRDF + kinematics + joint_limits + moveit_controllers.yaml（映射到我们的 4 个控制器）
  3) load_scene.py：把 home_scene 的碰撞体（桌子/台面/托盘/收纳筐/小物体）发进 PlanningScene
  4) 可选 RViz（MoveIt MotionPlanning 面板）

用法：
  ros2 launch bimanual_moveit_config moveit_gazebo.launch.py
  ros2 launch bimanual_moveit_config moveit_gazebo.launch.py gui:=false rviz:=false
  ros2 launch bimanual_moveit_config moveit_gazebo.launch.py station:=b \
      spawn_x:=3.25 spawn_y:=-1.35 spawn_yaw:=0.0
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    desc_share = get_package_share_directory('bimanual_description')
    moveit_share = get_package_share_directory('bimanual_moveit_config')

    # ---- 1) Gazebo + ros2_control ----
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(desc_share, 'launch', 'gazebo.launch.py')),
        launch_arguments={
            'gui': LaunchConfiguration('gui'),
            'rviz': 'false',
            'world': LaunchConfiguration('world'),
            'spawn_x': LaunchConfiguration('spawn_x'),
            'spawn_y': LaunchConfiguration('spawn_y'),
            'spawn_yaw': LaunchConfiguration('spawn_yaw'),
        }.items(),
    )

    # ---- 2) MoveIt 配置（SRDF / kinematics / joint_limits / moveit_controllers）----
    moveit_config = (
        MoveItConfigsBuilder('bimanual_robot', package_name='bimanual_moveit_config')
        .to_moveit_configs()
    )

    move_group = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        output='screen',
        parameters=[moveit_config.to_dict(), {'use_sim_time': True,
                                       'moveit_manage_controllers': False}],
    )

    # ---- 3) 场景碰撞体 ----
    load_scene = Node(
        package='bimanual_moveit_config',
        executable='load_scene.py',
        arguments=['--station', LaunchConfiguration('station')],
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    # ---- 4) RViz（MoveIt 面板）----
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', os.path.join(moveit_share, 'config', 'moveit.rviz')],
        parameters=[moveit_config.to_dict(), {'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('rviz')),
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('world', default_value='home_scene.sdf'),
        DeclareLaunchArgument('station', default_value='a',
                              description='which station scene boxes to load: a or b'),
        DeclareLaunchArgument('spawn_x', default_value='-2.20'),
        DeclareLaunchArgument('spawn_y', default_value='1.20'),
        DeclareLaunchArgument('spawn_yaw', default_value='3.14159265'),
        gazebo,
        move_group,
        # 等 move_group 起来（并订阅上 /collision_object）再灌场景
        TimerAction(period=8.0, actions=[load_scene]),
        rviz,
    ])