"""Gazebo + MoveIt 一体化启动（双臂机器人）。

  1) 复用 bimanual_description/gazebo.launch.py：
     Gazebo、ros2_control（6 个控制器）、自动 STOW
  2) move_group：SRDF + kinematics + joint_limits + moveit_controllers.yaml（映射到我们的 4 个控制器）
  3) load_scene.py：把 home_scene 的碰撞体（桌子/台面/托盘/收纳筐/小物体）发进 PlanningScene
  4) 可选 RViz（MoveIt MotionPlanning 面板）

用法：
  ros2 launch bimanual_moveit_config moveit_gazebo.launch.py            # 工位 A：餐桌
  ros2 launch bimanual_moveit_config moveit_gazebo.launch.py station:=b  # 工位 B：厨房台面（托盘）
  ros2 launch bimanual_moveit_config moveit_gazebo.launch.py gui:=false rviz:=false station:=b

说明：
  * station:=a 机器人停在餐桌前 (-2.20, 1.20, yaw=pi)，餐桌上有红/蓝方块 + 绿圆柱 + 收纳筐；
  * station:=b 机器人停在厨房台面前 (3.25, -1.35, yaw=0)，台面上有**托盘** + 易拉罐 + 方块；
  * spawn_x / spawn_y / spawn_yaw 不传时**跟着 station 走**（以前默认写死成餐桌那边，
    只传 station:=b 会让机器人留在餐桌上，看不到厨房的托盘）；要挪位置就显式传这三个参数。
"""


import os
import uuid

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable,
                            SetLaunchConfiguration, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder

STATION_SPAWN = {
    'a': ('-2.20', '1.20', '3.14159265'),
    'b': ('3.25', '-1.35', '0.0'),
}


def resolve_spawn(context):
    """spawn_x/y/yaw 没显式传时，按 station 填默认值。"""
    station = LaunchConfiguration('station').perform(context)
    default_x, default_y, default_yaw = STATION_SPAWN.get(station, STATION_SPAWN['a'])
    actions = []
    for name, default in (('spawn_x', default_x), ('spawn_y', default_y),
                          ('spawn_yaw', default_yaw)):
        value = LaunchConfiguration(name).perform(context)
        actions.append(SetLaunchConfiguration(name, value if value.strip() else default))
    return actions


def generate_launch_description():
    desc_share = get_package_share_directory('bimanual_description')
    moveit_share = get_package_share_directory('bimanual_moveit_config')
    default_gz_partition = 'bimanual_%s' % uuid.uuid4().hex[:8]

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
            'ros_domain_id': LaunchConfiguration('ros_domain_id'),
            'gz_partition': LaunchConfiguration('gz_partition'),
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
        DeclareLaunchArgument('ros_domain_id', default_value='42',
                              description='ROS_DOMAIN_ID shared by Gazebo bridge, MoveIt, perception and task manager'),
        DeclareLaunchArgument('gz_partition', default_value=default_gz_partition,
                              description='Gazebo Transport partition for isolated experiment instances'),
        SetEnvironmentVariable('ROS_DOMAIN_ID', LaunchConfiguration('ros_domain_id')),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('world', default_value='home_scene.sdf'),
        DeclareLaunchArgument('station', default_value='a',
                              description='which station: a (dining table) or b (kitchen counter/tray)'),
        DeclareLaunchArgument('spawn_x', default_value='',
                              description='机器人出生 x（不填则按 station 取默认值）'),
        DeclareLaunchArgument('spawn_y', default_value=''),
        DeclareLaunchArgument('spawn_yaw', default_value=''),
        OpaqueFunction(function=resolve_spawn),     # 先按 station 把 spawn_* 补上
        gazebo,
        move_group,
        # 等 move_group 起来（并订阅上 /collision_object）再灌场景
        TimerAction(period=8.0, actions=[load_scene]),
        rviz,
    ])