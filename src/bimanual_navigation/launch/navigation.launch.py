"""第 28 课：Nav2 导航（定位 + 规划 + 控制 + 行为树）。

两个生命周期管理器：
  * localization: map_server + amcl        -> 发布 map->odom，提供 /map
  * navigation:   planner/controller/behavior/velocity_smoother/bt_navigator

速度命令链：
  controller_server --cmd_vel_nav--> velocity_smoother --/cmd_vel--> twist_stamper -> diff_drive_controller
  （没有用 collision_monitor；要的话可以照 nav2_inspection_ws 那样插在中间）

用法：
  ros2 launch bimanual_navigation navigation.launch.py                 # 无 rviz
  ros2 launch bimanual_navigation navigation.launch.py rviz:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('bimanual_navigation')
    params_file = os.path.join(share, 'config', 'nav2_params.yaml')
    map_yaml = os.path.join(share, 'maps', 'home_map.yaml')

    use_sim_time = LaunchConfiguration('use_sim_time')
    autostart = LaunchConfiguration('autostart')

    map_server = Node(
        package='nav2_map_server', executable='map_server', name='map_server',
        parameters=[params_file, {'yaml_filename': map_yaml}],
        output='screen')

    amcl = Node(
        package='nav2_amcl', executable='amcl', name='amcl',
        parameters=[params_file], output='screen')

    lifecycle_localization = Node(
        package='nav2_lifecycle_manager', executable='lifecycle_manager',
        name='lifecycle_manager_localization', output='screen',
        parameters=[{'use_sim_time': use_sim_time},
                    {'autostart': autostart},
                    {'node_names': ['map_server', 'amcl']}])

    controller_server = Node(
        package='nav2_controller', executable='controller_server',
        name='controller_server', parameters=[params_file], output='screen',
        remappings=[('cmd_vel', 'cmd_vel_nav')])

    planner_server = Node(
        package='nav2_planner', executable='planner_server',
        name='planner_server', parameters=[params_file], output='screen')

    behavior_server = Node(
        package='nav2_behaviors', executable='behavior_server',
        name='behavior_server', parameters=[params_file], output='screen',
        remappings=[('cmd_vel', 'cmd_vel_nav')])

    velocity_smoother = Node(
        package='nav2_velocity_smoother', executable='velocity_smoother',
        name='velocity_smoother', parameters=[params_file], output='screen',
        remappings=[('cmd_vel', 'cmd_vel_nav'),
                    ('cmd_vel_smoothed', '/cmd_vel')])

    bt_navigator = Node(
        package='nav2_bt_navigator', executable='bt_navigator',
        name='bt_navigator', parameters=[params_file], output='screen')

    lifecycle_navigation = Node(
        package='nav2_lifecycle_manager', executable='lifecycle_manager',
        name='lifecycle_manager_navigation', output='screen',
        parameters=[{'use_sim_time': use_sim_time},
                    {'autostart': autostart},
                    {'node_names': ['controller_server', 'planner_server',
                                    'behavior_server', 'velocity_smoother',
                                    'bt_navigator']}])

    rviz = Node(
        package='rviz2', executable='rviz2', name='rviz2',
        arguments=['-d', os.path.join(share, 'config', 'nav2.rviz')],
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(LaunchConfiguration('rviz')), output='screen')

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        map_server, amcl, lifecycle_localization,
        controller_server, planner_server, behavior_server,
        velocity_smoother, bt_navigator, lifecycle_navigation,
        rviz,
    ])