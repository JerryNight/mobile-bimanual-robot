"""第 28 课：slam_toolbox 在线建图（async）。

slam_toolbox 的节点是 LifecycleNode —— 光 `ros2 run` 或普通 Node 起不来，
必须 CONFIGURE → ACTIVATE。官方的 online_async_launch.py 已经处理了这件事，
这里直接 include 它，只把参数文件换成我们的 slam_mapping.yaml。

用法：
  ros2 launch bimanual_description gazebo.launch.py gui:=false rviz:=false   # 工位 A
  ros2 launch bimanual_navigation slam_mapping.launch.py
  python3 tools/slam_explore.py
  ros2 run nav2_map_server map_saver_cli -f /tmp/slam_map --ros-args -p map_subscribe_transient_local:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    share = get_package_share_directory('bimanual_navigation')
    slam_share = get_package_share_directory('slam_toolbox')
    params = os.path.join(share, 'config', 'slam_mapping.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(slam_share, 'launch', 'online_async_launch.py')),
            launch_arguments={
                'slam_params_file': params,
                'use_sim_time': LaunchConfiguration('use_sim_time'),
                'autostart': 'true',
            }.items(),
        ),
    ])