"""Spawn the mobile bimanual robot in Gazebo and expose ros2_control."""

import os
import uuid

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    ExecuteProcess,
    LogInfo,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def make_spawner(name, controllers_file=None, extra_arguments=None):
    """Build a controller_manager spawner node for one controller."""
    arguments = [
        name,
        '--controller-manager', '/controller_manager',
        '--controller-manager-timeout', '90.0',
        '--service-call-timeout', '120.0',
    ]
    if controllers_file is not None:
        arguments += ['--param-file', controllers_file]
    if extra_arguments:
        arguments += extra_arguments
    return Node(
        package='controller_manager',
        executable='spawner',
        arguments=arguments,
        output='screen',
    )


def generate_launch_description():
    package_share = get_package_share_directory('bimanual_description')

    xacro_file = os.path.join(
        package_share, 'urdf', 'bimanual_robot_gazebo.urdf.xacro'
    )
    models_dir = os.path.join(package_share, 'models')
    # 世界文件名由 launch 参数 world 指定（位于包的 worlds/ 目录）
    world_file = PathJoinSubstitution(
        [package_share, 'worlds', LaunchConfiguration('world')]
    )
    bridge_file = os.path.join(package_share, 'config', 'bridge.yaml')
    controllers_file = os.path.join(
        package_share, 'config', 'controllers.yaml'
    )
    rviz_file = os.path.join(package_share, 'rviz', 'bimanual.rviz')

    default_gz_partition = f'bimanual_{uuid.uuid4().hex[:8]}'

    robot_description = ParameterValue(
        Command(['xacro ', xacro_file]),
        value_type=str,
    )

    gz_sim = ExecuteProcess(
        cmd=['gz', 'sim', '-r', '-v', '4', world_file],
        condition=IfCondition(LaunchConfiguration('gui')),
        output='screen',
    )

    gz_sim_headless = ExecuteProcess(
        cmd=['gz', 'sim', '-r', '-s', '-v', '4', world_file],
        condition=UnlessCondition(LaunchConfiguration('gui')),
        output='screen',
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': True,
        }],
        output='screen',
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gz_bridge',
        parameters=[{
            'config_file': bridge_file,
            'use_sim_time': True,
        }],
        output='screen',
    )

    # Jazzy 的 diff_drive_controller 订阅 TwistStamped；
    # 上层继续用标准的 /cmd_vel Twist。
    twist_stamper = Node(
        package='twist_stamper',
        executable='twist_stamper',
        parameters=[{
            'frame_id': 'base_footprint',
            'use_sim_time': True,
        }],
        remappings=[
            ('cmd_vel_in', '/cmd_vel'),
            ('cmd_vel_out', '/cmd_vel_stamped'),
        ],
        output='screen',
    )

    spawn_robot_node = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-topic', '/robot_description',
            '-name', 'bimanual_robot',
            '-x', LaunchConfiguration('spawn_x'),
            '-y', LaunchConfiguration('spawn_y'),
            '-z', '0.02',
            '-Y', LaunchConfiguration('spawn_yaw'),
        ],
        output='screen',
    )

    spawn_robot = TimerAction(period=4.0, actions=[spawn_robot_node])

    # 控制器串行激活：joint_state_broadcaster -> 左右臂 -> 左右夹爪 -> 底盘。
    # 手臂控制器先激活，可以让手臂尽快停在当前姿态，而不是继续自由下垂。
    joint_state_broadcaster_spawner = make_spawner('joint_state_broadcaster')
    left_arm_spawner = make_spawner('left_arm_controller', controllers_file)
    right_arm_spawner = make_spawner('right_arm_controller', controllers_file)
    left_gripper_spawner = make_spawner(
        'left_gripper_controller', controllers_file
    )
    right_gripper_spawner = make_spawner(
        'right_gripper_controller', controllers_file
    )
    diff_drive_spawner = make_spawner(
        'diff_drive_controller',
        controllers_file,
        extra_arguments=[
            '--controller-ros-args',
            (
                '--ros-args '
                '-r /diff_drive_controller/cmd_vel:=/cmd_vel_stamped '
                '-r /diff_drive_controller/odom:=/odom'
            ),
        ],
    )

    controller_chain = [
        left_arm_spawner,
        right_arm_spawner,
        left_gripper_spawner,
        right_gripper_spawner,
        diff_drive_spawner,
    ]

    event_handlers = [
        RegisterEventHandler(
            OnProcessExit(
                target_action=spawn_robot_node,
                on_exit=[joint_state_broadcaster_spawner],
            )
        )
    ]

    previous = joint_state_broadcaster_spawner
    for spawner in controller_chain:
        event_handlers.append(
            RegisterEventHandler(
                OnProcessExit(target_action=previous, on_exit=[spawner])
            )
        )
        previous = spawner

    # 全部控制器激活后，把两条手臂折回收拢姿态（UR5e 全零位会让手臂穿过底盘）。
    stow_pose_node = Node(
        package='bimanual_description',
        executable='set_stow_pose.py',
        output='screen',
    )
    event_handlers.append(
        RegisterEventHandler(
            OnProcessExit(
                target_action=previous,
                on_exit=[TimerAction(period=1.0, actions=[stow_pose_node])],
            )
        )
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_file],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('rviz')),
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'gz_partition',
            default_value=default_gz_partition,
            description='Gazebo Transport partition for this simulation.',
        ),
        SetEnvironmentVariable(
            name='GZ_PARTITION',
            value=LaunchConfiguration('gz_partition'),
        ),
        LogInfo(
            msg=[
                'Using isolated Gazebo partition: ',
                LaunchConfiguration('gz_partition'),
            ]
        ),
        DeclareLaunchArgument(
            'ros_domain_id',
            default_value='42',
            description='ROS 2 domain ID shared by simulation and clients.',
        ),
        SetEnvironmentVariable(
            name='ROS_DOMAIN_ID',
            value=LaunchConfiguration('ros_domain_id'),
        ),
        LogInfo(
            msg=[
                'Using isolated ROS_DOMAIN_ID: ',
                LaunchConfiguration('ros_domain_id'),
            ]
        ),
        DeclareLaunchArgument(
            'gui',
            default_value='true',
            description='Whether to start the Gazebo GUI.',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='false',
            description='Whether to start RViz.',
        ),
        DeclareLaunchArgument(
            'world',
            default_value='home_scene.sdf',
            description='World file name inside bimanual_description/worlds.',
        ),
        DeclareLaunchArgument(
            'spawn_x',
            default_value='-2.20',
            description='Spawn x of the robot (default: table station).',
        ),
        DeclareLaunchArgument(
            'spawn_y',
            default_value='1.20',
            description='Spawn y of the robot (default: table station).',
        ),
        DeclareLaunchArgument(
            'spawn_yaw',
            default_value='3.14159265',
            description='Spawn yaw of the robot in radians.',
        ),
        # 让 gz sim 能找到 model:// 形式的本地模型（Fuel 家具 + 自建物体）
        AppendEnvironmentVariable(
            name='GZ_SIM_RESOURCE_PATH',
            value=models_dir,
        ),
        gz_sim,
        gz_sim_headless,
        robot_state_publisher,
        bridge,
        twist_stamper,
        spawn_robot,
        *event_handlers,
        rviz,
    ])
