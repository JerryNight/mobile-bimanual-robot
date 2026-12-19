"""启动头部相机 YOLO-seg 感知节点。

用法：
  ros2 launch bimanual_perception yolo_seg_detector.launch.py
  ros2 launch bimanual_perception yolo_seg_detector.launch.py model_path:=/path/to/best.onnx
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_model = os.path.expanduser(
        '~/project/mobile_bimanual_ws/datasets/head_rgbd_seg_v0.1/train/'
        'yolo11n_seg/best.onnx')
    return LaunchDescription([
        DeclareLaunchArgument('model_path', default_value=default_model),
        DeclareLaunchArgument('confidence', default_value='0.5'),
        DeclareLaunchArgument('iou', default_value='0.5'),
        DeclareLaunchArgument('overlay', default_value='true'),
        DeclareLaunchArgument('input_size', default_value='480',
                              description='导出 ONNX 时的 imgsz，必须和模型一致'),
        DeclareLaunchArgument('target_frame', default_value='base_link'),
        Node(
            package='bimanual_perception',
            executable='yolo_seg_detector',
            name='yolo_seg_detector',
            output='screen',
            parameters=[{
                'model_path': LaunchConfiguration('model_path'),
                'confidence_threshold': ParameterValue(
                    LaunchConfiguration('confidence'), value_type=float),
                'iou_threshold': ParameterValue(
                    LaunchConfiguration('iou'), value_type=float),
                'publish_overlay': ParameterValue(
                    LaunchConfiguration('overlay'), value_type=bool),
                'input_size': ParameterValue(
                    LaunchConfiguration('input_size'), value_type=int),
                'target_frame': LaunchConfiguration('target_frame'),
            }],
        ),
    ])