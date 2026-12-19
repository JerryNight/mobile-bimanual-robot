# mobile_bimanual_ws

移动双臂上半身视觉抓取机器人（仿真作品集项目）。

```text
src/
└── bimanual_description     # 整机 URDF/Xacro + Gazebo + ros2_control + launch
tools/                       # 正运动学 / 数值 IK / 验收脚本
```

计划中的后续包（第 23 课以后加入）：

```text
bimanual_moveit_config   左右臂规划组、SRDF、碰撞矩阵
bimanual_perception      头部 RGB-D 感知、YOLO-seg ONNX 推理、三维定位
bimanual_task_manager    双臂任务状态机、失败收尾、导航调度
bimanual_bringup         Nav2 + 抓取一体化 launch
```

## 快速开始

```bash
source /opt/ros/jazzy/setup.bash
source ~/project/mobile_bimanual_ws/install/setup.bash
ros2 launch bimanual_description gazebo.launch.py gui:=true rviz:=true

# 另一个终端
export ROS_DOMAIN_ID=42
python3 tools/bimanual_smoke_test.py
```

## 课程进度

- 第 22 课：整机建模 + Gazebo + ros2_control + 头部 RGB-D + 双臂/夹爪闭环