# mobile_bimanual_ws

移动双臂上半身视觉抓取机器人（仿真作品集项目）。

```text
src/
├── bimanual_description     # 整机 URDF/Xacro + Gazebo + ros2_control + 两室家庭场景
└── bimanual_moveit_config   # MoveIt 2 配置（SRDF/kinematics/ompl/controllers）+ 场景加载
tools/                       # 任务层脚本（MoveIt IK/规划/执行）、标定、验收脚本
```

计划中的后续包：

```text
bimanual_perception      头部 RGB-D 感知、YOLO-seg ONNX 推理、三维定位
bimanual_task_manager    双臂任务状态机、失败收尾、导航调度
bimanual_bringup         Nav2 + 抓取一体化 launch
```

## 快速开始

```bash
source /opt/ros/jazzy/setup.bash
source ~/project/mobile_bimanual_ws/install/setup.bash

# 工位 A（客厅餐桌）：Gazebo + ros2_control + MoveIt + PlanningScene
ros2 launch bimanual_moveit_config moveit_gazebo.launch.py gui:=false rviz:=false

# 另一个终端（launch 默认 ROS_DOMAIN_ID=42）
export ROS_DOMAIN_ID=42
python3 tools/grasp_demo.py            # 头部相机检测 -> MoveIt 规划 -> 左臂抓取 -> 进筐
```

```bash
# 工位 B（厨房台面）：双臂端托盘（MoveIt 规划 + 笛卡尔同步）
ros2 launch bimanual_moveit_config moveit_gazebo.launch.py \
    gui:=false rviz:=false station:=b spawn_x:=3.25 spawn_y:=-1.35 spawn_yaw:=0.0
python3 tools/tray_demo.py
```

## tools/ 一览

| 脚本 | 说明 |
|---|---|
| `moveit_client.py` | **MoveIt 任务层客户端**：`/compute_ik`、`/plan_kinematic_path`、`/compute_cartesian_path`、`/check_state_validity`、`AttachedCollisionObject`、FollowJointTrajectory 执行、双轨迹时间对齐（`sync_trajectories`） |
| `grasp_demo.py` | 第 25 课：头部相机 → 3D 包围盒中心 → MoveIt IK/OMPL/笛卡尔 → 抓红方块放进收纳筐 |
| `tray_demo.py` | 第 26 课：双臂端托盘，OMPL 接近 + **笛卡尔同步**抬升/放下 |
| `head_camera_check.py` | 第 23 课：头部相机 TF/内参校验（反投影 vs 真值） |
| `collect_head_rgbd.py` | 第 23 课：采集 RGB-D 数据集 |
| `bimanual_smoke_test.py` / `arm_fk.py` / `arm_ik_home.py` | 第 22 课：整机最小闭环验收 + 正/逆运动学小工具 |

## 课程进度

- 第 22 课：整机建模 + Gazebo + ros2_control + 头部 RGB-D + 双臂/夹爪闭环
- 第 23 课：两室家庭场景（客厅餐桌 + 厨房台面）；头部相机 TF/标定/RGB-D 采集
- 第 24 课：头部视角检测 + 单臂抓取进筐（数值 IK 版）
- 第 25 课：接入 MoveIt（`bimanual_moveit_config`）；`grasp_demo.py` 任务层改用 MoveIt
- 第 26 课：双臂端托盘（MoveIt 规划 + 笛卡尔同步）