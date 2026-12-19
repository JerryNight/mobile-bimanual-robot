# bimanual_moveit_config

双臂机器人的 MoveIt 2 配置：Setup Assistant 生成后改造为配合本项目 Gazebo 仿真。

## 目录 / 文件

| 文件 | 说明 |
|---|---|
| `config/bimanual_robot.srdf` | 4 个 group：`left_arm` / `right_arm`（chain `base_link`→`left_tool0` / `right_tool0`）、`left_gripper` / `right_gripper`（两个 finger joint）；2 个 end effector；碰撞矩阵（**保留**左右臂互检） |
| `config/kinematics.yaml` | KDL IK 插件（左右臂各一份） |
| `config/joint_limits.yaml` | **补了加速度上限**（Setup Assistant 默认 `has_acceleration_limits: false`，会让规划直接失败） |
| `config/ompl_planning.yaml` | **补了**：OMPL 管线 + RRTConnect/RRTstar/PRM + 每个 group 的 projection_evaluator |
| `config/moveit_controllers.yaml` | **补了**：MoveIt → 我们 ros2_control 的 4 个控制器映射 |
| `launch/moveit_gazebo.launch.py` | **一键**：Gazebo（`bimanual_description/gazebo.launch.py`）+ move_group + load_scene + RViz |
| `scripts/load_scene.py` | 把 `home_scene` 里的碰撞体发布到 MoveIt PlanningScene（`/collision_object`） |

## 控制器映射（`config/moveit_controllers.yaml`）

| MoveIt 控制器名 | 对应的 action | 关节 |
|---|---|---|
| `left_arm_controller` | `/left_arm_controller/follow_joint_trajectory` | 6 × `left_*` |
| `right_arm_controller` | `/right_arm_controller/follow_joint_trajectory` | 6 × `right_*` |
| `left_gripper_controller` | `/left_gripper_controller/follow_joint_trajectory` | `left_gripper_*_finger_joint` |
| `right_gripper_controller` | `/right_gripper_controller/follow_joint_trajectory` | `right_gripper_*_finger_joint` |

## PlanningScene（场景碰撞体）

`scripts/load_scene.py --station a|b` 用 box 把场景写进 PlanningScene（frame=`base_link`）：

- 工位 A（13 个）：`table_top`、`table_leg_1..4`、`basket_bottom`、`basket_wall_{px,nx,py,ny}`、`red_cube`、`blue_cube`、`green_cylinder`
- 工位 B（7 个）：`kitchen_counter`、`tray_plate`、`tray_handle_{py,ny}`、`can`、`green_cylinder`、`blue_cube`

> 收纳筐用了“底板 + 四面墙”，没用实心盒子，否则把东西放进去会被判成碰撞。

## 用法

```bash
# 工位 A（餐桌）
ros2 launch bimanual_moveit_config moveit_gazebo.launch.py
# 无界面
ros2 launch bimanual_moveit_config moveit_gazebo.launch.py gui:=false rviz:=false
# 工位 B（厨房）
ros2 launch bimanual_moveit_config moveit_gazebo.launch.py station:=b spawn_x:=3.25 spawn_y:=-1.35 spawn_yaw:=0.0
```

## 验证（实跑）

- `/get_planning_scene`：13 个场景对象都在
- `/compute_ik`（`left_arm`，`avoid_collisions:=true`）：自由空间可达位姿 → SUCCESS
- `/plan_kinematic_path`：从当前 STOW → 第 24 课 pregrasp 关节目标 → **SUCCESS**（OMPL RRTConnect，带碰撞检查）

## 备注

- `demo.launch.py` / `rsp.launch.py` 等是 Setup Assistant 生成的（mock hardware + joint_state_publisher_gui），只用于无 Gazebo 时看模型，不参与仿真流程。
- MoveIt 的 planning frame 是 `base_footprint`（URDF 根）；碰撞体以 `base_link` 为 frame_id 发布，TF 会转换。