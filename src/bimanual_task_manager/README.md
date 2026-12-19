# bimanual_task_manager

双臂任务层：**MoveIt 任务客户端 + 任务状态机**（工位 A 抓取 → 自己开到工位 B → 工位 B 抓取）。

## 文件

| 文件 | 说明 |
|---|---|
| `bimanual_task_manager/moveit_client.py` | `MoveItTask`：`/compute_ik`、`/plan_kinematic_path`、`/compute_cartesian_path`、`/check_state_validity`、`/attached_collision_object`、FollowJointTrajectory 执行、`sync_trajectories`（第 25/26 课的客户端，第 27 课搬进包里） |
| `bimanual_task_manager/task_state_machine.py` | 纯逻辑状态机：`IDLE → A_LOOK → A_PICK → DRIVE_TO_B → B_LOOK → B_PICK → DONE`，失败 `retry` / `ABORT` |
| `bimanual_task_manager/task_manager.py` | ROS 节点：订阅 `/detections`，跑状态机；`/cmd_vel` 移动、到站后换 PlanningScene |
| `bimanual_task_manager/scene_objects.py` | 两个工位的 PlanningScene 碰撞体 + 放置目标（收纳筐 / 托盘） |

## 运行

```bash
ros2 launch bimanual_moveit_config moveit_gazebo.launch.py gui:=false rviz:=false station:=a
ros2 launch bimanual_perception yolo_seg_detector.launch.py
ros2 run bimanual_task_manager task_manager            # 或 python3 -m bimanual_task_manager.task_manager
```

## 流程

1. `IDLE`：等 MoveIt / 控制器就绪，把**工位 A** 的碰撞体发进 PlanningScene；
2. `A_LOOK`：等 `/detections` 给一个"左臂够得着"的目标（距离肩部 ≤ 0.80 m）；
3. `A_PICK`：MoveIt `compute_ik` → OMPL 到 pregrasp → 笛卡尔抓取 → 夹爪闭合 → `AttachedCollisionObject`
   → 笛卡尔抬起 → OMPL 到收纳筐上方 → 笛卡尔放下 → 松爪 / 解除附着 → 回 STOW；
4. `DRIVE_TO_B`：`/cmd_vel` 走航点（`odom→base_footprint` 闭环），到站后**换工位场景**（删 A 的盒子、发 B 的盒子）；
5. `B_LOOK` / `B_PICK`：同样的一套抓取流程，只是放置目标换成**托盘**（`scene_objects.PLACE_TARGETS['tray']`）；
6. `DONE`；任何一步失败 → `retry`（重看一遍再抓，最多 2 次）→ 还不行就 `ABORT`（张爪 + 回 STOW）。

> 这一课的"移动"还是自己写的 P 控制航点（`/cmd_vel`），等第 28 课接 Nav2 之后，
> `DRIVE_TO_B` 会换成 "发一个 NavigateToPose 目标"，其它状态不变。