# bimanual_world_model —— 语义世界模型（v1）

把 `bimanual_perception` 的逐帧 `/detections`（base_link）累计成 **map 系物体实例表**，
给任务层查"当前工位还有哪些可抓物体"。任务层不再只能靠"这一帧看到了什么"。

## 数据流

```text
/detections (Detection3DArray, frame=base_link)
      │
      ├── 机器人位姿：/world_model/robot_pose（任务层的 pose_map，含视觉微调/底盘微调后的位姿）
      │               没有就用 TF map -> base_footprint（AMCL）
      ▼
base_link -> map： x_m = px + cos(yaw)*x - sin(yaw)*y
                   y_m = py + sin(yaw)*x + cos(yaw)*y
      ▼
同类最近邻关联（match_dist=0.10 m）：命中已有实例 -> EMA 平滑（ema_alpha=0.35）、hits+1
                                     否则 -> 新实例 tentative（hits >= confirm_hits 后 on_surface）
      ▼
/world_model/objects (std_msgs/String JSON, transient_local, 0.5 s 定时 + 事件立即)

任务层状态回报 /world_model/events (std_msgs/String JSON)：
  {"type":"picked",      "class":"red_cube", "station":"a"}
  {"type":"placed",      "class":"red_cube", "station":"a", "container":"basket", "x":.., "y":.., "z":..}
  {"type":"pick_failed", "class":"can",      "station":"b"}
  {"type":"place_failed","class":"can",      "station":"b"}
  {"type":"reset_station", "station":"b"}     # 到站后清掉该站旧实例（导航途中远距离检测不可靠）
  {"type":"station", "station":"a"}
  {"type":"reset"}
```

## 物体状态机

```text
tentative --(hits>=confirm_hits)--> on_surface --picked--> in_gripper --placed(basket)--> in_basket
                                                           in_gripper --placed(tray)----> on_tray
                                                           in_gripper --pick_failed------> on_surface
                                                           in_gripper --place_failed-----> lost
```

- 每站每类只有一个物体：某类进入 `in_gripper / in_basket / on_tray / lost` 后，
  同类的新检测一律忽略（避免把筐里/夹爪里的同一物体当新目标）。
- 任务层只把 **`state == on_surface`** 的实例当作可抓目标。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `min_score` | 0.80 | 低于此分数的检测不进世界模型 |
| `match_dist` | 0.10 m | 关联半径（同站同类） |
| `confirm_hits` | 2 | 连续命中几次才算 confirmed（on_surface） |
| `ema_alpha` | 0.35 | 位置 EMA 系数（多视角平滑） |
| `publish_period` | 0.5 s | /world_model/objects 发布周期 |
| `station_split_x` | 0.0 | 世界 x<0 为工位 A，x>0 为工位 B |

## 运行

```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
# （WSL 多网卡/VPN 下 FastDDS 组播发现失效时）source tools/ros_dds_local.sh
export ROS_DOMAIN_ID=42
ros2 run bimanual_world_model world_model
# 查看实例表
ros2 topic echo /world_model/objects
```

任务层 `bimanual_task_manager` 会自动：
- 1 Hz 发布 `/world_model/robot_pose`（pose_map；扫视旋转时还会叠加实时偏航 `_yaw_off`）；
- 在 `picked / placed / pick_failed / place_failed / reset_station` 时机发事件；
- LOOK 状态先 `pick_from_world()`（世界模型 on_surface → base 系 → 可达性/距离选一个），
  没有再做 `look_around` 扫视（扫视的检测同样进入世界模型）后重查。
- **世界模型节点没起时自动退回原来的实时检测流程**（向后兼容）。