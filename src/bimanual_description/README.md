# bimanual_description

移动双臂上半身视觉抓取机器人（第 22 课）的整机描述、Gazebo 仿真与
ros2_control 配置。第一版形态：

```text
差速移动底盘 + 固定躯干立柱 + 固定头部 RGB-D 相机
+ 左右两套 UR5e + 左右平行夹爪 + 2D 激光雷达
```

## 1. 机器人参数

| 部件 | 参数 |
|---|---|
| 车体 | 0.64 x 0.52 x 0.18 m，45 kg |
| 驱动轮 | r=0.11 m，w=0.06 m，y=+-0.30 m（轮距 0.60 m） |
| 万向支撑轮 | r=0.04 m，x=+-0.27 m，低摩擦球体 |
| 躯干立柱 | 0.30 x 0.26 x 0.80 m，18 kg，中心 z=0.49 m |
| 肩部安装座 | y=+-0.21 m，z=0.78 m（离地 1.00 m），基座 z 轴朝左右两侧 |
| 头部 | 0.12 x 0.16 x 0.11 m，1.2 kg，前移 0.09 m |
| 头部相机 | 640x480 RGB-D，10 Hz，向下俯 0.30 rad |
| 机械臂 | 2 x UR5e，左右镜像安装（左 rpy=(-pi/2, pi/2, 0)，右 rpy=(pi/2, pi/2, 0)） |
| 夹爪 | 两指平行夹爪，prismatic，行程 0.035 m |
| 激光雷达 | gpu_lidar，360 点，10 Hz，装在车体前部上方 |

坐标树：

```text
odom -> base_footprint -> base_link
  +-> left_wheel / right_wheel / front_caster_wheel / rear_caster_wheel
  +-> lidar_link
  +-> torso_link
  |     +-> left_arm_mount_link -> left_*  (UR5e) -> left_tool0  -> left_gripper_*
  |     +-> right_arm_mount_link -> right_* (UR5e) -> right_tool0 -> right_gripper_*
  |     +-> head_link -> head_camera_link -> head_camera_optical_frame
```

## 2. 控制器

`config/controllers.yaml` 中共 6 个控制器，必须串行激活：

| 控制器 | 类型 | 关节 |
|---|---|---|
| `joint_state_broadcaster` | JointStateBroadcaster | 全部 |
| `diff_drive_controller` | DiffDriveController | left/right_wheel_joint |
| `left_arm_controller` | JointTrajectoryController | left_shoulder_pan ... left_wrist_3 |
| `right_arm_controller` | JointTrajectoryController | right_* |
| `left_gripper_controller` | JointTrajectoryController | left_gripper_left/right_finger_joint |
| `right_gripper_controller` | JointTrajectoryController | right_gripper_left/right_finger_joint |

## 3. 运行

```bash
source /opt/ros/jazzy/setup.bash
source ~/project/mobile_bimanual_ws/install/setup.bash

# 只看模型（无仿真）
ros2 launch bimanual_description display.launch.py

# 完整仿真：Gazebo + 桥接 + 6 个控制器
ros2 launch bimanual_description gazebo.launch.py gui:=true rviz:=true
```

常用 launch 参数：

```text
gui:=false            # 无界面 Gazebo（服务器模式）
rviz:=false           # 不开 RViz
gz_partition:=xxx     # Gazebo Transport 分区，避免和残留仿真串台
ros_domain_id:=42     # ROS 2 domain
```

## 4. 验收脚本

```bash
export ROS_DOMAIN_ID=42
python3 ~/project/mobile_bimanual_ws/tools/bimanual_smoke_test.py
```

第 22 课实际输出：

```text
[PASS] controllers: joint_state_broadcaster=active, diff_drive_controller=active,
       left_arm_controller=active, right_arm_controller=active,
       left_gripper_controller=active, right_gripper_controller=active
[PASS] tf_odom_to_base_link: base_link in odom: x=0.000
[PASS] sensors: {'scan': 11, 'image': 9, 'depth': 9, 'info': 11}
[PASS] left_arm_stow: status=4, max_error=0.0002 rad
[PASS] right_arm_stow: status=4, max_error=0.0003 rad
[PASS] left_gripper: open_err=0.0000, close_err=0.0000
[PASS] right_gripper: open_err=0.0000, close_err=0.0000
[PASS] diff_drive: odom moved 0.444 m in 2 s
[PASS] tf_after_drive: base_link x=0.444
SMOKE_TEST: PASSED
```

## 5. 设计取舍与踩过的坑

1. **一个模型、一套 ros2_control、一个 Gazebo 实体**：底盘和两臂必须写在
   同一个 URDF 里，否则 TF 树和控制器会分裂成两套系统。
2. **相机不能贴着自己的外壳**：`head_camera_link` 的几何体向 -x 退半个
   长度，让传感器落在镜头平面上；否则画面底部会有一条 4 cm 处的自遮挡。
3. **头部要前移到躯干前面**：相机若在躯干顶面后方，俯视时会看到自己的
   躯干顶面（同样是一条自遮挡带）。`head_x_offset=0.09` 让镜头位于
   torso 前表面之前。
4. **物理步长**：45 个 link、62 个 joint 的模型用 1 ms 步长会让 gz sim
   吃满 4 个核（约 430% CPU），controller_manager 的服务调用开始超时；
   改成 2 ms 后 CPU 降到约 300%，`list_controllers` 稳定。
5. **控制器串行激活**：Jazzy 的 spawner 并发请求 controller_manager 会
   互锁，因此 launch 里用 `OnProcessExit` 串成一条链。
6. **UR5e 零位姿态取决于安装方向**：`ur_description` 的 q=0 是“手臂沿基座
   +x 伸出”。左右镜像安装后零位变成两条手臂竖直下垂在身体两侧；
   真正用于“收拢”的是 STOW 姿态（见第 7 节）。
7. **速度限制**：整机重、重心高，第一版 diff_drive 限速 0.5 m/s。

## 6. 辅助脚本

| 脚本 | 作用 |
|---|---|
| `tools/arm_fk.py` | 纯 numpy 的正运动学，验证 URDF 与 TF 一致 |
| `tools/arm_ik_home.py` | 数值 IK，用来解 home 姿态 |
| `tools/bimanual_smoke_test.py` | 整机最小闭环验收 |
| `tools/save_camera_frame.py` | 保存一帧头部 RGB / 深度图 |
## 7. 安装方向与收拢姿态（2026-12-19 复盘修改）

初版把两套 UR5e 都按 `rpy="0 0 0"` 装在躯干上，结果两条手臂朝向完全一样，
都朝前伸；而且把“双手举在胸前”当作 home 姿态，既挡头部相机，也不像收拢。

### 7.1 镜像肩部

```text
left_ur5e  origin rpy = (-pi/2, pi/2, 0)   基座 z 轴 -> +y（向左），零位 -> -z（向下）
right_ur5e origin rpy = (+pi/2, pi/2, 0)   基座 z 轴 -> -y（向右），零位 -> -z（向下）
```

两个基座坐标系正好相差绕世界 z 轴 180°（`Rz(pi)`），因此：

- 基座 z 轴（shoulder_pan 轴）水平朝左右两侧，像人的肩关节；
- q=0 时两条手臂都竖直下垂；
- 同一个 pan 指令会让两臂朝相反方向摆动（左右镜像）。

### 7.2 STOW（收拢）姿态

```text
left  stow = [-0.17, 0.10, -2.57, 2.52, 1.38, 0.86]
right stow = [-2.972, 3.042, 2.57, 0.622, -1.38, -0.594]
```

FK 验证结果（base_link 坐标系）：

| link | left | right |
|---|---|---|
| elbow | (0.072, 0.330, 0.353) | (0.072, -0.330, 0.353) |
| wrist_2 | (-0.113, 0.475, 0.638) | (-0.113, -0.475, 0.638) |
| TCP | (-0.118, 0.462, 0.384) | (-0.118, -0.462, 0.384) |

- 上臂自然下垂（肘 z≈0.35），前臂斜向后上，夹爪**朝正下方**（approach≈(0,0,-1)）；
- 两手分列左右两侧 |y|≈0.46，**左右两臂之间没有任何连杆/夹爪重叠**；
- 用 UR5e 碰撞网格 AABB 逐一检查：与躯干、头、底盘、对侧手臂 **全部无重叠**。

右臂的 STOW 不是手写出来的，而是先固定左臂姿态，再用“位置 + 夹爪朝向 + 肘部
位置”做一次数值搜索得到的严格镜像解（`tools/arm_ik_home.py` 求解思路相同，
只是额外约束了肘部位置）。

### 7.3 默认姿态：启动即收拢

UR5e 全零位是“手臂沿基座 +x 伸出”，只看 URDF 默认值会看到：

- 左右臂只是绕 z 轴旋转 180° 的关系（看起来一只朝前一只朝后，不是镜像）；
- 手臂/夹爪会穿进底盘。

因此把“默认看到的姿态”从全零位改成 STOW：

| 入口 | 做法 |
|---|---|
| `gazebo.launch.py` | 6 个控制器激活后，`scripts/set_stow_pose.py` 自动给左右臂发一条 STOW 轨迹 |
| `display.launch.py` | 给 `joint_state_publisher_gui` 传 `zeros=STOW` 参数，打开就是收拢姿态 |

`scripts/set_stow_pose.py` 是装在 `lib/bimanual_description/` 下的可执行脚本，
被写进包内供 launch 调用；它等待两个手臂 action server 后依次发目标。
### 7.4 三次复盘：底座穿模与双手相碰

用户第三次看图反馈：**机械臂底座（安装座）穿模**，且**两个手臂末端碰到一起**。

根因两条：

1. **安装座方块穿出机械臂基座圆柱**：`arm_mount` 原来是 0.12×0.12×0.14 的方块，中心在
   y=±0.19、跨 y 0.13→0.25，而 UR5e 基座圆柱从 y=0.19 起、半径 0.075；方块截面
   半对角 0.092 > 0.075，**四个角从圆柱侧面戳出来**；
2. **STOW 的腕部跨过身体中线**：`wrist_1` 在 y=±0.037，两个直径约 0.08 的腕部连杆直接重叠。

处理：

- `shoulder_y_offset` 0.19 → **0.21**；
- `arm_mount` 改成 **0.08×0.08×0.08 的小脖子**，并且用
  `origin xyz="0 ${-y_sign * arm_mount_width / 2.0} 0"` 让它**正好填满**
  躯干侧面 (0.13) 到机械臂基座平面 (0.21) 之间的缝，不再伸进基座圆柱；
- STOW 重新搜索：约束每条臂所有腕部/夹爪点 `|y| ≥ 0.24`、`z ≥ 0.18`、
  肘部在肩下方、夹爪朝下 → 得到上面 7.2 的新 STOW，并重新解出严格镜像的右臂。

复核脚本结果（UR5e 碰撞网格 AABB，含 base/shoulder/upperarm/forearm/wrist1~3）：

```text
vs torso / head / base: 全部 False（无重叠）
left vs right: 没有任何一对 link 重叠
```

### 7.5 复核命令与结果

```text
SMOKE_TEST: PASSED（left/right arm_stow max_error = 0.0000 rad）
colcon test: 10 tests, 0 errors, 0 failures
ground_truth: x=0.440, y≈0, z≈0, 四元数≈(0,0,0,1)
```

## 8. 家庭场景（第 23 课）：客厅餐桌 + 厨房

`worlds/home_scene.sdf`，室内净空 x ∈ [-4.5, 4.5]、y ∈ [-3.0, 3.0]、净高 2.6 m，
中间 x = 0 有一堵分隔墙，**门洞 y ∈ [-0.6, 0.6]（1.2 m 宽）**。

```text
客厅/餐厅（x < 0）                     厨房（x > 0）
  餐桌 dining_table（1.2 x 0.64，桌高 0.812）    台面 fuel_counter（0.74 x 2.29，台面高 0.74）
  两把椅子 fuel_chair                              水槽 fuel_sink
  沙发 fuel_sofa                                   白柜 fuel_whitecabinet / 冰箱 fuel_fridge
  桌上：red_cube / blue_cube / green_cylinder       金属柜 fuel_metalcabinet
        + 收纳筐 basket_living（static）            台面上：obj_can / green_cylinder / blue_cube
```

### 工位

| 工位 | 机器人位姿 | 朝向 | 桌面高度 |
|---|---|---|---|
| A 餐桌 | (-2.20, 1.20) | yaw = π（朝 -x） | 0.812 m |
| B 台面 | ( 3.25, -1.35) | yaw = 0（朝 +x） | 0.74 m |

### 启动

```bash
ros2 launch bimanual_description gazebo.launch.py gui:=true rviz:=true
# 默认 world:=home_scene.sdf，默认出生点就是工位 A

# 换世界 / 换出生点
ros2 launch bimanual_description gazebo.launch.py world:=bimanual_ground.sdf
ros2 launch bimanual_description gazebo.launch.py spawn_x:=3.25 spawn_y:=-1.35 spawn_yaw:=0.0
```

新增 launch 参数：`world`（worlds/ 下的文件名）、`spawn_x / spawn_y / spawn_yaw`；
并通过 `AppendEnvironmentVariable` 把 `models/` 加进 `GZ_SIM_RESOURCE_PATH`，
这样 `model://` 才能找到本地模型。

### 模型来源

| 目录 | 来源 | 说明 |
|---|---|---|
| `models/fuel_*` | Gazebo Fuel（CC0/CC-BY） | 8 个静态家具，已把网格 URI 改成本地相对路径 |
| `models/dining_table` | 由 `fuel_table` 按 0.8 缩放后重写 | 见下面“踩坑 1” |
| `models/{red_cube,blue_cube,green_cylinder,obj_can}` | 自建 | 动态物体，质量/摩擦已知 |
| `models/basket` | 自建 | 开口收纳筐，static |

### 踩坑记录

1. **gz sim 不支持 `<include><scale>`**：写了 `<scale>0.8 0.8 0.8</scale>` 不生效，桌子还是
   1.5×0.8、桌面 1.015 m，桌上的方块直接穿进桌面掉到地上。改成把缩放写进模型本身
   （`models/dining_table`）。
2. **Fuel 模型的“包围盒最大值”不是台面高度**：`KitchenCountertop` 的包围盒 z 到 1.008，
   但真正的工作台面在 **0.74 m**（顶点直方图 z=0.75 有 800 个顶点），物体最初按 1.07 放，
   结果掉到 0.74。
3. **手臂摆到收拢姿态时会扫到桌子**：右臂从零位到 STOW 的关节空间插值途中，腕部
   前伸到车体前方 0.45 m（零位 → STOW 的“绕远路”），而餐桌边缘当时离车中心 0.48 m，
   被手臂扫到 → 整机被掀翻。把餐桌后移 0.15 m（中心 -3.0 → **-3.15**，边缘 0.63 m）
   后彻底避开；同时把 STOW 的下发方式改成**左右同时**（`set_stow_pose.py`），
   并在 smoke test 里把前进改成了**后退** 0.44 m（默认出生点在餐桌前）。
4. 头部相机俯角 0.30 → **0.40 rad**：0.81 m 高的桌面在 0.5–0.7 m 距离上正好落在视野中下部。

### 头部相机实测画面

- 工位 A（见桌面上红/蓝方块、绿圆柱、收纳筐）
- 工位 B（见台面上的蓝方块、绿圆柱、易拉罐和灶台）

## 9. 第 23 课（下）：头部相机 TF / 标定 / RGB-D 数据采集

### 外参（base_link <- head_camera_optical_frame）

```
[[-0.0000, -0.3894,  0.9211,  0.1650]
 [-1.0000,  0.0000, -0.0000,  0.0000]
 [ 0.0000, -0.9211, -0.3894,  0.9250]
 [ 0.0000,  0.0000,  0.0000,  1.0000]]
camera position in base_link: (0.165, 0.000, 0.925)
```

自检工具：`tools/head_camera_check.py --station a|b`
（读 TF 外参 + camera_info 内参 → 颜色阈值找物体 → 像素+深度反投影 → 与场景真值比）

### 内参（来自 /head_camera/camera_info，已与 60° 水平视场核对）

| 参数 | 值 |
|---|---|
| 分辨率 | 640 × 480 |
| fx = fy | **554.38**（= (640/2)/tan(30°)） |
| cx, cy | 320, 240 |
| 畸变 | plumb_bob，D 全 0（仿真理想相机） |

标定结果存到 `config/head_camera_calibration.yaml`。

### 反投影自检结果

工位 A（餐桌）：

```text
red_cube    pixel=(141,295) depth=0.620 -> base=[0.712 0.200 0.627] err=0.021 m
blue_cube   pixel=(248,295) depth=0.620 -> base=[0.712 0.080 0.627] err=0.021 m
green_cylinder pixel=(353,287) depth=0.618 -> base=[0.714 -0.037 0.636] err=0.019 m
reconstructed red-blue distance: 0.120 m (gt 0.12 m)
```

工位 B（厨房台面）：

```text
blue_cube   err=0.019 m
green_cylinder err=0.017 m
can         err=0.024 m
```

误差 ~2 cm ≈ 物体半径（测得的是可见表面而不是几何中心），尺度与位置一致。

### 数据采集

```bash
python3 tools/collect_head_rgbd.py --station a --frames 3
python3 tools/collect_head_rgbd.py --station b --frames 3
```

输出在 `datasets/head_rgbd/station_{a,b}/`：`rgb_###.png`、`depth_###.npy`、`meta.json`
（内参 / 外参 / 场景真值 / 帧时间戳）。`datasets/` 不入 git（保留 README）。

### 踩坑

- ROS 图像消息的通道顺序是 **RGB**（不是 OpenCV 的 BGR）：颜色阈值掩码里把
  `rgb[:,:,2]` 当 B、`rgb[:,:,0]` 当 R 传，否则会把木纹桌面误判成红色、蓝色物体直接“隐身”。
- 纯阈值 `r>120 且 g<90` 会误抓木纹桌面（木色偏暖）→ 改成“主色占优差值”
  （如 `r-g>60 且 r-b>60`）。

## 10. 第 24 课：头部视角检测 → 单臂抓取 → 放进收纳筐

工具：`tools/grasp_demo.py`

```bash
ros2 launch bimanual_description gazebo.launch.py        # 工位 A（默认）
python3 tools/grasp_demo.py --dry-run                     # 只做检测 + IK
python3 tools/grasp_demo.py                                # 完整执行
python3 tools/grasp_demo.py --object red_cube              # 指定目标
```

### 流程

```text
DETECT  头部 RGB-D：颜色掩码 -> 质心像素 + 中值深度 -> 反投影 -> base_link
IK      6 个目标点（都要求夹爪朝下 approach=(0,0,-1)）：
          预抓取(物体上方 12 cm) / 抓取 / 抬起(+15 cm) / 搬运(0.86 m) / 筐上方 / 放下
        预抓取用随机重启取 |q| 最小的解；后续各点用 solve_near 保持 IK 分支连续
OPEN    → MIDWAY → PREGRASP → GRASP → CLOSE → LIFT → CARRY → PLACE → OPEN → RETREAT
```

### 收纳筐位置调整

原来收纳筐在桌子另一侧（base_link 下 y = -0.32），左臂从肩到筐 1.08 m，**够不着**；
把筐挪到左臂这一侧：世界 `(-2.98, 0.77)` → base_link `(0.78, 0.43)`（离左肩 0.78 m，够得着）。

### 抓取参数

| 参数 | 值 |
|---|---|
| 夹爪张开 | 0.030（两指间隙 0.088 m） |
| 夹爪闭合（5 cm 方块） | 0.007（理论接触 0.011，再压 4 mm 产生夹持力） |
| 抓取位 `grasp_z` | 检测点 z − 0.010（测到的是表面，物体中心再低 1 cm） |

### 实测结果（工位 A，fresh launch 一次成功）

```text
chosen: red_cube  distance from shoulder 0.746 m
pregrasp  [0.712 0.200 0.737] q=[-2.052 -0.329  0.894 -0.565 -0.482  0.081]
grasp     [0.712 0.200 0.617] q=[-1.899 -0.392  1.036 -0.643 -0.328  0.081]
lift      [0.712 0.200 0.767] q=[-2.088 -0.304  0.838 -0.535 -0.517  0.081]
carry     [0.712 0.200 0.860] q=[-2.191 -0.186  0.583 -0.397 -0.620  0.081]
above     [0.750 0.350 0.800] q=[-2.100 -0.323  0.470 -0.147 -0.530  0.081]
drop      [0.780 0.430 0.700] q=[-1.970 -0.356  0.334  0.023 -0.399  0.081]
AFTER: red_cube gone from table
GRASP_DEMO: DONE
```

- 过程中机器人位姿始终 `(-2.200, 1.200, 0)` 四元数≈(0,0,0,1)（没有被打偏）；
- `gz model -m living_red_cube -p` → `(-2.987, 0.737, 0.847)`，正好落在筐底（筐中心 (-2.98, 0.77)）。

### 踩坑

1. **STOW → pregrasp 直连会撞桌腿**：关节空间插值途中，夹爪从桌子下面扫过并蹭到桌腿，
   整机被顶得偏转 30°+ → 之后检测坐标系（base_link）也跟着转，第二次检测就把物体判成“不可达”。
   加了中转姿态 `MID_LEFT`（TCP (0.55, 0.25, 0.80)），路径检完过才用。
2. **搬运高度不够会刮筐沿**：从 `lift (z=0.767)` 斜着直接去 `drop (z=0.70)` 时，方块底部
   （≈0.70）低于筐沿（0.712）刮到筐沿 → 整机又被推偏。加了 `carry (z=0.86)` 与
   `above (0.75, 0.35, 0.80)` 两个点，改成“抬高 → 到筐口上方 → 垂直下放”。
3. IK 有多个分支：`drop` 若用随机重启（solve_first）会选到一个腕部要翻 ±180° 的解，
   切换分支时手臂会大幅甩动；用 `solve_near` 从上一个解出发就没这个问题。