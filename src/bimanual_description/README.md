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
| 肩部安装座 | y=+-0.20 m，z=0.78 m（离地 1.00 m） |
| 头部 | 0.12 x 0.16 x 0.11 m，1.2 kg，前移 0.09 m |
| 头部相机 | 640x480 RGB-D，10 Hz，向下俯 0.30 rad |
| 机械臂 | 2 x UR5e（ur_description，tf_prefix left_/right_） |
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
[PASS] left_arm_home: status=4, max_error=0.0002 rad
[PASS] right_arm_home: status=4, max_error=0.0003 rad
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
6. **UR5e 零位姿态**：`ur_description` 的 q=0 是手臂水平前伸，此时手臂会
   出现在头部相机视野里；后续课程会用“收拢姿态”把手臂移出视场。
7. **速度限制**：整机重、重心高，第一版 diff_drive 限速 0.5 m/s。

## 6. 辅助脚本

| 脚本 | 作用 |
|---|---|
| `tools/arm_fk.py` | 纯 numpy 的正运动学，验证 URDF 与 TF 一致 |
| `tools/arm_ik_home.py` | 数值 IK，用来解 home 姿态 |
| `tools/bimanual_smoke_test.py` | 整机最小闭环验收 |
| `tools/save_camera_frame.py` | 保存一帧头部 RGB / 深度图 |