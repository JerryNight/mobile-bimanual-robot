#!/usr/bin/env python3
"""第 27 课：双臂任务层 —— 工位 A 抓取 → 自己开到工位 B → 工位 B 抓取。

完整链路（还没有导航层时的"手工版"）：

    IDLE ──(加载工位 A 场景)──▶ A_LOOK ──▶ A_PICK ──▶ DRIVE_TO_B ──▶ B_LOOK ──▶ B_PICK ──▶ DONE
         (感知 /detections)    (MoveIt)   (/cmd_vel + odom)   (感知)      (MoveIt)      └─▶ ABORT

  * 感知：订阅 /detections（bimanual_perception/yolo_seg_detector 发布，frame=base_link）
  * 规划：MoveItTask —— compute_ik / plan_kinematic_path / compute_cartesian_path / attach
  * 移动：/cmd_vel -> diff_drive_controller，用 odom->base_footprint 的 TF 做闭环
  * 场景：到站后重新把该工位的碰撞体发到 PlanningScene（站 A / 站 B 各一份）
  * 失败：状态机 retry -> 重看一遍再抓；超过次数 -> ABORT（张爪 + 回 STOW 收尾）

用法（工位 A 起仿真，注意别再起 load_scene，任务层自己管场景）：
  ros2 launch bimanual_moveit_config moveit_gazebo.launch.py gui:=false rviz:=false station:=a
  ros2 launch bimanual_perception yolo_seg_detector.launch.py
  python3 -m bimanual_task_manager.task_manager      # 或 ros2 run bimanual_task_manager task_manager
"""

import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.duration import Duration
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3DArray

from bimanual_task_manager.moveit_client import MoveItTask, top_down_quat
from bimanual_task_manager.scene_objects import PLACE_TARGETS, STATION_OBJECTS
from bimanual_task_manager.task_state_machine import State, TaskStateMachine

STOW_LEFT = [-0.17, 0.10, -2.57, 2.52, 1.38, 0.86]
SEED_LEFT = [-2.265, 0.739, -1.475, 0.736, -0.694, -0.285]   # IK 种子（前伸的中转姿态）
GRIP_OPEN = 0.030
GRIP_CLOSE = 0.007
FINGER_BELOW_TCP = 0.030
SHOULDER_LEFT = np.array([0.0, 0.372, 0.770])
STOW_RIGHT = [-2.972, 3.042, 2.57, 0.622, -1.38, -0.594]
SEED_RIGHT = [-0.876, 2.101, 1.154, -0.113, -0.694, 0.188]
# 左右通用的表（工位 A 用左臂；工位 B 台面上相机能看到的那一侧可能归右臂）
SEED = {'left': SEED_LEFT, 'right': SEED_RIGHT}
STOW = {'left': STOW_LEFT, 'right': STOW_RIGHT}
SHOULDER = {'left': SHOULDER_LEFT, 'right': np.array([0.0, -0.372, 0.770])}
REACH_LEFT = 0.86   # 肩到目标的可达半径（UR5e 够得着约 0.85 m；蓝方块那类远处目标距离正好 0.80，写 0.80 会被卡掉）
# 抓完一个之后停的"待命位"（就是第 24 课的 MID_LEFT 中转姿态：前伸、不挡相机）
READY_LEFT = SEED_LEFT
# 往收纳筐里放东西的落点（中心 x, y，TCP 高度固定 0.70）：筐内 0.21 x 0.29 m 的净空，
# 一个方块占 5 cm —— 一次抓多个时轮着放，不然第二个会和第一个撞（曾经 PLACE 只走 50%）
BASKET_DROPS = [(0.78, 0.43), (0.75, 0.37), (0.74, 0.49), (0.76, 0.46), (0.77, 0.49)]   # 都在左臂 IK 能解的范围内（(0.81,0.49)/(0.82,0.37) 解不出来，换掉了）
# 收纳筐在 base_link 下的开口范围（已经放进筐里的东西不要再当目标）
BASKET_ZONE = (0.66, 0.90, 0.27, 0.59)

# 工位名义停靠位姿（世界/map 系）—— 布场景、算地标预测都用它
NOMINAL_POSE = {"a": (-2.20, 1.20, math.pi), "b": (3.25, -1.35, 0.0)}
# 世界系里的"地标"：YOLO 能检测到的物体在 map 里的真实位置（来自 home_scene.sdf）
STATION_LANDMARKS = {
    "a": [("red_cube", -2.93, 1.00), ("blue_cube", -2.93, 1.12), ("green_cylinder", -2.93, 1.24)],
    "b": [("green_cylinder", 3.90, -0.90), ("blue_cube", 3.90, -0.73), ("can", 3.90, -1.80)],
}
# 往托盘上放东西的落点（世界 xy），一次一个位置
TRAY_DROPS_WORLD = [(3.97, -1.35), (3.97, -1.44), (3.97, -1.26), (3.90, -1.35)]


def world_to_base(pose, wx, wy, wz=0.0):
    """世界点 -> 当前 base_link（pose = 机器人在 map/世界里的 (x, y, yaw)）。"""
    x, y, yaw = pose
    c, s = math.cos(-yaw), math.sin(-yaw)
    dx, dy = wx - x, wy - y
    return np.array([c * dx - s * dy, s * dx + c * dy, wz])


def base_to_world(pose, bx, by, bz=0.0):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x + c * bx - s * by, y + s * bx + c * by, bz])


NOMINAL_SIZES = {
    'red_cube': (0.05, 0.05, 0.05),
    'blue_cube': (0.05, 0.05, 0.05),
    'green_cylinder': (0.05, 0.05, 0.07),
    'can': (0.066, 0.066, 0.12),
}


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class TaskManager(MoveItTask):
    def __init__(self):
        super().__init__('bimanual_task_manager')
        self.declare_parameter('spawn_x', -2.20)
        self.declare_parameter('spawn_y', 1.20)
        self.declare_parameter('spawn_yaw', 3.14159265)
        self.declare_parameter('route_world', '0.00,0.05')
        self.declare_parameter('station_b_x', 3.25)
        self.declare_parameter('station_b_y', -1.35)
        self.declare_parameter('station_b_yaw', 0.0)
        self.declare_parameter('look_timeout', 15.0)
        # 只验工位 A：抓完进筐就结束（不去 DRIVE_TO_B）
        self.declare_parameter('stop_after_a', False)

        self.spawn_pose = (float(self.get_parameter('spawn_x').value),
                           float(self.get_parameter('spawn_y').value),
                           float(self.get_parameter('spawn_yaw').value))
        self.station_b = (float(self.get_parameter('station_b_x').value),
                          float(self.get_parameter('station_b_y').value),
                          float(self.get_parameter('station_b_yaw').value))
        self.route_world = [
            tuple(float(v) for v in pair.split(','))
            for pair in str(self.get_parameter('route_world').value).split(';')
            if pair.strip()
        ]
        self.look_timeout = float(self.get_parameter('look_timeout').value)
        self.stop_after_a = bool(self.get_parameter('stop_after_a').value)

        self.place_count = 0       # 往筐里放第几个（决定落点）
        self.tray_count = 0        # 往托盘上放第几个
        self.pose_map = NOMINAL_POSE["a"]   # 机器人当前在 map 里的位姿（到站后由视觉微调更新）
        self.last_side = 'left'
        self.station = 'a'
        self.bad_targets = []      # IK/规划失败的坐标（以后别再选它）
        self.detections = None
        self.detections_time = 0.0
        self.create_subscription(Detection3DArray, '/detections',
                                 self.on_detections, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        # 第 28 课：移动交给 Nav2 —— /navigate_to_pose（Action）
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

    # ------------------------------- 感知 -------------------------------
    def on_detections(self, msg):
        self.detections = msg
        self.detections_time = time.time()

    def detection_list(self):
        """把 /detections 摊平成 [(name, score, center, size), ...]。"""
        out = []
        if self.detections is None:
            return out
        for det in self.detections.detections:
            if not det.results:
                continue
            hyp = det.results[0].hypothesis
            c = det.bbox.center.position
            s = det.bbox.size
            out.append((hyp.class_id, float(hyp.score),
                        np.array([c.x, c.y, c.z]), np.array([s.x, s.y, s.z])))
        return out

    @staticmethod
    def _in_basket(center):
        """已经在收纳筐里的（之前抓进去的）不算新目标。"""
        x0, x1, y0, y1 = BASKET_ZONE
        return x0 <= center[0] <= x1 and y0 <= center[1] <= y1

    def wait_for_target(self, timeout):
        """等一个"某条手臂够得着"的检测结果，取最近的那个。返回 (side, item) 或 None。

        工位 A 桌上都在左臂侧（+y）→ 选 left；工位 B 台面上相机能看到的那个
        （易拉罐在 -y 侧）是右臂够得着 → 选 right。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.spin_for(0.2)
            if self.detections is None or time.time() - self.detections_time > 3.0:
                continue
            candidates = []
            for item in self.detection_list():
                if self.station == 'a' and self._in_basket(item[2]):
                    continue
                if not (0.45 <= item[2][2] <= 0.70):
                    continue
                if any(np.hypot(item[2][0] - bx, item[2][1] - by) < 0.05
                       for bx, by in self.bad_targets):
                    continue
                # 先用左臂（够得着就算）；左臂够不着才轮到右臂。
                # （之前按"离哪个肩近"选：工位 A 的绿圆柱离右肩 0.81 < 左肩 0.85 → 给右臂了，
                #   结果右臂对"筐上方"那段 IK 解不出来 → 绿圆柱一直抓不走。）
                for side in ('left', 'right'):
                    d = float(np.linalg.norm(item[2] - SHOULDER[side]))
                    if d <= REACH_LEFT:
                        candidates.append((d, side, item))
                        break
            if candidates:
                candidates.sort(key=lambda c: c[0])
                _, side, item = candidates[0]
                return (side, item)
        return None

    def rotate_base(self, delta_yaw, timeout=20.0):
        """原地转 delta_yaw 弧度（用 odom 的 yaw 闭环）。只用于"没看到目标时扫一眼"。"""
        start_odom = self.odom_pose()
        if start_odom is None:
            return False
        target_yaw = start_odom[2] + delta_yaw
        t0 = time.time()
        while time.time() - t0 < timeout:
            pose = self.odom_pose()
            if pose is None:
                break
            err = wrap_angle(target_yaw - pose[2])
            if abs(err) < 0.02:
                break
            tw = Twist()
            tw.angular.z = max(-0.30, min(0.30, 1.5 * err))
            self.cmd_pub.publish(tw)
            self.spin_for(0.05)
        self.cmd_pub.publish(Twist())
        self.spin_for(0.4)
        return True

    def look_around(self, timeout):
        """找目标：原地看 -> 手臂收回 STOW（别挡相机）再看 -> 底盘左右各摆 ~15° 扫死角。

        用户提的："没有识别到目标时，左右移动一下头部相机，看看遗漏的死角/被挡住的视角；
        如果还没有，就认为桌面清干净了。" 我们的头部是固定相机（没有云台），
        所以用"收臂 + 原地小幅转向"来代替"摆头"。"""
        target = self.wait_for_target(timeout)
        if target is not None:
            return target

        print('  → 原地没看到目标：先把手臂收回 STOW（别挡相机）再找')
        self.stow_arm()
        target = self.wait_for_target(3.0)
        if target is not None:
            return target

        offset = 0.0
        for d in (0.26, -0.52, 0.26):        # +15° -> -15° -> 回原位
            print('  → 底盘转 %+.0f° 再看' % math.degrees(d))
            self.rotate_base(d)
            offset += d
            target = self.wait_for_target(3.0)
            if target is not None:
                if abs(offset) > 1e-6:
                    self.rotate_base(-offset)   # 转回原朝向
                side, item = target
                name, score, center, size = item
                # 检测结果是"转过的 base_link"下的，转回原朝向后要绕 z 转回来
                c, s = math.cos(offset), math.sin(offset)
                center = np.array([c * center[0] - s * center[1],
                                   s * center[0] + c * center[1], center[2]])
                # 选臂要在"转回原朝向之后"的坐标下重新判（转着的时候判会把左臂目标误判给右臂）
                for cand_side in ('left', 'right'):
                    if float(np.linalg.norm(center - SHOULDER[cand_side])) <= REACH_LEFT:
                        side = cand_side
                        break
                return side, (name, score, center, size)
        if abs(offset) > 1e-6:
            self.rotate_base(-offset)
        print('  → 收臂 + 左右扫过都没目标：认为桌面已清空')
        return None

    # --------------------------- PlanningScene ---------------------------
    def set_station_scene(self, station):
        """换工位：删掉另一个工位的碰撞体，把本站的盒子发进 PlanningScene。

        STATION_OBJECTS 里的坐标是"假设机器人准确停在 NOMINAL_POSE"时的 base_link 值。
        到站后用 self.pose_map（视觉微调后的位姿）折算：名义 base -> 世界 -> 当前 base。"""
        for other, objects in STATION_OBJECTS.items():
            if other == station:
                continue
            for obj_id, _size, _center in objects:
                self.remove_world_box(obj_id)
        nominal = NOMINAL_POSE[station]
        for obj_id, size, center in STATION_OBJECTS[station]:
            wx, wy, wz = base_to_world(nominal, center[0], center[1], center[2])
            local = world_to_base(self.pose_map, wx, wy, wz)
            self.add_world_box(obj_id, [float(v) for v in local], size)

    def map_pose(self):
        """从 TF 读 AMCL 给的 map->base_footprint 位姿 (x, y, yaw)。"""
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_footprint", rclpy.time.Time())
        except Exception:
            return None
        t3 = tf.transform.translation
        q = tf.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return (t3.x, t3.y, yaw)

    def refine_pose(self, station, prior):
        """到站后用 YOLO 检测做"视觉微调"：已知地标的世界坐标 + 它们在 base_link 下的 3D 位置
        -> 2D 刚体最小二乘（Kabsch）反推机器人位姿。检测到 >=2 个地标时连 yaw 一起修。"""
        got = []
        deadline = time.time() + 6.0
        while time.time() < deadline:
            self.spin_for(0.2)
            if self.detections is not None and time.time() - self.detections_time < 3.0:
                got = self.detection_list()
                if got:
                    break
        if not got:
            print("  ! 视觉微调：没有检测结果，沿用先验位姿")
            return prior

        pairs = []
        for name, score, center, size in got:
            for lname, wx, wy in STATION_LANDMARKS.get(station, []):
                if lname != name:
                    continue
                pred = world_to_base(prior, wx, wy)
                if math.hypot(pred[0] - center[0], pred[1] - center[1]) < 0.8:
                    pairs.append((np.array(center[:2], dtype=float), np.array([wx, wy])))
                    break
        if not pairs:
            print("  ! 视觉微调：检测到的物体和地标对不上，沿用先验位姿")
            return prior

        if len(pairs) >= 2:
            A = np.array([p[0] for p in pairs])
            B = np.array([p[1] for p in pairs])
            Ac = A - A.mean(0)
            Bc = B - B.mean(0)
            theta = math.atan2(float(np.sum(Ac[:, 0] * Bc[:, 1] - Ac[:, 1] * Bc[:, 0])),
                               float(np.sum(Ac[:, 0] * Bc[:, 0] + Ac[:, 1] * Bc[:, 1])))
            cc, ss = math.cos(theta), math.sin(theta)
            tvec = B.mean(0) - np.array([cc * A.mean(0)[0] - ss * A.mean(0)[1],
                                         ss * A.mean(0)[0] + cc * A.mean(0)[1]])
            pose = (float(tvec[0]), float(tvec[1]), theta)
        else:
            a, b = pairs[0]
            x, y, yaw = prior
            cc, ss = math.cos(yaw), math.sin(yaw)
            px = x + cc * a[0] - ss * a[1]
            py = y + ss * a[0] + cc * a[1]
            pose = (x + (b[0] - px), y + (b[1] - py), yaw)

        resid = max(np.linalg.norm(world_to_base(pose, b[0], b[1])[:2] - a) for a, b in pairs)
        print("  视觉微调: %d 个地标" % len(pairs))
        print("    先验(AMCL)  = (%.3f, %.3f, %.3f rad)" % prior)
        print("    视觉修正后  = (%.3f, %.3f, %.3f rad)  最大残差 %.3f m" % (pose[0], pose[1], pose[2], resid))
        return pose

    # ------------------------------ 底层移动 ------------------------------
    def odom_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform('odom', 'base_footprint',
                                                 rclpy.time.Time())
        except Exception:                       # noqa: BLE001
            return None
        t = tf.transform.translation
        q = tf.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return np.array([t.x, t.y, yaw])

    def world_to_odom(self, x, y, yaw):
        """世界坐标 -> odom（odom 原点 = 出生点，x 轴 = 出生时的车头方向）。"""
        x0, y0, yaw0 = self.spawn_pose
        c, s = math.cos(-yaw0), math.sin(-yaw0)
        dx, dy = x - x0, y - y0
        return c * dx - s * dy, s * dx + c * dy, yaw - yaw0

    def drive_to(self, x, y, yaw=None, timeout=90.0, tol_xy=0.05, tol_yaw=0.06):
        """开到一个 odom 目标点。

        yaw=None 表示"中间航点"：到点到就算过，**不原地转朝向**。
        （踩过的坑：中间航点也要求对齐 yaw=0，车会在门洞里原地打转，被门框卡住，
          轮子空转、里程计还在涨 —— 看着"到了"，其实车根本没动。）
        """
        started = time.time()
        twist = Twist()
        next_log = 0.0
        while time.time() - started < timeout:
            pose = self.odom_pose()
            if pose is not None:
                dx, dy = x - pose[0], y - pose[1]
                dist = math.hypot(dx, dy)
                heading = wrap_angle(math.atan2(dy, dx) - pose[2]) if dist > 1e-6 else 0.0
                if dist > tol_xy:
                    if abs(heading) > 0.35:
                        twist.linear.x = 0.0
                        twist.angular.z = max(-0.4, min(0.4, 1.0 * heading))
                    else:
                        twist.linear.x = max(0.06, min(0.20, 0.6 * dist))
                        twist.angular.z = max(-0.4, min(0.4, 1.0 * heading))
                elif yaw is None:
                    self.cmd_pub.publish(Twist())
                    self.spin_for(0.2)
                    return True
                else:
                    yaw_err = wrap_angle(yaw - pose[2])
                    if abs(yaw_err) < tol_yaw:
                        self.cmd_pub.publish(Twist())
                        self.spin_for(0.3)
                        return True
                    twist.linear.x = 0.0
                    twist.angular.z = max(-0.3, min(0.3, 0.8 * yaw_err))
                if time.time() > next_log:
                    print('    drive: pose=(%.2f, %.2f, %.2f) -> target=(%.2f, %.2f) '
                          'dist=%.2f heading=%.2f' %
                          (pose[0], pose[1], pose[2], x, y, dist, heading))
                    next_log = time.time() + 2.0
            self.cmd_pub.publish(twist)
            self.spin_for(0.1)
        self.cmd_pub.publish(Twist())
        self.spin_for(0.3)
        return False

    def navigate_to_map(self, x, y, yaw, timeout=240.0):
        """调 Nav2 的 /navigate_to_pose，目标点给在 map 坐标系里。

        地图是 tools/make_home_map.py 按世界坐标画的 -> map 坐标系就是仿真世界坐标系，
        工位 B 的坐标直接写 (3.25, -1.35, 0) 就行。
        """
        if not self.nav_client.wait_for_server(timeout_sec=60.0):
            print('  ! navigate_to_pose 服务端不在（Nav2 起了吗？）')
            return False
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)
        print('  navigate_to_pose -> map (%.2f, %.2f, yaw %.2f)' % (x, y, yaw))
        accept = self.nav_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, accept, timeout_sec=20.0)
        handle = accept.result() if accept.done() else None
        if handle is None or not handle.accepted:
            print('  ! 导航目标被拒绝')
            return False
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=timeout)
        if not result_future.done():
            print('  ! 导航超时 %.0f s' % timeout)
            handle.cancel_goal_async()
            return False
        status = result_future.result().status
        print('  navigate_to_pose 结束: status=%d (4=成功)' % status)
        return status == 4

    def back_up(self, distance=0.30, timeout=20.0):
        """先直着倒退一段。

        工位 A 停车时车头离餐桌只有 0.63 m，原地转向时车/手臂贴着桌子
        （试过两次都在这里把车顶到桌子上、车身被顶歪）。先退 30 cm 腾出空间再转。
        """
        start = self.odom_pose()
        if start is None:
            return False
        started = time.time()
        twist = Twist()
        while time.time() - started < timeout:
            pose = self.odom_pose()
            if pose is not None and math.hypot(pose[0] - start[0], pose[1] - start[1]) >= distance:
                break
            twist.linear.x = -0.12
            twist.angular.z = 0.0
            self.cmd_pub.publish(twist)
            self.spin_for(0.1)
        self.cmd_pub.publish(Twist())
        self.spin_for(0.4)
        pose = self.odom_pose()
        print('  back_up -> odom pose=(%.2f, %.2f, %.2f)' %
              (pose[0], pose[1], pose[2]) if pose is not None else '  back_up -> ?')
        return True

    def drive_route(self):
        """按航点从工位 A 开到工位 B（世界坐标），到终点后再对准工位 B 的朝向。"""
        self.back_up(0.30)
        for wx, wy in self.route_world:
            ox, oy, _ = self.world_to_odom(wx, wy, 0.0)
            print('  waypoint world=(%.2f, %.2f) odom=(%.2f, %.2f)' % (wx, wy, ox, oy))
            if not self.drive_to(ox, oy, yaw=None, timeout=60.0, tol_xy=0.10):
                print('  ! 中途航点超时，继续下一个')
        bx, by, byaw = self.station_b
        ox, oy, oyaw = self.world_to_odom(bx, by, byaw)
        return self.drive_to(ox, oy, yaw=oyaw, timeout=120.0, tol_xy=0.04, tol_yaw=0.06)

    # ------------------------------ 抓放 ------------------------------
    def pick_and_place(self, target, place):
        """抓一个目标 -> 放到 place（'basket' | 'tray'）。返回 True/False。"""
        side, item = target
        name, score, center, size = item
        self.last_side = side
        quat = top_down_quat(0.0)
        bottom = center[2] - size[2] / 2.0
        grasp_z = bottom + FINGER_BELOW_TCP + 0.010
        pre = np.array([center[0], center[1], grasp_z + 0.12])
        grasp = np.array([center[0], center[1], grasp_z])
        lift = np.array([center[0], center[1], grasp_z + 0.15])

        if place == 'basket':
            dx, dy = BASKET_DROPS[self.place_count % len(BASKET_DROPS)]
            self.place_count += 1
            drop = np.array([dx, dy, PLACE_TARGETS['basket']['drop_z']])
            above = np.array([dx - 0.03, dy - 0.08, 0.80])
        else:
            # 托盘的世界位置已知；用视觉微调后的 pose_map 折算到 base_link；多个物体换落点
            twx, twy = TRAY_DROPS_WORLD[self.tray_count % len(TRAY_DROPS_WORLD)]
            self.tray_count += 1
            ax, ay, _ = world_to_base(self.pose_map, twx, twy)
            drop_z = PLACE_TARGETS['tray']['surface_z'] + size[2] / 2.0 + 0.016
            above = np.array([ax, ay, drop_z + 0.15])
            drop = np.array([ax, ay, drop_z])

        print('  target %s [%s] score=%.2f center=[%.3f %.3f %.3f]' %
              (name, side, score, center[0], center[1], center[2]))

        # ---- IK（MoveIt /compute_ik）----
        sols = {}
        seed = np.array(SEED[side])

        def solve(point, label, fallback=False):
            """用上一个解当种子解 IK；fallback=True 时解不出来再用固定种子 SEED[side] 试一次。

            pregrasp→grasp→lift 要分支连续（笛卡尔直线段），所以不让 fallback；
            above/drop 本来就靠 OMPL 飞过去，分支不一致没关系 —— 绿圆柱那次 lift 用了
            +0.10 的低抬升之后，从那个解出发去解筐上方的 above 就解不出来了。"""
            nonlocal seed
            q = self.ik_tcp(side, point, quat, seed=seed, fingers=GRIP_OPEN)
            if q is None and fallback:
                q = self.ik_tcp(side, point, quat, seed=np.array(SEED[side]), fingers=GRIP_OPEN)
            if q is None:
                print('  ! IK failed: %s' % label)
                return False
            sols[label] = q
            seed = q
            return True

        for label, point in (('pregrasp', pre), ('grasp', grasp)):
            if not solve(point, label):
                self.bad_targets.append((float(center[0]), float(center[1])))
                print('  → 这个目标先拉黑，下一轮 LOOK 跳过它')
                return False

        # lift：默认抬 15 cm。但伸到可达边缘的目标（比如工位 A 最远的绿圆柱，
        # 肩到它 0.85 m）抬 15 cm 那个位姿的 IK 解不出来 —— 依次降低抬升高度，
        # 取第一个有解的。这样"桌上的东西"能靠感知依次抓完，不会因为一个够不着的
        # 高度就把整个工位判成"没目标了"。
        lifted = False
        for dz in (0.15, 0.10, 0.08, 0.06):
            lift_try = np.array([center[0], center[1], grasp_z + dz])
            if solve(lift_try, 'lift'):
                lift = lift_try
                lifted = True
                print('  lift 高度: +%.2f m' % dz)
                break
        if not lifted:
            self.bad_targets.append((float(center[0]), float(center[1])))
            print('  → 这个目标先拉黑，下一轮 LOOK 跳过它')
            return False

        # above：筐上方的中转点。IK 偶发解不出来（比如第 3 个筐内落点 (0.81,0.49) 对应的
        # (0.78,0.41,0.80) 两个种子都失败）→ 换几个候选点直到有解
        above_candidates = [above]
        if place == 'basket':
            above_candidates += [np.array([0.75, 0.35, 0.80]), np.array([0.78, 0.38, 0.80]),
                                 np.array([0.74, 0.40, 0.80])]
        got_above = False
        for cand in above_candidates:
            if solve(cand, 'above', fallback=True):
                above = np.asarray(cand, dtype=float)
                got_above = True
                break
        if not got_above:
            self.bad_targets.append((float(center[0]), float(center[1])))
            print('  → 这个目标先拉黑，下一轮 LOOK 跳过它')
            return False

        if not solve(drop, 'drop', fallback=True):
            self.bad_targets.append((float(center[0]), float(center[1])))
            print('  → 这个目标先拉黑，下一轮 LOOK 跳过它')
            return False

        print('  STEP OPEN')
        self.grip(side, GRIP_OPEN, 1.0)

        print('  STEP PREGRASP (OMPL)')
        traj = self.plan_joint_goal(side, sols['pregrasp'])
        if traj is None or not self.exec_arm(side, traj):
            return False

        print('  STEP GRASP (Cartesian)')
        traj, frac, _code = self.plan_cartesian(side, [(grasp, quat)], max_step=0.01)
        if frac < 0.99:
            # pregrasp -> grasp 是一段 12 cm 的竖直下降，终点就在方块里（手指夹住它），
            # 碰撞检查偶尔会判 "碰"。这里关掉碰撞检查再试一次（直线下降本身是安全的）。
            print('    fraction=%.2f -> 关掉碰撞检查重试' % frac)
            traj, frac, _code = self.plan_cartesian(side, [(grasp, quat)], max_step=0.01,
                                                    avoid_collisions=False)
        print('    fraction=%.2f' % frac)
        if frac < 0.99 or not self.exec_arm(side, traj):
            return False

        print('  STEP CLOSE')
        self.grip(side, GRIP_CLOSE, 1.5)

        print('  STEP ATTACH')
        self.attach_box(side, name, center, NOMINAL_SIZES.get(name, tuple(size)))

        print('  STEP LIFT (Cartesian)')
        traj, frac, _code = self.plan_cartesian(side, [(lift, quat)], max_step=0.01)
        print('    fraction=%.2f' % frac)
        if frac < 0.99 or not self.exec_arm(side, traj):
            return False

        print('  STEP CARRY (OMPL)')
        traj = self.plan_joint_goal(side, sols['above'])
        if traj is None or not self.exec_arm(side, traj):
            return False

        print('  STEP PLACE (Cartesian)')
        traj, frac, _code = self.plan_cartesian(side, [(drop, quat)], max_step=0.01)
        print('    fraction=%.2f' % frac)
        if frac < 0.99 or not self.exec_arm(side, traj):
            return False

        print('  STEP OPEN (drop)')
        self.grip(side, GRIP_OPEN, 1.0)

        print('  STEP DETACH')
        self.detach_object(side, name)
        self.add_world_box(name,
                           [drop[0], drop[1], drop[2] - 0.02],
                           NOMINAL_SIZES.get(name, tuple(size)))

        print('  STEP RETREAT (Cartesian up)')
        traj, frac, _code = self.plan_cartesian(side, [(above, quat)], max_step=0.01)
        if frac >= 0.99:
            self.exec_arm(side, traj)

        # 抓完一个**不回家**：OMPL 退到待命位（READY），A_LOOK 接着看还有没有下一个
        return self.park_arm()

    def park_arm(self, side=None):
        """抓完一个之后的"待命位"：就停在筐上方（Cartesian 退上来的那个 above 点）。

        踩过的坑：一开始让它 OMPL 回第 24 课的 MID_LEFT（TCP≈(0.55,0.25,0.80)），
        结果那条手臂正好挡在相机和桌上剩下的方块之间 → 检测到的是"被挡掉一半"的
        方块，中心偏了 18 cm（0.555 vs 0.73）→ 下一步 IK / OMPL 全失败。
        停在筐上方 (0.75,0.35,0.80) 不挡视线（它在物体后面、偏左 0.2 m），
        也不用多走一段路。真正收工才 stow_arm()。
        """
        print('  STEP PARK: 留在筐上方待命（不回 home）')
        return True

    def stow_arm(self, side=None):
        """OMPL 收回 STOW（只有收工 / 收尾才做）。"""
        side = side or self.last_side
        print('  STEP STOW (OMPL) [%s]' % side)
        traj = self.plan_joint_goal(side, STOW[side])
        if traj is None:
            print('  ! STOW 规划失败，手臂停在原地')
            return False
        return self.exec_arm(side, traj)

    def safe_cleanup(self):
        """ABORT 收场：张爪 + OMPL 回 STOW。"""
        print('  cleanup: open gripper + stow (OMPL)')
        self.grip(self.last_side, GRIP_OPEN, 1.0)
        self.stow_arm()

    # ------------------------------ 主循环 ------------------------------
    def run(self):
        machine = TaskStateMachine(max_retries=2)
        current_target = None
        while rclpy.ok() and not machine.is_finished():
            state = machine.state
            print('STATE %s' % state.value, flush=True)

            if state == State.IDLE:
                self.wait_ready(timeout=90.0)
                self.set_station_scene('a')
                machine.advance('ok')

            elif state == State.A_LOOK:
                current_target = self.look_around(self.look_timeout)
                if current_target is None:
                    if machine.picked['a'] > 0:
                        print('  ! 工位 A 没有更多目标了（已抓 %d 个）' % machine.picked['a'])
                        machine.go(State.A_STOW, 'no more targets')
                    else:
                        print('  ! 工位 A 没看到可抓的目标')
                        machine.advance('retry', 'no target')
                else:
                    print('  see %s [%s] score=%.2f center=%s' %
                          (current_target[1][0], current_target[0], current_target[1][1],
                           np.round(current_target[1][2], 3)))
                    machine.advance('ok')

            elif state == State.A_PICK:
                ok = self.pick_and_place(current_target, 'basket')
                if ok:
                    machine.picked['a'] += 1
                    print('  picked at A: %d' % machine.picked['a'])
                machine.advance('ok' if ok else 'retry', 'pick A')
                if ok and self.stop_after_a:
                    print('  stop_after_a=true -> 工位 A 任务完成，结束')
                    machine.state = State.DONE

            elif state == State.A_STOW:
                self.stow_arm()
                machine.advance('ok')

            elif state == State.DRIVE_TO_B:
                bx, by, byaw = self.station_b
                ok = self.navigate_to_map(bx, by, byaw)
                if ok:
                    self.station = 'b'
                    amcl = self.map_pose() or NOMINAL_POSE['b']
                    print('  到站 AMCL 位姿 = (%.3f, %.3f, %.3f rad)' % amcl)
                    self.pose_map = self.refine_pose('b', amcl)
                    self.set_station_scene('b')
                machine.advance('ok' if ok else 'fail', 'navigate')

            elif state == State.B_LOOK:
                current_target = self.look_around(self.look_timeout)
                if current_target is None:
                    if machine.picked['b'] > 0:
                        print('  ! 工位 B 没有更多目标了（已抓 %d 个）' % machine.picked['b'])
                        machine.go(State.B_STOW, 'no more targets')
                    else:
                        print('  ! 工位 B 没看到可抓的目标')
                        machine.advance('retry', 'no target')
                else:
                    print('  see %s [%s] score=%.2f center=%s' %
                          (current_target[1][0], current_target[0], current_target[1][1],
                           np.round(current_target[1][2], 3)))
                    machine.advance('ok')

            elif state == State.B_PICK:
                ok = self.pick_and_place(current_target, 'tray')
                if ok:
                    machine.picked['b'] += 1
                    print('  picked at B: %d' % machine.picked['b'])
                machine.advance('ok' if ok else 'retry', 'pick B')

            elif state == State.B_STOW:
                self.stow_arm()
                machine.advance('ok')

        if machine.state == State.ABORT:
            self.safe_cleanup()
            print('TASK: ABORT')
        else:
            print('TASK: DONE')

        print('state history:')
        for item in machine.history:
            print('   ', item)

def main():
    rclpy.init()
    node = TaskManager()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()