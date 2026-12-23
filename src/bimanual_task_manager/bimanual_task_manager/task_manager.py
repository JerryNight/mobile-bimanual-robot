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

import json
import math
import os
import re
import shutil
import subprocess
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3DArray

from bimanual_task_manager.moveit_client import MoveItTask, top_down_quat
from bimanual_task_manager.episode_bridge import EpisodeEventSink
from bimanual_task_manager.scene_objects import PLACE_TARGETS, STATION_OBJECTS
from bimanual_task_manager.task_state_machine import State, TaskStateMachine

STOW_LEFT = [-0.17, 0.10, -2.57, 2.52, 1.38, 0.86]
SEED_LEFT = [-2.265, 0.739, -1.475, 0.736, -0.694, -0.285]   # IK 种子（前伸的中转姿态）
GRIP_OPEN = 0.034   # 手指张到最大（限位 0.035）：罐子直径 0.066，张 0.034 时单边余量 1.5 cm（0.030 只有 1.1 cm）
GRIP_CLOSE = 0.007
FINGER_BELOW_TCP = 0.050   # URDF 实测：指尖在 TCP 下方 0.05 m（手指 z 0.025~0.105，TCP 0.075）
SHOULDER_LEFT = np.array([0.0, 0.372, 0.770])
STOW_RIGHT = [-2.972, 3.042, 2.57, 0.622, -1.38, -0.594]
SEED_RIGHT = [-0.876, 2.101, 1.154, -0.113, -0.694, 0.188]
# 左右通用的表（工位 A 用左臂；工位 B 台面上相机能看到的那一侧可能归右臂）
SEED = {'left': SEED_LEFT, 'right': SEED_RIGHT}
STOW = {'left': STOW_LEFT, 'right': STOW_RIGHT}
SHOULDER = {'left': SHOULDER_LEFT, 'right': np.array([0.0, -0.372, 0.770])}
REACH = 0.86        # 肩到 TCP 的可达半径（UR5e 约 0.85 m；留一点余量）
READY_LEFT = SEED_LEFT

# ---- 放置几何（关键：TCP 到被夹物体底面的距离处处一致）----
GRASP_CLEARANCE = 0.010
OBJ_BOTTOM_BELOW_TCP = FINGER_BELOW_TCP + GRASP_CLEARANCE   # 0.04 m
PLACE_ABOVE_DZ = 0.12

# 收纳筐落点（名义 base_link 下的筐内 xy）。BASKET_SLOTS 按优先顺序；
# 已经被占用的落点（距离 < BASKET_SLOT_MIN_SEP）不会再选。
# 第 3 个落点 (0.76,0.50) 实测：垂直 above (same xy, z 0.82) -> drop 笛卡尔 100% 成功；
# 旧的 above (dx-0.03, dy-0.08) 斜着下去在第 3 个落点只走到 57%（关节限位）。
BASKET_SLOTS = [(0.78, 0.43), (0.75, 0.36), (0.76, 0.50), (0.75, 0.52)]
BASKET_SLOT_MIN_SEP = 0.065
# 收纳筐在 base_link 下的开口范围（已经放进筐里的东西不要再当目标）
BASKET_ZONE = (0.66, 0.90, 0.27, 0.59)

# 工位名义停靠位姿（世界/map 系）—— 布场景、算地标预测都用它
NOMINAL_POSE = {"a": (-2.20, 1.20, math.pi), "b": (3.25, -1.35, 0.0)}
# 世界系里的"地标"：YOLO 能检测到的物体在 map 里的真实位置（来自 home_scene.sdf）
STATION_LANDMARKS = {
    "a": [("red_cube", -2.93, 1.00), ("blue_cube", -2.93, 1.12), ("green_cylinder", -2.93, 1.24)],
    "b": [("green_cylinder", 3.90, -0.90), ("blue_cube", 3.90, -0.73), ("can", 3.90, -1.80)],
}
# 托盘（世界系）：盘板中心 (3.97,-1.35)，板面 0.24(x) x 0.36(y)，两个把手在板左右两侧
# y=-1.48 / -1.22（高 10 cm）。落点网格铺在两把手之间，使用时按"离该肩近"排序。
TRAY_CENTER_WORLD = (3.97, -1.35)
TRAY_GRID = [(ox, oy) for ox in (-0.06, -0.03, 0.0, 0.03, 0.06)
             for oy in (-0.08, -0.04, 0.0, 0.04, 0.08)]
TRAY_SLOT_MIN_SEP = 0.065
TRAY_RELEASE_GAP = 0.020    # 松爪时物体底面高于盘面 2 cm
BASKET_FLOOR_Z = 0.602      # 收纳筐内底板上表面（basket_bottom 0.597 + 0.005）
BASE_LINK_Z = 0.22          # base_link 离地高度（chassis base_height）：世界 z = base 系 z + 0.22

# ---- 第 30 课：抓/放成功校验（仿真专用 Gazebo 真值；真机没有 gz CLI 时自动跳过）----
GZ_MODEL_NAMES = {
    'a': {'red_cube': 'living_red_cube', 'blue_cube': 'living_blue_cube',
          'green_cylinder': 'living_green_cylinder'},
    'b': {'can': 'kitchen_can', 'green_cylinder': 'kitchen_green_cylinder',
          'blue_cube': 'kitchen_blue_cube'},
}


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


# 桌面/台面在 base_link 下的高度（和 scene_objects 一致）：用来卡检测的 z 是否合理
STATION_SURFACE_Z = {'a': 0.598, 'b': 0.520}


def expected_center_z(station, name):
    """物体立在台面上时的中心高度；类别不认识返回 None。"""
    size = NOMINAL_SIZES.get(name)
    z0 = STATION_SURFACE_Z.get(station)
    if size is None or z0 is None:
        return None
    return z0 + size[2] / 2.0


# 每个工位实际存在的可抓类别（来自 scene_objects.STATION_OBJECTS）。
# 场景里没有的类别（比如工位 A 没有 can）一律不接：曾把 A 桌面上一个 0.87 分的假 can
# 当目标，白白触发了 5 cm 底盘微调。
STATION_CLASSES = {st: {o[0] for o in objs if o[0] in NOMINAL_SIZES}
                   for st, objs in STATION_OBJECTS.items()}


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
        self.declare_parameter('episode_id', '')
        self.declare_parameter('events_path', '')
        self.declare_parameter('candidate_id', '')
        self.episode_id = str(self.get_parameter('episode_id').value)
        self.events_path = str(self.get_parameter('events_path').value)
        self.experiment_candidate_id = str(self.get_parameter('candidate_id').value)
        self.event_sink = None
        self._attempt_count = 0
        self._retry_count = 0
        if self.episode_id and self.events_path:
            self.event_sink = EpisodeEventSink(self.events_path, self.episode_id)
            self.get_logger().info(
                'EPISODE_BRIDGE enabled id=%s path=%s' % (self.episode_id, self.events_path))
        elif self.episode_id or self.events_path:
            self.get_logger().warning('EPISODE_BRIDGE disabled: set both episode_id and events_path')

        self.place_count = 0       # 往筐里放第几个（决定落点）
        self.tray_count = 0        # 往托盘上放第几个
        self.pose_map = NOMINAL_POSE["a"]   # 机器人当前在 map 里的位姿（到站后由视觉微调更新）
        self.last_side = 'left'
        self.station = 'a'
        self.bad_targets = []      # IK/规划失败的坐标（以后别再选它）
        self.basket_used = []      # 已占用的筐内落点（名义 base 坐标）
        self.tray_used = []        # 已占用的托盘落点（世界 xy）
        self.moved_objects = {'a': {}, 'b': {}}   # 已经搬走/放下的物体
        self.holding = False       # 夹爪里是否还抓着物体（失败收尾用）
        self.holding_name = None
        self.shift_count = 0       # 为够到放置点而微调底盘的次数
        self.detections = None
        self.detections_time = 0.0
        self.wm_objects = []       # 语义世界模型快照（/world_model/objects）
        self.wm_stamp = 0.0
        self.wm_query_ok = False
        self._yaw_off = 0.0        # 扫视时相对 pose_map 的偏航偏移（供世界模型换算用）
        self.create_subscription(Detection3DArray, '/detections',
                                 self.on_detections, 10)
        # 第 30 课：世界模型接口（发布 pose_map / 事件；订阅实例表）
        self.wm_event_pub = self.create_publisher(String, '/world_model/events', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/world_model/robot_pose', 10)
        latched = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/world_model/objects', self.on_world_objects, latched)
        self._publish_robot_pose()
        # 1 Hz 心跳：世界模型"用过期的位姿就退回 TF(AMCL)"会把 map 坐标带偏，所以周期性地重发 pose_map
        self.create_timer(1.0, self._publish_robot_pose)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        # 第 28 课：移动交给 Nav2 —— /navigate_to_pose（Action）
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

    # ------------------------- optional Episode Bridge -------------------------
    def _emit_event(self, stage, event, status='INFO', payload=None):
        if self.event_sink is None:
            return None
        return self.event_sink.emit(
            stage=stage, event=event, status=status,
            sim_time_ns=int(self.get_clock().now().nanoseconds),
            wall_time_ns=time.time_ns(),
            attempt_index=max(1, int(self._attempt_count)),
            payload=payload or {},
        )

    @staticmethod
    def _target_payload(item, arm=None):
        name, score, center, size = item
        return {
            'target_class': str(name),
            'score': round(float(score), 4),
            'center_base_link': [round(float(v), 4) for v in center],
            'size': [round(float(v), 4) for v in size],
            'arm': str(arm) if arm is not None else None,
        }

    # Wrappers below only observe inherited MoveItTask calls; control logic stays unchanged.
    def ik_tcp(self, *args, **kwargs):
        side = kwargs.get('side', args[0] if args else 'unknown')
        q = super().ik_tcp(*args, **kwargs)
        self._emit_event('IK', 'IK_RESULT', 'SUCCESS' if q is not None else 'FAILED',
                         {'arm': str(side), 'label': 'ik_tcp'})
        return q

    def plan_joint_goal(self, *args, **kwargs):
        side = kwargs.get('side', args[0] if args else 'unknown')
        t0 = time.time()
        traj = super().plan_joint_goal(*args, **kwargs)
        self._emit_event('PLAN', 'PLAN_RESULT', 'SUCCESS' if traj is not None else 'FAILED',
                         {'arm': str(side), 'kind': 'ompl', 'elapsed_wall_s': round(time.time() - t0, 3)})
        return traj

    def plan_cartesian(self, *args, **kwargs):
        side = kwargs.get('side', args[0] if args else 'unknown')
        t0 = time.time()
        traj, frac, code = super().plan_cartesian(*args, **kwargs)
        ok = traj is not None and frac >= 0.99
        self._emit_event('PLAN', 'PLAN_RESULT', 'SUCCESS' if ok else 'FAILED',
                         {'arm': str(side), 'kind': 'cartesian', 'fraction': round(float(frac), 4),
                          'error_code': int(code), 'elapsed_wall_s': round(time.time() - t0, 3)})
        return traj, frac, code

    def exec_arm(self, side, jt, settle=0.4, watch=False):
        t0 = time.time()
        ok = super().exec_arm(side, jt, settle=settle, watch=watch)
        self._emit_event('EXEC', 'EXEC_RESULT', 'SUCCESS' if ok else 'FAILED',
                         {'arm': str(side), 'kind': 'arm', 'elapsed_wall_s': round(time.time() - t0, 3)})
        return ok

    def grip(self, side, value, duration=1.5):
        self._emit_event('GRIP', 'GRIPPER_COMMANDED', 'STARTED',
                         {'arm': str(side), 'opening_cmd_m': float(value), 'duration_s': float(duration)})
        t0 = time.time()
        ok = super().grip(side, value, duration=duration)
        self._emit_event('EXEC', 'EXEC_RESULT', 'SUCCESS' if ok else 'FAILED',
                         {'arm': str(side), 'kind': 'gripper', 'opening_cmd_m': float(value),
                          'elapsed_wall_s': round(time.time() - t0, 3)})
        return ok

    def attach_box(self, side, obj_id, center, size, touch_links=None):
        result = super().attach_box(side, obj_id, center, size, touch_links=touch_links)
        self._emit_event('GRIP', 'LOGICAL_ATTACHED', 'INFO',
                         {'arm': str(side), 'object_class': str(obj_id), 'attachment_kind': 'moveit_logical'})
        return result

    def detach_object(self, side, obj_id):
        result = super().detach_object(side, obj_id)
        self._emit_event('GRIP', 'LOGICAL_DETACHED', 'INFO',
                         {'arm': str(side), 'object_class': str(obj_id)})
        return result

    def rotate_base(self, delta_yaw, timeout=20.0):
        t0 = time.time()
        ok = self._rotate_base_uninstrumented(delta_yaw, timeout=timeout)
        self._emit_event('BASE', 'BASE_ROTATE_RESULT', 'SUCCESS' if ok else 'FAILED',
                         {'requested_delta_rad': float(delta_yaw), 'elapsed_wall_s': round(time.time() - t0, 3)})
        return ok

    def micro_shift_base(self, dx, speed=0.05, timeout=10.0, budget=True):
        before = tuple(float(v) for v in self.pose_map)
        moved = self._micro_shift_base_uninstrumented(dx, speed=speed, timeout=timeout, budget=budget)
        self._emit_event('BASE', 'MICRO_SHIFT_RESULT', 'SUCCESS' if moved is not None else 'FAILED',
                         {'requested_dx_m': float(dx),
                          'actual_dx_m': (round(float(moved), 4) if moved is not None else None),
                          'budget': bool(budget), 'shift_count': int(self.shift_count),
                          'pose_map_before': [round(v, 4) for v in before],
                          'pose_map_after': [round(float(v), 4) for v in self.pose_map]}) 
        return moved

    def look_around(self, timeout):
        self._emit_event('LOOK', 'LOOK_STARTED', 'STARTED',
                         {'station': self.station, 'timeout_s': float(timeout)})
        t0 = time.time()
        result = self._look_around_uninstrumented(timeout)
        if result is None:
            self._emit_event('LOOK', 'LOOK_RESULT', 'FAILED',
                             {'station': self.station, 'found': False, 'elapsed_wall_s': round(time.time() - t0, 3)})
        else:
            side, item = result
            payload = self._target_payload(item, arm=side)
            payload['station'] = self.station
            self._emit_event('TARGET', 'TARGET_SELECTED', 'INFO', payload)
            self._emit_event('LOOK', 'LOOK_RESULT', 'SUCCESS',
                             {'station': self.station, 'found': True, 'target_class': str(item[0]),
                              'elapsed_wall_s': round(time.time() - t0, 3)})
        return result

    # ------------------------------- 感知 -------------------------------
    def on_detections(self, msg):
        self.detections = msg
        self.detections_time = time.time()

    # ------------------------- 第 30 课：世界模型接口 -------------------------
    def on_world_objects(self, msg):
        try:
            payload = json.loads(msg.data)
        except Exception:
            return
        self.wm_objects = payload.get('objects', [])
        self.wm_stamp = time.time()
        self.wm_query_ok = True

    def world_model_alive(self):
        return bool(self.wm_query_ok) and (time.time() - self.wm_stamp) < 5.0

    def _publish_robot_pose(self, yaw_offset=None):
        """把 pose_map（map 系）发给世界模型：它用这个位姿把 base_link 的检测变换到 map。

        扫视时底盘在转，_rotate_base_uninstrumented 会边转边把 (pose_map.yaw + self._yaw_off)
        发出去，检测才不会被贴到错误的 map 位置。yaw_offset=None 时用 self._yaw_off。"""
        if not hasattr(self, 'pose_pub'):
            return
        if yaw_offset is None:
            yaw_offset = getattr(self, '_yaw_off', 0.0)
        msg = PoseStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = float(self.pose_map[0])
        msg.pose.position.y = float(self.pose_map[1])
        msg.pose.position.z = 0.0
        yaw = float(self.pose_map[2]) + float(yaw_offset)
        msg.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.orientation.w = math.cos(yaw / 2.0)
        self.pose_pub.publish(msg)

    def publish_wm_event(self, etype, **fields):
        payload = {'type': etype}
        payload.update(fields)
        if hasattr(self, 'wm_event_pub'):
            self.wm_event_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def pick_from_world(self):
        """①+② 的核心：向世界模型要"本站还有哪些 on_surface 物体"，转 base 系后选一个可抓的。"""
        if not self.world_model_alive():
            return None
        place = 'basket' if self.station == 'a' else 'tray'
        cands = []
        for o in self.wm_objects:
            if o.get('station') != self.station or o.get('state') != 'on_surface':
                continue
            cls = str(o.get('class', ''))
            if cls not in STATION_CLASSES.get(self.station, set()):
                continue
            if cls == self.holding_name:
                continue
            lx, ly = world_to_base(self.pose_map, float(o['x']), float(o['y']))[:2]
            ez = expected_center_z(self.station, cls)
            if ez is None:
                ez = float(o.get('z', 0.6))
            center = np.array([lx, ly, ez])
            if any(np.hypot(center[0] - bx, center[1] - by) < 0.05 for bx, by in self.bad_targets):
                continue
            size = np.array(NOMINAL_SIZES.get(cls, o.get('size', [0.05, 0.05, 0.05])))
            item = (cls, float(o.get('score', 0.9)), center, size)
            side = self.pick_arm_for(center, place)
            if side is None:
                continue
            d = float(np.linalg.norm(center - SHOULDER[side]))
            cands.append((d, side, item))
        if not cands:
            return None
        cands.sort(key=lambda c: c[0])
        _, side, item = cands[0]
        return (side, item)

    def _fresh_det_for(self, name, center_base=None, max_d=0.12, max_age=1.0):
        """当前 /detections 里有没有该类别的新鲜检测（可选：离 center_base 不超过 max_d）。"""
        if self.detections is None or time.time() - self.detections_time > max_age:
            return None
        ez = expected_center_z(self.station, name)
        best = None
        for (nm, sc, c, sz) in self.detection_list():
            if nm != name or sc < 0.80:
                continue
            if ez is not None and abs(c[2] - ez) > 0.05:
                continue
            if center_base is not None and math.hypot(c[0] - center_base[0],
                                                      c[1] - center_base[1]) > max_d:
                continue
            if best is None or sc > best[1]:
                best = (nm, sc, c, sz)
        return best

    def _wait_fresh_det_for(self, name, timeout=2.0):
        """等一帧该类别的新鲜检测（转头看之后用）。"""
        t_end = time.time() + timeout
        self.detections = None
        while time.time() < t_end:
            self.spin_for(0.15)
            got = self._fresh_det_for(name, None, 1.0, 0.5)
            if got is not None:
                return got
        return None

    def refine_target_live(self, side, item):
        """抓之前的"视觉伺服"：用当前/转头后的新鲜检测修正目标 xy。

        为什么：世界模型给的位置是 EMA（多视角混合，B 站实测有 2~3 cm 误差），而张爪的手指
        单边余量只有 1.6~2.4 cm —— 偏 2.7 cm 就会把罐子碰下台面。工位 B 的物体在 yaw=0 时
        都在 60° 视场外，所以"转头看"：底盘转 ~25°（夹紧到 ±0.45 rad，STOW 手臂不会扫到橱柜）
        让目标进画面 → 取一帧新鲜检测 → 转回 → 换算回工作位 base 系。"""
        name, score, center, size = item
        got = self._fresh_det_for(name, center, 0.12, 1.0)
        if got is not None:
            print('  视觉伺服: 当前帧已有 %s 新检测 → center [%.3f %.3f]（WM [%.3f %.3f]）' %
                  (name, got[2][0], got[2][1], center[0], center[1]))
            return (got[0], got[1], got[2], got[3])
        dx, dy = float(center[0]), float(center[1])
        if math.hypot(dx, dy) < 0.15:
            return item
        look = wrap_angle(math.atan2(dy, dx))
        look = max(-0.45, min(0.45, look))
        if abs(look) < 0.12:
            return item
        if not self.stow_arm(side):
            print('  视觉伺服: 收臂失败 → 不转底盘，沿用 WM 位置')
            return item
        p0 = self.odom_pose()
        self.rotate_base(look)
        p1 = self.odom_pose()
        off = wrap_angle(p1[2] - p0[2]) if (p0 is not None and p1 is not None) else look
        got = self._wait_fresh_det_for(name, 1.8)
        self.rotate_base(-off)
        self._yaw_off = 0.0
        self._publish_robot_pose()
        if got is None:
            print('  视觉伺服: 转头 %.0f° 也没看到 %s → 沿用 WM 位置' % (math.degrees(off), name))
            return item
        _, sc, c, sz = got
        c0, s0 = math.cos(off), math.sin(off)
        cx = c0 * c[0] - s0 * c[1]
        cy = s0 * c[0] + c0 * c[1]
        ez = expected_center_z(self.station, name)
        if ez is None:
            ez = float(c[2])
        d = math.hypot(cx - center[0], cy - center[1])
        if d > 0.15:
            print('  视觉伺服: 转头看 %s 得 [%.3f %.3f] 与 WM [%.3f %.3f] 差 %.3f m → 不采用' %
                  (name, cx, cy, center[0], center[1], d))
            return item
        print('  视觉伺服(转头 %+.0f°): %s center [%.3f %.3f] → [%.3f %.3f] (score %.2f)' %
              (math.degrees(off), name, center[0], center[1], cx, cy, sc))
        return (name, sc, np.array([cx, cy, float(ez)]), sz)

    def _finalize_target(self, tgt):
        """WM 选出的目标 → 视觉伺服修正中心 → 重新判手臂。"""
        if tgt is None:
            return None
        side, item = tgt
        place = 'basket' if self.station == 'a' else 'tray'
        ref = self.refine_target_live(side, item)
        side2 = self.pick_arm_for(ref[2], place)
        if ref is not item and side2 is None:
            print('    视觉伺服后目标超出可达范围 → 用回世界模型坐标')
            return tgt
        return (side2 or side, ref)

    def acquire_target(self):
        """LOOK 状态用：先问世界模型；没有再看一眼/扫一圈（扫视的检测同样喂给世界模型）。

        世界模型节点没起时自动退回实时检测（与旧行为一致）。
        拿到目标后先做一次"视觉伺服"（refine_target_live）再交给 pick_and_place。"""
        tgt = self.pick_from_world()
        if tgt is not None:
            print('  world_model 选目标: %s [%s] center=%s' %
                  (tgt[1][0], tgt[0], np.round(tgt[1][2], 3)))
            return self._finalize_target(tgt)
        live = self.look_around(self.look_timeout)
        self.spin_for(0.6)             # 等世界模型收完扫视最后几帧
        tgt = self.pick_from_world()
        if tgt is not None:
            print('  world_model 选目标(扫视后): %s [%s] center=%s' %
                  (tgt[1][0], tgt[0], np.round(tgt[1][2], 3)))
            return self._finalize_target(tgt)
        if live is not None:
            return live
        return None

    # ------------------------- 第 30 课：抓/放成功校验 -------------------------
    def _gz_truth(self, name):
        """读 Gazebo 真值（仿真专用）：返回 (x, y, z) 或 None。"""
        gz_name = GZ_MODEL_NAMES.get(self.station, {}).get(name)
        if gz_name is None or shutil.which('gz') is None:
            return None
        if not os.environ.get('GZ_PARTITION'):
            return None        # 没有 partition 时 gz model -p 会去连默认 partition（超时/空）
        try:
            out = subprocess.run(['gz', 'model', '-m', gz_name, '-p'],
                                 capture_output=True, text=True, timeout=5.0)
        except Exception:
            return None
        if out.returncode != 0:
            return None
        m = re.search(r'Pose \[ XYZ \(m\) \] \[ RPY \(rad\) \]:\s*'
                      r'\[\s*(-?[\d.eE+-]+)\s+(-?[\d.eE+-]+)\s+(-?[\d.eE+-]+)\s*\]',
                      out.stdout)
        if not m:
            return None
        return (float(m.group(1)), float(m.group(2)), float(m.group(3)))

    def verify_grasp(self, name, size, lift_dz):
        """① 抓取校验：抬升后用真值确认物体真的离开了台面。无真值（真机）→ 视为通过。"""
        z0 = STATION_SURFACE_Z.get(self.station, 0.0) + BASE_LINK_Z
        pose = self._gz_truth(name)
        if pose is None:
            print('  [verify] 无 Gazebo 真值 → 抓取校验跳过（视为通过）')
            return True
        z_min = z0 + size[2] / 2.0 + max(0.03, 0.5 * lift_dz)
        ok = pose[2] > z_min
        print('  [verify] grasp %s: gz z=%.3f > %.3f (台面 %.3f, lift_dz=%.2f) -> %s' %
              (name, pose[2], z_min, z0, lift_dz, 'OK' if ok else 'FAILED'))
        self._emit_event('VERIFY', 'GRASP_VERIFY', 'SUCCESS' if ok else 'FAILED',
                         {'class': name, 'z': round(pose[2], 4), 'z_min': round(z_min, 4)})
        return ok

    def verify_place(self, name, drop, rest_z, place):
        """① 放置校验：松爪后确认物体落在落点附近（水平 <=0.10 m，高度接近落稳高度）。"""
        wx, wy = base_to_world(self.pose_map, drop[0], drop[1])[:2]
        pose = self._gz_truth(name)
        if pose is None:
            print('  [verify] 无 Gazebo 真值 → 放置校验跳过（视为通过）')
            return True
        dxy = math.hypot(pose[0] - wx, pose[1] - wy)
        dz = abs(pose[2] - (rest_z + BASE_LINK_Z))
        ok = (dxy <= 0.10) and (dz <= 0.06)
        print('  [verify] place %s: gz=(%.3f, %.3f, %.3f) 目标=(%.3f, %.3f, %.3f) '
              'dxy=%.3f dz=%.3f -> %s' %
              (name, pose[0], pose[1], pose[2], wx, wy, rest_z + BASE_LINK_Z,
               dxy, dz, 'OK' if ok else 'FAILED'))
        self._emit_event('VERIFY', 'PLACE_VERIFY', 'SUCCESS' if ok else 'FAILED',
                         {'class': name, 'dxy': round(dxy, 4), 'dz': round(dz, 4)})
        return ok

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
            center = np.array([c.x, c.y, c.z])
            out.append((hyp.class_id, float(hyp.score), center, np.array([s.x, s.y, s.z])))
        return out

    def _depth_bias_fix(self, center, name):
        """YOLO-seg 的 3D 中心来自"可见掩码的表面深度"，不是物体几何中心。

        圆柱罐（can）从斜上方看，掩码落在罐子前侧竖面上 → 深度比真实中心近一个半径
        （0.033 m）。张开的手指单边余量只有 0.011 m，中心偏 0.029 m 时手指会压在罐顶
        把它顶翻（实测 can 被顶到地上，任务却报 picked at B: 1）。
        修正：对 can 沿"相机→检测点"的水平方向补回半径；方块/绿圆柱掩码主要落在顶面，
        中心本来就准，不改。"""
        if name != 'can':
            return center
        try:
            tf = self.tf_buffer.lookup_transform('base_link', 'head_camera_optical_frame',
                                                 rclpy.time.Time())
        except Exception:                                    # noqa: BLE001
            return center
        cam = np.array([tf.transform.translation.x, tf.transform.translation.y])
        d = np.array([center[0] - cam[0], center[1] - cam[1]])
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return center
        out = np.array(center, dtype=float)
        out[:2] += (NOMINAL_SIZES['can'][0] / 2.0) * d / n
        return out

    @staticmethod
    def _in_basket(center):
        """已经在收纳筐里的（之前抓进去的）不算新目标。"""
        x0, x1, y0, y1 = BASKET_ZONE
        return x0 <= center[0] <= x1 and y0 <= center[1] <= y1

    def place_reachable(self, side, place):
        """几何粗筛：这条手臂能不能把东西放到 place（真正能否放置还要 IK 校验）。"""
        if place == 'basket':
            p = np.array([0.78, 0.43, PLACE_TARGETS['basket']['drop_z']])
            return float(np.linalg.norm(p - SHOULDER[side])) <= REACH
        surface = PLACE_TARGETS['tray']['surface_z']
        drop_z = surface + TRAY_RELEASE_GAP + OBJ_BOTTOM_BELOW_TCP
        best = 1e9
        for ox, oy in TRAY_GRID:
            wx, wy = TRAY_CENTER_WORLD[0] + ox, TRAY_CENTER_WORLD[1] + oy
            lx, ly = world_to_base(self.pose_map, wx, wy)[:2]
            d = float(np.linalg.norm(np.array([lx, ly, drop_z]) - SHOULDER[side]))
            best = min(best, d)
        return best <= REACH + 0.03

    def pick_arm_for(self, center, place, outside=()):
        """任务分配：抓取可达 + 放置可达，两者都满足才把目标分给这条手臂。

        踩过的坑：之前只看"抓取距离"，绿圆柱分给了更近的右臂，但右臂根本够不到
        左侧的收纳筐（胸口到筐 1.1 m）→ above IK 失败。机械臂必须能完成
        抓 -> 搬 -> 放 整条链，它才有资格接这个目标。
        """
        for side in ('left', 'right'):
            if side in outside:
                continue
            if float(np.linalg.norm(center - SHOULDER[side])) > REACH:
                continue
            if not self.place_reachable(side, place):
                continue
            return side
        return None

    def _is_handled(self, name, center):
        """这个检测是不是已经搬走/放下的那个物体（按世界位置比，而不是按类别名一刀切）。"""
        rec = self.moved_objects[self.station].get(name)
        if rec is None:
            return False
        wx, wy = base_to_world(self.pose_map, center[0], center[1])[:2]
        return math.hypot(wx - rec[0], wy - rec[1]) < 0.12

    def wait_for_target(self, timeout, require_reach=True):
        """等一个高置信检测。require_reach=True 时还要求有手臂能完成 抓取+放置。

        0.85 是实测阈值：工位 A/B 正常视角下真实目标 0.94~0.97；目标在画面边缘/被挡时
        YOLO 会给出 0.62~0.80 的"半猜"结果（曾在工位 B 误检出一个 0.77 的假 can，
        机器人真的去抓了空气）。require_reach=False 给 look_around 扫视用：
        转过去先"看见"，再按换算回工作位后的坐标判手臂可达性。"""
        place = 'basket' if self.station == 'a' else 'tray'
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.spin_for(0.2)
            if self.detections is None or time.time() - self.detections_time > 3.0:
                continue
            candidates = []
            for item in self.detection_list():
                name, score, center, size = item
                if score < 0.85 or name not in STATION_CLASSES.get(self.station, set()):
                    continue
                if self.station == 'a' and self._in_basket(center):
                    continue
                if not (0.45 <= center[2] <= 0.70):
                    continue
                # 每个工位每类只有一个物体：一旦搬走/放下，这一类就再也不当目标。
                # （不能只看"位置变了没有"：放下后相机还能看到筐里/被手臂半挡的同色方块，
                #   掩码中心偏 0.3 m，曾被当成新目标又去抓了一次空气。）
                if name == self.holding_name or name in self.moved_objects[self.station]:
                    continue
                if any(np.hypot(center[0] - bx, center[1] - by) < 0.05
                       for bx, by in self.bad_targets):
                    continue
                if not require_reach:
                    candidates.append((float(score), None, item))
                    continue
                side = self.pick_arm_for(center, place)
                if side is None:
                    continue
                d = float(np.linalg.norm(center - SHOULDER[side]))
                candidates.append((d, side, item))
            if candidates:
                if require_reach:
                    candidates.sort(key=lambda c: c[0])
                    _, side, item = candidates[0]
                    return (side, item)
                candidates.sort(key=lambda c: -c[0])
                _, _, item = candidates[0]
                return (None, item)
        return None

    def _rotate_base_uninstrumented(self, delta_yaw, timeout=20.0):
        """原地转 delta_yaw 弧度（用 odom 的 yaw 闭环）。只用于"没看到目标时扫一眼"。

        转动过程中每 0.05 s 把当前实际偏航（pose_map.yaw + _yaw_off + 本段已转角度）
        发给世界模型，避免"转动的这 1~2 秒里检测被贴到旧朝向的 map 位置"，在实例表里
        造出假重复目标。"""
        start_odom = self.odom_pose()
        if start_odom is None:
            return False
        target_yaw = start_odom[2] + delta_yaw
        t0 = time.time()
        while time.time() - t0 < timeout:
            pose = self.odom_pose()
            if pose is None:
                break
            self._publish_robot_pose(yaw_offset=self._yaw_off + wrap_angle(pose[2] - start_odom[2]))
            err = wrap_angle(target_yaw - pose[2])
            if abs(err) < 0.02:
                break
            tw = Twist()
            tw.angular.z = max(-0.30, min(0.30, 1.5 * err))
            self.cmd_pub.publish(tw)
            self.spin_for(0.05)
        self.cmd_pub.publish(Twist())
        self.spin_for(0.4)
        end = self.odom_pose()
        if end is not None:
            self._yaw_off = wrap_angle(self._yaw_off + wrap_angle(end[2] - start_odom[2]))
        self._publish_robot_pose()
        return True

    def _micro_shift_base_uninstrumented(self, dx, speed=0.05, timeout=10.0, budget=True):
        """沿当前车头方向缓慢平移 |dx| 米（odom 闭环）。用于"够不着放置点"时把底盘挪近。

        只做纯平移、不转向；动之前必须先把手臂收好（调用方负责）。
        动完更新 pose_map 并重铺 PlanningScene（世界里的桌子/筐不动，base_link 动了，
        所以它们在 base_link 下的坐标全变了）。返回实际前进距离（米，带符号）或 None。
        """
        start = self.odom_pose()
        if start is None:
            return None
        old_map = self.pose_map
        c0, s0 = math.cos(start[2]), math.sin(start[2])
        tx = start[0] + c0 * dx
        ty = start[1] + s0 * dx
        sgn = 1.0 if dx >= 0 else -1.0
        t0 = time.time()
        while time.time() - t0 < timeout:
            pose = self.odom_pose()
            if pose is None:
                break
            rem = math.hypot(tx - pose[0], ty - pose[1])
            if rem < 0.008:
                break
            tw = Twist()
            tw.linear.x = sgn * min(speed, 0.03 + 0.8 * rem)
            self.cmd_pub.publish(tw)
            self.spin_for(0.05)
        self.cmd_pub.publish(Twist())
        self.spin_for(0.4)
        end = self.odom_pose()
        if end is None:
            return None
        moved = sgn * math.hypot(end[0] - start[0], end[1] - start[1])
        # odom 位移 -> 世界位移：odom 的 x 轴 = 出生时的车头方向（spawn yaw），
        # 不是当前车头方向！之前误用 old_map.yaw（当前朝向）转 odom 增量：
        # 在工位 A（yaw=π=spawn yaw）恰好正确，在工位 B 就会把"前进 5 cm"记成"后退 4.4 cm"
        # （pose_map.x 3.187→3.144，方向反了 → 托盘候选全被推到可达范围之外）。
        c0, s0 = math.cos(self.spawn_pose[2]), math.sin(self.spawn_pose[2])
        ddx, ddy = end[0] - start[0], end[1] - start[1]
        self.pose_map = (old_map[0] + c0 * ddx - s0 * ddy,
                         old_map[1] + s0 * ddx + c0 * ddy,
                         old_map[2])
        if budget:
            self.shift_count += 1
        print('  底盘微调: 目标 %+.3f m，实际 %+.3f m -> pose_map=(%.3f, %.3f, %.3f)' %
              (dx, moved, self.pose_map[0], self.pose_map[1], self.pose_map[2]))
        self.set_station_scene(self.station)
        return moved

    def _look_around_uninstrumented(self, timeout):
        """找目标：原地看 -> 收臂再看 -> 旋转底盘扫视（工位 A ±15°，工位 B 扫 ±15°/±30° 一整圈）。

        头部是固定相机（水平视场 60°）：工位 B 三件物体在 0.66 m 处横向铺开
        -0.45~+0.62 m（±34°~43°），原地根本看不全，必须转底盘扫。
        工位 B 车头离橱柜只有 ~0.2 m：扫大角度前先倒退 0.15 m、扫完开回工作位，
        否则 STOW 手臂（外伸 0.74 m）转 ±30° 会扫到橱柜。
        工位 B 的扫视还顺便收集 ≥2 个地标（不同视角按 odom 转角折算回工作位）→ Kabsch
        修正 pose_map（含 yaw），否则 AMCL 在工位 B 常差 0.1~0.15 m，托盘落点会压到把手。
        """
        target = self.wait_for_target(timeout)
        if target is not None:
            return target

        print('  → 原地没看到目标：先把手臂收回 STOW（别挡相机）再找')
        if not self.stow_arm():
            print('  ! 收臂失败 —— 不带着伸出的手臂转底盘扫视（跳过扫视，避免扫到橱柜）')
            return None
        target = self.wait_for_target(3.0)
        if target is not None:
            return target

        place = 'basket' if self.station == 'a' else 'tray'
        full_sweep = (self.station == 'b')

        # 扫视要不要先倒退：橱柜前沿在世界 x=3.75，STOW 手臂转 ±30° 时最前伸到
        # 车体中心前 0.48 m → pose.x <= 3.225 时原地转是安全的（最近一次到站 3.205，
        # 距柜 0.55 m，余量 7 cm）；更靠前才退 0.08 m。倒退会让物体更远、检测分更低。
        backed = 0.0
        if full_sweep and self.pose_map[0] > 3.225:
            moved = self.micro_shift_base(-0.08, budget=False)
            if moved is not None and abs(moved) > 0.01:
                backed = -moved          # moved<0，backed = 倒退的距离
            print('  扫视前倒退 %.2f m' % backed)

        offsets = (0.26, 0.52, 0.0, -0.26, -0.52, 0.0) if full_sweep else (0.26, -0.26, 0.0)
        cur = 0.0
        self._yaw_off = 0.0
        yaw_ref = None
        p0 = self.odom_pose()
        if p0 is not None:
            yaw_ref = p0[2]
        found = None
        obs = {}
        for want in offsets:
            d = want - cur
            if abs(d) > 1e-6:
                print('  → 底盘转到 %+.0f° 再看' % math.degrees(want))
                self.rotate_base(d)
            cur = want
            # 用实测 odom yaw 而不是指令累加值：rotate_base 每次有 ~0.02 rad 容差，
            # 六次累积下来能把地标坐标转偏 4~5 cm（实测过），Kabsch 的 x 会差 0.3 m。
            pn = self.odom_pose()
            cur_eff = wrap_angle(pn[2] - yaw_ref) if (pn is not None and yaw_ref is not None) else cur
            self._publish_robot_pose()   # 世界模型按实际偏航（_yaw_off，由 rotate_base 维护）变换检测
            self.detections = None           # 丢掉转动前的旧检测
            items = []
            t_end = time.time() + 2.5
            while time.time() < t_end:
                self.spin_for(0.2)
                if self.detections is not None and time.time() - self.detections_time < 0.6:
                    items = self.detection_list()
                    if items:
                        break
            if not items:
                continue
            c, s = math.cos(cur_eff), math.sin(cur_eff)
            for name, score, center, size in items:
                if (score < 0.85 or name not in STATION_CLASSES.get(self.station, set())
                        or not (0.45 <= center[2] <= 0.70)):
                    continue
                # 当前帧是"倒退后、偏转 cur_eff"的 base_link → 换算回工作位 base_link：
                # 先绕 z 转回原朝向；车倒退 backed 后物体在车体系里 x 变大 backed，
                # 所以最后要减去 backed（第一次写成了加，Kabsch 把 x 拉偏 0.29 m）。
                cw = np.array([c * center[0] - s * center[1],
                               s * center[0] + c * center[1], center[2]])
                cw = cw - np.array([backed, 0.0, 0.0])
                ez = expected_center_z(self.station, name)
                if (ez is not None and abs(center[2] - ez) <= 0.045
                        and name not in self.moved_objects[self.station]):
                    if name not in obs or score > obs[name][0]:
                        obs[name] = (score, cw)
                if found is not None:
                    continue
                if name == self.holding_name or name in self.moved_objects[self.station]:
                    continue
                side = self.pick_arm_for(center, place)   # 用当前(倒退+偏转)帧判可达
                if side is None:
                    continue
                found = (side, (name, score, cw, size))
                print('    在偏转 %+.0f° 看到 %s(%.2f) → 工作位坐标 [%.3f %.3f %.3f]' %
                      (math.degrees(cur_eff), name, score, cw[0], cw[1], cw[2]))
            if found is not None and not full_sweep:
                break
        pend = self.odom_pose()
        cur_end = wrap_angle(pend[2] - yaw_ref) if (pend is not None and yaw_ref is not None) else cur
        if abs(cur_end) > 1e-6:
            self.rotate_base(-cur_end)
        self._yaw_off = 0.0
        self._publish_robot_pose()
        if backed > 0.005:
            moved = self.micro_shift_base(backed, budget=False)
            print('  扫完开回工作位 (目标 %.2f m，实际 %+.2f)' %
                  (backed, moved if moved is not None else 0.0))
        if full_sweep and len(obs) >= 2:
            centers = {k: v[1] for k, v in obs.items()}
            new_pose = self.refine_pose_from_centers(self.station, centers, self.pose_map)
            if new_pose != self.pose_map:
                self.pose_map = new_pose
                self.set_station_scene(self.station)
        if found is None:
            print('  → 收臂 + 左右扫过都没目标：认为桌面已清空')
            return None
        side, (name, score, cw, size) = found
        side2 = self.pick_arm_for(cw, place)
        if side2 is None:
            print('    位姿修正后 %s 不满足"抓+放"可达，先放弃' % name)
            return None
        found = (side2, (name, score, cw, size))
        # 回到原朝向/工作位后，如果正视角也能看到，用正视角的新坐标（更准）
        self.detections = None
        fresh = self.wait_for_target(2.5)
        if fresh is not None:
            return fresh
        return found

    # --------------------------- PlanningScene ---------------------------
    def set_station_scene(self, station):
        """换工位/底盘微调后：删掉另一个工位的碰撞体，把本站的盒子发进 PlanningScene。

        STATION_OBJECTS 里的坐标是"假设机器人准确停在 NOMINAL_POSE"时的 base_link 值。
        用 self.pose_map（AMCL/视觉微调/微调底盘之后的位姿）折算：名义 base -> 世界 -> 当前 base。
        已经搬走或已经放进筐/托盘的物体（moved_objects[station]）不能再摆回桌面；
        当前正抓在手里的（holding_name）也不重发，否则会把 attached object 顶掉。"""
        for other, objects in STATION_OBJECTS.items():
            if other == station:
                continue
            for obj_id, _size, _center in objects:
                self.remove_world_box(obj_id)
        moved = self.moved_objects[station]
        skip = set(moved.keys())
        if self.holding_name:
            skip.add(self.holding_name)
        nominal = NOMINAL_POSE[station]
        for obj_id, size, center in STATION_OBJECTS[station]:
            if obj_id in skip:
                continue
            wx, wy, wz = base_to_world(nominal, center[0], center[1], center[2])
            local = world_to_base(self.pose_map, wx, wy, wz)
            self.add_world_box(obj_id, [float(v) for v in local], size)
        for obj_id, (wx, wy, z_base, size) in moved.items():
            local = world_to_base(self.pose_map, wx, wy, z_base)
            self.add_world_box(obj_id, [float(local[0]), float(local[1]), float(z_base)], size)
        self._publish_robot_pose()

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

    def refine_pose_from_centers(self, station, centers, prior):
        """用扫视汇集的 {地标名: base_link(工作位) 坐标} 做 2D 刚体位姿修正（含 yaw）。

        与 refine_pose（到站瞬间单视角最多 1~2 个地标）不同：这里的地标来自 ±15°/±30°
        多个视角，按 odom 转角换算回工作位后拼在一起 —— 工位 B 在正视角下三件物体全在
        60° 视场外（0.66 m 处横向铺开 -0.45~+0.62 m），所以必须扫一圈才能凑齐 ≥2 个地标。
        """
        pairs = []
        for lname, wx, wy in STATION_LANDMARKS.get(station, []):
            if lname in centers:
                pairs.append((np.asarray(centers[lname][:2], dtype=float),
                              np.array([wx, wy], dtype=float), lname))
        if len(pairs) < 2:
            print('  视觉位姿：只看到 %d 个地标，不足以修 yaw，沿用先验' % len(pairs))
            return prior
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                dd = abs(float(np.linalg.norm(pairs[i][0] - pairs[j][0])) -
                         float(np.linalg.norm(pairs[i][1] - pairs[j][1])))
                print('  视觉位姿：地标 %s-%s 间距误差 %.3f m（<=0.05 才可信）' %
                      (pairs[i][2], pairs[j][2], dd))
                if dd > 0.05:
                    return prior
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
        resid = max(np.linalg.norm(world_to_base(pose, p[1][0], p[1][1])[:2] - p[0]) for p in pairs)
        shift = math.hypot(pose[0] - prior[0], pose[1] - prior[1])
        dyaw = abs(wrap_angle(pose[2] - prior[2]))
        print('  视觉位姿(%d 地标): 残差 %.3f m，相对先验平移 %.3f m / yaw %.3f rad' %
              (len(pairs), resid, shift, dyaw))
        if resid <= 0.04 and shift <= 0.40 and dyaw <= 0.25:
            print('  先验 = (%.3f, %.3f, %.3f rad) → 修正 = (%.3f, %.3f, %.3f rad)' %
                  (prior[0], prior[1], prior[2], pose[0], pose[1], pose[2]))
            return pose
        print('  ! 视觉位姿不可信，沿用先验')
        return prior

    def refine_pose(self, station, prior):
        """到站后用 YOLO 检测做视觉微调。

        只用高置信（>=0.85）地标；>=2 个时先检查"检测到的两两间距"和真值是否一致，
        Kabsch 出来的残差/修正量过大就退回单地标只修平移（yaw 保持 AMCL）。
        踩过的坑：2 个地标里有一个分数 0.8、中心偏了 10+ cm，Kabsch 把位姿带偏 0.37 m，
        结果托盘落点 IK 全失败。"""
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
        for lname, wx, wy in STATION_LANDMARKS.get(station, []):
            pred = world_to_base(prior, wx, wy)[:2]
            best = None
            for name, score, center, size in got:
                if name != lname or score < 0.85:
                    continue
                d = float(np.linalg.norm(pred - center[:2]))
                if d < 0.45 and (best is None or d < best[0]):
                    best = (d, float(score), np.array(center[:2], dtype=float))
            if best is not None:
                pairs.append((best[2], np.array([wx, wy], dtype=float), best[1], lname))
        if not pairs:
            print("  ! 视觉微调：没有高置信地标（或与先验差太远），沿用先验位姿")
            return prior

        use_two = False
        if len(pairs) >= 2:
            dd = abs(float(np.linalg.norm(pairs[0][0] - pairs[1][0])) -
                     float(np.linalg.norm(pairs[0][1] - pairs[1][1])))
            print("  视觉微调：2 地标间距误差 %.3f m（<=0.05 才用来定 yaw）" % dd)
            use_two = dd <= 0.05

        if use_two:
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
            resid = max(np.linalg.norm(world_to_base(pose, b[0], b[1])[:2] - a) for a, b in pairs)
            shift = math.hypot(pose[0] - prior[0], pose[1] - prior[1])
            dyaw = abs(wrap_angle(pose[2] - prior[2]))
            print("    2 地标 Kabsch: 残差 %.3f m，相对先验平移 %.3f m / yaw %.3f rad" %
                  (resid, shift, dyaw))
            if resid <= 0.04 and shift <= 0.35 and dyaw <= 0.20:
                print("  视觉微调: %d 个地标" % len(pairs))
                print("    先验(AMCL)  = (%.3f, %.3f, %.3f rad)" % prior)
                print("    视觉修正后  = (%.3f, %.3f, %.3f rad)" % pose)
                return pose
            print("  ! 2 地标结果不可信（残差/修正量过大）→ 退回单地标只修平移")

        best = max(pairs, key=lambda p: p[2])
        a, b, _score, lname = best
        x, y, yaw = prior
        cc, ss = math.cos(yaw), math.sin(yaw)
        px = x + cc * a[0] - ss * a[1]
        py = y + ss * a[0] + cc * a[1]
        dx_fix, dy_fix = b[0] - px, b[1] - py
        shift = math.hypot(dx_fix, dy_fix)
        if shift > 0.60:
            print("  ! 单地标修正量 %.3f m 太大，沿用先验位姿" % shift)
            return prior
        if shift > 0.10:
            # 单地标只能修平移，检测中心本身有几个 cm 的偏差；修正量太大时只走一部分，
            # 避免把一个可信的 AMCL 位姿反而拉偏（h_run: 一步修 0.22 m 把托盘拉出右臂可达范围）
            k = 0.10 / shift
            dx_fix, dy_fix = dx_fix * k, dy_fix * k
            shift = 0.10
        pose = (x + dx_fix, y + dy_fix, yaw)
        print("  视觉微调: 1 个地标（%s，只修平移，修正 %.3f m）" % (lname, shift))
        print("    先验(AMCL)  = (%.3f, %.3f, %.3f rad)" % prior)
        print("    视觉修正后  = (%.3f, %.3f, %.3f rad)" % pose)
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

    def _navigate_once(self, x, y, yaw, timeout):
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

    def navigate_to_map(self, x, y, yaw, timeout=240.0, retries=1, retry_backup=0.0):
        """调 Nav2 的 /navigate_to_pose（map 系）。失败自动重规划：可选先倒退 retry_backup 再重发目标。

        Nav2 自己的行为树里已有 clear costmap / spin / backup / replan；这里再加一层
        任务级重试（重新发同一个目标），把偶发的失败兜住。"""
        if not self.nav_client.wait_for_server(timeout_sec=60.0):
            print('  ! navigate_to_pose 服务端不在（Nav2 起了吗？）')
            return False
        attempts = 1 + max(0, int(retries))
        for attempt in range(attempts):
            if attempt > 0:
                print('  ! 导航失败 → 第 %d/%d 次重试（%s）' %
                      (attempt, attempts - 1,
                       '先倒退 %.2f m 再重发目标' % retry_backup if retry_backup > 0 else '重新发目标'))
                self._emit_event('NAV', 'NAV_RETRY', 'FAILED',
                                 {'x': float(x), 'y': float(y), 'attempt': attempt})
                if retry_backup > 0:
                    self.back_up(retry_backup)
                self.spin_for(1.0)
            if self._navigate_once(x, y, yaw, timeout):
                return True
        return False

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
    def _solve_place_pair(self, side, above, drop, quat, seed_above=None):
        """IK + 状态有效性校验一个 (above, drop) 垂直对。

        返回 ((q_above, q_drop), '') 或 (None, 失败原因)。
        只过 IK 不够：托盘正前方 x≈0.67 的落点，upper_arm 会贴到 torso（state_valid 报
        ('left_upper_arm_link','torso_link')），IK 有解但放不下去（Cartesian 只走 58%）。"""
        base_seed = np.array(SEED[side])
        seeds = ([np.asarray(seed_above, dtype=float)] if seed_above is not None else []) + [base_seed]
        qa = None
        for sd in seeds:
            qa = self.ik_tcp(side, above, quat, seed=sd, fingers=GRIP_OPEN)
            if qa is not None:
                break
        if qa is None:
            return None, 'above IK'
        qd = self.ik_tcp(side, drop, quat, seed=qa, fingers=GRIP_OPEN)
        if qd is None:
            qd = self.ik_tcp(side, drop, quat, seed=base_seed, fingers=GRIP_OPEN)
        if qd is None:
            return None, 'drop IK'
        va, ca = self.state_valid(side, qa, fingers=GRIP_OPEN)
        if not va:
            return None, 'above 碰撞 %s' % [c[1] for c in ca[:2]]
        vd, cd = self.state_valid(side, qd, fingers=GRIP_OPEN)
        if not vd:
            return None, 'drop 碰撞 %s' % [c[1] for c in cd[:2]]
        return (qa, qd), ''

    def place_candidates(self, side, place, quat):
        """生成"垂直放下"的放置候选：above 与 drop 同一 xy、高 PLACE_ABOVE_DZ。

        每个候选先过 IK + state_valid（above / drop 都要无碰撞），再按离该肩距离排序。
        关键教训：
          * 以前 above 写死 (dx-0.03, dy-0.08)：第 3 个落点斜线下降卡在 57%（关节限位）；
          * 托盘落点 x≈0.67 处 IK 有解，但 upper_arm 贴着 torso（碰撞）→ 必须 state_valid。"""
        out = []
        why = []
        if place == 'basket':
            drop_z = PLACE_TARGETS['basket']['drop_z']
            for nx, ny in BASKET_SLOTS:
                if any(math.hypot(nx - ux, ny - uy) < BASKET_SLOT_MIN_SEP
                       for ux, uy in self.basket_used):
                    continue
                wx, wy = base_to_world(NOMINAL_POSE['a'], nx, ny)[:2]
                lx, ly = world_to_base(self.pose_map, wx, wy)[:2]
                drop = np.array([lx, ly, drop_z])
                if float(np.linalg.norm(drop - SHOULDER[side])) > REACH + 0.02:
                    why.append('(%s) 超出可达' % ((nx, ny),)); continue
                above = np.array([lx, ly, drop_z + PLACE_ABOVE_DZ])
                res, msg = self._solve_place_pair(side, above, drop, quat)
                if res is None:
                    why.append('(%s) %s' % ((nx, ny), msg)); continue
                out.append(dict(above=above, drop=drop, q_above=res[0], q_drop=res[1],
                                slot=(nx, ny), world_xy=(wx, wy)))
            if not out and why:
                print('  [basket] 无可存放点: ' + '; '.join(why))
            return out

        surface = PLACE_TARGETS['tray']['surface_z']
        drop_z = surface + TRAY_RELEASE_GAP + OBJ_BOTTOM_BELOW_TCP
        cand = []
        for ox, oy in TRAY_GRID:
            wx, wy = TRAY_CENTER_WORLD[0] + ox, TRAY_CENTER_WORLD[1] + oy
            if any(math.hypot(wx - ux, wy - uy) < TRAY_SLOT_MIN_SEP
                   for ux, uy in self.tray_used):
                continue
            lx, ly = world_to_base(self.pose_map, wx, wy)[:2]
            drop = np.array([lx, ly, drop_z])
            d = float(np.linalg.norm(drop - SHOULDER[side]))
            if d > REACH + 0.03:
                continue
            cand.append((d, lx, ly, wx, wy))
        cand.sort(key=lambda c: c[0])
        for d, lx, ly, wx, wy in cand[:12]:
            drop = np.array([lx, ly, drop_z])
            above = np.array([lx, ly, drop_z + PLACE_ABOVE_DZ])
            res, msg = self._solve_place_pair(side, above, drop, quat)
            if res is None:
                why.append('(%.2f,%.2f) %s' % (lx, ly, msg)); continue
            out.append(dict(above=above, drop=drop, q_above=res[0], q_drop=res[1],
                            slot=None, world_xy=(wx, wy)))
            if len(out) >= 6:
                break
        if not out:
            print('  [tray] 无可存放点: ' + '; '.join(why[:4]))
        return out

    def pick_and_place(self, target, place):
        """抓一个目标 -> 放到 place（'basket' | 'tray'）。返回 True/False。"""
        side, item = target
        name, score, center, size = item
        self.last_side = side
        quat = top_down_quat(0.0)
        print('  target %s [%s] score=%.2f center=[%.3f %.3f %.3f]' %
              (name, side, score, center[0], center[1], center[2]))

        # ---- 0) 先确认"放到 place"有解（垂直 above/drop 成对 + IK），再决定抓不抓 ----
        cands = self.place_candidates(side, place, quat)
        if not cands and self.shift_count < 2:
            print('  ! [%s] 臂当前站位没有可行的放置解 → 收臂、底盘向桌面挪近 6 cm 再算' % side)
            self.stow_arm(side)
            moved = self.micro_shift_base(0.06)
            if moved is not None and abs(moved) > 0.01:
                center = center - np.array([moved, 0.0, 0.0])
                cands = self.place_candidates(side, place, quat)
        if not cands:
            self.bad_targets.append((float(center[0]), float(center[1])))
            print('  ! 当前站位找不到可放置的落点 → 先拉黑这个目标')
            return False

        # ---- 1) 抓取链 IK + 对中搜索 ----
        # 检测中心的 z 有几 mm 噪声（曾经 0.628 vs 桌面理论 0.633 → 抓取后附着盒子的底面
        # 比桌面还低 5 mm → 状态一 attach 就"碰撞"，LIFT 笛卡尔 fraction=0，手臂卡在桌上）。
        # 物体立在台面上，中心高度 = 台面 + 半高 是已知的，直接用它。
        ez = expected_center_z(self.station, name)
        if ez is not None:
            center = np.array([center[0], center[1], ez])

        def ik_chain(cx, cy):
            """对给定 xy 解 pregrasp/grasp/lift 的 IK。返回 dict 或 None。"""
            gz = (center[2] - size[2] / 2.0) + OBJ_BOTTOM_BELOW_TCP
            p_pre = np.array([cx, cy, gz + 0.12])
            p_grasp = np.array([cx, cy, gz])
            sd0 = np.array(SEED[side])
            q1 = self.ik_tcp(side, p_pre, quat, seed=sd0, fingers=GRIP_OPEN)
            if q1 is None:
                return None
            q2 = self.ik_tcp(side, p_grasp, quat, seed=q1, fingers=GRIP_OPEN)
            if q2 is None:
                return None
            q3 = None
            p_lift = None
            dz_used = None
            for dz in (0.15, 0.10, 0.08, 0.06):
                lt = np.array([cx, cy, gz + dz])
                q = self.ik_tcp(side, lt, quat, seed=q2, fingers=GRIP_OPEN)
                if q is None:
                    q = self.ik_tcp(side, lt, quat, seed=sd0, fingers=GRIP_OPEN)
                if q is not None:
                    q3, p_lift, dz_used = q, lt, dz
                    break
            if q3 is None:
                return None
            return dict(pre=p_pre, grasp=p_grasp, lift=p_lift, q_pre=q1, q_grasp=q2,
                        q_lift=q3, lift_dz=dz_used, cxy=(cx, cy))

        # 对中搜索：手指张开 ±5.4 cm，对中偏 >1.6 cm 时下降会擦到物体 → 把物体碰倒/碰走
        # （B 站实测：WM 位置偏 2.7 cm，关碰撞硬降把罐子碰下台面）。
        # 判据：张开手指的 grasp 位姿 state_valid（含 PlanningScene 里的物体盒）——偏了手指
        # 就会和物体盒相交；偏了就在 ±1.5/±2.5 cm 里找个能"无碰撞抓住"的偏移。
        offsets = [(0.0, 0.0), (0.015, 0.0), (-0.015, 0.0), (0.0, 0.015), (0.0, -0.015),
                   (0.025, 0.0), (-0.025, 0.0), (0.0, 0.025), (0.0, -0.025)]
        geo = None
        for k, (ox, oy) in enumerate(offsets):
            cand = ik_chain(center[0] + ox, center[1] + oy)
            if cand is None:
                if k == 0:
                    print('  ! IK failed: pregrasp/grasp/lift')
                continue
            ok_valid, contacts = self.state_valid(side, cand['q_grasp'], fingers=GRIP_OPEN)
            if ok_valid:
                geo = cand
                if k > 0:
                    print('  GRASP 对中: 原估计偏了 → 偏移 (%+.3f, %+.3f) m 后无碰撞（contacts=%s）' %
                          (ox, oy, contacts[:1]))
                break
            if k == 0:
                print('  GRASP 对中: 原估计 state_valid=False %s → 试 ±1.5/±2.5 cm' % (contacts[:1],))
        if geo is None:
            geo = ik_chain(center[0], center[1])
            if geo is not None:
                print('  GRASP 对中: 没有完全无碰撞的偏移 → 沿用原估计点（下降再允许关碰撞）')
        if geo is None:
            self.bad_targets.append((float(center[0]), float(center[1])))
            print('  → 这个目标先拉黑，下一轮 LOOK 跳过它')
            return False
        center = np.array([geo['cxy'][0], geo['cxy'][1], center[2]])
        pre, grasp, lift = geo['pre'], geo['grasp'], geo['lift']
        q_pre, q_grasp, q_lift = geo['q_pre'], geo['q_grasp'], geo['q_lift']
        lift_dz = float(geo['lift_dz'])
        print('  lift 高度: +%.2f m' % lift_dz)

        # ---- 2) 抓 ----
        print('  STEP OPEN')
        self.grip(side, GRIP_OPEN, 1.0)

        print('  STEP PREGRASP (OMPL)')
        traj = self.plan_joint_goal(side, q_pre)
        if traj is None or not self.exec_arm(side, traj):
            return False

        print('  STEP GRASP (Cartesian)')
        traj, frac, _code = self.plan_cartesian(side, [(grasp, quat)], max_step=0.01)
        if frac < 0.99:
            print('    fraction=%.2f -> 关掉碰撞检查重试' % frac)
            traj, frac, _code = self.plan_cartesian(side, [(grasp, quat)], max_step=0.01,
                                                    avoid_collisions=False)
        print('    fraction=%.2f' % frac)
        if frac < 0.99 or not self.exec_arm(side, traj):
            return False

        print('  STEP CLOSE')
        # 闭合目标按物体宽度选：手指内侧面间隙 = 2*(0.014 + q)（q 为 finger joint 值）。
        # GRIP_CLOSE=0.007 → 间隙 4.2 cm：夹 5 cm 方块刚好（单边压 0.4 cm）；
        # 夹直径 6.6 cm 的罐子就单边压进 1.2 cm —— DART 会把穿透当大接触力，罐子被"弹飞"
        # （实测 gz 位置从 (3.90,-1.80) 飞到 (3.46,-2.95) / 掉到地上）。罐子用 q=0.017（间隙 6.2 cm，轻夹）。
        q_close = 0.017 if name == 'can' else GRIP_CLOSE
        self.grip(side, q_close, 1.5)

        print('  STEP ATTACH')
        self.attach_box(side, name, center, NOMINAL_SIZES.get(name, tuple(size)))
        self.holding = True
        self.holding_name = name

        print('  STEP LIFT (Cartesian)')
        traj, frac, _code = self.plan_cartesian(side, [(lift, quat)], max_step=0.01)
        print('    fraction=%.2f' % frac)
        if frac < 0.99:
            print('    → Cartesian 抬升失败，改 OMPL 到抬升位')
            traj = self.plan_joint_goal(side, q_lift)
        if traj is None or not self.exec_arm(side, traj):
            print('  ! LIFT 失败（仍抓着物体）')
            return False

        # ---- 2.5) 抓取校验（第 30 课）：抬升后确认物体真的被夹起来了 ----
        if not self.verify_grasp(name, size, lift_dz):
            print('  ! 抓取校验失败：物体没被夹起来 → 张爪、解除附着、回 READY，记 pick_failed')
            self.grip(side, GRIP_OPEN, 1.0)
            self.detach_object(side, name)
            self.holding = False
            self.holding_name = None
            self.add_world_box(name, [float(center[0]), float(center[1]), float(center[2])],
                               NOMINAL_SIZES.get(name, tuple(size)))
            self.publish_wm_event('pick_failed', **{'class': name, 'station': self.station})
            traj = self.plan_joint_goal(side, np.array(SEED[side]))
            if traj is not None:
                self.exec_arm(side, traj)
            self.bad_targets.append((float(center[0]), float(center[1])))
            return False
        self.publish_wm_event('picked', **{'class': name, 'station': self.station})

        # ---- 3) 搬 + 放：依次尝试候选落点（OMPL 到 above + 直线下降到 drop）----
        placed = False
        chosen = None
        for idx, cand in enumerate(cands):
            # 带着物体再查一次：此时 PlanningScene 里有 AttachedCollisionObject（真实尺寸），
            # 手指也是闭合的 —— 这是最准确的"能不能放"校验。
            va, ca = self.state_valid(side, cand['q_above'], fingers=GRIP_CLOSE)
            vd, cd = self.state_valid(side, cand['q_drop'], fingers=GRIP_CLOSE)
            if not (va and vd):
                print('  CARRY #%d 状态校验不过（above=%s drop=%s）→ 跳过' %
                      (idx, ca[:1], cd[:1]))
                continue
            print('  STEP CARRY (OMPL) → above #%d [%.3f %.3f %.3f]' %
                  (idx, cand['above'][0], cand['above'][1], cand['above'][2]))
            traj = self.plan_joint_goal(side, cand['q_above'])
            if traj is None or not self.exec_arm(side, traj):
                continue
            print('  STEP PLACE (Cartesian) → drop [%.3f %.3f %.3f]' %
                  (cand['drop'][0], cand['drop'][1], cand['drop'][2]))
            traj, frac, _code = self.plan_cartesian(side, [(cand['drop'], quat)], max_step=0.01)
            print('    fraction=%.2f' % frac)
            if frac >= 0.99 and self.exec_arm(side, traj):
                chosen = cand
                placed = True
                break
            print('    → 直线下降失败，改 OMPL 直接到同一个落点位（关节空间绕开限位）')
            traj = self.plan_joint_goal(side, cand['q_drop'])
            if traj is not None and self.exec_arm(side, traj):
                chosen = cand
                placed = True
                break

        if not placed and self.shift_count < 2:
            print('  ! 候选落点都失败（仍抓着物体）→ 尝试抱着物体把底盘再挪近 5 cm')
            moved = self.micro_shift_base(0.05)
            if moved is not None and abs(moved) > 0.01:
                for cand in self.place_candidates(side, place, quat)[:4]:
                    va, _ca = self.state_valid(side, cand['q_above'], fingers=GRIP_CLOSE)
                    vd, _cd = self.state_valid(side, cand['q_drop'], fingers=GRIP_CLOSE)
                    if not (va and vd):
                        continue
                    traj = self.plan_joint_goal(side, cand['q_above'])
                    if traj is None or not self.exec_arm(side, traj):
                        continue
                    traj, frac, _code = self.plan_cartesian(side, [(cand['drop'], quat)], max_step=0.01)
                    print('    (微调后) fraction=%.2f' % frac)
                    if frac >= 0.99 and self.exec_arm(side, traj):
                        chosen = cand
                        placed = True
                        break
                    traj = self.plan_joint_goal(side, cand['q_drop'])
                    if traj is not None and self.exec_arm(side, traj):
                        chosen = cand
                        placed = True
                        break
        if not placed:
            print('  ! 放置彻底失败（仍抓着物体，交给 ABORT 收尾）')
            return False

        print('  STEP OPEN (drop)')
        self.grip(side, GRIP_OPEN, 1.0)

        print('  STEP DETACH')
        self.detach_object(side, name)
        obj_size = NOMINAL_SIZES.get(name, tuple(size))
        drop = chosen['drop']
        # 放到场景里的盒子按"落稳之后"的高度算（松爪时物体还悬空 2~4 cm，落下去后中心更低）。
        # 之前用松爪瞬间的高度，can 的盒子顶面 (0.68) 比 retreat 后手指底面 (0.67) 还高
        # 1 cm → 再规划 STOW 时 CheckStartStateCollision 报
        # 'contact: can - right_gripper_left_finger_link'，右臂收不回来。
        if place == 'basket':
            rest_z = BASKET_FLOOR_Z + obj_size[2] / 2.0
        else:
            rest_z = PLACE_TARGETS['tray']['surface_z'] + obj_size[2] / 2.0
        wx, wy = base_to_world(self.pose_map, drop[0], drop[1])[:2]
        self.moved_objects[self.station][name] = (float(wx), float(wy),
                                                  float(rest_z), obj_size)
        self.add_world_box(name, [float(drop[0]), float(drop[1]), float(rest_z)], obj_size)
        self.holding = False
        self.holding_name = None
        self.spin_for(0.5)             # 等物体落稳（松爪时还悬空 2~4 cm）
        place_ok = self.verify_place(name, drop, rest_z, place)
        if place_ok:
            self.publish_wm_event('placed', **{'class': name, 'station': self.station,
                                               'container': place,
                                               'x': float(wx), 'y': float(wy),
                                               'z': float(rest_z + BASE_LINK_Z)})
            if place == 'basket':
                self.basket_used.append(tuple(chosen['slot']))
                self.place_count += 1
            else:
                self.tray_used.append(tuple(chosen['world_xy']))
                self.tray_count += 1
        else:
            print('  ! 放置校验失败（物体没落到落点）→ 世界模型记为 lost，不计入落点')
            self.publish_wm_event('place_failed', **{'class': name, 'station': self.station})

        print('  STEP RETREAT (Cartesian up)')
        traj, frac, _code = self.plan_cartesian(side, [(chosen['above'], quat)], max_step=0.01)
        if frac >= 0.99:
            self.exec_arm(side, traj)
        else:
            traj = self.plan_joint_goal(side, chosen['q_above'])
            if traj is not None:
                self.exec_arm(side, traj)

        if not place_ok:
            return False
        # 抓完一个**不回家**：停在筐/托盘上方待命，A_LOOK 接着看下一个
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
        """ABORT 收场：张爪 + 解除附着 + OMPL 回 STOW。"""
        print('  cleanup: open gripper + stow (OMPL)')
        self.grip(self.last_side, GRIP_OPEN, 1.0)
        if self.holding and self.holding_name:
            self.detach_object(self.last_side, self.holding_name)
            self.holding = False
            self.holding_name = None
        self.stow_arm()

    # ------------------------------ 主循环 ------------------------------
    def run(self):
        machine = TaskStateMachine(max_retries=2)
        self._attempt_count = 0
        self._retry_count = 0
        self._emit_event('EPISODE', 'EPISODE_STARTED', 'STARTED', {
            'task_ref': 'station_a_pick_one_into_basket@v1',
            'candidate_id': self.experiment_candidate_id,
            'initial_pose_world': [float(v) for v in self.spawn_pose],
            'station': self.station,
            'stop_after_a': bool(self.stop_after_a),
        })
        original_advance = machine.advance

        def _advance(outcome, detail=''):
            before = machine.state
            nxt = original_advance(outcome, detail)
            if outcome == 'retry':
                self._retry_count += 1
                status = 'TIMEOUT' if 'target' in str(detail).lower() else 'FAILED'
                self._emit_event('RETRY', 'RETRY_SCHEDULED', status, {
                    'state': before.value, 'next_state': nxt.value,
                    'retry_count': int(self._retry_count), 'detail': str(detail),
                })
            return nxt

        machine.advance = _advance
        current_target = None
        previous_state = None
        start_wall = time.time()
        start_sim_ns = int(self.get_clock().now().nanoseconds)
        while rclpy.ok() and not machine.is_finished():
            state = machine.state
            if state in (State.A_PICK, State.B_PICK):
                self._attempt_count += 1
            self._emit_event('EPISODE', 'STATE_ENTERED', 'INFO', {
                'state': state.value,
                'previous_state': previous_state.value if previous_state is not None else None,
                'attempt_count': int(self._attempt_count),
            })
            previous_state = state
            print('STATE %s' % state.value, flush=True)

            if state == State.IDLE:
                self.wait_ready(timeout=90.0)
                self.set_station_scene('a')
                self.publish_wm_event('station', station='a')
                machine.advance('ok')

            elif state == State.A_LOOK:
                current_target = self.acquire_target()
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
                # 先倒车 0.35 m 再交给 Nav2：车头离餐桌只有 0.57~0.63 m，而 STOW 后
                # 手臂外伸半径 ~0.74 m；Nav2 起步会原地转向，不倒退就会让手臂扫到桌面
                # 把车卡住、轮子空转、odom 飘走（本次实测：odom 飘 7 m，车还在工位 A）。
                # 同时这 0.35 m 也抵消了抓第 3 个物体前做过的底盘微调。
                self.back_up(0.35)
                bx, by, byaw = self.station_b
                # 工位 B 分两段开：先在离橱柜 ~0.95 m 的预停靠点把朝向摆正（yaw=0），
                # 再直线前进 0.45 m 到位。之前直接给终点，RPP 沿斜线以 -0.5 rad 航向冲到
                # 柜前再原地摆正——1.48 m 宽的手臂在柜前扫到橱柜（柜前只有 0.2 m），
                # 把车顶歪打滑，Nav2 还报成功（真值 yaw -0.59 rad、位置偏 0.2 m，AMCL 也飘）。
                sx, sy, syaw = bx - 0.45, by, byaw
                print('  预停靠点 (%.2f, %.2f, yaw %.2f) → 再直线靠到 (%.2f, %.2f)' %
                      (sx, sy, syaw, bx, by))
                ok = self.navigate_to_map(sx, sy, syaw, retries=1, retry_backup=0.20)
                if ok:
                    ok = self.navigate_to_map(bx, by, byaw, retries=1)
                if ok:
                    self.station = 'b'
                    self.shift_count = 0
                    amcl = self.map_pose() or NOMINAL_POSE['b']
                    print('  到站 AMCL 位姿 = (%.3f, %.3f, %.3f rad)' % amcl)
                    self.pose_map = self.refine_pose('b', amcl)
                    self.set_station_scene('b')
                    # 到达后清掉世界模型里工位 B 的旧实例（导航途中远距离的检测位置不可靠），
                    # 让接下来的扫视从干净的初始状态重新建 B 的实例表
                    self.publish_wm_event('reset_station', station='b')
                    self.publish_wm_event('station', station='b')
                machine.advance('ok' if ok else 'fail', 'navigate')

            elif state == State.B_LOOK:
                current_target = self.acquire_target()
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

        self._emit_event('EPISODE', 'STATE_ENTERED', 'INFO', {
            'state': machine.state.value,
            'terminal': True,
            'program_completed': bool(machine.state != State.ABORT),
            'attempt_count': int(self._attempt_count),
            'retry_count': int(self._retry_count),
            'duration_wall_s': round(time.time() - start_wall, 3),
            'duration_sim_s': round((int(self.get_clock().now().nanoseconds) - start_sim_ns) / 1e9, 3),
        })
        print('state history:')
        for item in machine.history:
            print('   ', item)

def main():
    rclpy.init()
    node = TaskManager()
    try:
        node.run()
    finally:
        if getattr(node, 'event_sink', None) is not None:
            node.event_sink.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()