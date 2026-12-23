#!/usr/bin/env python3
"""语义世界模型（bimanual_world_model）：map 系物体实例表（v1）。

数据流::

    /detections (vision_msgs/Detection3DArray, frame=base_link)
      + 机器人位姿（/world_model/robot_pose 优先；没有就 TF map->base_footprint）
      -> base_link -> map 变换 -> 同类最近邻关联（match_dist） / 新建实例
      -> 多次观测做 EMA 平滑（ema_alpha），命中 confirm_hits 次后 from tentative -> on_surface

任务层通过 /world_model/events（std_msgs/String, JSON）回报状态变化::

    {"type": "picked",      "class": "red_cube", "station": "a"}
    {"type": "placed",      "class": "red_cube", "station": "a", "container": "basket", "x": .., "y": .., "z": ..}
    {"type": "pick_failed", "class": "can",      "station": "b"}
    {"type": "place_failed","class": "can",      "station": "b"}
    {"type": "reset_station", "station": "b"}
    {"type": "reset"}

物体状态::

    tentative -> on_surface -> in_gripper -> in_basket / on_tray
                             in_gripper -> (pick_failed) on_surface
                             in_gripper -> (place_failed) lost

发布 /world_model/objects（std_msgs/String JSON, transient_local, 2 Hz 定时 + 事件即发）::

    {"stamp": 1797..., "robot_pose": [x, y, yaw], "objects": [
        {"id": "obj_01", "class": "red_cube", "station": "a", "state": "on_surface",
         "x": -2.93, "y": 1.00, "z": 0.617, "size": [..], "score": 0.94, "hits": 12, "last_seen": ...}, ...]}
"""
import json
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3DArray

STATION_SPLIT_X = 0.0        # 世界 x<0 = 工位 A（餐桌），x>0 = 工位 B（厨房）
HANDLED_STATES = ('in_gripper', 'in_basket', 'on_tray', 'lost')

# 场景语义先验（来自 home_scene.sdf / scene_objects）：每个工位有哪些类别、立在台面上时中心多高。
# 用途：① 过滤"这个工位不该出现的类别"（A 站曾把筐里方块误检成 can 0.87~0.90 进表）；
#      ② 用中心高度 z 做离群过滤（B 站 ±30° 视角曾把蓝方块误检成 green_cylinder z=0.45）。
DEFAULT_STATION_CLASSES = {
    'a': ['red_cube', 'blue_cube', 'green_cylinder'],
    'b': ['can', 'green_cylinder', 'blue_cube'],
}
DEFAULT_EXPECTED_Z = {
    'a': {'red_cube': 0.623, 'blue_cube': 0.623, 'green_cylinder': 0.633},
    'b': {'can': 0.580, 'green_cylinder': 0.555, 'blue_cube': 0.545},
}


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class WorldModel(Node):
    def __init__(self):
        super().__init__('world_model')
        self.declare_parameter('min_score', 0.80)
        self.declare_parameter('match_dist', 0.10)
        self.declare_parameter('confirm_hits', 2)
        self.declare_parameter('ema_alpha', 0.35)
        self.declare_parameter('publish_period', 0.5)
        self.declare_parameter('station_split_x', STATION_SPLIT_X)
        self.declare_parameter('station_classes', json.dumps(DEFAULT_STATION_CLASSES))
        self.declare_parameter('expected_z', json.dumps(DEFAULT_EXPECTED_Z))
        self.declare_parameter('z_tol', 0.05)
        self.declare_parameter('track_gate', 0.35)

        self.min_score = float(self.get_parameter('min_score').value)
        self.match_dist = float(self.get_parameter('match_dist').value)
        self.confirm_hits = int(self.get_parameter('confirm_hits').value)
        self.ema_alpha = float(self.get_parameter('ema_alpha').value)
        self.publish_period = float(self.get_parameter('publish_period').value)
        self.split_x = float(self.get_parameter('station_split_x').value)
        try:
            self.station_classes = json.loads(str(self.get_parameter('station_classes').value))
        except Exception:
            self.station_classes = dict(DEFAULT_STATION_CLASSES)
        try:
            self.expected_z = json.loads(str(self.get_parameter('expected_z').value))
        except Exception:
            self.expected_z = dict(DEFAULT_EXPECTED_Z)
        self.z_tol = float(self.get_parameter('z_tol').value)
        self.track_gate = float(self.get_parameter('track_gate').value)

        self.objects = []          # list[dict]
        self._next_id = 0
        self.robot_pose = None     # (x, y, yaw, stamp_s) —— 任务层的 pose_map
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(Detection3DArray, '/detections', self.on_detections, 10)
        self.create_subscription(PoseStamped, '/world_model/robot_pose', self.on_robot_pose, 10)
        self.create_subscription(String, '/world_model/events', self.on_event, 10)

        latched = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(String, '/world_model/objects', latched)
        self.create_timer(max(0.1, self.publish_period), self.publish_snapshot)
        self.get_logger().info(
            'world_model started: min_score=%.2f match_dist=%.2f confirm_hits=%d' %
            (self.min_score, self.match_dist, self.confirm_hits))

    # ------------------------------------------------------------------ 位姿
    def on_robot_pose(self, msg):
        p = msg.pose.position
        self.robot_pose = (float(p.x), float(p.y), yaw_from_quat(msg.pose.orientation), time.time())

    def _current_pose(self):
        """优先用任务层发的 /world_model/robot_pose（它含 Kabsch/微调后的位姿），
        10 s 内没更新就退回 TF（AMCL 的 map->base_footprint）。"""
        # 一旦任务层发过 pose_map（含视觉微调），就一直用它 —— 不要过期退回 TF/AMCL：
        # AMCL 在工位 B 常偏 0.1 m，退回 TF 会让之后所有检测的 map 坐标整体偏 0.1 m，
        # 实例表的 EMA 位置会被拉偏（实测 obj_12 从 (3.90,-1.75) 漂到 (3.90,-1.65)）。
        if self.robot_pose is not None:
            return self.robot_pose[:3]
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
        except Exception:
            return None
        t = tf.transform.translation
        return (float(t.x), float(t.y), yaw_from_quat(tf.transform.rotation))

    # ------------------------------------------------------------------ 感知
    def on_detections(self, msg):
        """把一帧 /detections 融进实例表。

        规则（v1.1）：
          * 站别按 map x 划分；**每站每类只有一个实例**（场景先验），因此不再靠"最近邻 0.10 m"
            新建重复实例 —— 之前 ±30° 视角的偏检测（偏 10~20 cm）会造出 obj_02/07/08 之类的假实例；
          * station_classes：该站不该出现的类别直接丢（A 站假 can）；
          * expected_z：|z - 台面+半高| > z_tol 的检测当离群点丢（B 站 ±30° 把蓝块误检成绿柱 z=0.45）；
          * 已经 in_gripper/in_basket/on_tray/lost 的类：直接忽略（防止把筐里/夹爪里的同一物体当新目标）；
          * 位置：EMA（x,y = 平滑值，用于"知道东西在哪"）+ last_x/last_y（最近一帧观测，
            任务层做视觉伺服/抓取对中时用，避免 EMA 把多视角噪声混进来）。"""
        pose = self._current_pose()
        if pose is None:
            return
        px, py, yaw = pose
        ca, sa = math.cos(yaw), math.sin(yaw)
        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0].hypothesis
            cls = str(hyp.class_id)
            score = float(hyp.score)
            if score < self.min_score:
                continue
            c = det.bbox.center.position
            if not (math.isfinite(c.x) and math.isfinite(c.y) and math.isfinite(c.z)):
                continue
            xm = px + ca * c.x - sa * c.y
            ym = py + sa * c.x + ca * c.y
            station = 'a' if xm < self.split_x else 'b'
            allowed = self.station_classes.get(station)
            if allowed is not None and cls not in allowed:
                continue
            ez = self.expected_z.get(station, {}).get(cls)
            if ez is not None and abs(float(c.z) - float(ez)) > self.z_tol:
                continue
            now = time.time()
            size = [float(det.bbox.size.x), float(det.bbox.size.y), float(det.bbox.size.z)]
            cand = None
            for o in self.objects:
                if o['class'] == cls and o['station'] == station:
                    cand = o
                    break
            if cand is not None:
                if cand['state'] in HANDLED_STATES:
                    continue
                d = math.hypot(cand['x'] - xm, cand['y'] - ym)
                if d > self.track_gate:
                    # 离已有实例太远（>0.35 m）→ 更像误检，整帧忽略，不污染 EMA
                    continue
                a = self.ema_alpha
                cand['x'] = (1.0 - a) * cand['x'] + a * xm
                cand['y'] = (1.0 - a) * cand['y'] + a * ym
                cand['last_x'] = float(xm)
                cand['last_y'] = float(ym)
                cand['z'] = float(c.z)
                cand['size'] = size
                cand['score'] = max(cand['score'], score)
                cand['hits'] += 1
                cand['last_seen'] = now
                if cand['state'] == 'tentative' and cand['hits'] >= self.confirm_hits:
                    cand['state'] = 'on_surface'
                    self.get_logger().info('CONFIRMED %s (%s, %s) at (%.3f, %.3f) hits=%d' %
                                           (cand['id'], cand['class'], cand['station'],
                                            cand['x'], cand['y'], cand['hits']))
            else:
                self._next_id += 1
                obj = {
                    'id': 'obj_%02d' % self._next_id, 'class': cls, 'station': station,
                    'state': 'on_surface' if self.confirm_hits <= 1 else 'tentative',
                    'x': float(xm), 'y': float(ym), 'last_x': float(xm), 'last_y': float(ym),
                    'z': float(c.z), 'size': size,
                    'score': float(score), 'hits': 1, 'last_seen': now, 'created': now,
                }
                self.objects.append(obj)
                self.get_logger().info('NEW %s %s (%s) at (%.3f, %.3f) z=%.3f score=%.2f' %
                                       (obj['id'], cls, station, xm, ym, c.z, score))

    # ------------------------------------------------------------------ 事件
    def _find(self, cls, station, states=None):
        best = None
        best_d = 1e9
        for o in self.objects:
            if o['class'] != cls:
                continue
            if station is not None and o['station'] != station:
                continue
            if states is not None and o['state'] not in states:
                continue
            # 同 (class, station) 理论上只有一个实例；多个时取最近确认的
            d = -o['last_seen']
            if d < best_d:
                best, best_d = o, d
        return best

    def on_event(self, msg):
        try:
            ev = json.loads(msg.data)
        except Exception as exc:                             # noqa: BLE001
            self.get_logger().warning('bad event json: %s (%s)' % (msg.data[:80], exc))
            return
        etype = ev.get('type', '')
        cls = ev.get('class')
        station = ev.get('station')
        if etype == 'reset':
            self.objects = []
            self.get_logger().info('EVENT reset all')
        elif etype == 'reset_station':
            self.objects = [o for o in self.objects if o['station'] != station]
            self.get_logger().info('EVENT reset_station %s -> %d objects left' % (station, len(self.objects)))
        elif etype == 'picked':
            o = self._find(cls, station, states=('on_surface', 'tentative'))
            if o is not None:
                o['state'] = 'in_gripper'
                o['last_seen'] = time.time()
                self.get_logger().info('EVENT picked %s (%s) -> in_gripper' % (o['id'], cls))
            else:
                self.get_logger().warning('EVENT picked %s (%s): no on_surface object' % (cls, station))
        elif etype == 'pick_failed':
            o = self._find(cls, station, states=('in_gripper',))
            if o is not None:
                o['state'] = 'on_surface'
                o['last_seen'] = time.time()
                self.get_logger().info('EVENT pick_failed %s (%s) -> on_surface' % (o['id'], cls))
            else:
                self.get_logger().warning('EVENT pick_failed %s (%s): no in_gripper object' % (cls, station))
        elif etype == 'placed':
            o = self._find(cls, station, states=('in_gripper',))
            if o is not None:
                o['state'] = 'in_basket' if ev.get('container') == 'basket' else 'on_tray'
                o['x'] = float(ev.get('x', o['x']))
                o['y'] = float(ev.get('y', o['y']))
                o['last_x'], o['last_y'] = o['x'], o['y']
                o['z'] = float(ev.get('z', o['z']))
                o['last_seen'] = time.time()
                self.get_logger().info('EVENT placed %s (%s) -> %s at (%.3f, %.3f)' %
                                       (o['id'], cls, o['state'], o['x'], o['y']))
            else:
                self.get_logger().warning('EVENT placed %s (%s): no in_gripper object' % (cls, station))
        elif etype == 'place_failed':
            o = self._find(cls, station, states=('in_gripper',))
            if o is not None:
                o['state'] = 'lost'
                self.get_logger().warning('EVENT place_failed %s (%s) -> lost' % (o['id'], cls))
        elif etype == 'station':
            self.current_station = station
            self.get_logger().info('EVENT station -> %r' % (station,))
        else:
            self.get_logger().warning('unknown event type: %r' % (etype,))
        self.publish_snapshot()

    # ------------------------------------------------------------------ 发布
    def publish_snapshot(self):
        pose = self._current_pose()
        payload = {
            'stamp': time.time(),
            'robot_pose': [round(float(v), 4) for v in pose] if pose is not None else None,
            'objects': [{
                'id': o['id'], 'class': o['class'], 'station': o['station'], 'state': o['state'],
                'x': round(float(o['x']), 4), 'y': round(float(o['y']), 4), 'z': round(float(o['z']), 4),
                'last_x': round(float(o.get('last_x', o['x'])), 4),
                'last_y': round(float(o.get('last_y', o['y'])), 4),
                'size': [round(float(v), 4) for v in o['size']],
                'score': round(float(o['score']), 3), 'hits': int(o['hits']),
                'last_seen': round(float(o['last_seen']), 2),
            } for o in self.objects],
        }
        self.pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))


def main():
    rclpy.init()
    node = WorldModel()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
