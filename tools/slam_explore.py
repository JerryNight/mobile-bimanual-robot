#!/usr/bin/env python3
"""第 28 课：让机器人自己走一圈，给 slam_toolbox 建图。

只走直线 + 原地转（速度压很低，避免翻车），路线覆盖：
客厅/餐厅（起点附近）→ 门洞 → 厨房南 → 厨房北 → 回到门洞 → 客厅南 → 回起点（闭环）。

用 /odom 做闭环控制（此时还没有可信的 map，里程计就够了 —— slam_toolbox 的
scan matching 会自己把图拼起来，odom 只是给个初值）。

用法：
  ros2 launch bimanual_description gazebo.launch.py gui:=false rviz:=false   # 工位 A
  ros2 launch bimanual_navigation slam_mapping.launch.py
  python3 tools/slam_explore.py
"""

import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

SPAWN = (-2.2, 1.2, math.pi)      # 工位 A 出生位姿（世界坐标，yaw=pi）
# 世界 -> odom（odom 原点 = 出生点，x 轴 = 出生时的车头方向；yaw0=pi → odom = 出生点 - 世界）
def world_to_odom(x, y):
    return (SPAWN[0] - x, SPAWN[1] - y)


# (world_x, world_y, 到点后是否原地转一圈)
# 注意：**不要原地转 360°** —— 这台车原地打转轮子打滑很厉害（5 次 360° 之后
# 里程计漂了 3.4 m，slam 的地图直接歪掉）。只走低速直线 + 缓弯。
ROUTE = [
    (-1.9, 0.4, False),
    (0.0, 0.0, False),       # 门洞
    (1.5, 0.1, False),
    (2.5, -0.9, False),      # 厨房南
    (2.6, 0.9, False),       # 厨房北
    (1.3, 0.2, False),
    (0.0, 0.0, False),       # 回到门洞
    (-1.4, -0.7, False),     # 客厅南（沙发一侧）
    (-1.7, 0.5, False),
    (-2.2, 1.2, False),      # 回起点，闭环
]


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Explorer(Node):
    def __init__(self):
        super().__init__('slam_explore')
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pose = None
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)

    def _on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, yaw)

    def tick(self, sec=0.1):
        end = time.time() + sec
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def stop(self):
        self.cmd_pub.publish(Twist())
        self.tick(0.4)

    def _publish(self, v, w):
        t = Twist()
        t.linear.x = float(v)
        t.angular.z = float(w)
        self.cmd_pub.publish(t)

    def drive_to(self, x, y, tol=0.08, timeout=90.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.pose is None:
                continue
            px, py, yaw = self.pose
            dx, dy = x - px, y - py
            dist = math.hypot(dx, dy)
            if dist < tol:
                self.stop()
                return True
            heading = wrap(math.atan2(dy, dx) - yaw)
            if abs(heading) > 0.3:
                self._publish(0.0, max(-0.30, min(0.30, 1.0 * heading)))
            else:
                self._publish(max(0.05, min(0.15, 0.5 * dist)),
                              max(-0.30, min(0.30, 1.0 * heading)))
        self.stop()
        return False

    def spin(self, angle=2.0 * math.pi, w=0.45):
        """原地转 angle 弧度（按 /odom 的 yaw 累计）。"""
        rclpy.spin_once(self, timeout_sec=0.05)
        while self.pose is None:
            rclpy.spin_once(self, timeout_sec=0.05)
        prev = self.pose[2]
        total = 0.0
        t0 = time.time()
        while total < angle and time.time() - t0 < 60.0:
            self._publish(0.0, w)
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.pose is None:
                continue
            d = wrap(self.pose[2] - prev)
            total += abs(d)
            prev = self.pose[2]
        self.stop()


def main():
    rclpy.init()
    node = Explorer()
    try:
        node.tick(1.0)
        for wx, wy, do_spin in ROUTE:
            ox, oy = world_to_odom(wx, wy)
            ok = node.drive_to(ox, oy)
            print('waypoint world=(%.2f, %.2f) odom=(%.2f, %.2f) -> %s' %
                  (wx, wy, ox, oy, 'ok' if ok else 'timeout'), flush=True)
            if do_spin:
                node.spin()
                print('   spun 360', flush=True)
        print('EXPLORE: DONE', flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()