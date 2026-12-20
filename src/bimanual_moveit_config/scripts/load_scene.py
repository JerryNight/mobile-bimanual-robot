#!/usr/bin/env python3
"""把 home_scene 里的碰撞体（餐桌/台面/托盘/收纳筐/小物体）按工位换算成
base_link 坐标，发布到 MoveIt 的 /collision_object 话题，构建 PlanningScene。

MoveIt 不会自己知道 Gazebo 里有什么，必须由我们把碰撞体喂进去。

工位 A（餐桌，机器人 (-2.20, 1.20) yaw=pi）：
    local x = -(world_x + 2.2),  local y = -(world_y - 1.2),  local z = world_z - 0.22
工位 B（厨房台面，机器人 (3.25, -1.35) yaw=0）：
    local x = world_x - 3.25,    local y = world_y + 1.35,    local z = world_z - 0.22

用法：
  ros2 run bimanual_moveit_config load_scene.py --station a
  ros2 run bimanual_moveit_config load_scene.py --station b
"""

import argparse
import time

from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive

import rclpy
from rclpy.node import Node

# (id, (sx, sy, sz), (x, y, z))   —— base_link 坐标，米
STATION_OBJECTS = {
    'a': [
        # 餐桌桌面 1.2(y) x 0.64(x) x 0.024，上表面 z=0.592（local）
        ('table_top', (0.64, 1.20, 0.024), (0.95, 0.0, 0.586)),
        # 四条桌腿
        ('table_leg_1', (0.032, 0.032, 0.58), (0.646, 0.544, 0.29)),
        ('table_leg_2', (0.032, 0.032, 0.58), (0.646, -0.544, 0.29)),
        ('table_leg_3', (0.032, 0.032, 0.58), (1.254, 0.544, 0.29)),
        ('table_leg_4', (0.032, 0.032, 0.58), (1.254, -0.544, 0.29)),
        # 收纳筐（开口盒子：底板 + 四面墙，别用一个实心盒子，不然放东西进去会被判碰撞）
        ('basket_bottom', (0.22, 0.30, 0.01), (0.78, 0.43, 0.597)),
        ('basket_wall_px', (0.01, 0.30, 0.12), (0.885, 0.43, 0.652)),
        ('basket_wall_nx', (0.01, 0.30, 0.12), (0.675, 0.43, 0.652)),
        ('basket_wall_py', (0.22, 0.01, 0.12), (0.78, 0.575, 0.652)),
        ('basket_wall_ny', (0.22, 0.01, 0.12), (0.78, 0.285, 0.652)),
        # 桌上的三个可抓物体
        ('red_cube', (0.05, 0.05, 0.05), (0.73, 0.20, 0.617)),
        ('blue_cube', (0.05, 0.05, 0.05), (0.73, 0.08, 0.617)),
        ('green_cylinder', (0.05, 0.05, 0.07), (0.73, -0.04, 0.627)),
        # 椅子/沙发：之前 PlanningScene 里没有它们，OMPL 收回 STOW 的路径直接穿过椅子
        # 把机器人掀翻过（第 28 课踩坑）。坐标 = 世界坐标换算到 base_link：
        #   local x = -(world_x + 2.2), local y = -(world_y - 1.2), local z = world_z - 0.22
        ('chair_west', (0.364, 0.402, 0.791), (1.42, 0.00, 0.176)),
        ('chair_south', (0.402, 0.364, 0.791), (0.80, 0.80, 0.176)),
        ('sofa', (1.80, 1.044, 0.943), (1.73, 2.80, 0.252)),
    ],
    'b': [
        # 厨房台面（简化为一个盒子：0.74(x) x 2.29(y)，台面高 0.52 local）
        ('kitchen_counter', (0.74, 2.29, 0.52), (0.87, 0.0, 0.26)),
        # 托盘：平板 + 两个竖直把手
        ('tray_plate', (0.24, 0.36, 0.02), (0.72, 0.0, 0.53)),
        ('tray_handle_py', (0.024, 0.024, 0.10), (0.72, 0.13, 0.59)),
        ('tray_handle_ny', (0.024, 0.024, 0.10), (0.72, -0.13, 0.59)),
        # 台面上的三个小物体
        ('can', (0.066, 0.066, 0.12), (0.65, -0.45, 0.58)),
        ('green_cylinder', (0.05, 0.05, 0.07), (0.65, 0.45, 0.555)),
        ('blue_cube', (0.05, 0.05, 0.05), (0.65, 0.62, 0.545)),
    ],
}


def make_object(oid, size, pos, stamp):
    obj = CollisionObject()
    obj.header.frame_id = 'base_link'
    obj.header.stamp = stamp
    obj.id = oid
    prim = SolidPrimitive()
    prim.type = SolidPrimitive.BOX
    prim.dimensions = [float(v) for v in size]
    obj.primitives.append(prim)
    pose = Pose()
    pose.position.x = float(pos[0])
    pose.position.y = float(pos[1])
    pose.position.z = float(pos[2])
    pose.orientation.w = 1.0
    obj.primitive_poses.append(pose)
    obj.operation = CollisionObject.ADD
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--station', choices=['a', 'b'], default='a')
    parser.add_argument('--wait', type=float, default=60.0)
    args, _ = parser.parse_known_args()   # rclpy 会追加 --ros-args --params-file

    rclpy.init()
    node = Node('load_scene')
    pub = node.create_publisher(CollisionObject, '/collision_object', 10)

    # 等 move_group 订阅上 /collision_object
    deadline = time.time() + args.wait
    while time.time() < deadline and pub.get_subscription_count() == 0:
        rclpy.spin_once(node, timeout_sec=0.1)

    objects = STATION_OBJECTS[args.station]
    for oid, size, pos in objects:
        stamp = node.get_clock().now().to_msg()
        pub.publish(make_object(oid, size, pos, stamp))
        rclpy.spin_once(node, timeout_sec=0.05)
        time.sleep(0.05)

    print('loaded %d collision objects (station %s, frame base_link)'
          % (len(objects), args.station))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()