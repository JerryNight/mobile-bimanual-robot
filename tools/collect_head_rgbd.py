#!/usr/bin/env python3
"""第 23 课（下）：在某个工位采集一轮头部 RGB-D 数据。

保存内容（<out-root>/station_<x>/）：
  rgb_000.png      8 位 RGB
  depth_000.npy    32 位 float 深度（米）
  meta.json        内参、外参（optical -> base_link）、场景真值、每帧时间戳

用法（先在对应工位启动仿真）：
  python3 tools/collect_head_rgbd.py --station a --frames 3
  python3 tools/collect_head_rgbd.py --station b --frames 3
"""

import argparse
import json
import os
import time

import cv2
import numpy as np
import rclpy
import tf2_ros
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

STATION_GT = {
    'a': {
        'red_cube': [0.73, 0.20, 0.617],
        'blue_cube': [0.73, 0.08, 0.617],
        'green_cylinder': [0.73, -0.04, 0.627],
    },
    'b': {
        'blue_cube': [0.65, 0.20, 0.545],
        'green_cylinder': [0.65, 0.00, 0.555],
        'can': [0.65, -0.20, 0.580],
    },
}


class Collector(Node):
    def __init__(self):
        super().__init__('head_rgbd_collector')
        self.rgb = None
        self.depth = None
        self.info = None
        self.rgb_stamp = None
        self.create_subscription(
            Image, '/head_camera/image', self.on_rgb, qos_profile_sensor_data)
        self.create_subscription(
            Image, '/head_camera/depth_image', self.on_depth,
            qos_profile_sensor_data)
        self.create_subscription(
            CameraInfo, '/head_camera/camera_info', self.on_info,
            qos_profile_sensor_data)
        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer, self)

    def on_rgb(self, msg):
        self.rgb = msg
        self.rgb_stamp = msg.header.stamp

    def on_depth(self, msg):
        self.depth = msg

    def on_info(self, msg):
        self.info = msg


def extrinsics(node):
    tr = node.buffer.lookup_transform(
        'base_link', 'head_camera_optical_frame', rclpy.time.Time())
    t = tr.transform.translation
    q = tr.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    mat = np.eye(4)
    mat[:3, :3] = rot
    mat[:3, 3] = [t.x, t.y, t.z]
    return mat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--station', choices=['a', 'b'], default='a')
    parser.add_argument('--frames', type=int, default=3)
    parser.add_argument('--interval', type=float, default=1.0)
    parser.add_argument(
        '--out-root',
        default=os.path.expanduser(
            '~/project/mobile_bimanual_ws/datasets/head_rgbd'))
    args = parser.parse_args()

    out_dir = os.path.join(args.out_root, 'station_%s' % args.station)
    os.makedirs(out_dir, exist_ok=True)

    rclpy.init()
    node = Collector()

    frames = []
    for index in range(args.frames):
        deadline = time.time() + 15.0
        # 等一帧新的数据
        node.rgb = None
        while time.time() < deadline and (node.rgb is None or node.depth is None):
            rclpy.spin_once(node, timeout_sec=0.1)
        if node.rgb is None or node.depth is None:
            raise SystemExit('no frame received')
        h, w = node.rgb.height, node.rgb.width
        rgb = np.frombuffer(node.rgb.data, dtype=np.uint8).reshape(h, w, 3)
        depth = np.frombuffer(node.depth.data, dtype=np.float32).reshape(h, w)

        rgb_name = 'rgb_%03d.png' % index
        depth_name = 'depth_%03d.npy' % index
        cv2.imwrite(os.path.join(out_dir, rgb_name),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        np.save(os.path.join(out_dir, depth_name), depth)

        frames.append({
            'index': index,
            'stamp': [node.rgb_stamp.sec, node.rgb_stamp.nanosec],
            'rgb': rgb_name,
            'depth': depth_name,
        })
        print('saved', rgb_name, depth_name)
        time.sleep(args.interval)

    info = node.info
    meta = {
        'station': args.station,
        'created_unix': time.time(),
        'camera_info': {
            'width': int(info.width), 'height': int(info.height),
            'k': [float(v) for v in info.k],
            'd': [float(v) for v in info.d],
            'distortion_model': info.distortion_model,
        },
        'extrinsics_optical_to_base_link': extrinsics(node).tolist(),
        'known_objects_base_link': STATION_GT[args.station],
        'frames': frames,
    }
    with open(os.path.join(out_dir, 'meta.json'), 'w') as handle:
        json.dump(meta, handle, indent=2)
    print('wrote', os.path.join(out_dir, 'meta.json'))

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()