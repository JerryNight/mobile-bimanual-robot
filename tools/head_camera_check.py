#!/usr/bin/env python3
"""第 23 课（下）：头部相机 TF / 内参 / RGB-D 反投影自检。

检查四件事：
  1. TF：base_link -> head_camera_optical_frame 的外参是否存在（打印 4x4 矩阵）；
  2. 内参：camera_info 的 fx/fy/cx/cy 是否与水平视场 60° 一致；
  3. 反投影：用颜色阈值找物体，像素 + 深度 -> base_link 三维坐标，和场景真值比；
  4. 尺度：重建出的红/蓝方块间距 vs 真值 0.12 m。

用法（先在工位 A 或 B 启动仿真）：
  python3 tools/head_camera_check.py --station a
  python3 tools/head_camera_check.py --station b
"""

import argparse
import math
import time

import cv2
import numpy as np
import rclpy
import tf2_ros
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

# 场景真值（在 base_link 坐标系下，由 world 布局 + 工位位姿换算而来）
STATION_GT = {
    'a': {
        'red_cube': (0.73, 0.20, 0.617),
        'blue_cube': (0.73, 0.08, 0.617),
        'green_cylinder': (0.73, -0.04, 0.627),
    },
    'b': {
        'blue_cube': (0.65, 0.20, 0.545),
        'green_cylinder': (0.65, 0.00, 0.555),
        'can': (0.65, -0.20, 0.580),
    },
}

# 用“主色占优”的差值判据，避免把木纹桌面（颜色偏暖但 r-g 很小）误判成红色
COLOR_MASKS = {
    'red_cube': lambda b, g, r: (r > 120) & (r - g > 60) & (r - b > 60),
    'blue_cube': lambda b, g, r: (b > 120) & (b - r > 60) & (b - g > 60),
    'green_cylinder': lambda b, g, r: (g > 100) & (g - r > 40) & (g - b > 30),
    'can': lambda b, g, r: (r > 120) & (g > 110) & (b < 120) & (r - b > 50),
}


class CamChecker(Node):
    def __init__(self):
        super().__init__('head_camera_check')
        self.rgb = None
        self.depth = None
        self.info = None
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

    def on_depth(self, msg):
        self.depth = msg

    def on_info(self, msg):
        self.info = msg


def lookup_extrinsics(node):
    """base_link <- head_camera_optical_frame 的 4x4 矩阵。"""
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
    args = parser.parse_args()

    rclpy.init()
    node = CamChecker()
    deadline = time.time() + 20.0
    while time.time() < deadline and (
            node.rgb is None or node.depth is None or node.info is None):
        rclpy.spin_once(node, timeout_sec=0.1)
    if node.rgb is None or node.depth is None or node.info is None:
        raise SystemExit('no camera data received')

    # ---- 1. TF 外参 ----
    ext = lookup_extrinsics(node)
    np.set_printoptions(precision=4, suppress=True)
    print('extrinsics base_link <- head_camera_optical_frame:')
    print(ext)
    print('camera position in base_link: [%.3f %.3f %.3f]' %
          tuple(ext[:3, 3]))

    # ---- 2. 内参 ----
    info = node.info
    k = info.k
    fx, fy, cx, cy = k[0], k[4], k[2], k[5]
    w, h = info.width, info.height
    expect_fx = (w / 2.0) / math.tan(1.047 / 2.0)   # 60° 水平视场
    print('camera_info: %dx%d fx=%.2f fy=%.2f cx=%.1f cy=%.1f' % (w, h, fx, fy, cx, cy))
    print('fx from hfov=60 deg: %.2f  (diff %.2f %%)' % (expect_fx, 100.0 * abs(fx - expect_fx) / expect_fx))
    print('distortion model: %s, D=%s' % (info.distortion_model, list(info.d)))

    # ---- 3. 反投影 ----
    rgb = np.frombuffer(node.rgb.data, dtype=np.uint8).reshape(h, w, 3)
    depth = np.frombuffer(node.depth.data, dtype=np.float32).reshape(h, w)

    def pixels_to_base(u, v, z):
        p_opt = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z, 1.0])
        return (ext @ p_opt)[:3]

    results = {}
    for name, mask_fn in COLOR_MASKS.items():
        if name not in STATION_GT[args.station]:
            continue
        # gz 相机的图像是 R8G8B8：通道 0/1/2 = R/G/B，
        # 掩码函数的参数顺序是 (b, g, r)，所以这里按 B/G/R 传。
        mask = mask_fn(rgb[:, :, 2].astype(int), rgb[:, :, 1].astype(int),
                       rgb[:, :, 0].astype(int))
        if mask.sum() < 30:
            print('%-16s not visible (pixels=%d)' % (name, int(mask.sum())))
            continue
        vs, us = np.nonzero(mask)
        u, v = float(us.mean()), float(vs.mean())
        zs = depth[mask]
        zs = zs[np.isfinite(zs) & (zs > 0)]
        z = float(np.median(zs))
        p = pixels_to_base(u, v, z)
        gt = np.array(STATION_GT[args.station][name])
        err = float(np.linalg.norm(p - gt))
        results[name] = p
        print('%-16s pixel=(%.0f,%.0f) area=%d depth=%.3f m -> base=[%.3f %.3f %.3f] gt=[%.3f %.3f %.3f] err=%.3f m'
              % (name, u, v, int(mask.sum()), z, p[0], p[1], p[2], gt[0], gt[1], gt[2], err))

    # ---- 4. 尺度：方块间距 ----
    if 'red_cube' in results and 'blue_cube' in results:
        d = float(np.linalg.norm(results['red_cube'] - results['blue_cube']))
        print('reconstructed red-blue distance: %.3f m (gt 0.12 m)' % d)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()