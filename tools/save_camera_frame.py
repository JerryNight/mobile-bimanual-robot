#!/usr/bin/env python3
"""Save one RGB frame and the matching depth frame from the head camera."""

import argparse
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class FrameGrabber(Node):
    def __init__(self):
        super().__init__("head_camera_frame_grabber")
        self.rgb = None
        self.depth = None
        self.create_subscription(
            Image, "/head_camera/image", self.on_rgb, qos_profile_sensor_data
        )
        self.create_subscription(
            Image,
            "/head_camera/depth_image",
            self.on_depth,
            qos_profile_sensor_data,
        )

    def on_rgb(self, message):
        self.rgb = message

    def on_depth(self, message):
        self.depth = message


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb", default="/tmp/head_camera.png")
    parser.add_argument("--depth", default="/tmp/head_camera_depth.png")
    args = parser.parse_args()

    rclpy.init()
    node = FrameGrabber()
    deadline = time.time() + 15.0
    while time.time() < deadline and (node.rgb is None or node.depth is None):
        rclpy.spin_once(node, timeout_sec=0.1)

    if node.rgb is None or node.depth is None:
        raise SystemExit("head camera produced no frames")

    rgb = np.frombuffer(node.rgb.data, dtype=np.uint8)
    rgb = rgb.reshape(node.rgb.height, node.rgb.width, -1)
    if rgb.shape[2] == 4:
        rgb = rgb[:, :, :3]
    cv2.imwrite(args.rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    depth = np.frombuffer(node.depth.data, dtype=np.float32)
    depth = depth.reshape(node.depth.height, node.depth.width)
    valid = depth[np.isfinite(depth) & (depth > 0.0)]
    print(
        "depth stats: min={:.3f} max={:.3f} mean={:.3f} valid={}".format(
            float(valid.min()) if valid.size else 0.0,
            float(valid.max()) if valid.size else 0.0,
            float(valid.mean()) if valid.size else 0.0,
            valid.size,
        )
    )
    normalised = np.clip(depth, 0.0, 5.0) / 5.0 * 255.0
    cv2.imwrite(args.depth, normalised.astype(np.uint8))

    print(f"rgb saved: {args.rgb}")
    print(f"depth saved: {args.depth}")

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()