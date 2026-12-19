#!/usr/bin/env python3
"""头部相机感知节点：YOLO-seg (ONNX Runtime) 实例分割 + 深度/TF 三维定位。

订阅：/head_camera/image, /head_camera/depth_image, /head_camera/camera_info
发布：/detections                vision_msgs/Detection3DArray（frame = base_link）
      /bimanual_perception/overlay   bgr8 可视化
      /bimanual_perception/metrics   Float64MultiArray [pre, infer, post, loc3d, total, n]

三维定位：掩码像素 -> 深度 -> 相机光学系 -> TF -> base_link -> 3D 包围盒中心。
  * TF 用图像时间戳查（机器人一边走一边看也能正确变换；查不到就退回最新一帧）；
  * 三维中心不用"类别固定高度"这种假设，直接取点云 5%~95% 分位的包围盒中点，
    对"露出来的只有顶面和前面"这种情况也稳。
"""

import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose, Vector3
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64MultiArray, Header
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from bimanual_perception.yolo_seg import YoloSegOnnx

DEPTH_MIN_M = 0.05
DEPTH_MAX_M = 5.0


def quat_to_matrix(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mask_to_3d(mask, depth, info, rotation, translation, min_pixels=30):
    """掩码 -> base_link 下的 3D 包围盒中心 / 尺寸。"""
    ys, xs = np.nonzero(mask)
    if xs.size < min_pixels:
        return None
    z = depth[ys, xs].astype(np.float64)
    ok = np.isfinite(z) & (z > DEPTH_MIN_M) & (z < DEPTH_MAX_M)
    if int(ok.sum()) < min_pixels:
        return None
    xs, ys, z = xs[ok].astype(np.float64), ys[ok].astype(np.float64), z[ok]
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    if fx <= 0.0 or fy <= 0.0:
        return None
    pts_cam = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], axis=1)
    pts = pts_cam @ rotation.T + translation
    low = np.percentile(pts, 5.0, axis=0)
    high = np.percentile(pts, 95.0, axis=0)
    return (low + high) / 2.0, np.maximum(high - low, 1e-3)


class YoloSegDetector(Node):
    def __init__(self):
        super().__init__('yolo_seg_detector')
        self.declare_parameter('model_path', '')
        self.declare_parameter('class_names', ['red_cube', 'blue_cube',
                                               'green_cylinder', 'can'])
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('iou_threshold', 0.5)
        self.declare_parameter('mask_threshold', 0.5)
        self.declare_parameter('max_detections', 20)
        self.declare_parameter('input_size', 640)
        self.declare_parameter('num_threads', 4)
        self.declare_parameter('publish_overlay', True)
        self.declare_parameter('target_frame', 'base_link')
        self.declare_parameter('image_topic', '/head_camera/image')
        self.declare_parameter('depth_topic', '/head_camera/depth_image')
        self.declare_parameter('info_topic', '/head_camera/camera_info')
        self.declare_parameter('sync_slop', 0.1)
        self.declare_parameter('min_mask_pixels', 30)

        self.model_path = self.get_parameter('model_path').value
        self.class_names = list(self.get_parameter('class_names').value)
        self.confidence = float(self.get_parameter('confidence_threshold').value)
        self.iou = float(self.get_parameter('iou_threshold').value)
        self.mask_threshold = float(self.get_parameter('mask_threshold').value)
        self.max_detections = int(self.get_parameter('max_detections').value)
        self.target_frame = self.get_parameter('target_frame').value
        self.sync_slop = float(self.get_parameter('sync_slop').value)
        self.min_mask_pixels = int(self.get_parameter('min_mask_pixels').value)
        self.publish_overlay = bool(self.get_parameter('publish_overlay').value)

        self.model = YoloSegOnnx(self.model_path,
                                 input_size=int(self.get_parameter('input_size').value),
                                 num_threads=int(self.get_parameter('num_threads').value))
        self.get_logger().info('loaded YOLO-seg ONNX: %s (%d classes)'
                               % (self.model_path, len(self.class_names)))

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.depth = None
        self.info = None
        self.depth_stamp = None
        self.info_stamp = None

        self.create_subscription(Image, self.get_parameter('image_topic').value,
                                 self.on_image, qos_profile_sensor_data)
        self.create_subscription(Image, self.get_parameter('depth_topic').value,
                                 self.on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, self.get_parameter('info_topic').value,
                                 self.on_info, qos_profile_sensor_data)

        self.det_pub = self.create_publisher(Detection3DArray, 'detections', 10)
        self.overlay_pub = self.create_publisher(Image, 'bimanual_perception/overlay', 2)
        self.metrics_pub = self.create_publisher(Float64MultiArray,
                                                 'bimanual_perception/metrics', 10)

    # --------------------------- 订阅回调 ---------------------------
    def on_depth(self, msg):
        self.depth = np.frombuffer(msg.data, dtype=np.float32).reshape(
            msg.height, msg.width).astype(np.float64)
        self.depth_stamp = msg.header.stamp

    def on_info(self, msg):
        self.info = msg
        self.info_stamp = msg.header.stamp

    @staticmethod
    def _stamp_sec(stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    def on_image(self, msg):
        if self.depth is None or self.info is None:
            return
        if abs(self._stamp_sec(msg.header.stamp) - self._stamp_sec(self.depth_stamp)) > self.sync_slop:
            return
        started = time.time()
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        pre_finished = time.time()
        detections = self.model.infer(
            bgr,
            confidence_threshold=self.confidence,
            iou_threshold=self.iou,
            mask_threshold=self.mask_threshold,
            max_detections=self.max_detections)
        post_finished = time.time()

        rotation = translation = None
        try:
            tf = self.tf_buffer.lookup_transform(
                self.target_frame, msg.header.frame_id,
                rclpy.time.Time.from_msg(msg.header.stamp), timeout=Duration(seconds=0.05))
        except Exception:                       # 移动中 TF 可能刚好差一点点，退回最新
            try:
                tf = self.tf_buffer.lookup_transform(
                    self.target_frame, msg.header.frame_id, rclpy.time.Time(),
                    timeout=Duration(seconds=0.05))
            except Exception as exc:            # noqa: BLE001
                self.get_logger().warning('TF lookup failed: %s' % exc,
                                          throttle_duration_sec=2.0)
                return
        rotation = quat_to_matrix(tf.transform.rotation.x, tf.transform.rotation.y,
                                  tf.transform.rotation.z, tf.transform.rotation.w)
        translation = np.array([tf.transform.translation.x, tf.transform.translation.y,
                                tf.transform.translation.z])

        result = Detection3DArray()
        result.header = Header(frame_id=self.target_frame, stamp=msg.header.stamp)
        overlay = bgr.copy()
        palette = [(60, 60, 255), (255, 120, 60), (60, 220, 120), (60, 200, 255)]
        per_class_count = {}

        for det in detections:
            cls = det['class_id']
            if cls < 0 or cls >= len(self.class_names):
                continue
            name = self.class_names[cls]
            index = per_class_count.get(cls, 0)
            per_class_count[cls] = index + 1

            located = mask_to_3d(det['mask'], self.depth, self.info, rotation,
                                 translation, self.min_mask_pixels)
            if located is None:
                continue
            center, size = located

            detection = Detection3D()
            detection.header = result.header
            detection.id = '%s_%d' % (name, index)
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = name
            hypothesis.hypothesis.score = det['score']
            hypothesis.pose.pose.position = Point(x=float(center[0]), y=float(center[1]),
                                                  z=float(center[2]))
            hypothesis.pose.pose.orientation.w = 1.0
            detection.results.append(hypothesis)
            detection.bbox.center = Pose()
            detection.bbox.center.position = Point(x=float(center[0]), y=float(center[1]),
                                                   z=float(center[2]))
            detection.bbox.center.orientation.w = 1.0
            detection.bbox.size = Vector3(x=float(size[0]), y=float(size[1]),
                                          z=float(size[2]))
            result.detections.append(detection)

            if self.publish_overlay:
                color = palette[cls % len(palette)]
                mask = det['mask']
                overlay[mask] = (overlay[mask] * 0.55 + np.array(color) * 0.45).astype(np.uint8)
                x0, y0, x1, y1 = det['bbox']
                cv2.rectangle(overlay, (x0, y0), (x1, y1), color, 2)
                cv2.putText(overlay, '%s %.2f' % (name, det['score']),
                            (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, color, 1, cv2.LINE_AA)

        self.det_pub.publish(result)

        if self.publish_overlay:
            overlay_msg = Image()
            overlay_msg.header = msg.header
            overlay_msg.height, overlay_msg.width = overlay.shape[:2]
            overlay_msg.encoding = 'bgr8'
            overlay_msg.step = overlay.shape[1] * 3
            overlay_msg.data = overlay.tobytes()
            self.overlay_pub.publish(overlay_msg)

        location_finished = time.time()
        metrics = Float64MultiArray()
        metrics.data = [
            (pre_finished - started) * 1000.0,
            (post_finished - pre_finished) * 1000.0,
            0.0,
            (location_finished - post_finished) * 1000.0,
            (location_finished - started) * 1000.0,
            float(len(result.detections)),
        ]
        self.metrics_pub.publish(metrics)


def main():
    rclpy.init()
    node = YoloSegDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()