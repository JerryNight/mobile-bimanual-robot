#!/usr/bin/env python3
"""第 27 课：自动生成"头部相机 RGB-D 实例分割"数据集（给 YOLO-seg 微调用）。

思路和旧项目 tools/sim_dataset_generator.py 一样（真值来自仿真：物体位姿 + 深度反投影），
但相机换成机器人自己的头部 RGB-D，而且要覆盖"机器人会移动"这件事：

  * 每个样本随机换一个机器人位姿（餐桌前 / 厨房台面前 / 移动途中的随机点）
    -> 相机视角跟着变，模型才不会只认"站在工位正中间那一个视角"；
  * 物体在餐桌 / 厨房台面上随机摆放（1~4 个，类别随机，带随机朝向）；
  * 掩码由"深度反投影到 base_link + 物体真实位姿"算出（box / cylinder 两种几何）。

一个样本的流程：
  1. /world/home_scene/set_pose 把整机传送到随机位姿
  2. /world/home_scene/create 用 EntityFactory 生成物体
  3. 等物理稳定后抓一帧同步的 /head_camera/{image,depth_image,camera_info}
  4. 深度反投影 + 物体真实位姿 -> 每个物体的可见掩码
  5. 存 rgb.png / depth.npy / labels.json / masks/*.png + 预览叠加图
  6. /world/home_scene/remove 删掉物体

用法（先起仿真）：
  ros2 launch bimanual_description gazebo.launch.py gui:=false rviz:=false
  python3 tools/sim_dataset_generator.py --samples 300 --out datasets/head_rgbd_seg_v0.1
  python3 tools/sim_dataset_generator.py --samples 3 --out /tmp/ds_test --preview
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node as GazeboNode

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / 'src' / 'bimanual_description' / 'models'
WORLD_NAME = 'home_scene'

DEPTH_MIN_M = 0.05
DEPTH_MAX_M = 5.0
MASK_TOLERANCE = 0.004          # 掩码判定的几何容差（米）
MIN_VISIBLE_PIXELS = 300        # 可见像素太少的实例不算标签
MASK_MIN_IOU_FOR_EXPORT = 0.90  # 掩码多边形化成 YOLO label 后的保真度下限

# 类别编号一旦定下来就不改（和训练/导出/推理三处一致）
CLASSES = ['red_cube', 'blue_cube', 'green_cylinder', 'can']
CLASS_ID = {name: index for index, name in enumerate(CLASSES)}

# 每个类别的模型 + 几何（掩码就用这个几何判定）
OBJECT_SPECS = {
    'red_cube': dict(model='red_cube', shape='box', size=(0.05, 0.05, 0.05),
                     half_height=0.025),
    'blue_cube': dict(model='blue_cube', shape='box', size=(0.05, 0.05, 0.05),
                      half_height=0.025),
    'green_cylinder': dict(model='green_cylinder', shape='cylinder', radius=0.025,
                           length=0.07, half_height=0.035),
    'can': dict(model='obj_can', shape='cylinder', radius=0.033, length=0.12,
                half_height=0.06),
}

# 两个工位的"标准位姿" + 抖动 + 台面高度 + 可摆放区域（世界坐标 xmin/xmax/ymin/ymax）
STATIONS = {
    'dining': dict(pose=(-2.20, 1.20, math.pi), jitter=(0.15, 0.20, 0.22),
                   surface_z=0.812, region=(-3.30, -2.80, 0.90, 1.50)),
    'kitchen': dict(pose=(3.25, -1.35, 0.0), jitter=(0.12, 0.20, 0.18),
                    surface_z=0.740, region=(3.82, 4.18, -1.65, -1.05)),
}
# 移动途中：随机站在走廊/房间里，视角朝向任意方向，一般没有目标物体（负样本）
TRANSIT_REGION = dict(x=(-1.6, 1.6), y=(-1.2, 0.8))


class GenError(Exception):
    pass


def quat_from_yaw(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# --------------------------------------------------------------------------- #
# Gazebo 侧的模型操作（gz transport 服务）
# --------------------------------------------------------------------------- #
class GazeboScene:
    def __init__(self, world=WORLD_NAME):
        self.node = GazeboNode()
        self.create_srv = f'/world/{world}/create'
        self.remove_srv = f'/world/{world}/remove'
        self.pose_srv = f'/world/{world}/set_pose'

    def set_model_pose(self, name, x, y, z, yaw):
        request = Pose()
        request.name = name
        request.position.x = float(x)
        request.position.y = float(y)
        request.position.z = float(z)
        qx, qy, qz, qw = quat_from_yaw(yaw)
        request.orientation.x = qx
        request.orientation.y = qy
        request.orientation.z = qz
        request.orientation.w = qw
        ok, response = self.node.request(self.pose_srv, request, Pose, Boolean, 3000)
        if not ok or not response.data:
            raise GenError('set_pose 失败: %s' % name)

    def create_model(self, name, model_key, x, y, z, yaw):
        sdf_path = MODELS_DIR / OBJECT_SPECS[model_key]['model'] / 'model.sdf'
        sdf = sdf_path.read_text(encoding='utf-8').replace(
            '<model name="%s"' % OBJECT_SPECS[model_key]['model'],
            '<model name="%s"' % name, 1)
        request = EntityFactory()
        request.name = name
        request.allow_renaming = False
        request.sdf = sdf
        request.pose.name = name
        request.pose.position.x = float(x)
        request.pose.position.y = float(y)
        request.pose.position.z = float(z)
        qx, qy, qz, qw = quat_from_yaw(yaw)
        request.pose.orientation.x = qx
        request.pose.orientation.y = qy
        request.pose.orientation.z = qz
        request.pose.orientation.w = qw
        ok, response = self.node.request(self.create_srv, request, EntityFactory,
                                         Boolean, 3000)
        if not ok or not response.data:
            raise GenError('create 失败: %s' % name)

    def remove_model(self, name):
        request = Entity()
        request.name = name
        request.type = 2  # MODEL
        ok, response = self.node.request(self.remove_srv, request, Entity, Boolean, 3000)
        return bool(ok and response.data)


# --------------------------------------------------------------------------- #
# 相机采集节点
# --------------------------------------------------------------------------- #
class CameraNode(Node):
    def __init__(self):
        super().__init__('dataset_camera_capture',
                         parameter_overrides=[])
        self.rgb = None
        self.depth = None
        self.info = None
        self.create_subscription(Image, '/head_camera/image', self.on_rgb,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, '/head_camera/depth_image', self.on_depth,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/head_camera/camera_info', self.on_info,
                                 qos_profile_sensor_data)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)

    def on_rgb(self, msg):
        self.rgb = msg

    def on_depth(self, msg):
        self.depth = msg

    def on_info(self, msg):
        self.info = msg

    def spin_for(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def capture(self, timeout=10.0):
        """抓一帧新的（RGB / 深度 / CameraInfo 都要是新的）。"""
        self.rgb = self.depth = self.info = None
        end = time.time() + timeout
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.rgb is not None and self.depth is not None and self.info is not None:
                break
        if self.rgb is None or self.depth is None or self.info is None:
            raise GenError('没抓到头相机的数据')


def decode_rgb(msg):
    data = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
    return data.copy()          # ROS 里就是 RGB 顺序


def decode_depth(msg, w, h):
    return np.frombuffer(msg.data, dtype=np.float32).reshape(h, w).astype(np.float64)


def unproject_to_base(depth, info, extrinsics):
    """深度 -> 光学系 -> base_link 点云。返回 (points_base[H,W,3], valid[H,W])。"""
    height, width = depth.shape
    rows, cols = np.indices((height, width), dtype=np.float64)
    z = depth
    valid = np.isfinite(z) & (z > DEPTH_MIN_M) & (z < DEPTH_MAX_M)
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    x = (cols - cx) * z / fx
    y = (rows - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    rotation = extrinsics[:3, :3]
    translation = extrinsics[:3, 3]
    pts_base = pts_cam @ rotation.T + translation
    return pts_base.reshape(height, width, 3), valid


def object_visible_mask(points_base, valid, center_base, yaw_base, spec):
    """物体（真实位姿，base_link 下）在图像里可见的像素。"""
    relative = points_base - np.asarray(center_base, dtype=np.float64)
    local = relative @ rot_z(yaw_base)
    if spec['shape'] == 'box':
        half = np.asarray(spec['size'], dtype=np.float64) / 2.0
        inside = np.all(np.abs(local) <= half + MASK_TOLERANCE, axis=-1)
    else:
        radius = spec['radius'] + MASK_TOLERANCE
        half_length = spec['length'] / 2.0 + MASK_TOLERANCE
        radial = local[:, :, 0] ** 2 + local[:, :, 1] ** 2
        inside = (radial <= radius * radius) & (np.abs(local[:, :, 2]) <= half_length)
    return inside & valid


def polygon_from_mask(mask, epsilon_ratio=0.002):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0
    largest = max(contours, key=cv2.contourArea)
    contour_area = sum(cv2.contourArea(c) for c in contours)
    if contour_area <= 0 or cv2.contourArea(largest) / contour_area < 0.98:
        return None, 0.0
    perimeter = cv2.arcLength(largest, True)
    epsilon = max(0.75, perimeter * epsilon_ratio)
    polygon = cv2.approxPolyDP(largest, epsilon, True).reshape(-1, 2)
    if len(polygon) < 3:
        return None, 0.0
    raster = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillPoly(raster, [polygon.astype(np.int32)], 1)
    inter = int(np.count_nonzero((mask > 0) & (raster > 0)))
    union = int(np.count_nonzero((mask > 0) | (raster > 0)))
    return polygon, (inter / union if union else 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=300)
    parser.add_argument('--out', default='datasets/head_rgbd_seg_v0.1')
    parser.add_argument('--seed', type=int, default=20261219)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--transit-ratio', type=float, default=0.08,
                        help='移动途中（背景负样本）的比例')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out_root = Path(args.out)
    if not out_root.is_absolute():
        out_root = (ROOT / out_root).resolve()
    samples_dir = out_root / 'samples'
    preview_dir = out_root / 'preview'
    samples_dir.mkdir(parents=True, exist_ok=True)
    if args.preview:
        preview_dir.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = CameraNode()
    scene = GazeboScene()
    manifest = []

    # 场景里原有的散件（餐桌/台面上的红蓝方块、绿圆柱、易拉罐、收纳筐、托盘）先删掉：
    # 否则它们会出现在画面里却**没有标签**（会被当成背景，训练时变成"该检测却没检测"）
    SCENE_LEFTOVERS = [
        'living_red_cube', 'living_blue_cube', 'living_green_cylinder',
        'kitchen_can', 'kitchen_green_cylinder', 'kitchen_blue_cube',
        'basket_living', 'tray_kitchen',
    ]

    try:
        node.spin_for(1.0)
        for name in SCENE_LEFTOVERS:
            try:
                scene.remove_model(name)
            except Exception as exc:          # noqa: BLE001
                print('remove %s 失败: %s' % (name, exc))
        node.spin_for(0.3)
        # 等 TF 收到 base_link <- head_camera_optical_frame（静态外参）
        for _ in range(400):
            node.spin_for(0.05)
            if node.buffer.can_transform('base_link', 'head_camera_optical_frame',
                                         rclpy.time.Time()):
                break
        for index in range(1, args.samples + 1):
            sample_id = 'sample_%04d' % index
            is_transit = random.random() < args.transit_ratio
            if is_transit:
                robot_x = random.uniform(*TRANSIT_REGION['x'])
                robot_y = random.uniform(*TRANSIT_REGION['y'])
                robot_yaw = random.uniform(-math.pi, math.pi)
                station_name = 'transit'
                surface_z = None
                placements = []
            else:
                station_name = random.choice(['dining', 'kitchen'])
                station = STATIONS[station_name]
                bx, by, byaw = station['pose']
                jx, jy, jyaw = station['jitter']
                robot_x = bx + random.uniform(-jx, jx)
                robot_y = by + random.uniform(-jy, jy)
                robot_yaw = byaw + random.uniform(-jyaw, jyaw)
                surface_z = station['surface_z']
                xlo, xhi, ylo, yhi = station['region']
                count = random.randint(2, 4)
                # 直接在"机器人自己的视野锥"里采样（base 系 x 0.55~1.0、|y| 随距离放宽），
                # 再转成世界坐标，并检查落点仍在台面范围内 -> 基本不会被相机漏掉
                placements = []
                cs0, sn0 = math.cos(robot_yaw), math.sin(robot_yaw)
                for k in range(count):
                    for _ in range(80):
                        lx = random.uniform(0.55, 1.00)
                        ly = random.uniform(-0.28, 0.28) * (lx / 0.75)
                        px = robot_x + cs0 * lx - sn0 * ly
                        py = robot_y + sn0 * lx + cs0 * ly
                        if not (xlo <= px <= xhi and ylo <= py <= yhi):
                            continue
                        if all((px - p['x']) ** 2 + (py - p['y']) ** 2 > 0.10 ** 2
                               for p in placements):
                            break
                    cls = random.choice(CLASSES)
                    placements.append(dict(
                        name='ds_%s_%d' % (sample_id, k),
                        cls=cls,
                        x=px, y=py, yaw=random.uniform(-math.pi, math.pi)))

            # ---- 1) 传送机器人（随机视角） ----
            scene.set_model_pose('bimanual_robot', robot_x, robot_y, 0.0, robot_yaw)
            node.spin_for(0.15)

            # ---- 2) 生成物体 ----
            spawned = []
            try:
                for p in placements:
                    spec = OBJECT_SPECS[p['cls']]
                    scene.create_model(p['name'], p['cls'], p['x'], p['y'],
                                       surface_z + spec['half_height'], p['yaw'])
                    spawned.append(p['name'])
                node.spin_for(0.6)      # 让物体落稳、相机刷新

                # ---- 3) 抓一帧 ----
                node.capture()
                rgb = decode_rgb(node.rgb)
                depth = decode_depth(node.depth, node.rgb.width, node.rgb.height)
                h, w = depth.shape
                info = node.info
                tf = node.buffer.lookup_transform(
                    'base_link', node.rgb.header.frame_id, rclpy.time.Time())
                t = tf.transform.translation
                q = tf.transform.rotation
                x, y, z, wq = q.x, q.y, q.z, q.w
                rotation = np.array([
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * wq), 2 * (x * z + y * wq)],
                    [2 * (x * y + z * wq), 1 - 2 * (x * x + z * z), 2 * (y * z - x * wq)],
                    [2 * (x * z - y * wq), 2 * (y * z + x * wq), 1 - 2 * (x * x + y * y)],
                ])
                extrinsics = np.eye(4)
                extrinsics[:3, :3] = rotation
                extrinsics[:3, 3] = [t.x, t.y, t.z]

                points_base, valid = unproject_to_base(depth, info, extrinsics)

                # ---- 4) 掩码 ----
                labels = []
                masks_for_preview = []
                cs, sn = math.cos(robot_yaw), math.sin(robot_yaw)
                for p in placements:
                    # 世界 -> base_link
                    dx = p['x'] - robot_x
                    dy = p['y'] - robot_y
                    px_base = cs * dx + sn * dy
                    py_base = -sn * dx + cs * dy
                    pz_base = surface_z + OBJECT_SPECS[p['cls']]['half_height'] - 0.0
                    # base_link 原点在地上（base_footprint 0.22 上是 base_link）
                    center_base = np.array([px_base, py_base, pz_base - 0.22])
                    yaw_base = p['yaw'] - robot_yaw
                    mask = object_visible_mask(points_base, valid, center_base,
                                               yaw_base, OBJECT_SPECS[p['cls']])
                    pixels = int(mask.sum())
                    if pixels < MIN_VISIBLE_PIXELS:
                        continue
                    rows, cols = np.nonzero(mask)
                    bbox = [int(cols.min()), int(rows.min()),
                            int(cols.max()) + 1, int(rows.max()) + 1]
                    polygon, iou = polygon_from_mask(mask.astype(np.uint8))
                    if polygon is None or iou < MASK_MIN_IOU_FOR_EXPORT:
                        continue
                    labels.append(dict(
                        class_id=CLASS_ID[p['cls']], class_name=p['cls'],
                        bbox_xyxy=bbox, visible_pixel_count=pixels,
                        mask=p['name'], polygon_iou=round(float(iou), 4),
                        center_base=[round(float(v), 4) for v in center_base],
                        yaw_base=round(float(yaw_base), 4),
                        site=station_name, robot_pose=[round(robot_x, 4),
                                                       round(robot_y, 4),
                                                       round(robot_yaw, 4)],
                    ))

                # ---- 5) 落盘 ----
                sample_dir = samples_dir / sample_id
                sample_dir.mkdir(parents=True, exist_ok=True)
                (sample_dir / 'masks').mkdir(exist_ok=True)
                cv2.imwrite(str(sample_dir / 'rgb.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                np.save(sample_dir / 'depth.npy', depth.astype(np.float32))
                for inst, lab in enumerate(labels):
                    mask = object_visible_mask(
                        points_base, valid,
                        np.array(lab['center_base']), lab['yaw_base'],
                        OBJECT_SPECS[lab['class_name']])
                    cv2.imwrite(str(sample_dir / 'masks' / ('instance_%04d.png' % inst)),
                                (mask.astype(np.uint8) * 255))

                split = ('train' if index <= int(0.8 * args.samples)
                         else ('val' if index <= int(0.9 * args.samples) else 'test'))
                meta = dict(sample_id=sample_id, split=split, station=station_name,
                            robot_pose=[round(robot_x, 4), round(robot_y, 4),
                                        round(robot_yaw, 4)],
                            objects=len(labels), labels=labels)
                (sample_dir / 'labels.json').write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')

                if args.preview:
                    overlay = rgb.copy()
                    for inst, lab in enumerate(labels):
                        color = [(255, 60, 60), (60, 120, 255), (60, 220, 120), (255, 200, 60)][
                            lab['class_id'] % 4]
                        x0, y0, x1, y1 = lab['bbox_xyxy']
                        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, 2)
                        cv2.putText(overlay, '%s %dpx' % (lab['class_name'],
                                                          lab['visible_pixel_count']),
                                    (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.45, color, 1, cv2.LINE_AA)
                    cv2.imwrite(str(preview_dir / (sample_id + '_overlay.png')),
                                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

                manifest.append(dict(sample_id=sample_id, split=split,
                                     station=station_name, objects=len(labels)))
                print('[%d/%d] %s station=%s objects=%d' %
                      (index, args.samples, sample_id, station_name, len(labels)))
            finally:
                for name in spawned:
                    scene.remove_model(name)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    (out_root / 'manifest.json').write_text(
        json.dumps(dict(samples=len(manifest), classes=CLASSES, items=manifest),
                   indent=2, ensure_ascii=False), encoding='utf-8')
    print('DONE: %d samples -> %s' % (len(manifest), out_root))


if __name__ == '__main__':
    main()