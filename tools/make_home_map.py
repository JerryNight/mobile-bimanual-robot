#!/usr/bin/env python3
"""第 28 课：从 home_scene.sdf 直接生成二维栅格地图（给 Nav2 map_server 用）。

为什么不用 slam_toolbox 现扫：这台车在门洞里打滑的毛病还没修（第 27 课），
先按仿真世界的真实几何画一张"标准答案地图"，把导航链路先跑通；
以后接 slam_toolbox 在线建图时，只要把 maps/home_map.* 换成扫出来的那张就行。

做法：
  * walls 模型里的 collision 盒子 -> 实心矩形
  * 每个 <include> 的家具（fuel_* / dining_table）-> 从它的 mesh 算 xy 包围盒，按位姿旋转后填多边形
  * 其余连通区域 = 可通行（254）；障碍 = 0（黑）
  * 分辨率 0.05 m，原点 (-4.9, -3.3)

用法：
  python3 tools/make_home_map.py
  -> src/bimanual_navigation/maps/home_map.pgm + home_map.yaml
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORLD = ROOT / 'src/bimanual_description/worlds/home_scene.sdf'
MODELS = ROOT / 'src/bimanual_description/models'
OUT_DIR = ROOT / 'src/bimanual_navigation/maps'

RESOLUTION = 0.05
X_MIN, X_MAX = -4.9, 4.9
Y_MIN, Y_MAX = -3.3, 3.3


def mesh_bbox_xy(obj_path):
    xs, ys = [], []
    for line in open(obj_path, encoding='utf-8', errors='ignore'):
        if line.startswith('v '):
            parts = line.split()
            xs.append(float(parts[1]))
            ys.append(float(parts[2]))
    return min(xs), max(xs), min(ys), max(ys)


def model_bbox_xy(model_dir):
    """模型的 xy 包围盒：mesh 用 obj 顶点，纯 box 的模型用 collision 盒子的并集。"""
    sdf = ET.parse(MODELS / model_dir / 'model.sdf').getroot()
    best = None
    for uri in sdf.iter('uri'):
        text = (uri.text or '').strip()
        if text.endswith('.obj'):
            path = MODELS / model_dir / text
            if path.exists():
                best = mesh_bbox_xy(path)
                break
    if best is not None:
        return best
    # 纯 box 模型（比如 dining_table）
    x0 = y0 = 1e9
    x1 = y1 = -1e9
    for collision in sdf.iter('collision'):
        box = collision.find('geometry').find('box')
        if box is None:
            continue
        size = [float(v) for v in box.find('size').text.split()]
        pose = collision.find('pose')
        px = py = 0.0
        if pose is not None and pose.text:
            parts = pose.text.split()
            px, py = float(parts[0]), float(parts[1])
        x0, x1 = min(x0, px - size[0] / 2), max(x1, px + size[0] / 2)
        y0, y1 = min(y0, py - size[1] / 2), max(y1, py + size[1] / 2)
    if x0 > x1:
        raise SystemExit('no bbox for %s' % model_dir)
    return x0, x1, y0, y1


def main():
    world = ET.parse(WORLD).getroot()
    world_el = world.find('world')

    img_w = int(round((X_MAX - X_MIN) / RESOLUTION))
    img_h = int(round((Y_MAX - Y_MIN) / RESOLUTION))
    grid = np.full((img_h, img_w), 254, dtype=np.uint8)   # 254 = free

    def to_px(x, y):
        col = (x - X_MIN) / RESOLUTION
        row = (Y_MAX - y) / RESOLUTION          # 图像第 0 行 = y 最大
        return int(round(col)), int(round(row))

    def fill_rect(cx, cy, sx, sy, yaw=0.0):
        c, s = math.cos(yaw), math.sin(yaw)
        corners = []
        for dx, dy in ((-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)):
            wx = cx + c * dx - s * dy
            wy = cy + s * dx + c * dy
            corners.append(to_px(wx, wy))
        cv2.fillPoly(grid, [np.array(corners, dtype=np.int32)], 0)

    # ---- 1) 墙体：walls 模型里的 collision 盒子 ----
    for model in world_el.findall('model'):
        if model.get('name') != 'walls':
            continue
        for collision in model.iter('collision'):
            pose = collision.find('pose').text.split()
            size = collision.find('geometry').find('box').find('size').text.split()
            # 只画"落地、挡路"的部分：门楣（z 中心 2.35、厚 0.5 → 底面 2.1 m）不能画，
            # 否则 2D 地图会把门洞堵死（踩过：planner 说 Failed to create plan）。
            # 判据用盒子的**底面高度**，不能用中心高度 —— 墙体盒子中心 z=1.3（高 2.6），
            # 之前写  把墙也一起滤掉了 → 地图里没有墙 → 门洞附近 cost 全 0
            # → NavFn 贴着门框走 → 手臂卡门、翻车。
            z_center = float(pose[2])
            z_size = float(size[2])
            if z_center - z_size / 2.0 > 1.2:
                continue
            fill_rect(float(pose[0]), float(pose[1]), float(size[0]), float(size[1]),
                      float(pose[5]) if len(pose) > 5 else 0.0)

    # ---- 2) 家具（<include> 的位姿 + 模型 mesh 的 xy 包围盒）----
    skip = ('red_cube', 'blue_cube', 'green_cylinder', 'obj_can', 'tray', 'basket')
    for include in world_el.findall('include'):
        uri = include.find('uri').text.strip()
        name = include.find('name').text.strip()
        if any(k in uri for k in skip):
            continue
        model_dir = uri.replace('model://', '')
        pose = include.find('pose').text.split()
        x, y = float(pose[0]), float(pose[1])
        yaw = float(pose[5]) if len(pose) > 5 else 0.0
        x0, x1, y0, y1 = model_bbox_xy(model_dir)
        fill_rect(x + (x0 + x1) / 2.0 * math.cos(yaw) - (y0 + y1) / 2.0 * math.sin(yaw),
                  y + (x0 + x1) / 2.0 * math.sin(yaw) + (y0 + y1) / 2.0 * math.cos(yaw),
                  x1 - x0, y1 - y0, yaw)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pgm = OUT_DIR / 'home_map.pgm'
    with open(pgm, 'wb') as handle:
        handle.write(b'P5\n%d %d\n255\n' % (img_w, img_h))
        handle.write(grid.tobytes())
    yaml.safe_dump(dict(
        image='home_map.pgm', mode='trinary', resolution=RESOLUTION,
        origin=[X_MIN, Y_MIN, 0.0], negate=0, occupied_thresh=0.65, free_thresh=0.25,
    ), open(OUT_DIR / 'home_map.yaml', 'w'), sort_keys=False)
    print('map %dx%d -> %s' % (img_w, img_h, pgm))


if __name__ == '__main__':
    main()