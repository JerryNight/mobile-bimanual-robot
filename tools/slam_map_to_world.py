#!/usr/bin/env python3
"""把 slam_toolbox 扫出来的地图转到"世界坐标系"（就是 map == 仿真世界），
这样 AMCL 的 initial_pose（工位 A 出生点）和任务层的目标坐标都不用改。

原理：slam_toolbox 的 map 坐标系从"建图开始时机器人所在位姿"起算（= odom 原点），
而 odom 原点在工位 A 出生点、x 轴 = 出生时车头方向（yaw0 = π）。所以

    world = spawn + R(π) · odom   =>   world_x = -2.2 - ox,  world_y = 1.2 - oy

相当于把地图旋转 180°，再算出新的 origin。

用法：
  python3 tools/slam_map_to_world.py --in /tmp/slam_map2 --out src/bimanual_navigation/maps/home_map
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

SPAWN = (-2.2, 1.2, np.pi)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in', dest='src', default='/tmp/slam_map2')
    parser.add_argument('--out', dest='dst', default='src/bimanual_navigation/maps/home_map')
    args = parser.parse_args()

    meta = yaml.safe_load(open(args.src + '.yaml'))
    img = cv2.imread(args.src + '.pgm', cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    res = float(meta['resolution'])
    ox0, oy0 = float(meta['origin'][0]), float(meta['origin'][1])
    print('slam map %dx%d res %.3f origin (%.3f, %.3f)' % (w, h, res, ox0, oy0))

    rot = np.ascontiguousarray(np.rot90(img, 2))          # 180°

    # 去掉"孤立小点"：slam 扫出来的家具腿/噪点（连通域 < 40 格）到处是，
    # 配上 inflation_radius=1.1 会把整张图糊成一片 lethal（实测 11619/22204 格），
    # planner 直接规划失败。家具真正由 costmap 的 obstacle_layer（实时 /scan）负责看。
    occ = (rot == 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    removed = 0
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 40:
            rot[labels == k] = 254
            removed += int(stats[k, cv2.CC_STAT_AREA])
    print("removed %d small-dot cells (of %d occupied)" % (removed, int(occ.sum())))

    # 旋转 180° 之后：原来的 (ox_max, oy_max) 变成新的 (x_min, y_min)
    world_x_min = SPAWN[0] - (ox0 + (w - 1) * res)
    world_y_min = SPAWN[1] - (oy0 + (h - 1) * res)

    out_pgm = args.dst + '.pgm'
    cv2.imwrite(out_pgm, rot)
    yaml.safe_dump({
        'image': Path(out_pgm).name,
        'mode': 'trinary',
        'resolution': res,
        'origin': [round(world_x_min, 3), round(world_y_min, 3), 0.0],
        'negate': 0,
        'occupied_thresh': 0.65,
        'free_thresh': 0.25,
    }, open(args.dst + '.yaml', 'w'), sort_keys=False)
    print('-> %s  origin (%.3f, %.3f)' % (out_pgm, world_x_min, world_y_min))


if __name__ == '__main__':
    main()