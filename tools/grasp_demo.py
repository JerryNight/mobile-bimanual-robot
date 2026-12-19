#!/usr/bin/env python3
"""第 25 课：任务层改用 MoveIt —— 头部相机检测 -> MoveIt 规划 -> 抓取 -> 放进收纳筐。

和第 24 课的区别
----------------
    第 24 课：自己写数值 IK（tools/arm_ik_home.py）+ 直接给控制器发单点轨迹
    第 25 课：所有"怎么动"交给 move_group
                /compute_ik              求 pregrasp/grasp/lift/above/drop 的关节角
                /plan_kinematic_path     OMPL 自由空间避障（桌面、桌腿、收纳筐、方块都在 PlanningScene 里）
                /compute_cartesian_path  抓取段、放下段用笛卡尔直线
              执行仍然走 FollowJointTrajectory —— MoveIt 决定关节怎么走，控制器负责跟住

STEP 日志
---------
  DETECT     头部 RGB-D -> base_link 三维点
  IK         MoveIt /compute_ik 求 5 个目标位姿的关节角（带碰撞检查）
  OPEN       张开夹爪
  PREGRASP   OMPL 规划 STOW -> pregrasp（避障）并执行
  GRASP      笛卡尔直线下降 12 cm 到物体
  CLOSE      夹爪闭合
  ATTACH     把物体作为 AttachedCollisionObject 挂到夹爪上（MoveIt 的逻辑附着）
  LIFT       笛卡尔直线抬起 15 cm
  CARRY      OMPL 规划到收纳筐上方
  PLACE      笛卡尔直线下降到筐内
  OPEN       张开夹爪放物
  DETACH     解除附着，把物体按"落在筐里"重新加回场景
  RETREAT    笛卡尔抬起 -> OMPL 回收拢姿态

用法（工位 A 启动仿真）
----------------------
  ros2 launch bimanual_moveit_config moveit_gazebo.launch.py
  python3 tools/grasp_demo.py
  python3 tools/grasp_demo.py --object red_cube
  python3 tools/grasp_demo.py --dry-run     # 只做检测 + IK
  python3 tools/grasp_demo.py --no-attach   # 不做 AttachedCollisionObject
"""

import argparse
import os
import subprocess
import sys
import time

import numpy as np
import rclpy
import tf2_ros
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moveit_client import MoveItTask, top_down_quat, traj_duration  # noqa: E402

# ---------------------------------------------------------------- 常量 ----
STOW_LEFT = [-0.17, 0.10, -2.57, 2.52, 1.38, 0.86]

# 求 IK 的"种子"（也就是第 24 课的 MID_LEFT 中转姿态）。
# 从收拢姿态直接解 pregrasp 的 IK：目标太远，KDL 会随机重启，同一目标每次
# 返回的关节分支都不一样（实测会跳到手腕翻转 180 度的解）。从一个前伸的中转
# 姿态出发解，KDL 每次都收敛到同一个解，分支也自然。
SEED_LEFT = [-2.265, 0.739, -1.475, 0.736, -0.694, -0.285]

GRIP_OPEN = 0.030
GRIP_CLOSE_CUBE = 0.007      # 5 cm 方块：理论接触 0.011，再压 4 mm 产生夹持力

# 收纳筐中心（base_link，工位 A）：世界 (-2.98, 0.77) -> 本地 (0.78, 0.43)
BASKET_XY = (0.78, 0.43)
BASKET_ABOVE = (0.75, 0.35, 0.80)   # 筐口上方（筐内净空 x∈[0.68,0.88], y∈[0.29,0.57]）
BASKET_DROP_Z = 0.70
BASKET_FLOOR_Z = 0.602               # 筐底板的上表面

# 场景里（load_scene.py）用来表示这些物体的盒子尺寸
SIZES = {
    'red_cube': (0.05, 0.05, 0.05),
    'blue_cube': (0.05, 0.05, 0.05),
    'green_cylinder': (0.05, 0.05, 0.07),
}

COLOR_MASKS = {
    'red_cube': lambda b, g, r: (r > 120) & (r - g > 60) & (r - b > 60),
    'blue_cube': lambda b, g, r: (b > 120) & (b - r > 60) & (b - g > 60),
    'green_cylinder': lambda b, g, r: (g > 100) & (g - r > 40) & (g - b > 30),
}


def robot_pose_str():
    try:
        out = subprocess.run(['gz', 'model', '-m', 'bimanual_robot', '-p'],
                             capture_output=True, text=True, timeout=10)
        lines = [line.strip() for line in out.stdout.splitlines() if line.strip()]
        return ' | '.join(lines[-2:]) if len(lines) >= 2 else 'n/a'
    except Exception:
        return 'n/a'


class GraspDemo(MoveItTask):
    """MoveItTask（MoveIt 服务 + 控制器）+ 头部相机订阅 + 颜色检测。"""

    def __init__(self):
        super().__init__('grasp_demo')
        self.rgb = None
        self.depth = None
        self.info = None
        self.create_subscription(Image, '/head_camera/image', self.on_rgb,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, '/head_camera/depth_image', self.on_depth,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/head_camera/camera_info', self.on_info,
                                 qos_profile_sensor_data)
        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer, self)

    def on_rgb(self, msg):
        self.rgb = msg

    def on_depth(self, msg):
        self.depth = msg

    def on_info(self, msg):
        self.info = msg

    def extrinsics(self):
        tr = self.buffer.lookup_transform(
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

    def detect(self):
        """颜色掩码 -> 每个像素反投影到 base_link -> 3D 包围盒中心。

        返回 {class: (中心 xyz, 像素数, 尺寸 xyz)}。

        为什么不用"像素质心 + 中值深度"（第 24 课的做法）：
        透视视角下掩码覆盖的是"顶面 + 朝向相机的一个侧面"，质心会往相机方向偏
        1~2 cm（实测 red_cube 偏 2.4 cm）。视线稍有偏差，夹爪就会贴着方块一侧，
        MoveIt 的碰撞检查（PlanningScene 里的方块是真实位置）就会判定 GOAL 碰撞。
        改成 3D 包围盒中心后，实测 red_cube 得到 (0.7298, 0.2006, 0.6180)，
        和场景真值 (0.730, 0.200, 0.617) 只差 1 mm，尺寸也能量出来。
        """
        h, w = self.rgb.height, self.rgb.width
        rgb = np.frombuffer(self.rgb.data, dtype=np.uint8).reshape(h, w, 3)
        depth = np.frombuffer(self.depth.data, dtype=np.float32).reshape(h, w)
        k = self.info.k
        fx, fy, cx, cy = k[0], k[4], k[2], k[5]
        ext = self.extrinsics()
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))

        detections = {}
        for name, mask_fn in COLOR_MASKS.items():
            mask = mask_fn(rgb[:, :, 2].astype(int), rgb[:, :, 1].astype(int),
                           rgb[:, :, 0].astype(int))
            valid = mask & np.isfinite(depth) & (depth > 0)
            if valid.sum() < 200:
                continue
            d = depth[valid].astype(float)
            u = uu[valid].astype(float)
            v = vv[valid].astype(float)
            p_opt = np.stack([(u - cx) * d / fx, (v - cy) * d / fy, d,
                              np.ones_like(d)], axis=1)
            pts = (ext @ p_opt.T).T[:, :3]
            # 去掉深度跳变的离群像素（物体边缘会混进背景）
            med = np.median(pts, axis=0)
            pts = pts[np.linalg.norm(pts - med, axis=1) < 0.06]
            if len(pts) < 50:
                continue
            low, high = pts.min(axis=0), pts.max(axis=0)
            detections[name] = ((low + high) / 2.0, int(mask.sum()), high - low)
        return detections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--object', default='auto')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--no-attach', action='store_true',
                        help='不做 AttachedCollisionObject（只看规划/执行是否正常）')
    args = parser.parse_args()

    rclpy.init()
    node = GraspDemo()
    try:
        node.wait_ready(timeout=90.0)
        if not node.wait_until(lambda: node.rgb is not None and node.depth is not None
                               and node.info is not None, 20.0):
            raise SystemExit('no camera data')
        # TF 缓冲区要收到 base_link -> head_camera_optical_frame 才能反投影
        if not node.wait_until(
                lambda: node.buffer.can_transform('base_link', 'head_camera_optical_frame',
                                                  rclpy.time.Time()), 10.0):
            raise SystemExit('no TF for head camera')

        def trace():
            if args.trace:
                print('  robot:', robot_pose_str())

        # ---------- DETECT ----------
        det = node.detect()
        print('STEP DETECT')
        for name, (p, area, size) in det.items():
            print('  %-15s center=[%.3f %.3f %.3f] size=[%.3f %.3f %.3f] area=%d'
                  % (name, p[0], p[1], p[2], size[0], size[1], size[2], area))

        shoulder = np.array([0.0, 0.372, 0.770])
        reach = 0.80
        if args.object == 'auto':
            cands = [(np.linalg.norm(p - shoulder), n, p)
                     for n, (p, _area, _size) in det.items()
                     if np.linalg.norm(p - shoulder) <= reach]
            if not cands:
                raise SystemExit('no reachable object detected')
            cands.sort(key=lambda item: item[0])
            _, target_name, p_obj = cands[0]
        else:
            if args.object not in det:
                raise SystemExit('%s not detected' % args.object)
            target_name, p_obj = args.object, det[args.object][0]
        print('  chosen: %s  distance from shoulder %.3f m'
              % (target_name, np.linalg.norm(p_obj - shoulder)))

        # ---------- 目标位姿（TCP 坐标系） ----------
        # 手指比 TCP 低 3 cm（finger link 的碰撞盒在 tool0 的 +z 0.105~0.185，
        # 而 TCP 在 0.155），所以抓取点要比"贴着桌面"高 1 cm，否则指尖插进桌面。
        object_bottom = p_obj[2] - det[target_name][2][2] / 2.0
        grasp_z = object_bottom + 0.030 + 0.010
        pre = np.array([p_obj[0], p_obj[1], grasp_z + 0.12])
        grasp = np.array([p_obj[0], p_obj[1], grasp_z])
        lift = np.array([p_obj[0], p_obj[1], grasp_z + 0.15])
        above = np.array(BASKET_ABOVE)
        drop = np.array([BASKET_XY[0], BASKET_XY[1], BASKET_DROP_Z])
        quat = top_down_quat(0.0)

        # ---------- IK（MoveIt /compute_ik） ----------
        print('STEP IK (MoveIt /compute_ik)')
        sols = {}
        seed = np.array(SEED_LEFT)
        for label, target in (('pregrasp', pre), ('grasp', grasp), ('lift', lift),
                              ('above', above), ('drop', drop)):
            q = node.ik_tcp('left', target, quat, seed=seed, fingers=GRIP_OPEN)
            if q is None:
                raise SystemExit('MoveIt IK failed: %s' % label)
            valid, contacts = node.state_valid('left', q, fingers=GRIP_OPEN)
            sols[label] = q
            seed = q          # 用上一个解做种子，保证 IK 分支连续
            print('  %-9s tcp=[%.3f %.3f %.3f] valid=%s q=%s'
                  % (label, target[0], target[1], target[2], valid, np.round(q, 3)))
            if not valid:
                print('     碰撞:', contacts[:4])

        if args.dry_run:
            print('GRASP_DEMO: DRY_RUN_OK')
            return

        # ---------- 执行 ----------
        # 先张开夹爪：手指是仿真里真实要动的关节，MoveIt 规划器读 /joint_states，
        # 手指还在 0.0（半闭）时抓取位会被判"手指插进方块里" -> GOAL_STATE_INVALID。
        print('STEP OPEN')
        node.grip('left', GRIP_OPEN, 1.0)

        print('STEP PREGRASP (OMPL)')
        traj = node.plan_joint_goal('left', sols['pregrasp'])
        if traj is None:
            raise SystemExit('OMPL planning failed: pregrasp')
        print('  planned %d points, %.1f s' % (len(traj.points), traj_duration(traj)))
        node.exec_arm('left', traj)
        trace()

        print('STEP GRASP (Cartesian)')
        traj, frac, code = node.plan_cartesian('left', [(grasp, quat)], max_step=0.01)
        print('  fraction=%.2f code=%d points=%d' % (frac, code, len(traj.points)))
        if frac < 0.99:
            raise SystemExit('cartesian grasp path incomplete (fraction %.2f)' % frac)
        node.exec_arm('left', traj)
        trace()

        print('STEP CLOSE')
        node.grip('left', GRIP_CLOSE_CUBE, 1.5)

        size = SIZES[target_name]
        cube_center = np.array(p_obj)      # 3D 包围盒中心就是物体中心
        if not args.no_attach:
            print('STEP ATTACH')
            node.attach_box('left', target_name, cube_center, size)

        print('STEP LIFT (Cartesian)')
        # 夹爪已经压住方块：方块被附着到夹爪、碰撞被 touch_links 忽略，才敢开碰撞检查
        traj, frac, code = node.plan_cartesian('left', [(lift, quat)], max_step=0.01,
                                               avoid_collisions=(not args.no_attach))
        print('  fraction=%.2f code=%d points=%d' % (frac, code, len(traj.points)))
        if frac < 0.99:
            raise SystemExit('cartesian lift path incomplete (fraction %.2f)' % frac)
        node.exec_arm('left', traj)
        trace()

        print('STEP CARRY (OMPL)')
        traj = node.plan_joint_goal('left', sols['above'])
        if traj is None:
            raise SystemExit('OMPL planning failed: above basket')
        print('  planned %d points, %.1f s' % (len(traj.points), traj_duration(traj)))
        node.exec_arm('left', traj)
        trace()

        print('STEP PLACE (Cartesian)')
        traj, frac, code = node.plan_cartesian('left', [(drop, quat)], max_step=0.01)
        print('  fraction=%.2f code=%d points=%d' % (frac, code, len(traj.points)))
        if frac < 0.99:
            raise SystemExit('cartesian place path incomplete (fraction %.2f)' % frac)
        node.exec_arm('left', traj)
        trace()

        print('STEP OPEN (drop)')
        node.grip('left', GRIP_OPEN, 1.0)

        if not args.no_attach:
            print('STEP DETACH')
            node.detach_object('left', target_name)
            # 物体现在躺在筐底：重新加回场景，后面规划才知道它在哪
            node.add_world_box(target_name,
                               [BASKET_XY[0], BASKET_XY[1], BASKET_FLOOR_Z + size[2] / 2.0],
                               size)

        print('STEP RETREAT (Cartesian up)')
        traj, frac, code = node.plan_cartesian('left', [(above, quat)], max_step=0.01)
        print('  fraction=%.2f code=%d points=%d' % (frac, code, len(traj.points)))
        if frac >= 0.99:
            node.exec_arm('left', traj)

        print('STEP RETREAT (OMPL -> STOW)')
        traj = node.plan_joint_goal('left', STOW_LEFT)
        if traj is not None:
            node.exec_arm('left', traj)
        else:
            print('  ! 回 STOW 的 OMPL 规划失败，手臂停在原地')
        trace()

        node.spin_for(1.0)
        after = node.detect()
        still_there = target_name in after
        print('AFTER: %s %s' % (target_name,
                                'still visible on table' if still_there else 'gone from table'))
        print('GRASP_DEMO: DONE')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()