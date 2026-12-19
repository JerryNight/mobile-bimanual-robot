#!/usr/bin/env python3
"""第 24 课：头部相机检测 -> 三维定位 -> 左臂抓取 -> 放进收纳筐。

流程（每步打印 STEP 日志）：
  DETECT   头部 RGB-D 找颜色物体，反投影到 base_link
  IK       对 预抓取 / 抓取 / 抬起 / 搬运 / 筐上方 / 放下 六个目标点解 IK
  PREGRASP 左臂到物体正上方 12 cm（中途先到中转姿态 MID，避免撞桌腿）
  GRASP    下降到物体中心
  CLOSE    左夹爪闭合
  LIFT     抬起 15 cm
  CARRY    抬高到 0.86 m（高过收纳筐的边沿）
  PLACE    移到收纳筐上方 -> 下降到筐里
  OPEN     张开夹爪，物体落进筐里
  RETREAT  经筐上方、中转姿态回到收拢姿态

用法（先到工位 A 启动仿真）：
  python3 tools/grasp_demo.py
  python3 tools/grasp_demo.py --object red_cube
  python3 tools/grasp_demo.py --dry-run        # 只做检测 + IK
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import rclpy
import tf2_ros
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_ik_home as ik_home  # noqa: E402

ARM_JOINTS = [
    'left_shoulder_pan_joint',
    'left_shoulder_lift_joint',
    'left_elbow_joint',
    'left_wrist_1_joint',
    'left_wrist_2_joint',
    'left_wrist_3_joint',
]
GRIPPER_JOINTS = [
    'left_gripper_left_finger_joint',
    'left_gripper_right_finger_joint',
]
STOW_LEFT = [-0.17, 0.10, -2.57, 2.52, 1.38, 0.86]
# STOW 与 pregrasp 之间的中转姿态（TCP 在 (0.55, 0.25, 0.80)）：
# 直接 STOW->pregrasp 会让夹爪从桌子底下扫过并撞到桌腿。
MID_LEFT = [-2.265, 0.739, -1.475, 0.736, -0.694, -0.285]

GRIP_OPEN = 0.030
GRIP_CLOSE_CUBE = 0.007      # 5 cm 方块：理论接触 0.011，再压 4 mm 产生夹持力

# 收纳筐中心（base_link，工位 A）：世界 (-2.98, 0.77) -> 本地 (0.78, 0.43)
BASKET_XY = (0.78, 0.43)
BASKET_ABOVE = (0.75, 0.35, 0.80)   # 筐口上方（筐内净空 x∈[0.68,0.88], y∈[0.29,0.57]）
BASKET_DROP_Z = 0.70
CARRY_Z = 0.86

APPROACH_DOWN = np.array([0.0, 0.0, -1.0])

COLOR_MASKS = {
    'red_cube': lambda b, g, r: (r > 120) & (r - g > 60) & (r - b > 60),
    'blue_cube': lambda b, g, r: (b > 120) & (b - r > 60) & (b - g > 60),
    'green_cylinder': lambda b, g, r: (g > 100) & (g - r > 40) & (g - b > 30),
}


def robot_pose_str():
    try:
        out = subprocess.run(['gz', 'model', '-m', 'bimanual_robot', '-p'],
                             capture_output=True, text=True, timeout=10)
        lines = [l.strip() for l in out.stdout.splitlines() if l.strip()]
        return ' | '.join(lines[-2:]) if len(lines) >= 2 else 'n/a'
    except Exception:
        return 'n/a'


def build_urdf():
    share = get_package_share_directory('bimanual_description')
    xacro = os.path.join(share, 'urdf', 'bimanual_robot.urdf.xacro')
    out = subprocess.run(['xacro', xacro], capture_output=True, text=True, check=True)
    path = os.path.join(tempfile.gettempdir(), 'grasp_demo_robot.urdf')
    with open(path, 'w') as handle:
        handle.write(out.stdout)
    return path


class GraspDemo(Node):
    def __init__(self, urdf):
        super().__init__('grasp_demo')
        self.chain = ik_home.make_chain(urdf, 'left')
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
        self.arm_client = ActionClient(
            self, FollowJointTrajectory,
            '/left_arm_controller/follow_joint_trajectory')
        self.grip_client = ActionClient(
            self, FollowJointTrajectory,
            '/left_gripper_controller/follow_joint_trajectory')

    def on_rgb(self, msg):
        self.rgb = msg

    def on_depth(self, msg):
        self.depth = msg

    def on_info(self, msg):
        self.info = msg

    def spin_for(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_until(self, pred, timeout):
        end = time.time() + timeout
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if pred():
                return True
        return False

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
        """返回 {class: (base_link 三维点, 像素数)}"""
        h, w = self.rgb.height, self.rgb.width
        rgb = np.frombuffer(self.rgb.data, dtype=np.uint8).reshape(h, w, 3)
        depth = np.frombuffer(self.depth.data, dtype=np.float32).reshape(h, w)
        k = self.info.k
        fx, fy, cx, cy = k[0], k[4], k[2], k[5]
        ext = self.extrinsics()

        detections = {}
        for name, mask_fn in COLOR_MASKS.items():
            mask = mask_fn(rgb[:, :, 2].astype(int), rgb[:, :, 1].astype(int),
                           rgb[:, :, 0].astype(int))
            if mask.sum() < 200:
                continue
            vs, us = np.nonzero(mask)
            u, v = float(us.mean()), float(vs.mean())
            zs = depth[mask]
            zs = zs[np.isfinite(zs) & (zs > 0)]
            if zs.size == 0:
                continue
            z = float(np.median(zs))
            p_opt = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z, 1.0])
            detections[name] = ((ext @ p_opt)[:3], int(mask.sum()))
        return detections

    def send_traj(self, client, names, positions, duration_sec):
        point = JointTrajectoryPoint()
        point.positions = list(positions)
        point.time_from_start = Duration(sec=int(duration_sec), nanosec=0)
        traj = JointTrajectory()
        traj.joint_names = list(names)
        traj.points = [point]
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        accept = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, accept, timeout_sec=10.0)
        handle = accept.result()
        if handle is None or not handle.accepted:
            return False
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result,
                                         timeout_sec=duration_sec + 30.0)
        return result.result() is not None

    def move_arm(self, q, duration):
        ok = self.send_traj(self.arm_client, ARM_JOINTS, list(q), duration)
        self.spin_for(0.3)
        return ok

    def grip(self, value, duration=1.5):
        ok = self.send_traj(self.grip_client, GRIPPER_JOINTS, [value, value], duration)
        self.spin_for(0.3)
        return ok


def local_lm(chain, target, approach, q, iterations=80):
    q = np.array(q, dtype=float)
    r = ik_home.residual(chain, 'left', q, target, approach)
    cost = r @ r
    lam = 1e-2
    for _ in range(iterations):
        jac = np.zeros((6, 6))
        eps = 1e-6
        for i in range(6):
            dq = q.copy()
            dq[i] += eps
            jac[:, i] = (ik_home.residual(chain, 'left', dq, target, approach) - r) / eps
        try:
            step = np.linalg.solve(jac.T @ jac + lam * np.eye(6), -jac.T @ r)
        except np.linalg.LinAlgError:
            break
        qn = q + step
        rn = ik_home.residual(chain, 'left', qn, target, approach)
        cn = rn @ rn
        if cn < cost:
            q, r, cost = qn, rn, cn
            lam = max(lam * 0.5, 1e-9)
        else:
            lam = min(lam * 4.0, 1e6)
        if cost < 1e-12:
            break
    return cost, q


def solve_first(chain, target, rng, tries=80):
    """全局随机重启，取成功的、|q| 最小的解。"""
    best = None
    for _ in range(tries):
        q0 = rng.uniform(-2.6, 2.6, 6)
        cost, q = local_lm(chain, target, APPROACH_DOWN, q0)
        if cost > 1e-10:
            continue
        q = (q + np.pi) % (2 * np.pi) - np.pi
        if best is None or np.sum(q * q) < np.sum(best * best):
            best = q
    return best


def solve_near(chain, target, q_ref, rng, tries=20):
    """从上一姿态出发，找最接近 q_ref 的解（保证分支连续）。"""
    best = None
    for i in range(tries):
        q0 = q_ref if i == 0 else q_ref + rng.normal(0, 0.2, 6)
        cost, q = local_lm(chain, target, APPROACH_DOWN, q0)
        if cost > 1e-10:
            continue
        if best is None or np.linalg.norm(q - q_ref) < np.linalg.norm(best - q_ref):
            best = q
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--object', default='auto')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--trace', action='store_true')
    args = parser.parse_args()

    urdf = build_urdf()
    rclpy.init()
    node = GraspDemo(urdf)

    try:
        if not node.wait_until(lambda: node.rgb is not None and node.depth is not None
                               and node.info is not None, 20.0):
            raise SystemExit('no camera data')

        # ---------- DETECT ----------
        det = node.detect()
        print('STEP DETECT')
        for name, (p, area) in det.items():
            print('  %-15s base=[%.3f %.3f %.3f] area=%d' % (name, p[0], p[1], p[2], area))

        shoulder = np.array([0.0, 0.372, 0.770])
        reach = 0.80
        if args.object == 'auto':
            cands = [(np.linalg.norm(p - shoulder), n, p) for n, (p, _) in det.items()
                     if np.linalg.norm(p - shoulder) <= reach]
            if not cands:
                raise SystemExit('no reachable object detected')
            cands.sort()
            _, target_name, p_obj = cands[0]
        else:
            if args.object not in det:
                raise SystemExit('%s not detected' % args.object)
            target_name, p_obj = args.object, det[args.object][0]
        print('  chosen: %s  distance from shoulder %.3f m'
              % (target_name, np.linalg.norm(p_obj - shoulder)))

        # ---------- IK ----------
        print('STEP IK')
        grasp_z = p_obj[2] - 0.010          # 测到的是可见表面，中心再往下去 1 cm
        pre = np.array([p_obj[0], p_obj[1], grasp_z + 0.12])
        grasp = np.array([p_obj[0], p_obj[1], grasp_z])
        lift = np.array([p_obj[0], p_obj[1], grasp_z + 0.15])
        carry = np.array([p_obj[0], p_obj[1], CARRY_Z])
        above = np.array(BASKET_ABOVE)
        drop = np.array([BASKET_XY[0], BASKET_XY[1], BASKET_DROP_Z])

        rng = np.random.default_rng(7)
        targets = [('pregrasp', pre), ('grasp', grasp), ('lift', lift),
                   ('carry', carry), ('above', above), ('drop', drop)]
        sols = {}
        q_prev = None
        for label, t in targets:
            if q_prev is None:
                q = solve_first(node.chain, t, rng)
            else:
                q = solve_near(node.chain, t, q_prev, rng)
                if q is None:
                    q = solve_first(node.chain, t, rng)
            if q is None:
                raise SystemExit('IK failed for %s' % label)
            sols[label] = q
            q_prev = q
            print('  %-9s target=[%.3f %.3f %.3f] q=%s' % (label, t[0], t[1], t[2], np.round(q, 3)))

        if args.dry_run:
            print('GRASP_DEMO: DRY_RUN_OK')
            return

        for client in (node.arm_client, node.grip_client):
            if not client.wait_for_server(timeout_sec=30.0):
                raise SystemExit('controller action server missing')

        def trace():
            if args.trace:
                print('  robot:', robot_pose_str())

        # ---------- 执行 ----------
        print('STEP OPEN')
        node.grip(GRIP_OPEN)
        trace()

        print('STEP MIDWAY')
        node.move_arm(MID_LEFT, 5.0)
        trace()

        print('STEP PREGRASP')
        node.move_arm(sols['pregrasp'], 3.0)
        trace()

        print('STEP GRASP')
        node.move_arm(sols['grasp'], 3.0)
        trace()

        print('STEP CLOSE')
        node.grip(GRIP_CLOSE_CUBE, 1.5)

        print('STEP LIFT')
        node.move_arm(sols['lift'], 2.5)
        trace()

        print('STEP CARRY')
        node.move_arm(sols['carry'], 2.5)
        trace()

        print('STEP PLACE')
        node.move_arm(sols['above'], 4.0)
        trace()
        node.move_arm(sols['drop'], 2.5)
        trace()

        print('STEP OPEN (drop)')
        node.grip(GRIP_OPEN, 1.0)

        print('STEP RETREAT')
        node.move_arm(sols['above'], 3.0)
        node.move_arm(MID_LEFT, 4.0)
        node.move_arm(STOW_LEFT, 4.0)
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