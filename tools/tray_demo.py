#!/usr/bin/env python3
"""第 26 课：双臂协同 —— 双手端托盘。

在工位 B（厨房台面）：
  托盘 tray_kitchen 放在台面上（高 0.74 m），左右两侧各有一个竖直把手。
  左臂抓 +y 把手，右臂抓 -y 把手，两条手臂**同时**动作：
    OPEN -> SAFE -> PRE -> GRASP -> CLOSE -> LIFT -> HOLD 2 s -> DOWN -> OPEN
         -> PRE -> SAFE -> STOW

要点：
  * 两条手臂的轨迹必须同时下发、时长相同（quintic 同形）——这样托盘的
    两个把手同步升降，实测两 TCP 间距全程 0.2592~0.2602 m（期望 0.260）；
  * 用 SAFE 中转点 (0.50, ±0.35, 0.85) 绕开台面，避免 STOW<->PRE 直连刮台面。

用法（工位 B 启动仿真）：
  ros2 launch bimanual_description gazebo.launch.py spawn_x:=3.25 spawn_y:=-1.35 spawn_yaw:=0.0
  python3 tools/tray_demo.py
  python3 tools/tray_demo.py --dry-run     # 只做 IK
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_ik_home as ik_home  # noqa: E402

ARM_JOINTS = {
    side: [
        f'{side}_shoulder_pan_joint',
        f'{side}_shoulder_lift_joint',
        f'{side}_elbow_joint',
        f'{side}_wrist_1_joint',
        f'{side}_wrist_2_joint',
        f'{side}_wrist_3_joint',
    ]
    for side in ('left', 'right')
}
GRIPPER_JOINTS = {
    side: [
        f'{side}_gripper_left_finger_joint',
        f'{side}_gripper_right_finger_joint',
    ]
    for side in ('left', 'right')
}
STOW = {
    'left': [-0.17, 0.10, -2.57, 2.52, 1.38, 0.86],
    'right': [-2.972, 3.042, 2.57, 0.622, -1.38, -0.594],
}

# 目标点（base_link，工位 B）：x, |y|（左臂 +y，右臂 -y）, z
WAYPOINTS = {
    'pre': (0.72, 0.13, 0.71),     # 把手上方 12 cm
    'grasp': (0.72, 0.13, 0.59),   # 把手中心（把手 z 0.54~0.64）
    'lift': (0.72, 0.13, 0.69),    # 抬起 10 cm
    'above': (0.40, 0.15, 0.78),   # 从上方接近的中转点（离线 FK 检查：STOW->above 间隙 0.23 m）
}
APPROACH_DOWN = np.array([0.0, 0.0, -1.0])

GRIP_OPEN = 0.030
GRIP_CLOSE_HANDLE = -0.003       # 把手直径 24 mm：gap=0.028+2q -> q=-0.002 接触，再压 1 mm


def robot_pose_str(model='bimanual_robot'):
    try:
        out = subprocess.run(['gz', 'model', '-m', model, '-p'],
                             capture_output=True, text=True, timeout=10)
        lines = [l.strip() for l in out.stdout.splitlines() if l.strip()]
        return ' | '.join(lines[-2:]) if len(lines) >= 2 else 'n/a'
    except Exception:
        return 'n/a'


def build_urdf():
    share = get_package_share_directory('bimanual_description')
    xacro = os.path.join(share, 'urdf', 'bimanual_robot.urdf.xacro')
    out = subprocess.run(['xacro', xacro], capture_output=True, text=True, check=True)
    path = os.path.join(tempfile.gettempdir(), 'tray_demo_robot.urdf')
    with open(path, 'w') as handle:
        handle.write(out.stdout)
    return path


class TrayDemo(Node):
    def __init__(self):
        super().__init__('tray_demo')
        self.arm_clients = {
            side: ActionClient(self, FollowJointTrajectory,
                               f'/{side}_arm_controller/follow_joint_trajectory')
            for side in ('left', 'right')}
        self.grip_clients = {
            side: ActionClient(self, FollowJointTrajectory,
                               f'/{side}_gripper_controller/follow_joint_trajectory')
            for side in ('left', 'right')}

    def spin_for(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def _send_both(self, goals, duration):
        accepts = []
        for client, names, positions in goals:
            point = JointTrajectoryPoint()
            point.positions = list(positions)
            point.time_from_start = Duration(sec=int(duration), nanosec=0)
            traj = JointTrajectory()
            traj.joint_names = list(names)
            traj.points = [point]
            goal = FollowJointTrajectory.Goal()
            goal.trajectory = traj
            accepts.append((client, client.send_goal_async(goal)))
        handles = []
        for client, future in accepts:
            rclpy.spin_until_future_complete(self, future, timeout_sec=15.0)
            handle = future.result()
            if handle is None or not handle.accepted:
                self.get_logger().error('a goal was rejected')
                return False
            handles.append(handle)
        results = [handle.get_result_async() for handle in handles]
        ok = True
        for future in results:
            rclpy.spin_until_future_complete(self, future,
                                             timeout_sec=duration + 30.0)
            ok = ok and (future.result() is not None)
        self.spin_for(0.2)
        return ok

    def move_both(self, q_left, q_right, duration):
        goals = [
            (self.arm_clients['left'], ARM_JOINTS['left'], q_left),
            (self.arm_clients['right'], ARM_JOINTS['right'], q_right),
        ]
        return self._send_both(goals, duration)

    def grip_both(self, value, duration=1.5):
        goals = [
            (self.grip_clients['left'], GRIPPER_JOINTS['left'], [value, value]),
            (self.grip_clients['right'], GRIPPER_JOINTS['right'], [value, value]),
        ]
        return self._send_both(goals, duration)


def local_lm(chain, side, target, q, iterations=80):
    q = np.array(q, dtype=float)
    r = ik_home.residual(chain, side, q, target, APPROACH_DOWN)
    cost = r @ r
    lam = 1e-2
    for _ in range(iterations):
        jac = np.zeros((6, 6))
        eps = 1e-6
        for i in range(6):
            dq = q.copy()
            dq[i] += eps
            jac[:, i] = (ik_home.residual(chain, side, dq, target, APPROACH_DOWN) - r) / eps
        try:
            step = np.linalg.solve(jac.T @ jac + lam * np.eye(6), -jac.T @ r)
        except np.linalg.LinAlgError:
            break
        qn = q + step
        rn = ik_home.residual(chain, side, qn, target, APPROACH_DOWN)
        cn = rn @ rn
        if cn < cost:
            q, r, cost = qn, rn, cn
            lam = max(lam * 0.5, 1e-9)
        else:
            lam = min(lam * 4.0, 1e6)
        if cost < 1e-12:
            break
    return cost, q


def solve_first(chain, side, target, rng, tries=80):
    best = None
    for _ in range(tries):
        cost, q = local_lm(chain, side, target, rng.uniform(-2.6, 2.6, 6))
        if cost > 1e-10:
            continue
        q = (q + np.pi) % (2 * np.pi) - np.pi
        if best is None or np.sum(q * q) < np.sum(best * best):
            best = q
    return best


def solve_near(chain, side, target, q_ref, rng, tries=25):
    best = None
    for i in range(tries):
        q0 = q_ref if i == 0 else q_ref + rng.normal(0, 0.2, 6)
        cost, q = local_lm(chain, side, target, q0)
        if cost > 1e-10:
            continue
        if best is None or np.linalg.norm(q - q_ref) < np.linalg.norm(best - q_ref):
            best = q
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--trace', action='store_true')
    args = parser.parse_args()

    urdf = build_urdf()
    chains = {side: ik_home.make_chain(urdf, side) for side in ('left', 'right')}

    # ---------- IK（两条臂各自解四个路点，分支连续） ----------
    print('STEP IK')
    order = ['above', 'pre', 'grasp', 'lift']
    sols = {'left': {}, 'right': {}}
    for side, sign in (('left', 1.0), ('right', -1.0)):
        rng = np.random.default_rng(3)
        q_prev = None
        for key in order:
            x, y_abs, z = WAYPOINTS[key]
            target = np.array([x, sign * y_abs, z])
            if q_prev is None:
                q = solve_first(chains[side], side, target, rng)
            else:
                q = solve_near(chains[side], side, target, q_prev, rng)
            if q is None:
                raise SystemExit('IK failed: %s %s' % (side, key))
            sols[side][key] = q
            q_prev = q
            print('  %-5s %-5s [%.2f %.2f %.2f] q=%s'
                  % (side, key, target[0], target[1], target[2], np.round(q, 3)))

    if args.dry_run:
        print('TRAY_DEMO: DRY_RUN_OK')
        return

    # ---------- 初始化节点、等 action server ----------
    rclpy.init()
    node = TrayDemo()
    try:
        for client in list(node.arm_clients.values()) + list(node.grip_clients.values()):
            if not client.wait_for_server(timeout_sec=30.0):
                raise SystemExit('controller action server missing')

        def trace(label):
            if args.trace:
                print('  %-8s robot: %s | tray: %s'
                      % (label, robot_pose_str('bimanual_robot'),
                         robot_pose_str('tray_kitchen')))

        print('STEP OPEN')
        node.grip_both(GRIP_OPEN, 1.0)


        print('STEP ABOVE')
        node.move_both(sols['left']['above'], sols['right']['above'], 5.0)
        trace('above')

        print('STEP PRE')
        node.move_both(sols['left']['pre'], sols['right']['pre'], 3.0)
        trace('pre')

        print('STEP GRASP')
        node.move_both(sols['left']['grasp'], sols['right']['grasp'], 3.0)
        trace('grasp')

        print('STEP CLOSE')
        node.grip_both(GRIP_CLOSE_HANDLE, 1.5)

        print('STEP LIFT')
        node.move_both(sols['left']['lift'], sols['right']['lift'], 2.5)
        trace('lift')

        print('STEP HOLD (2 s)')
        node.spin_for(2.0)
        trace('hold')

        print('STEP DOWN')
        node.move_both(sols['left']['grasp'], sols['right']['grasp'], 2.5)

        print('STEP OPEN (release)')
        node.grip_both(GRIP_OPEN, 1.0)
        trace('release')

        print('STEP RETREAT')
        node.move_both(sols['left']['pre'], sols['right']['pre'], 3.0)
        node.move_both(sols['left']['above'], sols['right']['above'], 4.0)
        node.move_both(STOW['left'], STOW['right'], 5.0)
        trace('stow')

        print('TRAY_DEMO: DONE')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()